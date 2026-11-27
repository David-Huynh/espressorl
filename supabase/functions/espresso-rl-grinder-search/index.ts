import { serve } from 'https://deno.land/std@0.224.0/http/server.ts';
import {
  JsonRecord,
  createPublicIngestClient,
  rotatingPepperIpDigest,
} from '../_shared/security.ts';

const MIN_QUERY_LENGTH = 2;
const MAX_QUERY_LENGTH = 80;
const DEFAULT_LIMIT = 8;
const MAX_LIMIT = 10;
const IP_MINUTE_LIMIT = 60;

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Headers': 'authorization, x-client-info, apikey, content-type',
  'Access-Control-Allow-Methods': 'GET, OPTIONS',
};

serve(async request => {
  if (request.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }
  if (request.method !== 'GET') {
    return jsonResponse(405, { error: 'method not allowed' });
  }

  const supabase = createPublicIngestClient();
  if (!supabase) {
    return jsonResponse(500, { error: 'grinder search service is not configured' });
  }

  const url = new URL(request.url);
  const query = normalizeSearch(url.searchParams.get('q') || '');
  if (query.length < MIN_QUERY_LENGTH) {
    return jsonResponse(200, { suggestions: [] });
  }
  if (query.length > MAX_QUERY_LENGTH) {
    return jsonResponse(400, { error: 'query too long' });
  }

  const sourceIpHash = await rotatingPepperIpDigest(request, 'grinder-search');
  if (!(await consumeSearchRateLimit(supabase, sourceIpHash))) {
    return jsonResponse(429, { error: 'rate limited' }, { 'Retry-After': '60' });
  }

  const limit = safeLimit(url.searchParams.get('limit'));
  const { data, error } = await supabase.rpc('espressorl_search_grinder_catalog', {
    p_query: query,
    p_limit: limit,
  });

  if (error) {
    return jsonResponse(500, { error: 'search failed' });
  }

  const rows = Array.isArray(data) ? data : [];
  const suggestions = rows.map(toSuggestion).filter(Boolean).slice(0, limit);
  return jsonResponse(200, { suggestions });
});

function toSuggestion(row: JsonRecord): JsonRecord | null {
  const name = stringValue(row.canonical_name);
  if (!name) {
    return null;
  }
  return {
    grinder_id: stringValue(row.grinder_id),
    name,
    alias: stringValue(row.alias_name),
    manufacturer: stringValue(row.manufacturer),
    model: stringValue(row.model),
    microns_per_step: numberValue(row.microns_per_step),
    min_steps: numberValue(row.min_steps),
    max_steps: numberValue(row.max_steps),
    step_direction: stepDirectionValue(row.step_direction),
    metadata: recordValue(row.metadata_json),
    confidence: Math.max(numberValue(row.alias_confidence) || 0, numberValue(row.grinder_confidence) || 0),
  };
}

function normalizeSearch(value: string): string {
  return value
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/[^a-z0-9._ -]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, MAX_QUERY_LENGTH + 1);
}

function safeLimit(value: string | null): number {
  const parsed = Number(value || DEFAULT_LIMIT);
  if (!Number.isInteger(parsed)) {
    return DEFAULT_LIMIT;
  }
  return Math.max(1, Math.min(MAX_LIMIT, parsed));
}

async function consumeSearchRateLimit(
  supabase: NonNullable<ReturnType<typeof createPublicIngestClient>>,
  sourceIpHash: string,
) {
  const now = Date.now();
  const bucketStart = new Date(Math.floor(now / 60000) * 60000).toISOString();
  const { data, error } = await supabase.rpc('espressorl_consume_rate_limit', {
    p_scope: `grinder-search-ip:${sourceIpHash}`,
    p_bucket_start: bucketStart,
    p_limit: IP_MINUTE_LIMIT,
  });
  return !error && data === true;
}

function jsonResponse(status: number, body: JsonRecord, extraHeaders: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      ...CORS_HEADERS,
      ...extraHeaders,
      'Content-Type': 'application/json',
    },
  });
}

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function stringValue(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() ? value.trim() : undefined;
}

function numberValue(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function recordValue(value: unknown): JsonRecord | undefined {
  return isRecord(value) ? value : undefined;
}

function stepDirectionValue(value: unknown): string | undefined {
  return value === 'higher_is_finer' || value === 'higher_is_coarser' ? value : undefined;
}
