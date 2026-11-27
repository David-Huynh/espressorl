import { createClient } from 'https://esm.sh/@supabase/supabase-js@2.49.4';

export const MAX_UPLOAD_PAYLOAD_BYTES = 131_072; // 128 KiB strict streaming cap
export const MAX_REGISTER_BODY_BYTES = 4_096; // 4 KiB cap for registration/rotation/revoke
export const DEFAULT_REGISTRATION_POW_BITS = 16;

export const SHA256_HEX = /^[0-9a-f]{64}$/i;
export const ED25519_PUBKEY_HEX = /^[0-9a-f]{64}$/i;
export const ED25519_SIG_HEX = /^[0-9a-f]{128}$/i;

export type JsonRecord = Record<string, unknown>;

export function createPublicIngestClient() {
  const supabaseUrl = Deno.env.get('SUPABASE_URL') || '';
  // Prefer dedicated least-privilege `espressorl_public_ingest` JWT when configured;
  // fallback to service role only for append-only SECURITY DEFINER RPC invocation.
  const dbKey =
    Deno.env.get('ESPRESSORL_PUBLIC_INGEST_KEY') ||
    Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ||
    '';
  if (!supabaseUrl || !dbKey) {
    return null;
  }
  return createClient(supabaseUrl, dbKey, {
    auth: { persistSession: false },
  });
}

/**
 * Extract the client IP ONLY from trusted reverse-proxy headers.
 * Never trusts client-spoofable leftmost `x-forwarded-for[0]`; when falling
 * back to `x-forwarded-for`, selects the rightmost edge-appended hop.
 */
export function extractTrustedClientIp(request: Request): string {
  const cfIp = request.headers.get('cf-connecting-ip')?.trim();
  if (cfIp) {
    return cfIp;
  }
  const flyIp = request.headers.get('fly-client-ip')?.trim();
  if (flyIp) {
    return flyIp;
  }
  const realIp = request.headers.get('x-real-ip')?.trim();
  if (realIp) {
    return realIp;
  }
  const xff = request.headers.get('x-forwarded-for') || '';
  if (xff) {
    const hops = xff
      .split(',')
      .map(part => part.trim())
      .filter(Boolean);
    if (hops.length > 0) {
      return hops[hops.length - 1];
    }
  }
  return 'unknown';
}

/**
 * Daily rotating-pepper HMAC-SHA256 IP digest used strictly for ephemeral
 * rate-limit bucket keys. Never persisted onto `raw_upload_queue`.
 */
export async function rotatingPepperIpDigest(
  request: Request,
  purpose: string,
  now: Date = new Date(),
): Promise<string> {
  const ip = extractTrustedClientIp(request);
  const utcDay = now.toISOString().slice(0, 10);
  const pepper =
    Deno.env.get('ESPRESSORL_IP_PEPPER') ||
    Deno.env.get('ESPRESSORL_PUBLIC_INGEST_KEY') ||
    Deno.env.get('SUPABASE_SERVICE_ROLE_KEY') ||
    'ephemeral-local-dev-pepper';
  return hmacSha256Hex(`${pepper}:${utcDay}:${purpose}`, ip);
}

/**
 * Streaming bounded body reader that aborts immediately if total UTF-8 bytes
 * exceed `maxBytes`, even under chunked transfer encoding without Content-Length.
 */
export async function readBoundedText(
  request: Request,
  maxBytes: number,
): Promise<{ ok: true; text: string } | { ok: false; status: number; error: string }> {
  const contentLength = request.headers.get('content-length');
  if (contentLength && Number(contentLength) > maxBytes) {
    return { ok: false, status: 413, error: 'payload too large' };
  }
  if (!request.body) {
    return { ok: true, text: '' };
  }
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (value) {
        total += value.byteLength;
        if (total > maxBytes) {
          await reader.cancel();
          return { ok: false, status: 413, error: 'payload too large' };
        }
        chunks.push(value);
      }
    }
  } finally {
    reader.releaseLock();
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return { ok: true, text: new TextDecoder().decode(merged) };
}

/**
 * Structured stdout security audit logging for unauthenticated/rejected requests.
 * Zero database writes prevents unauthenticated abuse-log disk exhaustion.
 */
export function logSecurityEvent(event: {
  endpoint: string;
  reason: string;
  installId?: string;
  uploadId?: string;
  detail?: JsonRecord;
}): void {
  console.warn(
    JSON.stringify({
      ts: new Date().toISOString(),
      service: event.endpoint,
      reason: event.reason,
      install_id: event.installId || undefined,
      upload_id: event.uploadId || undefined,
      detail: event.detail || undefined,
    }),
  );
}

export async function verifyRegistrationPow(
  publicKeyHex: string,
  timestamp: number,
  nonce: string,
  difficultyBits: number = configuredPowBits(),
): Promise<boolean> {
  if (!ED25519_PUBKEY_HEX.test(publicKeyHex)) {
    return false;
  }
  if (!Number.isInteger(timestamp) || timestamp <= 0) {
    return false;
  }
  if (typeof nonce !== 'string' || nonce.length < 1 || nonce.length > 64) {
    return false;
  }
  const bits = Math.max(0, Math.min(32, difficultyBits));
  const payload = `espressorl-register-v1:${publicKeyHex.toLowerCase()}:${timestamp}:${nonce}`;
  const digest = new Uint8Array(
    await crypto.subtle.digest('SHA-256', new TextEncoder().encode(payload)),
  );
  return leadingZeroBits(digest) >= bits;
}

export function configuredPowBits(): number {
  const raw = Number(Deno.env.get('ESPRESSORL_REGISTRATION_POW_BITS') || DEFAULT_REGISTRATION_POW_BITS);
  if (!Number.isInteger(raw)) {
    return DEFAULT_REGISTRATION_POW_BITS;
  }
  return Math.max(0, Math.min(28, raw));
}

export async function verifyCredentialSignature(params: {
  credential: { auth_scheme?: string; ed25519_public_key?: string | null; upload_secret?: string | null };
  authSchemeHeader: string;
  timestampText: string;
  body: string;
  signatureHex: string;
}): Promise<boolean> {
  const scheme = (params.credential.auth_scheme || 'hmac').toLowerCase();
  if (params.authSchemeHeader && params.authSchemeHeader.toLowerCase() !== scheme) {
    return false;
  }
  const message = `${params.timestampText}.${params.body}`;
  if (scheme === 'ed25519') {
    const pubHex = params.credential.ed25519_public_key || '';
    if (!ED25519_PUBKEY_HEX.test(pubHex) || !ED25519_SIG_HEX.test(params.signatureHex)) {
      return false;
    }
    return verifyEd25519Hex(pubHex, message, params.signatureHex);
  }
  const secret = params.credential.upload_secret || '';
  if (!secret || !SHA256_HEX.test(params.signatureHex)) {
    return false;
  }
  const expectedSignature = await hmacSha256Hex(secret, message);
  return constantTimeEqual(params.signatureHex.toLowerCase(), expectedSignature.toLowerCase());
}

export async function verifyEd25519Hex(
  publicKeyHex: string,
  message: string,
  signatureHex: string,
): Promise<boolean> {
  try {
    const pubBytes = hexToBytes(publicKeyHex);
    const sigBytes = hexToBytes(signatureHex);
    const key = await crypto.subtle.importKey(
      'raw',
      pubBytes,
      { name: 'Ed25519' },
      false,
      ['verify'],
    );
    return await crypto.subtle.verify(
      'Ed25519',
      key,
      sigBytes,
      new TextEncoder().encode(message),
    );
  } catch (_err) {
    return false;
  }
}

export async function sha256Hex(value: string): Promise<string> {
  const data = new TextEncoder().encode(value);
  const hash = await crypto.subtle.digest('SHA-256', data);
  return bytesToHex(new Uint8Array(hash));
}

export async function hmacSha256Hex(secret: string, value: string): Promise<string> {
  const key = await crypto.subtle.importKey(
    'raw',
    new TextEncoder().encode(secret),
    { name: 'HMAC', hash: 'SHA-256' },
    false,
    ['sign'],
  );
  const signature = await crypto.subtle.sign('HMAC', key, new TextEncoder().encode(value));
  return bytesToHex(new Uint8Array(signature));
}

export function constantTimeEqual(left: string, right: string): boolean {
  if (left.length !== right.length) {
    return false;
  }
  let diff = 0;
  for (let i = 0; i < left.length; i += 1) {
    diff |= left.charCodeAt(i) ^ right.charCodeAt(i);
  }
  return diff === 0;
}

export function hexToBytes(hexStr: string): Uint8Array {
  const clean = hexStr.trim().toLowerCase();
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i += 1) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

export function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes)
    .map(byte => byte.toString(16).padStart(2, '0'))
    .join('');
}

function leadingZeroBits(bytes: Uint8Array): number {
  let count = 0;
  for (const byte of bytes) {
    if (byte === 0) {
      count += 8;
    } else {
      count += Math.clz32(byte) - 24;
      break;
    }
  }
  return count;
}
