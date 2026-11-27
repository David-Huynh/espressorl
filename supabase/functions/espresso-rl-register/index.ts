import { serve } from 'https://deno.land/std@0.224.0/http/server.ts';
import {
  ED25519_PUBKEY_HEX,
  JsonRecord,
  MAX_REGISTER_BODY_BYTES,
  createPublicIngestClient,
  logSecurityEvent,
  readBoundedText,
  rotatingPepperIpDigest,
  verifyCredentialSignature,
  verifyRegistrationPow,
} from '../_shared/security.ts';

const REGISTRATION_IP_MINUTE_LIMIT = 5;
const REGISTRATION_IP_DAY_LIMIT = 25;
const MAX_CLOCK_SKEW_S = 15 * 60;

serve(async request => {
  if (request.method !== 'POST') {
    return jsonResponse(405, { error: 'method not allowed' });
  }

  const supabase = createPublicIngestClient();
  if (!supabase) {
    return jsonResponse(500, { error: 'registration service is not configured' });
  }

  const bounded = await readBoundedText(request, MAX_REGISTER_BODY_BYTES);
  if (!bounded.ok) {
    logSecurityEvent({ endpoint: 'espresso-rl-register', reason: 'payload_too_large' });
    return jsonResponse(bounded.status, { error: bounded.error });
  }
  const rawBody = bounded.text;

  let body: JsonRecord;
  try {
    body = JSON.parse(rawBody);
  } catch (_error) {
    return jsonResponse(400, { error: 'invalid JSON payload' });
  }
  if (!body || Array.isArray(body) || typeof body !== 'object') {
    return jsonResponse(400, { error: 'invalid JSON payload' });
  }

  const action = String(body.action || '');
  if (action === 'register') {
    return registerInstall(supabase, request, body);
  }
  if (action === 'rotate') {
    return rotateCredentials(supabase, request, rawBody, body);
  }
  if (action === 'revoke') {
    return revokeCredentials(supabase, request, rawBody);
  }
  return jsonResponse(400, { error: 'unsupported action' });
});

async function registerInstall(
  supabase: NonNullable<ReturnType<typeof createPublicIngestClient>>,
  request: Request,
  body: JsonRecord,
): Promise<Response> {
  const sourceIpHash = await rotatingPepperIpDigest(request, 'register');
  const rateOk = await consumeRegistrationRateLimits(supabase, sourceIpHash);
  if (!rateOk) {
    logSecurityEvent({ endpoint: 'espresso-rl-register', reason: 'registration_rate_limited' });
    return jsonResponse(429, { error: 'rate limit exceeded' });
  }

  const requestedScheme = String(body.auth_scheme || 'ed25519').trim().toLowerCase();
  if (requestedScheme !== 'ed25519') {
    logSecurityEvent({ endpoint: 'espresso-rl-register', reason: 'unsupported_auth_scheme' });
    return jsonResponse(400, { error: 'ed25519 public key registration is required' });
  }

  const publicKeyHex = String(body.ed25519_public_key || '').trim().toLowerCase();
  const powTimestamp = Number(body.pow_timestamp);
  const powNonce = String(body.pow_nonce || '');
  const now = Math.floor(Date.now() / 1000);
  if (!ED25519_PUBKEY_HEX.test(publicKeyHex)) {
    return jsonResponse(400, { error: 'ed25519_public_key must be a 64-character hex public key' });
  }
  if (!Number.isInteger(powTimestamp) || Math.abs(now - powTimestamp) > MAX_CLOCK_SKEW_S) {
    return jsonResponse(400, { error: 'pow_timestamp out of range' });
  }
  if (!(await verifyRegistrationPow(publicKeyHex, powTimestamp, powNonce))) {
    logSecurityEvent({ endpoint: 'espresso-rl-register', reason: 'invalid_registration_pow' });
    return jsonResponse(400, { error: 'invalid registration proof of work' });
  }

  const installId = crypto.randomUUID();
  const tokenId = crypto.randomUUID();
  const { error } = await supabase.rpc('espressorl_register_install', {
    p_install_id: installId,
    p_upload_token_id: tokenId,
    p_auth_scheme: 'ed25519',
    p_ed25519_public_key: publicKeyHex,
    p_upload_secret: null,
  });
  if (error) {
    logSecurityEvent({
      endpoint: 'espresso-rl-register',
      reason: 'registration_insert_failed',
      detail: { code: error.code },
    });
    return jsonResponse(500, { error: 'failed to register install' });
  }

  return jsonResponse(201, {
    install_id: installId,
    upload_token_id: tokenId,
    auth_scheme: 'ed25519',
    ed25519_public_key: publicKeyHex,
  });
}

async function rotateCredentials(
  supabase: NonNullable<ReturnType<typeof createPublicIngestClient>>,
  request: Request,
  rawBody: string,
  body: JsonRecord,
): Promise<Response> {
  const sourceIpHash = await rotatingPepperIpDigest(request, 'register');
  if (!(await consumeRegistrationRateLimits(supabase, sourceIpHash))) {
    logSecurityEvent({ endpoint: 'espresso-rl-register', reason: 'rotation_rate_limited' });
    return jsonResponse(429, { error: 'rate limit exceeded' });
  }

  const current = await requireSignedCredential(supabase, request, rawBody);
  if (!current.ok) {
    return current.response;
  }

  const newPublicKeyHex = String(body.ed25519_public_key || '').trim().toLowerCase();
  if (!ED25519_PUBKEY_HEX.test(newPublicKeyHex)) {
    return jsonResponse(400, { error: 'ed25519_public_key is required for key rotation' });
  }

  const newTokenId = crypto.randomUUID();
  const { data, error } = await supabase.rpc('espressorl_rotate_credential', {
    p_install_id: current.installId,
    p_old_token_id: current.tokenId,
    p_new_token_id: newTokenId,
    p_auth_scheme: 'ed25519',
    p_ed25519_public_key: newPublicKeyHex,
    p_upload_secret: null,
  });
  if (error || data !== true) {
    return jsonResponse(500, { error: 'failed to rotate upload credential' });
  }

  return jsonResponse(200, {
    install_id: current.installId,
    upload_token_id: newTokenId,
    auth_scheme: 'ed25519',
    ed25519_public_key: newPublicKeyHex,
  });
}

async function revokeCredentials(
  supabase: NonNullable<ReturnType<typeof createPublicIngestClient>>,
  request: Request,
  rawBody: string,
): Promise<Response> {
  const sourceIpHash = await rotatingPepperIpDigest(request, 'register');
  if (!(await consumeRegistrationRateLimits(supabase, sourceIpHash))) {
    logSecurityEvent({ endpoint: 'espresso-rl-register', reason: 'revoke_rate_limited' });
    return jsonResponse(429, { error: 'rate limit exceeded' });
  }

  const current = await requireSignedCredential(supabase, request, rawBody);
  if (!current.ok) {
    return current.response;
  }

  const { data, error } = await supabase.rpc('espressorl_revoke_credential', {
    p_install_id: current.installId,
    p_upload_token_id: current.tokenId,
  });
  if (error || data !== true) {
    return jsonResponse(500, { error: 'failed to revoke upload credential' });
  }
  return jsonResponse(200, { status: 'revoked' });
}

async function requireSignedCredential(
  supabase: NonNullable<ReturnType<typeof createPublicIngestClient>>,
  request: Request,
  rawBody: string,
): Promise<
  | { ok: true; installId: string; tokenId: string }
  | { ok: false; response: Response }
> {
  const installId = header(request, 'x-espressorl-install-id');
  const tokenId = header(request, 'x-espressorl-token-id');
  const timestampText = header(request, 'x-espressorl-timestamp');
  const signature = header(request, 'x-espressorl-signature');
  const authSchemeHeader = header(request, 'x-espressorl-auth-scheme');
  if (!installId || !timestampText || !signature) {
    logSecurityEvent({ endpoint: 'espresso-rl-register', installId, reason: 'credential_action_missing_headers' });
    return { ok: false, response: jsonResponse(400, { error: 'missing signed credential headers' }) };
  }

  const timestamp = Number(timestampText);
  const now = Math.floor(Date.now() / 1000);
  if (!Number.isInteger(timestamp) || Math.abs(now - timestamp) > MAX_CLOCK_SKEW_S) {
    logSecurityEvent({ endpoint: 'espresso-rl-register', installId, reason: 'credential_action_timestamp_out_of_range' });
    return { ok: false, response: jsonResponse(400, { error: 'timestamp out of range' }) };
  }

  const { data, error } = await supabase.rpc('espressorl_lookup_credential', {
    p_install_id: installId,
    p_upload_token_id: tokenId,
  });
  const credential = Array.isArray(data) ? data[0] : data;
  if (error || !credential) {
    logSecurityEvent({ endpoint: 'espresso-rl-register', installId, reason: 'credential_action_unknown_or_revoked' });
    return { ok: false, response: jsonResponse(403, { error: 'unknown or revoked upload credential' }) };
  }

  const sigOk = await verifyCredentialSignature({
    credential,
    authSchemeHeader,
    timestampText,
    body: rawBody,
    signatureHex: signature,
  });
  if (!sigOk) {
    logSecurityEvent({ endpoint: 'espresso-rl-register', installId, reason: 'credential_action_invalid_signature' });
    return { ok: false, response: jsonResponse(403, { error: 'invalid signature' }) };
  }
  return { ok: true, installId, tokenId };
}

async function consumeRegistrationRateLimits(
  supabase: NonNullable<ReturnType<typeof createPublicIngestClient>>,
  sourceIpHash: string,
): Promise<boolean> {
  const now = new Date();
  const minuteBucket = new Date(Math.floor(now.getTime() / 60_000) * 60_000).toISOString();
  const dayBucket = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate())).toISOString();
  const checks = [
    [`registration-ip:${sourceIpHash}:minute`, minuteBucket, REGISTRATION_IP_MINUTE_LIMIT],
    [`registration-ip:${sourceIpHash}:day`, dayBucket, REGISTRATION_IP_DAY_LIMIT],
  ];
  for (const [scope, bucket, limit] of checks) {
    const { data, error } = await supabase.rpc('espressorl_consume_rate_limit', {
      p_scope: scope,
      p_bucket_start: bucket,
      p_limit: limit,
    });
    if (error || data !== true) {
      return false;
    }
  }
  return true;
}

function header(request: Request, name: string): string {
  return request.headers.get(name)?.trim() || '';
}

function jsonResponse(status: number, body: JsonRecord): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'content-type': 'application/json' },
  });
}
