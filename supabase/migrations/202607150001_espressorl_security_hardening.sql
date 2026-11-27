-- EspressoRL community upload security, privacy, and least-privilege hardening.
--
-- 1. Support client-generated Ed25519 public keys with zero server-stored upload
--    secrets (while remaining backward compatible with existing legacy HMAC rows).
-- 2. Scrub legacy unsalted source_ip_hash values from raw_upload_queue and stop
--    storing IP hashes on queued uploads.
-- 3. Create a dedicated least-privilege role (`espressorl_public_ingest`) with
--    ZERO direct table privileges (no SELECT/INSERT/UPDATE/DELETE/TRUNCATE on
--    any table) and narrow, append-only SECURITY DEFINER RPCs for public Edge
--    Functions.

ALTER TABLE public.espressorl_upload_credentials
    ADD COLUMN IF NOT EXISTS auth_scheme TEXT NOT NULL DEFAULT 'hmac';

ALTER TABLE public.espressorl_upload_credentials
    ADD COLUMN IF NOT EXISTS ed25519_public_key TEXT;

ALTER TABLE public.espressorl_upload_credentials
    ALTER COLUMN upload_secret DROP NOT NULL;

ALTER TABLE public.espressorl_upload_credentials
    DROP CONSTRAINT IF EXISTS espressorl_upload_credentials_upload_secret_check;

ALTER TABLE public.espressorl_upload_credentials
    DROP CONSTRAINT IF EXISTS espressorl_upload_credentials_auth_scheme_check;

ALTER TABLE public.espressorl_upload_credentials
    ADD CONSTRAINT espressorl_upload_credentials_auth_scheme_check
    CHECK (auth_scheme IN ('hmac', 'ed25519'));

ALTER TABLE public.espressorl_upload_credentials
    DROP CONSTRAINT IF EXISTS espressorl_upload_credentials_secret_or_pubkey_check;

ALTER TABLE public.espressorl_upload_credentials
    ADD CONSTRAINT espressorl_upload_credentials_secret_or_pubkey_check
    CHECK (
        (auth_scheme = 'hmac' AND upload_secret IS NOT NULL AND length(upload_secret) >= 32 AND ed25519_public_key IS NULL)
        OR
        (auth_scheme = 'ed25519' AND upload_secret IS NULL AND ed25519_public_key ~ '^[0-9a-f]{64}$')
    );

-- Privacy minimization: remove legacy unsalted IP digests from raw_upload_queue.
UPDATE public.raw_upload_queue
SET source_ip_hash = NULL
WHERE source_ip_hash IS NOT NULL;

COMMENT ON COLUMN public.raw_upload_queue.source_ip_hash IS
    'Deprecated: never populated. Rate limiting uses ephemeral daily rotating-pepper HMAC buckets only.';

-- Dedicated least-privilege role for public Edge Function database access.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'espressorl_public_ingest') THEN
        CREATE ROLE espressorl_public_ingest NOLOGIN NOINHERIT;
    END IF;
END
$$;

REVOKE ALL ON SCHEMA public FROM espressorl_public_ingest;
GRANT USAGE ON SCHEMA public TO espressorl_public_ingest;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM espressorl_public_ingest;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM espressorl_public_ingest;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA public FROM espressorl_public_ingest;

-- Narrow append-only SECURITY DEFINER RPCs for public Edge Functions.

CREATE OR REPLACE FUNCTION public.espressorl_register_install(
    p_install_id TEXT,
    p_upload_token_id TEXT,
    p_auth_scheme TEXT DEFAULT 'ed25519',
    p_ed25519_public_key TEXT DEFAULT NULL,
    p_upload_secret TEXT DEFAULT NULL
) RETURNS VOID
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
BEGIN
    IF p_auth_scheme NOT IN ('ed25519', 'hmac') THEN
        RAISE EXCEPTION 'unsupported auth_scheme';
    END IF;
    IF p_auth_scheme = 'ed25519' THEN
        IF p_upload_secret IS NOT NULL OR p_ed25519_public_key IS NULL OR p_ed25519_public_key !~ '^[0-9a-f]{64}$' THEN
            RAISE EXCEPTION 'ed25519 registration requires a 64-hex public key and no secret';
        END IF;
    ELSE
        IF p_ed25519_public_key IS NOT NULL OR p_upload_secret IS NULL OR length(p_upload_secret) < 32 THEN
            RAISE EXCEPTION 'hmac registration requires upload_secret >= 32 chars';
        END IF;
    END IF;

    INSERT INTO public.espressorl_upload_credentials (
        install_id,
        upload_token_id,
        auth_scheme,
        ed25519_public_key,
        upload_secret,
        community_upload_enabled
    ) VALUES (
        p_install_id,
        p_upload_token_id,
        p_auth_scheme,
        p_ed25519_public_key,
        p_upload_secret,
        TRUE
    );
END;
$$;

CREATE OR REPLACE FUNCTION public.espressorl_lookup_credential(
    p_install_id TEXT,
    p_upload_token_id TEXT
) RETURNS TABLE (
    auth_scheme TEXT,
    ed25519_public_key TEXT,
    upload_secret TEXT
)
LANGUAGE sql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
    SELECT c.auth_scheme, c.ed25519_public_key, c.upload_secret
    FROM public.espressorl_upload_credentials c
    WHERE c.install_id = p_install_id
      AND c.upload_token_id = p_upload_token_id
      AND c.community_upload_enabled = TRUE
      AND c.revoked_at IS NULL
    LIMIT 1;
$$;

CREATE OR REPLACE FUNCTION public.espressorl_rotate_credential(
    p_install_id TEXT,
    p_old_token_id TEXT,
    p_new_token_id TEXT,
    p_auth_scheme TEXT DEFAULT 'ed25519',
    p_ed25519_public_key TEXT DEFAULT NULL,
    p_upload_secret TEXT DEFAULT NULL
) RETURNS BOOLEAN
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    revoked_rows INTEGER;
BEGIN
    UPDATE public.espressorl_upload_credentials c
    SET revoked_at = now(),
        community_upload_enabled = FALSE,
        updated_at = now()
    WHERE c.install_id = p_install_id
      AND c.upload_token_id = p_old_token_id
      AND c.community_upload_enabled = TRUE
      AND c.revoked_at IS NULL;

    GET DIAGNOSTICS revoked_rows = ROW_COUNT;
    IF revoked_rows <> 1 THEN
        RETURN FALSE;
    END IF;

    INSERT INTO public.espressorl_upload_credentials (
        install_id,
        upload_token_id,
        auth_scheme,
        ed25519_public_key,
        upload_secret,
        community_upload_enabled
    ) VALUES (
        p_install_id,
        p_new_token_id,
        p_auth_scheme,
        p_ed25519_public_key,
        p_upload_secret,
        TRUE
    );
    RETURN TRUE;
END;
$$;

CREATE OR REPLACE FUNCTION public.espressorl_revoke_credential(
    p_install_id TEXT,
    p_upload_token_id TEXT
) RETURNS BOOLEAN
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    updated_rows INTEGER;
BEGIN
    UPDATE public.espressorl_upload_credentials c
    SET revoked_at = now(),
        community_upload_enabled = FALSE,
        updated_at = now()
    WHERE c.install_id = p_install_id
      AND c.upload_token_id = p_upload_token_id
      AND c.revoked_at IS NULL;

    GET DIAGNOSTICS updated_rows = ROW_COUNT;
    RETURN updated_rows = 1;
END;
$$;

CREATE OR REPLACE FUNCTION public.espressorl_check_upload_duplicate(
    p_install_id TEXT,
    p_upload_id TEXT,
    p_payload_hash TEXT
) RETURNS BOOLEAN
LANGUAGE sql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
    SELECT EXISTS (
        SELECT 1
        FROM public.raw_upload_queue q
        WHERE q.install_id = p_install_id
          AND q.upload_id = p_upload_id
          AND q.payload_hash = p_payload_hash
    );
$$;

CREATE OR REPLACE FUNCTION public.espressorl_enqueue_raw_upload(
    p_install_id TEXT,
    p_upload_id TEXT,
    p_upload_token_id TEXT,
    p_payload_hash TEXT,
    p_local_record_type TEXT,
    p_local_record_id TEXT,
    p_event_type TEXT,
    p_payload_json JSONB,
    p_client_timestamp BIGINT
) RETURNS TEXT
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
DECLARE
    inserted_rows INTEGER;
BEGIN
    IF p_local_record_type NOT IN ('shot', 'recommendation', 'comparison') THEN
        RAISE EXCEPTION 'unsupported local_record_type';
    END IF;
    IF p_event_type NOT IN ('shot_record', 'recommendation_record', 'comparison_record') THEN
        RAISE EXCEPTION 'unsupported event_type';
    END IF;
    IF p_payload_hash !~ '^[a-f0-9]{64}$' THEN
        RAISE EXCEPTION 'invalid payload_hash';
    END IF;

    -- Append-only for shots & comparisons; source_ip_hash is always NULL.
    IF p_local_record_type = 'recommendation' THEN
        INSERT INTO public.raw_upload_queue (
            install_id,
            upload_id,
            upload_token_id,
            payload_hash,
            local_record_type,
            local_record_id,
            event_type,
            payload_json,
            client_timestamp,
            status,
            mirror_error,
            mirror_claimed_by,
            mirror_claimed_at,
            mirror_claim_expires_at,
            mirror_completed_at,
            mirror_attempt_count,
            source_ip_hash,
            validation_summary
        ) VALUES (
            p_install_id,
            p_upload_id,
            p_upload_token_id,
            p_payload_hash,
            p_local_record_type,
            p_local_record_id,
            p_event_type,
            p_payload_json,
            p_client_timestamp,
            'queued',
            NULL,
            NULL,
            NULL,
            NULL,
            NULL,
            0,
            NULL,
            '{"initial_validation":"accepted"}'::jsonb
        )
        ON CONFLICT (install_id, upload_id) DO UPDATE SET
            upload_token_id = EXCLUDED.upload_token_id,
            payload_hash = EXCLUDED.payload_hash,
            payload_json = EXCLUDED.payload_json,
            client_timestamp = EXCLUDED.client_timestamp,
            status = 'queued',
            mirror_error = NULL,
            mirror_claimed_by = NULL,
            mirror_claimed_at = NULL,
            mirror_claim_expires_at = NULL,
            mirror_completed_at = NULL,
            mirror_attempt_count = 0,
            source_ip_hash = NULL,
            validation_summary = EXCLUDED.validation_summary
        WHERE public.raw_upload_queue.local_record_type = 'recommendation'
          AND public.raw_upload_queue.status = 'queued';
        RETURN 'queued';
    END IF;

    INSERT INTO public.raw_upload_queue (
        install_id,
        upload_id,
        upload_token_id,
        payload_hash,
        local_record_type,
        local_record_id,
        event_type,
        payload_json,
        client_timestamp,
        status,
        source_ip_hash,
        validation_summary
    ) VALUES (
        p_install_id,
        p_upload_id,
        p_upload_token_id,
        p_payload_hash,
        p_local_record_type,
        p_local_record_id,
        p_event_type,
        p_payload_json,
        p_client_timestamp,
        'queued',
        NULL,
        '{"initial_validation":"accepted"}'::jsonb
    )
    ON CONFLICT DO NOTHING;

    GET DIAGNOSTICS inserted_rows = ROW_COUNT;
    IF inserted_rows = 0 THEN
        RETURN 'duplicate';
    END IF;
    RETURN 'queued';
END;
$$;

CREATE OR REPLACE FUNCTION public.espressorl_search_grinder_catalog(
    p_query TEXT,
    p_limit INTEGER DEFAULT 8
) RETURNS TABLE (
    alias_name TEXT,
    normalized_alias TEXT,
    alias_confidence DOUBLE PRECISION,
    grinder_id TEXT,
    canonical_name TEXT,
    manufacturer TEXT,
    model TEXT,
    microns_per_step DOUBLE PRECISION,
    min_steps INTEGER,
    max_steps INTEGER,
    step_direction TEXT,
    grinder_confidence DOUBLE PRECISION,
    metadata_json JSONB
)
LANGUAGE sql
SECURITY DEFINER
SET search_path = public, pg_temp
AS $$
    SELECT
        a.alias_name,
        a.normalized_alias,
        a.confidence AS alias_confidence,
        g.grinder_id,
        g.canonical_name,
        g.manufacturer,
        g.model,
        g.microns_per_step,
        g.min_steps,
        g.max_steps,
        g.step_direction,
        g.confidence AS grinder_confidence,
        g.metadata_json
    FROM public.espressorl_grinder_aliases a
    INNER JOIN public.espressorl_grinder_catalog g
        ON g.grinder_id = a.grinder_id
    WHERE a.normalized_alias ILIKE '%' || p_query || '%'
    ORDER BY a.confidence DESC, g.confidence DESC
    LIMIT LEAST(GREATEST(p_limit, 1), 10);
$$;

-- Lock down all new functions from PUBLIC, anon, authenticated; grant ONLY narrow RPCs to espressorl_public_ingest.
REVOKE ALL ON FUNCTION public.espressorl_register_install(TEXT, TEXT, TEXT, TEXT, TEXT) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.espressorl_lookup_credential(TEXT, TEXT) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.espressorl_rotate_credential(TEXT, TEXT, TEXT, TEXT, TEXT, TEXT) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.espressorl_revoke_credential(TEXT, TEXT) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.espressorl_check_upload_duplicate(TEXT, TEXT, TEXT) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.espressorl_enqueue_raw_upload(TEXT, TEXT, TEXT, TEXT, TEXT, TEXT, TEXT, JSONB, BIGINT) FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.espressorl_search_grinder_catalog(TEXT, INTEGER) FROM PUBLIC, anon, authenticated;

-- Also explicitly revoke admin collector RPCs and all tables from espressorl_public_ingest.
REVOKE ALL ON FUNCTION public.espressorl_claim_raw_uploads(TEXT, INTEGER, INTEGER) FROM PUBLIC, anon, authenticated, espressorl_public_ingest;
REVOKE ALL ON FUNCTION public.espressorl_purge_raw_upload_queue(INTEGER, INTEGER, INTEGER) FROM PUBLIC, anon, authenticated, espressorl_public_ingest;

GRANT EXECUTE ON FUNCTION public.espressorl_consume_rate_limit(TEXT, TIMESTAMPTZ, INTEGER) TO espressorl_public_ingest;
GRANT EXECUTE ON FUNCTION public.espressorl_register_install(TEXT, TEXT, TEXT, TEXT, TEXT) TO espressorl_public_ingest;
GRANT EXECUTE ON FUNCTION public.espressorl_lookup_credential(TEXT, TEXT) TO espressorl_public_ingest;
GRANT EXECUTE ON FUNCTION public.espressorl_rotate_credential(TEXT, TEXT, TEXT, TEXT, TEXT, TEXT) TO espressorl_public_ingest;
GRANT EXECUTE ON FUNCTION public.espressorl_revoke_credential(TEXT, TEXT) TO espressorl_public_ingest;
GRANT EXECUTE ON FUNCTION public.espressorl_check_upload_duplicate(TEXT, TEXT, TEXT) TO espressorl_public_ingest;
GRANT EXECUTE ON FUNCTION public.espressorl_enqueue_raw_upload(TEXT, TEXT, TEXT, TEXT, TEXT, TEXT, TEXT, JSONB, BIGINT) TO espressorl_public_ingest;
GRANT EXECUTE ON FUNCTION public.espressorl_search_grinder_catalog(TEXT, INTEGER) TO espressorl_public_ingest;

-- Allow Supabase service_role (when present) to invoke RPCs without weakening anon/authenticated/public_ingest.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'service_role') THEN
        GRANT EXECUTE ON FUNCTION public.espressorl_register_install(TEXT, TEXT, TEXT, TEXT, TEXT) TO service_role;
        GRANT EXECUTE ON FUNCTION public.espressorl_lookup_credential(TEXT, TEXT) TO service_role;
        GRANT EXECUTE ON FUNCTION public.espressorl_rotate_credential(TEXT, TEXT, TEXT, TEXT, TEXT, TEXT) TO service_role;
        GRANT EXECUTE ON FUNCTION public.espressorl_revoke_credential(TEXT, TEXT) TO service_role;
        GRANT EXECUTE ON FUNCTION public.espressorl_check_upload_duplicate(TEXT, TEXT, TEXT) TO service_role;
        GRANT EXECUTE ON FUNCTION public.espressorl_enqueue_raw_upload(TEXT, TEXT, TEXT, TEXT, TEXT, TEXT, TEXT, JSONB, BIGINT) TO service_role;
        GRANT EXECUTE ON FUNCTION public.espressorl_search_grinder_catalog(TEXT, INTEGER) TO service_role;
    END IF;
END
$$;
