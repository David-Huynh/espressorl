"""Static and live PostgreSQL Row-Level Security (RLS) & least-privilege tests.

- Static SQL policy checks always run offline without a database server.
- Live PostgreSQL RLS enforcement tests run automatically when
  ``ESPRESSORL_TEST_POSTGRES_DSN`` is set, applying every Supabase migration
  in an isolated scratch database and proving at the Postgres engine level
  that `anon`, `authenticated`, and `espressorl_public_ingest` cannot read,
  modify, or wipe community tables.
"""

from __future__ import annotations

import json
import os
import re
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS_DIR = ROOT / "supabase" / "migrations"


class SupabaseSqlSecurityPolicyTests(unittest.TestCase):
    def _all_migration_sql(self) -> str:
        files = sorted(MIGRATIONS_DIR.glob("*.sql"))
        self.assertGreaterEqual(len(files), 5)
        return "\n\n".join(path.read_text(encoding="utf-8") for path in files)

    def test_every_active_public_table_enables_rls_and_revokes_public_roles(self) -> None:
        sql = self._all_migration_sql()
        created = set(re.findall(r"CREATE TABLE IF NOT EXISTS\s+public\.([a-z0-9_]+)", sql, flags=re.I))
        dropped = set(re.findall(r"DROP TABLE IF EXISTS\s+public\.([a-z0-9_]+)", sql, flags=re.I))
        active_tables = sorted(created - dropped)
        self.assertGreaterEqual(len(active_tables), 6)

        for table in active_tables:
            self.assertRegex(
                sql,
                rf"ALTER TABLE\s+public\.{table}\s+ENABLE ROW LEVEL SECURITY",
                f"Table {table} is missing ENABLE ROW LEVEL SECURITY",
            )
            self.assertRegex(
                sql,
                rf"REVOKE ALL ON\s+public\.{table}\s+FROM\s+anon,\s*authenticated",
                f"Table {table} is missing REVOKE ALL FROM anon, authenticated",
            )

    def test_public_ingest_role_has_zero_direct_table_grants_and_no_admin_rpcs(self) -> None:
        hardening = (MIGRATIONS_DIR / "202607150001_espressorl_security_hardening.sql").read_text(encoding="utf-8")
        self.assertIn("CREATE ROLE espressorl_public_ingest NOLOGIN NOINHERIT", hardening)
        self.assertIn("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM espressorl_public_ingest", hardening)
        self.assertIn(
            "REVOKE ALL ON FUNCTION public.espressorl_claim_raw_uploads(TEXT, INTEGER, INTEGER) "
            "FROM PUBLIC, anon, authenticated, espressorl_public_ingest",
            hardening,
        )
        self.assertIn(
            "REVOKE ALL ON FUNCTION public.espressorl_purge_raw_upload_queue(INTEGER, INTEGER, INTEGER) "
            "FROM PUBLIC, anon, authenticated, espressorl_public_ingest",
            hardening,
        )
        self.assertNotIn("GRANT DELETE", hardening.upper())
        self.assertNotIn("GRANT TRUNCATE", hardening.upper())
        self.assertNotIn("GRANT UPDATE", hardening.upper())
        self.assertIn("SET search_path = public, pg_temp", hardening)
        self.assertIn("auth_scheme = 'ed25519' AND upload_secret IS NULL", hardening)


@unittest.skipUnless(
    bool(os.environ.get("ESPRESSORL_TEST_POSTGRES_DSN", "").strip()),
    "Set ESPRESSORL_TEST_POSTGRES_DSN to execute live PostgreSQL RLS enforcement tests",
)
class LivePostgresRlsEnforcementTests(unittest.TestCase):
    def setUp(self) -> None:
        import psycopg

        self._psycopg = psycopg
        self._admin_dsn = os.environ["ESPRESSORL_TEST_POSTGRES_DSN"].strip()
        self._test_db = f"espressorl_rls_{uuid.uuid4().hex[:12]}"

        with psycopg.connect(self._admin_dsn, autocommit=True) as conn:
            for role_name in ("anon", "authenticated", "service_role"):
                conn.execute(
                    f"DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role_name}') "
                    f"THEN CREATE ROLE {role_name} NOLOGIN NOINHERIT; END IF; END $$;"
                )
            conn.execute(f"CREATE DATABASE {self._test_db}")

        # Swap database name in DSN cleanly.
        base_dsn = re.sub(r"/[^/?]+(\?.*)?$", f"/{self._test_db}\\1", self._admin_dsn)
        self._db_dsn = base_dsn

        with psycopg.connect(self._db_dsn, autocommit=True) as conn:
            for mig in sorted(MIGRATIONS_DIR.glob("*.sql")):
                conn.execute(mig.read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        with self._psycopg.connect(self._admin_dsn, autocommit=True) as conn:
            conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                (self._test_db,),
            )
            conn.execute(f"DROP DATABASE IF EXISTS {self._test_db}")

    def test_anon_and_authenticated_cannot_read_write_wipe_or_execute_any_rpc(self) -> None:
        tables = (
            "raw_upload_queue",
            "espressorl_upload_credentials",
            "espressorl_ingest_rate_counters",
            "espressorl_abuse_events",
            "espressorl_grinder_catalog",
            "espressorl_grinder_aliases",
        )
        for role in ("anon", "authenticated"):
            with self._psycopg.connect(self._db_dsn, autocommit=False) as conn:
                conn.execute(f"SET LOCAL ROLE {role}")
                for table in tables:
                    for stmt in (
                        f"SELECT * FROM public.{table} LIMIT 1",
                        f"DELETE FROM public.{table}",
                    ):
                        with self.assertRaises(self._psycopg.errors.InsufficientPrivilege, msg=f"{role}: {stmt}"):
                            conn.execute("SAVEPOINT sp")
                            try:
                                conn.execute(stmt)
                            finally:
                                conn.execute("ROLLBACK TO SAVEPOINT sp")
                for rpc in (
                    "SELECT public.espressorl_lookup_credential('i', 't')",
                    "SELECT public.espressorl_enqueue_raw_upload('i','u','t','aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa','shot','s','shot_record','{}'::jsonb,1700000000)",
                    "SELECT public.espressorl_claim_raw_uploads('admin', 10, 60)",
                    "SELECT public.espressorl_purge_raw_upload_queue(1, 1, 1)",
                ):
                    with self.assertRaises(self._psycopg.errors.InsufficientPrivilege, msg=f"{role}: {rpc}"):
                        conn.execute("SAVEPOINT sp")
                        try:
                            conn.execute(rpc)
                        finally:
                            conn.execute("ROLLBACK TO SAVEPOINT sp")
                conn.rollback()

    def test_public_ingest_role_is_strictly_append_only_and_cannot_delete_wipe_or_read_tables(self) -> None:
        pub_hex = "a" * 64
        payload_hash = "b" * 64
        install_id = "inst-rls-1"
        token_id = "tok-rls-1"

        with self._psycopg.connect(self._db_dsn, autocommit=False) as conn:
            conn.execute("SET LOCAL ROLE espressorl_public_ingest")

            # 1. Allowed: register Ed25519 credential with NULL secret via RPC.
            conn.execute(
                "SELECT public.espressorl_register_install(%s, %s, 'ed25519', %s, NULL)",
                (install_id, token_id, pub_hex),
            )
            row = conn.execute(
                "SELECT auth_scheme, ed25519_public_key, upload_secret FROM public.espressorl_lookup_credential(%s, %s)",
                (install_id, token_id),
            ).fetchone()
            self.assertEqual(row, ("ed25519", pub_hex, None))

            # 2. Allowed: append-only shot enqueue + idempotent duplicate detection.
            status1 = conn.execute(
                "SELECT public.espressorl_enqueue_raw_upload(%s, %s, %s, %s, 'shot', 'shot_1', 'shot_record', %s::jsonb, 1780000000)",
                (install_id, "up_1", token_id, payload_hash, json.dumps({"shot_id": "shot_1"})),
            ).fetchone()[0]
            self.assertEqual(status1, "queued")

            is_dup = conn.execute(
                "SELECT public.espressorl_check_upload_duplicate(%s, %s, %s)",
                (install_id, "up_1", payload_hash),
            ).fetchone()[0]
            self.assertTrue(is_dup)

            status2 = conn.execute(
                "SELECT public.espressorl_enqueue_raw_upload(%s, %s, %s, %s, 'shot', 'shot_1', 'shot_record', %s::jsonb, 1780000000)",
                (install_id, "up_1", token_id, payload_hash, json.dumps({"shot_id": "tampered"})),
            ).fetchone()[0]
            self.assertEqual(status2, "duplicate")

            # 3. Allowed: rate limit & grinder search RPCs.
            ok_rate = conn.execute(
                "SELECT public.espressorl_consume_rate_limit('test-scope', now(), 2)"
            ).fetchone()[0]
            self.assertTrue(ok_rate)
            grinders = conn.execute("SELECT * FROM public.espressorl_search_grinder_catalog('df64', 5)").fetchall()
            self.assertGreaterEqual(len(grinders), 1)

            # 4. Forbidden: direct SELECT, UPDATE, DELETE, TRUNCATE on ANY table, or admin RPCs!
            forbidden_statements = (
                "SELECT * FROM public.raw_upload_queue",
                "DELETE FROM public.raw_upload_queue",
                "TRUNCATE public.raw_upload_queue",
                "UPDATE public.raw_upload_queue SET status = 'rejected'",
                "SELECT * FROM public.espressorl_upload_credentials",
                "DELETE FROM public.espressorl_upload_credentials",
                "SELECT * FROM public.espressorl_abuse_events",
                "INSERT INTO public.espressorl_abuse_events (reason) VALUES ('spam')",
                "SELECT * FROM public.espressorl_claim_raw_uploads('evil', 10, 60)",
                "SELECT public.espressorl_purge_raw_upload_queue(1, 1, 1)",
            )
            for stmt in forbidden_statements:
                with self.assertRaises(self._psycopg.errors.InsufficientPrivilege, msg=stmt):
                    conn.execute("SAVEPOINT sp")
                    try:
                        conn.execute(stmt)
                    finally:
                        conn.execute("ROLLBACK TO SAVEPOINT sp")
            conn.commit()

        # Verify as admin that shot payload was NOT overwritten and source_ip_hash is NULL!
        with self._psycopg.connect(self._db_dsn, autocommit=True) as conn:
            stored = conn.execute(
                "SELECT payload_json, source_ip_hash FROM public.raw_upload_queue WHERE install_id=%s AND upload_id=%s",
                (install_id, "up_1"),
            ).fetchone()
            self.assertEqual(stored[0], {"shot_id": "shot_1"})
            self.assertIsNone(stored[1])


if __name__ == "__main__":
    unittest.main()
