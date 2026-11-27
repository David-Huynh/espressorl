from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from espresso_rl.adapters.supabase_credentials import (
    HttpResponse,
    JsonCommunityCredentialStore,
    SupabaseCredentialRegistrar,
    SupabaseCredentialRegistrarConfig,
)
from espresso_rl.application.community_credentials import CommunityCredentialService
from espresso_rl import config as config_module
from espresso_rl.config import Config
from espresso_rl.domain.community import CommunityUploadCredentials
from espresso_rl.main import maybe_resolve_community_upload_credentials


class CommunityCredentialTests(unittest.TestCase):
    def test_config_accepts_micron_only_initial_grind(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            options_path = Path(tmp) / "options.json"
            data_dir = Path(tmp) / "data"
            options_path.write_text(
                json.dumps(
                    {
                        "mqtt_host": "localhost",
                        "microns_per_step": 12.5,
                        "initial_relative_grind_steps_from_reference": None,
                        "initial_relative_grind_um_from_reference": 525.0,
                    }
                )
            )
            original_options_path = config_module._OPTIONS_PATH
            original_data_dir = config_module._DATA_DIR
            config_module._OPTIONS_PATH = options_path
            config_module._DATA_DIR = data_dir
            try:
                config = Config.load()
            finally:
                config_module._OPTIONS_PATH = original_options_path
                config_module._DATA_DIR = original_data_dir

        self.assertEqual(config.initial_relative_grind_steps_from_reference, 42.0)
        self.assertEqual(config.initial_relative_grind_um_from_reference, 525.0)

    def test_service_prefers_configured_credentials_without_registering(self) -> None:
        store = FakeCredentialStore()
        registrar = FakeCredentialRegistrar()
        configured = CommunityUploadCredentials(
            install_id="configured_install",
            upload_token_id="configured_token",
            upload_secret="c" * 32,
        )

        resolved = CommunityCredentialService(store, registrar).resolve_for_upload(configured)

        self.assertEqual(resolved, configured)
        self.assertEqual(registrar.registered, 0)
        self.assertIsNone(store.saved)

    def test_service_registers_and_stores_when_no_credentials_exist(self) -> None:
        store = FakeCredentialStore()
        registrar = FakeCredentialRegistrar()

        resolved = CommunityCredentialService(store, registrar).resolve_for_upload()

        self.assertEqual(resolved.install_id, "registered_install")  # type: ignore[union-attr]
        self.assertEqual(registrar.registered, 1)
        self.assertEqual(store.saved, resolved)

    def test_json_credential_store_round_trips_without_logging_secret(self) -> None:
        credentials = CommunityUploadCredentials(
            install_id="install_1",
            upload_token_id="token_1",
            upload_secret="s" * 32,
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonCommunityCredentialStore(Path(tmp) / "credentials.json")
            store.save(credentials)

            self.assertEqual(store.load(), credentials)
            mode = (Path(tmp) / "credentials.json").stat().st_mode & 0o777
            if os.name != "nt":
                self.assertEqual(mode, 0o600)

    def test_supabase_registrar_registers_rotates_and_revokes(self) -> None:
        calls = []

        def transport(req, timeout_s):
            calls.append(req)
            if len(calls) == 1:
                self.assertNotIn("x-espressorl-signature", {k.lower(): v for k, v in req.headers.items()})
                return HttpResponse(
                    201,
                    json.dumps(
                        {
                            "install_id": "install_1",
                            "upload_token_id": "token_1",
                            "upload_secret": "s" * 32,
                        }
                    ),
                )
            if len(calls) == 2:
                headers = {k.lower(): v for k, v in req.headers.items()}
                self.assertEqual(headers["x-espressorl-install-id"], "install_1")
                self.assertEqual(headers["x-espressorl-token-id"], "token_1")
                self.assertIn("x-espressorl-signature", headers)
                return HttpResponse(
                    200,
                    json.dumps(
                        {
                            "install_id": "install_1",
                            "upload_token_id": "token_2",
                            "upload_secret": "r" * 32,
                        }
                    ),
                )
            return HttpResponse(200, json.dumps({"status": "revoked"}))

        registrar = SupabaseCredentialRegistrar(
            SupabaseCredentialRegistrarConfig(
                "https://example.invalid/functions/v1/espresso-rl-register",
                auth_scheme="hmac",
            ),
            transport=transport,
            clock=lambda: 123,
        )

        registered = registrar.register_install()
        rotated = registrar.rotate_credentials(registered)
        registrar.revoke_credentials(rotated)

        self.assertEqual(registered.install_id, "install_1")
        self.assertEqual(rotated.upload_token_id, "token_2")
        self.assertEqual(len(calls), 3)
        self.assertEqual(json.loads(calls[0].data.decode("utf-8")), {"action": "register"})  # type: ignore[union-attr]
        self.assertEqual(json.loads(calls[1].data.decode("utf-8")), {"action": "rotate"})  # type: ignore[union-attr]
        self.assertEqual(json.loads(calls[2].data.decode("utf-8")), {"action": "revoke"})  # type: ignore[union-attr]

    def test_supabase_registrar_ed25519_keygen_pow_and_zero_server_secret(self) -> None:
        from espresso_rl.domain.ed25519 import verify as ed25519_verify, verify_registration_pow

        calls = []
        registered_pub = ""

        def transport(req, timeout_s):
            nonlocal registered_pub
            calls.append(req)
            raw_body = req.data.decode("utf-8")  # type: ignore[union-attr]
            body = json.loads(raw_body)
            if len(calls) == 1:
                self.assertEqual(body["action"], "register")
                self.assertEqual(body["auth_scheme"], "ed25519")
                self.assertNotIn("ed25519_private_seed", body)
                self.assertTrue(
                    verify_registration_pow(
                        public_key_hex=body["ed25519_public_key"],
                        timestamp=body["pow_timestamp"],
                        nonce=body["pow_nonce"],
                        difficulty_bits=8,
                    )
                )
                registered_pub = body["ed25519_public_key"]
                return HttpResponse(
                    201,
                    json.dumps(
                        {
                            "install_id": "install_ed",
                            "upload_token_id": "token_ed_1",
                            "auth_scheme": "ed25519",
                            "ed25519_public_key": registered_pub,
                        }
                    ),
                )
            headers = {k.lower(): v for k, v in req.headers.items()}
            self.assertEqual(headers["x-espressorl-auth-scheme"], "ed25519")
            msg = f"{headers['x-espressorl-timestamp']}.{raw_body}".encode("utf-8")
            self.assertTrue(
                ed25519_verify(
                    bytes.fromhex(registered_pub),
                    msg,
                    bytes.fromhex(headers["x-espressorl-signature"]),
                )
            )
            if body["action"] == "rotate":
                registered_pub = body["ed25519_public_key"]
                return HttpResponse(
                    200,
                    json.dumps(
                        {
                            "install_id": "install_ed",
                            "upload_token_id": "token_ed_2",
                            "auth_scheme": "ed25519",
                            "ed25519_public_key": registered_pub,
                        }
                    ),
                )
            return HttpResponse(200, json.dumps({"status": "revoked"}))

        registrar = SupabaseCredentialRegistrar(
            SupabaseCredentialRegistrarConfig(
                "https://example.invalid/functions/v1/espresso-rl-register",
                auth_scheme="ed25519",
                pow_difficulty_bits=8,
            ),
            transport=transport,
            clock=lambda: 1_780_000_000,
        )
        creds = registrar.register_install()
        self.assertTrue(creds.is_ed25519)
        self.assertEqual(creds.upload_secret, "")
        self.assertEqual(len(creds.ed25519_private_seed), 64)
        rotated = registrar.rotate_credentials(creds)
        self.assertTrue(rotated.is_ed25519)
        self.assertNotEqual(rotated.ed25519_public_key, creds.ed25519_public_key)
        registrar.revoke_credentials(rotated)

        with tempfile.TemporaryDirectory() as tmp:
            store = JsonCommunityCredentialStore(Path(tmp) / "creds.json")
            store.save(rotated)
            self.assertEqual(store.load(), rotated)

    def test_public_config_resolves_stored_credentials_before_startup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonCommunityCredentialStore(Path(tmp) / "credentials.json")
            store.save(
                CommunityUploadCredentials(
                    install_id="stored_install",
                    upload_token_id="stored_token",
                    upload_secret="s" * 32,
                )
            )
            config = Config(
                mqtt_host="localhost",
                community_upload_enabled=True,
                data_dir=Path(tmp),
            )

            resolved = maybe_resolve_community_upload_credentials(config, store=store)

        self.assertEqual(resolved.install_id, "stored_install")  # type: ignore[union-attr]
        self.assertEqual(config.install_id, "stored_install")
        self.assertEqual(config.upload_token_id, "stored_token")
        self.assertEqual(config.upload_secret, "s" * 32)

    def test_admin_config_never_registers_credentials(self) -> None:
        registrar = FakeCredentialRegistrar()
        config = Config(
            mqtt_host="localhost",
            community_upload_enabled=True,
            deployment_role="admin",
            supabase_registration_url="https://example.invalid/functions/v1/espresso-rl-register",
        )

        resolved = maybe_resolve_community_upload_credentials(
            config,
            store=FakeCredentialStore(),
            registrar=registrar,
        )

        self.assertIsNone(resolved)
        self.assertEqual(registrar.registered, 0)

    def test_registration_failure_does_not_block_local_startup(self) -> None:
        config = Config(
            mqtt_host="localhost",
            community_upload_enabled=True,
            supabase_registration_url="https://example.invalid/functions/v1/espresso-rl-register",
        )

        resolved = maybe_resolve_community_upload_credentials(
            config,
            store=FakeCredentialStore(),
            registrar=FailingCredentialRegistrar(),
        )

        self.assertIsNone(resolved)
        self.assertEqual(config.upload_secret, "")


class FakeCredentialStore:
    def __init__(self) -> None:
        self.saved: CommunityUploadCredentials | None = None

    def load(self) -> CommunityUploadCredentials | None:
        return self.saved

    def save(self, credentials: CommunityUploadCredentials) -> None:
        self.saved = credentials

    def clear(self) -> None:
        self.saved = None


class FakeCredentialRegistrar:
    def __init__(self) -> None:
        self.registered = 0
        self.rotated = 0
        self.revoked = 0

    def register_install(self) -> CommunityUploadCredentials:
        self.registered += 1
        return CommunityUploadCredentials(
            install_id="registered_install",
            upload_token_id="registered_token",
            upload_secret="r" * 32,
        )

    def rotate_credentials(self, current: CommunityUploadCredentials) -> CommunityUploadCredentials:
        self.rotated += 1
        return CommunityUploadCredentials(
            install_id=current.install_id,
            upload_token_id="rotated_token",
            upload_secret="n" * 32,
        )

    def revoke_credentials(self, current: CommunityUploadCredentials) -> None:
        self.revoked += 1


class FailingCredentialRegistrar:
    def register_install(self) -> CommunityUploadCredentials:
        raise RuntimeError("registration failed")

    def rotate_credentials(self, current: CommunityUploadCredentials) -> CommunityUploadCredentials:
        raise RuntimeError("rotation failed")

    def revoke_credentials(self, current: CommunityUploadCredentials) -> None:
        raise RuntimeError("revoke failed")


if __name__ == "__main__":
    unittest.main()
