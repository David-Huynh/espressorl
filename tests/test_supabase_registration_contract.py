from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTER_FUNCTION = ROOT / "supabase" / "functions" / "espresso-rl-register" / "index.ts"
SHARED_SECURITY = ROOT / "supabase" / "functions" / "_shared" / "security.ts"
CONFIG = ROOT / "supabase" / "config.toml"


class SupabaseRegistrationContractTests(unittest.TestCase):
    def test_registration_function_disables_platform_jwt_check_for_signed_actions(self) -> None:
        config = CONFIG.read_text()

        self.assertIn("[functions.espresso-rl-register]", config)
        self.assertIn("verify_jwt = false", config)

    def test_registration_function_enforces_ed25519_pow_and_append_only_rpcs(self) -> None:
        source = REGISTER_FUNCTION.read_text()
        shared = SHARED_SECURITY.read_text()

        self.assertIn("createPublicIngestClient()", source)
        self.assertIn("action === 'register'", source)
        self.assertIn("action === 'rotate'", source)
        self.assertIn("action === 'revoke'", source)
        self.assertIn("verifyRegistrationPow", source)
        self.assertIn("ed25519_public_key", source)
        self.assertIn("espressorl_register_install", source)
        self.assertIn("espressorl_rotate_credential", source)
        self.assertIn("espressorl_revoke_credential", source)
        self.assertIn("p_upload_secret: null", source)
        self.assertIn("crypto.randomUUID()", source)
        self.assertIn("MAX_REGISTER_BODY_BYTES", source)
        self.assertNotIn(".from('espressorl_upload_credentials')", source)
        self.assertNotIn(".from('espressorl_abuse_events')", source)
        self.assertIn("ESPRESSORL_PUBLIC_INGEST_KEY", shared)

    def test_rotation_and_revoke_require_signed_existing_credentials_on_raw_body(self) -> None:
        source = REGISTER_FUNCTION.read_text()
        shared = SHARED_SECURITY.read_text()

        self.assertIn("requireSignedCredential", source)
        self.assertIn("x-espressorl-install-id", source)
        self.assertIn("x-espressorl-token-id", source)
        self.assertIn("x-espressorl-auth-scheme", source)
        self.assertIn("x-espressorl-signature", source)
        self.assertIn("verifyCredentialSignature", source)
        self.assertIn("espressorl_lookup_credential", source)
        self.assertIn("unknown or revoked upload credential", source)
        self.assertIn("verifyEd25519Hex", shared)
        self.assertIn("constantTimeEqual", shared)

    def test_registration_is_rate_limited_by_rotating_pepper_trusted_ip(self) -> None:
        source = REGISTER_FUNCTION.read_text()
        shared = SHARED_SECURITY.read_text()

        self.assertIn("consumeRegistrationRateLimits", source)
        self.assertIn("rotatingPepperIpDigest", source)
        self.assertIn("registration-ip:", source)
        self.assertIn("espressorl_consume_rate_limit", source)
        self.assertIn("ESPRESSORL_IP_PEPPER", shared)


if __name__ == "__main__":
    unittest.main()
