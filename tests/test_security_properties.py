"""Hypothesis property-based security, privacy, Ed25519, Byzantine, and ETP1 tests."""

from __future__ import annotations

import json
import unittest

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from espresso_rl.application.upload_payloads import (
    DISALLOWED_FREE_TEXT_FIELDS,
    coarsen_upload_timestamp,
    comparison_upload_payload,
    pseudonymize_upload_identifier,
    recommendation_upload_payload,
    shot_upload_payload,
)
from espresso_rl.application.upload_validation import (
    MAX_UPLOAD_PAYLOAD_BYTES,
    sanitize_upload_payload,
    validate_upload_payload,
)
from espresso_rl.domain.community import PairwiseShotComparison
from espresso_rl.domain.ed25519 import (
    _L,
    public_key_from_seed,
    sign as ed25519_sign,
    solve_registration_pow,
    verify as ed25519_verify,
    verify_registration_pow,
)
from espresso_rl.domain.models import (
    Recommendation,
    RecommendationMode,
    RecommendationStatus,
    ShotRecord,
    ShotType,
)
from espresso_rl.domain.esp32_binary_codec import (
    decode_actor_bin,
    decode_h3_bin,
    encode_actor_bin,
    encode_h3_bin,
)
from espresso_rl.domain.neubay_policy import NeubayActorArtifact, PolicySafetyConfig, policy_obs_dim
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    PreferenceRewardArtifact,
)
from espresso_rl.domain.taste_goal import TasteGoal


class Ed25519AndPowSecurityTests(unittest.TestCase):
    def test_rfc8032_section_7_1_official_test_vectors(self) -> None:
        # RFC 8032 Section 7.1 TEST 1 (empty message)
        seed1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        pub1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        sig1 = bytes.fromhex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        )
        self.assertEqual(public_key_from_seed(seed1), pub1)
        self.assertEqual(ed25519_sign(seed1, b""), sig1)
        self.assertTrue(ed25519_verify(pub1, b"", sig1))

        # RFC 8032 Section 7.1 TEST 2 (1-byte message 0x72)
        seed2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
        pub2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
        sig2 = bytes.fromhex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        )
        self.assertEqual(public_key_from_seed(seed2), pub2)
        self.assertEqual(ed25519_sign(seed2, b"\x72"), sig2)
        self.assertTrue(ed25519_verify(pub2, b"\x72", sig2))

        # RFC 8032 Section 7.1 TEST 3 (2-byte message 0xaf82)
        seed3 = bytes.fromhex("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7")
        pub3 = bytes.fromhex("fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025")
        sig3 = bytes.fromhex(
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"
        )
        self.assertEqual(public_key_from_seed(seed3), pub3)
        self.assertEqual(ed25519_sign(seed3, b"\xaf\x82"), sig3)
        self.assertTrue(ed25519_verify(pub3, b"\xaf\x82", sig3))

        # Malleability rejection: adding L to S makes S >= L and MUST be rejected.
        s_int = int.from_bytes(sig1[32:], "little")
        malleated = sig1[:32] + (s_int + _L).to_bytes(32, "little")
        self.assertFalse(ed25519_verify(pub1, b"", malleated))

    @settings(max_examples=25, deadline=None)
    @given(
        seed=st.binary(min_size=32, max_size=32),
        message=st.binary(min_size=1, max_size=256),
        flip_pos=st.integers(min_value=0, max_value=63),
    )
    def test_ed25519_property_roundtrip_and_tamper_rejection(
        self,
        seed: bytes,
        message: bytes,
        flip_pos: int,
    ) -> None:
        pub = public_key_from_seed(seed)
        sig = ed25519_sign(seed, message)
        self.assertTrue(ed25519_verify(pub, message, sig))

        # Flipping any bit in signature MUST fail verification.
        tampered_sig = bytearray(sig)
        tampered_sig[flip_pos] ^= 0x01
        self.assertFalse(ed25519_verify(pub, message, bytes(tampered_sig)))

        # Flipping a byte in message MUST fail verification.
        tampered_msg = bytearray(message)
        tampered_msg[0] ^= 0x80
        self.assertFalse(ed25519_verify(pub, bytes(tampered_msg), sig))

    @settings(max_examples=20, deadline=None)
    @given(
        pub=st.binary(min_size=32, max_size=32),
        ts=st.integers(min_value=1_700_000_000, max_value=1_900_000_000),
    )
    def test_registration_pow_property(self, pub: bytes, ts: int) -> None:
        pub_hex = pub.hex()
        nonce = solve_registration_pow(public_key_hex=pub_hex, timestamp=ts, difficulty_bits=8)
        self.assertTrue(verify_registration_pow(public_key_hex=pub_hex, timestamp=ts, nonce=nonce, difficulty_bits=8))
        self.assertFalse(
            verify_registration_pow(public_key_hex=pub_hex, timestamp=ts + 1, nonce=nonce, difficulty_bits=16)
            and verify_registration_pow(public_key_hex=pub_hex, timestamp=ts + 2, nonce=nonce, difficulty_bits=16)
        )


class EdgePrivacyMinimizationPropertyTests(unittest.TestCase):
    @settings(max_examples=40, deadline=None)
    @given(
        pii_token=st.text(
            alphabet=st.characters(min_codepoint=65, max_codepoint=122),
            min_size=8,
            max_size=24,
        ),
        ts=st.integers(min_value=1_700_000_000, max_value=1_790_000_000),
        delta_s=st.integers(min_value=0, max_value=7200),
    )
    def test_privacy_non_interference_strips_freetext_pseudonymizes_ids_and_coarsens_timestamps(
        self,
        pii_token: str,
        ts: int,
        delta_s: int,
    ) -> None:
        marker = f"PII_{pii_token}_SECRET"
        raw_machine = f"host-{marker}-AA:BB"
        raw_bean = f"bean-{marker}-home"
        raw_grinder = f"grinder-{marker}-kitchen"
        raw_profile_label = f"profile-{marker}<script>"
        raw_phase_name = f"phase-{marker}"
        raw_ref_label = f"ref-{marker}"
        raw_reason = f"reason-{marker}"

        profile = np.zeros((5, 100), dtype=np.float32)
        profile[0, :] = 9.0
        profile[1, :] = 9.0
        profile[2, :] = 1.8
        profile[3, :] = 1.8
        profile[4, :] = np.linspace(0.0, 36.0, 100, dtype=np.float32)

        shot = ShotRecord(
            shot_id="shot_priv_1",
            timestamp=ts,
            install_id="install_alpha",
            machine_id=raw_machine,
            machine_adapter="gaggimate",
            bean_context_id=raw_bean,
            grinder_context_id=raw_grinder,
            profile=profile,
            microns_per_step=12.5,
            dose_in_g=18.0,
            dose_target_g=18.0,
            beverage_out_g=36.0,
            brew_ratio=2.0,
            target_yield_g=36.0,
            target_ratio=2.0,
            shot_time_s=28.0,
            profile_temperature_c=93.0,
            final_phase_temperature_c=93.0,
            profile_label=raw_profile_label,
            final_phase_name=raw_phase_name,
            grinder_reference_label=raw_ref_label,
            shot_type=ShotType.ESPRESSO,
            created_at=ts,
            updated_at=ts + delta_s,
        )
        rec = Recommendation(
            recommendation_id="rec_priv_1",
            created_at=ts,
            updated_at=ts + delta_s,
            expires_at=ts + delta_s + 3600,
            install_id="install_alpha",
            machine_id=raw_machine,
            bean_context_id=raw_bean,
            grinder_context_id=raw_grinder,
            grind_delta_steps_from_current=1.0,
            grind_delta_um_from_current=12.5,
            projected_relative_step_from_reference=1.0,
            projected_relative_grind_um_from_reference=12.5,
            next_dose_g=18.0,
            target_yield_g=36.0,
            target_ratio=2.0,
            mode=RecommendationMode.CPBO_BEST_INCUMBENT,
            confidence=0.8,
            reason=raw_reason,
            status=RecommendationStatus.SHOWN,
            shown_count=1,
            source_shot_id="shot_priv_1",
            optimization_run_id="run_1",
            comparison_anchor_shot_id="shot_anchor",
            comparison_mode="best_incumbent",
            preference_feedback_required=True,
            grinder_reference_label=raw_ref_label,
            apply_error=f"err-{marker}",
        )
        comp = PairwiseShotComparison(
            comparison_id="cmp_priv_1",
            optimization_run_id="run_1",
            new_shot_id="shot_priv_1",
            anchor_shot_id="shot_anchor",
            label="new_better",
            comparison_mode="best_incumbent",
            created_at=ts + delta_s,
            install_id="install_alpha",
            machine_id=raw_machine,
            bean_context_id=raw_bean,
            grinder_context_id=raw_grinder,
        )

        shot_out = shot_upload_payload(shot)
        rec_out = recommendation_upload_payload(rec)
        cmp_out = comparison_upload_payload(comp)

        for payload in (shot_out, rec_out, cmp_out):
            # 1. Zero forbidden free-text keys present.
            for forbidden in DISALLOWED_FREE_TEXT_FIELDS:
                self.assertNotIn(forbidden, payload)
            # 2. Raw PII token never appears anywhere in serialized JSON.
            serialized = json.dumps(payload, sort_keys=True)
            self.assertNotIn(marker, serialized)
            self.assertLessEqual(len(serialized.encode("utf-8")), MAX_UPLOAD_PAYLOAD_BYTES)
            # 3. Passes strict minimized upload validation.
            val = validate_upload_payload(payload)
            self.assertTrue(val.ok, val.errors)
            # 4. Sanitizer preserves zero free-text fields.
            sanitized = sanitize_upload_payload(payload)
            for forbidden in DISALLOWED_FREE_TEXT_FIELDS:
                self.assertNotIn(forbidden, sanitized)

        # 5. Deterministic within install (joins preserved), unlinkable across installs.
        self.assertEqual(shot_out["machine_id"], cmp_out["machine_id"])
        self.assertEqual(shot_out["bean_context_id"], cmp_out["bean_context_id"])
        self.assertEqual(shot_out["grinder_context_id"], rec_out["grinder_context_id"])
        self.assertTrue(shot_out["machine_id"].startswith("ps_m_"))
        self.assertNotEqual(
            shot_out["machine_id"],
            pseudonymize_upload_identifier("install_beta", "m", raw_machine),
        )
        # Idempotent pseudonymization.
        self.assertEqual(
            pseudonymize_upload_identifier("install_alpha", "m", shot_out["machine_id"]),
            shot_out["machine_id"],
        )

        # 6. Timestamps coarsened to UTC hour boundaries and order-preserving.
        self.assertEqual(shot_out["timestamp"] % 3600, 0)
        self.assertEqual(rec_out["created_at"] % 3600, 0)
        self.assertLessEqual(rec_out["created_at"], rec_out["updated_at"])
        self.assertEqual(coarsen_upload_timestamp(ts), (ts // 3600) * 3600)


class SignedEsp32BinaryPropertyTests(unittest.TestCase):
    @settings(max_examples=20, deadline=None)
    @given(
        seed=st.binary(min_size=32, max_size=32),
        prior_strength=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
        local_prior_decay=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        corrupt_offset=st.integers(min_value=0, max_value=100_000),
    )
    def test_signed_esp32_h3_and_actor_binaries_reject_wrong_keys_unsigned_and_single_bit_flips(
        self,
        seed: bytes,
        prior_strength: float,
        local_prior_decay: float,
        corrupt_offset: int,
    ) -> None:
        pub = public_key_from_seed(seed)
        wrong_pub = public_key_from_seed(bytes([(seed[0] ^ 0xFF)]) + seed[1:])

        h, e = 8, 4
        h3 = PreferenceRewardArtifact(
            feature_median=tuple(0.0 for _ in range(REWARD_FEATURE_DIM)),
            feature_scale=tuple(1.0 for _ in range(REWARD_FEATURE_DIM)),
            g_lin=tuple(0.1 for _ in range(REWARD_FEATURE_DIM)),
            g_quad=tuple(-0.05 for _ in range(REWARD_FEATURE_DIM)),
            g_rel_quad=tuple(-0.02 for _ in range(REWARD_FEATURE_DIM)),
            phi_fc1_weight=tuple(tuple(0.01 for _ in range(2 * REWARD_FEATURE_DIM)) for _ in range(h)),
            phi_fc1_bias=tuple(0.0 for _ in range(h)),
            phi_ln_weight=tuple(1.0 for _ in range(h)),
            phi_ln_bias=tuple(0.0 for _ in range(h)),
            phi_fc2_weight=tuple(tuple(0.02 for _ in range(h)) for _ in range(e)),
            phi_fc2_bias=tuple(0.0 for _ in range(e)),
            log_lengthscale=0.0,
            kernel_weight=2.0,
            temperature=1.0,
            max_history_pairs=10,
            use_local_override=True,
            prior_strength=prior_strength,
            local_prior_decay=local_prior_decay,
        )
        signed_h3 = encode_h3_bin(h3, signing_seed=seed)
        unsigned_h3 = encode_h3_bin(h3)

        decoded_h3 = decode_h3_bin(signed_h3, public_key=pub, require_signature=True)
        self.assertTrue(decoded_h3.use_local_override)
        self.assertAlmostEqual(decoded_h3.prior_strength, prior_strength, places=5)
        self.assertAlmostEqual(decoded_h3.local_prior_decay, local_prior_decay, places=5)

        with self.assertRaises(ValueError):
            decode_h3_bin(unsigned_h3, public_key=pub, require_signature=True)
        with self.assertRaises(ValueError):
            decode_h3_bin(signed_h3, public_key=wrong_pub, require_signature=True)
        bad_h3 = bytearray(signed_h3)
        bad_h3[corrupt_offset % len(signed_h3)] ^= 0x01
        with self.assertRaises(ValueError):
            decode_h3_bin(bytes(bad_h3), public_key=pub, require_signature=True)

        obs_d = policy_obs_dim(e, dual_limit=True)
        shapes = NeubayActorArtifact.expected_weight_shapes(obs_d, 8, 8, skip_bean_context=True, dual_limit=True)
        weights = {k: np.zeros(sh, dtype=np.float32) for k, sh in shapes.items()}
        actor = NeubayActorArtifact(
            obs_dim=obs_d,
            h3_emb_dim=e,
            rnn_hidden_dim=8,
            mlp_hidden_dim=8,
            safety_config=PolicySafetyConfig(min_pressure_bar=0.5, max_flow_ml_s=8.0, max_yield_stop_g=85.0),
            weights=weights,
            skip_bean_context=True,
            dual_limit=True,
        )
        signed_act = encode_actor_bin(actor, signing_seed=seed)
        unsigned_act = encode_actor_bin(actor)
        decoded_act = decode_actor_bin(signed_act, public_key=pub, require_signature=True)
        self.assertTrue(decoded_act.dual_limit)
        self.assertEqual(decoded_act.action_dim, 4)

        with self.assertRaises(ValueError):
            decode_actor_bin(unsigned_act, public_key=pub, require_signature=True)
        with self.assertRaises(ValueError):
            decode_actor_bin(signed_act, public_key=wrong_pub, require_signature=True)
        bad_act = bytearray(signed_act)
        bad_act[corrupt_offset % len(signed_act)] ^= 0x01
        with self.assertRaises(ValueError):
            decode_actor_bin(bytes(bad_act), public_key=pub, require_signature=True)


if __name__ == "__main__":
    unittest.main()
