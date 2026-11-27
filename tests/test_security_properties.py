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
from espresso_rl.domain.taste_goal import TasteGoal
from espresso_rl.domain.trajectory_prior import (
    MAX_PRIOR_SCALE,
    TRAJECTORY_FEATURE_DIM,
    CommunityPreferencePair,
    CommunityTrajectoryShot,
    GoalPriorBucket,
    TrajectoryFeatures,
    TrajectoryTastePriorArtifact,
    decode_etp1,
    encode_etp1,
    evaluate_trajectory_prior,
    local_override_prior_weight,
    verify_etp1_signature,
)
from espresso_rl.optimizers.trajectory_taste_prior import (
    TrajectoryPriorTrainingConfig,
    train_trajectory_taste_prior,
)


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


class SignedEtp1AndByzantinePropertyTests(unittest.TestCase):
    @settings(max_examples=30, deadline=None)
    @given(
        seed=st.binary(min_size=32, max_size=32),
        prior_scale=st.floats(min_value=0.05, max_value=MAX_PRIOR_SCALE, allow_nan=False, allow_infinity=False),
        n_local=st.integers(min_value=0, max_value=100),
        corrupt_offset=st.integers(min_value=0, max_value=1000),
    )
    def test_signed_etp1_roundtrip_tamper_rejection_and_local_decay(
        self,
        seed: bytes,
        prior_scale: float,
        n_local: int,
        corrupt_offset: int,
    ) -> None:
        pub = public_key_from_seed(seed)
        wrong_pub = public_key_from_seed(bytes([(seed[0] ^ 0xFF)]) + seed[1:])
        bucket = GoalPriorBucket(
            goal_hash=0,
            goal_summary="Balanced",
            linear_weights=tuple(0.25 if i % 2 == 0 else -0.15 for i in range(TRAJECTORY_FEATURE_DIM)),
            quad_weights=tuple(-0.10 for _ in range(TRAJECTORY_FEATURE_DIM)),
            prior_scale=prior_scale,
            confidence=0.85,
            comparison_count=40,
            install_count=5,
        )
        artifact = TrajectoryTastePriorArtifact(
            created_at=1_780_000_000,
            approved=True,
            decay_comparisons=4.0,
            feature_mean=tuple(1.0 for _ in range(TRAJECTORY_FEATURE_DIM)),
            feature_scale=tuple(1.0 for _ in range(TRAJECTORY_FEATURE_DIM)),
            buckets=(bucket,),
        )
        signed_blob = encode_etp1(artifact, signing_private_seed=seed)
        unsigned_blob = encode_etp1(artifact)

        self.assertTrue(verify_etp1_signature(signed_blob, pub))
        self.assertFalse(verify_etp1_signature(signed_blob, wrong_pub))
        self.assertFalse(verify_etp1_signature(unsigned_blob, pub))

        decoded = decode_etp1(signed_blob, trusted_public_key=pub, require_signature=True)
        self.assertTrue(decoded.approved)
        self.assertEqual(len(decoded.buckets), 1)

        with self.assertRaises(ValueError):
            decode_etp1(unsigned_blob, trusted_public_key=pub, require_signature=True)
        with self.assertRaises(ValueError):
            decode_etp1(signed_blob, trusted_public_key=wrong_pub, require_signature=True)

        # Single bit flip anywhere in signed blob MUST fail decode_etp1.
        idx = corrupt_offset % len(signed_blob)
        bad = bytearray(signed_blob)
        bad[idx] ^= 0x01
        with self.assertRaises(ValueError):
            decode_etp1(bytes(bad), trusted_public_key=pub, require_signature=True)

        # Local override decay is strictly bounded <= 0.60 and monotonically non-increasing.
        w_n = local_override_prior_weight(prior_scale, n_local, 4.0)
        w_n1 = local_override_prior_weight(prior_scale, n_local + 1, 4.0)
        self.assertLessEqual(w_n, MAX_PRIOR_SCALE + 1e-12)
        self.assertGreaterEqual(w_n, w_n1)

    def test_byzantine_robust_aggregation_quarantines_coordinated_label_flipping_sybils(self) -> None:
        rng = np.random.default_rng(1234)
        goal = TasteGoal.balanced()

        def make_features(ratio: float, flow: float, rough: float) -> TrajectoryFeatures:
            return TrajectoryFeatures(
                values=(ratio, 18.0, 29.0, 5.0, flow, flow * 0.9, flow, flow * 1.1, 0.2 * flow, 9.0, 7.5, 2.5, rough, 93.0)
            )

        def true_utility(f: TrajectoryFeatures) -> float:
            ratio, flow, rough = f.values[0], f.values[4], f.values[12]
            return -2.2 * (ratio - 2.1) ** 2 - 1.8 * (flow - 1.5) ** 2 - 1.5 * rough

        shots: list[CommunityTrajectoryShot] = []
        pairs: list[CommunityPreferencePair] = []
        shot_idx = 0

        # 5 honest installs + 2 coordinated malicious label-flipping Sybil installs.
        for inst_i in range(7):
            is_attacker = inst_i >= 5
            install_id = f"sybil_{inst_i}" if is_attacker else f"honest_{inst_i}"
            profile_id = f"prof_{inst_i % 3}"
            for k in range(10):
                f_a = make_features(
                    float(rng.uniform(1.3, 3.2)),
                    float(rng.uniform(0.6, 3.2)),
                    float(rng.uniform(0.05, 0.8)),
                )
                f_b = make_features(
                    float(rng.uniform(1.3, 3.2)),
                    float(rng.uniform(0.6, 3.2)),
                    float(rng.uniform(0.05, 0.8)),
                )
                id_a = f"s_{shot_idx}"
                id_b = f"s_{shot_idx + 1}"
                shot_idx += 2
                shots.append(CommunityTrajectoryShot(id_a, install_id, profile_id, goal, f_a, 0.25))
                shots.append(CommunityTrajectoryShot(id_b, install_id, profile_id, goal, f_b, 0.25))

                diff = true_utility(f_b) - true_utility(f_a)
                if abs(diff) < 0.05:
                    lbl = "tie"
                else:
                    honest_lbl = "new_better" if diff > 0 else "anchor_better"
                    if is_attacker:
                        lbl = "anchor_better" if honest_lbl == "new_better" else "new_better"
                    else:
                        lbl = honest_lbl
                pairs.append(
                    CommunityPreferencePair(
                        comparison_id=f"c_{inst_i}_{k}",
                        install_id=install_id,
                        new_shot_id=id_b,
                        anchor_shot_id=id_a,
                        label=lbl,
                        taste_goal=goal,
                        trust_weight=0.25,
                    )
                )

        artifact = train_trajectory_taste_prior(
            shots,
            pairs,
            created_at=1_780_000_000,
            config=TrajectoryPriorTrainingConfig(min_comparisons=20, min_distinct_installs=3),
        )
        self.assertIsNotNone(artifact.validation_report)
        report = artifact.validation_report
        assert report is not None
        self.assertTrue(artifact.approved, report.rejection_reasons)
        self.assertGreaterEqual(report.flagged_outlier_installs, 2)
        self.assertIn("sybil_5", report.downweighted_installs)
        self.assertIn("sybil_6", report.downweighted_installs)

        sweet_spot = make_features(2.1, 1.5, 0.08)
        channeled_bad = make_features(3.1, 3.1, 0.75)
        self.assertGreater(
            evaluate_trajectory_prior(artifact, sweet_spot, goal_hash=0, local_comparison_count=0),
            evaluate_trajectory_prior(artifact, channeled_bad, goal_hash=0, local_comparison_count=0),
        )

    def test_majority_sybil_poisoning_is_rejected_by_cv_gate(self) -> None:
        rng = np.random.default_rng(77)
        goal = TasteGoal.balanced()
        shots: list[CommunityTrajectoryShot] = []
        pairs: list[CommunityPreferencePair] = []
        idx = 0
        # 3 honest + 3 label-flipping Sybils + 2 random-noise spammers (62.5% Byzantine!)
        # -> fails the BFT 60% consensus quorum and MUST be rejected.
        for inst_i in range(8):
            install_id = f"inst_{inst_i}"
            for k in range(16):
                r_a = float(rng.uniform(1.4, 3.0))
                r_b = float(rng.uniform(1.4, 3.0))
                f_a = TrajectoryFeatures(values=(r_a, 18.0, 28.0, 5.0, 1.5, 1.4, 1.5, 1.6, 0.2, 9.0, 7.5, 2.0, 0.1, 93.0))
                f_b = TrajectoryFeatures(values=(r_b, 18.0, 28.0, 5.0, 1.5, 1.4, 1.5, 1.6, 0.2, 9.0, 7.5, 2.0, 0.1, 93.0))
                shots.append(CommunityTrajectoryShot(f"m_{idx}", install_id, "p1", goal, f_a, 0.25))
                shots.append(CommunityTrajectoryShot(f"m_{idx+1}", install_id, "p1", goal, f_b, 0.25))
                honest_lbl = "new_better" if abs(r_b - 2.0) < abs(r_a - 2.0) else "anchor_better"
                if inst_i < 3:
                    lbl = honest_lbl
                elif inst_i < 6:
                    lbl = "anchor_better" if honest_lbl == "new_better" else "new_better"
                else:
                    lbl = "new_better" if rng.random() > 0.5 else "anchor_better"
                pairs.append(
                    CommunityPreferencePair(f"mc_{inst_i}_{k}", install_id, f"m_{idx+1}", f"m_{idx}", lbl, goal, 0.25)
                )
                idx += 2

        artifact = train_trajectory_taste_prior(
            shots,
            pairs,
            created_at=1_780_000_000,
            config=TrajectoryPriorTrainingConfig(min_comparisons=20, min_distinct_installs=3),
        )
        self.assertFalse(artifact.approved)
        self.assertEqual(artifact.buckets, ())


if __name__ == "__main__":
    unittest.main()
