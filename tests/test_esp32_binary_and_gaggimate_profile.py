from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from espresso_rl.adapters.file_neubay_policy_store import FileNeubayPolicyStore
from espresso_rl.adapters.gaggimate_profile_adapter import (
    parse_gaggimate_profile_to_style_prior,
    render_gaggimate_adaptive_profile,
)
from espresso_rl.adapters.visualizer_preference_reward_source import FilePreferenceRewardStore
from espresso_rl.application.imagined_profile_service import build_cold_fallback_preview
from espresso_rl.domain.ed25519 import generate_keypair, public_key_from_seed
from espresso_rl.domain.esp32_binary_codec import (
    A3_BIN_MAGIC,
    ACTOR_FLAG_ENCODER_SEQUENCE_A3,
    ACTOR_FLAG_INT8_PER_CHANNEL,
    ACTOR_QUANT_FP32,
    ACTOR_QUANT_INT8_PER_CHANNEL,
    H3_FLAG_HAS_INTERACTION_PRIOR,
    HEADER_SIZE,
    HEADER_STRUCT,
    build_esp32_golden_parity_fixture,
    build_esp32_sequence_golden_parity_fixture,
    decode_actor_bin,
    decode_h3_bin,
    decode_sequence_reward_bin,
    encode_actor_bin,
    encode_h3_bin,
    encode_sequence_reward_bin,
)
from espresso_rl.domain.neubay_policy import (
    ADAPTIVE_SYSTEM_PROFILE_ID,
    ADAPTIVE_SYSTEM_PROFILE_LABEL,
    HISTORY_ENCODER_SEQUENCE_A3,
    HISTORY_ENCODING_DEEPSETS,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
    BrewStylePrior,
    PolicySafetyConfig,
    policy_obs_dim,
)
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    BeanPreferenceHistory,
    HistoricalPreferenceObservation,
    PreferenceRewardEvalMetrics,
    RewardShotFeatures,
)
from espresso_rl.domain.sequence_preference_reward import (
    SequenceHistoricalPreferenceObservation,
    SequencePreferenceHistory,
    SequencePreferenceRewardEnsembleArtifact,
    extract_sequence_reward_observation,
)
from espresso_rl.optimizers.neubay_actor_critic import RecurrentTanhGaussianActor
from espresso_rl.optimizers.preference_reward_trainer import NeuralKernelPreferenceGP
from espresso_rl.optimizers.sequence_preference_reward_trainer import PurePerStepRbRLMLP

BIG_SUR_SOUP_JSON = {
    "label": "Big Sur Soup",
    "type": "pro",
    "description": (
        'Soup recipe according to Big Sur in Shanghai. 17g of coffee at a very coarse grind size. '
        'At the coarse end of your usual filter grind size or coarser. Don\'t tamp. '
        'Flow rate at around 5ml/s is perfect.'
    ),
    "temperature": 88,
    "utility": False,
    "phases": [
        {
            "name": "Pump",
            "phase": "brew",
            "valve": 1,
            "duration": 20,
            "temperature": 88,
            "transition": {"type": "instant", "target": "time", "duration": 0, "adaptive": True},
            "pump": {"target": "flow", "pressure": 0, "flow": 5.2},
            "targets": [{"type": "volumetric", "operator": "gte", "value": 80}],
        }
    ],
}

SOUP_PRO_BETA_JSON = {
    "label": "Soup Pro Beta",
    "type": "pro",
    "description": "Ratio 1:3, Temp ?, Pressure less than 1 bar. ",
    "temperature": 86,
    "utility": False,
    "phases": [
        {
            "name": "Headspace",
            "phase": "preinfusion",
            "valve": 1,
            "duration": 2,
            "temperature": 0,
            "transition": {"type": "ease-out", "duration": 1, "adaptive": True},
            "pump": {"target": "flow", "pressure": 1, "flow": 8},
            "targets": [{"type": "volumetric", "operator": "gte", "value": 0.5}],
        },
        {
            "name": "Soak",
            "phase": "preinfusion",
            "valve": 1,
            "duration": 2,
            "temperature": 0,
            "transition": {"type": "ease-in", "duration": 1, "adaptive": False},
            "pump": {"target": "flow", "pressure": 1, "flow": 2.5},
            "targets": [{"type": "volumetric", "operator": "gte", "value": 1}],
        },
        {
            "name": "YeeYee",
            "phase": "brew",
            "valve": 1,
            "duration": 25,
            "temperature": 0,
            "transition": {"type": "linear", "duration": 3, "adaptive": False},
            "pump": {"target": "flow", "pressure": 0, "flow": 8},
            "targets": [{"type": "volumetric", "operator": "gte", "value": 47}],
        },
    ],
}


def _make_artifacts(emb_dim: int = 8) -> tuple:
    torch.manual_seed(17)
    h3_mod = NeuralKernelPreferenceGP(
        feature_dim=REWARD_FEATURE_DIM,
        hidden_dim=16,
        emb_dim=emb_dim,
        dropout=0.0,
        use_local_override=True,
    )
    h3_art = h3_mod.to_artifact(
        feature_median=np.zeros(REWARD_FEATURE_DIM, dtype=np.float32),
        feature_scale=np.ones(REWARD_FEATURE_DIM, dtype=np.float32),
        temperature=1.25,
        max_history_pairs=10,
        training_shot_count=100,
        training_pair_count=80,
        training_user_count=12,
    )
    obs_d = policy_obs_dim(emb_dim, dual_limit=True)
    actor_mod = RecurrentTanhGaussianActor(
        obs_dim=obs_d,
        rnn_hidden_dim=16,
        mlp_hidden_dim=16,
        skip_bean_context=True,
        dual_limit=True,
    ).eval()
    safety = PolicySafetyConfig(
        min_pressure_bar=0.5,
        max_pressure_bar=10.5,
        max_flow_ml_s=8.0,
        max_yield_stop_g=85.0,
        min_yield_ratio_mult=0.65,
        max_yield_ratio_mult=1.45,
    )
    actor_art = actor_mod.to_artifact(
        h3_emb_dim=emb_dim,
        safety_config=safety,
        world_model_ensemble_size=100,
        training_steps=6000,
    )
    return actor_art, h3_art


class Esp32BinaryCodecAndGaggimateProfileTests(unittest.TestCase):
    def test_actor_and_h3_binary_codecs_roundtrip_parity_signing_and_tamper_rejection(self) -> None:
        actor_art, h3_art = _make_artifacts(emb_dim=8)
        seed, pub = generate_keypair()
        _, wrong_pub = generate_keypair()

        # 1. Signed ACT1 binary round-trip + bit-for-bit inference parity.
        actor_bin = encode_actor_bin(actor_art, signing_seed=seed)
        decoded_actor = decode_actor_bin(actor_bin, public_key=pub, require_signature=True)
        self.assertTrue(decoded_actor.dual_limit)
        self.assertTrue(decoded_actor.skip_bean_context)
        self.assertEqual(decoded_actor.action_dim, 4)
        self.assertAlmostEqual(decoded_actor.safety_config.max_flow_ml_s, 8.0, places=5)
        self.assertAlmostEqual(decoded_actor.safety_config.max_yield_stop_g, 85.0, places=5)

        rng = np.random.default_rng(7)
        h_a = actor_art.initial_hidden()
        h_b = decoded_actor.initial_hidden()
        for _ in range(4):
            obs = rng.normal(0.0, 0.4, size=(actor_art.obs_dim,)).astype(np.float32)
            a1, h_a = actor_art.step_raw_numpy(obs, h_a)
            a2, h_b = decoded_actor.step_raw_numpy(obs, h_b)
            np.testing.assert_allclose(a1, a2, atol=1e-6)
            np.testing.assert_allclose(h_a, h_b, atol=1e-6)

        # Tampering, wrong key, truncation, and unsigned rejection.
        with self.assertRaises(ValueError):
            decode_actor_bin(actor_bin, public_key=wrong_pub, require_signature=True)
        with self.assertRaises(ValueError):
            decode_actor_bin(encode_actor_bin(actor_art), public_key=pub, require_signature=True)
        with self.assertRaises(ValueError):
            decode_actor_bin(actor_bin[:-10], public_key=pub, require_signature=True)
        corrupted = bytearray(actor_bin)
        corrupted[len(corrupted) // 2] ^= 0x80
        with self.assertRaises(ValueError):
            decode_actor_bin(bytes(corrupted), public_key=pub, require_signature=True)

        # 2. Signed H3R1 binary round-trip + exact score parity.
        h3_bin = encode_h3_bin(h3_art, signing_seed=seed)
        decoded_h3 = decode_h3_bin(h3_bin, public_key=pub, require_signature=True)
        self.assertTrue(decoded_h3.use_local_override)
        self.assertAlmostEqual(decoded_h3.prior_strength, h3_art.prior_strength, places=5)
        self.assertAlmostEqual(decoded_h3.local_prior_decay, h3_art.local_prior_decay, places=5)

        f1 = RewardShotFeatures(tuple(float(i) * 0.1 for i in range(REWARD_FEATURE_DIM)))
        f2 = RewardShotFeatures(tuple(float(i) * 0.1 + 0.5 for i in range(REWARD_FEATURE_DIM)))
        hist = BeanPreferenceHistory(
            comparisons=(HistoricalPreferenceObservation(f1, f2, 1.0),),
            prior_shot_features=(f1, f2),
        )
        self.assertAlmostEqual(h3_art.score(f1, hist), decoded_h3.score(f1, hist), places=5)
        self.assertAlmostEqual(h3_art.score(f2, hist), decoded_h3.score(f2, hist), places=5)

        with self.assertRaises(ValueError):
            decode_h3_bin(h3_bin, public_key=wrong_pub, require_signature=True)

        # 3. Golden parity fixture + export CLI smoke test.
        fixture = build_esp32_golden_parity_fixture(actor_art, h3_art, signing_seed=seed, include_binary_b64=True)
        self.assertEqual(fixture["format"], "espresso_rl_esp32_golden_v1")
        self.assertEqual(fixture["ed25519_public_key_hex"], public_key_from_seed(seed).hex())
        self.assertEqual(len(fixture["h3_cases"]), 3)
        self.assertEqual(len(fixture["actor_scenarios"]), 2)
        for sc in fixture["actor_scenarios"]:
            self.assertEqual(len(sc["ticks"]), 5)
            for tk in sc["ticks"]:
                self.assertEqual(len(tk["expected_raw_action"]), 4)
        json.dumps(fixture, allow_nan=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            a_json = tmp_p / "actor.json"
            h_json = tmp_p / "h3.json"
            # Save minimal JSON artifacts and run scripts/export/export_esp32_models.py.
            a_json.write_text(json.dumps(actor_art.to_dict()), encoding="utf-8")
            FilePreferenceRewardStore(h_json).save_artifact(
                h3_art,
                PreferenceRewardEvalMetrics(10, 2, 0.7, 0.75, 0.8, 0.8, 0.5, 1.25),
            )
            export_dir = Path(__file__).parents[1] / "scripts" / "export"
            sys.path.insert(0, str(export_dir))
            try:
                import export_esp32_models as exp_cli

                rc = exp_cli.main(
                    [
                        "--actor-json",
                        str(a_json),
                        "--h3-json",
                        str(h_json),
                        "--out-dir",
                        str(tmp_p / "bins"),
                        "--golden-out",
                        str(tmp_p / "golden.json"),
                        "--signing-seed-hex",
                        seed.hex(),
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue((tmp_p / "bins" / "actor.bin").is_file())
                self.assertTrue((tmp_p / "bins" / "h3.bin").is_file())
                self.assertTrue((tmp_p / "golden.json").is_file())
            finally:
                sys.path.remove(str(export_dir))

    def test_gaggimate_profile_adapter_parses_real_soup_profiles_and_renders_adaptive_system_profile(self) -> None:
        # 1. Real Big Sur Soup JSON: `"pressure": 0` in Flow Mode MUST NOT collapse to 0 bar!
        big_sur = parse_gaggimate_profile_to_style_prior(BIG_SUR_SOUP_JSON)
        self.assertEqual(big_sur.primary_pump_mode, STYLE_MODE_FLOW)
        self.assertEqual(big_sur.min_pressure_bar, 0.5)
        self.assertAlmostEqual(big_sur.max_pressure_bar, 3.5, places=5)
        self.assertGreaterEqual(big_sur.max_flow_ml_s, 5.2)
        self.assertAlmostEqual(big_sur.default_temperature_c, 88.0, places=5)
        self.assertAlmostEqual(big_sur.default_brew_ratio, 80.0 / 17.0, places=2)

        # 2. Real Soup Pro Beta JSON: `< 1 bar` + 8 mL/s Flow Mode + 86 C!
        soup_beta = parse_gaggimate_profile_to_style_prior(SOUP_PRO_BETA_JSON)
        self.assertEqual(soup_beta.primary_pump_mode, STYLE_MODE_FLOW)
        self.assertLessEqual(soup_beta.max_pressure_bar, 3.5)
        self.assertAlmostEqual(soup_beta.max_flow_ml_s, 8.0, places=5)
        self.assertAlmostEqual(soup_beta.default_temperature_c, 86.0, places=5)

        # 3. Classic Pressure-Mode profile with `"flow": 0` (unconstrained flow cap).
        classic_json = {
            "label": "Classic 9 Bar",
            "temperature": 93,
            "utility": False,
            "phases": [
                {"name": "Brew", "phase": "brew", "duration": 30, "pump": {"target": "pressure", "pressure": 9.0, "flow": 0}, "targets": [{"type": "volumetric", "value": 36}]}
            ],
        }
        classic = parse_gaggimate_profile_to_style_prior(classic_json)
        self.assertEqual(classic.primary_pump_mode, STYLE_MODE_PRESSURE)
        self.assertGreaterEqual(classic.max_pressure_bar, 9.0)
        self.assertGreaterEqual(classic.max_flow_ml_s, 6.0)
        self.assertAlmostEqual(classic.default_brew_ratio, 2.0, places=2)

        # 4. Reject utility profiles and malformed payloads cleanly.
        with self.assertRaises(ValueError):
            parse_gaggimate_profile_to_style_prior({"label": "Backflush", "utility": True, "phases": [{}]})
        with self.assertRaises(ValueError):
            parse_gaggimate_profile_to_style_prior({"label": "Empty", "phases": []})

        # 5. Render canonical preview into Gaggimate `[RL] Adaptive Espresso` JSON preserving immutable profile id.
        preview = build_cold_fallback_preview(style_prior=BrewStylePrior.soup(), dose_in_g=17.0)
        rendered = render_gaggimate_adaptive_profile(preview)
        self.assertEqual(rendered["id"], ADAPTIVE_SYSTEM_PROFILE_ID)
        self.assertEqual(rendered["label"], ADAPTIVE_SYSTEM_PROFILE_LABEL)
        self.assertEqual(rendered["temperature"], 88.0)
        self.assertFalse(rendered["utility"])
        self.assertGreaterEqual(len(rendered["phases"]), 4)
        self.assertEqual(rendered["phases"][-1]["targets"][0]["type"], "volumetric")
        self.assertEqual(len(rendered["espressorl_preview"]["pressure_p50_bar"]), len(preview.pressure_p50_bar))

    def test_actor_int8_per_channel_codec_parity_size_and_zero_trust_rejection(self) -> None:
        import struct
        import zlib

        actor_art, h3_art = _make_artifacts(emb_dim=8)
        seed, pub = generate_keypair()
        _, wrong_pub = generate_keypair()

        fp32_bin = encode_actor_bin(actor_art, quantize=ACTOR_QUANT_FP32)
        int8_bin = encode_actor_bin(actor_art, signing_seed=seed, quantize=ACTOR_QUANT_INT8_PER_CHANNEL)
        self.assertLess(len(int8_bin), len(fp32_bin) * 0.45)

        magic, version, flags, payload_bytes, _crc = HEADER_STRUCT.unpack_from(int8_bin, 0)
        self.assertTrue(bool(flags & ACTOR_FLAG_INT8_PER_CHANNEL))

        decoded_int8 = decode_actor_bin(int8_bin, public_key=pub, require_signature=True)
        self.assertEqual(decoded_int8.obs_dim, actor_art.obs_dim)
        self.assertEqual(decoded_int8.action_dim, actor_art.action_dim)

        # Inference parity vs FP32 across 4 sequential recurrent ticks stays tightly bounded.
        rng = np.random.default_rng(19)
        h_fp = actor_art.initial_hidden()
        h_q = decoded_int8.initial_hidden()
        max_act_err = 0.0
        for _ in range(4):
            obs = rng.normal(0.0, 0.4, size=(actor_art.obs_dim,)).astype(np.float32)
            a_fp, h_fp = actor_art.step_raw_numpy(obs, h_fp)
            a_q, h_q = decoded_int8.step_raw_numpy(obs, h_q)
            max_act_err = max(max_act_err, float(np.max(np.abs(a_fp - a_q))))
        self.assertLess(max_act_err, 0.025)

        # Re-encoding an already quantized artifact preserves exact weights on round-trip.
        reencoded = encode_actor_bin(decoded_int8, quantize=ACTOR_QUANT_INT8_PER_CHANNEL)
        redecoded = decode_actor_bin(reencoded)
        for k in actor_art.weights:
            np.testing.assert_allclose(decoded_int8.weights[k], redecoded.weights[k], atol=1e-5)

        # Wrong key & unsupported quantize mode rejected cleanly.
        with self.assertRaises(ValueError):
            decode_actor_bin(int8_bin, public_key=wrong_pub, require_signature=True)
        with self.assertRaises(ValueError):
            encode_actor_bin(actor_art, quantize="int4_bogus")

        # Zero-trust payload tampering with valid recomputed CRC32:
        # (a) negative scale in first row of enc_in_w -> rejected.
        unsigned_int8 = encode_actor_bin(actor_art, quantize=ACTOR_QUANT_INT8_PER_CHANNEL)
        def _rewrap(mod_payload: bytes) -> bytes:
            m, v, fl, _pb, _c = HEADER_STRUCT.unpack_from(unsigned_int8, 0)
            new_crc = zlib.crc32(mod_payload) & 0xFFFFFFFF
            return HEADER_STRUCT.pack(m, v, fl, len(mod_payload), new_crc) + mod_payload

        bad_scale_payload = bytearray(unsigned_int8[HEADER_SIZE:])
        struct.pack_into("<f", bad_scale_payload, 80, -0.05)  # enc_in_w scale[0] at offset 80 (right after meta)
        with self.assertRaises(ValueError):
            decode_actor_bin(_rewrap(bytes(bad_scale_payload)))

        # (b) asymmetric -128 (0x80) weight byte in enc_in_w -> rejected.
        bad_q_payload = bytearray(unsigned_int8[HEADER_SIZE:])
        first_q_off = 80 + actor_art.rnn_hidden_dim * 4
        bad_q_payload[first_q_off] = 0x80
        with self.assertRaises(ValueError):
            decode_actor_bin(_rewrap(bytes(bad_q_payload)))

        # Golden parity fixture works end-to-end with int8_per_channel.
        fix_q = build_esp32_golden_parity_fixture(
            actor_art,
            h3_art,
            signing_seed=seed,
            quantize=ACTOR_QUANT_INT8_PER_CHANNEL,
        )
        self.assertEqual(fix_q["actor_meta"]["quantize"], ACTOR_QUANT_INT8_PER_CHANNEL)
        self.assertEqual(fix_q["actor_bin_bytes"], len(int8_bin))

    def test_h3_v2_interaction_prior_binary_codec_roundtrip_and_tamper_rejection(self) -> None:
        import struct
        import zlib

        torch.manual_seed(31)
        h3_v2_mod = NeuralKernelPreferenceGP(
            feature_dim=REWARD_FEATURE_DIM,
            hidden_dim=16,
            emb_dim=8,
            dropout=0.0,
            use_local_override=True,
            use_interaction_prior=True,
            interaction_hidden_dim=16,
        )
        # Non-zero interaction output weights so g_int contributes meaningfully to score parity checks.
        with torch.no_grad():
            assert h3_v2_mod.g_int is not None
            h3_v2_mod.g_int[-1].weight.fill_(0.25)
            h3_v2_mod.g_int[-1].bias.fill_(0.10)
        h3_v2_art = h3_v2_mod.to_artifact(
            feature_median=np.zeros(REWARD_FEATURE_DIM, dtype=np.float32),
            feature_scale=np.ones(REWARD_FEATURE_DIM, dtype=np.float32),
            temperature=1.35,
            max_history_pairs=10,
            training_shot_count=100,
            training_pair_count=80,
            training_user_count=12,
        )
        seed, pub = generate_keypair()
        h3_bin = encode_h3_bin(h3_v2_art, signing_seed=seed)
        _m, _v, flags, _pb, _crc = HEADER_STRUCT.unpack_from(h3_bin, 0)
        self.assertTrue(bool(flags & H3_FLAG_HAS_INTERACTION_PRIOR))

        decoded = decode_h3_bin(h3_bin, public_key=pub, require_signature=True)
        self.assertTrue(decoded.has_interaction_prior)
        self.assertEqual(decoded.interaction_hidden_dim, 16)

        f1 = RewardShotFeatures(tuple(float(i) * 0.1 for i in range(REWARD_FEATURE_DIM)))
        f2 = RewardShotFeatures(tuple(float(i) * 0.1 + 0.4 for i in range(REWARD_FEATURE_DIM)))
        hist = BeanPreferenceHistory(
            comparisons=(HistoricalPreferenceObservation(f1, f2, 1.0),),
            prior_shot_features=(f1, f2),
        )
        self.assertAlmostEqual(h3_v2_art.score(f1, BeanPreferenceHistory.empty()), decoded.score(f1, BeanPreferenceHistory.empty()), places=5)
        self.assertAlmostEqual(h3_v2_art.score(f1, hist), decoded.score(f1, hist), places=5)

        # Truncated interaction payload with valid CRC32 must be rejected cleanly.
        unsigned = encode_h3_bin(h3_v2_art)
        m, v, fl, _pb, _c = HEADER_STRUCT.unpack_from(unsigned, 0)
        trunc_payload = unsigned[HEADER_SIZE:-8]
        bad_trunc = HEADER_STRUCT.pack(m, v, fl, len(trunc_payload), zlib.crc32(trunc_payload) & 0xFFFFFFFF) + trunc_payload
        with self.assertRaises(ValueError):
            decode_h3_bin(bad_trunc)

        # Out-of-bounds interaction_hidden_dim header must be rejected.
        bad_h_payload = bytearray(unsigned[HEADER_SIZE:])
        # Offset of H3_INT_META_STRUCT is right before the final (16*22 + 16*4 + 1)*4 + 4 bytes.
        int_hdr_off = len(bad_h_payload) - (16 * REWARD_FEATURE_DIM + 4 * 16 + 1) * 4 - 4
        struct.pack_into("<I", bad_h_payload, int_hdr_off, 999)
        bad_h = HEADER_STRUCT.pack(m, v, fl, len(bad_h_payload), zlib.crc32(bad_h_payload) & 0xFFFFFFFF) + bytes(bad_h_payload)
        with self.assertRaises(ValueError):
            decode_h3_bin(bad_h)

    def test_a3_sequence_binary_codec_roundtrip_golden_export_and_tamper_rejection(self) -> None:
        import struct
        import zlib
        from espresso_rl.adapters.neubay_model_loader import load_verified_neubay_models

        torch.manual_seed(41)
        seq_net = PurePerStepRbRLMLP(step_hidden_dim=8, emb_dim=8, phi_hidden_dim=12, dropout=0.0, max_history_pairs=10).eval()
        seq_art = seq_net.to_artifact(temperature=1.8)
        seq_ens = SequencePreferenceRewardEnsembleArtifact(
            members=(seq_art,),
            representative_index=0,
            default_lcb_beta=0.75,
        )

        obs_d = policy_obs_dim(
            8,
            dual_limit=True,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
            history_set_out_dim=8,
        )
        actor_mod = RecurrentTanhGaussianActor(
            obs_dim=obs_d,
            rnn_hidden_dim=16,
            mlp_hidden_dim=16,
            skip_bean_context=True,
            dual_limit=True,
            h3_emb_dim=8,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
            history_set_hidden_dim=16,
            history_set_out_dim=8,
        ).eval()
        actor_art = actor_mod.to_artifact(
            h3_emb_dim=8,
            safety_config=PolicySafetyConfig(),
            world_model_ensemble_size=10,
            training_steps=500,
            history_encoder_type=HISTORY_ENCODER_SEQUENCE_A3,
        )

        seed, pub = generate_keypair()
        _, wrong_pub = generate_keypair()

        # 1. Signed ACT1(A3) round-trip in per-channel INT8 preserves ACTOR_FLAG_ENCODER_SEQUENCE_A3.
        actor_bin = encode_actor_bin(actor_art, signing_seed=seed, quantize=ACTOR_QUANT_INT8_PER_CHANNEL)
        _am, _av, a_flags, _apb, _acrc = HEADER_STRUCT.unpack_from(actor_bin, 0)
        self.assertTrue(bool(a_flags & ACTOR_FLAG_ENCODER_SEQUENCE_A3))
        self.assertTrue(bool(a_flags & ACTOR_FLAG_INT8_PER_CHANNEL))
        decoded_actor = decode_actor_bin(actor_bin, public_key=pub, require_signature=True)
        self.assertEqual(decoded_actor.history_encoder_type, HISTORY_ENCODER_SEQUENCE_A3)

        # 2. Signed A3E1 round-trip + score & embedding parity.
        a3_bin = encode_sequence_reward_bin(seq_art, signing_seed=seed)
        a3_magic, _v, _fl, _pb, _crc = HEADER_STRUCT.unpack_from(a3_bin, 0)
        self.assertEqual(a3_magic, A3_BIN_MAGIC)
        decoded_a3 = decode_sequence_reward_bin(a3_bin, public_key=pub, require_signature=True)
        self.assertEqual(decoded_a3.step_hidden_dim, seq_art.step_hidden_dim)
        self.assertEqual(decoded_a3.emb_dim, seq_art.emb_dim)
        self.assertEqual(decoded_a3.phi_hidden_dim, seq_art.phi_hidden_dim)

        t = [0.25 * i for i in range(40)]
        obs_a = extract_sequence_reward_observation(
            elapsed_s=t,
            pressure_bar=[2.0 if i < 8 else 8.5 for i in range(40)],
            beverage_flow_gs=[0.0 if i < 6 else 1.5 for i in range(40)],
            weight_g=[0.0 if i < 6 else 0.375 * (i - 5) for i in range(40)],
            temperature_c=[93.0] * 40,
            valve_open=[True] * 40,
            dose_g=18.0,
        )
        obs_b = extract_sequence_reward_observation(
            elapsed_s=t,
            pressure_bar=[1.5] * 40,
            beverage_flow_gs=[0.0 if i < 4 else 2.5 for i in range(40)],
            weight_g=[0.0 if i < 4 else 0.625 * (i - 3) for i in range(40)],
            temperature_c=[88.0] * 40,
            valve_open=[True] * 40,
            dose_g=18.0,
        )
        hist = SequencePreferenceHistory(
            comparisons=(SequenceHistoricalPreferenceObservation(obs_a, obs_b, 1.0),),
            prior_shot_observations=(obs_a, obs_b),
        )
        self.assertAlmostEqual(seq_art.score(obs_a, hist), decoded_a3.score(obs_a, hist), places=5)
        self.assertAlmostEqual(seq_art.score(obs_b, hist), decoded_a3.score(obs_b, hist), places=5)

        # 3. Zero-trust tamper rejections on A3E1.
        with self.assertRaises(ValueError):
            decode_sequence_reward_bin(a3_bin, public_key=wrong_pub, require_signature=True)
        with self.assertRaises(ValueError):
            decode_sequence_reward_bin(encode_sequence_reward_bin(seq_art), public_key=pub, require_signature=True)
        corrupted = bytearray(a3_bin)
        corrupted[len(corrupted) // 2] ^= 0x40
        with self.assertRaises(ValueError):
            decode_sequence_reward_bin(bytes(corrupted), public_key=pub, require_signature=True)
        unsigned_a3 = encode_sequence_reward_bin(seq_art)
        m, v, fl, _pb, _c = HEADER_STRUCT.unpack_from(unsigned_a3, 0)
        bad_dim_payload = bytearray(unsigned_a3[HEADER_SIZE:])
        struct.pack_into("<I", bad_dim_payload, 8, 999)  # step_hidden_dim out of bounds
        bad_dim = HEADER_STRUCT.pack(m, v, fl, len(bad_dim_payload), zlib.crc32(bad_dim_payload) & 0xFFFFFFFF) + bytes(bad_dim_payload)
        with self.assertRaises(ValueError):
            decode_sequence_reward_bin(bad_dim)

        # 4. Golden parity fixture + CLI export with --seq-reward-json + loader pairing checks.
        fixture = build_esp32_sequence_golden_parity_fixture(
            actor_art,
            seq_art,
            signing_seed=seed,
            include_binary_b64=True,
            quantize=ACTOR_QUANT_INT8_PER_CHANNEL,
        )
        self.assertEqual(fixture["format"], "espresso_rl_esp32_a3_golden_v1")
        self.assertEqual(fixture["actor_meta"]["history_encoder_type"], HISTORY_ENCODER_SEQUENCE_A3)
        self.assertEqual(len(fixture["a3_cases"]), 3)
        self.assertEqual(len(fixture["actor_scenarios"]), 4)
        self.assertEqual(
            [sc["name"] for sc in fixture["actor_scenarios"]],
            [
                "open_adaptive_warm_soup",
                "equipped_soup_cold",
                "forced_pressure_only_cold",
                "forced_flow_only_cold",
            ],
        )
        json.dumps(fixture, allow_nan=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            a_json = tmp_p / "actor_a3.json"
            s_json = tmp_p / "seq_ens.json"
            a_json.write_text(json.dumps(actor_art.to_dict()), encoding="utf-8")
            s_json.write_text(json.dumps(seq_ens.to_dict()), encoding="utf-8")

            export_dir = Path(__file__).parents[1] / "scripts" / "export"
            sys.path.insert(0, str(export_dir))
            try:
                import export_esp32_models as exp_cli

                rc = exp_cli.main(
                    [
                        "--actor-json",
                        str(a_json),
                        "--seq-reward-json",
                        str(s_json),
                        "--out-dir",
                        str(tmp_p / "bins"),
                        "--golden-out",
                        str(tmp_p / "golden_a3.json"),
                        "--quantize",
                        ACTOR_QUANT_INT8_PER_CHANNEL,
                    ]
                )
                self.assertEqual(rc, 0)
                loaded = load_verified_neubay_models(
                    bundled_actor_path=tmp_p / "bins" / "actor.bin",
                    bundled_h3_path=tmp_p / "bins" / "h3.bin",
                )
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertIsNotNone(loaded.seq_encoder)
                self.assertIsNone(loaded.h3)
                self.assertEqual(loaded.actor.history_encoder_type, HISTORY_ENCODER_SEQUENCE_A3)

                # Mismatched H3R1 override against ACT1(A3) must be rejected (falls back atomically to bundled A3E1).
                _, h3_art = _make_artifacts(emb_dim=8)
                bad_h3_override = tmp_p / "legacy_h3.bin"
                bad_h3_override.write_bytes(encode_h3_bin(h3_art))
                fallback = load_verified_neubay_models(
                    h3_override_path=bad_h3_override,
                    bundled_actor_path=tmp_p / "bins" / "actor.bin",
                    bundled_h3_path=tmp_p / "bins" / "h3.bin",
                )
                self.assertIsNotNone(fallback)
                assert fallback is not None
                self.assertTrue(fallback.h3_source.startswith("bundled:"))
                self.assertIsNotNone(fallback.seq_encoder)
            finally:
                sys.path.remove(str(export_dir))

    def test_a3e1_v2_causal_tcn_binary_roundtrip_signing_and_tamper_rejection(self) -> None:
        import torch
        from espresso_rl.domain.sequence_preference_reward import (
            SEQ_REWARD_ENCODER_TCN,
            SEQ_REWARD_V2_FORMAT,
            SEQ_REWARD_V2_IN_DIM,
            SEQ_REWARD_V2_TERM_DIM,
            SequenceHistoricalPreferenceObservation,
            SequencePreferenceHistory,
            build_sequence_reward_trajectory,
        )
        from espresso_rl.optimizers.sequence_preference_reward_trainer import CausalTcnRbRLModel

        torch.manual_seed(99)
        tcn_art = CausalTcnRbRLModel(step_hidden_dim=12, emb_dim=8, phi_hidden_dim=16, dropout=0.0).to_artifact(temperature=1.5)
        seed, pub = generate_keypair()
        _, wrong_pub = generate_keypair()

        raw = encode_sequence_reward_bin(tcn_art, signing_seed=seed)
        decoded = decode_sequence_reward_bin(raw, public_key=pub, require_signature=True)
        self.assertEqual(decoded.format, SEQ_REWARD_V2_FORMAT)
        self.assertEqual(decoded.encoder_type, SEQ_REWARD_ENCODER_TCN)
        self.assertEqual(decoded.in_dim, SEQ_REWARD_V2_IN_DIM)
        self.assertEqual(decoded.term_dim, SEQ_REWARD_V2_TERM_DIM)
        self.assertEqual(decoded.feature_version, 2)

        n = 48
        t = np.arange(n, dtype=np.float32) * 0.25
        p = np.where(t < 3.0, 1.8, 2.1).astype(np.float32)
        q = np.where(t < 3.0, 0.0, 2.2).astype(np.float32)
        w = np.cumsum(q * 0.25).astype(np.float32)
        qp = np.where(t < 3.0, 3.2, 2.4).astype(np.float32)
        obs1 = build_sequence_reward_trajectory(
            pressure_bar=p, beverage_flow_gs=q, weight_g=w,
            temperature_c=np.full(n, 93.0, dtype=np.float32),
            valve_open=np.ones(n, dtype=np.bool_), dose_g=18.0,
            pump_flow_ml_s=qp, feature_version=2,
        )
        obs2 = build_sequence_reward_trajectory(
            pressure_bar=p * 3.5, beverage_flow_gs=q * 0.7, weight_g=w * 0.7,
            temperature_c=np.full(n, 93.0, dtype=np.float32),
            valve_open=np.ones(n, dtype=np.bool_), dose_g=18.0,
            pump_flow_ml_s=qp * 0.8, feature_version=2,
        )
        hist = SequencePreferenceHistory(
            comparisons=(SequenceHistoricalPreferenceObservation(obs1, obs2, 1.0),),
            prior_shot_observations=(obs1, obs2),
        )
        self.assertAlmostEqual(tcn_art.score(obs1, hist), decoded.score(obs1, hist), places=5)
        np.testing.assert_allclose(tcn_art.encode_embedding(obs1, hist), decoded.encode_embedding(obs1, hist), atol=1e-5)

        # Tampering / wrong key / unsigned rejection.
        with self.assertRaises(ValueError):
            decode_sequence_reward_bin(raw, public_key=wrong_pub, require_signature=True)
        with self.assertRaises(ValueError):
            decode_sequence_reward_bin(encode_sequence_reward_bin(tcn_art), public_key=pub, require_signature=True)
        corrupted = bytearray(raw)
        corrupted[len(corrupted) // 2] ^= 0x40
        with self.assertRaises(ValueError):
            decode_sequence_reward_bin(bytes(corrupted), public_key=pub, require_signature=True)

        # Golden parity fixture + standalone v2 TCN CLI export.
        obs_d = policy_obs_dim(8, dual_limit=True, history_encoding_mode=HISTORY_ENCODING_DEEPSETS, history_set_out_dim=8)
        actor_mod = RecurrentTanhGaussianActor(
            obs_dim=obs_d,
            rnn_hidden_dim=16,
            mlp_hidden_dim=16,
            skip_bean_context=True,
            dual_limit=True,
            h3_emb_dim=8,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
            history_set_hidden_dim=16,
            history_set_out_dim=8,
        ).eval()
        actor_art = actor_mod.to_artifact(
            h3_emb_dim=8,
            safety_config=PolicySafetyConfig(min_pressure_bar=0.5, max_pressure_bar=10.5, max_flow_ml_s=8.0, max_yield_stop_g=85.0),
            world_model_ensemble_size=10,
            training_steps=500,
            history_encoder_type=HISTORY_ENCODER_SEQUENCE_A3,
        )
        fix_v2 = build_esp32_sequence_golden_parity_fixture(
            actor_art,
            tcn_art,
            signing_seed=seed,
            include_binary_b64=False,
            quantize=ACTOR_QUANT_INT8_PER_CHANNEL,
        )
        self.assertEqual(fix_v2["a3_meta"]["in_dim"], SEQ_REWARD_V2_IN_DIM)
        self.assertEqual(fix_v2["a3_meta"]["term_dim"], SEQ_REWARD_V2_TERM_DIM)
        self.assertEqual(fix_v2["a3_meta"]["feature_version"], 2)
        self.assertEqual(fix_v2["a3_meta"]["tcn_kernel_size"], 5)
        self.assertEqual(fix_v2["a3_meta"]["tcn_dilation2"], 2)
        self.assertEqual(len(fix_v2["trajectory_extraction_case"]["expected_term"]), SEQ_REWARD_V2_TERM_DIM)
        self.assertIn("pump_flow_ml_s", fix_v2["trajectory_extraction_case"])
        sc_by_name = {sc["name"]: sc for sc in fix_v2["actor_scenarios"]}
        for tk in sc_by_name["forced_pressure_only_cold"]["ticks"]:
            self.assertEqual(tk["expected_command"]["pump_target_mode"], 1)
            self.assertAlmostEqual(tk["expected_command"]["flow_target_ml_s"], 8.0, places=5)
        for tk in sc_by_name["forced_flow_only_cold"]["ticks"]:
            self.assertEqual(tk["expected_command"]["pump_target_mode"], 2)
            self.assertAlmostEqual(tk["expected_command"]["pressure_target_bar"], 10.5, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            a_json = tmp_p / "actor_v2.json"
            s_json = tmp_p / "tcn_v2.json"
            a_json.write_text(json.dumps(actor_art.to_dict()), encoding="utf-8")
            s_json.write_text(json.dumps(tcn_art.to_dict()), encoding="utf-8")
            export_dir = Path(__file__).parents[1] / "scripts" / "export"
            sys.path.insert(0, str(export_dir))
            try:
                import export_esp32_models as exp_cli

                rc = exp_cli.main(
                    [
                        "--actor-json",
                        str(a_json),
                        "--seq-reward-json",
                        str(s_json),
                        "--out-dir",
                        str(tmp_p / "bins"),
                        "--golden-out",
                        str(tmp_p / "golden_tcn_v2.json"),
                        "--quantize",
                        ACTOR_QUANT_INT8_PER_CHANNEL,
                    ]
                )
                self.assertEqual(rc, 0)
                dec_out = decode_sequence_reward_bin((tmp_p / "bins" / "h3.bin").read_bytes())
                self.assertEqual(dec_out.encoder_type, SEQ_REWARD_ENCODER_TCN)
            finally:
                sys.path.remove(str(export_dir))


if __name__ == "__main__":
    unittest.main()
