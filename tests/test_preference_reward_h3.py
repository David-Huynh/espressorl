from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

from espresso_rl.adapters.visualizer_preference_reward_source import (
    FilePreferenceRewardStore,
    PackedPreferenceRewardSource,
    VisualizerPreferenceRewardSource,
    build_packed_preference_cache,
    pref_manifest_path_for,
)
from espresso_rl.application.preference_reward_training import PreferenceRewardTrainingService
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    REWARD_FEATURE_NAMES,
    SYSTEM_INFO_EXTENDED_RECORDING,
    BeanPreferenceHistory,
    BeanPreferencePair,
    HistoricalPreferenceObservation,
    PreferenceRewardArtifact,
    RatedPreferenceShot,
    RewardShotFeatures,
    extract_reward_features_22d,
    parse_roast_level_code,
    standardize_reward_features,
)
from espresso_rl.optimizers.preference_reward_trainer import (
    NeuralKernelPreferenceGP,
    PreferenceRewardConfig,
    PreferenceRewardTrainer,
    build_strict_causal_dataset,
)


def _synth_features(
    *,
    ratio: float,
    mean_flow: float,
    peak_p: float,
    conductance: float,
    roast_code: float = 3.0,
    noise_seed: int = 0,
) -> RewardShotFeatures:
    rng = np.random.default_rng(noise_seed)
    n = 60
    dose = 18.0
    bev_out = dose * ratio
    dur = max(14.0, min(55.0, bev_out / max(mean_flow, 0.3) + 4.0))
    t = np.linspace(0.0, dur, n)
    p = np.where(t < 3.0, 2.0, peak_p) + rng.normal(0.0, 0.05, size=n)
    p = np.clip(p, 0.5, 12.0)
    pt = np.where(t < 3.0, 2.0, peak_p)
    q = np.where(t < 3.0, 0.0, conductance * np.sqrt(np.maximum(p, 0.25))) + rng.normal(0.0, 0.02, size=n)
    q = np.clip(q, 0.0, 8.0)
    dt = dur / max(n - 1, 1)
    w = np.cumsum(q * dt)
    if w[-1] > 0:
        w = w * (bev_out / w[-1])
        q = q * (bev_out / max(float(np.sum(q * dt)), 1e-3))
    return extract_reward_features_22d(
        elapsed_s=t,
        pressure_bar=p,
        pressure_target_bar=pt,
        beverage_flow_gs=q,
        weight_g=w,
        temperature_c=np.full(n, 93.0),
        valve_open=np.ones(n, dtype=np.uint8),
        dose_g=dose,
        beverage_out_g=bev_out,
        shot_time_s=dur,
        roast_level_code=roast_code,
    )


def _make_visualizer_rated_payload(
    *,
    shot_id: str,
    user_id: str,
    bean_brand: str,
    bean_type: str,
    clock: int,
    enjoyment: float,
    peak_p: float,
    mean_flow: float,
    roast: str = "medium",
) -> dict[str, Any]:
    n = 80
    dt = 0.25
    tf = [round(i * dt, 3) for i in range(n)]
    p = [round(1.8 if i < 12 else peak_p, 2) for i in range(n)]
    pt = [round(2.0 if i < 12 else peak_p, 2) for i in range(n)]
    qb = [round(0.0 if i < 12 else mean_flow, 2) for i in range(n)]
    qp = [round(4.0 if i < 12 else mean_flow * 1.1, 2) for i in range(n)]
    w_list: list[float] = []
    acc = 0.0
    for q_val in qb:
        acc += q_val * dt
        w_list.append(round(acc, 2))
    return {
        "id": shot_id,
        "user_id": user_id,
        "profile_title": "Classic 9bar",
        "bean_brand": bean_brand,
        "bean_type": bean_type,
        "roast_level": roast,
        "bean_weight": "18.0",
        "drink_weight": f"{acc:.1f}",
        "espresso_enjoyment": enjoyment,
        "clock": clock,
        "data": {
            "timeframe": tf,
            "espresso_pressure": p,
            "espresso_pressure_goal": pt,
            "espresso_flow": qp,
            "espresso_flow_goal": [-1.0] * n,
            "espresso_weight": w_list,
            "espresso_flow_weight": qb,
            "espresso_temperature_basket": [93.0] * n,
            "espresso_temperature_goal": [93.0] * n,
        },
    }


class PreferenceRewardH3Tests(unittest.TestCase):
    def test_extract_reward_features_22d_filters_extended_recording_and_cup_removal(self) -> None:
        self.assertEqual(parse_roast_level_code("Light-Medium"), 2.0)
        self.assertEqual(parse_roast_level_code("dark"), 5.0)
        self.assertEqual(parse_roast_level_code(""), 0.0)

        n = 50
        t = np.linspace(0.0, 25.0, n)
        p = np.full(n, 9.0)
        pt = np.full(n, 9.0)
        q = np.full(n, 1.5)
        w = np.linspace(0.0, 36.0, n)
        sysinfo = np.zeros(n, dtype=np.int64)
        # Trailing extended recording + cup removal must be ignored cleanly.
        w[-4:] = 0.0
        sysinfo[-4:] = SYSTEM_INFO_EXTENDED_RECORDING
        feat = extract_reward_features_22d(
            elapsed_s=t,
            pressure_bar=p,
            pressure_target_bar=pt,
            beverage_flow_gs=q,
            weight_g=w,
            dose_g=18.0,
            system_info=sysinfo,
            roast_level_code=parse_roast_level_code("light"),
        )
        self.assertEqual(len(feat.values), REWARD_FEATURE_DIM)
        d = feat.to_dict()
        self.assertGreater(d["mean_conductance"], 0.3)
        self.assertAlmostEqual(d["pressure_tracking_error_bar"], 0.0, places=5)
        self.assertAlmostEqual(d["roast_level_norm"], -1.0, places=5)

        with self.assertRaises(ValueError):
            extract_reward_features_22d(
                elapsed_s=t,
                pressure_bar=p,
                beverage_flow_gs=q,
                weight_g=w,
                dose_g=0.0,
            )

    def test_strict_causal_dataset_prevents_leakage_and_excludes_ties_and_excluded_shots(self) -> None:
        shots: list[RatedPreferenceShot] = []
        for idx in range(7):
            shots.append(
                RatedPreferenceShot(
                    shot_id=f"s{idx}",
                    user_id="u1",
                    bean_session_key="bean_a",
                    timestamp=1_000 + idx * 100,
                    features=_synth_features(ratio=2.0 + 0.1 * idx, mean_flow=1.6, peak_p=8.5, conductance=0.6, noise_seed=idx),
                    trust_weight=1.0,
                    excluded=(idx == 3),  # ignored/aborted shot MUST be excluded
                )
            )

        pairs = [
            BeanPreferencePair("p0", "u1", "bean_a", "s1", "s0", 1, 2.0, 1_100, 1.0),
            BeanPreferencePair("p1_tie", "u1", "bean_a", "s2", "s1", 0, 0.1, 1_200, 1.0),  # tie ignored
            BeanPreferencePair("p2_excl", "u1", "bean_a", "s3", "s2", 1, 2.5, 1_300, 1.0),  # excluded shot ignored
            BeanPreferencePair("p3", "u1", "bean_a", "s4", "s2", -1, 1.8, 1_400, 1.0),  # disjoint from (s1, s0) -> hist=1!
            BeanPreferencePair("p4", "u1", "bean_a", "s5", "s4", 1, 2.2, 1_500, 1.0),  # overlaps s4 with p3 -> only p0 in hist!
            BeanPreferencePair("p5", "u1", "bean_a", "s6", "s5", 1, 2.1, 1_600, 1.0),  # disjoint from p0 and p3 -> hist=2!
        ]

        ds = build_strict_causal_dataset(shots, pairs, max_history_pairs=5, seed=7)
        # Only 4 valid decisive non-excluded pairs survive (p0, p3, p4, p5).
        self.assertEqual(len(ds.query_y), 4)
        self.assertEqual(ds.query_hist_len.tolist(), [0, 1, 1, 2])

        # Verify ZERO shot overlap between any query (ia, ib) and its history H!
        for q_i in range(len(ds.query_y)):
            ia = int(ds.query_a_idx[q_i])
            ib = int(ds.query_b_idx[q_i])
            self.assertNotIn(ia, ds.prior_shot_indices[q_i])
            self.assertNotIn(ib, ds.prior_shot_indices[q_i])
            for k_i in range(ds.hist_win_idx.shape[1]):
                if ds.hist_mask[q_i, k_i] > 0.5:
                    self.assertNotIn(int(ds.hist_win_idx[q_i, k_i]), (ia, ib))
                    self.assertNotIn(int(ds.hist_lose_idx[q_i, k_i]), (ia, ib))

    def test_h3_learns_personalized_history_override_antisymmetry_and_torch_numpy_parity(self) -> None:
        # Construct 10 synthetic users split 50/50 between two OPPOSITE taste personas:
        # - Even users prefer fast low-pressure turbo shots (high conductance, P=5.5, ratio=2.6)
        # - Odd users prefer slow high-pressure classic shots (low conductance, P=9.0, ratio=1.9)
        # Memoryless global prior is 50% chance; H3 MUST use H_bean to beat 80% on unseen users!
        shots: list[RatedPreferenceShot] = []
        pairs: list[BeanPreferencePair] = []
        shot_counter = 0

        for u_idx in range(10):
            prefers_turbo = (u_idx % 2 == 0)
            uid = f"user_{u_idx:02d}"
            for b_idx in range(2):
                bkey = f"bag_{u_idx}_{b_idx}"
                # Create 8 alternating pairs (16 disjoint shots per bag) so hist grows cleanly 0..7!
                for step in range(8):
                    ts = 10_000 + u_idx * 10_000 + b_idx * 2_000 + step * 100
                    s_turbo_id = f"sh_{shot_counter}"; shot_counter += 1
                    s_classic_id = f"sh_{shot_counter}"; shot_counter += 1
                    f_turbo = _synth_features(
                        ratio=2.55 + 0.03 * (step % 3),
                        mean_flow=2.8,
                        peak_p=5.5,
                        conductance=1.15,
                        roast_code=1.0,
                        noise_seed=shot_counter * 2,
                    )
                    f_classic = _synth_features(
                        ratio=1.85 + 0.03 * (step % 3),
                        mean_flow=1.1,
                        peak_p=9.0,
                        conductance=0.40,
                        roast_code=4.0,
                        noise_seed=shot_counter * 2 + 1,
                    )
                    shots.append(RatedPreferenceShot(s_turbo_id, uid, bkey, ts - 10, f_turbo, trust_weight=0.5))
                    shots.append(RatedPreferenceShot(s_classic_id, uid, bkey, ts, f_classic, trust_weight=0.5))
                    # label=1 means new_shot (classic) > anchor_shot (turbo)
                    label = -1 if prefers_turbo else 1
                    pairs.append(
                        BeanPreferencePair(
                            pair_id=f"pr_{u_idx}_{b_idx}_{step}",
                            user_id=uid,
                            bean_session_key=bkey,
                            new_shot_id=s_classic_id,
                            anchor_shot_id=s_turbo_id,
                            label=label,
                            z_margin=2.2,
                            timestamp=ts,
                            trust_weight=0.5,
                        )
                    )

        # Invalid configs must fail zero-trust checks.
        for bad_kwargs in (
            {"hidden_dim": 4},
            {"emb_dim": 2},
            {"dropout": 0.9},
            {"max_history_pairs": 0},
            {"cv_folds": 1},
            {"masked_feature_names": ("not_a_real_feature",)},
            {"device": "tpu"},
        ):
            with self.assertRaises(ValueError):
                PreferenceRewardConfig(**bad_kwargs)  # type: ignore[arg-type]

        cfg = PreferenceRewardConfig(
            hidden_dim=32,
            emb_dim=16,
            dropout=0.05,
            max_history_pairs=6,
            epochs=45,
            batch_size=64,
            learning_rate=6e-3,
            weight_decay=1e-2,
            cv_folds=5,
            device="cpu",
            seed=17,
        )
        trainer = PreferenceRewardTrainer(cfg)
        artifact, metrics = trainer.train_and_evaluate(shots, pairs)

        self.assertEqual(metrics.unseen_user_count, 10)
        self.assertIsNotNone(metrics.hist1_accuracy)
        self.assertGreater(metrics.hist1_accuracy, 0.85)  # type: ignore[arg-type]

        # Masked controller tracking-error feature (index 20) must have strictly zero influence on H3 score!
        track_idx = REWARD_FEATURE_NAMES.index("pressure_tracking_error_bar")
        self.assertEqual(artifact.g_lin[track_idx], 0.0)
        self.assertEqual(artifact.g_quad[track_idx], 0.0)
        self.assertEqual(artifact.g_rel_quad[track_idx], 0.0)
        vals_lo = list(_synth_features(ratio=2.2, mean_flow=1.8, peak_p=7.0, conductance=0.7, roast_code=2.0, noise_seed=555).values)
        vals_hi = list(vals_lo)
        vals_lo[track_idx] = 0.0
        vals_hi[track_idx] = 10.0
        s_lo = artifact.score(RewardShotFeatures(tuple(vals_lo)), BeanPreferenceHistory.empty())
        s_hi = artifact.score(RewardShotFeatures(tuple(vals_hi)), BeanPreferenceHistory.empty())
        self.assertEqual(s_lo, s_hi)

        # Test local-history override: SAME two shots must flip preference cleanly when H_bean flips!
        q_turbo = _synth_features(ratio=2.6, mean_flow=2.8, peak_p=5.5, conductance=1.15, roast_code=1.0, noise_seed=901)
        q_classic = _synth_features(ratio=1.9, mean_flow=1.1, peak_p=9.0, conductance=0.40, roast_code=4.0, noise_seed=902)
        h_ref_turbo = _synth_features(ratio=2.5, mean_flow=2.7, peak_p=5.6, conductance=1.12, roast_code=1.0, noise_seed=903)
        h_ref_classic = _synth_features(ratio=1.85, mean_flow=1.15, peak_p=8.9, conductance=0.42, roast_code=4.0, noise_seed=904)

        hist_prefers_turbo = BeanPreferenceHistory(
            comparisons=(
                HistoricalPreferenceObservation(h_ref_turbo, h_ref_classic, confidence=1.2),
                HistoricalPreferenceObservation(h_ref_turbo, h_ref_classic, confidence=1.2),
            )
        )
        hist_prefers_classic = BeanPreferenceHistory(
            comparisons=(
                HistoricalPreferenceObservation(h_ref_classic, h_ref_turbo, confidence=1.2),
                HistoricalPreferenceObservation(h_ref_classic, h_ref_turbo, confidence=1.2),
            )
        )

        p_turbo_win_under_turbo = artifact.compare_probability(q_turbo, q_classic, hist_prefers_turbo)
        p_turbo_win_under_classic = artifact.compare_probability(q_turbo, q_classic, hist_prefers_classic)
        self.assertGreater(p_turbo_win_under_turbo, 0.70)
        self.assertLess(p_turbo_win_under_classic, 0.30)

        # Strict antisymmetry.
        p_rev = artifact.compare_probability(q_classic, q_turbo, hist_prefers_turbo)
        self.assertAlmostEqual(p_turbo_win_under_turbo + p_rev, 1.0, places=7)
        self.assertAlmostEqual(artifact.compare_probability(q_turbo, q_turbo, hist_prefers_turbo), 0.5, places=7)

        # Exact PyTorch vs pure-NumPy numerical parity (needed for Step 3 RL!).
        pt_model = NeuralKernelPreferenceGP.from_artifact(artifact, device="cpu")
        med = np.asarray(artifact.feature_median, dtype=np.float32)
        sc = np.asarray(artifact.feature_scale, dtype=np.float32)
        x_s = standardize_reward_features(q_turbo.as_array()[None, :], med, sc)
        w_s = standardize_reward_features(np.stack([h_ref_turbo.as_array(), h_ref_turbo.as_array()]), med, sc)
        l_s = standardize_reward_features(np.stack([h_ref_classic.as_array(), h_ref_classic.as_array()]), med, sc)
        xm_s = np.mean(np.concatenate([w_s, l_s], axis=0), axis=0, keepdims=True)
        with torch.no_grad():
            pt_score = float(
                pt_model.score_batch(
                    torch.from_numpy(x_s),
                    torch.from_numpy(xm_s),
                    torch.ones(1),
                    torch.from_numpy(w_s[None, ...]),
                    torch.from_numpy(l_s[None, ...]),
                    torch.full((1, 2), 1.2),
                    torch.ones((1, 2)),
                ).item()
                / artifact.temperature
            )
        np_score = artifact.score(q_turbo, hist_prefers_turbo)
        self.assertAlmostEqual(pt_score, np_score, places=4)

        # Pickle-free JSON round-trip & zero-trust tampering rejection.
        raw_dict = json.loads(json.dumps(artifact.to_dict()))
        reloaded = PreferenceRewardArtifact.from_dict(raw_dict)
        self.assertAlmostEqual(reloaded.score(q_turbo, hist_prefers_turbo), np_score, places=7)

        self.assertTrue(artifact.use_local_override)
        self.assertGreaterEqual(artifact.prior_strength, 0.05)
        self.assertTrue(0.0 <= artifact.local_prior_decay <= 1.0)

        # Verify zero-trust rejection of invalid local-override fields.
        for bad_field, bad_val in (("prior_strength", 0.0), ("prior_strength", -1.0), ("local_prior_decay", 1.5), ("local_prior_decay", -0.1)):
            bad_ov = json.loads(json.dumps(raw_dict))
            bad_ov[bad_field] = bad_val
            with self.assertRaises(ValueError):
                PreferenceRewardArtifact.from_dict(bad_ov)

        # Verify distance-gated local override preserves the global prior far away from user history!
        # Construct an artifact with a strong negative global penalty on extreme features and active local override.
        ov_dict = json.loads(json.dumps(raw_dict))
        ov_dict["use_local_override"] = True
        ov_dict["prior_strength"] = 0.25
        ov_dict["local_prior_decay"] = 0.85
        ov_dict["log_lengthscale"] = -1.0
        ov_dict["g_quad"] = [-1.5] * REWARD_FEATURE_DIM
        ov_art = PreferenceRewardArtifact.from_dict(ov_dict)
        extreme_broken = RewardShotFeatures(
            tuple(float(m + 4.0 * s) for m, s in zip(ov_art.feature_median, ov_art.feature_scale))
        )
        score_broken_cold = ov_art.score(extreme_broken, BeanPreferenceHistory.empty())
        score_broken_warm = ov_art.score(extreme_broken, hist_prefers_turbo)
        # Because extreme_broken is far from the user's history, alpha(x) stays small and global penalty persists!
        self.assertLess(score_broken_cold, -1.0)
        self.assertLess(score_broken_warm, -1.0)

        bad_temp = json.loads(json.dumps(raw_dict))
        bad_temp["temperature"] = -1.0
        with self.assertRaises(ValueError):
            PreferenceRewardArtifact.from_dict(bad_temp)

        bad_nan = json.loads(json.dumps(raw_dict))
        bad_nan["g_lin"][0] = float("nan")
        with self.assertRaises(ValueError):
            PreferenceRewardArtifact.from_dict(bad_nan)

    def test_visualizer_source_packed_cache_service_and_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "rated"
            raw_dir.mkdir()
            idx = 0
            for uid in ("u_alpha", "u_beta"):
                for step in range(6):
                    high = (step % 2 == 0)
                    payload = _make_visualizer_rated_payload(
                        shot_id=f"{uid}_s{step}",
                        user_id=uid,
                        bean_brand="Onyx",
                        bean_type="Monarch",
                        clock=1_700_000_000 + step * 3_600,
                        enjoyment=88.0 if high else 62.0,
                        peak_p=8.5 if high else 5.5,
                        mean_flow=1.6 if high else 2.9,
                    )
                    (raw_dir / f"shot_{idx}.json").write_text(json.dumps(payload), encoding="utf-8")
                    idx += 1
            # Corrupt & unrated files must be rejected cleanly.
            (raw_dir / "corrupt.json").write_text("{bad json", encoding="utf-8")

            vis_src = VisualizerPreferenceRewardSource([raw_dir])
            shots = vis_src.load_rated_shots()
            pairs = vis_src.load_preference_pairs()
            self.assertEqual(len(shots), 12)
            self.assertGreaterEqual(len(pairs), 6)
            self.assertEqual(vis_src.rejected_count, 1)

            # Packed rated cache round-trip + SHA-256 tamper rejection.
            cache_path = tmp_path / "rated_cache.npz"
            summary = build_packed_preference_cache(shots, pairs, cache_path)
            self.assertEqual(summary.shot_count, 12)
            packed_src = PackedPreferenceRewardSource(cache_path, verify_checksum=True)
            self.assertEqual(len(packed_src.load_rated_shots()), 12)
            self.assertEqual(len(packed_src.load_preference_pairs()), len(pairs))

            raw_bytes = cache_path.read_bytes()
            tampered = tmp_path / "tampered.npz"
            tampered.write_bytes(raw_bytes[:-1] + bytes([raw_bytes[-1] ^ 0xFF]))
            pref_manifest_path_for(tampered).write_text(
                pref_manifest_path_for(cache_path).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                PackedPreferenceRewardSource(tampered, verify_checksum=True).load_rated_shots()

            # Application service + FilePreferenceRewardStore end-to-end.
            out_path = tmp_path / "out" / "h3.json"
            store = FilePreferenceRewardStore(out_path)
            service = PreferenceRewardTrainingService(
                sources=[packed_src],
                store=store,
                config=PreferenceRewardConfig(hidden_dim=16, emb_dim=8, epochs=8, cv_folds=2, device="cpu", seed=7),
            )
            report = service.run()
            self.assertTrue(report.artifact_saved)
            self.assertTrue(out_path.exists())
            self.assertTrue(out_path.with_suffix(".metrics.json").exists())
            self.assertIsNotNone(store.load_artifact())

            # Smoke test CLI script entrypoint.
            scripts_dir = Path(__file__).parents[1] / "scripts" / "training"
            sys.path.insert(0, str(scripts_dir))
            try:
                import train_preference_reward as cli

                rc = cli.main(
                    [
                        "--packed-cache",
                        str(cache_path),
                        "--out",
                        str(tmp_path / "cli_out" / "h3.json"),
                        "--epochs",
                        "5",
                        "--hidden-dim",
                        "16",
                        "--emb-dim",
                        "8",
                        "--cv-folds",
                        "2",
                        "--device",
                        "cpu",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue((tmp_path / "cli_out" / "h3.json").exists())
            finally:
                sys.path.remove(str(scripts_dir))

    def test_h3_v2_interaction_prior_factored_grind_nuisance_and_v2_cache_roundtrip(self) -> None:
        # 1. Zero-trust validation rejects invalid H3-v2 config and partial/corrupt g_int artifact fields.
        for bad_kwargs in (
            {"interaction_hidden_dim": 2},
            {"interaction_hidden_dim": 512},
            {"nuisance_mode": "unknown_mode"},
        ):
            with self.assertRaises(ValueError):
                PreferenceRewardConfig(**bad_kwargs)  # type: ignore[arg-type]

        # 2. Build synthetic corpus WITH grind metadata (same-grind profile pairs + grind-changed pairs).
        shots: list[RatedPreferenceShot] = []
        pairs: list[BeanPreferencePair] = []
        shot_counter = 0
        for u_idx in range(6):
            prefers_turbo = (u_idx % 2 == 0)
            uid = f"v2_u{u_idx}"
            bkey = f"v2_bag_{u_idx}"
            for step in range(6):
                ts = 50_000 + u_idx * 10_000 + step * 100
                s_a = f"v2_s_{shot_counter}"; shot_counter += 1
                s_b = f"v2_s_{shot_counter}"; shot_counter += 1
                grind_moved = (step % 2 == 1)
                f_turbo = _synth_features(
                    ratio=2.6, mean_flow=2.7, peak_p=5.5, conductance=1.15 if not grind_moved else 1.45,
                    roast_code=1.0, noise_seed=shot_counter * 3,
                )
                f_classic = _synth_features(
                    ratio=1.9, mean_flow=1.1, peak_p=9.0, conductance=0.45,
                    roast_code=4.0, noise_seed=shot_counter * 3 + 1,
                )
                shots.append(RatedPreferenceShot(s_a, uid, bkey, ts - 10, f_turbo, trust_weight=0.5))
                shots.append(RatedPreferenceShot(s_b, uid, bkey, ts, f_classic, trust_weight=0.5))
                pairs.append(
                    BeanPreferencePair(
                        pair_id=f"v2_p_{u_idx}_{step}",
                        user_id=uid,
                        bean_session_key=bkey,
                        new_shot_id=s_b,
                        anchor_shot_id=s_a,
                        label=(-1 if prefers_turbo else 1),
                        z_margin=2.1,
                        timestamp=ts,
                        trust_weight=0.5,
                        grind_observed=True,
                        grind_changed=grind_moved,
                        delta_u_grind=(-0.6 if grind_moved else 0.0),
                        delta_dose_g=(0.5 if grind_moved else 0.0),
                    )
                )

        # 3. Verify schema v2 packed cache round-trip preserves grind metadata identically.
        with tempfile.TemporaryDirectory() as tmp:
            c_path = Path(tmp) / "v2_cache.npz"
            build_packed_preference_cache(shots, pairs, c_path)
            manifest = json.loads(pref_manifest_path_for(c_path).read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], 2)
            packed = PackedPreferenceRewardSource(c_path, verify_checksum=True)
            reloaded_pairs = packed.load_preference_pairs()
            self.assertEqual(len(reloaded_pairs), len(pairs))
            self.assertTrue(all(p.grind_observed for p in reloaded_pairs))
            self.assertTrue(any(p.grind_changed and abs(p.delta_u_grind) > 0.1 for p in reloaded_pairs))

        # 4. Train H3-v2 (interaction MLP + training-only permeability nuisance + learned hist grind weight).
        cfg = PreferenceRewardConfig(
            hidden_dim=24,
            emb_dim=12,
            dropout=0.05,
            max_history_pairs=5,
            epochs=25,
            batch_size=32,
            learning_rate=6e-3,
            cv_folds=3,
            use_local_override=True,
            use_interaction_prior=True,
            interaction_hidden_dim=16,
            nuisance_mode="permeability",
            use_hist_grind_weight=True,
            device="cpu",
            seed=23,
        )
        trainer = PreferenceRewardTrainer(cfg)
        artifact, metrics = trainer.train_and_evaluate(shots, pairs)
        self.assertTrue(artifact.has_interaction_prior)
        self.assertEqual(artifact.interaction_hidden_dim, 16)
        self.assertEqual(metrics.unseen_user_count, 6)

        # Masked tracking-error feature (idx 20) must have strictly zero column in g_int and zero score effect!
        track_idx = REWARD_FEATURE_NAMES.index("pressure_tracking_error_bar")
        assert artifact.g_int_fc1_weight is not None
        self.assertTrue(all(row[track_idx] == 0.0 for row in artifact.g_int_fc1_weight))
        base_f = _synth_features(ratio=2.2, mean_flow=1.8, peak_p=7.0, conductance=0.7, roast_code=2.0, noise_seed=777)
        v_lo = list(base_f.values); v_hi = list(base_f.values)
        v_lo[track_idx] = 0.0; v_hi[track_idx] = 12.0
        self.assertEqual(
            artifact.score(RewardShotFeatures(tuple(v_lo)), BeanPreferenceHistory.empty()),
            artifact.score(RewardShotFeatures(tuple(v_hi)), BeanPreferenceHistory.empty()),
        )

        # Exact PyTorch-vs-NumPy parity (cold & warm) and strict antisymmetry with g_int active!
        pt_mod = NeuralKernelPreferenceGP.from_artifact(artifact, device="cpu")
        self.assertTrue(pt_mod.use_interaction_prior)
        self.assertFalse(pt_mod.use_nuisance)  # nuisance head dropped cleanly at export
        q_a = _synth_features(ratio=2.6, mean_flow=2.6, peak_p=5.5, conductance=1.1, roast_code=1.0, noise_seed=801)
        q_b = _synth_features(ratio=1.9, mean_flow=1.1, peak_p=9.0, conductance=0.45, roast_code=4.0, noise_seed=802)
        hist = BeanPreferenceHistory(
            comparisons=(HistoricalPreferenceObservation(q_a, q_b, confidence=1.1),),
            prior_shot_features=(q_a, q_b),
        )
        med = np.asarray(artifact.feature_median, dtype=np.float32)
        sc = np.asarray(artifact.feature_scale, dtype=np.float32)
        xa_s = standardize_reward_features(q_a.as_array()[None, :], med, sc)
        xb_s = standardize_reward_features(q_b.as_array()[None, :], med, sc)
        xm_s = 0.5 * (xa_s + xb_s)
        with torch.no_grad():
            pt_cold = float(
                pt_mod.score_batch(
                    torch.from_numpy(xa_s),
                    torch.zeros_like(torch.from_numpy(xm_s)),
                    torch.zeros(1),
                    torch.zeros((1, 1, REWARD_FEATURE_DIM)),
                    torch.zeros((1, 1, REWARD_FEATURE_DIM)),
                    torch.zeros((1, 1)),
                    torch.zeros((1, 1)),
                ).item()
                / artifact.temperature
            )
            pt_warm = float(
                pt_mod.score_batch(
                    torch.from_numpy(xa_s),
                    torch.from_numpy(xm_s),
                    torch.ones(1),
                    torch.from_numpy(xa_s[None, ...]),
                    torch.from_numpy(xb_s[None, ...]),
                    torch.full((1, 1), 1.1),
                    torch.ones((1, 1)),
                ).item()
                / artifact.temperature
            )
        self.assertAlmostEqual(pt_cold, artifact.score(q_a, BeanPreferenceHistory.empty()), places=4)
        self.assertAlmostEqual(pt_warm, artifact.score(q_a, hist), places=4)
        p_ab = artifact.compare_probability(q_a, q_b, hist)
        p_ba = artifact.compare_probability(q_b, q_a, hist)
        self.assertAlmostEqual(p_ab + p_ba, 1.0, places=7)

        # JSON round-trip preserves g_int identically, and partial g_int payload is rejected.
        d_v2 = json.loads(json.dumps(artifact.to_dict()))
        rel_v2 = PreferenceRewardArtifact.from_dict(d_v2)
        self.assertTrue(rel_v2.has_interaction_prior)
        self.assertAlmostEqual(rel_v2.score(q_a, hist), artifact.score(q_a, hist), places=7)
        d_partial = dict(d_v2)
        d_partial.pop("g_int_fc2_bias")
        with self.assertRaises(ValueError):
            PreferenceRewardArtifact.from_dict(d_partial)


if __name__ == "__main__":
    unittest.main()
