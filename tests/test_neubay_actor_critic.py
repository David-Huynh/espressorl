from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from espresso_rl.adapters.file_neubay_policy_store import FileNeubayPolicyStore
from espresso_rl.adapters.gaggimate_shot_export import (
    FileHydraulicWorldModelStore,
    parse_gaggimate_export_payload,
)
from espresso_rl.adapters.packed_hydraulic_cache import (
    PackedHydraulicCacheSource,
    build_packed_hydraulic_cache,
)
from espresso_rl.adapters.visualizer_preference_reward_source import (
    FilePreferenceRewardStore,
    PackedPreferenceRewardSource,
    build_packed_preference_cache,
)
from espresso_rl.application.neubay_policy_training import NeubayPolicyTrainingService
from espresso_rl.domain.hydraulic_world_model import HydraulicWorldModelEvalMetrics
from espresso_rl.domain.neubay_policy import (
    BrewStylePrior,
    NeubayActorArtifact,
    PolicySafetyConfig,
    STYLE_MODE_ADAPTIVE,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
    build_bean_taste_context,
    build_live_policy_obs,
    policy_obs_dim,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    BeanPreferenceHistory,
    BeanPreferencePair,
    HistoricalPreferenceObservation,
    PreferenceRewardArtifact,
    PreferenceRewardEvalMetrics,
    RatedPreferenceShot,
    RewardShotFeatures,
    extract_reward_features_22d,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    HydraulicWorldModelConfig,
    VectorizedHydraulicGRUEnsemble,
    export_world_model_checkpoint,
)
from espresso_rl.optimizers.neubay_actor_critic import (
    NeubayTrainingConfig,
    PolicyShotContext,
    RecurrentTanhGaussianActor,
    VectorizedRedqCriticEnsemble,
    build_real_replay_episode,
    compute_redq_td_lambda_targets,
    sample_training_style_prior,
)
from espresso_rl.optimizers.preference_reward_trainer import NeuralKernelPreferenceGP

from test_hydraulic_world_model_training import _make_gaggimate_v8_export


def _make_dummy_reward_artifact(emb_dim: int = 8) -> PreferenceRewardArtifact:
    torch.manual_seed(11)
    model = NeuralKernelPreferenceGP(feature_dim=REWARD_FEATURE_DIM, hidden_dim=16, emb_dim=emb_dim, dropout=0.0)
    with torch.no_grad():
        model.g_lin[0] = 0.4   # mild preference toward balanced ratio
        model.g_quad[0] = -0.3
        model.g_quad[2] = -0.2
    return model.to_artifact(
        feature_median=np.zeros(REWARD_FEATURE_DIM, dtype=np.float32),
        feature_scale=np.ones(REWARD_FEATURE_DIM, dtype=np.float32),
        temperature=1.0,
        max_history_pairs=6,
        training_shot_count=20,
        training_pair_count=20,
        training_user_count=4,
    )


class NeubayActorCriticTests(unittest.TestCase):
    def test_safety_bounds_clamp_extreme_actions_enforce_slew_and_reject_invalid_inputs(self) -> None:
        safety = PolicySafetyConfig(
            min_pressure_bar=1.0,
            max_pressure_bar=10.5,
            max_pressure_slew_bar_s=3.0,
            min_yield_stop_g=15.0,
            max_yield_stop_g=75.0,
            min_yield_ratio_mult=0.75,
            max_yield_ratio_mult=1.30,
        )

        # Extreme actions must be hard-clamped by BOTH absolute range AND slew limit (3.0 * 0.25 = 0.75 bar).
        cmd_hi = safety.decode_safe_action(
            [999.0, 999.0],
            previous_pressure_bar=6.0,
            target_yield_hint_g=36.0,
            dt_s=0.25,
        )
        self.assertAlmostEqual(cmd_hi.pressure_target_bar, 6.75, places=6)
        self.assertAlmostEqual(cmd_hi.yield_stop_g, 36.0 * 1.30, places=6)

        cmd_lo = safety.decode_safe_action(
            [-999.0, -999.0],
            previous_pressure_bar=6.0,
            target_yield_hint_g=36.0,
            dt_s=0.25,
        )
        self.assertAlmostEqual(cmd_lo.pressure_target_bar, 5.25, places=6)
        self.assertAlmostEqual(cmd_lo.yield_stop_g, 36.0 * 0.75, places=6)

        # Even starting at 10.5 bar, pressure never exceeds max_pressure_bar.
        cmd_ceil = safety.decode_safe_action(
            [1.0, 0.0],
            previous_pressure_bar=10.5,
            target_yield_hint_g=36.0,
            dt_s=0.25,
        )
        self.assertLessEqual(cmd_ceil.pressure_target_bar, 10.5)

        # Inverse encode -> decode recovers exact physical target when within slew limit.
        enc = safety.encode_action_from_physical(
            pressure_target_bar=7.5,
            yield_stop_g=40.0,
            target_yield_hint_g=36.0,
        )
        dec = safety.decode_safe_action(enc, previous_pressure_bar=7.5, target_yield_hint_g=36.0, dt_s=0.25)
        self.assertAlmostEqual(dec.pressure_target_bar, 7.5, places=5)
        self.assertAlmostEqual(dec.yield_stop_g, 40.0, places=5)

        # Zero-trust rejection of NaN/inf/invalid configs.
        with self.assertRaises(ValueError):
            safety.decode_safe_action([float("nan"), 0.0], previous_pressure_bar=6.0, target_yield_hint_g=36.0)
        with self.assertRaises(ValueError):
            PolicySafetyConfig(max_pressure_bar=15.0)  # exceeds 12 bar hardware ceiling
        for bad_cfg in (
            {"critic_ensemble_size": 1},
            {"critic_ensemble_size": 4, "redq_subset_size": 6},
            {"real_data_ratio": 1.5},
            {"td_lambda": -0.1},
            {"device": "tpu"},
        ):
            with self.assertRaises(ValueError):
                NeubayTrainingConfig(**bad_cfg)  # type: ignore[arg-type]

    def test_redq_td_lambda_propagates_terminal_reward_and_numpy_artifact_matches_pytorch(self) -> None:
        # 1. Exact TD(lambda) propagation on terminal-only reward at t=4 (episode length 5).
        rew = torch.tensor([[0.0, 0.0, 0.0, 0.0, 2.0]], dtype=torch.float32)
        done = torch.tensor([[0.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
        v_next = torch.zeros_like(rew)

        g_mc = compute_redq_td_lambda_targets(rew, done, v_next, gamma=0.99, td_lambda=1.0)
        self.assertAlmostEqual(float(g_mc[0, 4].item()), 2.0, places=5)
        self.assertAlmostEqual(float(g_mc[0, 0].item()), 2.0 * (0.99**4), places=5)

        g_td0 = compute_redq_td_lambda_targets(rew, done, v_next, gamma=0.99, td_lambda=0.0)
        self.assertAlmostEqual(float(g_td0[0, 4].item()), 2.0, places=5)
        self.assertAlmostEqual(float(g_td0[0, 0].item()), 0.0, places=5)

        # 2. REDQ 10-critic ensemble outputs exact (E_Q, B, T) shape and finite gradients.
        obs_d = policy_obs_dim(8)
        critic = VectorizedRedqCriticEnsemble(obs_dim=obs_d, rnn_hidden_dim=16, mlp_hidden_dim=16, ensemble_size=10)
        q_all, z_c = critic.forward_sequence(torch.randn(3, 12, obs_d), torch.randn(3, 12, 2))
        self.assertEqual(tuple(q_all.shape), (10, 3, 12))
        self.assertEqual(tuple(z_c.shape), (3, 12, 16))
        self.assertTrue(bool(torch.all(torch.isfinite(q_all)).item()))

        # 3. Exact PyTorch vs pure-NumPy NeubayActorArtifact multi-tick parity + tamper rejection.
        torch.manual_seed(5)
        actor = RecurrentTanhGaussianActor(obs_dim=obs_d, rnn_hidden_dim=16, mlp_hidden_dim=16)
        actor.eval()
        safety = PolicySafetyConfig()
        art = actor.to_artifact(h3_emb_dim=8, safety_config=safety, world_model_ensemble_size=4, training_steps=10)

        # Run 5 sequential ticks through both PyTorch and pure-NumPy artifact.
        rng = np.random.default_rng(13)
        h_pt = None
        h_np = art.initial_hidden()
        for _ in range(5):
            obs_np = rng.normal(0.0, 0.5, size=(obs_d,)).astype(np.float32)
            a_pt, h_pt = actor.act_step(torch.from_numpy(obs_np[None, :]), h_pt, deterministic=True)
            a_np, h_np = art.step_raw_numpy(obs_np, h_np)
            np.testing.assert_allclose(a_np, a_pt.squeeze(0).numpy(), atol=1e-5)
            np.testing.assert_allclose(h_np, h_pt.squeeze(0).numpy(), atol=1e-5)

        # Pickle-free JSON round-trip & zero-trust tampering checks.
        raw = json.loads(json.dumps(art.to_dict()))
        reloaded = NeubayActorArtifact.from_dict(raw)
        a_r, _ = reloaded.step_raw_numpy(obs_np, reloaded.initial_hidden())
        a_o, _ = art.step_raw_numpy(obs_np, art.initial_hidden())
        np.testing.assert_allclose(a_r, a_o, atol=1e-6)

        # Verify skip_bean_context=True (v2) PyTorch vs pure-NumPy parity & Actor-owned yield corridor.
        actor_v2 = RecurrentTanhGaussianActor(obs_dim=obs_d, rnn_hidden_dim=16, mlp_hidden_dim=16, skip_bean_context=True)
        safety_v2 = PolicySafetyConfig.for_actor_owned_yield()
        self.assertEqual(safety_v2.yield_corridor(36.0), (18.0, 72.0))
        self.assertEqual(safety_v2.yield_corridor(44.0), (22.0, 75.0))
        art_v2 = actor_v2.to_artifact(h3_emb_dim=8, safety_config=safety_v2, world_model_ensemble_size=4, training_steps=10)
        self.assertTrue(art_v2.skip_bean_context)
        h_pt2 = None
        h_np2 = art_v2.initial_hidden()
        for _ in range(5):
            obs_np = rng.normal(0.0, 0.5, size=(obs_d,)).astype(np.float32)
            a_pt2, h_pt2 = actor_v2.act_step(torch.from_numpy(obs_np[None, :]), h_pt2, deterministic=True)
            a_np2, h_np2 = art_v2.step_raw_numpy(obs_np, h_np2)
            np.testing.assert_allclose(a_np2, a_pt2.squeeze(0).numpy(), atol=1e-5)
            np.testing.assert_allclose(h_np2, h_pt2.squeeze(0).numpy(), atol=1e-5)
        raw_v2 = json.loads(json.dumps(art_v2.to_dict()))
        reloaded_v2 = NeubayActorArtifact.from_dict(raw_v2)
        self.assertTrue(reloaded_v2.skip_bean_context)
        a_r2, _ = reloaded_v2.step_raw_numpy(obs_np, reloaded_v2.initial_hidden())
        a_o2, _ = art_v2.step_raw_numpy(obs_np, art_v2.initial_hidden())
        np.testing.assert_allclose(a_r2, a_o2, atol=1e-6)
        bad_skip = json.loads(json.dumps(raw_v2))
        bad_skip["skip_bean_context"] = "yes"
        with self.assertRaises(ValueError):
            NeubayActorArtifact.from_dict(bad_skip)

        bad_fmt = json.loads(json.dumps(raw))
        bad_fmt["format"] = "wrong_format"
        with self.assertRaises(ValueError):
            NeubayActorArtifact.from_dict(bad_fmt)

        bad_nan = json.loads(json.dumps(raw))
        nan_w = np.full(tuple(bad_nan["weights"]["mu_b"]["shape"]), np.nan, dtype="<f4")
        bad_nan["weights"]["mu_b"]["b64"] = base64.b64encode(nan_w.tobytes()).decode("ascii")
        with self.assertRaises(ValueError):
            NeubayActorArtifact.from_dict(bad_nan)

    def test_step3_service_and_cli_end_to_end_zero_safety_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            reward_art = _make_dummy_reward_artifact(emb_dim=8)
            reward_path = tmp_path / "h3.json"
            FilePreferenceRewardStore(reward_path).save_artifact(
                reward_art,
                PreferenceRewardEvalMetrics(
                    total_queries=8,
                    unseen_user_count=4,
                    overall_accuracy=0.75,
                    z12_accuracy=0.8,
                    z20_accuracy=0.85,
                    high_contrast_accuracy=0.85,
                    calibrated_nll=0.55,
                    temperature=1.0,
                ),
            )

            torch.manual_seed(3)
            wm = VectorizedHydraulicGRUEnsemble(ensemble_size=4, hidden_dim=16, num_layers=1)
            wm_cfg = HydraulicWorldModelConfig(hidden_dim=16, ensemble_size=4, epochs=1, device="cpu", seed=3)
            wm_path = tmp_path / "wm_k4.json"
            FileHydraulicWorldModelStore(wm_path).save_checkpoint(
                export_world_model_checkpoint(wm, wm_cfg),
                HydraulicWorldModelEvalMetrics(
                    episode_count=8,
                    scale_episode_count=8,
                    no_scale_episode_count=0,
                    pressure_rmse_bar=0.5,
                    pump_flow_rmse_ml_s=0.5,
                    scale_fused_flow_rmse_g_s=0.3,
                    scale_fused_weight_mae_g=0.2,
                    virtual_scale_flow_rmse_g_s=0.4,
                    virtual_scale_weight_mae_g=2.0,
                    virtual_scale_terminal_mae_g=3.0,
                    firmware_baseline_terminal_mae_g=None,
                    ensemble_size=4,
                ),
            )

            # Build 12 matching rated hydraulic episodes across 4 users (3 shots / user).
            episodes = []
            rated_shots = []
            pref_pairs = []
            for u_idx in range(4):
                uid = f"user_{u_idx}"
                u_sids = []
                for s_idx in range(3):
                    ts = 1_700_000_000 + u_idx * 10_000 + s_idx * 600
                    raw = _make_gaggimate_v8_export(
                        shot_id=f"u{u_idx}_s{s_idx}",
                        with_scale=True,
                        puck_conductance=0.55 + 0.08 * s_idx,
                        steady_pressure_bar=6.0 + 1.0 * s_idx,
                        dose_in="18.0",
                        timestamp=ts,
                    )
                    ep = parse_gaggimate_export_payload(raw, trust_weight=1.0, context_group_key=uid)
                    episodes.append(ep)
                    seq = ep.sequence
                    elapsed = np.arange(seq.step_count, dtype=np.float64) * ep.dt_s
                    f22 = extract_reward_features_22d(
                        elapsed_s=elapsed,
                        pressure_bar=seq.pressure_bar,
                        pressure_target_bar=seq.pressure_target_bar,
                        beverage_flow_gs=seq.beverage_flow_g_s,
                        weight_g=seq.weight_g,
                        temperature_c=seq.temperature_c,
                        valve_open=seq.valve_open,
                        dose_g=float(ep.dose_in_g or 18.0),
                        beverage_out_g=ep.terminal_yield_g,
                        shot_time_s=float(elapsed[-1]),
                        roast_level_code=3.0,
                    )
                    rated_shots.append(
                        RatedPreferenceShot(
                            shot_id=ep.episode_id,
                            user_id=uid,
                            bean_session_key=f"bean_{u_idx}",
                            timestamp=ts,
                            features=f22,
                            trust_weight=0.5,
                        )
                    )
                    u_sids.append((ep.episode_id, ts))
                pref_pairs.append(
                    BeanPreferencePair(
                        pair_id=f"pair_{u_idx}_0",
                        user_id=uid,
                        bean_session_key=f"bean_{u_idx}",
                        new_shot_id=u_sids[1][0],
                        anchor_shot_id=u_sids[0][0],
                        label=1,
                        z_margin=2.0,
                        timestamp=u_sids[1][1],
                        trust_weight=0.5,
                    )
                )

            hyd_cache = tmp_path / "hyd.npz"
            rat_cache = tmp_path / "rat.npz"
            build_packed_hydraulic_cache(episodes, hyd_cache)
            build_packed_preference_cache(rated_shots, pref_pairs, rat_cache)

            out_path = tmp_path / "out" / "actor.json"
            policy_store = FileNeubayPolicyStore(out_path)
            cfg = NeubayTrainingConfig(
                rnn_hidden_dim=16,
                mlp_hidden_dim=16,
                critic_ensemble_size=4,
                redq_subset_size=2,
                rollout_batch_size=4,
                train_batch_size=4,
                total_iterations=3,
                updates_per_iteration=2,
                warmup_rollout_batches=1,
                eval_episode_count=4,
                safety=PolicySafetyConfig(max_shot_steps=60, min_shot_steps=12),
                device="cpu",
                seed=7,
            )
            service = NeubayPolicyTrainingService(
                hydraulic_source=PackedHydraulicCacheSource(hyd_cache),
                preference_source=PackedPreferenceRewardSource(rat_cache),
                world_model_store=FileHydraulicWorldModelStore(wm_path),
                reward_store=FilePreferenceRewardStore(reward_path),
                policy_store=policy_store,
                config=cfg,
                eval_user_fraction=0.25,
            )
            report = service.run()
            self.assertTrue(report.artifact_saved)
            self.assertEqual(report.metrics.actor_audit.safety_violations, 0)
            self.assertTrue(out_path.exists())
            self.assertTrue(out_path.with_suffix(".metrics.json").exists())

            loaded_actor = policy_store.load_artifact()
            self.assertIsNotNone(loaded_actor)
            assert loaded_actor is not None
            b_ctx = build_bean_taste_context(
                reward_art,
                BeanPreferenceHistory.empty(),
                dose_in_g=18.0,
                target_yield_hint_g=36.0,
            )
            obs0 = build_live_policy_obs(
                pressure_bar=0.0,
                pump_flow_ml_s=0.0,
                beverage_flow_g_s=0.0,
                weight_g=0.0,
                water_pumped_ml=0.0,
                temperature_c=93.0,
                elapsed_s=0.0,
                prev_pressure_target_bar=0.0,
                prev_yield_stop_g=36.0,
                target_yield_hint_g=36.0,
                bean_context=b_ctx,
            )
            cmd, next_h = loaded_actor.act_safe(obs0, None, previous_pressure_bar=0.0, target_yield_hint_g=36.0)
            self.assertGreaterEqual(cmd.pressure_target_bar, cfg.safety.min_pressure_bar)
            self.assertLessEqual(cmd.pressure_target_bar, cfg.safety.max_pressure_bar)
            self.assertEqual(next_h.shape, (16,))

            # CLI entrypoint smoke test.
            scripts_dir = Path(__file__).parents[1] / "scripts" / "training"
            sys.path.insert(0, str(scripts_dir))
            try:
                import train_neubay_policy as cli

                rc = cli.main(
                    [
                        "--hydraulic-cache",
                        str(hyd_cache),
                        "--rated-cache",
                        str(rat_cache),
                        "--world-model",
                        str(wm_path),
                        "--reward-model",
                        str(reward_path),
                        "--out",
                        str(tmp_path / "cli_actor.json"),
                        "--rnn-hidden-dim",
                        "16",
                        "--mlp-hidden-dim",
                        "16",
                        "--critic-ensemble-size",
                        "4",
                        "--rollout-batch-size",
                        "4",
                        "--train-batch-size",
                        "4",
                        "--iterations",
                        "2",
                        "--updates-per-iter",
                        "1",
                        "--warmup-batches",
                        "1",
                        "--eval-episodes",
                        "3",
                        "--eval-every",
                        "1",
                        "--history-sample-prob",
                        "0.6",
                        "--skip-bean-context",
                        "--actor-owns-yield",
                        "--min-yield-mult",
                        "0.65",
                        "--max-yield-mult",
                        "1.45",
                        "--ou-rho-pressure",
                        "0.97",
                        "--ou-rho-yield",
                        "0.995",
                        "--device",
                        "cpu",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue((tmp_path / "cli_actor.json").exists())
                cli_art = FileNeubayPolicyStore(tmp_path / "cli_actor.json").load_artifact()
                assert cli_art is not None
                self.assertTrue(cli_art.skip_bean_context)
                self.assertEqual(cli_art.safety_config.min_yield_ratio_mult, 0.65)
                self.assertEqual(cli_art.safety_config.max_yield_ratio_mult, 1.45)
                cli_metrics = json.loads((tmp_path / "cli_actor.metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(cli_metrics["actor_audit"]["safety_violations"], 0)
                self.assertEqual(
                    cli_metrics["cold_eval_episodes"] + cli_metrics["warm_eval_episodes"],
                    cli_metrics["eval_episodes"],
                )
                self.assertGreaterEqual(cli_metrics["rollout_personalization_action_l1"], 0.0)
            finally:
                sys.path.remove(str(scripts_dir))

    def test_dual_limit_style_prior_safety_parity_and_end_to_end_training(self) -> None:
        # 1. BrewStylePrior presets, custom profile envelope, and zero-trust invalid input rejection.
        soup = BrewStylePrior.soup()
        self.assertEqual(soup.max_pressure_bar, 3.5)
        self.assertEqual(soup.max_flow_ml_s, 8.0)
        self.assertEqual(soup.primary_pump_mode, STYLE_MODE_FLOW)
        self.assertAlmostEqual(soup.suggested_yield_g(18.0), 57.6, places=5)
        self.assertAlmostEqual(soup.suggested_yield_g(25.0), 80.0, places=5)

        custom = BrewStylePrior.from_profile_envelope(
            profile_id="londinium_custom",
            peak_pressure_bar=7.5,
            peak_flow_ml_s=3.0,
            primary_pump_mode=STYLE_MODE_PRESSURE,
            target_brew_ratio=2.2,
        )
        self.assertTrue(custom.style_id.startswith("profile:londinium_custom"))
        self.assertEqual(BrewStylePrior.from_dict(custom.to_dict()), custom)

        for bad_sp in (
            dict(style_id="", min_pressure_bar=1.0, max_pressure_bar=9.0, min_flow_ml_s=0.5, max_flow_ml_s=5.0),
            dict(style_id="bad_p", min_pressure_bar=8.0, max_pressure_bar=4.0, min_flow_ml_s=0.5, max_flow_ml_s=5.0),
            dict(style_id="bad_q", min_pressure_bar=1.0, max_pressure_bar=9.0, min_flow_ml_s=5.0, max_flow_ml_s=2.0),
            dict(style_id="bad_m", min_pressure_bar=1.0, max_pressure_bar=9.0, min_flow_ml_s=0.5, max_flow_ml_s=5.0, primary_pump_mode=9),
        ):
            with self.assertRaises(ValueError):
                BrewStylePrior(**bad_sp)  # type: ignore[arg-type]

        # 2. 4D Dual-limit safety decoding enforces BOTH hardware & style corridors, slew limits, and learned mode control.
        safety = PolicySafetyConfig(
            min_pressure_bar=0.5,
            max_pressure_bar=10.5,
            max_pressure_slew_bar_s=3.0,
            min_flow_ml_s=0.4,
            max_flow_ml_s=8.0,
            max_flow_slew_ml_s2=2.0,
            max_yield_stop_g=85.0,
        )
        cmd_soup = safety.decode_safe_dual_action(
            [999.0, 999.0, 0.0, -0.9],
            previous_pressure_bar=3.2,
            previous_flow_ml_s=3.0,
            target_yield_hint_g=57.6,
            style_prior=soup,
            dt_s=0.25,
        )
        # Strictly capped by SOUP ceiling (3.5 bar) + flow slew (3.0 + 2.0*0.25 = 3.5 ml/s) + forced Flow Mode!
        self.assertEqual(cmd_soup.pump_target_mode, PUMP_TARGET_MODE_FLOW)
        self.assertLessEqual(cmd_soup.pressure_target_bar, 3.5)
        self.assertAlmostEqual(cmd_soup.flow_target_ml_s, 3.5, places=5)

        # Equipped Classic 9-Bar forces Pressure Mode even if a_m > 0.
        classic = BrewStylePrior.classic_9bar()
        cmd_classic = safety.decode_safe_dual_action(
            [0.8, 0.8, 0.0, +0.9],
            previous_pressure_bar=8.5,
            previous_flow_ml_s=4.5,
            target_yield_hint_g=36.0,
            style_prior=classic,
            dt_s=0.25,
        )
        self.assertEqual(cmd_classic.pump_target_mode, PUMP_TARGET_MODE_PRESSURE)

        # In Open Adaptive, learned 4th action a_m decides mode with ZERO arbitrary bar thresholds:
        # high-pressure Flow Profiling (p=8.5, a_m=+0.8 -> FLOW) AND low-pressure Pressure Mode (p=2.5, a_m=-0.8 -> PRESSURE)!
        adaptive = BrewStylePrior.open_adaptive()
        cmd_hp_flow = safety.decode_safe_dual_action(
            [0.6, 0.0, 0.0, +0.8],
            previous_pressure_bar=8.5,
            previous_flow_ml_s=4.2,
            target_yield_hint_g=36.0,
            style_prior=adaptive,
            dt_s=0.25,
        )
        self.assertEqual(cmd_hp_flow.pump_target_mode, PUMP_TARGET_MODE_FLOW)
        self.assertGreater(cmd_hp_flow.pressure_target_bar, 7.5)

        cmd_lp_press = safety.decode_safe_dual_action(
            [-0.6, 0.8, 0.0, -0.8],
            previous_pressure_bar=2.5,
            previous_flow_ml_s=6.0,
            target_yield_hint_g=36.0,
            style_prior=adaptive,
            dt_s=0.25,
        )
        self.assertEqual(cmd_lp_press.pump_target_mode, PUMP_TARGET_MODE_PRESSURE)
        self.assertLess(cmd_lp_press.pressure_target_bar, 3.0)

        # Inverse 4D encode -> decode recovers exact caps and pump mode.
        enc4 = safety.encode_dual_action_from_physical(
            pressure_cap_bar=3.0,
            flow_cap_ml_s=5.2,
            yield_stop_g=60.0,
            target_yield_hint_g=57.6,
            pump_target_mode=PUMP_TARGET_MODE_FLOW,
            style_prior=adaptive,
        )
        self.assertEqual(enc4.shape, (4,))
        dec4 = safety.decode_safe_dual_action(
            enc4,
            previous_pressure_bar=3.0,
            previous_flow_ml_s=5.2,
            target_yield_hint_g=57.6,
            style_prior=adaptive,
            dt_s=0.25,
        )
        self.assertEqual(dec4.pump_target_mode, PUMP_TARGET_MODE_FLOW)
        self.assertAlmostEqual(dec4.pressure_target_bar, 3.0, places=4)
        self.assertAlmostEqual(dec4.flow_target_ml_s, 5.2, places=4)

        with self.assertRaises(ValueError):
            safety.decode_safe_dual_action(
                [float("nan"), 0.0, 0.0, 0.0],
                previous_pressure_bar=3.0,
                previous_flow_ml_s=3.0,
                target_yield_hint_g=36.0,
            )

        # 3. 4-action Dual-Limit Actor PyTorch vs pure-NumPy parity + JSON round-trip.
        obs_d = policy_obs_dim(8, dual_limit=True)
        self.assertEqual(obs_d, 12 + 8 + 16)
        torch.manual_seed(19)
        actor = RecurrentTanhGaussianActor(
            obs_dim=obs_d,
            rnn_hidden_dim=16,
            mlp_hidden_dim=16,
            skip_bean_context=True,
            dual_limit=True,
        ).eval()
        art = actor.to_artifact(h3_emb_dim=8, safety_config=safety, world_model_ensemble_size=4, training_steps=5)
        self.assertTrue(art.dual_limit)
        self.assertEqual(art.action_dim, 4)

        rng = np.random.default_rng(23)
        h_pt = None
        h_np = art.initial_hidden()
        for _ in range(5):
            obs_v = rng.normal(0.0, 0.5, size=(obs_d,)).astype(np.float32)
            a_pt, h_pt = actor.act_step(torch.from_numpy(obs_v[None, :]), h_pt, deterministic=True)
            a_np, h_np = art.step_raw_numpy(obs_v, h_np)
            self.assertEqual(a_np.shape, (4,))
            np.testing.assert_allclose(a_np, a_pt.squeeze(0).numpy(), atol=1e-5)
            np.testing.assert_allclose(h_np, h_pt.squeeze(0).numpy(), atol=1e-5)

        reloaded = NeubayActorArtifact.from_dict(json.loads(json.dumps(art.to_dict())))
        self.assertTrue(reloaded.dual_limit)
        reward_art = _make_dummy_reward_artifact(emb_dim=8)
        b_ctx_soup = build_bean_taste_context(
            reward_art,
            BeanPreferenceHistory.empty(),
            dose_in_g=18.0,
            target_yield_hint_g=57.6,
            style_prior=soup,
        )
        self.assertTrue(b_ctx_soup.has_style_prior)
        obs_live = build_live_policy_obs(
            pressure_bar=1.2,
            pump_flow_ml_s=3.0,
            beverage_flow_g_s=2.8,
            weight_g=12.0,
            water_pumped_ml=45.0,
            temperature_c=88.0,
            elapsed_s=8.0,
            prev_pressure_target_bar=3.0,
            prev_yield_stop_g=57.6,
            target_yield_hint_g=57.6,
            bean_context=b_ctx_soup,
            prev_flow_target_ml_s=5.2,
            prev_pump_mode=PUMP_TARGET_MODE_FLOW,
        )
        self.assertEqual(obs_live.shape, (obs_d,))
        cmd_live, _ = reloaded.act_safe(
            obs_live,
            None,
            previous_pressure_bar=3.0,
            previous_flow_ml_s=5.2,
            target_yield_hint_g=57.6,
            style_prior=soup,
        )
        self.assertEqual(cmd_live.pump_target_mode, PUMP_TARGET_MODE_FLOW)
        self.assertLessEqual(cmd_live.pressure_target_bar, 3.5)

        # 3b. Real replay encoding must treat missing flow target in Pressure Mode as unconstrained q_hi (+1.0),
        #     and missing pressure target ("pressure": 0) in Flow Mode as unconstrained p_hi (+1.0)!
        raw_p_only = _make_gaggimate_v8_export(
            shot_id="replay_p_only",
            with_scale=True,
            puck_conductance=0.45,
            steady_pressure_bar=9.0,
            dose_in="18.0",
            timestamp=1_700_000_000,
        )
        ep_p_only = parse_gaggimate_export_payload(raw_p_only, trust_weight=1.0, context_group_key="u_rep")
        # Zero out flow targets to simulate standard Pressure-Mode shot without flow cap.
        ep_p_only.sequence.pump_flow_target_ml_s[:] = 0.0
        b_ctx_ad = build_bean_taste_context(
            reward_art,
            BeanPreferenceHistory.empty(),
            dose_in_g=18.0,
            target_yield_hint_g=36.0,
            style_prior=adaptive,
        )
        ctx_p = PolicyShotContext(
            episode_id=ep_p_only.episode_id,
            user_id="u_rep",
            episode=ep_p_only,
            history=BeanPreferenceHistory.empty(),
            roast_level_code=3.0,
            target_yield_hint_g=36.0,
            bean_context=b_ctx_ad,
            human_h3_reward=0.2,
            style_prior=adaptive,
        )
        rep_p = build_real_replay_episode(ctx_p, safety, dual_limit=True)
        self.assertEqual(rep_p.act.shape[1], 4)
        self.assertAlmostEqual(float(rep_p.act[-1, 1]), 1.0, places=5)   # unconstrained flow ceiling (q_hi)
        self.assertAlmostEqual(float(rep_p.act[-1, 3]), -0.8, places=5)  # Pressure Mode

        # Now simulate Big Sur Soup Flow-Mode shot with pressure_target = 0 (unconstrained pressure cap) & flow = 5.2!
        ep_f_only = parse_gaggimate_export_payload(raw_p_only, trust_weight=1.0, context_group_key="u_rep")
        ep_f_only.sequence.pump_target_mode[:] = PUMP_TARGET_MODE_FLOW
        ep_f_only.sequence.pressure_target_bar[:] = 0.0
        ep_f_only.sequence.pump_flow_target_ml_s[:] = 5.2
        ctx_f = PolicyShotContext(
            episode_id="replay_f_soup",
            user_id="u_rep",
            episode=ep_f_only,
            history=BeanPreferenceHistory.empty(),
            roast_level_code=2.0,
            target_yield_hint_g=57.6,
            bean_context=b_ctx_ad,
            human_h3_reward=0.3,
            style_prior=adaptive,
        )
        rep_f = build_real_replay_episode(ctx_f, safety, dual_limit=True)
        self.assertAlmostEqual(float(rep_f.act[-1, 0]), 1.0, places=5)   # unconstrained pressure ceiling (p_hi)
        self.assertAlmostEqual(float(rep_f.act[-1, 3]), +0.8, places=5)  # Flow Mode

        # 3c. Continuous & physically consistent training corridor sampling:
        #     Cold Beans span presets + continuous corridors; Warm Beans NEVER receive contradictory boxes!
        rng_sp = np.random.default_rng(77)
        cold_ids: set[str] = set()
        for _ in range(120):
            sp_c, ovr_y = sample_training_style_prior(ctx_p, rng_sp, cold_randomization_prob=1.0, continuous_corridor_prob=0.5)
            self.assertIsNotNone(sp_c)
            self.assertTrue(ovr_y)
            assert sp_c is not None
            cold_ids.add(sp_c.style_id)
        self.assertIn("rand_cold", cold_ids)
        self.assertIn("soup_low_pressure", cold_ids)
        self.assertIn("classic_9bar", cold_ids)

        def _make_feat(peak_p: float, ratio: float) -> RewardShotFeatures:
            vals = [0.0] * REWARD_FEATURE_DIM
            vals[0] = ratio
            vals[1] = 18.0
            vals[9] = peak_p
            return RewardShotFeatures(tuple(vals))

        # Warm Classic 9-Bar user: must NEVER be assigned SOUP or Modern Turbo!
        hist_c9 = BeanPreferenceHistory(
            comparisons=(HistoricalPreferenceObservation(_make_feat(9.0, 2.0), _make_feat(2.2, 3.3), 1.0),),
            prior_shot_features=(_make_feat(9.0, 2.0), _make_feat(2.2, 3.3)),
        )
        ctx_warm_c9 = PolicyShotContext(
            episode_id="warm_c9",
            user_id="u_w",
            episode=ep_p_only,
            history=hist_c9,
            roast_level_code=3.0,
            target_yield_hint_g=36.0,
            bean_context=build_bean_taste_context(reward_art, hist_c9, dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=adaptive),
            human_h3_reward=0.4,
            style_prior=adaptive,
        )
        c9_ids: set[str] = set()
        for _ in range(120):
            sp_w, ovr_y = sample_training_style_prior(ctx_warm_c9, rng_sp, warm_randomization_prob=1.0, continuous_corridor_prob=0.5)
            self.assertIsNotNone(sp_w)
            self.assertFalse(ovr_y)
            assert sp_w is not None
            self.assertLessEqual(sp_w.min_pressure_bar, 9.0)
            self.assertGreaterEqual(sp_w.max_pressure_bar, 9.0)
            self.assertNotIn(sp_w.style_id, {"soup_low_pressure", "modern_turbo"})
            c9_ids.add(sp_w.style_id)
        self.assertIn("classic_9bar", c9_ids)
        self.assertIn("rand_warm", c9_ids)

        # Warm SOUP user: must NEVER be forced into Classic 9-Bar Pressure Mode!
        hist_soup = BeanPreferenceHistory(
            comparisons=(HistoricalPreferenceObservation(_make_feat(2.2, 3.4), _make_feat(9.0, 2.0), 1.0),),
            prior_shot_features=(_make_feat(2.2, 3.4), _make_feat(9.0, 2.0)),
        )
        ctx_warm_soup = PolicyShotContext(
            episode_id="warm_soup",
            user_id="u_w",
            episode=ep_f_only,
            history=hist_soup,
            roast_level_code=2.0,
            target_yield_hint_g=58.0,
            bean_context=build_bean_taste_context(reward_art, hist_soup, dose_in_g=18.0, target_yield_hint_g=58.0, style_prior=adaptive),
            human_h3_reward=0.4,
            style_prior=adaptive,
        )
        soup_ids: set[str] = set()
        for _ in range(120):
            sp_s, ovr_y = sample_training_style_prior(ctx_warm_soup, rng_sp, warm_randomization_prob=1.0, continuous_corridor_prob=0.5)
            self.assertIsNotNone(sp_s)
            self.assertFalse(ovr_y)
            assert sp_s is not None
            self.assertLessEqual(sp_s.min_pressure_bar, 2.2)
            self.assertGreaterEqual(sp_s.max_pressure_bar, 2.2)
            self.assertNotEqual(sp_s.primary_pump_mode, STYLE_MODE_PRESSURE)
            soup_ids.add(sp_s.style_id)
        self.assertIn("soup_low_pressure", soup_ids)
        self.assertIn("rand_warm", soup_ids)

        # 4. End-to-end Dual-Limit training service on CPU with zero safety violations!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            reward_path = tmp_path / "h3.json"
            FilePreferenceRewardStore(reward_path).save_artifact(
                reward_art,
                PreferenceRewardEvalMetrics(8, 4, 0.75, 0.8, 0.85, 0.85, 0.55, 1.0),
            )
            wm = VectorizedHydraulicGRUEnsemble(ensemble_size=4, hidden_dim=16, num_layers=1, dual_limit_physics=True)
            wm_cfg = HydraulicWorldModelConfig(hidden_dim=16, ensemble_size=4, epochs=1, device="cpu", seed=3)
            wm_path = tmp_path / "wm_k4.json"
            FileHydraulicWorldModelStore(wm_path).save_checkpoint(
                export_world_model_checkpoint(wm, wm_cfg),
                HydraulicWorldModelEvalMetrics(8, 8, 0, 0.5, 0.5, 0.3, 0.2, 0.4, 2.0, 3.0, None, ensemble_size=4),
            )
            episodes, rated_shots, pref_pairs = [], [], []
            for u_idx in range(4):
                uid = f"dl_u{u_idx}"
                u_sids = []
                for s_idx in range(3):
                    ts = 1_700_000_000 + u_idx * 10_000 + s_idx * 600
                    p_set = 3.0 if s_idx == 0 else (6.0 if s_idx == 1 else 9.0)
                    raw = _make_gaggimate_v8_export(
                        shot_id=f"{uid}_s{s_idx}",
                        with_scale=True,
                        puck_conductance=0.6 + 0.1 * s_idx,
                        steady_pressure_bar=p_set,
                        dose_in="18.0",
                        timestamp=ts,
                    )
                    ep = parse_gaggimate_export_payload(raw, trust_weight=1.0, context_group_key=uid)
                    episodes.append(ep)
                    seq = ep.sequence
                    elapsed = np.arange(seq.step_count, dtype=np.float64) * ep.dt_s
                    f22 = extract_reward_features_22d(
                        elapsed_s=elapsed,
                        pressure_bar=seq.pressure_bar,
                        pressure_target_bar=seq.pressure_target_bar,
                        beverage_flow_gs=seq.beverage_flow_g_s,
                        weight_g=seq.weight_g,
                        temperature_c=seq.temperature_c,
                        valve_open=seq.valve_open,
                        dose_g=18.0,
                        beverage_out_g=ep.terminal_yield_g,
                        shot_time_s=float(elapsed[-1]),
                        roast_level_code=3.0,
                    )
                    rated_shots.append(RatedPreferenceShot(ep.episode_id, uid, f"b_{u_idx}", ts, f22, trust_weight=0.5))
                    u_sids.append((ep.episode_id, ts))
                pref_pairs.append(
                    BeanPreferencePair(f"p_{u_idx}", uid, f"b_{u_idx}", u_sids[1][0], u_sids[0][0], 1, 2.0, u_sids[1][1], 0.5)
                )
            hyd_cache = tmp_path / "hyd.npz"
            rat_cache = tmp_path / "rat.npz"
            build_packed_hydraulic_cache(episodes, hyd_cache)
            build_packed_preference_cache(rated_shots, pref_pairs, rat_cache)

            out_path = tmp_path / "dual_actor.json"
            cfg_dl = NeubayTrainingConfig(
                rnn_hidden_dim=16,
                mlp_hidden_dim=16,
                critic_ensemble_size=4,
                redq_subset_size=2,
                rollout_batch_size=4,
                train_batch_size=4,
                total_iterations=2,
                updates_per_iteration=2,
                warmup_rollout_batches=1,
                eval_episode_count=3,
                skip_bean_context=True,
                dual_limit=True,
                soup_sample_prob=0.25,
                style_randomization_prob=0.5,
                safety=PolicySafetyConfig(min_pressure_bar=0.5, max_shot_steps=50, min_shot_steps=12),
                device="cpu",
                seed=11,
            )
            svc = NeubayPolicyTrainingService(
                hydraulic_source=PackedHydraulicCacheSource(hyd_cache),
                preference_source=PackedPreferenceRewardSource(rat_cache),
                world_model_store=FileHydraulicWorldModelStore(wm_path),
                reward_store=FilePreferenceRewardStore(reward_path),
                policy_store=FileNeubayPolicyStore(out_path),
                config=cfg_dl,
                eval_user_fraction=0.25,
            )
            rep = svc.run()
            self.assertTrue(rep.artifact_saved)
            self.assertTrue(rep.artifact.dual_limit)
            self.assertEqual(rep.artifact.action_dim, 4)
            self.assertEqual(rep.metrics.actor_audit.safety_violations, 0)

    def test_centered_par_zero_centered_entropy_and_balanced_soup_mix(self) -> None:
        from espresso_rl.optimizers.neubay_actor_critic import (
            NeubayActorCriticTrainer,
            apply_terminal_centered_par,
            build_real_replay_episode,
            centered_par_reward,
            compute_observable_par_references,
            resolve_observable_par_ref,
        )

        # 1. Pure centered PAR bounds & invalid-input rejections.
        self.assertAlmostEqual(centered_par_reward(0.0), 0.0, places=9)
        self.assertGreater(centered_par_reward(2.0), 0.7)
        self.assertLess(centered_par_reward(100.0), 1.000001)
        self.assertGreater(centered_par_reward(-100.0), -1.000001)
        self.assertAlmostEqual(centered_par_reward(-1.5), -centered_par_reward(1.5), places=9)
        for bad_m in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                centered_par_reward(bad_m)
        with self.assertRaises(ValueError):
            compute_observable_par_references([])
        for bad_p in (-0.1, 0.6, float("nan")):
            with self.assertRaises(ValueError):
                NeubayTrainingConfig(equipped_soup_real_prob=bad_p)

        # 2. Observable PAR references distinguish Cold/Warm Open & SOUP cleanly without leakage.
        reward_art = _make_dummy_reward_artifact(emb_dim=8)
        ep_c9 = parse_gaggimate_export_payload(
            _make_gaggimate_v8_export(shot_id="par_c9", with_scale=True, puck_conductance=0.55, steady_pressure_bar=9.0),
            trust_weight=1.0,
        )
        ep_sp = parse_gaggimate_export_payload(
            _make_gaggimate_v8_export(shot_id="par_sp", with_scale=True, puck_conductance=1.80, steady_pressure_bar=2.5),
            trust_weight=1.0,
        )
        b_cold = build_bean_taste_context(reward_art, BeanPreferenceHistory.empty(), dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=BrewStylePrior.open_adaptive())
        dummy_f = extract_reward_features_22d(
            elapsed_s=np.arange(ep_c9.step_count, dtype=np.float64) * ep_c9.dt_s,
            pressure_bar=ep_c9.sequence.pressure_bar,
            pressure_target_bar=ep_c9.sequence.pressure_target_bar,
            beverage_flow_gs=ep_c9.sequence.beverage_flow_g_s,
            weight_g=ep_c9.sequence.weight_g,
            temperature_c=ep_c9.sequence.temperature_c,
            valve_open=ep_c9.sequence.valve_open,
            dose_g=18.0,
            beverage_out_g=ep_c9.terminal_yield_g,
            shot_time_s=float((ep_c9.step_count - 1) * ep_c9.dt_s),
            roast_level_code=3.0,
        )
        h_warm = BeanPreferenceHistory(
            comparisons=(HistoricalPreferenceObservation(dummy_f, dummy_f, confidence=1.0),),
            prior_shot_features=(dummy_f,),
        )
        b_warm = build_bean_taste_context(reward_art, h_warm, dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=BrewStylePrior.open_adaptive())
        b_soup_cold = build_bean_taste_context(reward_art, BeanPreferenceHistory.empty(), dose_in_g=18.0, target_yield_hint_g=54.0, style_prior=BrewStylePrior.soup())
        b_soup_warm = build_bean_taste_context(reward_art, h_warm, dose_in_g=18.0, target_yield_hint_g=54.0, style_prior=BrewStylePrior.soup())

        c_cold = PolicyShotContext("c_cold", "u1", ep_c9, BeanPreferenceHistory.empty(), 0.0, 36.0, b_cold, -0.40, BrewStylePrior.open_adaptive())
        c_warm = PolicyShotContext("c_warm", "u1", ep_c9, h_warm, 0.0, 36.0, b_warm, -0.10, BrewStylePrior.open_adaptive())
        c_sp_c = PolicyShotContext("c_sp_c", "u2", ep_sp, BeanPreferenceHistory.empty(), 0.0, 54.0, b_soup_cold, -1.10, BrewStylePrior.soup())
        c_sp_w = PolicyShotContext("c_sp_w", "u2", ep_sp, h_warm, 0.0, 54.0, b_soup_warm, -0.70, BrewStylePrior.soup())

        refs = compute_observable_par_references([c_cold, c_warm, c_sp_c, c_sp_w])
        self.assertAlmostEqual(resolve_observable_par_ref(c_cold, refs), -0.75, places=6)
        self.assertAlmostEqual(resolve_observable_par_ref(c_warm, refs), -0.40, places=6)
        self.assertAlmostEqual(resolve_observable_par_ref(c_sp_c, refs), -1.10, places=6)
        self.assertAlmostEqual(resolve_observable_par_ref(c_sp_w, refs), -0.70, places=6)
        sp_rand_long = BrewStylePrior("rand_cold", 1.0, 8.5, 0.5, 6.0, default_brew_ratio=3.4)
        c_rand_long = PolicyShotContext("c_rl", "u3", ep_c9, BeanPreferenceHistory.empty(), 0.0, 61.0, b_cold, -0.5, sp_rand_long)
        self.assertTrue(bool(np.isfinite(resolve_observable_par_ref(c_rand_long, refs))))

        # 3. End-to-end trainer run on CPU with gamma=1.0, Centered PAR, Zero-Centered Entropy, and Balanced SOUP mix.
        wm = VectorizedHydraulicGRUEnsemble(ensemble_size=4, hidden_dim=16, num_layers=1, dual_limit_physics=True)
        cfg = NeubayTrainingConfig(
            rnn_hidden_dim=16,
            mlp_hidden_dim=16,
            critic_ensemble_size=4,
            redq_subset_size=2,
            gamma=1.0,
            reward_scale=20.0,
            rollout_batch_size=4,
            train_batch_size=4,
            total_iterations=2,
            updates_per_iteration=2,
            warmup_rollout_batches=1,
            eval_episode_count=4,
            skip_bean_context=True,
            dual_limit=True,
            use_centered_par=True,
            zero_center_entropy_baseline=True,
            equipped_soup_real_prob=0.10,
            soup_sample_prob=0.25,
            style_randomization_prob=0.5,
            safety=PolicySafetyConfig(min_pressure_bar=0.5, max_shot_steps=40, min_shot_steps=12),
            device="cpu",
            seed=19,
        )
        trainer = NeubayActorCriticTrainer(cfg)
        art, metrics = trainer.train_and_evaluate(
            world_model=wm,
            reward_artifact=reward_art,
            train_contexts=[c_cold, c_warm, c_sp_c, c_sp_w],
            eval_contexts=[c_cold, c_warm, c_sp_c, c_sp_w],
        )
        self.assertEqual(metrics.actor_audit.safety_violations, 0)
        self.assertTrue(art.dual_limit)
        ep_dummy = build_real_replay_episode(c_cold, cfg.safety, dual_limit=True, reward_artifact=reward_art)
        apply_terminal_centered_par(ep_dummy, terminal_score=0.25, r_ref=-0.75)
        self.assertTrue(np.all(ep_dummy.rew[:-1] == 0.0))
        self.assertAlmostEqual(float(ep_dummy.rew[-1]), centered_par_reward(1.0), places=6)

    def test_three_mode_contextual_control_mode_override_ceiling_projection_and_training(self) -> None:
        from espresso_rl.adapters.gaggimate_mqtt import GaggimateMQTTClient
        from espresso_rl.config import Config
        from espresso_rl.domain.events import OptimizerSettingsEvent
        from espresso_rl.domain.live_telemetry import LiveShotStartedEvent
        from espresso_rl.domain.neubay_policy import (
            CONTROL_MODE_ADAPTIVE,
            CONTROL_MODE_FLOW_ONLY,
            CONTROL_MODE_PRESSURE_ONLY,
            STYLE_MODE_ADAPTIVE,
            STYLE_MODE_FLOW,
            STYLE_MODE_PRESSURE,
            apply_control_mode_override,
            control_mode_override_name,
            normalize_control_mode_override,
            resolve_initial_live_targets,
        )
        from espresso_rl.optimizers.neubay_actor_critic import (
            NeubayActorCriticTrainer,
            NeubayClosedLoopSimulator,
            NeubayTrainingConfig,
            PolicyShotContext,
            _project_dual_mode_actions,
        )

        # 1. Zero-trust normalization & invalid input rejections.
        self.assertEqual(normalize_control_mode_override(None), STYLE_MODE_ADAPTIVE)
        self.assertEqual(normalize_control_mode_override("adaptive"), STYLE_MODE_ADAPTIVE)
        self.assertEqual(normalize_control_mode_override("PRESSURE_ONLY"), STYLE_MODE_PRESSURE)
        self.assertEqual(normalize_control_mode_override("flow_only"), STYLE_MODE_FLOW)
        self.assertEqual(normalize_control_mode_override(1), STYLE_MODE_PRESSURE)
        self.assertEqual(control_mode_override_name(2), CONTROL_MODE_FLOW_ONLY)
        for bad_mode in (True, False, -1, 3, "turbo", 1.5):
            with self.assertRaises(ValueError):
                normalize_control_mode_override(bad_mode)  # type: ignore[arg-type]
        for bad_p in (-0.05, 0.85, float("nan")):
            with self.assertRaises(ValueError):
                NeubayTrainingConfig(control_mode_randomization_prob=bad_p)

        # 2. Single-mode ceiling semantics: hold inactive ceiling at q_hi / p_hi (never zeroed!).
        safety = PolicySafetyConfig(
            min_pressure_bar=0.5,
            max_pressure_bar=10.5,
            max_pressure_slew_bar_s=3.0,
            min_flow_ml_s=0.4,
            max_flow_ml_s=8.0,
            max_flow_slew_ml_s2=4.0,
            max_yield_stop_g=85.0,
        )
        base = BrewStylePrior.open_adaptive()
        sp_press = apply_control_mode_override(base, CONTROL_MODE_PRESSURE_ONLY)
        sp_flow = apply_control_mode_override(base, CONTROL_MODE_FLOW_ONLY)
        self.assertIs(apply_control_mode_override(base, CONTROL_MODE_ADAPTIVE), base)
        self.assertEqual(sp_press.primary_pump_mode, STYLE_MODE_PRESSURE)
        self.assertEqual(sp_flow.primary_pump_mode, STYLE_MODE_FLOW)
        self.assertAlmostEqual(sp_press.max_pressure_bar, base.max_pressure_bar)
        self.assertAlmostEqual(sp_flow.max_flow_ml_s, base.max_flow_ml_s)

        # Tick-0 initial targets hold inactive ceiling open immediately (even on non-adaptive profile).
        p0_p, q0_p, m0_p = resolve_initial_live_targets(
            is_adaptive_profile=False,
            style_prior=sp_press,
            safety_config=safety,
            base_pump_mode=PUMP_TARGET_MODE_FLOW,
            base_pressure_target_bar=6.0,
            base_flow_target_ml_s=2.0,
        )
        self.assertEqual(m0_p, PUMP_TARGET_MODE_PRESSURE)
        self.assertAlmostEqual(p0_p, 6.0, places=5)
        self.assertAlmostEqual(q0_p, 8.0, places=5)

        p0_f, q0_f, m0_f = resolve_initial_live_targets(
            is_adaptive_profile=False,
            style_prior=sp_flow,
            safety_config=safety,
            base_pump_mode=PUMP_TARGET_MODE_PRESSURE,
            base_pressure_target_bar=4.0,
            base_flow_target_ml_s=2.5,
        )
        self.assertEqual(m0_f, PUMP_TARGET_MODE_FLOW)
        self.assertAlmostEqual(p0_f, 10.5, places=5)
        self.assertAlmostEqual(q0_f, 2.5, places=5)

        # Action decoding holds inactive ceiling at q_hi (Pressure-Only) or p_hi (Flow-Only), never zeroing.
        cmd_p = safety.decode_safe_dual_action(
            [0.2, -1.0, 0.0, +0.95],
            previous_pressure_bar=6.0,
            previous_flow_ml_s=1.0,
            target_yield_hint_g=36.0,
            style_prior=sp_press,
            dt_s=0.25,
        )
        self.assertEqual(cmd_p.pump_target_mode, PUMP_TARGET_MODE_PRESSURE)
        self.assertAlmostEqual(cmd_p.flow_target_ml_s, 8.0, places=5)

        cmd_f = safety.decode_safe_dual_action(
            [-1.0, -0.2, 0.0, -0.95],
            previous_pressure_bar=2.0,
            previous_flow_ml_s=3.5,
            target_yield_hint_g=36.0,
            style_prior=sp_flow,
            dt_s=0.25,
        )
        self.assertEqual(cmd_f.pump_target_mode, PUMP_TARGET_MODE_FLOW)
        self.assertAlmostEqual(cmd_f.pressure_target_bar, 10.5, places=5)

        # 3. Critic action projection pins inactive dims and routes gradients cleanly ONLY to active channels.
        obs_proj = torch.zeros((3, 2, 24), dtype=torch.float32)
        obs_proj[0, :, 12 + 7] = 0.0  # Pressure-Only
        obs_proj[1, :, 12 + 7] = 1.0  # Flow-Only
        obs_proj[2, :, 12 + 7] = 0.5  # Adaptive
        raw_act = torch.zeros((3, 2, 4), dtype=torch.float32, requires_grad=True)
        proj = _project_dual_mode_actions(obs_proj, raw_act, live_dim=12)
        self.assertAlmostEqual(float(proj[0, 0, 1].item()), 1.0, places=6)
        self.assertAlmostEqual(float(proj[0, 0, 3].item()), -0.8, places=6)
        self.assertAlmostEqual(float(proj[1, 0, 0].item()), 1.0, places=6)
        self.assertAlmostEqual(float(proj[1, 0, 3].item()), 0.8, places=6)
        proj.sum().backward()
        assert raw_act.grad is not None
        np.testing.assert_allclose(raw_act.grad[0, 0].numpy(), [1.0, 0.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(raw_act.grad[1, 0].numpy(), [0.0, 1.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(raw_act.grad[2, 0].numpy(), [1.0, 1.0, 1.0, 1.0], atol=1e-6)

        # 4. Canonical events & MQTT adapter translation validate live_assist_pump_mode.
        ev_start = LiveShotStartedEvent(
            shot_id="s1",
            install_id="inst1",
            machine_id="gaggimate:aa11",
            timestamp_ms=1_700_000_000_000,
            sample_interval_ms=250,
            weight_source="scale",
            flow_source="scale",
            live_assist_pump_mode="flow_only",
        )
        self.assertEqual(ev_start.live_assist_pump_mode, CONTROL_MODE_FLOW_ONLY)
        with self.assertRaises(ValueError):
            LiveShotStartedEvent(
                shot_id="s2",
                install_id="inst1",
                machine_id="gaggimate:aa11",
                timestamp_ms=1_700_000_000_000,
                sample_interval_ms=250,
                weight_source="scale",
                flow_source="scale",
                live_assist_pump_mode="bogus_mode",
            )
        opt_ev = OptimizerSettingsEvent(
            install_id="inst1",
            machine_id="gaggimate:aa11",
            timestamp=1_700_000_000,
            live_assist_pump_mode="pressure_only",
        )
        self.assertEqual(opt_ev.live_assist_pump_mode, CONTROL_MODE_PRESSURE_ONLY)

        noop = lambda _ev: None
        mqtt_client = GaggimateMQTTClient(Config(mqtt_host="localhost"), noop, noop, noop, noop, noop)
        translated = mqtt_client.translate_live_shot_payload(
            {
                "event_type": "live_shot_started",
                "schema_version": 1,
                "shot_id": "shot_m1",
                "machine_id": "gaggimate:aa11",
                "timestamp_ms": 1_700_000_000_000,
                "sample_interval_ms": 250,
                "weight_source": "scale",
                "flow_source": "scale",
                "live_assist_pump_mode": "pressure_only",
            },
            "aa11",
        )
        self.assertIsInstance(translated, LiveShotStartedEvent)
        self.assertEqual(translated.live_assist_pump_mode, CONTROL_MODE_PRESSURE_ONLY)

        # 5. Simulator & trainer smoke test with control_mode_randomization_prob=0.40 and 0 safety violations.
        reward_art = _make_dummy_reward_artifact(emb_dim=8)
        ep_c9 = parse_gaggimate_export_payload(
            _make_gaggimate_v8_export(shot_id="cm_c9", with_scale=True, puck_conductance=0.55, steady_pressure_bar=9.0),
            trust_weight=1.0,
        )
        b_p = build_bean_taste_context(reward_art, BeanPreferenceHistory.empty(), dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=sp_press)
        b_f = build_bean_taste_context(reward_art, BeanPreferenceHistory.empty(), dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=sp_flow)
        b_a = build_bean_taste_context(reward_art, BeanPreferenceHistory.empty(), dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=base)
        c_p = PolicyShotContext("c_p", "u1", ep_c9, BeanPreferenceHistory.empty(), 0.0, 36.0, b_p, 0.0, sp_press)
        c_f = PolicyShotContext("c_f", "u2", ep_c9, BeanPreferenceHistory.empty(), 0.0, 36.0, b_f, 0.0, sp_flow)
        c_a = PolicyShotContext("c_a", "u3", ep_c9, BeanPreferenceHistory.empty(), 0.0, 36.0, b_a, 0.0, base)

        wm = VectorizedHydraulicGRUEnsemble(ensemble_size=4, hidden_dim=16, num_layers=1, dual_limit_physics=True)
        cfg = NeubayTrainingConfig(
            rnn_hidden_dim=16,
            mlp_hidden_dim=16,
            critic_ensemble_size=4,
            redq_subset_size=2,
            gamma=1.0,
            reward_scale=20.0,
            rollout_batch_size=4,
            train_batch_size=4,
            total_iterations=2,
            updates_per_iteration=2,
            warmup_rollout_batches=1,
            eval_episode_count=3,
            skip_bean_context=True,
            dual_limit=True,
            use_centered_par=True,
            zero_center_entropy_baseline=True,
            control_mode_randomization_prob=0.40,
            safety=PolicySafetyConfig(min_pressure_bar=0.5, max_pressure_bar=10.5, max_flow_ml_s=8.0, max_shot_steps=32, min_shot_steps=12),
            device="cpu",
            seed=23,
        )
        trainer = NeubayActorCriticTrainer(cfg)
        art, metrics = trainer.train_and_evaluate(
            world_model=wm,
            reward_artifact=reward_art,
            train_contexts=[c_a, c_p, c_f],
            eval_contexts=[c_a, c_p, c_f],
        )
        self.assertEqual(metrics.actor_audit.safety_violations, 0)
        sim = NeubayClosedLoopSimulator(world_model=wm, reward_artifact=reward_art, safety_config=cfg.safety, device=torch.device("cpu"))
        from espresso_rl.optimizers.model_auditor import actor_from_artifact

        rb = sim.rollout_batch(
            actor_from_artifact(art, device=torch.device("cpu")),
            [c_p, c_f],
            rng=np.random.default_rng(7),
            deterministic=True,
            return_executed_actions=True,
        )
        self.assertEqual(rb.safety_violations, 0)
        assert rb.commanded_flows_ml_s is not None and rb.commanded_pressures_bar is not None and rb.commanded_flow_modes is not None
        t0 = rb.episodes[0].obs.shape[0]
        t1 = rb.episodes[1].obs.shape[0]
        np.testing.assert_allclose(rb.commanded_flows_ml_s[0, :t0], 8.0, atol=1e-5)
        np.testing.assert_allclose(rb.commanded_flow_modes[0, :t0], 0.0, atol=1e-5)
        np.testing.assert_allclose(rb.commanded_pressures_bar[1, :t1], 10.5, atol=1e-5)
        np.testing.assert_allclose(rb.commanded_flow_modes[1, :t1], 1.0, atol=1e-5)

    def test_fast_gru_td_lambda_and_critic_head_slicing_exact_parity(self) -> None:
        from espresso_rl.optimizers.neubay_actor_critic import (
            RecurrentPolicyEncoder,
            VectorizedRedqCriticEnsemble,
            compute_redq_td_lambda_targets,
        )

        torch.manual_seed(13)
        # 1. RecurrentPolicyEncoder.forward_sequence (_VF.gru on CPU) matches step-by-step .step() & gradients!
        enc = RecurrentPolicyEncoder(obs_dim=20, hidden_dim=16)
        x = torch.randn((3, 18, 20), dtype=torch.float32, requires_grad=True)
        h0 = torch.randn((3, 16), dtype=torch.float32)

        enc.eval()
        with torch.no_grad():
            z_seq, h_last = enc.forward_sequence(x, h0)
            h_cur = h0.clone()
            step_outs = []
            for t in range(x.shape[1]):
                h_cur = enc.step(x[:, t, :], h_cur)
                step_outs.append(h_cur)
            z_step = torch.stack(step_outs, dim=1)
            self.assertLess(float((z_seq - z_step).abs().max().item()), 1e-5)
            self.assertLess(float((h_last - h_cur).abs().max().item()), 1e-5)

        # Gradients match between forward_sequence and step-by-step recurrence.
        enc.train()
        x1 = x.detach().clone().requires_grad_(True)
        z1, _ = enc.forward_sequence(x1, h0)
        z1.sum().backward()
        g_seq = x1.grad.detach().clone()  # type: ignore[union-attr]
        enc.zero_grad(set_to_none=True)
        x2 = x.detach().clone().requires_grad_(True)
        h_cur = h0.clone()
        outs_g = []
        for t in range(x2.shape[1]):
            h_cur = enc.step(x2[:, t, :], h_cur)
            outs_g.append(h_cur)
        torch.stack(outs_g, dim=1).sum().backward()
        g_step = x2.grad.detach().clone()  # type: ignore[union-attr]
        self.assertLess(float((g_seq - g_step).abs().max().item()), 1e-4)

        # 2. Vectorized compute_redq_td_lambda_targets matches scalar backward recurrence on multi-done,
        #    td_lambda=0.0, and terminal_bootstrap inputs!
        rew = torch.randn((4, 25), dtype=torch.float32)
        done = torch.zeros((4, 25), dtype=torch.float32)
        done[:, 8] = 1.0
        done[:, 17] = 1.0
        done[:, 24] = 1.0
        v_next = torch.randn((4, 25), dtype=torch.float32)
        t_boot = torch.randn((4, 25), dtype=torch.float32)

        for lam in (0.95, 0.0):
            for tb in (None, t_boot):
                got = compute_redq_td_lambda_targets(rew, done, v_next, gamma=0.995, td_lambda=lam, terminal_bootstrap=tb)
                ref = torch.zeros_like(rew)
                g_next = torch.zeros(4, dtype=torch.float32)
                for t in range(24, -1, -1):
                    nd = 1.0 - done[:, t]
                    tv = done[:, t] * tb[:, t] if tb is not None else 0.0
                    g_cur = rew[:, t] + tv + 0.995 * nd * ((1.0 - lam) * v_next[:, t] + lam * g_next)
                    ref[:, t] = g_cur
                    g_next = g_cur
                self.assertLess(float((got - ref).abs().max().item()), 1e-5)

        # 3. VectorizedRedqCriticEnsemble head_indices slicing matches full ensemble indexing!
        critic = VectorizedRedqCriticEnsemble(obs_dim=20, rnn_hidden_dim=16, mlp_hidden_dim=16, ensemble_size=6).eval()
        act = torch.randn((3, 18, 2), dtype=torch.float32)
        sub_idx = torch.tensor([4, 1], dtype=torch.long)
        with torch.no_grad():
            q_full, z_full = critic.forward_sequence(x.detach(), act)
            q_sub, z_sub = critic.forward_sequence(x.detach(), act, head_indices=sub_idx)
            self.assertEqual(tuple(q_sub.shape), (2, 3, 18))
            self.assertLess(float((q_sub - q_full.index_select(0, sub_idx)).abs().max().item()), 1e-5)
            self.assertLess(float((z_sub - z_full).abs().max().item()), 1e-6)


if __name__ == "__main__":
    unittest.main()
