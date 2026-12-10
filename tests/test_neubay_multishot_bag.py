from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from espresso_rl.domain.esp32_binary_codec import encode_actor_bin
from espresso_rl.domain.hydraulic_world_model import DoseSource, HydraulicTrainingEpisode, WeightSource
from espresso_rl.domain.models import FIXED_CADENCE_SAMPLE_INTERVAL_MS, FixedCadenceShotSequence
from espresso_rl.domain.neubay_policy import (
    HISTORY_BAG_STATE_EXTRA_DIM,
    HISTORY_ENCODING_DEEPSETS_BAG,
    BrewStylePrior,
    NeubayActorArtifact,
    PolicySafetyConfig,
    bean_context_dim,
    build_bean_taste_context,
    extract_history_pair_tensors,
    invert_preference_history,
    policy_obs_dim,
)
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    BeanPreferenceHistory,
    HistoricalPreferenceObservation,
    PreferenceRewardArtifact,
    RewardShotFeatures,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.optimizers.hydraulic_world_model_trainer import VectorizedHydraulicGRUEnsemble
from espresso_rl.optimizers.model_auditor import actor_from_artifact
from espresso_rl.optimizers.neubay_actor_critic import (
    NeubayActorCriticTrainer,
    NeubayClosedLoopSimulator,
    NeubayTrainingConfig,
    PolicyShotContext,
    RecurrentTanhGaussianActor,
    advance_stationary_history,
    compute_redq_td_lambda_targets,
)


def _dummy_h3(emb_dim: int = 8, hidden_dim: int = 16) -> PreferenceRewardArtifact:
    rng = np.random.default_rng(77)
    d = REWARD_FEATURE_DIM
    return PreferenceRewardArtifact(
        feature_median=tuple([0.0] * d),
        feature_scale=tuple([1.0] * d),
        g_lin=tuple(rng.normal(0.0, 0.1, size=d).tolist()),
        g_quad=tuple([-0.02] * d),
        g_rel_quad=tuple([-0.01] * d),
        phi_fc1_weight=tuple(tuple(row) for row in rng.normal(0.0, 0.2, size=(hidden_dim, 2 * d)).tolist()),
        phi_fc1_bias=tuple([0.0] * hidden_dim),
        phi_ln_weight=tuple([1.0] * hidden_dim),
        phi_ln_bias=tuple([0.0] * hidden_dim),
        phi_fc2_weight=tuple(tuple(row) for row in rng.normal(0.0, 0.2, size=(emb_dim, hidden_dim)).tolist()),
        phi_fc2_bias=tuple([0.0] * emb_dim),
        log_lengthscale=0.0,
        kernel_weight=2.0,
        temperature=1.0,
        max_history_pairs=10,
        use_local_override=True,
        prior_strength=1.0,
        local_prior_decay=0.8,
    )


def _shot_feat(*, ratio: float, peak_p: float, mean_p: float, time_s: float = 28.0, flow: float = 1.4) -> RewardShotFeatures:
    vals = [
        ratio,
        18.0,
        time_s,
        4.0,
        flow,
        flow * 0.8,
        flow,
        flow * 1.1,
        0.1,
        peak_p,
        mean_p,
        max(0.0, peak_p - mean_p),
        0.1,
        92.0,
        flow / max(peak_p ** 0.5, 0.5),
        flow / max(peak_p ** 0.5, 0.5),
        0.05,
        1.0,
        0.1,
        0.2,
        0.2,
        0.0,
    ]
    return RewardShotFeatures(tuple(float(v) for v in vals))


def _dummy_episode(ep_id: str, *, peak_p: float = 8.5, ratio: float = 2.0, steps: int = 32) -> HydraulicTrainingEpisode:
    p = np.linspace(1.0, peak_p, steps, dtype=np.float32)
    q = np.full(steps, (18.0 * ratio) / (steps * 0.25), dtype=np.float32)
    w = np.cumsum(q * 0.25).astype(np.float32)
    mode = PUMP_TARGET_MODE_FLOW if peak_p <= 3.5 else PUMP_TARGET_MODE_PRESSURE
    seq = FixedCadenceShotSequence(
        sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
        pressure_bar=p,
        pressure_target_bar=p,
        pump_flow_ml_s=q,
        pump_flow_target_ml_s=q,
        beverage_flow_g_s=q,
        weight_g=w,
        temperature_c=np.full(steps, 92.0, dtype=np.float32),
        temperature_target_c=np.full(steps, 92.0, dtype=np.float32),
        pump_target_mode=np.full(steps, mode, dtype=np.uint8),
        valve_open=np.ones(steps, dtype=np.uint8),
    )
    return HydraulicTrainingEpisode(
        episode_id=ep_id,
        source_adapter="unit_test",
        sequence=seq,
        water_pumped_ml=w + 10.0,
        scale_observed_mask=np.ones(steps, dtype=np.uint8),
        weight_source=WeightSource.SCALE,
        dose_in_g=18.0,
        dose_observed=True,
        dose_source=DoseSource.STRUCTURED,
        terminal_yield_g=float(w[-1]),
        terminal_yield_observed=True,
        trust_weight=1.0,
        context_group_key="bag_test",
    )


class TestNeubayMultishotBag(unittest.TestCase):
    def test_deepsets_bag_encoding_distinguishes_shot1_shot2_and_shot3(self) -> None:
        h3 = _dummy_h3(emb_dim=8)
        sp = BrewStylePrior.open_adaptive()
        f1 = _shot_feat(ratio=2.0, peak_p=9.0, mean_p=8.0, time_s=30.0)
        f2 = _shot_feat(ratio=2.8, peak_p=4.5, mean_p=3.5, time_s=22.0)

        # Shot 1: completely cold -> comparison block AND 26D bag block are exact zeros.
        ctx1 = build_bean_taste_context(
            h3,
            BeanPreferenceHistory.empty(),
            dose_in_g=18.0,
            target_yield_hint_g=36.0,
            style_prior=sp,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG,
        )
        v1 = ctx1.as_array()
        expected_base = bean_context_dim(8, has_style_prior=True, history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG, history_set_out_dim=0)
        self.assertEqual(len(v1), expected_base)
        np.testing.assert_array_equal(v1[8:], np.zeros(expected_base - 8, dtype=np.float32))

        # Shot 2: 1 uncompared anchor shot -> comparison block stays zeros, bag block carries Shot 1 physics + flag!
        h_shot2 = BeanPreferenceHistory(comparisons=(), prior_shot_features=(f1,))
        ctx2 = build_bean_taste_context(
            h3,
            h_shot2,
            dose_in_g=18.0,
            target_yield_hint_g=36.0,
            style_prior=sp,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG,
        )
        v2 = ctx2.as_array()
        bag_slice2 = v2[-HISTORY_BAG_STATE_EXTRA_DIM:]
        np.testing.assert_array_equal(v2[8:-HISTORY_BAG_STATE_EXTRA_DIM], np.zeros(expected_base - 8 - HISTORY_BAG_STATE_EXTRA_DIM, dtype=np.float32))
        self.assertAlmostEqual(float(bag_slice2[0]), 1.0 / 6.0, places=5)  # tried_shot_frac
        self.assertAlmostEqual(float(bag_slice2[1]), 1.0, places=5)        # has_uncompared_anchor
        self.assertAlmostEqual(float(bag_slice2[2 + 3]), 0.90, places=5)   # last_shot peak_p = 9.0/10
        np.testing.assert_array_equal(bag_slice2[2 + 16 :], np.zeros(8, dtype=np.float32))  # std == 0 with 1 shot

        # Shot 3: 1 comparison + 2 distinct prior shots -> has_uncompared_anchor == 0, non-zero spread!
        h_shot3 = BeanPreferenceHistory(
            comparisons=(HistoricalPreferenceObservation(f2, f1, confidence=1.0),),
            prior_shot_features=(f1, f2),
        )
        ctx3 = build_bean_taste_context(
            h3,
            h_shot3,
            dose_in_g=18.0,
            target_yield_hint_g=36.0,
            style_prior=sp,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG,
        )
        v3 = ctx3.as_array()
        bag_slice3 = v3[-HISTORY_BAG_STATE_EXTRA_DIM:]
        self.assertAlmostEqual(float(bag_slice3[0]), 2.0 / 6.0, places=5)
        self.assertAlmostEqual(float(bag_slice3[1]), 0.0, places=5)        # compared now!
        self.assertAlmostEqual(float(bag_slice3[2 + 3]), 0.45, places=5)   # last_shot peak_p = 4.5/10
        self.assertGreater(float(bag_slice3[2 + 16 + 3]), 0.15)            # std of peak_p > 0!

        # Inverting comparisons preserves tried-shot summary while flipping comparison margins cleanly.
        inv3 = invert_preference_history(h_shot3)
        ctx3_inv = build_bean_taste_context(
            h3,
            inv3,
            dose_in_g=18.0,
            target_yield_hint_g=36.0,
            style_prior=sp,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG,
        )
        np.testing.assert_allclose(ctx3_inv.as_array()[-HISTORY_BAG_STATE_EXTRA_DIM:], bag_slice3, atol=1e-6)
        self.assertFalse(np.allclose(ctx3_inv.as_array()[8:-HISTORY_BAG_STATE_EXTRA_DIM], v3[8:-HISTORY_BAG_STATE_EXTRA_DIM]))

    def test_terminal_bootstrap_redq_td_lambda_matches_closed_form(self) -> None:
        # Episode 0: length 3 (ticks 0,1,2; padded tick 3); Episode 1: length 2 (ticks 0,1; padded 2,3).
        rew = torch.tensor([[0.0, 0.0, 2.0, 0.0], [0.0, -1.0, 0.0, 0.0]], dtype=torch.float32)
        done = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
        v_next = torch.tensor([[1.0, 1.5, 99.0, 99.0], [0.5, 88.0, 88.0, 88.0]], dtype=torch.float32)
        term_boot = torch.tensor([[5.0, 5.0, 5.0, 5.0], [3.0, 3.0, 3.0, 3.0]], dtype=torch.float32)
        gamma = 0.9
        lam = 1.0  # pure Monte Carlo within shot to check exact closed-form propagation!
        out = compute_redq_td_lambda_targets(rew, done, v_next, gamma=gamma, td_lambda=lam, terminal_bootstrap=term_boot)
        # Episode 0: t=2 -> 2.0 + 5.0 = 7.0; t=1 -> 0.9*7.0 = 6.3; t=0 -> 0.81*7.0 = 5.67
        self.assertAlmostEqual(float(out[0, 2]), 7.0, places=5)
        self.assertAlmostEqual(float(out[0, 1]), 6.3, places=5)
        self.assertAlmostEqual(float(out[0, 0]), 5.67, places=5)
        # Episode 1: t=1 -> -1.0 + 3.0 = 2.0; t=0 -> 0.9*2.0 = 1.8 (padded v_next=88 completely ignored!)
        self.assertAlmostEqual(float(out[1, 1]), 2.0, places=5)
        self.assertAlmostEqual(float(out[1, 0]), 1.8, places=5)

    def test_deepsets_bag_artifact_roundtrip_numpy_parity_and_act1_zero_trust_guard(self) -> None:
        torch.manual_seed(11)
        h3 = _dummy_h3(emb_dim=8)
        obs_dim = policy_obs_dim(8, dual_limit=True, history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG, history_set_out_dim=12)
        actor = RecurrentTanhGaussianActor(
            obs_dim=obs_dim,
            rnn_hidden_dim=16,
            mlp_hidden_dim=16,
            skip_bean_context=True,
            dual_limit=True,
            h3_emb_dim=8,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG,
            history_set_hidden_dim=16,
            history_set_out_dim=12,
        ).eval()
        art = actor.to_artifact(h3_emb_dim=8, safety_config=PolicySafetyConfig(), world_model_ensemble_size=4, training_steps=10)
        reloaded = NeubayActorArtifact.from_dict(art.to_dict())
        self.assertEqual(reloaded.history_encoding_mode, HISTORY_ENCODING_DEEPSETS_BAG)
        self.assertEqual(reloaded.obs_dim, obs_dim)

        # ACT1 binary codec must reject offline-only deepsets_bag explicitly (zero-trust guard).
        with self.assertRaises(ValueError):
            encode_actor_bin(reloaded)

        # Pure-NumPy vs PyTorch exact parity on Shot 2 uncompared anchor!
        f1 = _shot_feat(ratio=2.1, peak_p=8.8, mean_p=7.8)
        h2 = BeanPreferenceHistory(comparisons=(), prior_shot_features=(f1,))
        rt_ctx = reloaded.build_runtime_bean_context(
            h3, h2, dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=BrewStylePrior.open_adaptive()
        )
        live = np.zeros(12, dtype=np.float32)
        obs = np.concatenate([live, rt_ctx.as_array()], axis=0)
        a_np, _ = reloaded.step_raw_numpy(obs, None)
        actor_re = actor_from_artifact(reloaded, device=torch.device("cpu"))
        with torch.no_grad():
            a_pt, _ = actor_re.act_step(torch.from_numpy(obs[None, :]), None, deterministic=True)
        self.assertLess(float(np.max(np.abs(a_np - a_pt.squeeze(0).numpy()))), 1e-5)

    def test_invalid_multishot_config_bounds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            NeubayTrainingConfig(bag_horizon=0)
        with self.assertRaises(ValueError):
            NeubayTrainingConfig(bag_horizon=20)
        with self.assertRaises(ValueError):
            NeubayTrainingConfig(bag_rollout_ratio=1.5)
        with self.assertRaises(ValueError):
            NeubayTrainingConfig(bag_gamma=1.0)
        with self.assertRaises(ValueError):
            NeubayTrainingConfig(bag_td_lambda=-0.1)

    def test_mini_multishot_bag_training_loop_end_to_end_and_zero_safety_violations(self) -> None:
        torch.manual_seed(23)
        h3 = _dummy_h3(emb_dim=8)
        wm = VectorizedHydraulicGRUEnsemble(ensemble_size=4, hidden_dim=16, num_layers=1, dual_limit_physics=True)
        safety = PolicySafetyConfig(min_pressure_bar=0.5, max_yield_stop_g=85.0, max_flow_ml_s=8.0, max_shot_steps=28, min_shot_steps=8)

        f_classic = _shot_feat(ratio=2.0, peak_p=9.0, mean_p=8.0)
        f_soup = _shot_feat(ratio=3.2, peak_p=2.5, mean_p=2.0)
        h_classic = BeanPreferenceHistory(
            comparisons=(
                HistoricalPreferenceObservation(f_classic, f_soup, confidence=1.0),
                HistoricalPreferenceObservation(f_classic, f_soup, confidence=1.0),
            ),
            prior_shot_features=(f_classic, f_soup),
        )
        h_soup = BeanPreferenceHistory(
            comparisons=(
                HistoricalPreferenceObservation(f_soup, f_classic, confidence=1.0),
                HistoricalPreferenceObservation(f_soup, f_classic, confidence=1.0),
            ),
            prior_shot_features=(f_soup, f_classic),
        )
        ctxs: list[PolicyShotContext] = []
        for idx, (uid, hist, pk, rat) in enumerate(
            [
                ("u1", h_classic, 8.8, 2.0),
                ("u1", BeanPreferenceHistory.empty(), 8.5, 2.1),
                ("u2", h_soup, 2.5, 3.2),
                ("u2", BeanPreferenceHistory.empty(), 2.8, 3.0),
            ]
        ):
            ep = _dummy_episode(f"ep_{idx}", peak_p=pk, ratio=rat, steps=28)
            sp = BrewStylePrior.open_adaptive()
            b_ctx = build_bean_taste_context(
                h3, hist, dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=sp, history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG
            )
            hf, hlc, hm = extract_history_pair_tensors(h3, hist, history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG)
            ctxs.append(
                PolicyShotContext(
                    episode_id=ep.episode_id,
                    user_id=uid,
                    episode=ep,
                    history=hist,
                    roast_level_code=3.0,
                    target_yield_hint_g=36.0,
                    bean_context=b_ctx,
                    human_h3_reward=0.0,
                    style_prior=sp,
                    hist_pair_feats=hf,
                    hist_pair_log_conf=hlc,
                    hist_pair_mask=hm,
                )
            )

        # Verify advance_stationary_history produces exact Shot 2 uncompared anchor from cold start.
        next_h = advance_stationary_history(BeanPreferenceHistory.empty(), f_classic, reward_artifact=h3, rng=np.random.default_rng(1))
        self.assertEqual(len(next_h.comparisons), 0)
        self.assertEqual(len(next_h.prior_shot_features), 1)

        cfg = NeubayTrainingConfig(
            rnn_hidden_dim=16,
            mlp_hidden_dim=16,
            critic_ensemble_size=2,
            redq_subset_size=2,
            total_iterations=2,
            updates_per_iteration=2,
            warmup_rollout_batches=2,
            rollout_batch_size=8,
            train_batch_size=12,
            real_data_ratio=0.25,
            skip_bean_context=True,
            dual_limit=True,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS_BAG,
            history_set_hidden_dim=16,
            history_set_out_dim=12,
            bag_horizon=3,
            bag_rollout_ratio=0.75,
            bag_gamma=0.92,
            bag_td_lambda=0.70,
            bag_synth_style_prob=0.0,
            bag_rollout_batch_size=4,
            safety=safety,
            device="cpu",
            seed=23,
        )
        trainer = NeubayActorCriticTrainer(cfg)
        art, metrics = trainer.train_and_evaluate(
            world_model=wm,
            reward_artifact=h3,
            train_contexts=ctxs,
            eval_contexts=ctxs,
        )
        self.assertEqual(art.history_encoding_mode, HISTORY_ENCODING_DEEPSETS_BAG)
        self.assertEqual(art.training_steps, 4)
        self.assertEqual(metrics.actor_audit.safety_violations, 0)

        # Also verify rollout_bag_batch returns M shots and valid stationary next state.
        sim = NeubayClosedLoopSimulator(wm, h3, safety, device=torch.device("cpu"))
        actor_pt = actor_from_artifact(art, device=torch.device("cpu"))
        bags = sim.rollout_bag_batch(actor_pt, [ctxs[0], ctxs[2]], bag_horizon=4, rng=np.random.default_rng(9))
        self.assertEqual(len(bags), 2)
        for bg in bags:
            self.assertEqual(len(bg.shots), 4)
            self.assertEqual(len(bg.shot_rewards), 4)
            self.assertEqual(bg.final_next_obs0.shape, (actor_pt.base_obs_dim,))
            self.assertTrue(bool(np.all(np.isfinite(bg.final_next_obs0))))

    def test_advance_stationary_history_matches_calibrated_compare_probability(self) -> None:
        """Simulated BT feedback must not divide already temperature-calibrated H3 scores by T twice."""
        d = REWARD_FEATURE_DIM
        g_lin = [0.0] * d
        g_lin[0] = 4.0  # score_raw diff = 4.0 * delta_ratio
        base = _dummy_h3()
        h3 = PreferenceRewardArtifact(
            feature_median=base.feature_median,
            feature_scale=base.feature_scale,
            g_lin=tuple(g_lin),
            g_quad=tuple([0.0] * d),
            g_rel_quad=tuple([0.0] * d),
            phi_fc1_weight=base.phi_fc1_weight,
            phi_fc1_bias=base.phi_fc1_bias,
            phi_ln_weight=base.phi_ln_weight,
            phi_ln_bias=base.phi_ln_bias,
            phi_fc2_weight=base.phi_fc2_weight,
            phi_fc2_bias=base.phi_fc2_bias,
            log_lengthscale=base.log_lengthscale,
            kernel_weight=0.0,
            temperature=4.0,
            max_history_pairs=10,
            use_local_override=False,
            prior_strength=1.0,
            local_prior_decay=0.0,
        )
        # Standardized ratio difference = 2.0 -> score_raw diff = 8.0 -> calibrated logit = 8.0 / 4.0 = 2.0.
        f_inc = _shot_feat(ratio=1.5, peak_p=8.0, mean_p=6.0)
        f_new = _shot_feat(ratio=3.5, peak_p=8.0, mean_p=6.0)
        hist0 = BeanPreferenceHistory(comparisons=(), prior_shot_features=(f_inc,))
        expected_p = h3.compare_probability(f_new, f_inc, hist0)
        self.assertAlmostEqual(expected_p, 1.0 / (1.0 + math.exp(-2.0)), places=6)

        rng = np.random.default_rng(123)
        wins = 0
        trials = 400
        for _ in range(trials):
            h_next = advance_stationary_history(hist0, f_new, reward_artifact=h3, rng=rng)
            if h_next.comparisons[-1].winner_features == f_new:
                wins += 1
        emp_p = wins / trials
        # Expected ~0.881; buggy double-T division would give ~0.622.
        self.assertAlmostEqual(emp_p, expected_p, delta=0.05)


if __name__ == "__main__":
    unittest.main()
