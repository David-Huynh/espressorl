from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from espresso_rl.adapters.file_sequence_preference_reward_store import FileSequencePreferenceRewardStore
from espresso_rl.application.neubay_policy_training import (
    build_policy_shot_contexts,
    split_contexts_by_user,
)
from espresso_rl.application.sequence_preference_reward_training import SequencePreferenceRewardTrainingService
from espresso_rl.domain.hydraulic_world_model import DoseSource, HydraulicTrainingEpisode, WeightSource
from espresso_rl.domain.model_audit import (
    CpuParityAudit,
    RewardTasteSanityReport,
    evaluate_sequence_reward_gates,
    format_sequence_reward_audit_markdown,
)
from espresso_rl.domain.models import FIXED_CADENCE_SAMPLE_INTERVAL_MS, FixedCadenceShotSequence
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODER_SEQUENCE_A3,
    HISTORY_ENCODING_DEEPSETS,
    HISTORY_ENCODING_DEEPSETS_BAG,
    BrewStylePrior,
    NeubayActorArtifact,
    PolicySafetyConfig,
    build_bean_taste_context_sequence,
    extract_history_pair_tensors_sequence,
)
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    BeanPreferencePair,
    RatedPreferenceShot,
    extract_reward_features_22d,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_PRESSURE
from espresso_rl.domain.sequence_preference_reward import (
    SEQ_REWARD_ENCODER_TCN,
    SEQ_REWARD_IN_DIM,
    SEQ_REWARD_TERM_DIM,
    SEQ_REWARD_V2_FORMAT,
    SEQ_REWARD_V2_IN_DIM,
    SEQ_REWARD_V2_TERM_DIM,
    SequenceHistoricalPreferenceObservation,
    SequencePreferenceHistory,
    SequencePreferenceRewardArtifact,
    SequencePreferenceRewardEnsembleArtifact,
    build_sequence_reward_trajectory,
    build_sequence_reward_trajectory_from_episode,
    extract_sequence_reward_observation,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import VectorizedHydraulicGRUEnsemble
from espresso_rl.optimizers.model_auditor import (
    audit_neubay_policy,
    audit_sequence_preference_reward,
)
from espresso_rl.optimizers.neubay_actor_critic import (
    NeubayActorCriticTrainer,
    NeubayClosedLoopSimulator,
    NeubayTrainingConfig,
    build_real_replay_episode,
)
from espresso_rl.optimizers.preference_reward_trainer import NeuralKernelPreferenceGP
from espresso_rl.optimizers.sequence_preference_reward_trainer import (
    CausalTcnRbRLModel,
    GpuSequenceRewardEnsembleScorer,
    PurePerStepRbRLMLP,
    SequencePreferenceRewardConfig,
    SequencePreferenceRewardTrainer,
    distribute_2hz_rewards_to_4hz,
    sequence_reward_model_from_artifact,
)


def _make_episode(
    ep_id: str,
    *,
    peak_p: float = 8.5,
    tail_p: float = 6.5,
    ratio: float = 2.0,
    dose_g: float = 18.0,
    time_s: float = 24.0,
    channel_spike: float = 0.0,
) -> HydraulicTrainingEpisode:
    n = max(16, int(round(time_s * 4)))
    t = np.arange(n, dtype=np.float32) * 0.25
    p = np.where(t < 3.0, 2.0, peak_p + (tail_p - peak_p) * np.clip((t - 3.0) / max(time_s - 3.0, 1.0), 0.0, 1.0)).astype(np.float32)
    q = np.where(t < 3.0, 0.0, np.sqrt(np.maximum(p, 0.25))).astype(np.float32)
    if channel_spike > 0.0:
        q = q * (1.0 + channel_spike * np.exp(-0.5 * ((t - 0.55 * time_s) / 1.0) ** 2)).astype(np.float32)
    raw_w = float(np.sum(q) * 0.25)
    if raw_w > 1e-4:
        q = q * ((dose_g * ratio) / raw_w)
    w = np.cumsum(q * 0.25).astype(np.float32)
    seq = FixedCadenceShotSequence(
        sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
        pressure_bar=p,
        pressure_target_bar=p,
        pump_flow_ml_s=q + 0.2,
        pump_flow_target_ml_s=np.full(n, 6.0, dtype=np.float32),
        beverage_flow_g_s=q,
        weight_g=w,
        temperature_c=np.full(n, 93.0, dtype=np.float32),
        temperature_target_c=np.full(n, 93.0, dtype=np.float32),
        valve_open=np.ones(n, dtype=np.bool_),
        pump_target_mode=np.full(n, PUMP_TARGET_MODE_PRESSURE, dtype=np.int8),
    )
    return HydraulicTrainingEpisode(
        episode_id=ep_id,
        source_adapter="synthetic_test",
        sequence=seq,
        scale_observed_mask=np.ones(n, dtype=np.bool_),
        water_pumped_ml=np.cumsum((q + 0.2) * 0.25).astype(np.float32),
        weight_source=WeightSource.SCALE,
        dose_in_g=dose_g,
        dose_source=DoseSource.STRUCTURED,
        terminal_yield_g=float(w[-1]),
        trust_weight=1.0,
    )


def _rated_shot_from_ep(ep: HydraulicTrainingEpisode, user_id: str, bean_key: str, ts: int) -> RatedPreferenceShot:
    n = ep.step_count
    el = np.arange(n, dtype=np.float64) * 0.25
    seq = ep.sequence
    f22 = extract_reward_features_22d(
        elapsed_s=el,
        pressure_bar=seq.pressure_bar,
        pressure_target_bar=seq.pressure_target_bar,
        beverage_flow_gs=seq.beverage_flow_g_s,
        weight_g=seq.weight_g,
        temperature_c=seq.temperature_c,
        valve_open=seq.valve_open,
        dose_g=float(ep.dose_in_g or 18.0),
        beverage_out_g=float(seq.weight_g[-1]),
        shot_time_s=float(el[-1]),
    )
    return RatedPreferenceShot(
        shot_id=ep.episode_id,
        user_id=user_id,
        bean_session_key=bean_key,
        timestamp=ts,
        features=f22,
        trust_weight=1.0,
    )


class TestSequencePreferenceReward(unittest.TestCase):
    def test_trajectory_extraction_and_invalid_input_rejection(self) -> None:
        ep = _make_episode("s_ok", peak_p=8.5, tail_p=5.5, ratio=2.1, time_s=24.0)
        obs = build_sequence_reward_trajectory_from_episode(ep)
        self.assertEqual(obs.seq.shape[1], SEQ_REWARD_IN_DIM)
        self.assertEqual(obs.term.shape, (SEQ_REWARD_TERM_DIM,))
        self.assertEqual(obs.step_count, 48)
        self.assertTrue(bool(np.all(obs.mass > 0.0)))

        # Invalid inputs: NaN pressure, out-of-range dose, too short.
        bad_p = np.array([1.0, float("nan"), 2.0, 3.0], dtype=np.float32)
        with self.assertRaises(ValueError):
            build_sequence_reward_trajectory(
                pressure_bar=bad_p,
                beverage_flow_gs=np.ones(4),
                weight_g=np.arange(4, dtype=np.float32),
                temperature_c=np.full(4, 93.0),
                valve_open=np.ones(4, dtype=np.bool_),
                dose_g=18.0,
            )
        with self.assertRaises(ValueError):
            build_sequence_reward_trajectory(
                pressure_bar=np.ones(8),
                beverage_flow_gs=np.ones(8),
                weight_g=np.arange(8, dtype=np.float32),
                temperature_c=np.full(8, 93.0),
                valve_open=np.ones(8, dtype=np.bool_),
                dose_g=120.0,
            )
        with self.assertRaises(ValueError):
            build_sequence_reward_trajectory(
                pressure_bar=np.ones(2),
                beverage_flow_gs=np.ones(2),
                weight_g=np.arange(2, dtype=np.float32),
                temperature_c=np.full(2, 93.0),
                valve_open=np.ones(2, dtype=np.bool_),
                dose_g=18.0,
            )

    def test_pytorch_numpy_parity_telescopic_identity_and_serialization(self) -> None:
        m = PurePerStepRbRLMLP(step_hidden_dim=12, emb_dim=8, phi_hidden_dim=16, dropout=0.0)
        art = m.to_artifact(temperature=2.5)
        rt = SequencePreferenceRewardArtifact.from_dict(art.to_dict())
        self.assertEqual(rt.step_hidden_dim, 12)
        self.assertEqual(rt.emb_dim, 8)
        self.assertAlmostEqual(rt.temperature, 2.5, places=6)

        obs_a = build_sequence_reward_trajectory_from_episode(_make_episode("a", peak_p=9.0, tail_p=5.0, ratio=2.0))
        obs_b = build_sequence_reward_trajectory_from_episode(_make_episode("b", peak_p=3.0, tail_p=2.5, ratio=3.2))
        hist = SequencePreferenceHistory(
            comparisons=(SequenceHistoricalPreferenceObservation(obs_a, obs_b, confidence=1.1),),
            prior_shot_observations=(obs_a, obs_b),
        )

        # Exact telescopic sum identity (cold and warm).
        for h_o in (None, hist):
            steps, total = rt.score_steps(obs_a, h_o)
            self.assertEqual(len(steps), obs_a.step_count)
            self.assertAlmostEqual(float(np.sum(steps)), total, places=9)
            self.assertAlmostEqual(rt.score(obs_a, h_o), total, places=9)

        # Exact pairwise antisymmetry.
        p_ab = rt.compare_probability(obs_a, obs_b, hist)
        p_ba = rt.compare_probability(obs_b, obs_a, hist)
        self.assertAlmostEqual(p_ab + p_ba, 1.0, places=9)

        # PyTorch reload parity.
        m_reload = sequence_reward_model_from_artifact(rt, device="cpu")
        import torch

        with torch.no_grad():
            rc, rt_t, eq, _ = m_reload.encode_trajectories(
                torch.from_numpy(obs_a.seq[None]),
                torch.from_numpy(obs_a.mass[None]),
                torch.tensor([obs_a.step_count], dtype=torch.int64),
                torch.from_numpy(obs_a.term[None]),
            )
            pt_cold = float(((rc + rt_t) / rt.temperature).item())
        self.assertAlmostEqual(rt.score(obs_a, None), pt_cold, places=5)

    def test_ensemble_lcb_telescopic_sum_and_taste_sanity_gates(self) -> None:
        m1 = PurePerStepRbRLMLP(step_hidden_dim=8, emb_dim=6, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.0)
        m2 = PurePerStepRbRLMLP(step_hidden_dim=8, emb_dim=6, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.0)
        ens = SequencePreferenceRewardEnsembleArtifact(members=(m1, m2), representative_index=0, default_lcb_beta=0.75)
        rt_ens = SequencePreferenceRewardEnsembleArtifact.from_dict(ens.to_dict())
        self.assertEqual(rt_ens.ensemble_size, 2)

        obs = build_sequence_reward_trajectory_from_episode(_make_episode("e1"))
        steps, mu, sd, lcb = rt_ens.score_steps_lcb(obs, None, lcb_beta=0.75)
        self.assertAlmostEqual(lcb, mu - 0.75 * sd, places=9)
        self.assertAlmostEqual(float(np.sum(steps)), lcb, places=9)

        # Verify taste sanity gates reject stretched-ratio exploitation and channeling rewards.
        cp = CpuParityAudit(artifact_bytes=10000, load_ms=1.0, inference_ms=0.5, inference_unit="shot", max_abs_diff_vs_pytorch=1e-6, antisymmetry_max_err=0.0)
        bad_ts = RewardTasteSanityReport(
            lcb_beta=0.75,
            classic_1_20_mean=-0.10, classic_1_20_lcb=-0.30,
            lever_1_20_mean=-0.08, lever_1_20_lcb=-0.28,
            flat_9bar_1_20_mean=-0.20, flat_9bar_1_20_lcb=-0.40,
            stretched_1_38_mean=+0.20, stretched_1_38_lcb=+0.05,  # FAIL: stretched beats 1:2.0!
            channel_blowout_mean=+0.05, channel_blowout_lcb=-0.10,  # FAIL: channeling beats clean!
            choked_1_12_lcb=-0.90,
            ood_extreme_1_48_std=0.40, classic_1_20_std=0.20,
            smoothness_bias=0.06, smoothness_mae=0.07,  # FAIL: high smoothness bias!
            telescopic_max_error=0.0,
        )
        gates = {g.name: g.passed for g in evaluate_sequence_reward_gates(oof_metrics=None, taste_sanity=bad_ts, cpu_parity=cp)}
        self.assertFalse(gates["ood_ratio_stretch_not_exploited"])
        self.assertFalse(gates["channeling_blowout_penalized"])
        self.assertFalse(gates["sim_to_real_smoothness_invariance"])
        self.assertTrue(gates["lever_decline_not_penalized_vs_flat"])

    def test_end_to_end_synthetic_training_persistence_and_audit(self) -> None:
        episodes: list[HydraulicTrainingEpisode] = []
        shots: list[RatedPreferenceShot] = []
        pairs: list[BeanPreferencePair] = []
        for u_idx in range(4):
            uid = f"u_{u_idx}"
            bk = f"bean_{u_idx}"
            ts = 1000
            for k in range(3):
                ep_good = _make_episode(f"{uid}_g_{k}", peak_p=8.5, tail_p=6.0, ratio=2.0, time_s=26.0)
                ep_bad = _make_episode(f"{uid}_b_{k}", peak_p=9.5, tail_p=9.5, ratio=1.2, time_s=40.0, channel_spike=1.5)
                episodes.extend([ep_good, ep_bad])
                shots.append(_rated_shot_from_ep(ep_good, uid, bk, ts))
                shots.append(_rated_shot_from_ep(ep_bad, uid, bk, ts + 10))
                pairs.append(
                    BeanPreferencePair(
                        pair_id=f"p_{uid}_{k}",
                        user_id=uid,
                        bean_session_key=bk,
                        new_shot_id=ep_good.episode_id,
                        anchor_shot_id=ep_bad.episode_id,
                        label=1,
                        z_margin=2.0,
                        timestamp=ts + 20,
                        trust_weight=1.0,
                    )
                )
                ts += 100

        class _MemHyd:
            def list_episodes(self):
                return episodes

        class _MemPref:
            def load_rated_shots(self):
                return shots

            def load_preference_pairs(self):
                return pairs

        with tempfile.TemporaryDirectory() as tmp:
            store = FileSequencePreferenceRewardStore(Path(tmp) / "seq_rm.json")
            cfg = SequencePreferenceRewardConfig(
                step_hidden_dim=8,
                emb_dim=6,
                phi_hidden_dim=12,
                epochs=4,
                batch_size=8,
                cv_folds=2,
                device="cpu",
                seed=7,
            )
            svc = SequencePreferenceRewardTrainingService(
                hydraulic_sources=[_MemHyd()],
                preference_sources=[_MemPref()],
                store=store,
                config=cfg,
            )
            rep = svc.run()
            self.assertTrue(rep.artifact_saved)
            self.assertEqual(rep.ensemble.ensemble_size, 2)
            loaded = store.load_ensemble()
            self.assertIsNotNone(loaded)
            assert loaded is not None

            audit = audit_sequence_preference_reward(
                loaded,
                oof_metrics=rep.metrics,
                episodes=episodes,
                rated_shots=shots,
                artifact_bytes=store.path.stat().st_size,
                load_ms=1.0,
            )
            self.assertLessEqual(audit.cpu_parity.max_abs_diff_vs_pytorch, 1e-4)
            self.assertLessEqual(audit.taste_sanity.telescopic_max_error, 1e-6)
            md = format_sequence_reward_audit_markdown(audit)
            self.assertIn("Sequence RbRL Per-Step Preference Reward Ensemble Audit", md)

    def test_gpu_scorer_exact_parity_and_2hz_to_4hz_telescopic_distribution(self) -> None:
        import torch

        torch.manual_seed(23)
        m1 = PurePerStepRbRLMLP(step_hidden_dim=10, emb_dim=6, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.2)
        m2 = PurePerStepRbRLMLP(step_hidden_dim=10, emb_dim=6, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.2)
        m3 = PurePerStepRbRLMLP(step_hidden_dim=10, emb_dim=6, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.2)
        ens = SequencePreferenceRewardEnsembleArtifact(members=(m1, m2, m3), representative_index=1, default_lcb_beta=0.75)

        obs_a = build_sequence_reward_trajectory_from_episode(_make_episode("p_a", peak_p=8.5, tail_p=5.0, ratio=2.0, time_s=24.0))
        obs_b = build_sequence_reward_trajectory_from_episode(_make_episode("p_b", peak_p=3.2, tail_p=2.8, ratio=3.1, time_s=18.0))
        obs_c = build_sequence_reward_trajectory_from_episode(_make_episode("p_c", peak_p=9.2, tail_p=9.0, ratio=1.5, time_s=31.0))
        hist_w = SequencePreferenceHistory(
            comparisons=(
                SequenceHistoricalPreferenceObservation(obs_a, obs_b, confidence=1.2),
                SequenceHistoricalPreferenceObservation(obs_a, obs_c, confidence=0.8),
            ),
            prior_shot_observations=(obs_a, obs_b, obs_c),
        )

        scorer = GpuSequenceRewardEnsembleScorer(ens, device="cpu")
        h_cache = scorer.precompute_history(hist_w)

        for beta in (0.0, 0.75, 1.25):
            c_steps, t_bon, mu_b, sd_b, lcb_b = scorer.score_batch_steps_lcb(
                [obs_a, obs_b, obs_c],
                [None, h_cache, h_cache],
                lcb_beta=beta,
            )
            for idx, (o_q, h_q) in enumerate([(obs_a, None), (obs_b, hist_w), (obs_c, hist_w)]):
                np_steps, np_mu, np_sd, np_lcb = ens.score_steps_lcb(o_q, h_q, lcb_beta=beta)
                self.assertAlmostEqual(float(mu_b[idx]), np_mu, places=5)
                self.assertAlmostEqual(float(sd_b[idx]), np_sd, places=5)
                self.assertAlmostEqual(float(lcb_b[idx]), np_lcb, places=5)
                self.assertAlmostEqual(float(np.sum(c_steps[idx]) + t_bon[idx]), np_lcb, places=5)
                # Individual step curves match exact NumPy step curves (terminal slot adds term_bonus).
                np_curve_only = np_steps.copy()
                np_curve_only[-1] -= float(t_bon[idx])
                self.assertLess(float(np.max(np.abs(c_steps[idx] - np_curve_only))), 2e-5)

        # Verify 2 Hz -> 4 Hz telescopic distribution across odd, even, short, and long 4 Hz lengths.
        curve = np.array([0.10, -0.05, 0.25, -0.15, 0.08], dtype=np.float64)
        bonus = -0.37
        expected_total = float(np.sum(curve) + bonus)
        for t4 in (1, 3, 9, 10, 11, 25):
            r4 = distribute_2hz_rewards_to_4hz(curve, bonus, t4)
            self.assertEqual(len(r4), t4)
            self.assertAlmostEqual(float(np.sum(r4)), expected_total, places=5)

    def test_dense_per_step_rl_training_and_audit_with_sequence_reward(self) -> None:
        import torch

        torch.manual_seed(31)
        episodes: list[HydraulicTrainingEpisode] = []
        shots: list[RatedPreferenceShot] = []
        pairs: list[BeanPreferencePair] = []
        for u_idx in range(4):
            uid = f"rl_u_{u_idx}"
            bk = f"rl_bean_{u_idx}"
            ts = 2000
            for k in range(3):
                ep_good = _make_episode(f"{uid}_g_{k}", peak_p=8.6, tail_p=5.8, ratio=2.0, time_s=26.0)
                ep_bad = _make_episode(f"{uid}_b_{k}", peak_p=3.0, tail_p=2.8, ratio=3.1, time_s=18.0)
                episodes.extend([ep_good, ep_bad])
                shots.append(_rated_shot_from_ep(ep_good, uid, bk, ts))
                shots.append(_rated_shot_from_ep(ep_bad, uid, bk, ts + 10))
                pairs.append(
                    BeanPreferencePair(
                        pair_id=f"rl_p_{uid}_{k}",
                        user_id=uid,
                        bean_session_key=bk,
                        new_shot_id=ep_good.episode_id,
                        anchor_shot_id=ep_bad.episode_id,
                        label=1,
                        z_margin=2.0,
                        timestamp=ts + 20,
                        trust_weight=1.0,
                    )
                )
                ts += 100

        h3_art = NeuralKernelPreferenceGP(
            feature_dim=REWARD_FEATURE_DIM, hidden_dim=16, emb_dim=8, dropout=0.0
        ).to_artifact(
            feature_median=np.zeros(REWARD_FEATURE_DIM, dtype=np.float32),
            feature_scale=np.ones(REWARD_FEATURE_DIM, dtype=np.float32),
            temperature=1.0,
            max_history_pairs=6,
            training_shot_count=len(shots),
            training_pair_count=len(pairs),
            training_user_count=4,
        )
        m1 = PurePerStepRbRLMLP(step_hidden_dim=8, emb_dim=6, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.0)
        m2 = PurePerStepRbRLMLP(step_hidden_dim=8, emb_dim=6, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.0)
        seq_ens = SequencePreferenceRewardEnsembleArtifact(members=(m1, m2), representative_index=0, default_lcb_beta=0.5)

        ctxs = build_policy_shot_contexts(
            episodes=episodes,
            rated_shots=shots,
            preference_pairs=pairs,
            reward_artifact=h3_art,
            dual_limit=True,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
            sequence_reward_ensemble=seq_ens,
            sequence_lcb_beta=0.5,
            device="cpu",
            seed=17,
        )
        self.assertTrue(len(ctxs) >= 12)
        # Verify real replay episodes carry exact dense per-step rewards summing to human_h3_reward (LCB).
        for c in ctxs[:6]:
            self.assertIsNotNone(c.real_dense_rewards)
            self.assertIsNotNone(c.seq_history_cache)
            self.assertIsNotNone(c.seq_obs)
            rep_ep = build_real_replay_episode(c, PolicySafetyConfig(), dual_limit=True, reward_artifact=h3_art)
            self.assertTrue(bool(np.any(rep_ep.rew[:-1] != 0.0)))
            self.assertAlmostEqual(float(np.sum(rep_ep.rew)), float(c.human_h3_reward), places=4)

        tr_c, ev_c = split_contexts_by_user(ctxs, eval_user_fraction=0.25, seed=17)
        wm = VectorizedHydraulicGRUEnsemble(
            ensemble_size=2,
            hidden_dim=12,
            num_layers=1,
            dual_limit_physics=True,
            causal_puck_permeability=True,
        )
        cfg = NeubayTrainingConfig(
            rnn_hidden_dim=16,
            mlp_hidden_dim=16,
            critic_ensemble_size=2,
            redq_subset_size=2,
            rollout_batch_size=4,
            train_batch_size=4,
            total_iterations=2,
            updates_per_iteration=1,
            warmup_rollout_batches=1,
            eval_episode_count=4,
            skip_bean_context=True,
            dual_limit=True,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
            history_set_hidden_dim=16,
            history_set_out_dim=8,
            bracketed_history_prob=0.25,
            device="cpu",
            seed=17,
        )
        trainer = NeubayActorCriticTrainer(cfg)
        actor_art, eval_m = trainer.train_and_evaluate(
            world_model=wm,
            reward_artifact=h3_art,
            train_contexts=tr_c,
            eval_contexts=ev_c,
            sequence_reward_ensemble=seq_ens,
            sequence_lcb_beta=0.5,
        )
        self.assertEqual(actor_art.training_steps, 2)
        self.assertTrue(math.isfinite(eval_m.mean_h3_reward_actor))

        # Verify simulator emits non-zero intermediate dense rewards matching exact LCB totals.
        scorer = GpuSequenceRewardEnsembleScorer(seq_ens, device="cpu")
        sim = NeubayClosedLoopSimulator(
            world_model=wm,
            reward_artifact=h3_art,
            safety_config=cfg.safety,
            device=torch.device("cpu"),
            sequence_reward_scorer=scorer,
            sequence_lcb_beta=0.5,
        )
        from espresso_rl.optimizers.model_auditor import actor_from_artifact

        rb = sim.rollout_batch(
            actor_from_artifact(actor_art, device=torch.device("cpu")),
            ev_c[:4],
            rng=np.random.default_rng(7),
            deterministic=True,
        )
        for ep, sc in zip(rb.episodes, rb.h3_rewards):
            self.assertTrue(bool(np.any(ep.rew[:-1] != 0.0)))
            self.assertAlmostEqual(float(np.sum(ep.rew)), float(sc), places=4)

        # Verify full policy audit runs cleanly with sequence_reward_ensemble enabled.
        audit = audit_neubay_policy(
            actor_art,
            wm,
            h3_art,
            ev_c,
            rated_shots=shots,
            episodes=episodes,
            sequence_reward_ensemble=seq_ens,
            sequence_lcb_beta=0.5,
            eval_episodes=4,
            bag_count=4,
            device="cpu",
            seed=17,
        )
        self.assertIsNotNone(audit.warm_ablation)
        self.assertTrue(len(audit.style_responses) >= 2)
        self.assertTrue(len(audit.sequential_bags) >= 2)
        self.assertLessEqual(audit.cpu_parity.max_abs_diff_vs_pytorch, 1e-4)

    def test_a3_native_history_encoder_parity_and_single_plus_bag_end_to_end(self) -> None:
        import torch

        torch.manual_seed(41)
        episodes: list[HydraulicTrainingEpisode] = []
        shots: list[RatedPreferenceShot] = []
        pairs: list[BeanPreferencePair] = []
        for u_idx in range(4):
            uid = f"a3enc_u_{u_idx}"
            bk = f"a3enc_bean_{u_idx}"
            ts = 3000
            for k in range(3):
                ep_good = _make_episode(f"{uid}_g_{k}", peak_p=8.7, tail_p=5.5, ratio=2.0, time_s=26.0)
                ep_bad = _make_episode(f"{uid}_b_{k}", peak_p=3.0, tail_p=2.8, ratio=3.2, time_s=18.0)
                episodes.extend([ep_good, ep_bad])
                shots.append(_rated_shot_from_ep(ep_good, uid, bk, ts))
                shots.append(_rated_shot_from_ep(ep_bad, uid, bk, ts + 10))
                pairs.append(
                    BeanPreferencePair(
                        pair_id=f"a3enc_p_{uid}_{k}",
                        user_id=uid,
                        bean_session_key=bk,
                        new_shot_id=ep_good.episode_id,
                        anchor_shot_id=ep_bad.episode_id,
                        label=1,
                        z_margin=2.0,
                        timestamp=ts + 20,
                        trust_weight=1.0,
                    )
                )
                ts += 100

        h3_art = NeuralKernelPreferenceGP(
            feature_dim=REWARD_FEATURE_DIM, hidden_dim=16, emb_dim=8, dropout=0.0
        ).to_artifact(
            feature_median=np.zeros(REWARD_FEATURE_DIM, dtype=np.float32),
            feature_scale=np.ones(REWARD_FEATURE_DIM, dtype=np.float32),
            temperature=1.0,
            max_history_pairs=6,
            training_shot_count=len(shots),
            training_pair_count=len(pairs),
            training_user_count=4,
        )
        m1 = PurePerStepRbRLMLP(step_hidden_dim=8, emb_dim=10, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.0)
        m2 = PurePerStepRbRLMLP(step_hidden_dim=8, emb_dim=10, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.0)
        seq_ens = SequencePreferenceRewardEnsembleArtifact(members=(m1, m2), representative_index=1, default_lcb_beta=0.5)
        rep_art = seq_ens.representative_member
        scorer = GpuSequenceRewardEnsembleScorer(seq_ens, device="cpu")

        # 1. Exact parity between direct pure-NumPy sequence history encoding and GPU-precomputed encoding.
        obs_g = build_sequence_reward_trajectory_from_episode(episodes[0])
        obs_b = build_sequence_reward_trajectory_from_episode(episodes[1])
        obs_g2 = build_sequence_reward_trajectory_from_episode(episodes[2])
        sh_direct = SequencePreferenceHistory(
            comparisons=(
                SequenceHistoricalPreferenceObservation(obs_g, obs_b, confidence=1.1),
                SequenceHistoricalPreferenceObservation(obs_g2, obs_b, confidence=0.8),
            ),
            prior_shot_observations=(obs_g, obs_b, obs_g2),
        )
        sh_pre = scorer.precompute_history(sh_direct)
        sp = BrewStylePrior.open_adaptive()
        for h_mode in (HISTORY_ENCODING_DEEPSETS, HISTORY_ENCODING_DEEPSETS_BAG):
            bc_dir = build_bean_taste_context_sequence(
                rep_art, sh_direct, dose_in_g=18.0, target_yield_hint_g=36.0, roast_level_code=3.0, style_prior=sp, history_encoding_mode=h_mode
            )
            hf_dir, hlc_dir, hm_dir = extract_history_pair_tensors_sequence(rep_art, sh_direct, history_encoding_mode=h_mode)
            bc_pre, hf_pre, hlc_pre, hm_pre = scorer.build_actor_history_inputs(
                sh_pre, dose_in_g=18.0, target_yield_hint_g=36.0, roast_level_code=3.0, style_prior=sp, history_encoding_mode=h_mode
            )
            self.assertLess(float(np.max(np.abs(bc_dir.as_array() - bc_pre.as_array()))), 1e-5)
            assert hf_pre is not None and hlc_pre is not None and hm_pre is not None
            self.assertLess(float(np.max(np.abs(hf_dir - hf_pre))), 1e-5)
            self.assertLess(float(np.max(np.abs(hlc_dir - hlc_pre))), 1e-5)
            self.assertLess(float(np.max(np.abs(hm_dir - hm_pre))), 1e-5)

        wm = VectorizedHydraulicGRUEnsemble(
            ensemble_size=2,
            hidden_dim=12,
            num_layers=1,
            dual_limit_physics=True,
            causal_puck_permeability=True,
        )

        # 2. End-to-end training + serialization + runtime parity + audit for BOTH single-shot & multi-shot bag!
        for h_mode, bag_h, bag_ratio in (
            (HISTORY_ENCODING_DEEPSETS, 1, 0.0),
            (HISTORY_ENCODING_DEEPSETS_BAG, 3, 0.5),
        ):
            ctxs = build_policy_shot_contexts(
                episodes=episodes,
                rated_shots=shots,
                preference_pairs=pairs,
                reward_artifact=h3_art,
                dual_limit=True,
                history_encoding_mode=h_mode,
                sequence_reward_ensemble=seq_ens,
                sequence_lcb_beta=0.5,
                use_sequence_history_encoder=True,
                device="cpu",
                seed=17,
            )
            # Notice emb_dim=10 (from A3), NOT 8 (from H3-v2) — proves zero H3-v2 embedding leakage!
            self.assertEqual(ctxs[0].bean_context.emb_dim, 10)
            tr_c, ev_c = split_contexts_by_user(ctxs, eval_user_fraction=0.25, seed=17)
            cfg = NeubayTrainingConfig(
                rnn_hidden_dim=16,
                mlp_hidden_dim=16,
                critic_ensemble_size=2,
                redq_subset_size=2,
                rollout_batch_size=4,
                train_batch_size=4,
                total_iterations=2,
                updates_per_iteration=1,
                warmup_rollout_batches=1,
                eval_episode_count=4,
                skip_bean_context=True,
                dual_limit=True,
                history_encoding_mode=h_mode,
                history_set_hidden_dim=16,
                history_set_out_dim=8,
                bracketed_history_prob=0.25,
                bag_horizon=bag_h,
                bag_rollout_ratio=bag_ratio,
                bag_rollout_batch_size=2,
                use_sequence_history_encoder=True,
                device="cpu",
                seed=17,
            )
            actor_art, _eval_m = NeubayActorCriticTrainer(cfg).train_and_evaluate(
                world_model=wm,
                reward_artifact=h3_art,
                train_contexts=tr_c,
                eval_contexts=ev_c,
                sequence_reward_ensemble=seq_ens,
                sequence_lcb_beta=0.5,
            )
            self.assertEqual(actor_art.history_encoder_type, HISTORY_ENCODER_SEQUENCE_A3)
            self.assertEqual(actor_art.h3_emb_dim, 10)
            rt_art = NeubayActorArtifact.from_dict(actor_art.to_dict())
            self.assertEqual(rt_art.history_encoder_type, HISTORY_ENCODER_SEQUENCE_A3)
            rt_bc = rt_art.build_runtime_bean_context_sequence(
                rep_art, sh_direct, dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=sp
            )
            self.assertEqual(len(rt_bc.vector), rt_art.obs_dim - rt_art.live_obs_dim)

            # Reject invalid history_encoder_type and reject auditing A3 actor without sequence_reward_ensemble.
            bad_d = actor_art.to_dict()
            bad_d["history_encoder_type"] = "bogus_encoder"
            with self.assertRaises(ValueError):
                NeubayActorArtifact.from_dict(bad_d)
            with self.assertRaises(ValueError):
                audit_neubay_policy(rt_art, wm, h3_art, ev_c, device="cpu")

            audit = audit_neubay_policy(
                rt_art,
                wm,
                h3_art,
                ev_c,
                rated_shots=shots,
                episodes=episodes,
                sequence_reward_ensemble=seq_ens,
                sequence_lcb_beta=0.5,
                eval_episodes=4,
                bag_count=4,
                device="cpu",
                seed=17,
            )
            self.assertIsNotNone(audit.warm_ablation)
            self.assertTrue(len(audit.sequential_bags) >= 2)
            self.assertLessEqual(audit.cpu_parity.max_abs_diff_vs_pytorch, 1e-4)

    def test_v2_causal_tcn_13d_term11d_extraction_parity_telescopic_training_and_actor_integration(self) -> None:
        import torch

        # 1. Verify v2 trajectory extraction: SOUP at 1.9 bar must have small soak_frac (W < 0.5), NOT 1.0!
        soup_ep = _make_episode("soup_v2", peak_p=1.9, tail_p=1.5, ratio=3.0, time_s=24.0)
        obs_v1 = build_sequence_reward_trajectory_from_episode(soup_ep, feature_version=1)
        obs_v2 = build_sequence_reward_trajectory_from_episode(soup_ep, feature_version=2)
        self.assertEqual(obs_v1.in_dim, SEQ_REWARD_IN_DIM)
        self.assertEqual(obs_v1.term_dim, SEQ_REWARD_TERM_DIM)
        self.assertEqual(obs_v2.in_dim, SEQ_REWARD_V2_IN_DIM)
        self.assertEqual(obs_v2.term_dim, SEQ_REWARD_V2_TERM_DIM)
        self.assertEqual(obs_v2.feature_version, 2)
        self.assertAlmostEqual(float(obs_v1.term[5]), 1.0, places=3)  # legacy P<3.0 conflation
        self.assertLess(float(obs_v2.term[5]), 0.35)                 # true W<0.5 soak fraction
        self.assertGreater(float(obs_v2.term[8]), 0.1)               # mean_q_bev/4
        self.assertGreater(float(obs_v2.term[10]), 0.1)              # mean_q_pump/6

        # Resampling helper supports v2 pump_flow_ml_s and rejects missing/non-finite pump_flow_ml_s.
        el = np.arange(soup_ep.step_count, dtype=np.float64) * 0.25
        obs_v2_ex = extract_sequence_reward_observation(
            elapsed_s=el,
            pressure_bar=soup_ep.sequence.pressure_bar,
            beverage_flow_gs=soup_ep.sequence.beverage_flow_g_s,
            weight_g=soup_ep.sequence.weight_g,
            dose_g=18.0,
            pump_flow_ml_s=soup_ep.sequence.pump_flow_ml_s,
            feature_version=2,
        )
        self.assertEqual(obs_v2_ex.feature_version, 2)
        with self.assertRaises(ValueError):
            build_sequence_reward_trajectory(
                pressure_bar=soup_ep.sequence.pressure_bar,
                beverage_flow_gs=soup_ep.sequence.beverage_flow_g_s,
                weight_g=soup_ep.sequence.weight_g,
                temperature_c=soup_ep.sequence.temperature_c,
                valve_open=soup_ep.sequence.valve_open,
                dose_g=18.0,
                feature_version=2,
                pump_flow_ml_s=None,
            )
        bad_qp = soup_ep.sequence.pump_flow_ml_s.copy()
        bad_qp[2] = float("nan")
        with self.assertRaises(ValueError):
            build_sequence_reward_trajectory(
                pressure_bar=soup_ep.sequence.pressure_bar,
                beverage_flow_gs=soup_ep.sequence.beverage_flow_g_s,
                weight_g=soup_ep.sequence.weight_g,
                temperature_c=soup_ep.sequence.temperature_c,
                valve_open=soup_ep.sequence.valve_open,
                dose_g=18.0,
                feature_version=2,
                pump_flow_ml_s=bad_qp,
            )

        # 2. Pure-NumPy vs PyTorch exact parity + telescopic identity + v1/v2 mismatch rejection.
        torch.manual_seed(42)
        tcn_pt = CausalTcnRbRLModel(step_hidden_dim=12, emb_dim=10, phi_hidden_dim=16, dropout=0.0)
        tcn_pt.eval()
        tcn_art = tcn_pt.to_artifact(temperature=1.55)
        self.assertEqual(tcn_art.format, SEQ_REWARD_V2_FORMAT)
        self.assertEqual(tcn_art.encoder_type, SEQ_REWARD_ENCODER_TCN)
        self.assertEqual(tcn_art.feature_version, 2)
        rt_art = SequencePreferenceRewardArtifact.from_dict(tcn_art.to_dict())
        self.assertEqual(rt_art.encoder_type, SEQ_REWARD_ENCODER_TCN)

        # Cross-version observation must be rejected zero-trust!
        with self.assertRaises(ValueError):
            tcn_art.score(obs_v1)

        tcn_reloaded = sequence_reward_model_from_artifact(rt_art, device="cpu")
        classic_ep = _make_episode("c9_v2", peak_p=8.5, tail_p=6.5, ratio=2.0, time_s=28.0)
        obs_c9_v2 = build_sequence_reward_trajectory_from_episode(classic_ep, feature_version=2)
        hist_v2 = SequencePreferenceHistory(
            comparisons=(SequenceHistoricalPreferenceObservation(obs_v2, obs_c9_v2, confidence=1.2),),
            prior_shot_observations=(obs_v2, obs_c9_v2),
        )
        steps_np, tot_np = rt_art.score_steps(obs_v2, hist_v2)
        self.assertAlmostEqual(float(np.sum(steps_np)), tot_np, places=6)
        with torch.no_grad():
            sq = torch.from_numpy(obs_v2.seq[None, ...])
            mw = torch.from_numpy(obs_v2.mass[None, ...])
            ln = torch.tensor([obs_v2.step_count], dtype=torch.int64)
            tm = torch.from_numpy(obs_v2.term[None, ...])
            rc, rt_t, eq, _ = tcn_reloaded.encode_trajectories(sq, mw, ln, tm)
            pt_cold = float(((rc + rt_t) / rt_art.temperature).item())
        self.assertAlmostEqual(rt_art.score(obs_v2, None), pt_cold, places=5)

        # 3. End-to-end K_R=2 v2 TCN training + store round-trip + audit + closed-loop actor rollout!
        episodes: list[HydraulicTrainingEpisode] = []
        shots: list[RatedPreferenceShot] = []
        pairs: list[BeanPreferencePair] = []
        for u in range(4):
            uid = f"u_tcn_{u}"
            e_good = _make_episode(f"{uid}_g", peak_p=8.5, tail_p=5.5, ratio=2.0, time_s=26.0)
            e_soup = _make_episode(f"{uid}_s", peak_p=2.0, tail_p=1.6, ratio=3.0, time_s=22.0)
            e_bad = _make_episode(f"{uid}_b", peak_p=9.5, tail_p=9.5, ratio=1.2, time_s=40.0, channel_spike=1.8)
            for idx_e, ep in enumerate((e_good, e_soup, e_bad)):
                episodes.append(ep)
                shots.append(_rated_shot_from_ep(ep, uid, "bean_tcn", 1_700_000_000 + u * 1000 + idx_e * 100))
            pairs.append(BeanPreferencePair(f"{uid}_p1", uid, "bean_tcn", e_good.episode_id, e_bad.episode_id, 1, 2.0, 1_700_000_000 + u * 1000 + 250, 1.0))
            pairs.append(BeanPreferencePair(f"{uid}_p2", uid, "bean_tcn", e_soup.episode_id, e_bad.episode_id, 1, 1.8, 1_700_000_000 + u * 1000 + 350, 1.0))

        cfg_v2 = SequencePreferenceRewardConfig(
            encoder_type=SEQ_REWARD_ENCODER_TCN,
            step_hidden_dim=12,
            emb_dim=10,
            phi_hidden_dim=16,
            dropout=0.1,
            epochs=2,
            batch_size=8,
            cv_folds=2,
            pump_flow_gain_aug_range=0.15,
            device="cpu",
            seed=19,
        )
        ens_v2, metrics_v2 = SequencePreferenceRewardTrainer(cfg_v2).train_and_evaluate(
            episodes=episodes,
            rated_shots=shots,
            preference_pairs=pairs,
        )
        self.assertEqual(ens_v2.encoder_type, SEQ_REWARD_ENCODER_TCN)
        self.assertEqual(ens_v2.feature_version, 2)
        self.assertEqual(ens_v2.in_dim, SEQ_REWARD_V2_IN_DIM)
        self.assertEqual(ens_v2.term_dim, SEQ_REWARD_V2_TERM_DIM)

        with tempfile.TemporaryDirectory() as tmp:
            st = FileSequencePreferenceRewardStore(Path(tmp) / "tcn_v2.json")
            st.save_ensemble(ens_v2, metrics_v2)
            reloaded_ens = st.load_ensemble()
            self.assertIsNotNone(reloaded_ens)
            assert reloaded_ens is not None
            self.assertEqual(reloaded_ens.encoder_type, SEQ_REWARD_ENCODER_TCN)

        audit_v2 = audit_sequence_preference_reward(
            ens_v2,
            oof_metrics=metrics_v2,
            episodes=episodes,
            rated_shots=shots,
            preference_pairs=pairs,
            device="cpu",
        )
        self.assertLessEqual(audit_v2.cpu_parity.max_abs_diff_vs_pytorch, 1e-4)
        self.assertLessEqual(audit_v2.taste_sanity.telescopic_max_error, 1e-5)
        self.assertIsNotNone(audit_v2.taste_sanity.clean_soup_lcb)
        self.assertIsNotNone(audit_v2.taste_sanity.coarse_gusher_lcb)
        self.assertIsNotNone(audit_v2.taste_sanity.pump_flow_up15_mae)
        self.assertIsNotNone(audit_v2.taste_sanity.pump_flow_dn15_mae)
        md_v2 = format_sequence_reward_audit_markdown(audit_v2)
        self.assertIn("Clean Flow-Mode SOUP", md_v2)
        self.assertIn("Q_pump", md_v2)

        # Verify closed-loop rollout with v2 TCN reward scorer extracts 13D observations including simulated Q_pump.
        wm = VectorizedHydraulicGRUEnsemble(ensemble_size=2, hidden_dim=12, num_layers=1)
        h3_art = NeuralKernelPreferenceGP(REWARD_FEATURE_DIM, hidden_dim=12, emb_dim=8).to_artifact(
            feature_median=np.zeros(REWARD_FEATURE_DIM, dtype=np.float32),
            feature_scale=np.ones(REWARD_FEATURE_DIM, dtype=np.float32),
            temperature=1.5,
            max_history_pairs=10,
            training_shot_count=len(shots),
            training_pair_count=len(pairs),
            training_user_count=4,
        )
        ctxs = build_policy_shot_contexts(
            episodes=episodes,
            rated_shots=shots,
            preference_pairs=pairs,
            reward_artifact=h3_art,
            actor_owns_yield=True,
            dual_limit=True,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
            sequence_reward_ensemble=ens_v2,
            use_sequence_history_encoder=True,
            device="cpu",
            seed=19,
        )
        self.assertEqual(ctxs[0].seq_obs.feature_version, 2)
        scorer_v2 = GpuSequenceRewardEnsembleScorer(ens_v2, device="cpu")
        sim_v2 = NeubayClosedLoopSimulator(
            wm, h3_art, PolicySafetyConfig.for_actor_owned_yield(),
            sequence_reward_scorer=scorer_v2,
            use_sequence_history_encoder=True,
            device="cpu",
        )
        from espresso_rl.domain.neubay_policy import policy_obs_dim
        from espresso_rl.optimizers.neubay_actor_critic import RecurrentTanhGaussianActor
        actor_v2 = RecurrentTanhGaussianActor(
            policy_obs_dim(10, dual_limit=True, history_encoding_mode=HISTORY_ENCODING_DEEPSETS, history_set_out_dim=8),
            rnn_hidden_dim=12,
            mlp_hidden_dim=12,
            skip_bean_context=True,
            dual_limit=True,
            h3_emb_dim=10,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
            history_set_hidden_dim=12,
            history_set_out_dim=8,
        )
        rb = sim_v2.rollout_batch(actor_v2, ctxs[:2], deterministic=True, rng=np.random.default_rng(19), return_features=True)
        self.assertIsNotNone(rb.extracted_seq_obs)
        assert rb.extracted_seq_obs is not None
        self.assertEqual(rb.extracted_seq_obs[0].feature_version, 2)
        self.assertEqual(rb.extracted_seq_obs[0].in_dim, SEQ_REWARD_V2_IN_DIM)

    def test_hexagonal_boundary_core_does_not_import_adapters(self) -> None:
        src_root = Path(__file__).resolve().parents[1] / "src" / "espresso_rl"
        for layer in ("domain", "ports", "application", "optimizers"):
            for py_file in (src_root / layer).rglob("*.py"):
                text = py_file.read_text(encoding="utf-8")
                self.assertNotIn(
                    "espresso_rl.adapters",
                    text,
                    msg=f"Hexagonal architecture violation: {py_file} imports adapters!",
                )


if __name__ == "__main__":
    unittest.main()
