from __future__ import annotations

import unittest

import numpy as np
import torch

from espresso_rl.application.live_assist import LiveAssistPolicyService
from espresso_rl.domain.ed25519 import public_key_from_seed
from espresso_rl.domain.esp32_binary_codec import (
    ACTOR_FLAG_DEEPSETS,
    ACTOR_FLAG_DUAL_LIMIT,
    ACTOR_FLAG_WINNER_SUMMARY,
    HEADER_STRUCT,
    build_esp32_golden_parity_fixture,
    decode_actor_bin,
    encode_actor_bin,
)
from espresso_rl.domain.hydraulic_world_model import DoseSource, HydraulicTrainingEpisode, WeightSource
from espresso_rl.domain.live_telemetry import LiveShotSampleEvent, LiveShotStartedEvent
from espresso_rl.domain.models import FIXED_CADENCE_SAMPLE_INTERVAL_MS, FixedCadenceShotSequence
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODING_DEEPSETS,
    HISTORY_ENCODING_DEEPSETS_H3_ONLY,
    HISTORY_ENCODING_LEGACY,
    HISTORY_ENCODING_WINNER_SUMMARY,
    BrewStylePrior,
    NeubayActorArtifact,
    PolicySafetyConfig,
    build_bean_taste_context,
    extract_history_pair_tensors,
    history_pair_feature_dim,
    invert_preference_history,
    policy_obs_dim,
    uses_history_set_encoder,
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
from espresso_rl.optimizers.model_auditor import actor_from_artifact, audit_neubay_policy
from espresso_rl.optimizers.neubay_actor_critic import (
    HistorySetEncoder,
    NeubayActorCriticTrainer,
    NeubayTrainingConfig,
    PolicyShotContext,
    RecurrentTanhGaussianActor,
    build_training_style_pools,
    sample_bracketed_training_context,
)


def _make_dummy_h3(emb_dim: int = 8, hidden_dim: int = 16) -> PreferenceRewardArtifact:
    rng = np.random.default_rng(101)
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


def _make_shot_features(*, ratio: float, dose: float, time_s: float, peak_p: float, mean_p: float, flow: float) -> RewardShotFeatures:
    vals = [
        ratio,
        dose,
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


def _make_episode(ep_id: str, *, peak_p: float, ratio: float, dose: float = 18.0, steps: int = 36) -> HydraulicTrainingEpisode:
    p = np.linspace(1.0, peak_p, steps, dtype=np.float32)
    q = np.full(steps, (dose * ratio) / (steps * 0.25), dtype=np.float32)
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
        dose_in_g=dose,
        dose_observed=True,
        dose_source=DoseSource.STRUCTURED,
        terminal_yield_g=float(w[-1]),
        terminal_yield_observed=True,
        trust_weight=1.0,
        context_group_key="test_bean",
    )


class TestNeubayHistoryEncoders(unittest.TestCase):
    def test_winner_summary_prevents_bracketed_turbo_cancellation(self) -> None:
        h3 = _make_dummy_h3(emb_dim=8)
        f_turbo = _make_shot_features(ratio=2.5, dose=18.0, time_s=20.0, peak_p=5.5, mean_p=4.5, flow=2.2)
        f_classic = _make_shot_features(ratio=2.0, dose=18.0, time_s=30.0, peak_p=9.0, mean_p=8.0, flow=1.2)
        f_soup = _make_shot_features(ratio=3.2, dose=18.0, time_s=22.0, peak_p=2.0, mean_p=1.5, flow=2.6)

        bracket_hist = BeanPreferenceHistory(
            comparisons=(
                HistoricalPreferenceObservation(f_turbo, f_classic, confidence=1.0),
                HistoricalPreferenceObservation(f_turbo, f_soup, confidence=1.0),
            ),
            prior_shot_features=(f_turbo, f_classic, f_soup),
        )
        sp = BrewStylePrior.open_adaptive()
        ctx_sum = build_bean_taste_context(
            h3,
            bracket_hist,
            dose_in_g=18.0,
            target_yield_hint_g=36.0,
            style_prior=sp,
            history_encoding_mode=HISTORY_ENCODING_WINNER_SUMMARY,
        )
        v = ctx_sum.as_array()
        # Layout: meta (8) + mean_win (8) + emb_pos (8) + emb_neg (8) + win_phys (8) + repel_low (4) + repel_high (4)
        self.assertEqual(len(v), 8 + 3 * 8 + 16)
        emb_pos = v[16:24]
        emb_neg = v[24:32]
        win_phys = v[32:40]
        repel_low = v[40:44]
        repel_high = v[44:48]

        # Exact target winner peak pressure (5.5 / 10.0 = 0.55) preserved.
        self.assertAlmostEqual(float(win_phys[3]), 0.55, places=5)
        # Non-cancelling split physical margins: BOTH low-side (5.5 - 2.0) and high-side (9.0 - 5.5) strictly positive!
        self.assertAlmostEqual(float(repel_low[0]), 0.5 * (0.55 - 0.20), places=5)
        self.assertAlmostEqual(float(repel_high[0]), 0.5 * (0.90 - 0.55), places=5)
        # Non-cancelling embedding margins: both positive and negative orthants retain full signal.
        self.assertGreater(float(np.sum(emb_pos)), 0.0)
        self.assertGreater(float(np.sum(emb_neg)), 0.0)

        # True winner<->loser inversion swaps repel_low and repel_high cleanly.
        inv_hist = invert_preference_history(bracket_hist)
        ctx_inv = build_bean_taste_context(
            h3,
            inv_hist,
            dose_in_g=18.0,
            target_yield_hint_g=36.0,
            style_prior=sp,
            history_encoding_mode=HISTORY_ENCODING_WINNER_SUMMARY,
        )
        v_inv = ctx_inv.as_array()
        np.testing.assert_allclose(v_inv[40:44], repel_high, atol=1e-5)
        np.testing.assert_allclose(v_inv[44:48], repel_low, atol=1e-5)

    def test_deepsets_attention_permutation_invariance_empty_zeros_and_numpy_parity(self) -> None:
        torch.manual_seed(7)
        h3 = _make_dummy_h3(emb_dim=8)
        obs_dim = policy_obs_dim(8, dual_limit=True, history_encoding_mode=HISTORY_ENCODING_DEEPSETS, history_set_out_dim=12)
        actor = RecurrentTanhGaussianActor(
            obs_dim=obs_dim,
            rnn_hidden_dim=16,
            mlp_hidden_dim=16,
            skip_bean_context=True,
            dual_limit=True,
            h3_emb_dim=8,
            history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
            history_set_hidden_dim=16,
            history_set_out_dim=12,
        )
        actor.eval()
        art = actor.to_artifact(
            h3_emb_dim=8,
            safety_config=PolicySafetyConfig(),
            world_model_ensemble_size=4,
            training_steps=5,
        )

        # Build 4 distinct pairs and check permutation invariance across 3 shuffles!
        shots = [
            _make_shot_features(ratio=2.5, dose=18.0, time_s=20.0, peak_p=5.5, mean_p=4.5, flow=2.2),
            _make_shot_features(ratio=2.0, dose=18.0, time_s=30.0, peak_p=9.0, mean_p=8.0, flow=1.2),
            _make_shot_features(ratio=3.2, dose=18.0, time_s=22.0, peak_p=2.0, mean_p=1.5, flow=2.6),
            _make_shot_features(ratio=1.5, dose=18.0, time_s=28.0, peak_p=8.8, mean_p=7.5, flow=0.9),
        ]
        pairs = [
            HistoricalPreferenceObservation(shots[0], shots[1], confidence=0.6),
            HistoricalPreferenceObservation(shots[0], shots[2], confidence=1.2),
            HistoricalPreferenceObservation(shots[3], shots[2], confidence=0.9),
            HistoricalPreferenceObservation(shots[0], shots[3], confidence=0.4),
        ]
        h_orig = BeanPreferenceHistory(comparisons=tuple(pairs), prior_shot_features=tuple(shots))
        pf, plc, pm = extract_history_pair_tensors(h3, h_orig)

        assert actor.history_encoder is not None
        with torch.no_grad():
            se_pt = actor.history_encoder(
                torch.from_numpy(pf[None, ...]),
                torch.from_numpy(plc[None, ...]),
                torch.from_numpy(pm[None, ...]),
            ).squeeze(0).numpy()
        se_np = art.encode_history_set_numpy(pf, plc, pm)
        self.assertLess(float(np.max(np.abs(se_pt - se_np))), 1e-5)

        # Permutation invariance check (PyTorch & NumPy).
        for perm in ([3, 1, 0, 2], [2, 0, 3, 1], [1, 2, 3, 0]):
            h_perm = BeanPreferenceHistory(comparisons=tuple(pairs[i] for i in perm), prior_shot_features=tuple(shots))
            pf_p, plc_p, pm_p = extract_history_pair_tensors(h3, h_perm)
            se_perm_np = art.encode_history_set_numpy(pf_p, plc_p, pm_p)
            self.assertLess(float(np.max(np.abs(se_perm_np - se_np))), 1e-5)

        # Empty history yields exact zeros and finite gradients in mixed Cold+Warm backward pass!
        pf_0, plc_0, pm_0 = extract_history_pair_tensors(h3, BeanPreferenceHistory.empty())
        np.testing.assert_array_equal(art.encode_history_set_numpy(pf_0, plc_0, pm_0), np.zeros((12,), dtype=np.float32))

        actor.train()
        mix_pf = torch.from_numpy(np.stack([pf, pf_0], axis=0))
        mix_plc = torch.from_numpy(np.stack([plc, plc_0], axis=0))
        mix_pm = torch.from_numpy(np.stack([pm, pm_0], axis=0))
        out_mix = actor.history_encoder(mix_pf, mix_plc, mix_pm)
        np.testing.assert_array_equal(out_mix[1].detach().numpy(), np.zeros((12,), dtype=np.float32))
        out_mix.pow(2).sum().backward()
        for name, param in actor.history_encoder.named_parameters():
            self.assertIsNotNone(param.grad, f"missing grad for {name}")
            self.assertTrue(bool(torch.all(torch.isfinite(param.grad)).item()), f"non-finite grad in {name}")

    def test_json_binary_ed25519_and_live_controller_roundtrip_for_v6_modes(self) -> None:
        h3 = _make_dummy_h3(emb_dim=8)
        seed = bytes(range(1, 33))
        pub = public_key_from_seed(seed)
        f_w = _make_shot_features(ratio=2.5, dose=18.0, time_s=20.0, peak_p=5.5, mean_p=4.5, flow=2.2)
        f_l = _make_shot_features(ratio=2.0, dose=18.0, time_s=30.0, peak_p=9.0, mean_p=8.0, flow=1.2)
        hist = BeanPreferenceHistory(
            comparisons=(HistoricalPreferenceObservation(f_w, f_l, confidence=1.1),),
            prior_shot_features=(f_w, f_l),
        )

        for mode, set_h, set_o in (
            (HISTORY_ENCODING_WINNER_SUMMARY, 0, 0),
            (HISTORY_ENCODING_DEEPSETS, 16, 12),
            (HISTORY_ENCODING_DEEPSETS_H3_ONLY, 16, 12),
        ):
            torch.manual_seed(19)
            obs_dim = policy_obs_dim(8, dual_limit=True, history_encoding_mode=mode, history_set_out_dim=max(set_o, 4))
            actor = RecurrentTanhGaussianActor(
                obs_dim=obs_dim,
                rnn_hidden_dim=16,
                mlp_hidden_dim=16,
                skip_bean_context=True,
                dual_limit=True,
                h3_emb_dim=8,
                history_encoding_mode=mode,
                history_set_hidden_dim=max(set_h, 8),
                history_set_out_dim=max(set_o, 4),
            )
            art = actor.to_artifact(
                h3_emb_dim=8,
                safety_config=PolicySafetyConfig(),
                world_model_ensemble_size=4,
                training_steps=10,
            )
            # JSON roundtrip
            art_json = NeubayActorArtifact.from_dict(art.to_dict())
            self.assertEqual(art_json.history_encoding_mode, mode)
            # Signed ACT1 binary roundtrip + golden parity fixture
            raw_bin = encode_actor_bin(art, signing_seed=seed)
            art_bin = decode_actor_bin(raw_bin, public_key=pub, require_signature=True)
            self.assertEqual(art_bin.history_encoding_mode, mode)
            self.assertEqual(art_bin.obs_dim, obs_dim)
            fixture = build_esp32_golden_parity_fixture(art_bin, h3, signing_seed=seed)
            self.assertEqual(fixture["actor_meta"]["history_encoding_mode"], mode)

            # Bit-flip rejection
            tampered = bytearray(raw_bin)
            tampered[30] ^= 0x01
            with self.assertRaises(ValueError):
                decode_actor_bin(bytes(tampered), public_key=pub, require_signature=True)

            # LiveAssistPolicyService runs seamlessly on both v6 modes with strict safety bounds!
            emitted = []

            class _Pub:
                def publish_live_control_command(self, cmd) -> None:
                    emitted.append(cmd)

            class _NoShots:
                def get_shot(self, shot_id: str):
                    return None

                def list_machine_shots(self, install_id: str, machine_id: str, limit: int = 50):
                    return []

            class _NoHistory:
                def list_bean_comparisons(self, install_id: str, machine_id: str, bean_context_id: str, *, limit: int = 16):
                    return []

                def count_bean_comparisons(self, install_id: str, machine_id: str, bean_context_id: str) -> int:
                    return 0

                def upsert_comparison(self, comparison) -> None:
                    pass

                def delete_bean_comparisons(self, install_id: str, machine_id: str, bean_context_id: str) -> int:
                    return 0

                def delete_owner_comparisons(self, install_id: str, machine_id: str) -> int:
                    return 0

            ctrl = LiveAssistPolicyService(
                actor=art_bin,
                h3=h3,
                shots=_NoShots(),
                taste_history=_NoHistory(),
                publisher=_Pub(),
            )
            t0 = 1_700_000_000_000
            ctrl.shot_started(
                LiveShotStartedEvent(
                    f"s_{mode}",
                    "inst1",
                    "gm1",
                    t0,
                    250,
                    "scale",
                    "pump",
                    dose_g=18.0,
                    is_adaptive_profile=True,
                    style_prior=BrewStylePrior.open_adaptive(),
                    live_assist_enabled=True,
                )
            )
            ctrl.shot_sample(
                LiveShotSampleEvent(
                    f"s_{mode}", "inst1", "gm1", t0 + 250, 0, 250,
                    1.2, 2.0, 2.0, 4.0, 0.0, 0.0, 92.0, 92.0, PUMP_TARGET_MODE_PRESSURE, True,
                )
            )
            self.assertEqual(len(emitted), 1)
            cmd = emitted[0]
            self.assertGreaterEqual(cmd.pressure_target_bar, art_bin.safety_config.min_pressure_bar)
            self.assertLessEqual(cmd.pressure_target_bar, art_bin.safety_config.max_pressure_bar)

            # actor_from_artifact parity check
            pt_actor = actor_from_artifact(art_bin, device=torch.device("cpu"))
            b_ctx = art_bin.build_runtime_bean_context(h3, hist, dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=BrewStylePrior.open_adaptive())
            obs = np.concatenate([np.zeros((12,), dtype=np.float32), b_ctx.as_array()], axis=0)
            a_np, _ = art_bin.step_raw_numpy(obs, None)
            with torch.no_grad():
                a_pt, _ = pt_actor.act_step(torch.from_numpy(obs[None, :]), None, deterministic=True)
            self.assertLess(float(np.max(np.abs(a_np - a_pt.squeeze(0).numpy()))), 1e-5)

    def test_bracketed_training_sampler_and_end_to_end_mini_training(self) -> None:
        h3 = _make_dummy_h3(emb_dim=8)
        wm = VectorizedHydraulicGRUEnsemble(ensemble_size=2, hidden_dim=16, num_layers=1, dual_limit_physics=True)
        specs = [
            ("soup_1", "u_tr1", 2.0, 3.2),
            ("soup_2", "u_tr2", 2.4, 3.0),
            ("turbo_1", "u_tr1", 5.5, 2.5),
            ("turbo_2", "u_tr2", 5.8, 2.6),
            ("mid_1", "u_tr1", 7.4, 2.2),
            ("mid_2", "u_tr2", 7.6, 2.1),
            ("classic_1", "u_tr1", 9.0, 2.0),
            ("classic_2", "u_tr2", 9.2, 1.9),
            ("rist_1", "u_tr1", 8.5, 1.4),
            ("rist_2", "u_tr2", 8.8, 1.5),
        ]
        f_w = _make_shot_features(ratio=2.5, dose=18.0, time_s=20.0, peak_p=5.5, mean_p=4.5, flow=2.2)
        f_l = _make_shot_features(ratio=2.0, dose=18.0, time_s=30.0, peak_p=9.0, mean_p=8.0, flow=1.2)
        warm_h = BeanPreferenceHistory(
            comparisons=(HistoricalPreferenceObservation(f_w, f_l, confidence=1.0),),
            prior_shot_features=(f_w, f_l),
        )

        def _make_ctxs(mode: str) -> list[PolicyShotContext]:
            out: list[PolicyShotContext] = []
            for idx, (eid, uid, pk, rat) in enumerate(specs):
                ep = _make_episode(eid, peak_p=pk, ratio=rat)
                h = warm_h if (idx % 2 == 0) else BeanPreferenceHistory.empty()
                sp = BrewStylePrior.open_adaptive()
                b_ctx = build_bean_taste_context(h3, h, dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=sp, history_encoding_mode=mode)
                hf, hlc, hm = (
                    extract_history_pair_tensors(h3, h, history_encoding_mode=mode)
                    if uses_history_set_encoder(mode)
                    else (None, None, None)
                )
                out.append(PolicyShotContext(eid, uid, ep, h, 3.0, 36.0, b_ctx, 0.0, sp, hf, hlc, hm))
            return out

        # Verify leak-free bracketed history synthesis strictly stays inside train user IDs.
        tr_ds = _make_ctxs(HISTORY_ENCODING_DEEPSETS)
        pools = build_training_style_pools(tr_ds)
        rng = np.random.default_rng(5)
        for _ in range(12):
            sc = sample_bracketed_training_context(
                pools,
                reward_artifact=h3,
                safety=PolicySafetyConfig(),
                rng=rng,
                dual_limit=True,
                history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
            )
            self.assertIsNotNone(sc)
            assert sc is not None
            self.assertIn(sc.user_id, {"u_tr1", "u_tr2"})
            self.assertEqual(sc.style_prior, BrewStylePrior.open_adaptive())
            self.assertIsNotNone(sc.hist_pair_feats)

        # Mini end-to-end training smoke test across all v6 configurations (including v6.1 deepsets_h3_only)!
        for mode, brack_p in (
            (HISTORY_ENCODING_WINNER_SUMMARY, 0.0),
            (HISTORY_ENCODING_DEEPSETS, 0.0),
            (HISTORY_ENCODING_DEEPSETS, 0.5),
            (HISTORY_ENCODING_DEEPSETS_H3_ONLY, 0.0),
        ):
            ctxs = _make_ctxs(mode)
            cfg = NeubayTrainingConfig(
                rnn_hidden_dim=16,
                mlp_hidden_dim=16,
                critic_ensemble_size=2,
                redq_subset_size=2,
                rollout_batch_size=4,
                train_batch_size=4,
                total_iterations=2,
                updates_per_iteration=2,
                warmup_rollout_batches=1,
                eval_episode_count=4,
                skip_bean_context=True,
                dual_limit=True,
                history_encoding_mode=mode,
                history_set_hidden_dim=16,
                history_set_out_dim=12,
                bracketed_history_prob=brack_p,
                safety=PolicySafetyConfig(min_shot_steps=8, max_shot_steps=24),
                device="cpu",
                seed=7,
            )
            art, metrics = NeubayActorCriticTrainer(cfg).train_and_evaluate(
                world_model=wm,
                reward_artifact=h3,
                train_contexts=ctxs,
                eval_contexts=ctxs[:4],
            )
            self.assertEqual(art.history_encoding_mode, mode)
            self.assertEqual(metrics.actor_audit.safety_violations, 0)
            rep = audit_neubay_policy(art, wm, h3, ctxs[:4], eval_episodes=4, bag_count=2, device="cpu", seed=7)
            self.assertLess(rep.cpu_parity.max_abs_diff_vs_pytorch, 1e-4)

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            policy_obs_dim(32, dual_limit=True, history_encoding_mode="bogus_mode")
        with self.assertRaises(ValueError):
            NeubayTrainingConfig(bracketed_history_prob=1.2)
        with self.assertRaises(ValueError):
            NeubayTrainingConfig(history_encoding_mode="invalid")
        # Reject conflicting ACT1 flags (WINNER_SUMMARY | DEEPSETS)
        bad_hdr = HEADER_STRUCT.pack(0x31544341, 1, ACTOR_FLAG_DUAL_LIMIT | ACTOR_FLAG_WINNER_SUMMARY | ACTOR_FLAG_DEEPSETS, 0, 0)
        with self.assertRaises(ValueError):
            decode_actor_bin(bad_hdr)


if __name__ == "__main__":
    unittest.main()
