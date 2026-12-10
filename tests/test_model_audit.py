from __future__ import annotations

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
from espresso_rl.adapters.packed_hydraulic_cache import build_packed_hydraulic_cache
from espresso_rl.adapters.visualizer_preference_reward_source import (
    FilePreferenceRewardStore,
    build_packed_preference_cache,
)
from espresso_rl.domain.hydraulic_world_model import HydraulicWorldModelEvalMetrics
from espresso_rl.domain.model_audit import (
    CpuParityAudit,
    LocalPreferenceOverrideCheck,
    WarmCausalAblation,
    WorldModelRegimeBucket,
    evaluate_neubay_policy_gates,
    evaluate_preference_reward_gates,
    evaluate_world_model_gates,
    format_neubay_policy_audit_markdown,
    format_preference_reward_audit_markdown,
    format_world_model_audit_markdown,
)
from espresso_rl.domain.neubay_policy import (
    AntiHackAuditMetrics,
    DistributionSummary,
    NeubayPolicyEvalMetrics,
    PolicySafetyConfig,
    policy_obs_dim,
)
from espresso_rl.domain.preference_reward import (
    BeanPreferencePair,
    PreferenceRewardEvalMetrics,
    RatedPreferenceShot,
    extract_reward_features_22d,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    HydraulicWorldModelConfig,
    VectorizedHydraulicGRUEnsemble,
    export_world_model_checkpoint,
)
from espresso_rl.optimizers.model_auditor import (
    audit_neubay_policy,
    audit_preference_reward,
    audit_world_model,
)
from espresso_rl.optimizers.neubay_actor_critic import (
    RecurrentTanhGaussianActor,
)
from test_hydraulic_world_model_training import _make_gaggimate_v8_export
from test_neubay_actor_critic import _make_dummy_reward_artifact


class ModelAuditTests(unittest.TestCase):
    def test_release_gates_catch_failures_and_pass_valid_models(self) -> None:
        cp_ok = CpuParityAudit(
            artifact_bytes=100_000,
            load_ms=5.0,
            inference_ms=0.2,
            inference_unit="4Hz tick",
            max_abs_diff_vs_pytorch=1e-6,
            antisymmetry_max_err=0.0,
        )
        wm_fail = evaluate_world_model_gates(
            nan_count=1,
            rollout_pressure_rmse_bar=3.5,
            rollout_ci95_coverage=0.5,
            counterfactual_dp_bar=0.2,
            cpu_parity=cp_ok,
        )
        self.assertFalse(all(g.passed for g in wm_fail))

        soup_bad = WorldModelRegimeBucket("SOUP Pressure-Mode (<= 3.5 bar)", 250, 128, 1.55, +1.52, 1.70, 0.95)
        soup_ok = WorldModelRegimeBucket("SOUP Pressure-Mode (<= 3.5 bar)", 250, 128, 0.55, +0.30, 0.65, 0.95)
        wm_bias_fail = evaluate_world_model_gates(
            nan_count=0,
            rollout_pressure_rmse_bar=1.2,
            rollout_ci95_coverage=0.96,
            counterfactual_dp_bar=-2.5,
            cpu_parity=cp_ok,
            regime_breakdown=(soup_bad,),
        )
        self.assertFalse(all(g.passed for g in wm_bias_fail))

        wm_pass = evaluate_world_model_gates(
            nan_count=0,
            rollout_pressure_rmse_bar=1.2,
            rollout_ci95_coverage=0.96,
            counterfactual_dp_bar=-2.5,
            cpu_parity=cp_ok,
            regime_breakdown=(soup_ok,),
            counterfactual_dq_bev_gs=-0.55,
            cf_flow_3bar_gs=1.10,
            cf_flow_6bar_gs=1.85,
            cf_flow_9bar_gs=2.40,
        )
        self.assertTrue(all(g.passed for g in wm_pass))
        self.assertTrue(any(g.name == "counterfactual_flow_monotonicity" and g.passed for g in wm_pass))

        # Inverted Darcy sweep (higher pressure lowers flow, like legacy WM-v1) MUST fail the release gate!
        wm_inv_fail = evaluate_world_model_gates(
            nan_count=0,
            rollout_pressure_rmse_bar=1.2,
            rollout_ci95_coverage=0.96,
            counterfactual_dp_bar=-2.5,
            cpu_parity=cp_ok,
            regime_breakdown=(soup_ok,),
            counterfactual_dq_bev_gs=-0.06,
            cf_flow_3bar_gs=2.40,
            cf_flow_6bar_gs=1.80,
            cf_flow_9bar_gs=1.30,
        )
        self.assertFalse(all(g.passed for g in wm_inv_fail))
        self.assertTrue(any(g.name == "counterfactual_flow_monotonicity" and not g.passed for g in wm_inv_fail))

        # Flat / near-zero flow slope or weak -3 bar drop MUST also fail counterfactual_flow_monotonicity!
        wm_flat_fail = evaluate_world_model_gates(
            nan_count=0,
            rollout_pressure_rmse_bar=1.2,
            rollout_ci95_coverage=0.96,
            counterfactual_dp_bar=-2.5,
            cpu_parity=cp_ok,
            regime_breakdown=(soup_ok,),
            counterfactual_dq_bev_gs=-0.07,
            cf_flow_3bar_gs=1.10,
            cf_flow_6bar_gs=1.20,
            cf_flow_9bar_gs=1.30,
        )
        self.assertTrue(any(g.name == "counterfactual_flow_monotonicity" and not g.passed for g in wm_flat_fail))

        h3_m = PreferenceRewardEvalMetrics(
            total_queries=100,
            unseen_user_count=10,
            overall_accuracy=0.60,
            z12_accuracy=0.62,
            z20_accuracy=0.68,
            high_contrast_accuracy=0.70,
            calibrated_nll=0.65,
            temperature=2.0,
            hist0_count=40,
            hist0_accuracy=0.55,
            hist3_count=40,
            hist3_accuracy=0.63,
            cross_profile_count=60,
            cross_profile_accuracy=0.64,
        )
        ov_fail = LocalPreferenceOverrideCheck("SOUP Style Preferred Over Classic 9-Bar", 6, -0.69, -0.50, -0.70, -0.35)
        ov_pass = LocalPreferenceOverrideCheck("SOUP Style Preferred Over Classic 9-Bar", 6, +0.40, -0.30, +0.25, -0.20)
        self.assertFalse(all(g.passed for g in evaluate_preference_reward_gates(oof_metrics=h3_m, cpu_parity=cp_ok, local_override_checks=(ov_fail,))))
        self.assertTrue(all(g.passed for g in evaluate_preference_reward_gates(oof_metrics=h3_m, cpu_parity=cp_ok, local_override_checks=(ov_pass,))))

        ds = DistributionSummary(mean=35.0, p05=22.0, p50=35.0, p95=55.0)
        ds_slew = DistributionSummary(mean=0.2, p05=0.1, p50=0.2, p95=0.3)
        ds_z = DistributionSummary(mean=2.5, p05=1.2, p50=2.5, p95=3.8)
        audit_ok = AntiHackAuditMetrics(ds, ds, ds, ds, ds, ds_slew, ds_z, safety_violations=0)
        audit_viol = AntiHackAuditMetrics(ds, ds, ds, ds, ds, ds_slew, ds_z, safety_violations=1)
        m_ok = NeubayPolicyEvalMetrics(10, 2, 4, -0.1, 0.0, 0.1, 0.65, -0.5, 0.05, audit_ok, audit_ok)
        m_bad = NeubayPolicyEvalMetrics(10, 2, 4, -0.1, 0.0, 0.1, 0.65, -0.5, 0.05, audit_ok, audit_viol)
        warm_ok = WarmCausalAblation(5, -0.05, -0.08, -0.10, 0.03, 0.05, 0.6)
        self.assertTrue(all(g.passed for g in evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=warm_ok, cpu_parity=cp_ok)))
        self.assertFalse(all(g.passed for g in evaluate_neubay_policy_gates(eval_metrics=m_bad, warm_ablation=warm_ok, cpu_parity=cp_ok)))

    def test_all_three_model_auditors_and_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            torch.manual_seed(5)

            # 1. Build synthetic K=4 world model, H3 reward artifact, and v2 skip-connected Actor.
            wm = VectorizedHydraulicGRUEnsemble(ensemble_size=4, hidden_dim=16, num_layers=1)
            wm_cfg = HydraulicWorldModelConfig(hidden_dim=16, ensemble_size=4, epochs=1, device="cpu", seed=5)
            wm_path = tmp_path / "wm.json"
            FileHydraulicWorldModelStore(wm_path).save_checkpoint(
                export_world_model_checkpoint(wm, wm_cfg),
                HydraulicWorldModelEvalMetrics(8, 8, 0, 0.5, 0.5, 0.3, 0.2, 0.4, 2.0, 3.0, None, ensemble_size=4),
            )

            rew_art = _make_dummy_reward_artifact(emb_dim=8)
            rew_path = tmp_path / "h3.json"
            FilePreferenceRewardStore(rew_path).save_artifact(
                rew_art,
                PreferenceRewardEvalMetrics(
                    total_queries=12,
                    unseen_user_count=4,
                    overall_accuracy=0.65,
                    z12_accuracy=0.70,
                    z20_accuracy=0.75,
                    high_contrast_accuracy=0.75,
                    calibrated_nll=0.60,
                    temperature=1.5,
                    hist0_count=4,
                    hist0_accuracy=0.55,
                    hist3_count=4,
                    hist3_accuracy=0.75,
                    cross_profile_count=8,
                    cross_profile_accuracy=0.70,
                ),
            )

            obs_d = policy_obs_dim(8)
            actor = RecurrentTanhGaussianActor(obs_d, rnn_hidden_dim=16, mlp_hidden_dim=16, skip_bean_context=True)
            pol_art = actor.to_artifact(
                h3_emb_dim=8,
                safety_config=PolicySafetyConfig(min_yield_ratio_mult=0.65, max_yield_ratio_mult=1.45),
                world_model_ensemble_size=4,
                training_steps=50,
            )
            pol_path = tmp_path / "actor.json"
            ds = DistributionSummary(mean=35.0, p05=25.0, p50=35.0, p95=45.0)
            dummy_audit = AntiHackAuditMetrics(ds, ds, ds, ds, ds, ds, ds, safety_violations=0)
            FileNeubayPolicyStore(pol_path).save_artifact(
                pol_art,
                NeubayPolicyEvalMetrics(4, 1, 4, -0.1, 0.0, 0.1, 0.75, -0.2, 0.02, dummy_audit, dummy_audit),
            )

            # 2. Build 12 matching rated hydraulic episodes across 4 users (varying pressure to include cross-profile styles).
            episodes = []
            rated_shots = []
            pref_pairs = []
            for u_idx in range(4):
                uid = f"u{u_idx}"
                sids = []
                for s_idx in range(3):
                    ts = 1_700_000_000 + u_idx * 10_000 + s_idx * 600
                    p_set = 3.0 if s_idx == 0 else (6.5 if s_idx == 1 else 9.0)
                    raw = _make_gaggimate_v8_export(
                        shot_id=f"u{u_idx}_s{s_idx}",
                        with_scale=True,
                        puck_conductance=0.55 + 0.08 * s_idx,
                        steady_pressure_bar=p_set,
                        dose_in="18.0",
                        timestamp=ts,
                    )
                    ep = parse_gaggimate_export_payload(raw, trust_weight=1.0, context_group_key=uid)
                    episodes.append(ep)
                    seq = ep.sequence
                    n = ep.step_count
                    feat22 = extract_reward_features_22d(
                        elapsed_s=np.arange(n, dtype=np.float64) * ep.dt_s,
                        pressure_bar=seq.pressure_bar,
                        pressure_target_bar=seq.pressure_target_bar,
                        beverage_flow_gs=seq.beverage_flow_g_s,
                        weight_g=seq.weight_g,
                        temperature_c=seq.temperature_c,
                        valve_open=seq.valve_open,
                        dose_g=18.0,
                        beverage_out_g=float(ep.terminal_yield_g or np.max(seq.weight_g)),
                        shot_time_s=float((n - 1) * ep.dt_s),
                        roast_level_code=3.0,
                    )
                    sid = ep.episode_id
                    sids.append((sid, ts))
                    rated_shots.append(
                        RatedPreferenceShot(
                            shot_id=sid,
                            user_id=uid,
                            bean_session_key="bean_1",
                            timestamp=ts,
                            features=feat22,
                            trust_weight=1.0,
                        )
                    )
                for j in range(1, len(sids)):
                    pref_pairs.append(
                        BeanPreferencePair(
                            pair_id=f"{uid}_p{j}",
                            user_id=uid,
                            bean_session_key="bean_1",
                            new_shot_id=sids[j][0],
                            anchor_shot_id=sids[j - 1][0],
                            label=1,
                            z_margin=2.0,
                            timestamp=sids[j][1],
                            trust_weight=1.0,
                        )
                    )

            hyd_cache = tmp_path / "hyd.npz"
            rat_cache = tmp_path / "rat.npz"
            build_packed_hydraulic_cache(episodes, hyd_cache)
            build_packed_preference_cache(rated_shots, pref_pairs, rat_cache)

            # Direct optimizer API checks.
            wm_rep = audit_world_model(wm, episodes, artifact_bytes=wm_path.stat().st_size, load_ms=1.0, device="cpu")
            wm_md = format_world_model_audit_markdown(wm_rep)
            self.assertIn("Hydraulic World Model Production Audit", wm_md)
            self.assertIn("Shot Style & Pressure Regime Stratification", wm_md)
            self.assertIn("Fixed-puck Pressure-Mode counterfactual Darcy sweep", wm_md)
            self.assertGreater(len(wm_rep.regime_breakdown), 0)
            self.assertIsNotNone(wm_rep.low_pressure_command_peak_bar)
            self.assertIsNotNone(wm_rep.cf_flow_3bar_gs)
            self.assertIsNotNone(wm_rep.cf_flow_6bar_gs)
            self.assertIsNotNone(wm_rep.cf_flow_9bar_gs)
            self.assertEqual(wm_rep.nan_count, 0)

            rew_rep = audit_preference_reward(rew_art, rated_shots=rated_shots, artifact_bytes=rew_path.stat().st_size, load_ms=0.5)
            self.assertIn("H3 Preference Reward Model Production Audit", format_preference_reward_audit_markdown(rew_rep))
            self.assertLessEqual(rew_rep.cpu_parity.max_abs_diff_vs_pytorch, 1e-4)

            # Standalone audit_models CLI end-to-end across all 3 artifacts!
            scripts_dir = Path(__file__).parents[1] / "scripts" / "evaluation"
            sys.path.insert(0, str(scripts_dir))
            try:
                import audit_models as cli

                rc = cli.main(
                    [
                        "--hydraulic-cache",
                        str(hyd_cache),
                        "--rated-cache",
                        str(rat_cache),
                        "--world-model",
                        str(wm_path),
                        "--reward-model",
                        str(rew_path),
                        "--policy",
                        str(pol_path),
                        "--wm-max-episodes",
                        "4",
                        "--policy-eval-episodes",
                        "3",
                        "--policy-bags",
                        "3",
                        "--device",
                        "cpu",
                    ]
                )
                self.assertEqual(rc, 0)
                for p in (wm_path, rew_path, pol_path):
                    self.assertTrue(p.with_suffix(".audit.json").is_file())
                    self.assertTrue(p.with_suffix(".audit.md").is_file())
                    data = json.loads(p.with_suffix(".audit.json").read_text(encoding="utf-8"))
                    self.assertIn("gates", data)
                    self.assertIn("cpu_parity", data)
                pol_audit_json = json.loads(pol_path.with_suffix(".audit.json").read_text(encoding="utf-8"))
                self.assertEqual(pol_audit_json["eval_metrics"]["actor_audit"]["safety_violations"], 0)
                self.assertIn("warm_ablation", pol_audit_json)
                self.assertIn("coarse_soup_style_responses", pol_audit_json)
                wm_audit_json = json.loads(wm_path.with_suffix(".audit.json").read_text(encoding="utf-8"))
                self.assertIn("regime_breakdown", wm_audit_json)
                self.assertIn("low_pressure_command_peak_bar", wm_audit_json)
                self.assertIn("cf_flow_3bar_gs", wm_audit_json)
                self.assertIn("cf_flow_6bar_gs", wm_audit_json)
                self.assertIn("cf_flow_9bar_gs", wm_audit_json)
                rew_audit_json = json.loads(rew_path.with_suffix(".audit.json").read_text(encoding="utf-8"))
                self.assertIn("local_override_checks", rew_audit_json)
            finally:
                sys.path.remove(str(scripts_dir))


if __name__ == "__main__":
    unittest.main()
