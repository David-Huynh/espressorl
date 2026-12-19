from __future__ import annotations

import ast
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from espresso_rl.adapters.file_neubay_policy_store import FileNeubayPolicyStore
from espresso_rl.adapters.file_sequence_preference_reward_store import FileSequencePreferenceRewardStore
from espresso_rl.adapters.gaggimate_shot_export import (
    FileHydraulicWorldModelStore,
    parse_gaggimate_export_payload,
)
from espresso_rl.adapters.packed_hydraulic_cache import build_packed_hydraulic_cache
from espresso_rl.adapters.visualizer_preference_reward_source import (
    FilePreferenceRewardStore,
    build_packed_preference_cache,
)
from espresso_rl.application.neubay_policy_training import build_policy_shot_contexts
from espresso_rl.domain.hydraulic_world_model import HydraulicWorldModelEvalMetrics
from espresso_rl.domain.model_audit import (
    CpuParityAudit,
    CrossFamilyJudgeReport,
    CrossFamilyRegimeRow,
    DisturbanceRejectionReport,
    DisturbanceScenarioRow,
    JudgeArchetypeCompetence,
    LatentManifoldAuditReport,
    LocalPreferenceOverrideCheck,
    StyleResponseRow,
    UnifiedStackelbergAuditReport,
    UnifiedStackelbergModeAudit,
    WarmCausalAblation,
    WorldModelRegimeBucket,
    classify_latent_manifold_verdict,
    classify_shot_archetype,
    evaluate_neubay_policy_gates,
    evaluate_preference_reward_gates,
    evaluate_unified_stackelberg_gates,
    evaluate_world_model_gates,
    format_neubay_policy_audit_markdown,
    format_preference_reward_audit_markdown,
    format_sequence_reward_audit_markdown,
    format_unified_stackelberg_audit_markdown,
    format_world_model_audit_markdown,
)
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODER_SEQUENCE_A3,
    HISTORY_ENCODING_DEEPSETS,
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
from espresso_rl.domain.sequence_preference_reward import SequencePreferenceRewardEnsembleArtifact
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    HydraulicWorldModelConfig,
    VectorizedHydraulicGRUEnsemble,
    export_world_model_checkpoint,
)
from espresso_rl.optimizers.model_auditor import (
    audit_neubay_policy,
    audit_preference_reward,
    audit_sequence_preference_reward,
    audit_world_model,
)
from espresso_rl.optimizers.neubay_actor_critic import (
    RecurrentTanhGaussianActor,
)
from espresso_rl.optimizers.sequence_preference_reward_trainer import PurePerStepRbRLMLP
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
                self.assertIn("archetype_competence", rew_audit_json)
            finally:
                sys.path.remove(str(scripts_dir))

    def test_archetype_classifier_boundaries_and_invalid_inputs(self) -> None:
        self.assertEqual(
            classify_shot_archetype(peak_pressure_bar=2.4, brew_ratio=3.2, shot_time_s=22.0, dose_g=18.0),
            "soup",
        )
        self.assertEqual(
            classify_shot_archetype(peak_pressure_bar=5.5, brew_ratio=2.7, shot_time_s=16.0, dose_g=18.0),
            "modern_turbo",
        )
        self.assertEqual(
            classify_shot_archetype(peak_pressure_bar=8.8, brew_ratio=1.35, shot_time_s=28.0, dose_g=18.0),
            "ristretto",
        )
        self.assertEqual(
            classify_shot_archetype(peak_pressure_bar=6.0, brew_ratio=3.6, shot_time_s=34.0, dose_g=18.0),
            "long_allonge",
        )
        # Declining lever takes priority over flat classic 9-bar when decline >= 2.5 bar.
        self.assertEqual(
            classify_shot_archetype(
                peak_pressure_bar=9.0,
                brew_ratio=2.0,
                shot_time_s=30.0,
                dose_g=18.0,
                pressure_decline_bar=3.5,
            ),
            "declining_lever",
        )
        self.assertEqual(
            classify_shot_archetype(
                peak_pressure_bar=9.0,
                brew_ratio=2.0,
                shot_time_s=30.0,
                dose_g=18.0,
                pressure_decline_bar=0.6,
            ),
            "classic_9bar",
        )
        self.assertEqual(
            classify_shot_archetype(peak_pressure_bar=7.0, brew_ratio=2.2, shot_time_s=26.0, dose_g=18.0),
            "other",
        )
        with self.assertRaises(ValueError):
            classify_shot_archetype(peak_pressure_bar=math.nan, brew_ratio=2.0, shot_time_s=28.0, dose_g=18.0)
        with self.assertRaises(ValueError):
            JudgeArchetypeCompetence("unknown_style", 10, 0.0, 0.0, 5, 0.5, False)
        with self.assertRaises(ValueError):
            JudgeArchetypeCompetence("soup", 10, 0.0, 0.0, 5, 1.2, False)
        with self.assertRaises(ValueError):
            JudgeArchetypeCompetence("soup", -1, 0.0, 0.0, 5, 0.5, False)

    def test_competence_gated_cross_family_and_disturbance_and_soup_gates(self) -> None:
        cp_ok = CpuParityAudit(100_000, 5.0, 0.2, "4Hz tick", 1e-6, 0.0)
        # 1. Reward model archetype balance + competence coverage gates (including user-capped override).
        comp_biased = (
            JudgeArchetypeCompetence("declining_lever", 500, -0.19, -0.20, 120, 0.63, True, cold_score_std=0.22),
            JudgeArchetypeCompetence("soup", 300, -1.10, -1.35, 80, 0.66, True, cold_score_std=0.28),
            JudgeArchetypeCompetence("ristretto", 400, -0.50, -0.66, 60, 0.47, False, cold_score_std=0.21),
        )
        g_rm_fail = evaluate_preference_reward_gates(oof_metrics=None, cpu_parity=cp_ok, archetype_competence=comp_biased)
        self.assertTrue(any(g.name == "archetype_cold_balance" and not g.passed for g in g_rm_fail))
        self.assertTrue(any(g.name == "archetype_competent_coverage" and not g.passed for g in g_rm_fail))

        comp_balanced = (
            JudgeArchetypeCompetence("declining_lever", 500, -0.25, -0.40, 120, 0.72, True, cold_score_std=0.20, user_capped_within_accuracy=0.70),
            JudgeArchetypeCompetence("classic_9bar", 800, -0.26, -0.42, 400, 0.50, False, cold_score_std=0.21, user_capped_within_accuracy=0.58),
            JudgeArchetypeCompetence("soup", 300, -0.75, -0.95, 80, 0.68, True, cold_score_std=0.22, user_capped_within_accuracy=0.66),
            JudgeArchetypeCompetence("modern_turbo", 400, -0.50, -0.68, 90, 0.71, True, cold_score_std=0.21, user_capped_within_accuracy=0.70),
        )
        g_rm_pass = evaluate_preference_reward_gates(oof_metrics=None, cpu_parity=cp_ok, archetype_competence=comp_balanced)
        self.assertTrue(any(g.name == "archetype_cold_balance" and g.passed for g in g_rm_pass))
        self.assertTrue(any(g.name == "archetype_competent_coverage" and g.passed for g in g_rm_pass))

        # 1b. Sequence RM SOUP-vs-Gusher + Q_pump +-15% calibration shift gates.
        from espresso_rl.domain.model_audit import RewardTasteSanityReport, evaluate_sequence_reward_gates

        ts_ok = RewardTasteSanityReport(
            lcb_beta=0.75,
            classic_1_20_mean=0.20, classic_1_20_lcb=0.05,
            lever_1_20_mean=0.19, lever_1_20_lcb=0.04,
            flat_9bar_1_20_mean=0.15, flat_9bar_1_20_lcb=0.00,
            stretched_1_38_mean=-0.05, stretched_1_38_lcb=-0.20,
            channel_blowout_mean=-0.10, channel_blowout_lcb=-0.30,
            choked_1_12_lcb=-1.20,
            ood_extreme_1_48_std=0.35, classic_1_20_std=0.18,
            smoothness_bias=0.005, smoothness_mae=0.025, telescopic_max_error=1e-7,
            clean_soup_mean=-0.70, clean_soup_lcb=-0.88,
            coarse_gusher_mean=-0.85, coarse_gusher_lcb=-1.05,
            pump_flow_up15_bias=-0.03, pump_flow_up15_mae=0.04,
            pump_flow_dn15_bias=0.02, pump_flow_dn15_mae=0.03,
        )
        g_seq_ok = evaluate_sequence_reward_gates(oof_metrics=None, taste_sanity=ts_ok, cpu_parity=cp_ok)
        self.assertTrue(any(g.name == "soup_vs_gusher_sanity" and g.passed for g in g_seq_ok))
        self.assertTrue(any(g.name == "pump_flow_calibration_robustness" and g.passed for g in g_seq_ok))

        ts_bad = RewardTasteSanityReport(
            **{
                **ts_ok.__dict__,
                "clean_soup_lcb": -1.20,
                "coarse_gusher_lcb": -0.95,
                "pump_flow_up15_bias": -0.15,
                "pump_flow_up15_mae": 0.16,
            }
        )
        g_seq_bad = evaluate_sequence_reward_gates(oof_metrics=None, taste_sanity=ts_bad, cpu_parity=cp_ok)
        self.assertTrue(any(g.name == "soup_vs_gusher_sanity" and not g.passed for g in g_seq_bad))
        self.assertTrue(any(g.name == "pump_flow_calibration_robustness" and not g.passed for g in g_seq_bad))

        # 2. Policy competence-gated cross-family transfer gate.
        ds = DistributionSummary(mean=32.0, p05=20.0, p50=32.0, p95=48.0)
        ds_slew = DistributionSummary(mean=0.2, p05=0.1, p50=0.2, p95=0.3)
        ds_z = DistributionSummary(mean=2.2, p05=1.2, p50=2.2, p95=3.2)
        audit_ok = AntiHackAuditMetrics(ds, ds, ds, ds, ds, ds_slew, ds_z, safety_violations=0)
        m_ok = NeubayPolicyEvalMetrics(64, 8, 4, -0.4, -0.2, 0.2, 0.68, -0.5, 0.05, audit_ok, audit_ok)

        # Passes when qualified archetypes pass even if excluded low-competence archetypes have negative overall gain!
        cf_pass = CrossFamilyJudgeReport(
            primary_name="A3",
            judge_name="H3-v2",
            min_competence_accuracy=0.60,
            min_competence_pairs=20,
            total_episodes=60,
            overall_primary_gain=0.15,
            overall_primary_win_rate=0.68,
            overall_judge_gain=-0.03,
            overall_judge_win_rate=0.47,
            qualified_episodes=40,
            qualified_archetypes=("declining_lever", "classic_9bar"),
            excluded_low_competence_archetypes=("modern_turbo", "soup"),
            qualified_judge_gain=0.12,
            qualified_judge_win_rate=0.65,
            human_flow_mode_pct=39.0,
            actor_flow_mode_pct=28.0,
            human_mean_flow_gs=1.41,
            actor_mean_flow_gs=1.45,
            human_tail_pressure_bar=5.3,
            actor_tail_pressure_bar=5.8,
            human_timeout_pct=9.0,
            actor_timeout_pct=4.0,
            regime_rows=(
                CrossFamilyRegimeRow("declining_lever", 20, 120, 0.78, True, -0.2, -0.1, 0.65, -0.4, -0.28, 0.12, 0.65),
                CrossFamilyRegimeRow("soup", 20, 80, 0.53, False, -0.4, -0.2, 0.70, -0.3, -0.60, -0.30, 0.15),
            ),
        )
        g_cf_pass = evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, cross_family_judge=cf_pass)
        self.assertTrue(any(g.name == "cross_family_qualified_transfer" and g.passed for g in g_cf_pass))

        # Fails when actor fails transfer on qualified high-competence archetypes (single-family reward hacking!).
        cf_hack = CrossFamilyJudgeReport(
            **{**cf_pass.__dict__, "qualified_judge_gain": -0.02, "qualified_judge_win_rate": 0.48}
        )
        g_cf_fail = evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, cross_family_judge=cf_hack)
        self.assertTrue(any(g.name == "cross_family_qualified_transfer" and not g.passed for g in g_cf_fail))

        # Never gates when no archetype meets the competence threshold (qualified_episodes == 0).
        cf_blind = CrossFamilyJudgeReport(
            **{
                **cf_pass.__dict__,
                "qualified_episodes": 0,
                "qualified_archetypes": (),
                "qualified_judge_gain": None,
                "qualified_judge_win_rate": None,
            }
        )
        g_cf_blind = evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, cross_family_judge=cf_blind)
        self.assertFalse(any(g.name == "cross_family_qualified_transfer" for g in g_cf_blind))

        # 3. Disturbance rejection gate (pass vs open-loop non-response fail).
        dr_pass = DisturbanceRejectionReport(
            evaluated_episodes=24,
            perturb_time_s=10.0,
            channeling_delta_log_g=1.0,
            choke_delta_log_g=-1.0,
            baseline=DisturbanceScenarioRow("Base", 8.0, 3.0, 0.0, 1.5, 2.0, 32.0, -0.30),
            channeling_closed_loop=DisturbanceScenarioRow("Chan CL", 6.2, 2.5, 10.0, 2.4, 2.1, 27.0, -0.42),
            channeling_open_loop=DisturbanceScenarioRow("Chan OL", 8.8, 3.0, 0.0, 3.3, 2.4, 23.0, -0.57),
            choke_closed_loop=DisturbanceScenarioRow("Choke CL", 9.4, 3.2, 0.0, 0.9, 1.9, 49.0, -0.45),
            choke_open_loop=DisturbanceScenarioRow("Choke OL", 7.3, 3.0, 0.0, 0.7, 1.7, 55.0, -0.52),
        )
        dr_fail = DisturbanceRejectionReport(
            **{
                **dr_pass.__dict__,
                "channeling_closed_loop": DisturbanceScenarioRow("Chan CL", 8.8, 3.0, 0.0, 3.3, 2.4, 23.0, -0.57),
            }
        )
        self.assertTrue(
            any(
                g.name == "closed_loop_disturbance_rejection" and g.passed
                for g in evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, disturbance_rejection=dr_pass)
            )
        )
        self.assertTrue(
            any(
                g.name == "closed_loop_disturbance_rejection" and not g.passed
                for g in evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, disturbance_rejection=dr_fail)
            )
        )

        # 4. SOUP Flow-Mode control health gate (catches starvation & timeouts).
        soup_starved = (
            StyleResponseRow(
                "Equipped SOUP Starting Profile on Real SOUP Pucks (Shot 1 Cold)",
                1.3, 0.6, 40.0, 2.2, 52.0, -0.70,
                mean_tail_pressure_bar=0.5, mean_flow_gs=1.16, peak_flow_gs=1.9, flow_mode_pct=97.0, timeout_pct=60.0,
            ),
        )
        soup_healthy = (
            StyleResponseRow(
                "Equipped SOUP Starting Profile on Real SOUP Pucks (Shot 1 Cold)",
                2.2, 1.4, 54.0, 3.0, 29.0, -0.18,
                mean_tail_pressure_bar=1.2, mean_flow_gs=2.15, peak_flow_gs=3.2, flow_mode_pct=95.0, timeout_pct=8.0,
            ),
        )
        self.assertTrue(
            any(
                g.name == "soup_flow_control_health" and not g.passed
                for g in evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, coarse_soup_style_responses=soup_starved)
            )
        )
        self.assertTrue(
            any(
                g.name == "soup_flow_control_health" and g.passed
                for g in evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, coarse_soup_style_responses=soup_healthy)
            )
        )

    def test_cross_family_sequence_judge_and_disturbance_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            torch.manual_seed(11)
            wm = VectorizedHydraulicGRUEnsemble(ensemble_size=4, hidden_dim=16, num_layers=1)
            rew_art = _make_dummy_reward_artifact(emb_dim=8)
            m1 = PurePerStepRbRLMLP(step_hidden_dim=8, emb_dim=8, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.0)
            m2 = PurePerStepRbRLMLP(step_hidden_dim=8, emb_dim=8, phi_hidden_dim=12, dropout=0.0).to_artifact(temperature=2.0)
            seq_ens = SequencePreferenceRewardEnsembleArtifact(members=(m1, m2), representative_index=0, default_lcb_beta=0.5)

            obs_d = policy_obs_dim(8, dual_limit=True, history_encoding_mode=HISTORY_ENCODING_DEEPSETS, history_set_out_dim=8)
            actor = RecurrentTanhGaussianActor(
                obs_d,
                rnn_hidden_dim=16,
                mlp_hidden_dim=16,
                skip_bean_context=True,
                dual_limit=True,
                h3_emb_dim=8,
                history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
                history_set_hidden_dim=12,
                history_set_out_dim=8,
            )
            pol_art = actor.to_artifact(
                h3_emb_dim=8,
                safety_config=PolicySafetyConfig.for_actor_owned_yield(),
                world_model_ensemble_size=4,
                training_steps=25,
                history_encoder_type=HISTORY_ENCODER_SEQUENCE_A3,
            )

            episodes = []
            rated_shots = []
            pref_pairs = []
            for u_idx in range(4):
                uid = f"u{u_idx}"
                sids = []
                for s_idx in range(3):
                    ts = 1_700_000_000 + u_idx * 10_000 + s_idx * 600
                    p_set = 2.8 if s_idx == 0 else 9.0
                    raw = _make_gaggimate_v8_export(
                        shot_id=f"u{u_idx}_s{s_idx}",
                        with_scale=True,
                        puck_conductance=0.70 if s_idx == 0 else 0.45,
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
                    sids.append((ep.episode_id, ts))
                    rated_shots.append(RatedPreferenceShot(ep.episode_id, uid, "bean_1", ts, feat22, 1.0))
                for j in range(1, len(sids)):
                    pref_pairs.append(
                        BeanPreferencePair(f"{uid}_p{j}", uid, "bean_1", sids[j][0], sids[j - 1][0], 1, 2.0, sids[j][1], 1.0)
                    )

            seq_rep = audit_sequence_preference_reward(
                seq_ens,
                episodes=episodes,
                rated_shots=rated_shots,
                preference_pairs=pref_pairs,
                device="cpu",
            )
            self.assertGreater(len(seq_rep.archetype_competence), 0)
            seq_md = format_sequence_reward_audit_markdown(seq_rep)
            self.assertIn("Real Visualizer Archetype Calibration & Judge Competence", seq_md)

            ctxs = build_policy_shot_contexts(
                episodes=episodes,
                rated_shots=rated_shots,
                preference_pairs=pref_pairs,
                reward_artifact=rew_art,
                actor_owns_yield=True,
                dual_limit=True,
                history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
                sequence_reward_ensemble=seq_ens,
                use_sequence_history_encoder=True,
                device="cpu",
                seed=11,
            )
            pol_rep = audit_neubay_policy(
                pol_art,
                wm,
                rew_art,
                ctxs,
                rated_shots=rated_shots,
                preference_pairs=pref_pairs,
                episodes=episodes,
                sequence_reward_ensemble=seq_ens,
                eval_episodes=8,
                bag_count=4,
                device="cpu",
                seed=11,
            )
            self.assertIsNotNone(pol_rep.cross_family_judge)
            self.assertIsNotNone(pol_rep.disturbance_rejection)
            self.assertIsNotNone(pol_rep.latent_manifold)
            assert pol_rep.cross_family_judge is not None
            assert pol_rep.disturbance_rejection is not None
            assert pol_rep.latent_manifold is not None
            self.assertEqual(pol_rep.cross_family_judge.judge_name, "H3-v2 (22D Summary GP)")
            self.assertEqual(pol_rep.disturbance_rejection.evaluated_episodes, 4)
            self.assertEqual(pol_rep.latent_manifold.evaluated_episodes, 8)
            self.assertEqual(pol_rep.latent_manifold.steady_mass_violation_pct, 0.0)
            if pol_rep.style_responses:
                self.assertIsNotNone(pol_rep.style_responses[0].mean_flow_gs)
                self.assertIsNotNone(pol_rep.style_responses[0].flow_mode_pct)
                self.assertIsNotNone(pol_rep.style_responses[0].timeout_pct)
            pol_md = format_neubay_policy_audit_markdown(pol_rep)
            self.assertIn("Competence-Gated Cross-Family Judge Audit", pol_md)
            self.assertIn("Mid-Shot Disturbance Rejection Audit", pol_md)
            self.assertIn("4-Signal Latent Manifold & Mass-Conservation Audit", pol_md)
            self.assertIn("Flow-Mode", pol_md)

            # Verify --sequence-reward CLI flag works end-to-end.
            seq_path = tmp_path / "seq_rm.json"
            seq_metrics = PreferenceRewardEvalMetrics(
                total_queries=12,
                unseen_user_count=4,
                overall_accuracy=0.65,
                z12_accuracy=0.70,
                z20_accuracy=0.75,
                high_contrast_accuracy=0.75,
                calibrated_nll=0.60,
                temperature=2.0,
            )
            FileSequencePreferenceRewardStore(seq_path).save_ensemble(seq_ens, seq_metrics)
            hyd_cache = tmp_path / "hyd.npz"
            rat_cache = tmp_path / "rat.npz"
            build_packed_hydraulic_cache(episodes, hyd_cache)
            build_packed_preference_cache(rated_shots, pref_pairs, rat_cache)
            scripts_dir = Path(__file__).parents[1] / "scripts" / "evaluation"
            sys.path.insert(0, str(scripts_dir))
            try:
                import audit_models as cli

                rc = cli.main(
                    [
                        "--hydraulic-cache", str(hyd_cache),
                        "--rated-cache", str(rat_cache),
                        "--sequence-reward", str(seq_path),
                        "--device", "cpu",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(seq_path.with_suffix(".audit.json").is_file())
                seq_json = json.loads(seq_path.with_suffix(".audit.json").read_text(encoding="utf-8"))
                self.assertIn("archetype_competence", seq_json)
            finally:
                sys.path.remove(str(scripts_dir))

    def test_dual_limit_disturbance_and_4signal_latent_manifold_gates_and_invalid_inputs(self) -> None:
        cp_ok = CpuParityAudit(100_000, 5.0, 0.2, "4Hz tick", 1e-6, 0.0)
        ds = DistributionSummary(mean=32.0, p05=20.0, p50=32.0, p95=48.0)
        ds_slew = DistributionSummary(mean=0.2, p05=0.1, p50=0.2, p95=0.3)
        ds_z = DistributionSummary(mean=2.2, p05=1.2, p50=2.2, p95=3.2)
        audit_ok = AntiHackAuditMetrics(ds, ds, ds, ds, ds, ds_slew, ds_z, safety_violations=0)
        m_ok = NeubayPolicyEvalMetrics(64, 8, 4, -0.4, -0.2, 0.2, 0.68, -0.5, 0.05, audit_ok, audit_ok)

        # 1. Dual-Limit disturbance gate accepts Q_cmd-only actuation when primary recovery is non-negative,
        #    and rejects non-recovery or zero actuation on both axes.
        dr_q_only = DisturbanceRejectionReport(
            evaluated_episodes=24,
            perturb_time_s=10.0,
            channeling_delta_log_g=1.0,
            choke_delta_log_g=-1.0,
            baseline=DisturbanceScenarioRow("Base", 8.0, 4.0, 20.0, 1.8, 2.0, 30.0, -0.30),
            channeling_closed_loop=DisturbanceScenarioRow("Chan CL", 8.0, 2.4, 40.0, 2.5, 2.1, 26.0, -0.40),
            channeling_open_loop=DisturbanceScenarioRow("Chan OL", 8.0, 4.0, 20.0, 3.6, 2.4, 21.0, -0.55),
            choke_closed_loop=DisturbanceScenarioRow("Choke CL", 8.0, 4.7, 25.0, 1.0, 1.9, 46.0, -0.44),
            choke_open_loop=DisturbanceScenarioRow("Choke OL", 8.0, 4.0, 20.0, 0.8, 1.7, 54.0, -0.51),
        )
        self.assertAlmostEqual(dr_q_only.channeling_dq_cmd_vs_open_ml_s, -1.6, places=6)
        self.assertAlmostEqual(dr_q_only.choke_dq_cmd_vs_open_ml_s, +0.7, places=6)
        g_q_pass = evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, disturbance_rejection=dr_q_only)
        self.assertTrue(any(g.name == "closed_loop_disturbance_rejection" and g.passed for g in g_q_pass))

        dr_bad_rec = DisturbanceRejectionReport(
            **{
                **dr_q_only.__dict__,
                "channeling_closed_loop": DisturbanceScenarioRow("Chan CL", 8.0, 2.4, 40.0, 2.5, 2.1, 26.0, -0.65),
            }
        )
        g_q_fail = evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, disturbance_rejection=dr_bad_rec)
        self.assertTrue(any(g.name == "closed_loop_disturbance_rejection" and not g.passed for g in g_q_fail))

        # 2. Pure 4-signal manifold verdict classification across all 5 verdicts.
        self.assertEqual(
            classify_latent_manifold_verdict(
                actor_maha_p95_pct=2.0, corr_delta_d_h3=0.10, far_h3_gain=0.10,
                far_wm_std=0.09, near_wm_std=0.09, goodhart_far_pct=0.0, steady_mass_violation_pct=8.5,
            ),
            "MASS_PHYSICS_EXPLOIT",
        )
        self.assertEqual(
            classify_latent_manifold_verdict(
                actor_maha_p95_pct=3.9, corr_delta_d_h3=-0.16, far_h3_gain=-0.04,
                far_wm_std=0.14, near_wm_std=0.095, goodhart_far_pct=20.0, steady_mass_violation_pct=0.0,
            ),
            "IN_MANIFOLD",
        )
        self.assertEqual(
            classify_latent_manifold_verdict(
                actor_maha_p95_pct=22.0, corr_delta_d_h3=0.15, far_h3_gain=0.09,
                far_wm_std=0.11, near_wm_std=0.10, goodhart_far_pct=10.0, steady_mass_violation_pct=0.0,
            ),
            "SUPER_HUMAN_OOD",
        )
        self.assertEqual(
            classify_latent_manifold_verdict(
                actor_maha_p95_pct=12.0, corr_delta_d_h3=-0.35, far_h3_gain=-0.02,
                far_wm_std=0.16, near_wm_std=0.10, goodhart_far_pct=30.0, steady_mass_violation_pct=0.0,
            ),
            "MIXED_OOD",
        )
        self.assertEqual(
            classify_latent_manifold_verdict(
                actor_maha_p95_pct=23.0, corr_delta_d_h3=-0.38, far_h3_gain=-0.14,
                far_wm_std=0.18, near_wm_std=0.10, goodhart_far_pct=55.0, steady_mass_violation_pct=0.0,
            ),
            "REWARD_BLIND_RISK",
        )

        # 3. Release gate latent_manifold_integrity passes IN_MANIFOLD & SUPER_HUMAN_OOD and fails exploits/risks.
        base_lm = LatentManifoldAuditReport(
            evaluated_episodes=256, reference_episodes=1000, train_p95_threshold=6.64,
            actor_maha_mean=5.16, human_maha_mean=4.75, delta_d_mean=0.41,
            actor_maha_p95_pct=3.9, norm_ratio=0.97, auditor_auroc=0.96,
            corr_delta_d_v10=-0.25, corr_delta_d_h3=-0.16, corr_d_rm_std=0.39,
            far_n=10, far_v10_gain=-0.05, near_v10_gain=0.08,
            far_h3_gain=-0.04, near_h3_gain=0.05,
            far_wm_std=0.14, near_wm_std=0.095, far_rm_std=0.38, near_rm_std=0.30,
            genuine_far_pct=30.0, goodhart_far_pct=20.0, steady_mass_violation_pct=0.0,
            ood_verdict="IN_MANIFOLD",
        )
        for verdict_ok in ("IN_MANIFOLD", "SUPER_HUMAN_OOD"):
            lm_v = LatentManifoldAuditReport(**{**base_lm.__dict__, "ood_verdict": verdict_ok})
            gs = evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, latent_manifold=lm_v)
            self.assertTrue(any(g.name == "latent_manifold_integrity" and g.passed for g in gs))
        for verdict_bad, mv in (("MASS_PHYSICS_EXPLOIT", 18.0), ("REWARD_BLIND_RISK", 0.0), ("MIXED_OOD", 0.0)):
            lm_b = LatentManifoldAuditReport(**{**base_lm.__dict__, "ood_verdict": verdict_bad, "steady_mass_violation_pct": mv})
            gs = evaluate_neubay_policy_gates(eval_metrics=m_ok, warm_ablation=None, cpu_parity=cp_ok, latent_manifold=lm_b)
            self.assertTrue(any(g.name == "latent_manifold_integrity" and not g.passed for g in gs))

        # 4. Zero-trust invalid input rejections on LatentManifoldAuditReport.
        for bad_kwargs in (
            {"evaluated_episodes": 0},
            {"far_n": 300},
            {"ood_verdict": "UNKNOWN"},
            {"train_p95_threshold": 0.0},
            {"norm_ratio": -1.0},
            {"actor_maha_p95_pct": 105.0},
            {"auditor_auroc": 1.2},
            {"corr_delta_d_h3": 1.5},
            {"far_wm_std": -0.01},
            {"steady_mass_violation_pct": math.nan},
        ):
            with self.assertRaises(ValueError):
                LatentManifoldAuditReport(**{**base_lm.__dict__, **bad_kwargs})

    def test_domain_model_audit_hexagonal_boundary(self) -> None:
        audit_domain_path = Path(__file__).parents[1] / "src" / "espresso_rl" / "domain" / "model_audit.py"
        tree = ast.parse(audit_domain_path.read_text(encoding="utf-8"))
        forbidden_prefixes = ("torch", "espresso_rl.adapters", "espresso_rl.optimizers", "paho", "sqlite3")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(
                        alias.name.startswith(forbidden_prefixes),
                        f"Forbidden import {alias.name!r} in domain/model_audit.py",
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(
                    node.module.startswith(forbidden_prefixes),
                    f"Forbidden import from {node.module!r} in domain/model_audit.py",
                )

    def test_wm_mode_fidelity_gates_catch_shot200_and_pressure_overshoot(self) -> None:
        cp_ok = CpuParityAudit(
            artifact_bytes=100_000,
            load_ms=5.0,
            inference_ms=25.0,
            inference_unit="100-model rollout",
            max_abs_diff_vs_pytorch=1e-6,
        )
        # 1. Shot-200 Flow-Mode bug (Q ignores tf=1.5 vs 3.5; P stays flat ~6.5 bar) + Pressure-Mode 2.5 bar overshoot (peak=5.9b) MUST FAIL!
        gates_buggy = {
            g.name: g
            for g in evaluate_world_model_gates(
                nan_count=0,
                rollout_pressure_rmse_bar=1.1,
                rollout_ci95_coverage=0.95,
                counterfactual_dp_bar=-2.6,
                cpu_parity=cp_ok,
                low_pressure_command_peak_bar=5.95,
                low_pressure_command_mean_bar=4.05,
                flow_mode_cf_q_1_5_actual_ml_s=2.40,
                flow_mode_cf_q_3_5_actual_ml_s=2.75,
                flow_mode_cf_p_1_5_bar=6.40,
                flow_mode_cf_p_3_5_bar=6.70,
                flow_mode_cf_track_mae_ml_s=0.92,
            )
        }
        self.assertFalse(gates_buggy["pressure_mode_ceiling_tracking"].passed)
        self.assertFalse(gates_buggy["flow_mode_tracking_and_backpressure"].passed)

        # 2. Physically faithful WM (2.5b holds <= 3.1b; Flow Mode tracks 1.5 -> 3.5 mL/s and raises P by +3.0b) MUST PASS!
        gates_clean = {
            g.name: g
            for g in evaluate_world_model_gates(
                nan_count=0,
                rollout_pressure_rmse_bar=1.1,
                rollout_ci95_coverage=0.95,
                counterfactual_dp_bar=-2.6,
                cpu_parity=cp_ok,
                low_pressure_command_peak_bar=3.10,
                low_pressure_command_mean_bar=2.45,
                flow_mode_cf_q_1_5_actual_ml_s=1.55,
                flow_mode_cf_q_3_5_actual_ml_s=3.35,
                flow_mode_cf_p_1_5_bar=2.30,
                flow_mode_cf_p_3_5_bar=6.10,
                flow_mode_cf_track_mae_ml_s=0.22,
            )
        }
        self.assertTrue(gates_clean["pressure_mode_ceiling_tracking"].passed)
        self.assertTrue(gates_clean["flow_mode_tracking_and_backpressure"].passed)

    def test_unified_stackelberg_audit_gates_and_markdown(self) -> None:
        def _mk_report(*, s2c_gain: float, s2c_lg: float, s2c_p: float, safety_v: int = 0, conf_m: int = 0, c9_p: float = 7.2) -> dict:
            return {
                "n_bags_per_journey": 16,
                "horizon": 12,
                "journeys": [
                    "fine_classic_to_soup",
                    "coarse_soup_to_classic9",
                    "fine_classic_to_ristretto",
                    "too_coarse_to_classic9",
                    "profile_locked_soup",
                ],
                "journey_titles": {
                    "fine_classic_to_soup": "1. Fine Classic -> SOUP",
                    "coarse_soup_to_classic9": "7. Coarse SOUP -> Classic 9-Bar",
                    "fine_classic_to_ristretto": "2. Fine Classic -> Ristretto",
                    "too_coarse_to_classic9": "4. Too-Coarse -> Classic 9-Bar",
                    "profile_locked_soup": "5. Profile-Locked SOUP",
                },
                "overall": {
                    "cold_static": {
                        "mean_cum12_utility": -0.93,
                        "mean_cum12_gain_vs_cold": 0.0,
                        "mean_cum12_gain_vs_current": -0.04,
                        "mean_shots_9_12_utility": -0.97,
                        "mean_best12_utility": -0.77,
                        "mean_h3_v2_gain_vs_cold": 0.0,
                        "mean_pct_target_shots_9_12": 7.6,
                        "mean_hw_moves_per_bag": 0.0,
                        "mean_timeout_rate": 7.1,
                        "total_safety_violations": 0,
                        "total_confounded_moves": 0,
                    },
                    "unified_stackelberg": {
                        "mean_cum12_utility": -0.38,
                        "mean_cum12_gain_vs_cold": 0.55,
                        "mean_cum12_gain_vs_current": 0.51,
                        "mean_shots_9_12_utility": -0.17,
                        "mean_best12_utility": 0.14,
                        "mean_h3_v2_gain_vs_cold": 0.056,
                        "mean_pct_target_shots_9_12": 37.5,
                        "mean_hw_moves_per_bag": 2.11,
                        "mean_timeout_rate": 0.6,
                        "total_safety_violations": safety_v,
                        "total_confounded_moves": conf_m,
                    },
                },
                "metrics": [
                    {
                        "journey_id": "fine_classic_to_soup",
                        "controller_id": "unified_stackelberg",
                        "cum12_mean_utility": -0.95,
                        "cum12_gain_vs_cold": 1.05,
                        "shots_9_12_utility": -0.58,
                        "pct_target_shots_9_12": 35.0,
                        "pct_target_any": 50.0,
                        "mean_final_log_g0": 0.10,
                        "mean_final_peak_p": 4.8,
                        "mean_final_ratio": 2.95,
                        "mean_final_flow_frac": 0.40,
                        "mean_hw_moves_per_bag": 1.6,
                        "timeout_rate": 0.0,
                    },
                    {
                        "journey_id": "coarse_soup_to_classic9",
                        "controller_id": "unified_stackelberg",
                        "cum12_mean_utility": -0.72,
                        "cum12_gain_vs_cold": s2c_gain,
                        "shots_9_12_utility": -0.28,
                        "pct_target_shots_9_12": 28.1,
                        "pct_target_any": 43.8,
                        "mean_final_log_g0": s2c_lg,
                        "mean_final_peak_p": s2c_p,
                        "mean_final_ratio": 2.15,
                        "mean_final_flow_frac": 0.13,
                        "mean_hw_moves_per_bag": 3.06,
                        "timeout_rate": 1.6,
                    },
                    {
                        "journey_id": "fine_classic_to_ristretto",
                        "controller_id": "unified_stackelberg",
                        "cum12_mean_utility": -0.23,
                        "cum12_gain_vs_cold": 0.07,
                        "shots_9_12_utility": 0.05,
                        "pct_target_shots_9_12": 52.0,
                        "pct_target_any": 87.5,
                        "mean_final_log_g0": -0.39,
                        "mean_final_peak_p": 7.7,
                        "mean_final_ratio": 1.61,
                        "mean_final_flow_frac": 0.0,
                        "mean_hw_moves_per_bag": 0.62,
                        "timeout_rate": 0.5,
                    },
                    {
                        "journey_id": "too_coarse_to_classic9",
                        "controller_id": "unified_stackelberg",
                        "cum12_mean_utility": -0.20,
                        "cum12_gain_vs_cold": 1.65,
                        "shots_9_12_utility": -0.02,
                        "pct_target_shots_9_12": 18.8,
                        "pct_target_any": 87.5,
                        "mean_final_log_g0": -0.18,
                        "mean_final_peak_p": c9_p,
                        "mean_final_ratio": 2.12,
                        "mean_final_flow_frac": 0.12,
                        "mean_hw_moves_per_bag": 2.62,
                        "timeout_rate": 0.0,
                    },
                    {
                        "journey_id": "profile_locked_soup",
                        "controller_id": "unified_stackelberg",
                        "cum12_mean_utility": 0.31,
                        "cum12_gain_vs_cold": 0.50,
                        "shots_9_12_utility": 0.35,
                        "pct_target_shots_9_12": 100.0,
                        "pct_target_any": 100.0,
                        "mean_final_log_g0": 0.74,
                        "mean_final_peak_p": 2.4,
                        "mean_final_ratio": 3.16,
                        "mean_final_flow_frac": 1.0,
                        "mean_hw_moves_per_bag": 3.19,
                        "timeout_rate": 2.1,
                    },
                ],
            }

        # 1. Healthy 7-journey adaptive report passes all gates and renders clean Markdown!
        rep_ok = _mk_report(s2c_gain=1.12, s2c_lg=-0.33, s2c_p=7.1)
        g_ok = evaluate_unified_stackelberg_gates(rep_ok, control_mode="adaptive")
        self.assertTrue(all(g.passed for g in g_ok), [g for g in g_ok if not g.passed])
        mode_aud = UnifiedStackelbergModeAudit(
            control_mode="adaptive",
            n_bags_per_journey=16,
            horizon=12,
            journeys=tuple(rep_ok["journeys"]),
            overall=rep_ok["overall"],
            metrics=tuple(rep_ok["metrics"]),
            journey_titles=rep_ok["journey_titles"],
            gates=g_ok,
        )
        full_rep = UnifiedStackelbergAuditReport(modes=(mode_aud,), elapsed_s=12.5)
        self.assertTrue(full_rep.all_gates_passed)
        md = format_unified_stackelberg_audit_markdown(full_rep)
        self.assertIn("Unified Stackelberg 7-Journey Zero-History Audit", md)
        self.assertIn("bidirectional_soup_classic_reach", md)

        # 2. One-way broken Coarse SOUP -> Classic regression + safety/confounding violations MUST FAIL!
        rep_bad = _mk_report(s2c_gain=0.04, s2c_lg=+0.67, s2c_p=2.3, safety_v=1, conf_m=2)
        g_bad = {g.name: g for g in evaluate_unified_stackelberg_gates(rep_bad, control_mode="adaptive")}
        self.assertFalse(g_bad["bidirectional_soup_classic_reach"].passed)
        self.assertFalse(g_bad["zero_safety_violations"].passed)
        self.assertFalse(g_bad["zero_confounded_moves"].passed)

        # 3. Flow-Only high-pressure collapse (2.9 bar < 6.0 bar) caught by flow_only_high_pressure_capability!
        rep_flow_lowp = _mk_report(s2c_gain=1.12, s2c_lg=-0.33, s2c_p=7.1, c9_p=2.9)
        g_fl = {g.name: g for g in evaluate_unified_stackelberg_gates(rep_flow_lowp, control_mode="flow_only")}
        self.assertTrue(g_fl["flow_only_soup_reach"].passed)
        self.assertFalse(g_fl["flow_only_high_pressure_capability"].passed)

        # 4. Invalid mode / missing keys rejected cleanly.
        with self.assertRaises(ValueError):
            evaluate_unified_stackelberg_gates(rep_ok, control_mode="bogus_mode")
        with self.assertRaises(ValueError):
            evaluate_unified_stackelberg_gates({}, control_mode="adaptive")


if __name__ == "__main__":
    unittest.main()
