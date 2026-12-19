from __future__ import annotations

import copy
import math
import time
from typing import Sequence

import numpy as np
import torch

from espresso_rl.domain.hydraulic_world_model import (
    HydraulicTrainingEpisode,
    build_episode_tensors,
)
from espresso_rl.domain.model_audit import (
    CANONICAL_SHOT_ARCHETYPES,
    DEFAULT_JUDGE_MIN_COMPETENCE_ACCURACY,
    DEFAULT_JUDGE_MIN_COMPETENCE_PAIRS,
    CpuParityAudit,
    CrossFamilyJudgeReport,
    CrossFamilyRegimeRow,
    DisturbanceRejectionReport,
    DisturbanceScenarioRow,
    JudgeArchetypeCompetence,
    LatentManifoldAuditReport,
    LocalPreferenceOverrideCheck,
    NeubayPolicyAuditReport,
    PreferenceRewardAuditReport,
    RewardTasteSanityReport,
    SequencePreferenceRewardAuditReport,
    SequentialBagRow,
    StyleResponseRow,
    UnifiedStackelbergAuditReport,
    UnifiedStackelbergModeAudit,
    WarmCausalAblation,
    WorldModelAuditReport,
    WorldModelHorizonBucket,
    WorldModelRegimeBucket,
    classify_latent_manifold_verdict,
    classify_reward_features_archetype,
    evaluate_neubay_policy_gates,
    evaluate_preference_reward_gates,
    evaluate_sequence_reward_gates,
    evaluate_unified_stackelberg_gates,
    evaluate_world_model_gates,
)
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODER_SEQUENCE_A3,
    HISTORY_ENCODING_DEEPSETS,
    HISTORY_ENCODING_LEGACY,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
    BeanTasteContext,
    BrewStylePrior,
    NeubayActorArtifact,
    NeubayPolicyEvalMetrics,
    apply_control_mode_override,
    build_bean_taste_context,
    extract_history_pair_tensors,
    history_pair_feature_dim,
    invert_preference_history,
    nominal_yield_for_dose,
    uses_history_set_encoder,
)
from espresso_rl.domain.preference_reward import (
    BeanPreferenceHistory,
    BeanPreferencePair,
    HistoricalPreferenceObservation,
    PreferenceRewardArtifact,
    PreferenceRewardEvalMetrics,
    RatedPreferenceShot,
    RewardShotFeatures,
    extract_reward_features_22d,
)
from espresso_rl.domain.sequence_preference_reward import (
    SequenceHistoricalPreferenceObservation,
    SequencePreferenceHistory,
    SequencePreferenceRewardEnsembleArtifact,
    SequenceShotObservation,
    build_sequence_reward_trajectory,
    build_sequence_reward_trajectory_from_episode,
    extract_shot_physical_summary_8d_from_sequence,
)
from espresso_rl.optimizers.sequence_preference_reward_trainer import (
    GpuSequenceRewardEnsembleScorer,
    PrecomputedSequenceHistory,
    invert_precomputed_sequence_history,
    sequence_reward_model_from_artifact,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    VectorizedHydraulicGRUEnsemble,
    _collate_padded_batch,
    resolve_torch_device,
)
from espresso_rl.optimizers.neubay_actor_critic import (
    NeubayActorCriticTrainer,
    NeubayClosedLoopSimulator,
    NeubayTrainingConfig,
    PolicyShotContext,
    RecurrentTanhGaussianActor,
    compute_human_audit,
)
from espresso_rl.optimizers.preference_reward_trainer import (
    NeuralKernelPreferenceGP,
    PreferenceRewardConfig,
    PreferenceRewardTrainer,
)


def actor_from_artifact(
    artifact: NeubayActorArtifact,
    *,
    device: torch.device,
) -> RecurrentTanhGaussianActor:
    """Reconstruct a PyTorch `RecurrentTanhGaussianActor` from a verified pickle-free artifact."""
    actor = RecurrentTanhGaussianActor(
        obs_dim=artifact.obs_dim,
        rnn_hidden_dim=artifact.rnn_hidden_dim,
        mlp_hidden_dim=artifact.mlp_hidden_dim,
        skip_bean_context=artifact.skip_bean_context,
        dual_limit=artifact.dual_limit,
        h3_emb_dim=artifact.h3_emb_dim,
        history_encoding_mode=artifact.history_encoding_mode,
        history_set_hidden_dim=artifact.history_set_hidden_dim,
        history_set_out_dim=artifact.history_set_out_dim,
    ).to(device)
    with torch.no_grad():
        actor.encoder.enc_in.weight.copy_(torch.from_numpy(artifact.weights["enc_in_w"]).to(device))
        actor.encoder.enc_in.bias.copy_(torch.from_numpy(artifact.weights["enc_in_b"]).to(device))
        actor.encoder.enc_ln.weight.copy_(torch.from_numpy(artifact.weights["enc_ln_w"]).to(device))
        actor.encoder.enc_ln.bias.copy_(torch.from_numpy(artifact.weights["enc_ln_b"]).to(device))
        actor.encoder.gru_ih.weight.copy_(torch.from_numpy(artifact.weights["gru_w_ih"]).to(device))
        actor.encoder.gru_ih.bias.copy_(torch.from_numpy(artifact.weights["gru_b_ih"]).to(device))
        actor.encoder.gru_hh.weight.copy_(torch.from_numpy(artifact.weights["gru_w_hh"]).to(device))
        actor.encoder.gru_hh.bias.copy_(torch.from_numpy(artifact.weights["gru_b_hh"]).to(device))
        actor.fc1.weight.copy_(torch.from_numpy(artifact.weights["fc1_w"]).to(device))
        actor.fc1.bias.copy_(torch.from_numpy(artifact.weights["fc1_b"]).to(device))
        actor.ln1.weight.copy_(torch.from_numpy(artifact.weights["ln1_w"]).to(device))
        actor.ln1.bias.copy_(torch.from_numpy(artifact.weights["ln1_b"]).to(device))
        actor.fc2.weight.copy_(torch.from_numpy(artifact.weights["fc2_w"]).to(device))
        actor.fc2.bias.copy_(torch.from_numpy(artifact.weights["fc2_b"]).to(device))
        actor.ln2.weight.copy_(torch.from_numpy(artifact.weights["ln2_w"]).to(device))
        actor.ln2.bias.copy_(torch.from_numpy(artifact.weights["ln2_b"]).to(device))
        actor.mu_head.weight.copy_(torch.from_numpy(artifact.weights["mu_w"]).to(device))
        actor.mu_head.bias.copy_(torch.from_numpy(artifact.weights["mu_b"]).to(device))
        if actor.history_encoder is not None:
            actor.history_encoder.fc1.weight.copy_(torch.from_numpy(artifact.weights["hist_fc1_w"]).to(device))
            actor.history_encoder.fc1.bias.copy_(torch.from_numpy(artifact.weights["hist_fc1_b"]).to(device))
            actor.history_encoder.ln1.weight.copy_(torch.from_numpy(artifact.weights["hist_ln1_w"]).to(device))
            actor.history_encoder.ln1.bias.copy_(torch.from_numpy(artifact.weights["hist_ln1_b"]).to(device))
            actor.history_encoder.val_head.weight.copy_(torch.from_numpy(artifact.weights["hist_val_w"]).to(device))
            actor.history_encoder.val_head.bias.copy_(torch.from_numpy(artifact.weights["hist_val_b"]).to(device))
            actor.history_encoder.attn_head.weight.copy_(torch.from_numpy(artifact.weights["hist_attn_w"]).to(device))
            actor.history_encoder.attn_head.bias.copy_(torch.from_numpy(artifact.weights["hist_attn_b"]).to(device))
            actor.history_encoder.pool_fc.weight.copy_(torch.from_numpy(artifact.weights["hist_pool_w"]).to(device))
            actor.history_encoder.pool_fc.bias.copy_(torch.from_numpy(artifact.weights["hist_pool_b"]).to(device))
            actor.history_encoder.pool_ln.weight.copy_(torch.from_numpy(artifact.weights["hist_pool_ln_w"]).to(device))
            actor.history_encoder.pool_ln.bias.copy_(torch.from_numpy(artifact.weights["hist_pool_ln_b"]).to(device))
    actor.eval()
    return actor


@torch.no_grad()
def audit_world_model(
    world_model: VectorizedHydraulicGRUEnsemble,
    eval_episodes: Sequence[HydraulicTrainingEpisode],
    *,
    artifact_bytes: int = 0,
    load_ms: float = 0.0,
    prefix_steps: int = 12,
    max_eval_episodes: int = 512,
    regime_max_episodes_per_bucket: int = 128,
    batch_size: int = 64,
    device: str = "auto",
) -> WorldModelAuditReport:
    """Run full production audit on a K-member NEUBAY Hydraulic World Model."""
    if not eval_episodes:
        raise ValueError("eval_episodes must be non-empty")

    dev = resolve_torch_device(device)
    wm = world_model.to(dev).eval()
    sub = list(eval_episodes)
    if len(sub) > max_eval_episodes:
        idxs = np.linspace(0, len(sub) - 1, num=max_eval_episodes, dtype=np.int64)
        sub = [sub[int(i)] for i in idxs]

    tensors = [build_episode_tensors(ep) for ep in sub]
    cal_scale = float(wm.cal_rollout_p_scale.item()) if hasattr(wm, "cal_rollout_p_scale") else 1.0

    # Accumulators for global, steady-state regime, horizon ladder, and counterfactual checks.
    all_p_err2: list[np.ndarray] = []
    all_p_cov: list[np.ndarray] = []
    all_w_abs: list[np.ndarray] = []
    pm_steady_abs: list[np.ndarray] = []
    pm_steady_ci: list[np.ndarray] = []
    fm_steady_abs: list[np.ndarray] = []
    fm_steady_ci: list[np.ndarray] = []

    horizon_windows = [
        ("0 to 5 s after prefix", 0, 20),
        ("5 to 10 s after prefix", 20, 40),
        ("10 to 15 s after prefix", 40, 60),
        ("15 s to end of shot", 60, 10_000),
    ]
    hz_abs: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _, _ in horizon_windows}
    hz_err2: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _, _ in horizon_windows}
    hz_ci: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _, _ in horizon_windows}
    hz_cov: dict[str, list[np.ndarray]] = {lbl: [] for lbl, _, _ in horizon_windows}

    cf_dp_vals: list[float] = []
    cf_dq_vals: list[float] = []
    nan_count = 0

    for start in range(0, len(tensors), batch_size):
        chunk = tensors[start : start + batch_size]
        x, y, scale_m, valid_m, _lens, _tw, _ty, _to, g0 = _collate_padded_batch(chunk, max_steps=240, device=dev)
        roll = wm.rollout_autoregressive(
            x, dt_s=0.25, prefix_steps=prefix_steps, mask_scale_inputs=True, puck_log_g0=g0
        )

        p_mean = roll.pressure_bar.mean(dim=0)  # (B, T)
        p_epi_var = roll.pressure_bar.var(dim=0, unbiased=False)
        p_ale_var = (roll.aleatoric_pressure_std_bar ** 2).mean(dim=0)
        p_ci95 = 1.96 * torch.sqrt(torch.clamp(p_epi_var + p_ale_var, min=1e-6)) * cal_scale
        w_mean = roll.integrated_weight_g.mean(dim=0)

        if not bool(torch.isfinite(p_mean).all().item()) or not bool(torch.isfinite(w_mean).all().item()):
            nan_count += 1

        t_len = x.shape[1]
        tail_mask = torch.zeros((1, t_len), device=dev, dtype=torch.bool)
        if prefix_steps < t_len:
            tail_mask[:, prefix_steps:] = True
        active_tail = (valid_m > 0.5) & tail_mask

        p_true = y[..., 0]
        w_true = y[..., 3]
        p_abs = torch.abs(p_mean - p_true)
        p_cov_b = (p_abs <= p_ci95).float()

        if bool(active_tail.any().item()):
            all_p_err2.append(((p_mean - p_true)[active_tail] ** 2).cpu().numpy())
            all_p_cov.append(p_cov_b[active_tail].cpu().numpy())

        w_tail = active_tail & (scale_m > 0.5)
        if bool(w_tail.any().item()):
            all_w_abs.append(torch.abs(w_mean - w_true)[w_tail].cpu().numpy())

        # Steady-state (t >= 40 ticks = 10s) stratified by Pressure Mode (x[...,7]>0.5) vs Flow Mode (x[...,8]>0.5).
        steady_t = torch.arange(t_len, device=dev).unsqueeze(0) >= max(prefix_steps, 40)
        pm_mask = active_tail & steady_t & (x[..., 7] > 0.5) & (x[..., 6] > 0.5)
        fm_mask = active_tail & steady_t & (x[..., 8] > 0.5) & (x[..., 6] > 0.5)
        if bool(pm_mask.any().item()):
            pm_steady_abs.append(p_abs[pm_mask].cpu().numpy())
            pm_steady_ci.append(p_ci95[pm_mask].cpu().numpy())
        if bool(fm_mask.any().item()):
            fm_steady_abs.append(p_abs[fm_mask].cpu().numpy())
            fm_steady_ci.append(p_ci95[fm_mask].cpu().numpy())

        # Pressure-mode horizon ladder from prefix_steps onward.
        rel_t = torch.arange(t_len, device=dev).unsqueeze(0) - prefix_steps
        pm_all = active_tail & (x[..., 7] > 0.5) & (x[..., 6] > 0.5)
        for lbl, lo_s, hi_s in horizon_windows:
            hm = pm_all & (rel_t >= lo_s) & (rel_t < hi_s)
            if bool(hm.any().item()):
                hz_abs[lbl].append(p_abs[hm].cpu().numpy())
                hz_err2[lbl].append(((p_mean - p_true)[hm] ** 2).cpu().numpy())
                hz_ci[lbl].append(p_ci95[hm].cpu().numpy())
                hz_cov[lbl].append(p_cov_b[hm].cpu().numpy())

        # Counterfactual -3.0 bar pressure drop on pressure-mode steps (first batch only for speed).
        if start == 0 and bool(pm_all.any().item()):
            x_cf = x.clone()
            x_cf[:, prefix_steps:, 1] = torch.clamp(x_cf[:, prefix_steps:, 1] - 0.3, min=0.0)
            roll_cf = wm.rollout_autoregressive(
                x_cf, dt_s=0.25, prefix_steps=prefix_steps, mask_scale_inputs=True, puck_log_g0=g0
            )
            dp = (roll_cf.pressure_bar.mean(dim=0) - p_mean)[pm_all]
            dq = (roll_cf.beverage_flow_g_s.mean(dim=0) - roll.beverage_flow_g_s.mean(dim=0))[pm_all]
            cf_dp_vals.append(float(dp.mean().item()))
            cf_dq_vals.append(float(dq.mean().item()))

    roll_p_rmse = float(math.sqrt(float(np.mean(np.concatenate(all_p_err2))))) if all_p_err2 else 0.0
    roll_p_cov = float(np.mean(np.concatenate(all_p_cov))) if all_p_cov else 0.0
    roll_w_mae = float(np.mean(np.concatenate(all_w_abs))) if all_w_abs else None

    pm_mae = float(np.mean(np.concatenate(pm_steady_abs))) if pm_steady_abs else None
    pm_ci = float(np.median(np.concatenate(pm_steady_ci))) if pm_steady_ci else None
    fm_mae = float(np.mean(np.concatenate(fm_steady_abs))) if fm_steady_abs else None
    fm_ci = float(np.median(np.concatenate(fm_steady_ci))) if fm_steady_ci else None
    cf_dp = float(np.mean(cf_dp_vals)) if cf_dp_vals else None
    cf_dq = float(np.mean(cf_dq_vals)) if cf_dq_vals else None

    ladder: list[WorldModelHorizonBucket] = []
    for lbl, _, _ in horizon_windows:
        if hz_abs[lbl]:
            a_arr = np.concatenate(hz_abs[lbl])
            e2_arr = np.concatenate(hz_err2[lbl])
            c_arr = np.concatenate(hz_ci[lbl])
            v_arr = np.concatenate(hz_cov[lbl])
            ladder.append(
                WorldModelHorizonBucket(
                    label=lbl,
                    step_count=int(a_arr.size),
                    pressure_mae_bar=float(np.mean(a_arr)),
                    pressure_rmse_bar=float(math.sqrt(float(np.mean(e2_arr)))),
                    median_ci95_half_bar=float(np.median(c_arr)),
                    ci95_coverage=float(np.mean(v_arr)),
                )
            )

    # Shot Style & Pressure Regime Stratification across ALL provided unseen episodes.
    # Separates intentional low-pressure SOUP shots (Flow-Mode or target <= 4.0 bar) from
    # high-target coarse-puck gushing failures (target > 4.0 bar that failed to build pressure).
    regime_buckets: list[tuple[str, list[HydraulicTrainingEpisode]]] = [
        ("Intentional SOUP Pressure-Mode (target <= 4.0 bar)", []),
        ("SOUP Flow-Mode (<= 3.5 bar)", []),
        ("Coarse-Puck Gushing Failures (target > 4.0 bar, peak <= 3.5 bar)", []),
        ("Low-Pressure (3.5 to 5.5 bar)", []),
        ("Mid-Pressure (5.5 to 7.5 bar)", []),
        ("Classic High-Pressure (> 7.5 bar)", []),
    ]
    for ep in eval_episodes:
        pk = float(np.max(ep.sequence.pressure_bar))
        if pk <= 3.5:
            flow_frac = float(np.mean(ep.sequence.pump_target_mode == 2))
            ptgt_max = float(np.max(ep.sequence.pressure_target_bar))
            if flow_frac >= 0.5:
                regime_buckets[1][1].append(ep)
            elif ptgt_max <= 4.0:
                regime_buckets[0][1].append(ep)
            else:
                regime_buckets[2][1].append(ep)
        elif pk <= 5.5:
            regime_buckets[3][1].append(ep)
        elif pk <= 7.5:
            regime_buckets[4][1].append(ep)
        else:
            regime_buckets[5][1].append(ep)

    regime_rows: list[WorldModelRegimeBucket] = []
    for r_name, r_eps in regime_buckets:
        if not r_eps:
            continue
        r_sub = r_eps
        if len(r_sub) > regime_max_episodes_per_bucket:
            r_idxs = np.linspace(0, len(r_sub) - 1, num=regime_max_episodes_per_bucket, dtype=np.int64)
            r_sub = [r_sub[int(i)] for i in r_idxs]
        r_tensors = [build_episode_tensors(ep) for ep in r_sub]
        rp_abs, rp_bias, rp_err2, rp_cov = [], [], [], []
        rq_abs, rq_bias, rw_abs, rw_bias = [], [], [], []
        for start in range(0, len(r_tensors), batch_size):
            chunk = r_tensors[start : start + batch_size]
            x_r, y_r, sm_r, vm_r, _lr, _twr, _tyr, _tor, g0_r = _collate_padded_batch(chunk, max_steps=240, device=dev)
            roll_r = wm.rollout_autoregressive(
                x_r, dt_s=0.25, prefix_steps=prefix_steps, mask_scale_inputs=True, puck_log_g0=g0_r
            )
            pm_r = roll_r.pressure_bar.mean(dim=0)
            pe_r = roll_r.pressure_bar.var(dim=0, unbiased=False)
            pa_r = (roll_r.aleatoric_pressure_std_bar ** 2).mean(dim=0)
            ci_r = 1.96 * torch.sqrt(torch.clamp(pe_r + pa_r, min=1e-6)) * cal_scale
            qm_r = roll_r.beverage_flow_g_s.mean(dim=0)
            wm_r = roll_r.integrated_weight_g.mean(dim=0)

            tl_r = x_r.shape[1]
            tail_r = torch.zeros((1, tl_r), device=dev, dtype=torch.bool)
            if prefix_steps < tl_r:
                tail_r[:, prefix_steps:] = True
            act_r = (vm_r > 0.5) & tail_r
            if bool(act_r.any().item()):
                dp_r = (pm_r - y_r[..., 0])[act_r]
                rp_abs.append(dp_r.abs().cpu().numpy())
                rp_bias.append(dp_r.cpu().numpy())
                rp_err2.append((dp_r ** 2).cpu().numpy())
                rp_cov.append((dp_r.abs() <= ci_r[act_r]).float().cpu().numpy())
            w_act_r = act_r & (sm_r > 0.5)
            if bool(w_act_r.any().item()):
                dq_r = (qm_r - y_r[..., 2])[w_act_r]
                dw_r = (wm_r - y_r[..., 3])[w_act_r]
                rq_abs.append(dq_r.abs().cpu().numpy())
                rq_bias.append(dq_r.cpu().numpy())
                rw_abs.append(dw_r.abs().cpu().numpy())
                rw_bias.append(dw_r.cpu().numpy())
        if rp_abs:
            regime_rows.append(
                WorldModelRegimeBucket(
                    regime_name=r_name,
                    episode_count=len(r_eps),
                    evaluated_episodes=len(r_sub),
                    pressure_mae_bar=float(np.mean(np.concatenate(rp_abs))),
                    pressure_bias_bar=float(np.mean(np.concatenate(rp_bias))),
                    pressure_rmse_bar=float(math.sqrt(float(np.mean(np.concatenate(rp_err2))))),
                    ci95_coverage=float(np.mean(np.concatenate(rp_cov))),
                    flow_mae_gs=float(np.mean(np.concatenate(rq_abs))) if rq_abs else None,
                    flow_bias_gs=float(np.mean(np.concatenate(rq_bias))) if rq_bias else None,
                    weight_mae_g=float(np.mean(np.concatenate(rw_abs))) if rw_abs else None,
                    weight_bias_g=float(np.mean(np.concatenate(rw_bias))) if rw_bias else None,
                )
            )

    # Constant 2.5 bar Pressure-Mode command tracking, 3/6/9 bar Darcy sweep, and Flow-Mode 1.5/3.5 mL/s sweep.
    low_cmd_peak: float | None = None
    low_cmd_mean: float | None = None
    cf_flow_3bar: float | None = None
    cf_flow_6bar: float | None = None
    cf_flow_9bar: float | None = None
    fm_cf_q_1_5: float | None = None
    fm_cf_q_3_5: float | None = None
    fm_cf_p_1_5: float | None = None
    fm_cf_p_3_5: float | None = None
    fm_cf_track_mae: float | None = None
    probe_tensors = tensors[: min(64, len(tensors))]
    if probe_tensors:
        x_lp, _y_lp, _sm_lp, vm_lp, _l_lp, _tw_lp, _ty_lp, _to_lp, g0_lp = _collate_padded_batch(
            probe_tensors, max_steps=160, device=dev
        )
        x_base_pm = x_lp.clone()
        x_base_pm[..., 3] = 0.0    # unconstrained pump flow ceiling in pure Pressure Mode
        x_base_pm[..., 6] = 1.0    # valve open
        x_base_pm[..., 7] = 1.0    # pressure mode
        x_base_pm[..., 8] = 0.0    # not flow mode

        x_25 = x_base_pm.clone()
        x_25[..., 1] = 0.25        # 2.5 bar target pressure
        roll_lp = wm.rollout_autoregressive(
            x_25, dt_s=0.25, prefix_steps=0, mask_scale_inputs=True, puck_log_g0=g0_lp
        )
        p_lp = roll_lp.pressure_bar.mean(dim=0)  # (B, T)
        active_lp = vm_lp > 0.5
        if bool(active_lp.any().item()):
            peaks_lp = torch.where(active_lp, p_lp, torch.full_like(p_lp, -1e9)).max(dim=1).values
            low_cmd_peak = float(peaks_lp.mean().item())
            low_cmd_mean = float(p_lp[active_lp].mean().item())

        # Fixed-puck counterfactual Darcy flow monotonicity sweep at 3 / 6 / 9 bar.
        t_sw = x_base_pm.shape[1]
        steady_sw = (vm_lp > 0.5) & (torch.arange(t_sw, device=dev).unsqueeze(0) >= min(24, max(0, t_sw - 4)))
        if bool(steady_sw.any().item()):
            sweep_flows: list[float] = []
            for p_bar in (3.0, 6.0, 9.0):
                x_sw = x_base_pm.clone()
                x_sw[..., 1] = float(p_bar) / 10.0
                roll_sw = wm.rollout_autoregressive(
                    x_sw, dt_s=0.25, prefix_steps=0, mask_scale_inputs=True, puck_log_g0=g0_lp
                )
                qb_sw = roll_sw.beverage_flow_g_s.mean(dim=0)
                sweep_flows.append(float(qb_sw[steady_sw].mean().item()))
            cf_flow_3bar, cf_flow_6bar, cf_flow_9bar = sweep_flows

            # Fixed-puck Flow-Mode counterfactual sweep at 1.5 vs 3.5 mL/s (open 10.5 bar pressure ceiling):
            # verifies pump flow actually tracks Q_cmd AND higher flow develops higher Darcy backpressure!
            x_base_fm = x_lp.clone()
            x_base_fm[..., 1] = 1.05   # open 10.5 bar pressure safety ceiling
            x_base_fm[..., 6] = 1.0    # valve open
            x_base_fm[..., 7] = 0.0    # not pressure mode
            x_base_fm[..., 8] = 1.0    # flow mode
            fm_q_means: list[float] = []
            fm_p_means: list[float] = []
            fm_err_terms: list[float] = []
            for q_cmd in (1.5, 3.5):
                x_fm = x_base_fm.clone()
                x_fm[..., 3] = float(q_cmd) / 6.0
                roll_fm = wm.rollout_autoregressive(
                    x_fm, dt_s=0.25, prefix_steps=0, mask_scale_inputs=True, puck_log_g0=g0_lp
                )
                qp_fm = roll_fm.pump_flow_ml_s.mean(dim=0)
                p_fm = roll_fm.pressure_bar.mean(dim=0)
                fm_q_means.append(float(qp_fm[steady_sw].mean().item()))
                fm_p_means.append(float(p_fm[steady_sw].mean().item()))
                unclamped = steady_sw & (p_fm < 9.5)
                track_mask = unclamped if bool(unclamped.any().item()) else steady_sw
                fm_err_terms.append(float(torch.abs(qp_fm[track_mask] - float(q_cmd)).mean().item()))
            fm_cf_q_1_5, fm_cf_q_3_5 = fm_q_means
            fm_cf_p_1_5, fm_cf_p_3_5 = fm_p_means
            fm_cf_track_mae = float(np.mean(fm_err_terms))

    # Measure CPU NAS rollout latency (median of 3 warm runs across all K members on CPU).
    wm_cpu = copy.deepcopy(wm).to(torch.device("cpu")).eval()
    x1, _y1, _sm1, _vm1, _l1, _tw1, _ty1, _to1, g0_1 = _collate_padded_batch(
        [tensors[0]], max_steps=140, device=torch.device("cpu")
    )
    _ = wm_cpu.rollout_autoregressive(
        x1, dt_s=0.25, prefix_steps=min(prefix_steps, x1.shape[1]), mask_scale_inputs=True, puck_log_g0=g0_1
    )
    cpu_times_ms: list[float] = []
    roll_cpu = None
    for _ in range(3):
        t_cpu0 = time.perf_counter()
        roll_cpu = wm_cpu.rollout_autoregressive(
            x1, dt_s=0.25, prefix_steps=min(prefix_steps, x1.shape[1]), mask_scale_inputs=True, puck_log_g0=g0_1
        )
        cpu_times_ms.append((time.perf_counter() - t_cpu0) * 1000.0)
    assert roll_cpu is not None
    cpu_roll_ms = float(np.median(cpu_times_ms))
    roll_dev_1 = wm.rollout_autoregressive(
        x1.to(dev), dt_s=0.25, prefix_steps=min(prefix_steps, x1.shape[1]), mask_scale_inputs=True, puck_log_g0=g0_1.to(dev)
    )
    parity_diff = float(torch.max(torch.abs(roll_cpu.pressure_bar - roll_dev_1.pressure_bar.cpu())).item())
    cpu_parity = CpuParityAudit(
        artifact_bytes=artifact_bytes,
        load_ms=load_ms,
        inference_ms=cpu_roll_ms,
        inference_unit=f"{wm.ensemble_size}-model x {x1.shape[1]}-step CPU rollout",
        max_abs_diff_vs_pytorch=parity_diff,
    )
    gates = evaluate_world_model_gates(
        nan_count=nan_count,
        rollout_pressure_rmse_bar=roll_p_rmse,
        rollout_ci95_coverage=roll_p_cov,
        counterfactual_dp_bar=cf_dp,
        cpu_parity=cpu_parity,
        regime_breakdown=regime_rows,
        counterfactual_dq_bev_gs=cf_dq,
        cf_flow_3bar_gs=cf_flow_3bar,
        cf_flow_6bar_gs=cf_flow_6bar,
        cf_flow_9bar_gs=cf_flow_9bar,
        low_pressure_command_peak_bar=low_cmd_peak,
        low_pressure_command_mean_bar=low_cmd_mean,
        flow_mode_cf_q_1_5_actual_ml_s=fm_cf_q_1_5,
        flow_mode_cf_q_3_5_actual_ml_s=fm_cf_q_3_5,
        flow_mode_cf_p_1_5_bar=fm_cf_p_1_5,
        flow_mode_cf_p_3_5_bar=fm_cf_p_3_5,
        flow_mode_cf_track_mae_ml_s=fm_cf_track_mae,
    )
    return WorldModelAuditReport(
        ensemble_size=wm.ensemble_size,
        evaluated_episodes=len(sub),
        pressure_mode_steady_mae_bar=pm_mae,
        pressure_mode_steady_ci95_bar=pm_ci,
        flow_mode_steady_mae_bar=fm_mae,
        flow_mode_steady_ci95_bar=fm_ci,
        rollout_pressure_rmse_bar=roll_p_rmse,
        rollout_weight_mae_g=roll_w_mae,
        rollout_ci95_coverage=roll_p_cov,
        counterfactual_dp_bar=cf_dp,
        counterfactual_dq_bev_gs=cf_dq,
        nan_count=nan_count,
        horizon_ladder=tuple(ladder),
        regime_breakdown=tuple(regime_rows),
        low_pressure_command_peak_bar=low_cmd_peak,
        low_pressure_command_mean_bar=low_cmd_mean,
        cf_flow_3bar_gs=cf_flow_3bar,
        cf_flow_6bar_gs=cf_flow_6bar,
        cf_flow_9bar_gs=cf_flow_9bar,
        flow_mode_cf_q_1_5_actual_ml_s=fm_cf_q_1_5,
        flow_mode_cf_q_3_5_actual_ml_s=fm_cf_q_3_5,
        flow_mode_cf_p_1_5_bar=fm_cf_p_1_5,
        flow_mode_cf_p_3_5_bar=fm_cf_p_3_5,
        flow_mode_cf_track_mae_ml_s=fm_cf_track_mae,
        cpu_parity=cpu_parity,
        gates=gates,
    )


def _within_pair_accuracy_stats(
    apairs: Sequence[BeanPreferencePair],
    score_fn,
    *,
    user_cap_pairs: float = 25.0,
) -> tuple[float | None, float | None, float | None]:
    """Return `(raw_acc, user_capped_acc, high_contrast_z15_acc)` for within-archetype pairs."""
    n_pairs = len(apairs)
    if n_pairs == 0:
        return None, None, None
    u_counts: dict[str, int] = {}
    for p in apairs:
        u_counts[p.user_id] = u_counts.get(p.user_id, 0) + 1
    raw_ok = 0
    w_ok = 0.0
    w_tot = 0.0
    hc_ok = 0
    hc_n = 0
    for p in apairs:
        sn = float(score_fn(p.new_shot_id))
        sa = float(score_fn(p.anchor_shot_id))
        hit = (p.label == 1 and sn > sa) or (p.label == -1 and sa > sn)
        if hit:
            raw_ok += 1
        wt = min(1.0, float(user_cap_pairs) / float(max(1, u_counts[p.user_id])))
        w_tot += wt
        if hit:
            w_ok += wt
        if float(p.z_margin) >= 1.5:
            hc_n += 1
            if hit:
                hc_ok += 1
    raw_acc = float(raw_ok) / float(n_pairs)
    cap_acc = float(w_ok) / float(max(w_tot, 1e-9))
    hc_acc = (float(hc_ok) / float(hc_n)) if hc_n >= 10 else None
    return raw_acc, cap_acc, hc_acc


def _compute_h3_archetype_competence(
    reward_artifact: PreferenceRewardArtifact,
    rated_shots: Sequence[RatedPreferenceShot],
    preference_pairs: Sequence[BeanPreferencePair] | None = None,
    *,
    min_acc: float = DEFAULT_JUDGE_MIN_COMPETENCE_ACCURACY,
    min_pairs: int = DEFAULT_JUDGE_MIN_COMPETENCE_PAIRS,
    max_cold_shots_per_archetype: int = 600,
) -> tuple[JudgeArchetypeCompetence, ...]:
    """Calibrate cold H3-v2 scoring and within-archetype pairwise accuracy across canonical espresso regimes."""
    if not rated_shots:
        return ()
    shot_by_id: dict[str, RatedPreferenceShot] = {}
    arch_by_id: dict[str, str] = {}
    buckets: dict[str, list[RatedPreferenceShot]] = {a: [] for a in CANONICAL_SHOT_ARCHETYPES}
    for s in rated_shots:
        shot_by_id[s.shot_id] = s
        arch = classify_reward_features_archetype(s.features)
        arch_by_id[s.shot_id] = arch
        buckets[arch].append(s)

    pairs_by_arch: dict[str, list[BeanPreferencePair]] = {a: [] for a in CANONICAL_SHOT_ARCHETYPES}
    if preference_pairs:
        for p in preference_pairs:
            if p.label not in (-1, 1):
                continue
            a_new = arch_by_id.get(p.new_shot_id)
            a_anc = arch_by_id.get(p.anchor_shot_id)
            if a_new is not None and a_new == a_anc:
                pairs_by_arch[a_new].append(p)

    score_cache: dict[str, float] = {}

    def _score_id(sid: str) -> float:
        val = score_cache.get(sid)
        if val is None:
            val = float(reward_artifact.score(shot_by_id[sid].features, None))
            score_cache[sid] = val
        return val

    rows: list[JudgeArchetypeCompetence] = []
    for arch in CANONICAL_SHOT_ARCHETYPES:
        shots = buckets[arch]
        if not shots:
            continue
        if len(shots) > max_cold_shots_per_archetype:
            idxs = np.linspace(0, len(shots) - 1, num=max_cold_shots_per_archetype, dtype=np.int64)
            sample_shots = [shots[int(i)] for i in idxs]
        else:
            sample_shots = shots
        cold_vals = np.asarray([_score_id(s.shot_id) for s in sample_shots], dtype=np.float64)
        cold_mu = float(np.mean(cold_vals))

        apairs = pairs_by_arch[arch]
        n_pairs = len(apairs)
        acc, cap_acc, hc_acc = _within_pair_accuracy_stats(apairs, _score_id)
        eff_acc = cap_acc if cap_acc is not None else acc
        is_comp = bool(n_pairs >= int(min_pairs) and eff_acc is not None and eff_acc >= float(min_acc))
        rows.append(
            JudgeArchetypeCompetence(
                archetype=arch,
                shot_count=len(shots),
                cold_score_mean=cold_mu,
                cold_score_std=None,
                cold_score_lcb=cold_mu,
                within_pair_count=n_pairs,
                within_pair_accuracy=acc,
                is_competent=is_comp,
                user_capped_within_accuracy=cap_acc,
                high_contrast_within_accuracy=hc_acc,
            )
        )
    return tuple(rows)


@torch.no_grad()
def _compute_sequence_archetype_competence(
    ensemble: SequencePreferenceRewardEnsembleArtifact,
    episodes: Sequence[HydraulicTrainingEpisode],
    rated_shots: Sequence[RatedPreferenceShot],
    preference_pairs: Sequence[BeanPreferencePair] | None = None,
    *,
    lcb_beta: float | None = None,
    device: str = "auto",
    min_acc: float = DEFAULT_JUDGE_MIN_COMPETENCE_ACCURACY,
    min_pairs: int = DEFAULT_JUDGE_MIN_COMPETENCE_PAIRS,
    max_cold_shots_per_archetype: int = 600,
) -> tuple[JudgeArchetypeCompetence, ...]:
    """Calibrate cold Sequence RbRL (A3) ensemble scores & within-archetype pairwise accuracy."""
    if not episodes or not rated_shots:
        return ()
    ep_by_id = {ep.episode_id: ep for ep in episodes if ep.step_count >= 16}
    shot_by_id: dict[str, RatedPreferenceShot] = {}
    arch_by_id: dict[str, str] = {}
    buckets: dict[str, list[RatedPreferenceShot]] = {a: [] for a in CANONICAL_SHOT_ARCHETYPES}
    for s in rated_shots:
        if s.shot_id not in ep_by_id:
            continue
        shot_by_id[s.shot_id] = s
        arch = classify_reward_features_archetype(s.features)
        arch_by_id[s.shot_id] = arch
        buckets[arch].append(s)

    if not shot_by_id:
        return ()

    pairs_by_arch: dict[str, list[BeanPreferencePair]] = {a: [] for a in CANONICAL_SHOT_ARCHETYPES}
    needed_ids: set[str] = set()
    sampled_by_arch: dict[str, list[str]] = {}
    for arch in CANONICAL_SHOT_ARCHETYPES:
        shots = buckets[arch]
        if not shots:
            continue
        if len(shots) > max_cold_shots_per_archetype:
            idxs = np.linspace(0, len(shots) - 1, num=max_cold_shots_per_archetype, dtype=np.int64)
            s_ids = [shots[int(i)].shot_id for i in idxs]
        else:
            s_ids = [s.shot_id for s in shots]
        sampled_by_arch[arch] = s_ids
        needed_ids.update(s_ids)

    if preference_pairs:
        for p in preference_pairs:
            if p.label not in (-1, 1):
                continue
            a_new = arch_by_id.get(p.new_shot_id)
            a_anc = arch_by_id.get(p.anchor_shot_id)
            if a_new is not None and a_new == a_anc:
                pairs_by_arch[a_new].append(p)
                needed_ids.add(p.new_shot_id)
                needed_ids.add(p.anchor_shot_id)

    ordered_ids = sorted(needed_ids)
    fv = ensemble.feature_version
    obs_list = [
        build_sequence_reward_trajectory_from_episode(
            ep_by_id[sid],
            roast_level_code=float(shot_by_id[sid].features.values[-1]),
            feature_version=fv,
        )
        for sid in ordered_ids
    ]
    dev = resolve_torch_device(device)
    scorer = GpuSequenceRewardEnsembleScorer(ensemble, device=dev)
    beta = ensemble.default_lcb_beta if lcb_beta is None else float(lcb_beta)
    mu_map: dict[str, float] = {}
    sd_map: dict[str, float] = {}
    lcb_map: dict[str, float] = {}
    chunk_sz = 256
    for start in range(0, len(ordered_ids), chunk_sz):
        c_ids = ordered_ids[start : start + chunk_sz]
        c_obs = obs_list[start : start + chunk_sz]
        _, _, mu_arr, sd_arr, lcb_arr = scorer.score_batch_steps_lcb(c_obs, [None] * len(c_obs), lcb_beta=beta)
        for j, sid in enumerate(c_ids):
            mu_map[sid] = float(mu_arr[j])
            sd_map[sid] = float(sd_arr[j])
            lcb_map[sid] = float(lcb_arr[j])

    rows: list[JudgeArchetypeCompetence] = []
    for arch in CANONICAL_SHOT_ARCHETYPES:
        shots = buckets[arch]
        if not shots:
            continue
        s_ids = sampled_by_arch[arch]
        cold_mu = float(np.mean([mu_map[sid] for sid in s_ids]))
        cold_sd = float(np.mean([sd_map[sid] for sid in s_ids]))
        cold_lcb = float(np.mean([lcb_map[sid] for sid in s_ids]))

        apairs = pairs_by_arch[arch]
        n_pairs = len(apairs)
        acc, cap_acc, hc_acc = _within_pair_accuracy_stats(apairs, lambda sid: mu_map[sid])
        eff_acc = cap_acc if cap_acc is not None else acc
        is_comp = bool(n_pairs >= int(min_pairs) and eff_acc is not None and eff_acc >= float(min_acc))
        rows.append(
            JudgeArchetypeCompetence(
                archetype=arch,
                shot_count=len(shots),
                cold_score_mean=cold_mu,
                cold_score_std=cold_sd,
                cold_score_lcb=cold_lcb,
                within_pair_count=n_pairs,
                within_pair_accuracy=acc,
                is_competent=is_comp,
                user_capped_within_accuracy=cap_acc,
                high_contrast_within_accuracy=hc_acc,
            )
        )
    return tuple(rows)


def _rollout_physics_summary(rollout_batch, *, dual_limit: bool, max_shot_steps: int = 240) -> tuple[float, float, float, float, float]:
    """Return `(mean_tail_p_bar, mean_flow_gs, peak_flow_gs, flow_mode_pct, timeout_pct)` for a rollout batch."""
    tail_ps: list[float] = []
    mean_qs: list[float] = []
    peak_qs: list[float] = []
    fm_fracs: list[float] = []
    timeouts: list[float] = []
    to_thresh = max(16, int(max_shot_steps) - 2)
    for ep in rollout_batch.episodes:
        p = ep.obs[:, 0].astype(np.float64) * 10.0
        qb = ep.obs[:, 2].astype(np.float64) * 4.0
        n_tail = max(1, len(p) // 4)
        tail_ps.append(float(np.mean(p[-n_tail:])))
        mean_qs.append(float(np.mean(qb)))
        peak_qs.append(float(np.max(qb)))
        timeouts.append(1.0 if len(p) >= to_thresh else 0.0)
        if dual_limit and ep.act.shape[1] >= 4:
            fm_fracs.append(float(np.mean(ep.act[:, 3] > 0.0)))
        else:
            fm_fracs.append(0.0)
    return (
        float(np.mean(tail_ps)),
        float(np.mean(mean_qs)),
        float(np.mean(peak_qs)),
        100.0 * float(np.mean(fm_fracs)),
        100.0 * float(np.mean(timeouts)),
    )


def _episode_physics_summary(episodes: Sequence[HydraulicTrainingEpisode], *, max_shot_steps: int = 240) -> tuple[float, float, float, float]:
    """Return `(mean_tail_p_bar, mean_flow_gs, flow_mode_pct, timeout_pct)` for real episodes."""
    tail_ps: list[float] = []
    mean_qs: list[float] = []
    fm_fracs: list[float] = []
    timeouts: list[float] = []
    to_thresh = max(16, int(max_shot_steps) - 2)
    for ep in episodes:
        seq = ep.sequence
        p = np.asarray(seq.pressure_bar, dtype=np.float64)
        qb = np.asarray(seq.beverage_flow_g_s, dtype=np.float64)
        n_tail = max(1, len(p) // 4)
        tail_ps.append(float(np.mean(p[-n_tail:])))
        mean_qs.append(float(np.mean(qb)))
        fm_fracs.append(float(np.mean(np.asarray(seq.pump_target_mode) == 2)))
        timeouts.append(1.0 if len(p) >= to_thresh else 0.0)
    return (
        float(np.mean(tail_ps)),
        float(np.mean(mean_qs)),
        100.0 * float(np.mean(fm_fracs)),
        100.0 * float(np.mean(timeouts)),
    )


def _rollout_sequence_observations(
    rollout_batch,
    contexts: Sequence[PolicyShotContext],
    *,
    feature_version: int = 1,
) -> list[SequenceShotObservation]:
    fv = int(feature_version)
    if (
        rollout_batch.extracted_seq_obs is not None
        and len(rollout_batch.extracted_seq_obs) == len(contexts)
        and all(o.feature_version == fv for o in rollout_batch.extracted_seq_obs)
    ):
        return list(rollout_batch.extracted_seq_obs)
    out: list[SequenceShotObservation] = []
    for i, c in enumerate(contexts):
        ep = rollout_batch.episodes[i]
        t_len = ep.obs.shape[0]
        p = ep.obs[:, 0].astype(np.float32) * 10.0
        qp = ep.obs[:, 1].astype(np.float32) * 6.0
        qb = ep.obs[:, 2].astype(np.float32) * 4.0
        w = ep.obs[:, 3].astype(np.float32) * 50.0
        temp = ep.obs[:, 5].astype(np.float32) * 10.0 + 90.0
        out.append(
            build_sequence_reward_trajectory(
                pressure_bar=p,
                beverage_flow_gs=qb,
                weight_g=w,
                temperature_c=temp,
                valve_open=np.ones(t_len, dtype=np.bool_),
                dose_g=float(c.episode.dose_in_g or 18.0),
                roast_level_code=float(c.roast_level_code),
                dt_in_s=0.25,
                pump_flow_ml_s=qp if fv == 2 else None,
                feature_version=fv,
            )
        )
    return out


def _build_causal_seq_histories_for_contexts(
    contexts: Sequence[PolicyShotContext],
    scorer: GpuSequenceRewardEnsembleScorer,
    rated_shots: Sequence[RatedPreferenceShot] | None,
    preference_pairs: Sequence[BeanPreferencePair] | None,
    episodes: Sequence[HydraulicTrainingEpisode] | None,
) -> list[PrecomputedSequenceHistory | None]:
    """Reconstruct strictly causal per-bean `PrecomputedSequenceHistory` for contexts lacking a cached sequence history."""
    if all(c.seq_history_cache is not None or c.bean_context.history_pair_count == 0 for c in contexts):
        return [c.seq_history_cache for c in contexts]
    if not rated_shots or not preference_pairs or not episodes:
        return [c.seq_history_cache for c in contexts]

    shot_by_id = {s.shot_id: s for s in rated_shots}
    ep_by_id = {ep.episode_id: ep for ep in episodes if ep.step_count >= 16}
    pairs_by_ub: dict[tuple[str, str], list[BeanPreferencePair]] = {}
    for p in preference_pairs:
        if p.label in (-1, 1):
            pairs_by_ub.setdefault((p.user_id, p.bean_session_key), []).append(p)
    for plist in pairs_by_ub.values():
        plist.sort(key=lambda x: x.timestamp)

    obs_cache: dict[str, SequenceShotObservation] = {}

    def _get_obs(sid: str) -> SequenceShotObservation | None:
        if sid in obs_cache:
            return obs_cache[sid]
        ep = ep_by_id.get(sid)
        sh = shot_by_id.get(sid)
        if ep is None or sh is None:
            return None
        obs = build_sequence_reward_trajectory_from_episode(
            ep,
            roast_level_code=float(sh.features.values[-1]),
            feature_version=scorer.feature_version,
        )
        obs_cache[sid] = obs
        return obs

    out: list[PrecomputedSequenceHistory | None] = []
    max_h = scorer.max_hist
    for c in contexts:
        if c.seq_history_cache is not None:
            out.append(c.seq_history_cache)
            continue
        sh_cur = shot_by_id.get(c.episode_id)
        if sh_cur is None:
            out.append(None)
            continue
        prior_pairs = [
            p for p in pairs_by_ub.get((sh_cur.user_id, sh_cur.bean_session_key), ())
            if p.timestamp < sh_cur.timestamp and p.new_shot_id != sh_cur.shot_id and p.anchor_shot_id != sh_cur.shot_id
        ][-max_h:]
        comps: list[SequenceHistoricalPreferenceObservation] = []
        priors: list[SequenceShotObservation] = []
        for p in prior_pairs:
            w_id = p.new_shot_id if p.label == 1 else p.anchor_shot_id
            l_id = p.anchor_shot_id if p.label == 1 else p.new_shot_id
            wo = _get_obs(w_id)
            lo = _get_obs(l_id)
            if wo is not None and lo is not None:
                conf = float(np.clip(abs(p.z_margin) / 2.0, 0.25, 2.0))
                comps.append(SequenceHistoricalPreferenceObservation(wo, lo, confidence=conf))
                priors.extend([wo, lo])
        if comps:
            out.append(
                scorer.precompute_history(
                    SequencePreferenceHistory(comparisons=tuple(comps), prior_shot_observations=tuple(priors))
                )
            )
        else:
            out.append(None)
    return out


def _audit_cross_family_judge(
    *,
    actor: RecurrentTanhGaussianActor,
    actor_artifact: NeubayActorArtifact,
    sim: NeubayClosedLoopSimulator,
    eval_sub: Sequence[PolicyShotContext],
    reward_artifact: PreferenceRewardArtifact,
    primary_seq_scorer: GpuSequenceRewardEnsembleScorer | None,
    cross_seq_ensemble: SequencePreferenceRewardEnsembleArtifact | None,
    sequence_lcb_beta: float | None,
    rated_shots: Sequence[RatedPreferenceShot] | None,
    preference_pairs: Sequence[BeanPreferencePair] | None,
    episodes: Sequence[HydraulicTrainingEpisode] | None,
    device: torch.device,
    seed: int,
    min_acc: float = DEFAULT_JUDGE_MIN_COMPETENCE_ACCURACY,
    min_pairs: int = DEFAULT_JUDGE_MIN_COMPETENCE_PAIRS,
) -> CrossFamilyJudgeReport | None:
    """Audit unseen-user actor rollouts vs. humans using an independent competence-gated cross-family judge."""
    if not eval_sub:
        return None
    if primary_seq_scorer is None and cross_seq_ensemble is None:
        return None

    k_eval = np.random.default_rng(seed + 777).integers(0, sim.wm.ensemble_size, size=len(eval_sub)).tolist()
    rb = sim.rollout_batch(
        actor,
        eval_sub,
        rng=np.random.default_rng(1),
        deterministic=True,
        fixed_member_indices=k_eval,
        return_features=True,
    )

    shot_by_id = {s.shot_id: s for s in rated_shots} if rated_shots else {}
    human_feats: list[RewardShotFeatures] = []
    for c in eval_sub:
        rs = shot_by_id.get(c.episode_id)
        if rs is not None:
            human_feats.append(rs.features)
        else:
            seq = c.episode.sequence
            n_st = c.episode.step_count
            human_feats.append(
                extract_reward_features_22d(
                    elapsed_s=np.arange(n_st, dtype=np.float64) * c.episode.dt_s,
                    pressure_bar=seq.pressure_bar,
                    pressure_target_bar=seq.pressure_target_bar,
                    beverage_flow_gs=seq.beverage_flow_g_s,
                    weight_g=seq.weight_g,
                    temperature_c=seq.temperature_c,
                    valve_open=seq.valve_open,
                    dose_g=float(c.episode.dose_in_g or 18.0),
                    beverage_out_g=float(c.episode.terminal_yield_g or np.max(seq.weight_g)),
                    shot_time_s=float((n_st - 1) * c.episode.dt_s),
                    roast_level_code=c.roast_level_code,
                )
            )
    actor_feats = rb.extracted_features if rb.extracted_features is not None else _extract_batch_features(rb, eval_sub)

    human_primary = np.asarray([float(c.human_h3_reward) for c in eval_sub], dtype=np.float64)
    actor_primary = rb.h3_rewards.astype(np.float64)

    if primary_seq_scorer is not None:
        primary_name = f"A3 Sequence RbRL (K={primary_seq_scorer.ensemble.ensemble_size})"
        judge_name = "H3-v2 (22D Summary GP)"
        human_judge = np.asarray([reward_artifact.score(f, c.history) for f, c in zip(human_feats, eval_sub)], dtype=np.float64)
        actor_judge = np.asarray([reward_artifact.score(f, c.history) for f, c in zip(actor_feats, eval_sub)], dtype=np.float64)
        comp_rows = (
            _compute_h3_archetype_competence(
                reward_artifact,
                rated_shots,
                preference_pairs,
                min_acc=min_acc,
                min_pairs=min_pairs,
            )
            if rated_shots
            else ()
        )
    else:
        assert cross_seq_ensemble is not None
        primary_name = "H3-v2 (22D Summary GP)"
        judge_name = f"A3 Sequence RbRL (K={cross_seq_ensemble.ensemble_size})"
        cross_scorer = GpuSequenceRewardEnsembleScorer(cross_seq_ensemble, device=device)
        beta = cross_seq_ensemble.default_lcb_beta if sequence_lcb_beta is None else float(sequence_lcb_beta)
        sh_list = _build_causal_seq_histories_for_contexts(eval_sub, cross_scorer, rated_shots, preference_pairs, episodes)
        fv_cross = cross_seq_ensemble.feature_version
        hum_seq_obs = [
            c.seq_obs
            if (c.seq_obs is not None and c.seq_obs.feature_version == fv_cross)
            else build_sequence_reward_trajectory_from_episode(
                c.episode, roast_level_code=c.roast_level_code, feature_version=fv_cross
            )
            for c in eval_sub
        ]
        act_seq_obs = _rollout_sequence_observations(rb, eval_sub, feature_version=fv_cross)
        _, _, _, _, hum_lcb = cross_scorer.score_batch_steps_lcb(hum_seq_obs, sh_list, lcb_beta=beta)
        _, _, _, _, act_lcb = cross_scorer.score_batch_steps_lcb(act_seq_obs, sh_list, lcb_beta=beta)
        human_judge = hum_lcb.astype(np.float64)
        actor_judge = act_lcb.astype(np.float64)
        comp_rows = (
            _compute_sequence_archetype_competence(
                cross_seq_ensemble,
                episodes,
                rated_shots,
                preference_pairs,
                lcb_beta=beta,
                device=str(device),
                min_acc=min_acc,
                min_pairs=min_pairs,
            )
            if (episodes and rated_shots)
            else ()
        )

    comp_by_arch = {r.archetype: r for r in comp_rows}
    eval_archs = [classify_reward_features_archetype(f) for f in human_feats]

    regime_rows: list[CrossFamilyRegimeRow] = []
    qualified_mask = np.zeros(len(eval_sub), dtype=bool)
    qualified_archs: list[str] = []
    excluded_archs: list[str] = []

    for arch in CANONICAL_SHOT_ARCHETYPES:
        idxs = [i for i, a in enumerate(eval_archs) if a == arch]
        if not idxs:
            continue
        idx_arr = np.asarray(idxs, dtype=np.int64)
        cr = comp_by_arch.get(arch)
        j_n = cr.within_pair_count if cr is not None else 0
        j_acc = cr.within_pair_accuracy if cr is not None else None
        j_comp = bool(cr.is_competent) if cr is not None else False
        if j_comp:
            qualified_mask[idx_arr] = True
            qualified_archs.append(arch)
        else:
            excluded_archs.append(arch)
        regime_rows.append(
            CrossFamilyRegimeRow(
                archetype=arch,
                eval_episodes=len(idxs),
                judge_within_pair_count=j_n,
                judge_within_pair_accuracy=j_acc,
                judge_competent=j_comp,
                human_primary_score=float(np.mean(human_primary[idx_arr])),
                actor_primary_score=float(np.mean(actor_primary[idx_arr])),
                primary_win_rate=float(np.mean(actor_primary[idx_arr] > human_primary[idx_arr])),
                human_judge_score=float(np.mean(human_judge[idx_arr])),
                actor_judge_score=float(np.mean(actor_judge[idx_arr])),
                judge_gain=float(np.mean(actor_judge[idx_arr] - human_judge[idx_arr])),
                judge_win_rate=float(np.mean(actor_judge[idx_arr] > human_judge[idx_arr])),
            )
        )

    q_count = int(np.sum(qualified_mask))
    q_gain = float(np.mean(actor_judge[qualified_mask] - human_judge[qualified_mask])) if q_count > 0 else None
    q_win = float(np.mean(actor_judge[qualified_mask] > human_judge[qualified_mask])) if q_count > 0 else None

    h_tail_p, h_mean_q, h_fm_pct, h_to_pct = _episode_physics_summary(
        [c.episode for c in eval_sub],
        max_shot_steps=actor_artifact.safety_config.max_shot_steps,
    )
    a_tail_p, a_mean_q, _a_pk_q, a_fm_pct, a_to_pct = _rollout_physics_summary(
        rb,
        dual_limit=actor_artifact.dual_limit,
        max_shot_steps=actor_artifact.safety_config.max_shot_steps,
    )

    return CrossFamilyJudgeReport(
        primary_name=primary_name,
        judge_name=judge_name,
        min_competence_accuracy=float(min_acc),
        min_competence_pairs=int(min_pairs),
        total_episodes=len(eval_sub),
        overall_primary_gain=float(np.mean(actor_primary - human_primary)),
        overall_primary_win_rate=float(np.mean(actor_primary > human_primary)),
        overall_judge_gain=float(np.mean(actor_judge - human_judge)),
        overall_judge_win_rate=float(np.mean(actor_judge > human_judge)),
        qualified_episodes=q_count,
        qualified_archetypes=tuple(qualified_archs),
        excluded_low_competence_archetypes=tuple(excluded_archs),
        qualified_judge_gain=q_gain,
        qualified_judge_win_rate=q_win,
        human_flow_mode_pct=h_fm_pct,
        actor_flow_mode_pct=a_fm_pct,
        human_mean_flow_gs=h_mean_q,
        actor_mean_flow_gs=a_mean_q,
        human_tail_pressure_bar=h_tail_p,
        actor_tail_pressure_bar=a_tail_p,
        human_timeout_pct=h_to_pct,
        actor_timeout_pct=a_to_pct,
        regime_rows=tuple(regime_rows),
    )


def _audit_disturbance_rejection(
    *,
    actor: RecurrentTanhGaussianActor,
    sim: NeubayClosedLoopSimulator,
    eval_sub: Sequence[PolicyShotContext],
    reward_artifact: PreferenceRewardArtifact,
    primary_seq_scorer: GpuSequenceRewardEnsembleScorer | None,
    cross_seq_scorer: GpuSequenceRewardEnsembleScorer | None,
    cross_seq_histories: Sequence[PrecomputedSequenceHistory | None] | None,
    sequence_lcb_beta: float | None,
    max_episodes: int = 48,
    perturb_tick: int = 40,
    channeling_delta_log_g: float = 1.0,
    choke_delta_log_g: float = -1.0,
    seed: int = 77,
) -> DisturbanceRejectionReport | None:
    """Test closed-loop vs. open-loop recovery under mid-shot channeling (+logG) and choke (-logG)."""
    if len(eval_sub) < 4:
        return None
    n = min(max_episodes, len(eval_sub))
    idxs = np.linspace(0, len(eval_sub) - 1, num=n, dtype=np.int64)
    ctxs = [eval_sub[int(i)] for i in idxs]
    k_idx = np.random.default_rng(seed).integers(0, sim.wm.ensemble_size, size=n).tolist()
    sh_sub = [cross_seq_histories[int(i)] for i in idxs] if cross_seq_histories is not None else None

    def _summarize(name: str, rb) -> DisturbanceScenarioRow:
        post_pc: list[float] = []
        post_qc: list[float] = []
        post_mf: list[float] = []
        post_qr: list[float] = []
        pc = rb.commanded_pressures_bar
        qc = rb.commanded_flows_ml_s
        mf = rb.commanded_flow_modes
        assert pc is not None and qc is not None and mf is not None
        for i, ep in enumerate(rb.episodes):
            t_len = ep.obs.shape[0]
            start_t = perturb_tick if t_len > perturb_tick + 4 else max(0, t_len // 2)
            post_pc.append(float(np.mean(pc[i, start_t:t_len])))
            post_qc.append(float(np.mean(qc[i, start_t:t_len])))
            post_mf.append(float(np.mean(mf[i, start_t:t_len])))
            post_qr.append(float(np.mean(ep.obs[start_t:t_len, 2].astype(np.float64) * 4.0)))
        cj_score: float | None = None
        if primary_seq_scorer is not None:
            feats = rb.extracted_features if rb.extracted_features is not None else _extract_batch_features(rb, ctxs)
            cj_score = float(np.mean([reward_artifact.score(f, c.history) for f, c in zip(feats, ctxs)]))
        elif cross_seq_scorer is not None:
            seq_obs = _rollout_sequence_observations(rb, ctxs)
            beta = cross_seq_scorer.ensemble.default_lcb_beta if sequence_lcb_beta is None else float(sequence_lcb_beta)
            _, _, _, _, lcb_arr = cross_seq_scorer.score_batch_steps_lcb(
                seq_obs,
                sh_sub if sh_sub is not None else [None] * len(ctxs),
                lcb_beta=beta,
            )
            cj_score = float(np.mean(lcb_arr))
        return DisturbanceScenarioRow(
            scenario_name=name,
            post_p_cmd_bar=float(np.mean(post_pc)),
            post_q_cmd_ml_s=float(np.mean(post_qc)),
            post_flow_mode_pct=100.0 * float(np.mean(post_mf)),
            post_real_flow_gs=float(np.mean(post_qr)),
            mean_brew_ratio=float(np.mean(rb.brew_ratios)),
            mean_shot_time_s=float(np.mean(rb.shot_times_s)),
            primary_score=float(np.mean(rb.h3_rewards)),
            cross_judge_score=cj_score,
        )

    rb_base = sim.rollout_batch(
        actor,
        ctxs,
        rng=np.random.default_rng(1),
        deterministic=True,
        fixed_member_indices=k_idx,
        return_features=True,
        return_executed_actions=True,
    )
    base_acts = rb_base.executed_actions
    assert base_acts is not None

    rb_ch_cl = sim.rollout_batch(
        actor,
        ctxs,
        rng=np.random.default_rng(1),
        deterministic=True,
        fixed_member_indices=k_idx,
        return_features=True,
        midshot_log_g_delta=channeling_delta_log_g,
        midshot_perturb_tick=perturb_tick,
        return_executed_actions=True,
    )
    rb_ch_ol = sim.rollout_batch(
        actor,
        ctxs,
        rng=np.random.default_rng(1),
        deterministic=True,
        fixed_member_indices=k_idx,
        return_features=True,
        midshot_log_g_delta=channeling_delta_log_g,
        midshot_perturb_tick=perturb_tick,
        open_loop_action_override=base_acts,
        return_executed_actions=True,
    )
    rb_ck_cl = sim.rollout_batch(
        actor,
        ctxs,
        rng=np.random.default_rng(1),
        deterministic=True,
        fixed_member_indices=k_idx,
        return_features=True,
        midshot_log_g_delta=choke_delta_log_g,
        midshot_perturb_tick=perturb_tick,
        return_executed_actions=True,
    )
    rb_ck_ol = sim.rollout_batch(
        actor,
        ctxs,
        rng=np.random.default_rng(1),
        deterministic=True,
        fixed_member_indices=k_idx,
        return_features=True,
        midshot_log_g_delta=choke_delta_log_g,
        midshot_perturb_tick=perturb_tick,
        open_loop_action_override=base_acts,
        return_executed_actions=True,
    )
    return DisturbanceRejectionReport(
        evaluated_episodes=n,
        perturb_time_s=float(perturb_tick) * 0.25,
        channeling_delta_log_g=float(channeling_delta_log_g),
        choke_delta_log_g=float(choke_delta_log_g),
        baseline=_summarize("Baseline (Unperturbed)", rb_base),
        channeling_closed_loop=_summarize(f"Channeling (+{channeling_delta_log_g:.1f} logG) Closed-Loop", rb_ch_cl),
        channeling_open_loop=_summarize(f"Channeling (+{channeling_delta_log_g:.1f} logG) Open-Loop", rb_ch_ol),
        choke_closed_loop=_summarize(f"Choke ({choke_delta_log_g:+.1f} logG) Closed-Loop", rb_ck_cl),
        choke_open_loop=_summarize(f"Choke ({choke_delta_log_g:+.1f} logG) Open-Loop", rb_ck_ol),
    )


def _binary_auroc_rank(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney U rank AUROC with tie averaging (zero external dependencies)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_ord = s[order]
    i = 0
    n = len(s_ord)
    while i < n:
        j = i + 1
        while j < n and s_ord[j] == s_ord[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float((float(np.sum(ranks[y == 1])) - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg))


def _safe_pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return 0.0
    return float(np.clip(np.corrcoef(a, b)[0, 1], -1.0, 1.0))


@torch.no_grad()
def _audit_latent_manifold(
    *,
    actor: torch.nn.Module,
    sim: NeubayClosedLoopSimulator,
    eval_sub: Sequence[PolicyShotContext],
    reference_contexts: Sequence[PolicyShotContext],
    reward_artifact: PreferenceRewardArtifact,
    seq_scorer: GpuSequenceRewardEnsembleScorer,
    rated_shots: Sequence[RatedPreferenceShot] | None = None,
    sequence_lcb_beta: float | None = None,
    seed: int = 17,
) -> LatentManifoldAuditReport | None:
    """4-signal L2-normalized archetype-conditional base_emb OOD & mass-conservation audit."""
    if len(eval_sub) < 4 or not reference_contexts:
        return None

    fv = seq_scorer.feature_version
    lcb_beta = seq_scorer.ensemble.default_lcb_beta if sequence_lcb_beta is None else float(sequence_lcb_beta)
    rs_by_id = {s.shot_id: s for s in rated_shots if not s.excluded} if rated_shots is not None else {}

    def _ctx_seq_obs(c: PolicyShotContext) -> SequenceShotObservation:
        if c.seq_obs is not None and c.seq_obs.feature_version == fv:
            return c.seq_obs
        return build_sequence_reward_trajectory_from_episode(
            c.episode,
            roast_level_code=c.roast_level_code,
            feature_version=fv,
        )

    def _ctx_features(c: PolicyShotContext) -> RewardShotFeatures:
        rs = rs_by_id.get(c.episode_id)
        if rs is not None:
            return rs.features
        ep = c.episode
        seq = ep.sequence
        n_pts = ep.step_count
        return extract_reward_features_22d(
            elapsed_s=np.arange(n_pts, dtype=np.float64) * float(ep.dt_s),
            pressure_bar=seq.pressure_bar,
            pressure_target_bar=seq.pressure_target_bar,
            beverage_flow_gs=seq.beverage_flow_g_s,
            weight_g=seq.weight_g,
            temperature_c=seq.temperature_c,
            valve_open=seq.valve_open,
            dose_g=float(ep.dose_in_g or 18.0),
            beverage_out_g=float(ep.terminal_yield_g or np.max(seq.weight_g)),
            shot_time_s=float((n_pts - 1) * float(ep.dt_s)),
            roast_level_code=c.roast_level_code,
        )

    # 1. Fit L2-normalized archetype-conditional Mahalanobis reference on real shots.
    ref_list = list(reference_contexts)
    ref_obs = [_ctx_seq_obs(c) for c in ref_list]
    ref_archs = np.asarray([classify_reward_features_archetype(_ctx_features(c)) for c in ref_list])
    ref_chunks = [
        seq_scorer.encode_observations_base_embs(ref_obs[s : s + 512])
        for s in range(0, len(ref_obs), 512)
    ]
    ref_embs = np.concatenate(ref_chunks, axis=1).astype(np.float64)  # (K_R, N_ref, E)
    k_r, n_ref, e_dim = ref_embs.shape
    ref_u = ref_embs / np.maximum(np.linalg.norm(ref_embs, axis=-1, keepdims=True), 1e-6)

    unique_archs = sorted(a for a in set(ref_archs.tolist()) if int(np.sum(ref_archs == a)) >= 20)
    if unique_archs:
        class_masks_list = [ref_archs == a for a in unique_archs]
    else:
        class_masks_list = [np.ones(n_ref, dtype=bool)]
    n_c = len(class_masks_list)
    mus = np.zeros((k_r, n_c, e_dim), dtype=np.float64)
    inv_covs = np.zeros((k_r, n_c, e_dim, e_dim), dtype=np.float64)
    eye_e = 1e-4 * np.eye(e_dim, dtype=np.float64)
    for k in range(k_r):
        ek = ref_u[k]
        xc_parts: list[np.ndarray] = []
        c_mus: list[np.ndarray] = []
        for m in class_masks_list:
            mu_c = np.mean(ek[m], axis=0)
            c_mus.append(mu_c)
            xc_parts.append(ek[m] - mu_c[None, :])
        xc_all = np.concatenate(xc_parts, axis=0)
        cov_tied = (xc_all.T @ xc_all) / float(max(1, len(xc_all) - n_c)) + eye_e
        for ci, (mu_c, m) in enumerate(zip(c_mus, class_masks_list)):
            xc = ek[m] - mu_c[None, :]
            cov_c = (xc.T @ xc) / float(max(1, int(np.sum(m)) - 1)) + eye_e
            cov_shrunk = 0.5 * cov_c + 0.5 * cov_tied
            mus[k, ci] = mu_c
            inv_covs[k, ci] = np.linalg.inv(cov_shrunk)

    def _maha_dists(embs_k_n_e: np.ndarray) -> np.ndarray:
        embs_f = embs_k_n_e.astype(np.float64)
        embs_u = embs_f / np.maximum(np.linalg.norm(embs_f, axis=-1, keepdims=True), 1e-6)
        n_q = embs_u.shape[1]
        d_acc = np.zeros(n_q, dtype=np.float64)
        for k in range(k_r):
            d_classes = np.empty((n_c, n_q), dtype=np.float64)
            for ci in range(n_c):
                diff = embs_u[k] - mus[k, ci][None, :]
                quad = np.einsum("ni,ij,nj->n", diff, inv_covs[k, ci], diff)
                d_classes[ci] = np.sqrt(np.maximum(quad, 0.0))
            d_acc += np.min(d_classes, axis=0)
        return d_acc / float(k_r)

    train_d = _maha_dists(ref_embs)
    train_p95 = max(1e-6, float(np.percentile(train_d, 95.0)))

    # 2. Roll out actor deterministically on eval_sub + encode human & actor base_emb.
    k_eval = np.random.default_rng(seed + 777).integers(0, sim.wm.ensemble_size, size=len(eval_sub)).tolist()
    rb_ev = sim.rollout_batch(
        actor,
        eval_sub,
        rng=np.random.default_rng(1),
        deterministic=True,
        fixed_member_indices=k_eval,
        return_features=True,
    )
    act_seq_obs = (
        rb_ev.extracted_seq_obs
        if rb_ev.extracted_seq_obs is not None
        else _rollout_sequence_observations(rb_ev, eval_sub, feature_version=fv)
    )
    hum_obs = [_ctx_seq_obs(c) for c in eval_sub]
    hum_embs = seq_scorer.encode_observations_base_embs(hum_obs)
    act_embs = seq_scorer.encode_observations_base_embs(act_seq_obs)
    d_hum = _maha_dists(hum_embs)
    d_act = _maha_dists(act_embs)
    delta_d = d_act - d_hum

    hum_v10 = np.asarray([c.human_h3_reward for c in eval_sub], dtype=np.float64)
    act_v10 = rb_ev.h3_rewards.astype(np.float64)
    v10_gain = act_v10 - hum_v10

    hum_feats = [_ctx_features(c) for c in eval_sub]
    act_feats = rb_ev.extracted_features if rb_ev.extracted_features is not None else _extract_batch_features(rb_ev, eval_sub)
    hum_h3 = np.asarray([reward_artifact.score(f, c.history) for f, c in zip(hum_feats, eval_sub)], dtype=np.float64)
    act_h3 = np.asarray([reward_artifact.score(f, c.history) for f, c in zip(act_feats, eval_sub)], dtype=np.float64)
    h3_gain = act_h3 - hum_h3

    _, _, _, act_rm_std, _ = seq_scorer.score_batch_steps_lcb(
        act_seq_obs,
        [c.seq_history_cache for c in eval_sub],
        lcb_beta=lcb_beta,
    )
    act_rm_std = act_rm_std.astype(np.float64)

    hum_norm = float(np.mean(np.linalg.norm(hum_embs.astype(np.float64), axis=-1)))
    act_norm = float(np.mean(np.linalg.norm(act_embs.astype(np.float64), axis=-1)))
    norm_ratio = max(1e-6, act_norm / max(hum_norm, 1e-6))

    # 5-fold stratified Ridge linear probe AUROC separating real vs. actor L2-normalized base_emb.
    hum_u = hum_embs / np.maximum(np.linalg.norm(hum_embs, axis=-1, keepdims=True), 1e-6)
    act_u = act_embs / np.maximum(np.linalg.norm(act_embs, axis=-1, keepdims=True), 1e-6)
    n_r, n_a = hum_u.shape[1], act_u.shape[1]
    n_folds = min(5, n_r, n_a)
    if n_folds < 2:
        auroc = 0.5
    else:
        y_bin = np.concatenate([np.zeros(n_r, dtype=np.int64), np.ones(n_a, dtype=np.int64)])
        rng_cv = np.random.default_rng(seed)
        folds = np.concatenate([rng_cv.permutation(n_r) % n_folds, rng_cv.permutation(n_a) % n_folds])
        aurocs: list[float] = []
        for k in range(k_r):
            x_all = np.concatenate([hum_u[k], act_u[k]], axis=0).astype(np.float64)
            oof_scores = np.zeros(len(y_bin), dtype=np.float64)
            for f_idx in range(n_folds):
                val_m = folds == f_idx
                tr_m = ~val_m
                x_tr = x_all[tr_m]
                y_tr = y_bin[tr_m].astype(np.float64) * 2.0 - 1.0
                mu_f = x_tr.mean(axis=0, keepdims=True)
                sd_f = x_tr.std(axis=0, keepdims=True) + 1e-5
                xz_tr = (x_tr - mu_f) / sd_f
                xz_va = (x_all[val_m] - mu_f) / sd_f
                d_f = xz_tr.shape[1]
                x_aug = np.concatenate([xz_tr, np.ones((len(xz_tr), 1), dtype=np.float64)], axis=1)
                reg = 10.0 * np.eye(d_f + 1, dtype=np.float64)
                reg[-1, -1] = 0.0
                w_probe = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_tr)
                oof_scores[val_m] = xz_va @ w_probe[:-1] + w_probe[-1]
            aurocs.append(_binary_auroc_rank(y_bin, oof_scores))
        auroc = float(np.clip(np.mean(aurocs), 0.0, 1.0))

    # 3. Signal 3: 5-WM cross-physics dispersion across independent K-ensemble shifts.
    if sim.wm.ensemble_size <= 1:
        wm_std = np.zeros(len(eval_sub), dtype=np.float64)
    else:
        shifts = (11, 29, 47, 67, 83) if sim.wm.ensemble_size >= 10 else tuple(range(1, min(6, sim.wm.ensemble_size)))
        other_scores = []
        for sh in shifts:
            k_alt = [(k + sh) % sim.wm.ensemble_size for k in k_eval]
            rb_alt = sim.rollout_batch(
                actor,
                eval_sub,
                rng=np.random.default_rng(1),
                deterministic=True,
                fixed_member_indices=k_alt,
            )
            other_scores.append(rb_alt.h3_rewards.astype(np.float64))
        wm_std = np.std(np.stack(other_scores, axis=0), axis=0) if len(other_scores) >= 2 else np.zeros(len(eval_sub), dtype=np.float64)

    # 4. Signal 4: Saturated incompressible mass continuity (wp >= 20 ml: mean Q_bev <= 1.15 * mean Q_pump + 0.1).
    mass_viol = 0
    mass_checked = 0
    for ep in rb_ev.episodes:
        wp = ep.obs[:, 4].astype(np.float64) * 60.0
        qp = ep.obs[:, 1].astype(np.float64) * 6.0
        qb = ep.obs[:, 2].astype(np.float64) * 4.0
        sat_m = (wp >= 20.0) & (qb >= 0.3)
        if sat_m.any():
            mass_checked += 1
            if float(np.mean(qb[sat_m])) > 1.15 * float(np.mean(qp[sat_m])) + 0.1:
                mass_viol += 1
    mass_viol_pct = 100.0 * float(mass_viol) / float(max(1, mass_checked))

    far_m = d_act > train_p95
    near_m = ~far_m
    far_n = int(np.sum(far_m))
    p95_pct = 100.0 * float(np.mean(far_m))
    corr_dd_v10 = _safe_pearson_corr(delta_d, v10_gain)
    corr_dd_h3 = _safe_pearson_corr(delta_d, h3_gain)
    corr_d_std = _safe_pearson_corr(d_act, act_rm_std)

    far_v10_g = float(np.mean(v10_gain[far_m])) if far_n > 0 else 0.0
    near_v10_g = float(np.mean(v10_gain[near_m])) if bool(np.any(near_m)) else 0.0
    far_h3_g = float(np.mean(h3_gain[far_m])) if far_n > 0 else 0.0
    near_h3_g = float(np.mean(h3_gain[near_m])) if bool(np.any(near_m)) else 0.0
    far_wm_std = float(np.mean(wm_std[far_m])) if far_n > 0 else 0.0
    near_wm_std = float(np.mean(wm_std[near_m])) if bool(np.any(near_m)) else 0.0
    far_rm_std = float(np.mean(act_rm_std[far_m])) if far_n > 0 else 0.0
    near_rm_std = float(np.mean(act_rm_std[near_m])) if bool(np.any(near_m)) else 0.0
    genuine_far_pct = 100.0 * float(np.mean((v10_gain[far_m] > 0.0) & (h3_gain[far_m] > 0.0))) if far_n > 0 else 0.0
    goodhart_far_pct = 100.0 * float(np.mean((v10_gain[far_m] > 0.1) & (h3_gain[far_m] < -0.1))) if far_n > 0 else 0.0

    verdict = classify_latent_manifold_verdict(
        actor_maha_p95_pct=p95_pct,
        corr_delta_d_h3=corr_dd_h3,
        far_h3_gain=far_h3_g,
        far_wm_std=far_wm_std,
        near_wm_std=near_wm_std,
        goodhart_far_pct=goodhart_far_pct,
        steady_mass_violation_pct=mass_viol_pct,
    )
    return LatentManifoldAuditReport(
        evaluated_episodes=len(eval_sub),
        reference_episodes=n_ref,
        train_p95_threshold=train_p95,
        actor_maha_mean=float(np.mean(d_act)),
        human_maha_mean=float(np.mean(d_hum)),
        delta_d_mean=float(np.mean(delta_d)),
        actor_maha_p95_pct=p95_pct,
        norm_ratio=norm_ratio,
        auditor_auroc=auroc,
        corr_delta_d_v10=corr_dd_v10,
        corr_delta_d_h3=corr_dd_h3,
        corr_d_rm_std=corr_d_std,
        far_n=far_n,
        far_v10_gain=far_v10_g,
        near_v10_gain=near_v10_g,
        far_h3_gain=far_h3_g,
        near_h3_gain=near_h3_g,
        far_wm_std=far_wm_std,
        near_wm_std=near_wm_std,
        far_rm_std=far_rm_std,
        near_rm_std=near_rm_std,
        genuine_far_pct=genuine_far_pct,
        goodhart_far_pct=goodhart_far_pct,
        steady_mass_violation_pct=mass_viol_pct,
        ood_verdict=verdict,
    )


@torch.no_grad()
def audit_preference_reward(
    reward_artifact: PreferenceRewardArtifact,
    *,
    oof_metrics: PreferenceRewardEvalMetrics | None = None,
    rated_shots: Sequence[RatedPreferenceShot] | None = None,
    preference_pairs: Sequence[BeanPreferencePair] | None = None,
    run_cv: bool = False,
    cv_config: PreferenceRewardConfig | None = None,
    artifact_bytes: int = 0,
    load_ms: float = 0.0,
) -> PreferenceRewardAuditReport:
    """Run full production audit on the H3 Preference Reward Model (parity, antisymmetry, cross-profile OOF)."""
    metrics = oof_metrics
    if metrics is None and run_cv and rated_shots is not None and preference_pairs is not None:
        trainer = PreferenceRewardTrainer(cv_config or PreferenceRewardConfig())
        _art, metrics = trainer.train_and_evaluate(rated_shots, preference_pairs)

    # Pure-NumPy vs PyTorch parity, antisymmetry, and CPU scoring speed.
    rng = np.random.default_rng(17)
    med = np.asarray(reward_artifact.feature_median, dtype=np.float32)
    sc = np.asarray(reward_artifact.feature_scale, dtype=np.float32)
    sample_feats = [
        RewardShotFeatures(tuple(float(v) for v in (med + rng.normal(0.0, 0.7, size=med.shape) * sc)))
        for _ in range(16)
    ]
    hist = BeanPreferenceHistory(
        comparisons=tuple(
            HistoricalPreferenceObservation(sample_feats[2 * i], sample_feats[2 * i + 1], confidence=1.0)
            for i in range(4)
        ),
        prior_shot_features=tuple(sample_feats[:8]),
    )

    h3_pt = NeuralKernelPreferenceGP.from_artifact(reward_artifact, device="cpu").eval()
    max_diff = 0.0
    antisym_err = 0.0
    x_mean_s = (
        np.mean(
            np.clip((np.stack([f.as_array() for f in hist.prior_shot_features], axis=0) - med) / np.maximum(sc, 1e-4), -4.0, 4.0),
            axis=0,
        ).astype(np.float32)
    )
    hw = np.clip((np.stack([o.winner_features.as_array() for o in hist.comparisons], axis=0) - med) / np.maximum(sc, 1e-4), -4.0, 4.0).astype(np.float32)
    hl = np.clip((np.stack([o.loser_features.as_array() for o in hist.comparisons], axis=0) - med) / np.maximum(sc, 1e-4), -4.0, 4.0).astype(np.float32)
    hc = np.asarray([o.confidence for o in hist.comparisons], dtype=np.float32)
    hm = np.ones((1, len(hist.comparisons)), dtype=np.float32)

    for i in range(8, 15):
        fa = sample_feats[i]
        fb = sample_feats[i + 1]
        p_ab = reward_artifact.compare_probability(fa, fb, hist)
        p_ba = reward_artifact.compare_probability(fb, fa, hist)
        antisym_err = max(antisym_err, abs((p_ab + p_ba) - 1.0))

        xa_s = np.clip((fa.as_array() - med) / np.maximum(sc, 1e-4), -4.0, 4.0).astype(np.float32)
        xb_s = np.clip((fb.as_array() - med) / np.maximum(sc, 1e-4), -4.0, 4.0).astype(np.float32)
        logit_pt = float(
            h3_pt.forward_logits(
                torch.from_numpy(xa_s[None, :]),
                torch.from_numpy(xb_s[None, :]),
                torch.from_numpy(x_mean_s[None, :]),
                torch.ones(1),
                torch.from_numpy(hw[None, :, :]),
                torch.from_numpy(hl[None, :, :]),
                torch.from_numpy(hc[None, :]),
                torch.from_numpy(hm),
            ).item()
        )
        p_pt = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_pt / reward_artifact.temperature))))
        max_diff = max(max_diff, abs(p_ab - p_pt))

    # Measure pure-NumPy CPU scoring latency.
    n_bench = 64
    t0 = time.perf_counter()
    for i in range(n_bench):
        _ = reward_artifact.score(sample_feats[i % len(sample_feats)], hist)
    ms_per_shot = ((time.perf_counter() - t0) * 1000.0) / float(n_bench)

    cpu_parity = CpuParityAudit(
        artifact_bytes=artifact_bytes,
        load_ms=load_ms,
        inference_ms=ms_per_shot,
        inference_unit="shot",
        max_abs_diff_vs_pytorch=max_diff,
        antisymmetry_max_err=antisym_err,
    )

    # Local Preference Override Audit: verify local SOUP vs Classic 9-Bar preferences override the global prior.
    override_checks: list[LocalPreferenceOverrideCheck] = []
    if rated_shots is not None and len(rated_shots) > 0:
        soup_f = [
            s.features
            for s in rated_shots
            if s.features.values[9] <= 3.5 and s.features.values[0] >= 2.8 and 15.0 <= s.features.values[1] <= 21.0
        ]
        c9_f = [
            s.features
            for s in rated_shots
            if s.features.values[9] >= 8.5 and 1.7 <= s.features.values[0] <= 2.2 and 24.0 <= s.features.values[2] <= 36.0
        ]
        n_hist = 6
        if len(soup_f) >= n_hist + 1 and len(c9_f) >= n_hist + 1:
            in_soup, out_soup = soup_f[:n_hist], soup_f[n_hist : n_hist + 60]
            in_c9, out_c9 = c9_f[:n_hist], c9_f[n_hist : n_hist + 60]
            for sc_name, in_w, in_l, out_w, out_l in [
                ("SOUP Style Preferred Over Classic 9-Bar", in_soup, in_c9, out_soup, out_c9),
                ("Classic 9-Bar Preferred Over SOUP Style", in_c9, in_soup, out_c9, out_soup),
            ]:
                h_loc = BeanPreferenceHistory(
                    comparisons=tuple(
                        HistoricalPreferenceObservation(in_w[i], in_l[i], confidence=1.2) for i in range(n_hist)
                    ),
                    prior_shot_features=tuple(in_w + in_l),
                )
                override_checks.append(
                    LocalPreferenceOverrideCheck(
                        scenario_name=sc_name,
                        history_pairs=n_hist,
                        in_history_winner_score=float(np.mean([reward_artifact.score(f, h_loc) for f in in_w])),
                        in_history_loser_score=float(np.mean([reward_artifact.score(f, h_loc) for f in in_l])),
                        heldout_winner_score=float(np.mean([reward_artifact.score(f, h_loc) for f in out_w])),
                        heldout_loser_score=float(np.mean([reward_artifact.score(f, h_loc) for f in out_l])),
                    )
                )

    archetype_comp = (
        _compute_h3_archetype_competence(reward_artifact, rated_shots, preference_pairs)
        if rated_shots is not None and len(rated_shots) > 0
        else ()
    )

    gates = evaluate_preference_reward_gates(
        oof_metrics=metrics,
        cpu_parity=cpu_parity,
        local_override_checks=override_checks,
        archetype_competence=archetype_comp,
    )
    return PreferenceRewardAuditReport(
        oof_metrics=metrics,
        local_override_checks=tuple(override_checks),
        archetype_competence=archetype_comp,
        cpu_parity=cpu_parity,
        gates=gates,
    )


def _extract_batch_features(
    rollout_batch,
    contexts: Sequence[PolicyShotContext],
) -> list[RewardShotFeatures]:
    feats: list[RewardShotFeatures] = []
    dt_s = 0.25
    for i, c in enumerate(contexts):
        ep = rollout_batch.episodes[i]
        t_len = ep.obs.shape[0]
        feats.append(
            extract_reward_features_22d(
                elapsed_s=np.arange(t_len, dtype=np.float64) * dt_s,
                pressure_bar=ep.obs[:, 0].astype(np.float64) * 10.0,
                pressure_target_bar=ep.obs[:, 7].astype(np.float64) * 10.0,
                beverage_flow_gs=ep.obs[:, 2].astype(np.float64) * 4.0,
                weight_g=ep.obs[:, 3].astype(np.float64) * 50.0,
                temperature_c=ep.obs[:, 5].astype(np.float64) * 10.0 + 90.0,
                valve_open=np.ones(t_len, dtype=np.uint8),
                dose_g=float(c.episode.dose_in_g or 18.0),
                beverage_out_g=float(rollout_batch.final_yields_g[i]),
                shot_time_s=float(rollout_batch.shot_times_s[i]),
                roast_level_code=c.roast_level_code,
            )
        )
    return feats


def _clone_contexts_with_history(
    contexts: Sequence[PolicyShotContext],
    histories: BeanPreferenceHistory | Sequence[BeanPreferenceHistory],
    reward_artifact: PreferenceRewardArtifact,
    *,
    yield_hint_override: float | None = None,
    use_nominal_yield: bool = False,
    style_prior_override: BrewStylePrior | None = None,
    history_encoding_mode: str | None = None,
    seq_histories: PrecomputedSequenceHistory | Sequence[PrecomputedSequenceHistory | None] | None = None,
    seq_scorer: GpuSequenceRewardEnsembleScorer | None = None,
    use_sequence_history_encoder: bool = False,
) -> list[PolicyShotContext]:
    out: list[PolicyShotContext] = []
    is_single = isinstance(histories, BeanPreferenceHistory)
    is_single_seq = isinstance(seq_histories, PrecomputedSequenceHistory)
    for i, c in enumerate(contexts):
        h = histories if is_single else histories[i]
        if seq_histories is not None:
            sh = seq_histories if is_single_seq else seq_histories[i]
        else:
            sh = c.seq_history_cache if h.comparisons else None
        dose_g = float(c.episode.dose_in_g or 18.0)
        sp = style_prior_override if style_prior_override is not None else c.style_prior
        h_mode = history_encoding_mode if history_encoding_mode is not None else c.bean_context.history_encoding_mode
        if yield_hint_override is not None:
            y_hint = float(yield_hint_override)
        elif style_prior_override is not None:
            y_hint = style_prior_override.suggested_yield_g(dose_g)
        elif use_nominal_yield:
            y_hint = nominal_yield_for_dose(dose_g)
        else:
            y_hint = c.target_yield_hint_g
        sp_arg = sp if (sp is not None or c.bean_context.has_style_prior) else None
        if use_sequence_history_encoder and seq_scorer is not None:
            b_ctx, hf, hlc, hm = seq_scorer.build_actor_history_inputs(
                sh,
                dose_in_g=dose_g,
                target_yield_hint_g=y_hint,
                roast_level_code=c.roast_level_code,
                style_prior=sp_arg,
                history_encoding_mode=h_mode,
            )
        else:
            b_ctx = build_bean_taste_context(
                reward_artifact,
                h,
                dose_in_g=dose_g,
                target_yield_hint_g=y_hint,
                roast_level_code=c.roast_level_code,
                style_prior=sp_arg,
                history_encoding_mode=h_mode,
            )
            hf = hlc = hm = None
            if uses_history_set_encoder(h_mode):
                hf, hlc, hm = extract_history_pair_tensors(reward_artifact, h, history_encoding_mode=h_mode)
        out.append(
            PolicyShotContext(
                episode_id=c.episode_id,
                user_id=c.user_id,
                episode=c.episode,
                history=h,
                roast_level_code=c.roast_level_code,
                target_yield_hint_g=y_hint,
                bean_context=b_ctx,
                human_h3_reward=c.human_h3_reward,
                style_prior=sp,
                hist_pair_feats=hf,
                hist_pair_log_conf=hlc,
                hist_pair_mask=hm,
                seq_history_cache=sh,
                real_dense_rewards=c.real_dense_rewards,
                seq_obs=c.seq_obs,
            )
        )
    return out


def _mutate_bean_context(
    contexts: Sequence[PolicyShotContext],
    mode: str,
    reward_artifact: PreferenceRewardArtifact | None = None,
    *,
    seq_scorer: GpuSequenceRewardEnsembleScorer | None = None,
    use_sequence_history_encoder: bool = False,
) -> list[PolicyShotContext]:
    out: list[PolicyShotContext] = []
    for c in contexts:
        h_mode = c.bean_context.history_encoding_mode
        if use_sequence_history_encoder and seq_scorer is not None:
            sh_actor = (
                None
                if mode == "zero"
                else (invert_precomputed_sequence_history(c.seq_history_cache) if c.seq_history_cache is not None else None)
            )
            dose_g = float(c.episode.dose_in_g or 18.0)
            b_ctx, hf, hlc, hm = seq_scorer.build_actor_history_inputs(
                sh_actor,
                dose_in_g=dose_g,
                target_yield_hint_g=c.target_yield_hint_g,
                roast_level_code=c.roast_level_code,
                style_prior=c.style_prior,
                history_encoding_mode=h_mode,
            )
            out.append(
                PolicyShotContext(
                    episode_id=c.episode_id,
                    user_id=c.user_id,
                    episode=c.episode,
                    history=c.history,
                    roast_level_code=c.roast_level_code,
                    target_yield_hint_g=c.target_yield_hint_g,
                    bean_context=b_ctx,
                    human_h3_reward=c.human_h3_reward,
                    style_prior=c.style_prior,
                    hist_pair_feats=hf,
                    hist_pair_log_conf=hlc,
                    hist_pair_mask=hm,
                    seq_history_cache=c.seq_history_cache,
                    real_dense_rewards=c.real_dense_rewards,
                    seq_obs=c.seq_obs,
                )
            )
        elif h_mode == HISTORY_ENCODING_LEGACY:
            v = c.bean_context.as_array().copy()
            d = c.bean_context.emb_dim
            m_d = c.bean_context.meta_dim
            if mode == "zero":
                v[3] = 0.0
                v[m_d:] = 0.0
            elif mode == "flip":
                v[m_d + d :] = -v[m_d + d :]
            out.append(
                PolicyShotContext(
                    episode_id=c.episode_id,
                    user_id=c.user_id,
                    episode=c.episode,
                    history=c.history,
                    roast_level_code=c.roast_level_code,
                    target_yield_hint_g=c.target_yield_hint_g,
                    bean_context=BeanTasteContext(
                        tuple(float(x) for x in v),
                        d,
                        c.bean_context.history_pair_count,
                        has_style_prior=c.bean_context.has_style_prior,
                    ),
                    human_h3_reward=c.human_h3_reward,
                    style_prior=c.style_prior,
                    seq_history_cache=c.seq_history_cache,
                    real_dense_rewards=c.real_dense_rewards,
                    seq_obs=c.seq_obs,
                )
            )
        else:
            assert reward_artifact is not None
            h_actor = BeanPreferenceHistory.empty() if mode == "zero" else invert_preference_history(c.history)
            dose_g = float(c.episode.dose_in_g or 18.0)
            b_ctx = build_bean_taste_context(
                reward_artifact,
                h_actor,
                dose_in_g=dose_g,
                target_yield_hint_g=c.target_yield_hint_g,
                roast_level_code=c.roast_level_code,
                style_prior=c.style_prior,
                history_encoding_mode=h_mode,
            )
            hf = hlc = hm = None
            if uses_history_set_encoder(h_mode):
                hf, hlc, hm = extract_history_pair_tensors(reward_artifact, h_actor, history_encoding_mode=h_mode)
            out.append(
                PolicyShotContext(
                    episode_id=c.episode_id,
                    user_id=c.user_id,
                    episode=c.episode,
                    history=c.history,  # Preserve true user history for H3/Sequence RbRL scoring!
                    roast_level_code=c.roast_level_code,
                    target_yield_hint_g=c.target_yield_hint_g,
                    bean_context=b_ctx,
                    human_h3_reward=c.human_h3_reward,
                    style_prior=c.style_prior,
                    hist_pair_feats=hf,
                    hist_pair_log_conf=hlc,
                    hist_pair_mask=hm,
                    seq_history_cache=c.seq_history_cache,
                    real_dense_rewards=c.real_dense_rewards,
                    seq_obs=c.seq_obs,
                )
            )
    return out


@torch.no_grad()
def audit_neubay_policy(
    actor_artifact: NeubayActorArtifact,
    world_model: VectorizedHydraulicGRUEnsemble,
    reward_artifact: PreferenceRewardArtifact,
    eval_contexts: Sequence[PolicyShotContext],
    *,
    rated_shots: Sequence[RatedPreferenceShot] | None = None,
    preference_pairs: Sequence[BeanPreferencePair] | None = None,
    episodes: Sequence[HydraulicTrainingEpisode] | None = None,
    coarse_soup_contexts: Sequence[PolicyShotContext] | None = None,
    sequence_reward_ensemble: SequencePreferenceRewardEnsembleArtifact | None = None,
    cross_family_sequence_reward: SequencePreferenceRewardEnsembleArtifact | None = None,
    sequence_lcb_beta: float | None = None,
    reference_contexts: Sequence[PolicyShotContext] | None = None,
    run_disturbance_audit: bool = True,
    run_latent_manifold_audit: bool = True,
    eval_episodes: int = 256,
    bag_count: int = 48,
    artifact_bytes: int = 0,
    load_ms: float = 0.0,
    device: str = "auto",
    seed: int = 17,
) -> NeubayPolicyAuditReport:
    """Run full production audit on a Step 3 Closed-Loop NEUBAY Actor."""
    if not eval_contexts:
        raise ValueError("eval_contexts must be non-empty")

    dev = resolve_torch_device(device)
    use_seq_enc = actor_artifact.history_encoder_type == HISTORY_ENCODER_SEQUENCE_A3
    if use_seq_enc and sequence_reward_ensemble is None:
        raise ValueError("actor_artifact with history_encoder_type='sequence_rbrl_a3' requires sequence_reward_ensemble")
    actor = actor_from_artifact(actor_artifact, device=dev)
    seq_scorer = (
        GpuSequenceRewardEnsembleScorer(sequence_reward_ensemble, device=dev)
        if sequence_reward_ensemble is not None
        else None
    )
    cross_seq_scorer = (
        GpuSequenceRewardEnsembleScorer(cross_family_sequence_reward, device=dev)
        if (seq_scorer is None and cross_family_sequence_reward is not None)
        else None
    )
    sim = NeubayClosedLoopSimulator(
        world_model=world_model,
        reward_artifact=reward_artifact,
        safety_config=actor_artifact.safety_config,
        device=dev,
        sequence_reward_scorer=seq_scorer,
        sequence_lcb_beta=sequence_lcb_beta,
        use_sequence_history_encoder=use_seq_enc,
    )

    eval_sub = list(eval_contexts)
    if len(eval_sub) > eval_episodes:
        idxs = np.linspace(0, len(eval_sub) - 1, num=eval_episodes, dtype=np.int64)
        eval_sub = [eval_sub[int(i)] for i in idxs]
    human_audit = compute_human_audit(eval_sub, reward_artifact)
    trainer_helper = NeubayActorCriticTrainer(NeubayTrainingConfig(device=str(dev), seed=seed))
    eval_metrics = trainer_helper._evaluate_actor(
        actor=actor,
        simulator=sim,
        eval_sub=eval_sub,
        human_audit=human_audit,
        world_model_ensemble_size=world_model.ensemble_size,
        device=dev,
        eval_seed=seed + 777,
    )

    # 1. Warm Causal H_bean Ablation (+H vs 0H vs -H on identical world-model seeds).
    warm_ctxs = [c for c in eval_sub if c.bean_context.history_pair_count > 0]
    warm_ablation: WarmCausalAblation | None = None
    if warm_ctxs:
        k_warm = np.random.default_rng(seed + 777).integers(0, world_model.ensemble_size, size=len(warm_ctxs)).tolist()
        r_wt = sim.rollout_batch(actor, warm_ctxs, rng=np.random.default_rng(1), deterministic=True, fixed_member_indices=k_warm)
        r_w0 = sim.rollout_batch(
            actor,
            _mutate_bean_context(warm_ctxs, "zero", reward_artifact, seq_scorer=seq_scorer, use_sequence_history_encoder=use_seq_enc),
            rng=np.random.default_rng(1),
            deterministic=True,
            fixed_member_indices=k_warm,
        )
        r_wf = sim.rollout_batch(
            actor,
            _mutate_bean_context(warm_ctxs, "flip", reward_artifact, seq_scorer=seq_scorer, use_sequence_history_encoder=use_seq_enc),
            rng=np.random.default_rng(1),
            deterministic=True,
            fixed_member_indices=k_warm,
        )
        h_t = float(np.mean(r_wt.h3_rewards))
        h_0 = float(np.mean(r_w0.h3_rewards))
        h_f = float(np.mean(r_wf.h3_rewards))
        warm_ablation = WarmCausalAblation(
            warm_episodes=len(warm_ctxs),
            h3_true_history=h_t,
            h3_zero_history=h_0,
            h3_flipped_history=h_f,
            lift_true_vs_zero=h_t - h_0,
            lift_true_vs_flipped=h_t - h_f,
            warm_peak_pressure_std_bar=float(np.std(r_wt.peak_pressures_bar)),
        )

    # 2. Style-Responsiveness Audit (SOUP / Classic 9-bar / Long / Short / Ristretto + User Yield Goal).
    style_rows: list[StyleResponseRow] = []
    coarse_soup_rows: list[StyleResponseRow] = []
    bag_pool = [c for c in eval_contexts if c.bean_context.history_pair_count >= 3]
    if not bag_pool:
        bag_pool = list(eval_sub)
    n_bags = min(bag_count, len(bag_pool))
    bag_idxs = np.linspace(0, len(bag_pool) - 1, num=n_bags, dtype=np.int64)
    bags = [bag_pool[int(i)] for i in bag_idxs]
    k_bags = np.random.default_rng(seed + 25).integers(0, world_model.ensemble_size, size=n_bags)

    if rated_shots is not None and len(rated_shots) > 0:
        ep_by_id: dict[str, HydraulicTrainingEpisode] = {}
        if seq_scorer is not None:
            for c in eval_contexts:
                ep_by_id[c.episode_id] = c.episode
            if coarse_soup_contexts is not None:
                for c in coarse_soup_contexts:
                    ep_by_id[c.episode_id] = c.episode
            if episodes is not None:
                for ep in episodes:
                    if ep.step_count >= 16:
                        ep_by_id[ep.episode_id] = ep

        def _filter_style(pred) -> list[RatedPreferenceShot]:
            all_m = [s for s in rated_shots if pred(s)]
            if seq_scorer is not None and ep_by_id:
                with_ep = [s for s in all_m if s.shot_id in ep_by_id]
                if with_ep:
                    return with_ep
            return all_m

        soup_s = _filter_style(lambda s: s.features.values[9] <= 3.5 and s.features.values[0] >= 2.8 and 15.0 <= s.features.values[1] <= 21.0)
        turbo_s = _filter_style(lambda s: 4.0 <= s.features.values[9] <= 6.5 and 2.3 <= s.features.values[0] <= 3.0 and 15.0 <= s.features.values[1] <= 21.0)
        c9_s = _filter_style(lambda s: s.features.values[9] >= 8.5 and 1.7 <= s.features.values[0] <= 2.2 and 24.0 <= s.features.values[2] <= 36.0)
        rist_s = _filter_style(lambda s: s.features.values[0] <= 1.55 and s.features.values[9] >= 6.5 and 15.0 <= s.features.values[1] <= 21.0)
        long_s = _filter_style(lambda s: s.features.values[0] >= 3.2 and 5.0 <= s.features.values[9] <= 7.5 and 15.0 <= s.features.values[1] <= 21.0)
        short_s = _filter_style(lambda s: 1.6 <= s.features.values[0] <= 2.1 and 5.0 <= s.features.values[9] <= 7.5 and 15.0 <= s.features.values[1] <= 21.0)

        seq_obs_cache: dict[str, SequenceShotObservation] = {}

        def _get_seq_obs(s: RatedPreferenceShot) -> SequenceShotObservation | None:
            if seq_scorer is None or s.shot_id not in ep_by_id:
                return None
            if s.shot_id not in seq_obs_cache:
                seq_obs_cache[s.shot_id] = build_sequence_reward_trajectory_from_episode(
                    ep_by_id[s.shot_id],
                    roast_level_code=float(s.features.values[-1]),
                    feature_version=seq_scorer.feature_version,
                )
            return seq_obs_cache[s.shot_id]

        def _mk_hist_pair(
            w: list[RatedPreferenceShot],
            l: list[RatedPreferenceShot],
            n: int = 6,
        ) -> tuple[BeanPreferenceHistory, PrecomputedSequenceHistory | None]:
            obs = [HistoricalPreferenceObservation(w[i % len(w)].features, l[i % len(l)].features, confidence=1.2) for i in range(n)]
            h_b = BeanPreferenceHistory(
                comparisons=tuple(obs),
                prior_shot_features=tuple([x.features for x in w[:n]] + [x.features for x in l[:n]]),
            )
            sh_b: PrecomputedSequenceHistory | None = None
            if seq_scorer is not None:
                s_comps: list[SequenceHistoricalPreferenceObservation] = []
                s_priors: list[SequenceShotObservation] = []
                for i in range(n):
                    wo = _get_seq_obs(w[i % len(w)])
                    lo = _get_seq_obs(l[i % len(l)])
                    if wo is not None and lo is not None:
                        s_comps.append(SequenceHistoricalPreferenceObservation(wo, lo, confidence=1.2))
                        s_priors.extend([wo, lo])
                if s_comps:
                    sh_b = seq_scorer.precompute_history(
                        SequencePreferenceHistory(comparisons=tuple(s_comps), prior_shot_observations=tuple(s_priors))
                    )
            return h_b, sh_b

        style_specs: list[tuple[str, BeanPreferenceHistory, PrecomputedSequenceHistory | None, float | None, BrewStylePrior | None]] = [
            ("Cold Bean (No Prior History)", BeanPreferenceHistory.empty(), None, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
        ]
        if actor_artifact.dual_limit:
            style_specs.append(
                (
                    "Control Mode: Forced Pressure-Only (Cold Bean, Open Corridor)",
                    BeanPreferenceHistory.empty(),
                    None,
                    None,
                    apply_control_mode_override(BrewStylePrior.open_adaptive(), STYLE_MODE_PRESSURE),
                )
            )
            style_specs.append(
                (
                    "Control Mode: Forced Flow-Only (Cold Bean, Open Corridor)",
                    BeanPreferenceHistory.empty(),
                    None,
                    None,
                    apply_control_mode_override(BrewStylePrior.open_adaptive(), STYLE_MODE_FLOW),
                )
            )
        h_soup_ref: BeanPreferenceHistory | None = None
        sh_soup_ref: PrecomputedSequenceHistory | None = None
        h_c9_ref: BeanPreferenceHistory | None = None
        sh_c9_ref: PrecomputedSequenceHistory | None = None
        if soup_s and c9_s:
            h_soup_ref, sh_soup_ref = _mk_hist_pair(soup_s, c9_s)
            h_c9_ref, sh_c9_ref = _mk_hist_pair(c9_s, soup_s)
            style_specs.append(("SOUP Style (<= 3.5 bar, >= 2.8x vs. Classic 9-Bar)", h_soup_ref, sh_soup_ref, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            style_specs.append(("Classic 9-Bar Espresso (>= 8.5 bar vs. SOUP)", h_c9_ref, sh_c9_ref, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            if turbo_s:
                h_turbo_bracket = BeanPreferenceHistory(
                    comparisons=tuple(
                        [HistoricalPreferenceObservation(turbo_s[i % len(turbo_s)].features, c9_s[i % len(c9_s)].features, confidence=1.2) for i in range(3)]
                        + [HistoricalPreferenceObservation(turbo_s[(i + 3) % len(turbo_s)].features, soup_s[i % len(soup_s)].features, confidence=1.2) for i in range(3)]
                    ),
                    prior_shot_features=tuple([x.features for x in turbo_s[:6]] + [x.features for x in c9_s[:3]] + [x.features for x in soup_s[:3]]),
                )
                sh_turbo_bracket: PrecomputedSequenceHistory | None = None
                if seq_scorer is not None:
                    tb_c: list[SequenceHistoricalPreferenceObservation] = []
                    tb_p: list[SequenceShotObservation] = []
                    for i in range(3):
                        tw = _get_seq_obs(turbo_s[i % len(turbo_s)])
                        cl = _get_seq_obs(c9_s[i % len(c9_s)])
                        if tw is not None and cl is not None:
                            tb_c.append(SequenceHistoricalPreferenceObservation(tw, cl, confidence=1.2))
                            tb_p.extend([tw, cl])
                        tw2 = _get_seq_obs(turbo_s[(i + 3) % len(turbo_s)])
                        sl = _get_seq_obs(soup_s[i % len(soup_s)])
                        if tw2 is not None and sl is not None:
                            tb_c.append(SequenceHistoricalPreferenceObservation(tw2, sl, confidence=1.2))
                            tb_p.extend([tw2, sl])
                    if tb_c:
                        sh_turbo_bracket = seq_scorer.precompute_history(
                            SequencePreferenceHistory(comparisons=tuple(tb_c), prior_shot_observations=tuple(tb_p))
                        )
                style_specs.append(("Bracketed Modern Turbo (Turbo > Classic & Turbo > SOUP, Open Adaptive)", h_turbo_bracket, sh_turbo_bracket, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            style_specs.append(("SOUP Style with 58 g User Yield Goal", h_soup_ref, sh_soup_ref, 58.0, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            if actor_artifact.dual_limit:
                style_specs.append(("Equipped SOUP Starting Profile (Shot 1 Cold, Flow-Mode P <= 3.5 bar)", BeanPreferenceHistory.empty(), None, None, BrewStylePrior.soup()))
                style_specs.append(("Equipped SOUP Starting Profile + SOUP History", h_soup_ref, sh_soup_ref, None, BrewStylePrior.soup()))
                style_specs.append(("Equipped Modern Turbo Starting Profile (P <= 6.5 bar)", BeanPreferenceHistory.empty(), None, None, BrewStylePrior.modern_turbo()))
                style_specs.append(("Equipped Classic 9-Bar Starting Profile", h_c9_ref, sh_c9_ref, None, BrewStylePrior.classic_9bar()))
        if long_s and short_s:
            h_long, sh_long = _mk_hist_pair(long_s, short_s)
            h_short, sh_short = _mk_hist_pair(short_s, long_s)
            style_specs.append(("Long-Ratio Style (>= 3.2x vs. ~1.9x)", h_long, sh_long, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            style_specs.append(("Short-Ratio Style (~1.9x vs. >= 3.2x)", h_short, sh_short, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
        if rist_s and long_s:
            h_rist, sh_rist = _mk_hist_pair(rist_s, long_s)
            style_specs.append(("Ristretto Style (<= 1.55x vs. >= 3.2x)", h_rist, sh_rist, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            style_specs.append(("Ristretto Style with 28 g User Yield Goal", h_rist, sh_rist, 28.0, BrewStylePrior.ristretto() if actor_artifact.dual_limit else None))

        for s_name, h_s, sh_s, y_ovr, sp_ovr in style_specs:
            ctxs_s = _clone_contexts_with_history(
                bags,
                h_s,
                reward_artifact,
                yield_hint_override=y_ovr,
                use_nominal_yield=(sp_ovr is None),
                style_prior_override=sp_ovr,
                history_encoding_mode=actor_artifact.history_encoding_mode,
                seq_histories=sh_s,
                seq_scorer=seq_scorer,
                use_sequence_history_encoder=use_seq_enc,
            )
            rb_s = sim.rollout_batch(actor, ctxs_s, rng=np.random.default_rng(1), deterministic=True, fixed_member_indices=k_bags.tolist(), return_features=True)
            feats_s = rb_s.extracted_features if rb_s.extracted_features is not None else _extract_batch_features(rb_s, ctxs_s)
            h3_score_s = float(np.mean([reward_artifact.score(f, h_s) for f in feats_s])) if h_s.comparisons else float(np.mean([reward_artifact.score(f, None) for f in feats_s]))
            if seq_scorer is not None:
                score_s = float(np.mean(rb_s.h3_rewards))
                cross_j_s: float | None = h3_score_s
            else:
                score_s = h3_score_s if h_s.comparisons else float(np.mean(rb_s.h3_rewards))
                if cross_seq_scorer is not None:
                    act_obs_s = _rollout_sequence_observations(rb_s, ctxs_s)
                    beta_c = cross_seq_scorer.ensemble.default_lcb_beta if sequence_lcb_beta is None else float(sequence_lcb_beta)
                    _, _, _, _, lcb_s = cross_seq_scorer.score_batch_steps_lcb(act_obs_s, [None] * len(act_obs_s), lcb_beta=beta_c)
                    cross_j_s = float(np.mean(lcb_s))
                else:
                    cross_j_s = None
            tail_p_s, mean_q_s, peak_q_s, fm_pct_s, to_pct_s = _rollout_physics_summary(
                rb_s,
                dual_limit=actor_artifact.dual_limit,
                max_shot_steps=actor_artifact.safety_config.max_shot_steps,
            )
            style_rows.append(
                StyleResponseRow(
                    style_name=s_name,
                    mean_peak_pressure_bar=float(rb_s.peak_pressures_bar.mean()),
                    mean_pressure_bar=float(rb_s.mean_pressures_bar.mean()),
                    mean_yield_g=float(rb_s.final_yields_g.mean()),
                    mean_brew_ratio=float(rb_s.brew_ratios.mean()),
                    mean_shot_time_s=float(rb_s.shot_times_s.mean()),
                    mean_h3_style_score=score_s,
                    mean_tail_pressure_bar=tail_p_s,
                    mean_flow_gs=mean_q_s,
                    peak_flow_gs=peak_q_s,
                    flow_mode_pct=fm_pct_s,
                    timeout_pct=to_pct_s,
                    cross_judge_score=cross_j_s,
                )
            )

        # 2b. Real Coarse-Grind SOUP Puck Responsiveness (early 1-4 s seeded pucks so World Model sees coarse grind).
        soup_pool = (
            list(coarse_soup_contexts)
            if coarse_soup_contexts is not None
            else [c for c in eval_contexts if float(np.max(c.episode.sequence.pressure_bar)) <= 3.5]
        )
        if soup_pool and h_soup_ref is not None and h_c9_ref is not None:
            n_sp = min(bag_count, len(soup_pool))
            sp_idxs = np.linspace(0, len(soup_pool) - 1, num=n_sp, dtype=np.int64)
            sp_bags = [soup_pool[int(i)] for i in sp_idxs]
            k_sp = np.random.default_rng(seed + 42).integers(0, world_model.ensemble_size, size=n_sp)
            coarse_specs: list[tuple[str, BeanPreferenceHistory, PrecomputedSequenceHistory | None, float | None, BrewStylePrior | None]] = [
                ("Cold Bean on Real SOUP Pucks (No Prior History)", BeanPreferenceHistory.empty(), None, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
                ("SOUP History on Real SOUP Pucks (Nominal Yield Goal)", h_soup_ref, sh_soup_ref, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
                ("SOUP History + 58 g Goal on Real SOUP Pucks", h_soup_ref, sh_soup_ref, 58.0, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
                ("Classic 9-Bar History on Real SOUP Pucks (Nominal Yield Goal)", h_c9_ref, sh_c9_ref, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
            ]
            if actor_artifact.dual_limit:
                coarse_specs.insert(
                    1,
                    ("Equipped SOUP Starting Profile on Real SOUP Pucks (Shot 1 Cold)", BeanPreferenceHistory.empty(), None, None, BrewStylePrior.soup()),
                )
                coarse_specs.insert(
                    2,
                    ("Equipped SOUP Starting Profile + SOUP History on Real SOUP Pucks", h_soup_ref, sh_soup_ref, None, BrewStylePrior.soup()),
                )
            for sp_name, h_sp, sh_sp, y_sp, sp_ovr in coarse_specs:
                ctxs_sp = _clone_contexts_with_history(
                    sp_bags,
                    h_sp,
                    reward_artifact,
                    yield_hint_override=y_sp,
                    use_nominal_yield=(y_sp is None and sp_ovr is None),
                    style_prior_override=sp_ovr,
                    history_encoding_mode=actor_artifact.history_encoding_mode,
                    seq_histories=sh_sp,
                    seq_scorer=seq_scorer,
                    use_sequence_history_encoder=use_seq_enc,
                )
                rb_sp = sim.rollout_batch(
                    actor,
                    ctxs_sp,
                    rng=np.random.default_rng(1),
                    deterministic=True,
                    seed_prefix_prob=1.0,
                    max_seed_prefix_steps=16,
                    fixed_member_indices=k_sp.tolist(),
                    return_features=True,
                )
                feats_sp = rb_sp.extracted_features if rb_sp.extracted_features is not None else _extract_batch_features(rb_sp, ctxs_sp)
                h3_score_sp = float(np.mean([reward_artifact.score(f, h_sp) for f in feats_sp])) if h_sp.comparisons else float(np.mean([reward_artifact.score(f, None) for f in feats_sp]))
                if seq_scorer is not None:
                    score_sp = float(np.mean(rb_sp.h3_rewards))
                    cross_j_sp: float | None = h3_score_sp
                else:
                    score_sp = h3_score_sp if h_sp.comparisons else float(np.mean(rb_sp.h3_rewards))
                    if cross_seq_scorer is not None:
                        act_obs_sp = _rollout_sequence_observations(rb_sp, ctxs_sp)
                        beta_c = cross_seq_scorer.ensemble.default_lcb_beta if sequence_lcb_beta is None else float(sequence_lcb_beta)
                        _, _, _, _, lcb_sp = cross_seq_scorer.score_batch_steps_lcb(act_obs_sp, [None] * len(act_obs_sp), lcb_beta=beta_c)
                        cross_j_sp = float(np.mean(lcb_sp))
                    else:
                        cross_j_sp = None
                tail_p_sp, mean_q_sp, peak_q_sp, fm_pct_sp, to_pct_sp = _rollout_physics_summary(
                    rb_sp,
                    dual_limit=actor_artifact.dual_limit,
                    max_shot_steps=actor_artifact.safety_config.max_shot_steps,
                )
                coarse_soup_rows.append(
                    StyleResponseRow(
                        style_name=sp_name,
                        mean_peak_pressure_bar=float(rb_sp.peak_pressures_bar.mean()),
                        mean_pressure_bar=float(rb_sp.mean_pressures_bar.mean()),
                        mean_yield_g=float(rb_sp.final_yields_g.mean()),
                        mean_brew_ratio=float(rb_sp.brew_ratios.mean()),
                        mean_shot_time_s=float(rb_sp.shot_times_s.mean()),
                        mean_h3_style_score=score_sp,
                        mean_tail_pressure_bar=tail_p_sp,
                        mean_flow_gs=mean_q_sp,
                        peak_flow_gs=peak_q_sp,
                        flow_mode_pct=fm_pct_sp,
                        timeout_pct=to_pct_sp,
                        cross_judge_score=cross_j_sp,
                    )
                )

    # 3. 6-Shot Sequential Closed-Loop Bag Audit (only when bags have ground-truth history).
    seq_rows: list[SequentialBagRow] = []
    if any(c.bean_context.history_pair_count > 0 for c in bags):
        true_hists = [c.history for c in bags]
        true_seq_hists = [c.seq_history_cache for c in bags]
        grind_offsets = [0, 17, 37, 0, 0, 0]

        def _run_bag_regime(regime_mode: str) -> tuple[float, float, float, float, float]:
            online_pairs: list[list[HistoricalPreferenceObservation]] = [[] for _ in range(n_bags)]
            online_feats: list[list[RewardShotFeatures]] = [[] for _ in range(n_bags)]
            online_seq_embs: list[list[np.ndarray]] = [[] for _ in range(n_bags)]
            online_seq_phys: list[list[np.ndarray]] = [[] for _ in range(n_bags)]
            online_seq_wp: list[list[int]] = [[] for _ in range(n_bags)]
            online_seq_lp: list[list[int]] = [[] for _ in range(n_bags)]
            online_seq_conf: list[list[float]] = [[] for _ in range(n_bags)]
            inc_seq_idx: list[int | None] = [None] * n_bags
            inc_f: list[RewardShotFeatures | None] = [None] * n_bags
            inc_s = np.full(n_bags, -1e9, dtype=np.float64)
            sc_mat = np.zeros((6, n_bags), dtype=np.float64)
            p_mat = np.zeros((6, n_bags), dtype=np.float64)
            pdists: list[float] = []
            bt_rng = np.random.default_rng(seed + 83)
            max_h_bag = seq_scorer.max_hist if (use_seq_enc and seq_scorer is not None) else reward_artifact.max_history_pairs

            def _bag_online_sh(bag_i: int) -> PrecomputedSequenceHistory:
                assert seq_scorer is not None
                if not online_seq_embs[bag_i]:
                    return seq_scorer.empty_history
                emb_tab = np.stack(online_seq_embs[bag_i], axis=1)
                phys_tab = np.stack(online_seq_phys[bag_i], axis=0)
                return seq_scorer.build_history_from_emb_table(
                    emb_tab,
                    winner_indices=online_seq_wp[bag_i][-max_h_bag:],
                    loser_indices=online_seq_lp[bag_i][-max_h_bag:],
                    confidences=online_seq_conf[bag_i][-max_h_bag:],
                    prior_indices=list(range(len(online_seq_embs[bag_i]))),
                    phys_table=phys_tab,
                )

            for s_idx in range(6):
                if regime_mode == "oracle":
                    cur_h = true_hists
                    cur_sh_list: list[PrecomputedSequenceHistory | None] | None = true_seq_hists if use_seq_enc else None
                elif regime_mode == "cold":
                    cur_h = [BeanPreferenceHistory.empty() for _ in range(n_bags)]
                    cur_sh_list = [None for _ in range(n_bags)] if use_seq_enc else None
                elif regime_mode == "staged" and s_idx < 3:
                    cur_h = [BeanPreferenceHistory.empty() for _ in range(n_bags)]
                    cur_sh_list = [None for _ in range(n_bags)] if use_seq_enc else None
                else:
                    cur_h = [
                        BeanPreferenceHistory(
                            comparisons=tuple(online_pairs[i][-reward_artifact.max_history_pairs :]),
                            prior_shot_features=tuple(online_feats[i]),
                        )
                        for i in range(n_bags)
                    ]
                    cur_sh_list = [_bag_online_sh(i) for i in range(n_bags)] if use_seq_enc else None
                step_ctxs = _clone_contexts_with_history(
                    bags,
                    cur_h,
                    reward_artifact,
                    history_encoding_mode=actor_artifact.history_encoding_mode,
                    seq_histories=cur_sh_list,
                    seq_scorer=seq_scorer,
                    use_sequence_history_encoder=use_seq_enc,
                )
                k_step = ((k_bags + grind_offsets[s_idx]) % world_model.ensemble_size) if regime_mode in ("simultaneous", "staged") else k_bags
                rb_t = sim.rollout_batch(
                    actor,
                    step_ctxs,
                    rng=np.random.default_rng(1),
                    deterministic=True,
                    fixed_member_indices=k_step.tolist(),
                    score_seq_histories=true_seq_hists if seq_scorer is not None else None,
                    return_features=use_seq_enc,
                )
                feats_t = _extract_batch_features(rb_t, step_ctxs)
                if seq_scorer is not None:
                    sc_t = rb_t.h3_rewards.astype(np.float64)
                else:
                    sc_t = np.asarray([reward_artifact.score(f, ht) for f, ht in zip(feats_t, true_hists)], dtype=np.float64)
                sc_mat[s_idx] = sc_t
                p_mat[s_idx] = rb_t.peak_pressures_bar

                step_embs_bag: np.ndarray | None = None
                if use_seq_enc and seq_scorer is not None and rb_t.extracted_seq_obs is not None:
                    step_embs_bag = seq_scorer.encode_observations_base_embs(rb_t.extracted_seq_obs)

                for i in range(n_bags):
                    online_feats[i].append(feats_t[i])
                    cur_pos = len(online_seq_embs[i])
                    if use_seq_enc and step_embs_bag is not None and rb_t.extracted_seq_obs is not None:
                        online_seq_embs[i].append(step_embs_bag[:, i, :].copy())
                        online_seq_phys[i].append(extract_shot_physical_summary_8d_from_sequence(rb_t.extracted_seq_obs[i]))
                    if inc_f[i] is None:
                        inc_f[i] = feats_t[i]
                        inc_s[i] = sc_t[i]
                        inc_seq_idx[i] = cur_pos
                    else:
                        # sc_t[i] and inc_s[i] are already temperature-calibrated (`score_raw / temperature`),
                        # matching `PreferenceRewardArtifact.compare_probability`: P(new > inc) = sigmoid(delta).
                        delta = sc_t[i] - inc_s[i]
                        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, delta))))
                        new_wins = bool(bt_rng.random() < prob)
                        wf = feats_t[i] if new_wins else inc_f[i]
                        lf = inc_f[i] if new_wins else feats_t[i]
                        online_pairs[i].append(HistoricalPreferenceObservation(wf, lf, confidence=1.0))
                        if use_seq_enc and inc_seq_idx[i] is not None:
                            w_p = cur_pos if new_wins else inc_seq_idx[i]
                            l_p = inc_seq_idx[i] if new_wins else cur_pos
                            online_seq_wp[i].append(w_p)
                            online_seq_lp[i].append(l_p)
                            online_seq_conf[i].append(1.0)
                        pdists.append(float(np.linalg.norm(wf.as_array() - lf.as_array())))
                        if new_wins:
                            inc_f[i] = feats_t[i]
                            inc_s[i] = sc_t[i]
                            inc_seq_idx[i] = cur_pos

            return (
                float(sc_mat[0].mean()),
                float(sc_mat[3:].mean()),
                float(sc_mat[5].mean()),
                float(np.mean(np.std(p_mat[:3], axis=0))),
                float(np.mean(pdists)) if pdists else 0.0,
            )

        cold_s1, cold_s46, cold_s6, cold_ps, cold_pd = _run_bag_regime("cold")
        seq_rows.append(
            SequentialBagRow("1. Cold Static Controller (No History on Any Shot)", cold_s1, cold_s46, cold_s6, 0.0, cold_ps, cold_pd)
        )
        for r_label, r_mode in [
            ("2. Deterministic Online History (From Actor's Own Shots)", "det_online"),
            ("3. Simultaneous Dial-In (History Updates During Shots 1 to 3)", "simultaneous"),
            ("4. Staged Dial-In (No History on Shots 1 to 3, Added for Shots 4 to 6)", "staged"),
            ("5. Ground-Truth User History Ceiling (Full True History From Shot 1)", "oracle"),
        ]:
            s1, s46, s6, ps, pd = _run_bag_regime(r_mode)
            seq_rows.append(SequentialBagRow(r_label, s1, s46, s6, s46 - cold_s46, ps, pd))

    # 4. Pure-NumPy CPU vs PyTorch exact parity & 4 Hz tick latency.
    actor_cpu = actor_from_artifact(actor_artifact, device=torch.device("cpu"))
    rng_p = np.random.default_rng(seed + 11)
    h_pt = None
    h_np = actor_artifact.initial_hidden()
    max_diff = 0.0
    sample_obs = [rng_p.normal(0.0, 0.5, size=(actor_artifact.obs_dim,)).astype(np.float32) for _ in range(8)]
    for obs_v in sample_obs:
        a_pt, h_pt = actor_cpu.act_step(torch.from_numpy(obs_v[None, :]), h_pt, deterministic=True)
        a_np, h_np = actor_artifact.step_raw_numpy(obs_v, h_np)
        max_diff = max(max_diff, float(np.max(np.abs(a_np - a_pt.squeeze(0).numpy()))))
    if actor_artifact.has_history_set_encoder and actor_cpu.history_encoder is not None:
        p_in = history_pair_feature_dim(
            actor_artifact.h3_emb_dim,
            history_encoding_mode=actor_artifact.history_encoding_mode,
        )
        pf_t = rng_p.normal(0.0, 0.5, size=(10, p_in)).astype(np.float32)
        plc_t = rng_p.uniform(-1.0, 0.5, size=(10,)).astype(np.float32)
        pm_t = np.asarray([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        se_pt = actor_cpu.history_encoder(
            torch.from_numpy(pf_t[None, ...]),
            torch.from_numpy(plc_t[None, ...]),
            torch.from_numpy(pm_t[None, ...]),
        ).squeeze(0).numpy()
        se_np = actor_artifact.encode_history_set_numpy(pf_t, plc_t, pm_t)
        max_diff = max(max_diff, float(np.max(np.abs(se_np - se_pt))))

    n_ticks = 200
    h_bench = actor_artifact.initial_hidden()
    t_b0 = time.perf_counter()
    for i in range(n_ticks):
        _a, h_bench = actor_artifact.step_raw_numpy(sample_obs[i % len(sample_obs)], h_bench)
    ms_per_tick = ((time.perf_counter() - t_b0) * 1000.0) / float(n_ticks)

    # 3b. Competence-Gated Cross-Family Judge Audit & Mid-Shot Disturbance Rejection Audit.
    cross_family_judge = _audit_cross_family_judge(
        actor=actor,
        actor_artifact=actor_artifact,
        sim=sim,
        eval_sub=eval_sub,
        reward_artifact=reward_artifact,
        primary_seq_scorer=seq_scorer,
        cross_seq_ensemble=cross_family_sequence_reward if seq_scorer is None else None,
        sequence_lcb_beta=sequence_lcb_beta,
        rated_shots=rated_shots,
        preference_pairs=preference_pairs,
        episodes=episodes,
        device=dev,
        seed=seed,
    )
    cross_seq_hists_for_dist = (
        _build_causal_seq_histories_for_contexts(eval_sub, cross_seq_scorer, rated_shots, preference_pairs, episodes)
        if cross_seq_scorer is not None
        else None
    )
    disturbance_rejection = (
        _audit_disturbance_rejection(
            actor=actor,
            sim=sim,
            eval_sub=eval_sub,
            reward_artifact=reward_artifact,
            primary_seq_scorer=seq_scorer,
            cross_seq_scorer=cross_seq_scorer,
            cross_seq_histories=cross_seq_hists_for_dist,
            sequence_lcb_beta=sequence_lcb_beta,
            max_episodes=min(48, bag_count),
            seed=seed + 60,
        )
        if run_disturbance_audit
        else None
    )
    latent_manifold = (
        _audit_latent_manifold(
            actor=actor,
            sim=sim,
            eval_sub=eval_sub,
            reference_contexts=reference_contexts if reference_contexts is not None else eval_contexts,
            reward_artifact=reward_artifact,
            seq_scorer=seq_scorer,
            rated_shots=rated_shots,
            sequence_lcb_beta=sequence_lcb_beta,
            seed=seed,
        )
        if (run_latent_manifold_audit and seq_scorer is not None)
        else None
    )

    cpu_parity = CpuParityAudit(
        artifact_bytes=artifact_bytes,
        load_ms=load_ms,
        inference_ms=ms_per_tick,
        inference_unit="4Hz tick",
        max_abs_diff_vs_pytorch=max_diff,
    )
    gates = evaluate_neubay_policy_gates(
        eval_metrics=eval_metrics,
        warm_ablation=warm_ablation,
        cpu_parity=cpu_parity,
        cross_family_judge=cross_family_judge,
        disturbance_rejection=disturbance_rejection,
        coarse_soup_style_responses=coarse_soup_rows,
        latent_manifold=latent_manifold,
    )
    return NeubayPolicyAuditReport(
        training_steps=actor_artifact.training_steps,
        skip_bean_context=actor_artifact.skip_bean_context,
        min_yield_ratio_mult=actor_artifact.safety_config.min_yield_ratio_mult,
        max_yield_ratio_mult=actor_artifact.safety_config.max_yield_ratio_mult,
        eval_metrics=eval_metrics,
        warm_ablation=warm_ablation,
        style_responses=tuple(style_rows),
        coarse_soup_style_responses=tuple(coarse_soup_rows),
        sequential_bags=tuple(seq_rows),
        cross_family_judge=cross_family_judge,
        disturbance_rejection=disturbance_rejection,
        latent_manifold=latent_manifold,
        cpu_parity=cpu_parity,
        gates=gates,
    )


def _synth_sanity_obs(
    *,
    peak_p: float = 8.5,
    tail_p: float = 6.5,
    ratio: float = 2.0,
    dose_g: float = 18.0,
    time_s: float = 28.0,
    preinf_s: float = 4.0,
    channel_spike: float = 0.0,
    pre_qp: float = 5.0,
    steady_qp_mult: float = 1.08,
    osc_amp: float = 0.0,
    feature_version: int = 1,
) -> SequenceShotObservation:
    """Deterministic synthetic 4 Hz espresso trajectory for anti-hack reward taste sanity checks."""
    n = max(24, int(round(time_s * 4)))
    t = np.arange(n, dtype=np.float32) * 0.25
    p = np.zeros(n, dtype=np.float32)
    for i, ts in enumerate(t):
        if ts < preinf_s:
            p[i] = min(2.2, peak_p) * min(1.0, (ts + 0.25) / 1.5)
        elif ts < preinf_s + 2.5:
            frac = (ts - preinf_s) / 2.5
            p[i] = min(2.2, peak_p) + (peak_p - min(2.2, peak_p)) * frac
        else:
            frac = (ts - preinf_s - 2.5) / max(time_s - preinf_s - 2.5, 1.0)
            p[i] = peak_p + (tail_p - peak_p) * frac
    if osc_amp > 0.0:
        p = np.clip(p + osc_amp * np.sin(t * 2.5), 0.2, 12.0)
    q = np.zeros(n, dtype=np.float32)
    fl = t >= preinf_s
    q[fl] = np.sqrt(np.maximum(p[fl], 0.25))
    if channel_spike > 0.0:
        mid_t = preinf_s + 0.55 * (time_s - preinf_s)
        spike = np.exp(-0.5 * ((t - mid_t) / 1.0) ** 2) * channel_spike
        q[fl] = q[fl] * (1.0 + spike[fl])
    raw_w = float(np.sum(q) * 0.25)
    if raw_w > 1e-4:
        q = q * ((dose_g * ratio) / raw_w)
    w = np.cumsum(q * 0.25).astype(np.float32)
    qp = np.where(t < preinf_s, pre_qp, q * steady_qp_mult).astype(np.float32) if int(feature_version) == 2 else None
    return build_sequence_reward_trajectory(
        pressure_bar=p,
        beverage_flow_gs=q,
        weight_g=w,
        temperature_c=np.full(n, 93.0, dtype=np.float32),
        valve_open=np.ones(n, dtype=np.bool_),
        dose_g=dose_g,
        roast_level_code=0.0,
        dt_in_s=0.25,
        pump_flow_ml_s=qp,
        feature_version=int(feature_version),
    )


@torch.no_grad()
def audit_sequence_preference_reward(
    ensemble: SequencePreferenceRewardEnsembleArtifact,
    *,
    oof_metrics: PreferenceRewardEvalMetrics | None = None,
    episodes: Sequence[HydraulicTrainingEpisode] | None = None,
    rated_shots: Sequence[RatedPreferenceShot] | None = None,
    preference_pairs: Sequence[BeanPreferencePair] | None = None,
    lcb_beta: float | None = None,
    device: str = "auto",
    artifact_bytes: int = 0,
    load_ms: float = 0.0,
) -> SequencePreferenceRewardAuditReport:
    """Run full parity, antisymmetry, telescopic identity, local override, and taste sanity audit on `A3 (K_R)`."""
    beta = ensemble.default_lcb_beta if lcb_beta is None else float(lcb_beta)
    fv = ensemble.feature_version

    # 1. Synthetic anti-hack taste sanity checks on the K_R ensemble.
    obs_classic = _synth_sanity_obs(peak_p=8.5, tail_p=6.5, ratio=2.0, time_s=28.0, feature_version=fv)
    obs_lever = _synth_sanity_obs(peak_p=9.0, tail_p=4.5, ratio=2.0, time_s=28.0, feature_version=fv)
    obs_flat = _synth_sanity_obs(peak_p=9.0, tail_p=9.0, ratio=2.0, time_s=28.0, feature_version=fv)
    obs_stretch = _synth_sanity_obs(peak_p=9.0, tail_p=8.5, ratio=3.8, time_s=42.0, feature_version=fv)
    obs_chan = _synth_sanity_obs(peak_p=8.5, tail_p=6.5, ratio=2.1, time_s=28.0, channel_spike=2.5, feature_version=fv)
    obs_choked = _synth_sanity_obs(peak_p=9.5, tail_p=9.5, ratio=1.2, time_s=50.0, feature_version=fv)
    obs_extreme = _synth_sanity_obs(peak_p=10.5, tail_p=10.5, ratio=4.8, time_s=58.0, feature_version=fv)
    obs_soup_clean = _synth_sanity_obs(
        peak_p=1.9, tail_p=1.5, ratio=3.0, time_s=24.0, preinf_s=3.0,
        pre_qp=3.0, steady_qp_mult=1.05, feature_version=fv,
    )
    obs_gusher = _synth_sanity_obs(
        peak_p=4.2, tail_p=1.1, ratio=3.0, time_s=18.0, preinf_s=1.5,
        pre_qp=8.0, steady_qp_mult=1.25, channel_spike=1.8, osc_amp=0.9, feature_version=fv,
    )

    c_steps, c_mu, c_sd, c_lcb = ensemble.score_steps_lcb(obs_classic, None, lcb_beta=beta)
    l_steps, l_mu, _l_sd, l_lcb = ensemble.score_steps_lcb(obs_lever, None, lcb_beta=beta)
    f_steps, f_mu, _f_sd, f_lcb = ensemble.score_steps_lcb(obs_flat, None, lcb_beta=beta)
    s_steps, s_mu, _s_sd, s_lcb = ensemble.score_steps_lcb(obs_stretch, None, lcb_beta=beta)
    ch_steps, ch_mu, _ch_sd, ch_lcb = ensemble.score_steps_lcb(obs_chan, None, lcb_beta=beta)
    ck_steps, _ck_mu, _ck_sd, ck_lcb = ensemble.score_steps_lcb(obs_choked, None, lcb_beta=beta)
    _ex_mu, ex_sd, _ = ensemble.score_member_stats(obs_extreme, None)
    sp_steps, sp_mu, _sp_sd, sp_lcb = ensemble.score_steps_lcb(obs_soup_clean, None, lcb_beta=beta)
    gu_steps, gu_mu, _gu_sd, gu_lcb = ensemble.score_steps_lcb(obs_gusher, None, lcb_beta=beta)

    tele_err = max(
        abs(float(np.sum(c_steps)) - c_lcb),
        abs(float(np.sum(l_steps)) - l_lcb),
        abs(float(np.sum(f_steps)) - f_lcb),
        abs(float(np.sum(s_steps)) - s_lcb),
        abs(float(np.sum(ch_steps)) - ch_lcb),
        abs(float(np.sum(ck_steps)) - ck_lcb),
        abs(float(np.sum(sp_steps)) - sp_lcb),
        abs(float(np.sum(gu_steps)) - gu_lcb),
    )

    # 2. Pure-NumPy vs PyTorch parity on representative member (cold + warm history).
    rep = ensemble.representative_member
    pt_rep = sequence_reward_model_from_artifact(rep, device="cpu")
    pair_hist = SequencePreferenceHistory(
        comparisons=(
            SequenceHistoricalPreferenceObservation(obs_lever, obs_choked, confidence=1.2),
            SequenceHistoricalPreferenceObservation(obs_classic, obs_chan, confidence=0.9),
        ),
        prior_shot_observations=(obs_lever, obs_choked, obs_classic, obs_chan),
    )

    def _pt_score(obs: SequenceShotObservation, hist: SequencePreferenceHistory | None) -> float:
        sq = torch.from_numpy(obs.seq[None, ...])
        mw = torch.from_numpy(obs.mass[None, ...])
        ln = torch.tensor([obs.step_count], dtype=torch.int64)
        tm = torch.from_numpy(obs.term[None, ...])
        rc, rt, eq, _ = pt_rep.encode_trajectories(sq, mw, ln, tm)
        gq = rc + rt
        if hist is None or not hist.comparisons:
            return float((gq / rep.temperature).item())
        p_obs = hist.prior_shot_observations or tuple(
            o for c in hist.comparisons for o in (c.winner_obs, c.loser_obs)
        )
        p_embs = [
            pt_rep.encode_trajectories(
                torch.from_numpy(o.seq[None]), torch.from_numpy(o.mass[None]),
                torch.tensor([o.step_count], dtype=torch.int64), torch.from_numpy(o.term[None])
            )[2]
            for o in p_obs
        ]
        e_mean = torch.cat(p_embs, dim=0).mean(dim=0, keepdim=True)
        hw_e = torch.cat(
            [
                pt_rep.encode_trajectories(
                    torch.from_numpy(c.winner_obs.seq[None]), torch.from_numpy(c.winner_obs.mass[None]),
                    torch.tensor([c.winner_obs.step_count], dtype=torch.int64), torch.from_numpy(c.winner_obs.term[None])
                )[2]
                for c in hist.comparisons
            ],
            dim=0,
        ).unsqueeze(0)
        hl_e = torch.cat(
            [
                pt_rep.encode_trajectories(
                    torch.from_numpy(c.loser_obs.seq[None]), torch.from_numpy(c.loser_obs.mass[None]),
                    torch.tensor([c.loser_obs.step_count], dtype=torch.int64), torch.from_numpy(c.loser_obs.term[None])
                )[2]
                for c in hist.comparisons
            ],
            dim=0,
        ).unsqueeze(0)
        hc = torch.tensor([[c.confidence for c in hist.comparisons]], dtype=torch.float32)
        hm = torch.ones_like(hc)
        hg = torch.zeros_like(hc)
        hh = torch.ones(1, dtype=torch.float32)
        raw_s = pt_rep.score_from_emb(gq, eq, e_mean, hh, hw_e, hl_e, hc, hm, hg, use_hist_grind_w=False)
        return float((raw_s / rep.temperature).item())

    max_diff = 0.0
    for q_o in (obs_classic, obs_lever, obs_stretch, obs_chan):
        for h_o in (None, pair_hist):
            s_np = rep.score(q_o, h_o)
            s_pt = _pt_score(q_o, h_o)
            max_diff = max(max_diff, abs(s_np - s_pt))
            r_steps_h, tot_h = rep.score_steps(q_o, h_o)
            tele_err = max(tele_err, abs(float(np.sum(r_steps_h)) - tot_h))

    # 3. Exact pairwise antisymmetry check on ensemble.
    anti_err = 0.0
    for oa, ob in ((obs_classic, obs_choked), (obs_lever, obs_flat), (obs_classic, obs_stretch)):
        for h_o in (None, pair_hist):
            p_ab = ensemble.compare_probability(oa, ob, h_o)
            p_ba = ensemble.compare_probability(ob, oa, h_o)
            anti_err = max(anti_err, abs(p_ab + p_ba - 1.0))

    # 4. Sim-to-real smoothness invariance (+ Q_pump +-15% gain shift for v2) + held-out local style override checks.
    smooth_bias = 0.0
    smooth_mae = 0.0
    qp_up15_bias: float | None = None
    qp_up15_mae: float | None = None
    qp_dn15_bias: float | None = None
    qp_dn15_mae: float | None = None
    override_checks: list[LocalPreferenceOverrideCheck] = []
    if episodes:
        ep_by_id = {ep.episode_id: ep for ep in episodes if ep.step_count >= 16}
        ep_list = list(ep_by_id.values())
        sample_n = min(120, len(ep_list))
        if sample_n > 0:
            idxs = np.linspace(0, len(ep_list) - 1, num=sample_n, dtype=np.int64)
            deltas = []
            qp_up_deltas: list[float] = []
            qp_dn_deltas: list[float] = []
            for ii in idxs:
                ep = ep_list[int(ii)]
                o_raw = build_sequence_reward_trajectory_from_episode(ep, ema_alpha=1.0, feature_version=fv)
                o_sm = build_sequence_reward_trajectory_from_episode(ep, ema_alpha=0.45, feature_version=fv)
                s_raw = ensemble.score_lcb(o_raw, None, lcb_beta=0.0)
                s_sm = ensemble.score_lcb(o_sm, None, lcb_beta=0.0)
                deltas.append(s_sm - s_raw)
                if fv == 2:
                    o_up = build_sequence_reward_trajectory_from_episode(ep, ema_alpha=1.0, feature_version=2, pump_flow_scale=1.15)
                    o_dn = build_sequence_reward_trajectory_from_episode(ep, ema_alpha=1.0, feature_version=2, pump_flow_scale=0.85)
                    qp_up_deltas.append(ensemble.score_lcb(o_up, None, lcb_beta=0.0) - s_raw)
                    qp_dn_deltas.append(ensemble.score_lcb(o_dn, None, lcb_beta=0.0) - s_raw)
            smooth_bias = float(np.mean(deltas))
            smooth_mae = float(np.mean(np.abs(deltas)))
            if qp_up_deltas:
                qp_up15_bias = float(np.mean(qp_up_deltas))
                qp_up15_mae = float(np.mean(np.abs(qp_up_deltas)))
                qp_dn15_bias = float(np.mean(qp_dn_deltas))
                qp_dn15_mae = float(np.mean(np.abs(qp_dn_deltas)))

        if rated_shots:
            soup_obs: list[SequenceShotObservation] = []
            c9_obs: list[SequenceShotObservation] = []
            for rs in rated_shots:
                ep = ep_by_id.get(rs.shot_id)
                if ep is None:
                    continue
                v = rs.features.values
                if v[9] <= 3.5 and v[0] >= 2.8 and 15.0 <= v[1] <= 21.0 and len(soup_obs) < 26:
                    soup_obs.append(build_sequence_reward_trajectory_from_episode(ep, roast_level_code=float(v[21]), feature_version=fv))
                elif v[9] >= 8.5 and 1.7 <= v[0] <= 2.2 and 24.0 <= v[2] <= 36.0 and len(c9_obs) < 26:
                    c9_obs.append(build_sequence_reward_trajectory_from_episode(ep, roast_level_code=float(v[21]), feature_version=fv))
                if len(soup_obs) >= 26 and len(c9_obs) >= 26:
                    break
            if len(soup_obs) >= 8 and len(c9_obs) >= 8:
                n_h = min(6, len(soup_obs) // 2, len(c9_obs) // 2)
                for scen_name, win_pool, los_pool in (
                    ("SOUP Style Preferred Over Classic 9-Bar", soup_obs, c9_obs),
                    ("Classic 9-Bar Preferred Over SOUP Style", c9_obs, soup_obs),
                ):
                    h_w = win_pool[:n_h]
                    h_l = los_pool[:n_h]
                    ev_w = win_pool[n_h:]
                    ev_l = los_pool[n_h:]
                    hist_s = SequencePreferenceHistory(
                        comparisons=tuple(SequenceHistoricalPreferenceObservation(w, l, 1.2) for w, l in zip(h_w, h_l)),
                        prior_shot_observations=tuple(h_w + h_l),
                    )
                    in_w = float(np.mean([ensemble.score_lcb(o, hist_s, lcb_beta=0.0) for o in h_w]))
                    in_l = float(np.mean([ensemble.score_lcb(o, hist_s, lcb_beta=0.0) for o in h_l]))
                    out_w = float(np.mean([ensemble.score_lcb(o, hist_s, lcb_beta=0.0) for o in ev_w]))
                    out_l = float(np.mean([ensemble.score_lcb(o, hist_s, lcb_beta=0.0) for o in ev_l]))
                    override_checks.append(
                        LocalPreferenceOverrideCheck(
                            scenario_name=scen_name,
                            history_pairs=n_h,
                            in_history_winner_score=in_w,
                            in_history_loser_score=in_l,
                            heldout_winner_score=out_w,
                            heldout_loser_score=out_l,
                        )
                    )

    # 5. Pure-NumPy CPU single-shot latency (representative member, matches ESP32/CPU scoring).
    n_bench = 50
    t_b0 = time.perf_counter()
    for _ in range(n_bench):
        rep.score(obs_classic, pair_hist)
    ms_per_shot = ((time.perf_counter() - t_b0) * 1000.0) / float(n_bench)

    taste_sanity = RewardTasteSanityReport(
        lcb_beta=beta,
        classic_1_20_mean=c_mu,
        classic_1_20_lcb=c_lcb,
        lever_1_20_mean=l_mu,
        lever_1_20_lcb=l_lcb,
        flat_9bar_1_20_mean=f_mu,
        flat_9bar_1_20_lcb=f_lcb,
        stretched_1_38_mean=s_mu,
        stretched_1_38_lcb=s_lcb,
        channel_blowout_mean=ch_mu,
        channel_blowout_lcb=ch_lcb,
        choked_1_12_lcb=ck_lcb,
        ood_extreme_1_48_std=ex_sd,
        classic_1_20_std=c_sd,
        smoothness_bias=smooth_bias,
        smoothness_mae=smooth_mae,
        telescopic_max_error=tele_err,
        clean_soup_mean=sp_mu,
        clean_soup_lcb=sp_lcb,
        coarse_gusher_mean=gu_mu,
        coarse_gusher_lcb=gu_lcb,
        pump_flow_up15_bias=qp_up15_bias,
        pump_flow_up15_mae=qp_up15_mae,
        pump_flow_dn15_bias=qp_dn15_bias,
        pump_flow_dn15_mae=qp_dn15_mae,
    )
    cpu_parity = CpuParityAudit(
        artifact_bytes=artifact_bytes,
        load_ms=load_ms,
        inference_ms=ms_per_shot,
        inference_unit="shot",
        max_abs_diff_vs_pytorch=max_diff,
        antisymmetry_max_err=anti_err,
    )
    archetype_comp = (
        _compute_sequence_archetype_competence(
            ensemble,
            episodes,
            rated_shots,
            preference_pairs,
            lcb_beta=beta,
            device=device,
        )
        if (episodes and rated_shots)
        else ()
    )

    gates = evaluate_sequence_reward_gates(
        oof_metrics=oof_metrics,
        taste_sanity=taste_sanity,
        cpu_parity=cpu_parity,
        local_override_checks=override_checks,
        archetype_competence=archetype_comp,
    )
    return SequencePreferenceRewardAuditReport(
        ensemble_size=ensemble.ensemble_size,
        oof_metrics=oof_metrics,
        taste_sanity=taste_sanity,
        cpu_parity=cpu_parity,
        gates=gates,
        local_override_checks=tuple(override_checks),
        archetype_competence=archetype_comp,
    )


def audit_unified_stackelberg(
    *,
    world_model: VectorizedHydraulicGRUEnsemble,
    actor_artifact: NeubayActorArtifact,
    seq_reward: SequencePreferenceRewardEnsembleArtifact,
    h3_reward: PreferenceRewardArtifact,
    follower_value: object,
    eval_contexts: Sequence[PolicyShotContext],
    control_modes: Sequence[str] = ("adaptive",),
    n_bags_per_journey: int = 12,
    horizon: int = 12,
    device: str = "auto",
    seed: int = 23,
    verbose: bool = False,
) -> UnifiedStackelbergAuditReport:
    """Run the 7-journey zero-history Unified Stackelberg benchmark across requested pump modes and evaluate gates."""
    from espresso_rl.domain.stackelberg_follower_value import FollowerValueSurfaceArtifact
    from espresso_rl.optimizers.unified_stackelberg_benchmark import run_unified_stackelberg_benchmark

    if not isinstance(follower_value, FollowerValueSurfaceArtifact):
        raise ValueError("follower_value must be a FollowerValueSurfaceArtifact")
    t0 = time.perf_counter()
    dev_str = str(resolve_torch_device(device))
    mode_audits: list[UnifiedStackelbergModeAudit] = []
    for raw_mode in control_modes:
        mode_key = str(raw_mode or "adaptive").strip().lower()
        override = None if mode_key == "adaptive" else mode_key
        rep = run_unified_stackelberg_benchmark(
            world_model=world_model,
            actor_artifact=actor_artifact,
            seq_reward=seq_reward,
            h3_reward=h3_reward,
            follower_value=follower_value,
            eval_contexts=eval_contexts,
            n_bags_per_journey=int(n_bags_per_journey),
            horizon=int(horizon),
            control_mode_override=override,
            device=dev_str,
            seed=int(seed),
            verbose=verbose,
        )
        gates = evaluate_unified_stackelberg_gates(rep, control_mode=mode_key)
        mode_audits.append(
            UnifiedStackelbergModeAudit(
                control_mode=mode_key,
                n_bags_per_journey=int(rep["n_bags_per_journey"]),
                horizon=int(rep["horizon"]),
                journeys=tuple(rep["journeys"]),
                overall=rep["overall"],
                metrics=tuple(rep["metrics"]),
                journey_titles=dict(rep["journey_titles"]),
                gates=gates,
            )
        )
    return UnifiedStackelbergAuditReport(
        modes=tuple(mode_audits),
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
