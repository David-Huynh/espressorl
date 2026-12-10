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
    CpuParityAudit,
    LocalPreferenceOverrideCheck,
    NeubayPolicyAuditReport,
    PreferenceRewardAuditReport,
    SequentialBagRow,
    StyleResponseRow,
    WarmCausalAblation,
    WorldModelAuditReport,
    WorldModelHorizonBucket,
    WorldModelRegimeBucket,
    evaluate_neubay_policy_gates,
    evaluate_preference_reward_gates,
    evaluate_world_model_gates,
)
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODING_DEEPSETS,
    HISTORY_ENCODING_LEGACY,
    BeanTasteContext,
    BrewStylePrior,
    NeubayActorArtifact,
    NeubayPolicyEvalMetrics,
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

    # Constant 2.5 bar Pressure-Mode command tracking & fixed-puck 3/6/9 bar Darcy sweep (from shot start).
    low_cmd_peak: float | None = None
    low_cmd_mean: float | None = None
    cf_flow_3bar: float | None = None
    cf_flow_6bar: float | None = None
    cf_flow_9bar: float | None = None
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
        cpu_parity=cpu_parity,
        gates=gates,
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

    gates = evaluate_preference_reward_gates(
        oof_metrics=metrics,
        cpu_parity=cpu_parity,
        local_override_checks=override_checks,
    )
    return PreferenceRewardAuditReport(
        oof_metrics=metrics,
        local_override_checks=tuple(override_checks),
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
) -> list[PolicyShotContext]:
    out: list[PolicyShotContext] = []
    is_single = isinstance(histories, BeanPreferenceHistory)
    for i, c in enumerate(contexts):
        h = histories if is_single else histories[i]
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
        b_ctx = build_bean_taste_context(
            reward_artifact,
            h,
            dose_in_g=dose_g,
            target_yield_hint_g=y_hint,
            roast_level_code=c.roast_level_code,
            style_prior=sp if (sp is not None or c.bean_context.has_style_prior) else None,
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
            )
        )
    return out


def _mutate_bean_context(
    contexts: Sequence[PolicyShotContext],
    mode: str,
    reward_artifact: PreferenceRewardArtifact | None = None,
) -> list[PolicyShotContext]:
    out: list[PolicyShotContext] = []
    for c in contexts:
        h_mode = c.bean_context.history_encoding_mode
        if h_mode == HISTORY_ENCODING_LEGACY:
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
                    history=c.history,  # Preserve true user history for H3 scoring!
                    roast_level_code=c.roast_level_code,
                    target_yield_hint_g=c.target_yield_hint_g,
                    bean_context=b_ctx,
                    human_h3_reward=c.human_h3_reward,
                    style_prior=c.style_prior,
                    hist_pair_feats=hf,
                    hist_pair_log_conf=hlc,
                    hist_pair_mask=hm,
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
    coarse_soup_contexts: Sequence[PolicyShotContext] | None = None,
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
    actor = actor_from_artifact(actor_artifact, device=dev)
    sim = NeubayClosedLoopSimulator(
        world_model=world_model,
        reward_artifact=reward_artifact,
        safety_config=actor_artifact.safety_config,
        device=dev,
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
        r_w0 = sim.rollout_batch(actor, _mutate_bean_context(warm_ctxs, "zero", reward_artifact), rng=np.random.default_rng(1), deterministic=True, fixed_member_indices=k_warm)
        r_wf = sim.rollout_batch(actor, _mutate_bean_context(warm_ctxs, "flip", reward_artifact), rng=np.random.default_rng(1), deterministic=True, fixed_member_indices=k_warm)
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
        soup_f = [s.features for s in rated_shots if s.features.values[9] <= 3.5 and s.features.values[0] >= 2.8 and 15.0 <= s.features.values[1] <= 21.0]
        turbo_f = [s.features for s in rated_shots if 4.0 <= s.features.values[9] <= 6.5 and 2.3 <= s.features.values[0] <= 3.0 and 15.0 <= s.features.values[1] <= 21.0]
        c9_f = [s.features for s in rated_shots if s.features.values[9] >= 8.5 and 1.7 <= s.features.values[0] <= 2.2 and 24.0 <= s.features.values[2] <= 36.0]
        rist_f = [s.features for s in rated_shots if s.features.values[0] <= 1.55 and s.features.values[9] >= 6.5 and 15.0 <= s.features.values[1] <= 21.0]
        long_f = [s.features for s in rated_shots if s.features.values[0] >= 3.2 and 5.0 <= s.features.values[9] <= 7.5 and 15.0 <= s.features.values[1] <= 21.0]
        short_f = [s.features for s in rated_shots if 1.6 <= s.features.values[0] <= 2.1 and 5.0 <= s.features.values[9] <= 7.5 and 15.0 <= s.features.values[1] <= 21.0]

        def _mk_hist(w: list[RewardShotFeatures], l: list[RewardShotFeatures], n: int = 6) -> BeanPreferenceHistory:
            obs = [HistoricalPreferenceObservation(w[i % len(w)], l[i % len(l)], confidence=1.2) for i in range(n)]
            return BeanPreferenceHistory(comparisons=tuple(obs), prior_shot_features=tuple(w[:n] + l[:n]))

        style_specs: list[tuple[str, BeanPreferenceHistory, float | None, BrewStylePrior | None]] = [
            ("Cold Bean (No Prior History)", BeanPreferenceHistory.empty(), None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
        ]
        h_soup_ref: BeanPreferenceHistory | None = None
        h_c9_ref: BeanPreferenceHistory | None = None
        if soup_f and c9_f:
            h_soup_ref = _mk_hist(soup_f, c9_f)
            h_c9_ref = _mk_hist(c9_f, soup_f)
            style_specs.append(("SOUP Style (<= 3.5 bar, >= 2.8x vs. Classic 9-Bar)", h_soup_ref, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            style_specs.append(("Classic 9-Bar Espresso (>= 8.5 bar vs. SOUP)", h_c9_ref, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            if turbo_f:
                h_turbo_bracket = BeanPreferenceHistory(
                    comparisons=tuple(
                        [HistoricalPreferenceObservation(turbo_f[i % len(turbo_f)], c9_f[i % len(c9_f)], confidence=1.2) for i in range(3)]
                        + [HistoricalPreferenceObservation(turbo_f[(i + 3) % len(turbo_f)], soup_f[i % len(soup_f)], confidence=1.2) for i in range(3)]
                    ),
                    prior_shot_features=tuple(turbo_f[:6] + c9_f[:3] + soup_f[:3]),
                )
                style_specs.append(("Bracketed Modern Turbo (Turbo > Classic & Turbo > SOUP, Open Adaptive)", h_turbo_bracket, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            style_specs.append(("SOUP Style with 58 g User Yield Goal", h_soup_ref, 58.0, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            if actor_artifact.dual_limit:
                style_specs.append(("Equipped SOUP Starting Profile (Shot 1 Cold, Flow-Mode P <= 3.5 bar)", BeanPreferenceHistory.empty(), None, BrewStylePrior.soup()))
                style_specs.append(("Equipped SOUP Starting Profile + SOUP History", h_soup_ref, None, BrewStylePrior.soup()))
                style_specs.append(("Equipped Modern Turbo Starting Profile (P <= 6.5 bar)", BeanPreferenceHistory.empty(), None, BrewStylePrior.modern_turbo()))
                style_specs.append(("Equipped Classic 9-Bar Starting Profile", h_c9_ref, None, BrewStylePrior.classic_9bar()))
        if long_f and short_f:
            style_specs.append(("Long-Ratio Style (>= 3.2x vs. ~1.9x)", _mk_hist(long_f, short_f), None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            style_specs.append(("Short-Ratio Style (~1.9x vs. >= 3.2x)", _mk_hist(short_f, long_f), None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
        if rist_f and long_f:
            h_rist = _mk_hist(rist_f, long_f)
            style_specs.append(("Ristretto Style (<= 1.55x vs. >= 3.2x)", h_rist, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None))
            style_specs.append(("Ristretto Style with 28 g User Yield Goal", h_rist, 28.0, BrewStylePrior.ristretto() if actor_artifact.dual_limit else None))

        for s_name, h_s, y_ovr, sp_ovr in style_specs:
            ctxs_s = _clone_contexts_with_history(
                bags,
                h_s,
                reward_artifact,
                yield_hint_override=y_ovr,
                use_nominal_yield=(sp_ovr is None),
                style_prior_override=sp_ovr,
                history_encoding_mode=actor_artifact.history_encoding_mode,
            )
            rb_s = sim.rollout_batch(actor, ctxs_s, rng=np.random.default_rng(1), deterministic=True, fixed_member_indices=k_bags.tolist())
            feats_s = _extract_batch_features(rb_s, ctxs_s)
            score_s = float(np.mean([reward_artifact.score(f, h_s) for f in feats_s])) if h_s.comparisons else float(np.mean(rb_s.h3_rewards))
            style_rows.append(
                StyleResponseRow(
                    style_name=s_name,
                    mean_peak_pressure_bar=float(rb_s.peak_pressures_bar.mean()),
                    mean_pressure_bar=float(rb_s.mean_pressures_bar.mean()),
                    mean_yield_g=float(rb_s.final_yields_g.mean()),
                    mean_brew_ratio=float(rb_s.brew_ratios.mean()),
                    mean_shot_time_s=float(rb_s.shot_times_s.mean()),
                    mean_h3_style_score=score_s,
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
            coarse_specs: list[tuple[str, BeanPreferenceHistory, float | None, BrewStylePrior | None]] = [
                ("Cold Bean on Real SOUP Pucks (No Prior History)", BeanPreferenceHistory.empty(), None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
                ("SOUP History on Real SOUP Pucks (Nominal Yield Goal)", h_soup_ref, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
                ("SOUP History + 58 g Goal on Real SOUP Pucks", h_soup_ref, 58.0, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
                ("Classic 9-Bar History on Real SOUP Pucks (Nominal Yield Goal)", h_c9_ref, None, BrewStylePrior.open_adaptive() if actor_artifact.dual_limit else None),
            ]
            if actor_artifact.dual_limit:
                coarse_specs.insert(
                    1,
                    ("Equipped SOUP Starting Profile on Real SOUP Pucks (Shot 1 Cold)", BeanPreferenceHistory.empty(), None, BrewStylePrior.soup()),
                )
                coarse_specs.insert(
                    2,
                    ("Equipped SOUP Starting Profile + SOUP History on Real SOUP Pucks", h_soup_ref, None, BrewStylePrior.soup()),
                )
            for sp_name, h_sp, y_sp, sp_ovr in coarse_specs:
                ctxs_sp = _clone_contexts_with_history(
                    sp_bags,
                    h_sp,
                    reward_artifact,
                    yield_hint_override=y_sp,
                    use_nominal_yield=(y_sp is None and sp_ovr is None),
                    style_prior_override=sp_ovr,
                    history_encoding_mode=actor_artifact.history_encoding_mode,
                )
                rb_sp = sim.rollout_batch(
                    actor,
                    ctxs_sp,
                    rng=np.random.default_rng(1),
                    deterministic=True,
                    seed_prefix_prob=1.0,
                    max_seed_prefix_steps=16,
                    fixed_member_indices=k_sp.tolist(),
                )
                feats_sp = _extract_batch_features(rb_sp, ctxs_sp)
                score_sp = float(np.mean([reward_artifact.score(f, h_sp) for f in feats_sp])) if h_sp.comparisons else float(np.mean(rb_sp.h3_rewards))
                coarse_soup_rows.append(
                    StyleResponseRow(
                        style_name=sp_name,
                        mean_peak_pressure_bar=float(rb_sp.peak_pressures_bar.mean()),
                        mean_pressure_bar=float(rb_sp.mean_pressures_bar.mean()),
                        mean_yield_g=float(rb_sp.final_yields_g.mean()),
                        mean_brew_ratio=float(rb_sp.brew_ratios.mean()),
                        mean_shot_time_s=float(rb_sp.shot_times_s.mean()),
                        mean_h3_style_score=score_sp,
                    )
                )

    # 3. 6-Shot Sequential Closed-Loop Bag Audit (only when bags have ground-truth history).
    seq_rows: list[SequentialBagRow] = []
    if any(c.bean_context.history_pair_count > 0 for c in bags):
        true_hists = [c.history for c in bags]
        grind_offsets = [0, 17, 37, 0, 0, 0]

        def _run_bag_regime(regime_mode: str) -> tuple[float, float, float, float, float]:
            online_pairs: list[list[HistoricalPreferenceObservation]] = [[] for _ in range(n_bags)]
            online_feats: list[list[RewardShotFeatures]] = [[] for _ in range(n_bags)]
            inc_f: list[RewardShotFeatures | None] = [None] * n_bags
            inc_s = np.full(n_bags, -1e9, dtype=np.float64)
            sc_mat = np.zeros((6, n_bags), dtype=np.float64)
            p_mat = np.zeros((6, n_bags), dtype=np.float64)
            pdists: list[float] = []
            bt_rng = np.random.default_rng(seed + 83)

            for s_idx in range(6):
                if regime_mode == "oracle":
                    cur_h = true_hists
                elif regime_mode == "cold":
                    cur_h = [BeanPreferenceHistory.empty() for _ in range(n_bags)]
                elif regime_mode == "staged" and s_idx < 3:
                    cur_h = [BeanPreferenceHistory.empty() for _ in range(n_bags)]
                else:
                    cur_h = [
                        BeanPreferenceHistory(
                            comparisons=tuple(online_pairs[i][-reward_artifact.max_history_pairs :]),
                            prior_shot_features=tuple(online_feats[i]),
                        )
                        for i in range(n_bags)
                    ]
                step_ctxs = _clone_contexts_with_history(
                    bags,
                    cur_h,
                    reward_artifact,
                    history_encoding_mode=actor_artifact.history_encoding_mode,
                )
                k_step = ((k_bags + grind_offsets[s_idx]) % world_model.ensemble_size) if regime_mode in ("simultaneous", "staged") else k_bags
                rb_t = sim.rollout_batch(actor, step_ctxs, rng=np.random.default_rng(1), deterministic=True, fixed_member_indices=k_step.tolist())
                feats_t = _extract_batch_features(rb_t, step_ctxs)
                sc_t = np.asarray([reward_artifact.score(f, ht) for f, ht in zip(feats_t, true_hists)], dtype=np.float64)
                sc_mat[s_idx] = sc_t
                p_mat[s_idx] = rb_t.peak_pressures_bar

                for i in range(n_bags):
                    online_feats[i].append(feats_t[i])
                    if inc_f[i] is None:
                        inc_f[i] = feats_t[i]
                        inc_s[i] = sc_t[i]
                    else:
                        # sc_t[i] and inc_s[i] are already temperature-calibrated (`score_raw / temperature`),
                        # matching `PreferenceRewardArtifact.compare_probability`: P(new > inc) = sigmoid(delta).
                        delta = sc_t[i] - inc_s[i]
                        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, delta))))
                        new_wins = bool(bt_rng.random() < prob)
                        wf = feats_t[i] if new_wins else inc_f[i]
                        lf = inc_f[i] if new_wins else feats_t[i]
                        online_pairs[i].append(HistoricalPreferenceObservation(wf, lf, confidence=1.0))
                        pdists.append(float(np.linalg.norm(wf.as_array() - lf.as_array())))
                        if new_wins:
                            inc_f[i] = feats_t[i]
                            inc_s[i] = sc_t[i]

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
        cpu_parity=cpu_parity,
        gates=gates,
    )
