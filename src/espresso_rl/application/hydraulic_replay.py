from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from espresso_rl.domain.hydraulic_control import (
    HorizonMetrics,
    HydraulicControlEnvelope,
    HydraulicReplayShot,
    HydraulicState,
    ModelReplayReport,
    SplineTrajectoryBasis,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.optimizers.gp_mpc import CemGpMpcConfig, CemGpMpcController
from espresso_rl.optimizers.hydraulic_dynamics import (
    CombinedHydraulicPredictor,
    F32,
    FixedBasisVfeNystromGP,
    HydraulicPhysicsConfig,
    Matern32FilterConfig,
    OrthogonalRffGP,
    ResidualGPConfig,
    ZeroResidualModel,
    build_feature_matrix,
    effective_compliance,
    physics_prior_log_conductance,
)
from espresso_rl.ports.hydraulic_replay import HydraulicReplayShotSource, ResidualConductanceModel


DEFAULT_HORIZON_STEPS = (4, 8, 12, 16)  # 1.0 s, 2.0 s, 3.0 s, 4.0 s at 250 ms cadence


@dataclass(frozen=True)
class ReplayEvaluationConfig:
    horizon_steps: tuple[int, ...] = DEFAULT_HORIZON_STEPS
    min_shots_per_context: int = 2
    history_ring_cap: int = 1_500
    nystrom_novelty_threshold: float = 0.03
    evaluation_stride: int = 2
    causal_flow_smooth_window: int = 3
    min_active_pressure_bar: float = 1.5
    min_active_weight_g: float = 0.5
    min_active_flow_g_s: float = 0.15


@dataclass(frozen=True)
class ClosedLoopScenarioResult:
    scenario_name: str
    open_loop_flow_rmse_g_s: float
    mpc_flow_rmse_g_s: float
    open_loop_peak_flow_g_s: float
    mpc_peak_flow_g_s: float
    open_loop_final_weight_g: float
    mpc_final_weight_g: float
    bounds_violations: int
    slew_violations: int


def _causal_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=F32)
    if window <= 1 or len(arr) == 0:
        return arr.copy()
    out = np.empty_like(arr, dtype=F32)
    for idx in range(len(arr)):
        start = max(0, idx - window + 1)
        out[idx] = F32(np.mean(arr[start : idx + 1]))
    return out


def _gaussian_nll(err: np.ndarray, std: np.ndarray) -> float:
    safe_std = np.maximum(np.asarray(std, dtype=np.float64), 1e-3)
    e = np.asarray(err, dtype=np.float64)
    return float(np.mean(0.5 * np.log(2.0 * math.pi * safe_std * safe_std) + 0.5 * (e / safe_std) ** 2))


def evaluate_model_causal_replay(
    shots: Sequence[HydraulicReplayShot],
    *,
    model_name: str,
    residual_factory: Callable[[], ResidualConductanceModel],
    enable_live_filter: bool = True,
    physics_config: HydraulicPhysicsConfig | None = None,
    live_filter_config: Matern32FilterConfig | None = None,
    replay_config: ReplayEvaluationConfig | None = None,
) -> ModelReplayReport:
    """Run strictly causal leave-future-shot-out replay across bean/grinder contexts."""
    phys_cfg = physics_config or HydraulicPhysicsConfig()
    live_cfg = live_filter_config or Matern32FilterConfig()
    cfg = replay_config or ReplayEvaluationConfig()
    max_h = max(cfg.horizon_steps)
    dt_s = phys_cfg.dt_s

    # Partition strictly by physics context (bean + grinder); hydraulics are taste-agnostic.
    groups: dict[tuple[str, str], list[HydraulicReplayShot]] = {}
    for shot in shots:
        groups.setdefault(shot.physics_context_key, []).append(shot)

    errs: dict[int, dict[str, list[float]]] = {
        h: {
            "p_err": [],
            "p_std": [],
            "q_err": [],
            "q_std": [],
            "w_err": [],
        }
        for h in cfg.horizon_steps
    }

    evaluated_shots = 0
    evaluated_contexts = 0
    total_non_finite = 0
    total_cholesky_fallbacks = 0
    peak_basis_size = 0
    ops_samples: list[float] = []

    for _, group_shots in sorted(groups.items()):
        ordered = sorted(group_shots, key=lambda item: (item.timestamp, item.shot_id))
        if len(ordered) < cfg.min_shots_per_context:
            continue
        evaluated_contexts += 1

        residual_model = residual_factory()
        predictor = CombinedHydraulicPredictor(
            residual_model,
            physics_config=phys_cfg,
            live_filter_config=live_cfg,
            enable_live_filter=enable_live_filter,
        )
        history_z: list[np.ndarray] = []
        history_y: list[np.ndarray] = []

        for shot_idx, shot in enumerate(ordered):
            seq = shot.sequence
            n_steps = seq.step_count
            p_arr = seq.pressure_bar.astype(F32)
            pt_arr = seq.pressure_target_bar.astype(F32)
            qp_arr = seq.pump_flow_ml_s.astype(F32)
            qt_arr = seq.pump_flow_target_ml_s.astype(F32)
            qb_arr = seq.beverage_flow_g_s.astype(F32)
            qb_smooth = _causal_moving_average(qb_arr, cfg.causal_flow_smooth_window)
            w_arr = np.maximum(seq.weight_g.astype(F32), F32(0.0))
            mode_arr = seq.pump_target_mode
            valve_arr = seq.valve_open
            v_in_arr = np.cumsum(np.maximum(qp_arr, F32(0.0)) * F32(dt_s), dtype=F32)

            active_mask = (
                (valve_arr == 1)
                & (p_arr >= F32(cfg.min_active_pressure_bar))
                & (w_arr >= F32(cfg.min_active_weight_g))
                & (qb_smooth >= F32(cfg.min_active_flow_g_s))
            )

            predictor.reset_shot()
            score_this_shot = shot_idx >= 1
            if score_this_shot:
                evaluated_shots += 1

            for t in range(n_steps):
                predictor.observe_tick(
                    pressure_bar=float(p_arr[t]),
                    beverage_flow_g_s=float(qb_smooth[t]),
                    water_pumped_ml=float(v_in_arr[t]),
                    relative_grind_steps=shot.relative_grind_steps,
                    dose_in_g=shot.dose_in_g,
                    active_for_estimation=bool(active_mask[t]),
                )

                if not score_this_shot or not active_mask[t]:
                    continue
                if t % cfg.evaluation_stride != 0:
                    continue
                remaining = n_steps - 1 - t
                if remaining < min(cfg.horizon_steps):
                    continue

                roll_h = min(max_h, remaining)
                state = HydraulicState(
                    elapsed_s=t * dt_s,
                    pressure_bar=float(p_arr[t]),
                    pump_flow_ml_s=float(qp_arr[t]),
                    beverage_flow_g_s=float(qb_smooth[t]),
                    water_pumped_ml=float(v_in_arr[t]),
                    weight_g=float(w_arr[t]),
                    pump_target_mode=int(mode_arr[t]),
                    live_offset=float(predictor.live_filter.mean[0]) if enable_live_filter else 0.0,
                    live_rate=float(predictor.live_filter.mean[1]) if enable_live_filter else 0.0,
                    live_cov_00=float(predictor.live_filter.cov[0, 0]) if enable_live_filter else 0.0,
                    live_cov_01=float(predictor.live_filter.cov[0, 1]) if enable_live_filter else 0.0,
                    live_cov_11=float(predictor.live_filter.cov[1, 1]) if enable_live_filter else 0.0,
                )
                pred = predictor.rollout(
                    state,
                    mode_arr[t + 1 : t + 1 + roll_h],
                    pt_arr[t + 1 : t + 1 + roll_h],
                    qt_arr[t + 1 : t + 1 + roll_h],
                    relative_grind_steps=shot.relative_grind_steps,
                    dose_in_g=shot.dose_in_g,
                    propagate_uncertainty=True,
                )
                m = residual_model.basis_size
                peak_basis_size = max(peak_basis_size, m)
                # Approximate float32 FLOPs per prediction tick (kernel + triangular solve + 2x2 KF).
                ops_samples.append(float(m * m + 12 * m + 64))

                for h in cfg.horizon_steps:
                    if h > roll_h:
                        continue
                    target_idx = t + h
                    if valve_arr[target_idx] != 1:
                        continue
                    errs[h]["p_err"].append(float(pred.pressure_bar[h - 1] - p_arr[target_idx]))
                    errs[h]["p_std"].append(float(pred.pressure_std_bar[h - 1]))
                    errs[h]["q_err"].append(float(pred.beverage_flow_g_s[h - 1] - qb_arr[target_idx]))
                    errs[h]["q_std"].append(float(pred.beverage_flow_std_g_s[h - 1]))
                    errs[h]["w_err"].append(float(pred.weight_g[h - 1] - w_arr[target_idx]))

            # Post-shot causal update of cross-shot bean model (strictly after scoring shot_idx).
            predictor.update_bev_to_pump_ratio(qp_arr, qb_smooth, active_mask)
            if np.any(active_mask):
                z_shot = build_feature_matrix(
                    v_in_arr[active_mask],
                    p_arr[active_mask],
                    shot.relative_grind_steps,
                    shot.dose_in_g,
                )
                m_phys = physics_prior_log_conductance(shot.relative_grind_steps, shot.dose_in_g, phys_cfg)
                y_shot = (
                    np.log(
                        np.maximum(qb_smooth[active_mask], F32(0.05))
                        / np.sqrt(np.maximum(p_arr[active_mask], F32(0.1)))
                    )
                    - F32(m_phys)
                ).astype(F32)
                noise_var = phys_cfg.obs_log_conductance_noise_std**2

                history_z.append(z_shot)
                history_y.append(y_shot)
                all_z = np.vstack(history_z)
                all_y = np.concatenate(history_y)
                if len(all_y) > cfg.history_ring_cap:
                    all_z = all_z[-cfg.history_ring_cap :]
                    all_y = all_y[-cfg.history_ring_cap :]
                    history_z = [all_z]
                    history_y = [all_y]

                if isinstance(residual_model, FixedBasisVfeNystromGP):
                    novelty = residual_model.max_novelty(z_shot)
                    if shot_idx < 3 or novelty > cfg.nystrom_novelty_threshold:
                        residual_model.refresh_from_history(all_z, all_y, noise_var)
                    else:
                        residual_model.update_from_shot(z_shot, y_shot, noise_var)
                else:
                    residual_model.update_from_shot(z_shot, y_shot, noise_var)

            peak_basis_size = max(peak_basis_size, residual_model.basis_size)

        total_non_finite += predictor.non_finite_count
        total_cholesky_fallbacks += residual_model.cholesky_fallback_count

    horizon_reports: list[HorizonMetrics] = []
    for h in cfg.horizon_steps:
        bucket = errs[h]
        n = len(bucket["p_err"])
        if n == 0:
            horizon_reports.append(
                HorizonMetrics(
                    horizon_s=h * dt_s,
                    sample_count=0,
                    pressure_rmse_bar=0.0,
                    pressure_mae_bar=0.0,
                    flow_rmse_g_s=0.0,
                    flow_mae_g_s=0.0,
                    weight_rmse_g=0.0,
                    weight_mae_g=0.0,
                    flow_coverage_95=0.0,
                    pressure_coverage_95=0.0,
                    flow_nll=0.0,
                    pressure_nll=0.0,
                )
            )
            continue
        p_e = np.asarray(bucket["p_err"], dtype=np.float64)
        p_s = np.asarray(bucket["p_std"], dtype=np.float64)
        q_e = np.asarray(bucket["q_err"], dtype=np.float64)
        q_s = np.asarray(bucket["q_std"], dtype=np.float64)
        w_e = np.asarray(bucket["w_err"], dtype=np.float64)
        horizon_reports.append(
            HorizonMetrics(
                horizon_s=h * dt_s,
                sample_count=n,
                pressure_rmse_bar=float(np.sqrt(np.mean(p_e * p_e))),
                pressure_mae_bar=float(np.mean(np.abs(p_e))),
                flow_rmse_g_s=float(np.sqrt(np.mean(q_e * q_e))),
                flow_mae_g_s=float(np.mean(np.abs(q_e))),
                weight_rmse_g=float(np.sqrt(np.mean(w_e * w_e))),
                weight_mae_g=float(np.mean(np.abs(w_e))),
                flow_coverage_95=float(np.mean(np.abs(q_e) <= 1.96 * q_s)),
                pressure_coverage_95=float(np.mean(np.abs(p_e) <= 1.96 * p_s)),
                flow_nll=_gaussian_nll(q_e, q_s),
                pressure_nll=_gaussian_nll(p_e, p_s),
            )
        )

    return ModelReplayReport(
        model_name=model_name,
        shot_count_evaluated=evaluated_shots,
        context_count=evaluated_contexts,
        horizons=tuple(horizon_reports),
        non_finite_count=total_non_finite,
        cholesky_fallback_count=total_cholesky_fallbacks,
        mean_update_ops_per_tick=float(np.mean(ops_samples)) if ops_samples else 0.0,
        peak_basis_size=peak_basis_size,
    )


def run_phase1_model_comparison(
    source: HydraulicReplayShotSource,
    *,
    gp_config: ResidualGPConfig | None = None,
    physics_config: HydraulicPhysicsConfig | None = None,
    live_filter_config: Matern32FilterConfig | None = None,
    replay_config: ReplayEvaluationConfig | None = None,
) -> tuple[ModelReplayReport, ...]:
    """Compare Physics-Only, Physics+KF, ORF-RFF+KF, and VFE Nyström+KF."""
    shots = list(source.list_replay_shots())
    gp_cfg = gp_config or ResidualGPConfig()
    variants: tuple[tuple[str, Callable[[], ResidualConductanceModel], bool], ...] = (
        ("physics_only", ZeroResidualModel, False),
        ("physics_plus_matern32_kf", ZeroResidualModel, True),
        ("physics_plus_orf_rff_m64_kf", lambda: OrthogonalRffGP(gp_cfg), True),
        ("physics_plus_vfe_nystrom_m64_kf", lambda: FixedBasisVfeNystromGP(gp_cfg), True),
    )
    return tuple(
        evaluate_model_causal_replay(
            shots,
            model_name=name,
            residual_factory=factory,
            enable_live_filter=use_kf,
            physics_config=physics_config,
            live_filter_config=live_filter_config,
            replay_config=replay_config,
        )
        for name, factory, use_kf in variants
    )


def run_closed_loop_channeling_benchmark(
    *,
    mode: int = PUMP_TARGET_MODE_PRESSURE,
    delta_theta: tuple[float, float, float] = (0.0, 0.0, 0.0),
    channeling_jump: float = 0.55,
    seed: int = 17,
    cem_config: CemGpMpcConfig | None = None,
) -> ClosedLoopScenarioResult:
    """Closed-loop simulation proving Level 1 CEM GP-MPC rescues mid-shot channeling."""
    phys = HydraulicPhysicsConfig()
    envelope = HydraulicControlEnvelope()
    basis = SplineTrajectoryBasis(knot_count=3, max_abs_delta=1.0)
    rng = np.random.default_rng(seed)

    dt = phys.dt_s
    total_steps = 80  # 20 s of active brew phase
    h = cem_config.horizon_steps if cem_config is not None else 16
    active_cem_cfg = cem_config or CemGpMpcConfig(horizon_steps=h, random_seed=seed)
    target_yield = 36.0
    grind = 0.0
    dose = 18.0

    # Base schedule: declining lever pressure (mode 1) or constant flow (mode 2).
    t_grid = np.arange(total_steps + h, dtype=F32) * F32(dt)
    if mode == PUMP_TARGET_MODE_PRESSURE:
        base_p = np.linspace(8.5, 6.2, total_steps + h, dtype=F32)
        base_q = np.zeros(total_steps + h, dtype=F32)
        ref_flow = np.full(total_steps + h, F32(1.9), dtype=F32)
        scenario_name = f"pressure_lever_channeling_delta{delta_theta}"
    else:
        base_p = np.zeros(total_steps + h, dtype=F32)
        base_q = np.full(total_steps + h, F32(2.2), dtype=F32)
        ref_flow = np.full(total_steps + h, F32(1.8), dtype=F32)
        scenario_name = f"flow_lever_channeling_delta{delta_theta}"
    modes = np.full(total_steps + h, mode, dtype=np.uint8)

    def _simulate(use_mpc: bool) -> tuple[float, float, float, int, int]:
        gp = FixedBasisVfeNystromGP(ResidualGPConfig(basis_size=48, random_seed=seed))
        predictor = CombinedHydraulicPredictor(gp, physics_config=phys, enable_live_filter=True)
        mpc = CemGpMpcController(
            predictor,
            envelope=envelope,
            spline_basis=basis,
            config=active_cem_cfg,
        )
        p = 7.5 if mode == PUMP_TARGET_MODE_PRESSURE else 7.2
        q_in = 2.2
        v_in = 14.0
        w = 2.0
        prev_p_cmd = float(base_p[0])
        prev_q_cmd = float(base_q[0])

        sq_errs: list[float] = []
        peak_q = 0.0
        bounds_viol = 0
        slew_viol = 0
        m_phys = physics_prior_log_conductance(grind, dose, phys)

        for step in range(total_steps):
            # True plant: smooth erosion + sudden channeling onset at step 28 (7 s into brew).
            progress_true = min(w / target_yield, 1.0)
            channel = channeling_jump * (1.0 / (1.0 + math.exp(-(step - 28) / 2.5)))
            true_ell = m_phys + 0.12 * progress_true + channel
            true_q_bev = math.exp(true_ell) * math.sqrt(max(p, 0.1))
            noisy_q_obs = max(0.05, true_q_bev + float(rng.normal(0.0, 0.08)))

            predictor.observe_tick(
                pressure_bar=p,
                beverage_flow_g_s=noisy_q_obs,
                water_pumped_ml=v_in,
                relative_grind_steps=grind,
                dose_in_g=dose,
                active_for_estimation=True,
            )

            desired_q = float(
                basis.warp_target(
                    float(ref_flow[step]),
                    progress_true,
                    delta_theta,
                    minimum=0.2,
                    maximum=envelope.max_predicted_flow_g_s,
                )
            )
            sq_errs.append((true_q_bev - desired_q) ** 2)
            peak_q = max(peak_q, true_q_bev)

            if use_mpc:
                state = HydraulicState(
                    elapsed_s=float(t_grid[step]),
                    pressure_bar=p,
                    pump_flow_ml_s=q_in,
                    beverage_flow_g_s=noisy_q_obs,
                    water_pumped_ml=v_in,
                    weight_g=w,
                    pump_target_mode=mode,
                    live_offset=float(predictor.live_filter.mean[0]),
                    live_rate=float(predictor.live_filter.mean[1]),
                    live_cov_00=float(predictor.live_filter.cov[0, 0]),
                    live_cov_01=float(predictor.live_filter.cov[0, 1]),
                    live_cov_11=float(predictor.live_filter.cov[1, 1]),
                )
                cmd = mpc.compute_command(
                    state=state,
                    base_modes=modes[step : step + h],
                    base_pressure_targets=base_p[step : step + h],
                    base_flow_targets=base_q[step : step + h],
                    reference_beverage_flow=ref_flow[step : step + h],
                    delta_theta=delta_theta,
                    relative_grind_steps=grind,
                    dose_in_g=dose,
                    target_yield_g=target_yield,
                    in_brew_phase=True,
                )
                p_cmd = cmd.pressure_target_bar
                q_cmd = cmd.flow_target_ml_s
                if not (envelope.min_pressure_bar <= p_cmd <= envelope.max_pressure_bar) or not (
                    envelope.min_flow_ml_s <= q_cmd <= envelope.max_flow_ml_s
                ):
                    bounds_viol += 1
                if step > 0:
                    if mode == PUMP_TARGET_MODE_PRESSURE and abs(p_cmd - prev_p_cmd) > envelope.max_pressure_slew_bar_s * dt + 1e-4:
                        slew_viol += 1
                    if mode == PUMP_TARGET_MODE_FLOW and abs(q_cmd - prev_q_cmd) > envelope.max_flow_slew_ml_s2 * dt + 1e-4:
                        slew_viol += 1
                prev_p_cmd, prev_q_cmd = p_cmd, q_cmd
            else:
                p_cmd = float(base_p[step])
                q_cmd = float(base_q[step])

            # Advance true plant one step.
            c_eff = effective_compliance(v_in, phys)
            q_puck_eq = true_q_bev / phys.initial_bev_to_pump_ratio
            q_max = max(0.5, phys.pump_q0_ml_s - phys.pump_slope_ml_s_per_bar * p)
            if mode == PUMP_TARGET_MODE_PRESSURE:
                q_in = float(np.clip(q_puck_eq + c_eff * (p_cmd - p) / phys.pressure_track_tau_s, 0.0, q_max))
            else:
                q_in = float(np.clip(q_in + phys.flow_track_alpha * (q_cmd - q_in), 0.0, q_max))
            p = float(np.clip(p + ((q_in - q_puck_eq) / c_eff) * dt, 0.1, 15.0))
            v_in += q_in * dt
            w += math.exp(true_ell) * math.sqrt(max(p, 0.1)) * dt
            if w >= target_yield:
                break

        return float(np.sqrt(np.mean(sq_errs))), peak_q, w, bounds_viol, slew_viol

    ol_rmse, ol_peak, ol_w, _, _ = _simulate(use_mpc=False)
    mpc_rmse, mpc_peak, mpc_w, b_viol, s_viol = _simulate(use_mpc=True)
    return ClosedLoopScenarioResult(
        scenario_name=scenario_name,
        open_loop_flow_rmse_g_s=ol_rmse,
        mpc_flow_rmse_g_s=mpc_rmse,
        open_loop_peak_flow_g_s=ol_peak,
        mpc_peak_flow_g_s=mpc_peak,
        open_loop_final_weight_g=ol_w,
        mpc_final_weight_g=mpc_w,
        bounds_violations=b_viol,
        slew_violations=s_viol,
    )
