"""Pure domain Candidate A: 2D [grind, dose] Stackelberg Prior-Mean Bayesian Optimization core.

Deterministic, zero-PyTorch, zero-Monte-Carlo, bit-exact reference for both Python (`espressorl`)
and ESP32-S3 C++17 (`gaggiuino-gaggimate/lib/EspressoRLCore/src/StackelbergOuterOptimizer.{h,cpp}`):
  1. Assimilates chronological shot permeability observations (`log_g0`, `timestamp_s`) into the
     Time-Aware Robust Kalman Hydraulics Filter (`theta_0(t)` random walk + persistent `beta_g` +
     Huber puck-prep outlier gate + 2-shot regime-shift confirmation).
  2. Evaluates 5-point Gauss-Hermite prior mean `E[V^{pi*}(log_g0, dose, style)] - 0.35 * P(timeout)`
     over a deterministic 2D `[grind, dose]` candidate grid strictly clamped to basket bounds and
     per-shot safety step caps (gracefully falling back to Darcy target prior if `follower_value` is absent).
  3. Fits an exact Newton-Laplace local residual preference GP `delta_f(log_g0, dose)` over 3-outcome
     Probit+JND human pairwise comparisons (Huber-downweighting flagged puck-prep outliers) so local
     user preferences ALWAYS override the population prior.
  4. Locks `target_yield_g` to the anchor's yield (strictly 2D `[grind, dose]` — 3D yield search removed).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from espresso_rl.domain.cpbo import PreferenceLabel
from espresso_rl.domain.cpbo_hydraulic_prior import derive_profile_hydraulic_target
from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.domain.neubay_policy import BrewStylePrior
from espresso_rl.domain.puck_hydraulics_kalman import (
    GrinderHydraulicsPrior,
    HydraulicsObservation,
    HydraulicsUpdateDiagnostics,
    KalmanHydraulicsConfig,
    PuckHydraulicsKalmanFilter,
)
from espresso_rl.domain.stackelberg_follower_value import (
    FollowerValueSurfaceArtifact,
    build_follower_value_features,
)

# 5-point Gauss-Hermite nodes and normalized weights for Z ~ N(0, 1).
_GH5_NODES = (-2.0201828704560856, -0.9585724646138185, 0.0, 0.9585724646138185, 2.0201828704560856)
_GH5_WEIGHTS = (
    0.011257411327720689,
    0.22207592200561264,
    0.5333333333333333,
    0.22207592200561264,
    0.011257411327720689,
)


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def quantize_to_grid(val: float, lo: float, hi: float, res: float) -> float:
    clipped = min(hi, max(lo, float(val)))
    if not math.isfinite(res) or res <= 0.0:
        return clipped
    steps = math.floor(((clipped - lo) / res) + 0.5 + 1e-12)
    return min(hi, max(lo, lo + steps * res))


@dataclass(frozen=True)
class StackelbergShotPoint:
    """One chronological valid shot assimilated by Candidate A."""

    grind_step: float
    dose_g: float
    target_yield_g: float
    timestamp_s: float
    has_observed_log_g0: bool = False
    observed_log_g0: float = -0.25


@dataclass(frozen=True)
class StackelbergComparison:
    """One pairwise human preference comparison (`new_idx` vs. `anchor_idx`)."""

    new_idx: int
    anchor_idx: int
    label: PreferenceLabel


@dataclass(frozen=True)
class StackelbergStepConfig:
    """Deterministic hyperparameters for Candidate A 2D [grind, dose] BO."""

    grind_min: float = -25.0
    grind_max: float = 25.0
    grind_resolution: float = 0.5
    dose_min_g: float = 16.0
    dose_max_g: float = 20.0
    dose_resolution_g: float = 0.1
    step_direction: GrinderStepDirection = GrinderStepDirection.HIGHER_IS_FINER
    max_grind_step_uncalibrated: float = 4.0
    max_grind_step_calibrated: float = 8.0
    max_dose_step_g: float = 1.0
    grid_grind_count: int = 33
    grid_dose_count: int = 9
    timeout_penalty: float = 0.35
    explore_beta: float = 0.65
    gp_lengthscale_log_g: float = 0.75
    gp_lengthscale_dose: float = 1.35
    gp_signal_var: float = 0.45
    gp_noise_sigma: float = 0.16
    gp_jnd_gamma: float = 0.05
    laplace_max_iters: int = 18


@dataclass(frozen=True)
class StackelbergStepResult:
    """Output of one deterministic Candidate A 2D [grind, dose] BO step."""

    next_grind_step: float
    next_dose_g: float
    next_target_yield_g: float
    grind_delta_from_anchor: float
    acquisition_value: float
    predicted_log_g0: float
    predicted_log_g0_std: float
    prior_mean: float
    residual_mean: float
    residual_std: float
    used_follower_value: bool
    slope_calibrated: bool
    kalman_theta0: float
    kalman_beta_g: float
    kalman_beta_d: float
    prep_outlier_count: int
    outcome_probabilities: dict[str, float]
    point_diagnostics: tuple[HydraulicsUpdateDiagnostics | None, ...]


def fit_laplace_residual_preference_gp(
    *,
    obs_coords: np.ndarray,
    prior_means: np.ndarray,
    weighted_pairs: Sequence[tuple[int, int, PreferenceLabel, float]],
    lengthscales: tuple[float, float] = (0.75, 1.35),
    signal_var: float = 0.45,
    noise_sigma: float = 0.16,
    jnd_gamma: float = 0.05,
    max_iters: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Newton-Laplace posterior for local taste residual `delta_f ~ GP(0, K)` under 3-outcome Probit+JND.

    Returns `(alpha = K^{-1} delta_map, M_cov = K^{-1} - K^{-1} H^{-1} K^{-1}, delta_map)`.
    """
    n = int(obs_coords.shape[0])
    ls = np.asarray(lengthscales, dtype=np.float64).reshape(1, 1, 2)
    diff = (obs_coords[:, None, :] - obs_coords[None, :, :]) / ls
    K = float(signal_var) * np.exp(-0.5 * np.sum(diff * diff, axis=-1)) + 1e-5 * np.eye(n, dtype=np.float64)
    K_inv = np.linalg.inv(K)

    if not weighted_pairs:
        return np.zeros(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64), np.zeros(n, dtype=np.float64)

    delta = np.zeros(n, dtype=np.float64)
    inv_sig = 1.0 / max(0.05, math.sqrt(2.0) * float(noise_sigma))

    for _ in range(int(max_iters)):
        grad = -K_inv @ delta
        H = K_inv.copy()
        for idx_new, idx_anc, label, weight in weighted_pairs:
            if weight <= 1e-4 or idx_new == idx_anc:
                continue
            d = float((prior_means[idx_new] + delta[idx_new]) - (prior_means[idx_anc] + delta[idx_anc]))
            if label == PreferenceLabel.NEW_BETTER:
                z = (d - jnd_gamma) * inv_sig
                cdf = max(1e-9, min(1.0, _norm_cdf(z)))
                pdf = _norm_pdf(z)
                ratio = pdf / cdf
                g_d = weight * inv_sig * ratio
                h_d = weight * (inv_sig * inv_sig) * max(0.0, ratio * (ratio + z))
            elif label == PreferenceLabel.ANCHOR_BETTER:
                z = (-d - jnd_gamma) * inv_sig
                cdf = max(1e-9, min(1.0, _norm_cdf(z)))
                pdf = _norm_pdf(z)
                ratio = pdf / cdf
                g_d = -weight * inv_sig * ratio
                h_d = weight * (inv_sig * inv_sig) * max(0.0, ratio * (ratio + z))
            else:
                z1 = (jnd_gamma - d) * inv_sig
                z2 = (-jnd_gamma - d) * inv_sig
                p1 = _norm_pdf(z1)
                p2 = _norm_pdf(z2)
                prob = max(1e-9, _norm_cdf(z1) - _norm_cdf(z2))
                r = (p2 - p1) / prob
                g_d = weight * inv_sig * r
                num2 = (z1 * p1 - z2 * p2) / prob
                h_d = weight * (inv_sig * inv_sig) * max(0.0, num2 + r * r)

            grad[idx_new] += g_d
            grad[idx_anc] -= g_d
            H[idx_new, idx_new] += h_d
            H[idx_anc, idx_anc] += h_d
            H[idx_new, idx_anc] -= h_d
            H[idx_anc, idx_new] -= h_d

        H_reg = H + 1e-5 * np.eye(n, dtype=np.float64)
        step = np.linalg.solve(H_reg, grad)
        step_norm = float(np.linalg.norm(step))
        if step_norm > 1.5:
            step = step * (1.5 / step_norm)
        delta = delta + step
        if step_norm < 1e-5:
            break

    H_inv = np.linalg.inv(H + 1e-5 * np.eye(n, dtype=np.float64))
    M_cov = K_inv - K_inv @ H_inv @ K_inv
    M_cov = 0.5 * (M_cov + M_cov.T)
    alpha = K_inv @ delta
    return alpha, M_cov, delta


def _fallback_darcy_prior_utility(
    mean_log_g0: float,
    std_log_g0: float,
    dose_g: float,
    style_prior: BrewStylePrior,
) -> float:
    """Graceful BO fallback prior when `FollowerValueSurfaceArtifact` (`fv.bin`) is unavailable."""
    target = derive_profile_hydraulic_target(style_prior, dose_g=dose_g)
    if not target.is_informative:
        # Gentle centered espresso prior around typical medium logG0 = -0.30.
        t_lg = -0.30
        sig = 0.65
    else:
        t_lg = float(target.log_conductance_target)
        sig = max(0.25, float(target.log_conductance_sigma))
    err2 = (mean_log_g0 - t_lg) ** 2 + std_log_g0 ** 2
    # Heavy-tailed Student-t fallback prior: strong monotonic gradient on choked/gushing Shot 1,
    # yet sublinearly bounded so local human preferences ALWAYS override a mismatched prior.
    return float(-0.55 * math.log1p(0.5 * err2 / (sig * sig)))


def run_stackelberg_2d_bo_step(
    *,
    points: Sequence[StackelbergShotPoint],
    comparisons: Sequence[StackelbergComparison],
    anchor_index: int,
    config: StackelbergStepConfig,
    style_prior: BrewStylePrior | None = None,
    follower_value: FollowerValueSurfaceArtifact | None = None,
    grinder_prior: GrinderHydraulicsPrior | None = None,
    kalman_config: KalmanHydraulicsConfig | None = None,
    query_timestamp_s: float | None = None,
) -> StackelbergStepResult:
    """Execute one deterministic Candidate A 2D `[grind, dose]` BO proposal step.

    Works from Shot 1 (`comparisons == ()`, zero-comparison hydraulic/V^{pi*} jump) through
    full multi-comparison local taste adaptation (local preferences strictly override priors).
    """
    n = len(points)
    if n < 1:
        raise ValueError("points must contain at least one valid shot")
    if not (0 <= anchor_index < n):
        raise ValueError(f"anchor_index {anchor_index} out of range [0, {n})")
    if config.grind_max <= config.grind_min or config.dose_max_g <= config.dose_min_g:
        raise ValueError("invalid grind or dose search bounds")

    eff_style = style_prior or BrewStylePrior.open_adaptive()
    kf = PuckHydraulicsKalmanFilter(
        step_direction=config.step_direction,
        grinder_prior=grinder_prior or GrinderHydraulicsPrior(),
        config=kalman_config or KalmanHydraulicsConfig(reference_dose_g=18.0),
        reference_grind_step=points[0].grind_step,
    )

    # 1. Assimilate chronological physical observations into the Time-Aware Robust Kalman Filter.
    diags: list[HydraulicsUpdateDiagnostics | None] = []
    prep_outliers = 0
    last_ts = float(points[0].timestamp_s)
    for pt in points:
        last_ts = max(last_ts, float(pt.timestamp_s))
        if pt.has_observed_log_g0 and math.isfinite(pt.observed_log_g0):
            d = kf.update(
                HydraulicsObservation(
                    grind_step=pt.grind_step,
                    dose_g=pt.dose_g,
                    observed_log_g0=pt.observed_log_g0,
                    timestamp_s=pt.timestamp_s,
                )
            )
            diags.append(d)
            if d.is_prep_outlier:
                prep_outliers += 1
        else:
            diags.append(None)

    eval_ts = float(query_timestamp_s) if (query_timestamp_s is not None and math.isfinite(query_timestamp_s)) else last_ts
    anchor = points[anchor_index]
    last_pt = points[-1]

    # 2. Build physical coordinates & prior means for every observed shot (using Kalman prediction if logG unobserved).
    obs_lg = np.empty(n, dtype=np.float64)
    obs_dose = np.empty(n, dtype=np.float64)
    obs_priors = np.empty(n, dtype=np.float64)
    used_fv = follower_value is not None

    for i, pt in enumerate(points):
        if pt.has_observed_log_g0 and math.isfinite(pt.observed_log_g0):
            lg_i = float(pt.observed_log_g0)
        else:
            lg_i = kf.predict(pt.grind_step, pt.dose_g, timestamp_s=pt.timestamp_s).mean_log_g0
        obs_lg[i] = lg_i
        obs_dose[i] = float(pt.dose_g)
        if follower_value is not None:
            pv = follower_value.predict(log_g0=lg_i, dose_g=pt.dose_g, style_prior=eff_style)
            obs_priors[i] = float(pv.expected_reward - config.timeout_penalty * pv.timeout_prob)
        else:
            obs_priors[i] = _fallback_darcy_prior_utility(lg_i, 0.0, pt.dose_g, eff_style)

    obs_coords = np.stack([obs_lg / 0.45, (obs_dose - 18.0) / 2.0], axis=-1)

    # 3. Huber-downweight comparisons involving flagged puck-prep outliers.
    weighted_pairs: list[tuple[int, int, PreferenceLabel, float]] = []
    for cmp in comparisons:
        if not (0 <= cmp.new_idx < n and 0 <= cmp.anchor_idx < n) or cmp.new_idx == cmp.anchor_idx:
            continue
        dn = diags[cmp.new_idx]
        da = diags[cmp.anchor_idx]
        w_n = dn.huber_weight if dn is not None else 1.0
        w_a = da.huber_weight if da is not None else 1.0
        pair_w = min(w_n, w_a)
        if (dn is not None and dn.is_prep_outlier) or (da is not None and da.is_prep_outlier):
            pair_w *= 0.25
        weighted_pairs.append((cmp.new_idx, cmp.anchor_idx, cmp.label, float(pair_w)))

    alpha, M_cov, _ = fit_laplace_residual_preference_gp(
        obs_coords=obs_coords,
        prior_means=obs_priors,
        weighted_pairs=weighted_pairs,
        lengthscales=(config.gp_lengthscale_log_g, config.gp_lengthscale_dose),
        signal_var=config.gp_signal_var,
        noise_sigma=config.gp_noise_sigma,
        jnd_gamma=config.gp_jnd_gamma,
        max_iters=config.laplace_max_iters,
    )

    # 4. Build safe 2D [grind, dose] candidate grid around anchor strictly within basket & step bounds.
    g_step_cap = config.max_grind_step_calibrated if kf.slope_calibrated else config.max_grind_step_uncalibrated
    g_lo = max(config.grind_min, anchor.grind_step - g_step_cap)
    g_hi = min(config.grind_max, anchor.grind_step + g_step_cap)
    d_lo = max(config.dose_min_g, anchor.dose_g - config.max_dose_step_g)
    d_hi = min(config.dose_max_g, anchor.dose_g + config.max_dose_step_g)

    g_cnt = max(3, int(config.grid_grind_count))
    d_cnt = max(3, int(config.grid_dose_count))
    g_grid = np.linspace(g_lo, g_hi, g_cnt, dtype=np.float64)
    d_grid = np.linspace(d_lo, d_hi, d_cnt, dtype=np.float64)

    n_c = g_cnt * d_cnt
    cand_g = np.empty(n_c, dtype=np.float64)
    cand_d = np.empty(n_c, dtype=np.float64)
    cand_lg = np.empty(n_c, dtype=np.float64)
    cand_lg_std = np.empty(n_c, dtype=np.float64)
    idx = 0
    for g_val in g_grid:
        for d_val in d_grid:
            pred = kf.predict(float(g_val), float(d_val), timestamp_s=eval_ts)
            cand_g[idx] = float(g_val)
            cand_d[idx] = float(d_val)
            cand_lg[idx] = pred.mean_log_g0
            cand_lg_std[idx] = pred.epistemic_std
            idx += 1

    # 5. Evaluate 5-point Gauss-Hermite prior mean `E[V^{pi*}]` across all candidates.
    prior_m = np.zeros(n_c, dtype=np.float64)
    if follower_value is not None:
        for z_node, w_gh in zip(_GH5_NODES, _GH5_WEIGHTS):
            feats = np.stack(
                [
                    build_follower_value_features(
                        log_g0=float(cand_lg[j] + cand_lg_std[j] * z_node),
                        dose_g=float(cand_d[j]),
                        style_prior=eff_style,
                        history_dim=follower_value.history_dim,
                    )
                    for j in range(n_c)
                ],
                axis=0,
            )
            preds = follower_value.predict_batch(feats).astype(np.float64)
            prior_m += w_gh * (preds[:, 0] - config.timeout_penalty * preds[:, 2])
    else:
        for j in range(n_c):
            prior_m[j] = _fallback_darcy_prior_utility(
                float(cand_lg[j]), float(cand_lg_std[j]), float(cand_d[j]), eff_style
            )

    # 6. Local residual GP posterior mean & epistemic std at candidate physical coordinates.
    c_coords = np.stack([cand_lg / 0.45, (cand_d - 18.0) / 2.0], axis=-1)
    ls = np.array([config.gp_lengthscale_log_g, config.gp_lengthscale_dose], dtype=np.float64).reshape(1, 1, 2)
    diff = (c_coords[:, None, :] - obs_coords[None, :, :]) / ls
    K_star = float(config.gp_signal_var) * np.exp(-0.5 * np.sum(diff * diff, axis=-1))  # (n_c, n)
    res_mean = K_star @ alpha
    res_var = np.maximum(1e-6, float(config.gp_signal_var) - np.einsum("ij,jk,ik->i", K_star, M_cov, K_star))
    res_std = np.sqrt(res_var)

    post_mean = prior_m + res_mean
    beta = float(config.explore_beta) * max(0.25, 1.0 - 0.11 * max(0, n - 1))
    acq = post_mean + beta * res_std

    # Ensure Shot 1->2 moves enough to calibrate grinder slope beta_g cleanly.
    if not kf.slope_calibrated:
        min_probe = max(0.5, float(config.grind_resolution))
        acq = np.where(np.abs(cand_g - last_pt.grind_step) < min_probe, acq - 0.50, acq)

    # Mild anti-repeat nudge while still exploring (Shots 2..6).
    if n < 6:
        same = (np.abs(cand_g - anchor.grind_step) < max(0.5 * config.grind_resolution, 1e-6)) & (
            np.abs(cand_d - anchor.dose_g) < max(0.5 * config.dose_resolution_g, 1e-6)
        )
        acq = np.where(same, acq - 0.18, acq)

    best_idx = int(np.argmax(acq))
    q_grind = quantize_to_grid(float(cand_g[best_idx]), config.grind_min, config.grind_max, config.grind_resolution)
    q_dose = quantize_to_grid(float(cand_d[best_idx]), config.dose_min_g, config.dose_max_g, config.dose_resolution_g)
    # 2D [grind, dose] strictly preserves anchor target yield!
    locked_yield = float(anchor.target_yield_g)

    # Compute 3-outcome win/tie/loss probabilities for selected candidate vs. anchor.
    anc_post_mean = float(obs_priors[anchor_index] + (K_star[best_idx] * 0.0).sum())  # anchor computed directly below
    anc_diff_k = (obs_coords[anchor_index : anchor_index + 1, None, :] - obs_coords[None, :, :]) / ls
    k_anc = float(config.gp_signal_var) * np.exp(-0.5 * np.sum(anc_diff_k * anc_diff_k, axis=-1)).reshape(-1)
    anc_post_mean = float(obs_priors[anchor_index] + float(k_anc @ alpha))
    diff_mean = float(post_mean[best_idx]) - anc_post_mean
    diff_std = math.sqrt(max(1e-6, float(res_var[best_idx]) + 2.0 * (config.gp_noise_sigma ** 2)))
    p_new = _norm_cdf((diff_mean - config.gp_jnd_gamma) / diff_std)
    p_anc = _norm_cdf((-diff_mean - config.gp_jnd_gamma) / diff_std)
    p_tie = max(0.0, 1.0 - p_new - p_anc)
    norm_s = max(1e-9, p_new + p_tie + p_anc)
    probs = {
        PreferenceLabel.NEW_BETTER.value: float(p_new / norm_s),
        PreferenceLabel.TIE.value: float(p_tie / norm_s),
        PreferenceLabel.ANCHOR_BETTER.value: float(p_anc / norm_s),
    }

    return StackelbergStepResult(
        next_grind_step=q_grind,
        next_dose_g=q_dose,
        next_target_yield_g=locked_yield,
        grind_delta_from_anchor=float(q_grind - anchor.grind_step),
        acquisition_value=max(0.0, float(res_std[best_idx])),
        predicted_log_g0=float(cand_lg[best_idx]),
        predicted_log_g0_std=float(cand_lg_std[best_idx]),
        prior_mean=float(prior_m[best_idx]),
        residual_mean=float(res_mean[best_idx]),
        residual_std=float(res_std[best_idx]),
        used_follower_value=used_fv,
        slope_calibrated=kf.slope_calibrated,
        kalman_theta0=kf.theta0,
        kalman_beta_g=kf.beta_g,
        kalman_beta_d=kf.beta_d,
        prep_outlier_count=prep_outliers,
        outcome_probabilities=probs,
        point_diagnostics=tuple(diags),
    )
