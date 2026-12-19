"""Pure domain Unified Switching-Cost Block-Coordinate Stackelberg Controller.

Hexagonal Architecture (Domain Layer):
  - Deterministic, pure NumPy + standard library + domain imports only.
  - Zero PyTorch, zero adapter, zero machine-protocol, zero I/O, zero RNG dependencies
    (bit-exact reproducible reference for both Python and future C++17 `lib/EspressoRLCore`).

Unifies outer hardware dial-in `x_hw = (grind_step, dose_g)` and live profile-intent search
`u = (target_ratio, max_pressure_bar)` without a hard Stage 1 / Stage 2 gate:
  1. `UnifiedControlMode.PROFILE_LOCKED` (Use Cases 1 & 2):
     Pins `u` to the user's equipped `BrewStylePrior` (e.g. Big Sur SOUP, Classic 9-Bar, Turbo)
     and dials in `(grind_step, dose_g)` via Time-Aware Robust Kalman hydraulics + Gauss-Hermite
     `V^{pi*}` + local residual preference GP, holding hardware locked once converged until bean
     aging or preference feedback warrants an adjustment.
  2. `UnifiedControlMode.FULL_ADAPTIVE` (No hard Stage 1 / Stage 2 gate):
     Maintains one coherent additive preference GP in fixed global physical coordinates:
       f(x_hw, u) = m_unified(x_hw, u) + r_hw(log_g0, dose) + r_intent(target_ratio, max_P)
     where `m_unified` preserves full-strength hydraulic gradients (`V^{pi*}` + timeout + duration +
     flatness-adaptive Student-t Darcy anchor) for hardware moves while keeping population style
     preference gentle (`alpha_style = 0.20`) so 2-3 local taste votes effortlessly override the
     population prior.
     Enforces strict single-axis-per-shot block-coordinate switching-cost hysteresis:
       - If expected hardware gain `Delta_hw > c_hw` (either direct hydraulic gain for `u_inc`
         or unlocking a timeout-blocked preferred taste corridor `u_dream`), move ONLY `(grind, dose)`
         holding `u` fixed (zero confounding!).
       - Otherwise hold `(grind, dose)` strictly fixed (`grind_delta = 0, dose_delta = 0`) and
         move ONLY `u = (target_ratio, max_P)` using EUBO early / right after any G0-wall unlock,
         transitioning smoothly to shrinking Trust-Region / Incumbent Lock-In (no novelty ban) late.
       - Automatically engages `STYLE_MODE_FLOW` when `max_P <= flow_mode_pressure_threshold_bar`
         and provides a tight `+/- yield_corridor_half_width` yield corridor around `target_ratio * dose`.

Zero-Trust Invariants:
  - Always assimilates ACTUAL realized `(grind, dose, observed_log_g0, realized_ratio,
    realized_peak_pressure_bar, realized_flow_mode_frac)` — never assumes proposals were followed.
  - Aborted, ignored, or stale shots (`aborted_or_ignored=True`) NEVER enter the Kalman filter,
    preference GP, or incumbent state.
  - Every proposal is hard-clamped to physical safety bounds and reports `safety_clamped`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Sequence

import numpy as np

from espresso_rl.domain.cpbo import PreferenceLabel
from espresso_rl.domain.cpbo_hydraulic_prior import derive_profile_hydraulic_target
from espresso_rl.domain.hydraulic_world_model import WORLD_MODEL_PUCK_LOG_G0_RANGE
from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.domain.neubay_policy import (
    BrewStylePrior,
    STYLE_MODE_ADAPTIVE,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
    apply_control_mode_override,
)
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
from espresso_rl.domain.stackelberg_outer_core import quantize_to_grid
from espresso_rl.domain.stage2_personalization import (
    Stage2IntentPoint,
    compute_g0_feasible_intent_bounds,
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

# Fixed global physical normalization bounds for intent GP coordinates (invariant to grind shifts!).
_GLOBAL_RATIO_MIN = 1.45
_GLOBAL_RATIO_MAX = 3.70
_GLOBAL_PRESSURE_MIN = 2.50
_GLOBAL_PRESSURE_MAX = 10.20
_LOG_G0_VMAX_GRID = np.linspace(-1.25, 1.15, 11, dtype=np.float64)


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return parsed


def _norm_cdf_scalar(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_pdf_scalar(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_cdf_arr(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    t = 1.0 / (1.0 + 0.3275911 * np.abs(arr) / math.sqrt(2.0))
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf_abs = 1.0 - poly * np.exp(-0.5 * arr * arr)
    erf_val = np.where(arr >= 0.0, erf_abs, -erf_abs)
    return 0.5 * (1.0 + erf_val)


def _norm_pdf_arr(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.exp(-0.5 * arr * arr) / math.sqrt(2.0 * math.pi)


class UnifiedControlMode(str, Enum):
    """Explicit user operating mode for the Unified Stackelberg Controller."""

    PROFILE_LOCKED = "profile_locked"
    FULL_ADAPTIVE = "full_adaptive"


class UnifiedDecisionAxis(str, Enum):
    """Strict single-axis decision made for the next shot (zero multi-axis confounding)."""

    HARDWARE_GRIND_DOSE = "hardware_grind_dose"
    PROFILE_INTENT = "profile_intent"


@dataclass(frozen=True)
class UnifiedStackelbergConfig:
    """Configuration & hard hardware safety bounds for `UnifiedStackelbergController`."""

    mode: UnifiedControlMode = UnifiedControlMode.FULL_ADAPTIVE
    # Hardware safety bounds & discretization
    grind_min: float = -25.0
    grind_max: float = 25.0
    grind_resolution: float = 0.5
    dose_min_g: float = 16.0
    dose_max_g: float = 20.0
    dose_resolution_g: float = 0.1
    step_direction: GrinderStepDirection = GrinderStepDirection.HIGHER_IS_COARSER
    max_grind_step_uncalibrated: float = 4.0
    max_grind_step_calibrated: float = 8.0
    max_dose_step_g: float = 0.8
    allow_dose_optimization: bool = True
    # Profile intent safety bounds
    ratio_min: float = _GLOBAL_RATIO_MIN
    ratio_max: float = _GLOBAL_RATIO_MAX
    pressure_min_bar: float = _GLOBAL_PRESSURE_MIN
    pressure_max_bar: float = _GLOBAL_PRESSURE_MAX
    yield_min_g: float = 15.0
    yield_max_g: float = 85.0
    yield_corridor_half_width: float = 0.12
    flow_mode_pressure_threshold_bar: float = 4.2
    default_temperature_c: float = 92.5
    soup_temperature_c: float = 89.0
    control_mode_override: str | int | None = None
    # Switching-cost hysteresis & G0-wall corridor unlock
    switching_cost_hw: float = 0.18
    non_improving_hw_cooldown_mult: float = 1.35
    max_allowed_timeout_prob: float = 0.30
    timeout_penalty_weight: float = 0.65
    duration_penalty_weight: float = 0.20
    duration_soft_cap_s: float = 40.0
    population_style_prior_weight: float = 0.0
    darcy_flatness_max_weight: float = 0.30
    corridor_unlock_min_to_drop: float = 0.14
    corridor_unlock_min_p_drop_bar: float = 0.50
    corridor_unlock_min_r_intent_gain: float = 0.015
    # Intent exploration -> Trust-Region / Incumbent Lock-In schedule
    eubo_explore_shots: int = 5
    post_unlock_eubo_shots: int = 2
    exploit_lock_after_non_improve: int = 2
    tr_init_radius: float = 0.38
    tr_decay: float = 0.72
    tr_min_radius: float = 0.12
    min_shot2_norm_dist: float = 0.36
    max_shot2_norm_dist: float = 0.68
    # Additive Laplace Preference GP hyperparameters
    hw_lengthscale_log_g: float = 0.75
    hw_lengthscale_dose: float = 1.35
    hw_signal_var: float = 0.45
    intent_lengthscale_ratio: float = 0.38
    intent_lengthscale_pressure: float = 0.38
    intent_signal_var: float = 0.90
    gp_noise_sigma: float = 0.20
    gp_jnd_gamma: float = 0.04
    laplace_max_iters: int = 22
    # Deterministic candidate grid sizes
    hw_grid_grind_count: int = 25
    hw_grid_dose_count: int = 5
    intent_grid_ratio_count: int = 13
    intent_grid_pressure_count: int = 13

    def __post_init__(self) -> None:
        if not isinstance(self.mode, UnifiedControlMode):
            object.__setattr__(self, "mode", UnifiedControlMode(str(self.mode)))
        if _require_finite(self.grind_max, "grind_max") <= _require_finite(self.grind_min, "grind_min"):
            raise ValueError("grind_max must be > grind_min")
        if _require_finite(self.grind_resolution, "grind_resolution") <= 0.0:
            raise ValueError("grind_resolution must be positive")
        if _require_finite(self.dose_max_g, "dose_max_g") <= _require_finite(self.dose_min_g, "dose_min_g"):
            raise ValueError("dose_max_g must be > dose_min_g")
        if self.dose_min_g < 6.0 or self.dose_max_g > 30.0:
            raise ValueError("dose bounds out of physical range [6, 30]")
        if _require_finite(self.dose_resolution_g, "dose_resolution_g") <= 0.0:
            raise ValueError("dose_resolution_g must be positive")
        if _require_finite(self.max_grind_step_uncalibrated, "max_grind_step_uncalibrated") <= 0.0:
            raise ValueError("max_grind_step_uncalibrated must be positive")
        if _require_finite(self.max_grind_step_calibrated, "max_grind_step_calibrated") <= 0.0:
            raise ValueError("max_grind_step_calibrated must be positive")
        if _require_finite(self.max_dose_step_g, "max_dose_step_g") < 0.0:
            raise ValueError("max_dose_step_g must be non-negative")
        if not (1.2 <= _require_finite(self.ratio_min, "ratio_min") < _require_finite(self.ratio_max, "ratio_max") <= 4.2):
            raise ValueError("ratio bounds must satisfy 1.2 <= ratio_min < ratio_max <= 4.2")
        if not (1.5 <= _require_finite(self.pressure_min_bar, "pressure_min_bar") < _require_finite(self.pressure_max_bar, "pressure_max_bar") <= 10.5):
            raise ValueError("pressure bounds must satisfy 1.5 <= pressure_min_bar < pressure_max_bar <= 10.5")
        if not (10.0 <= _require_finite(self.yield_min_g, "yield_min_g") < _require_finite(self.yield_max_g, "yield_max_g") <= 120.0):
            raise ValueError("yield bounds must satisfy 10 <= yield_min_g < yield_max_g <= 120")
        if not (0.04 <= _require_finite(self.yield_corridor_half_width, "yield_corridor_half_width") <= 0.50):
            raise ValueError("yield_corridor_half_width must be in [0.04, 0.50]")
        if _require_finite(self.switching_cost_hw, "switching_cost_hw") < 0.0:
            raise ValueError("switching_cost_hw must be non-negative")
        if not (0.05 <= _require_finite(self.max_allowed_timeout_prob, "max_allowed_timeout_prob") <= 0.90):
            raise ValueError("max_allowed_timeout_prob must be in [0.05, 0.90]")
        if _require_finite(self.gp_noise_sigma, "gp_noise_sigma") <= 0.0:
            raise ValueError("gp_noise_sigma must be positive")
        if _require_finite(self.hw_signal_var, "hw_signal_var") <= 0.0 or _require_finite(self.intent_signal_var, "intent_signal_var") <= 0.0:
            raise ValueError("GP signal variances must be positive")
        if self.hw_grid_grind_count < 3 or self.hw_grid_dose_count < 1:
            raise ValueError("invalid hardware grid dimensions")
        if self.intent_grid_ratio_count < 3 or self.intent_grid_pressure_count < 3:
            raise ValueError("invalid intent grid dimensions")


@dataclass(frozen=True)
class UnifiedShotObservation:
    """Actual realized shot telemetry assimilated by `UnifiedStackelbergController` (zero-trust)."""

    shot_id: str
    timestamp_s: float
    actual_grind_step: float
    actual_dose_g: float
    observed_log_g0: float | None
    realized_ratio: float
    realized_peak_pressure_bar: float
    realized_flow_mode_frac: float = 0.0
    shot_time_s: float = 28.0
    timed_out: bool = False
    aborted_or_ignored: bool = False
    temperature_c: float = 92.5
    applied_target_ratio: float | None = None
    applied_max_pressure_bar: float | None = None

    def __post_init__(self) -> None:
        sid = str(self.shot_id).strip()
        if not sid:
            raise ValueError("shot_id must be non-empty")
        ts = _require_finite(self.timestamp_s, "timestamp_s")
        g = _require_finite(self.actual_grind_step, "actual_grind_step")
        d = _require_finite(self.actual_dose_g, "actual_dose_g")
        if not (6.0 <= d <= 30.0):
            raise ValueError(f"actual_dose_g out of physical bounds [6, 30]: {d}")
        if self.observed_log_g0 is not None:
            lg = _require_finite(self.observed_log_g0, "observed_log_g0")
            lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
            if lg < lo_g - 0.5 or lg > hi_g + 0.5:
                raise ValueError(f"observed_log_g0 out of physical bounds: {lg}")
            object.__setattr__(self, "observed_log_g0", lg)
        r = _require_finite(self.realized_ratio, "realized_ratio")
        p = _require_finite(self.realized_peak_pressure_bar, "realized_peak_pressure_bar")
        fm = _require_finite(self.realized_flow_mode_frac, "realized_flow_mode_frac")
        st = _require_finite(self.shot_time_s, "shot_time_s")
        temp = _require_finite(self.temperature_c, "temperature_c")
        if not self.aborted_or_ignored:
            if not (0.4 <= r <= 8.0):
                raise ValueError(f"realized_ratio out of physical bounds [0.4, 8.0]: {r}")
            if not (0.2 <= p <= 13.0):
                raise ValueError(f"realized_peak_pressure_bar out of physical bounds [0.2, 13.0]: {p}")
            if not (0.0 <= fm <= 1.0):
                raise ValueError(f"realized_flow_mode_frac must be in [0, 1]: {fm}")
            if not (1.0 <= st <= 180.0):
                raise ValueError(f"shot_time_s out of physical bounds [1, 180]: {st}")
            if not (70.0 <= temp <= 105.0):
                raise ValueError(f"temperature_c out of physical bounds [70, 105]: {temp}")
        object.__setattr__(self, "shot_id", sid)
        object.__setattr__(self, "timestamp_s", ts)
        object.__setattr__(self, "actual_grind_step", g)
        object.__setattr__(self, "actual_dose_g", d)
        object.__setattr__(self, "realized_ratio", r)
        object.__setattr__(self, "realized_peak_pressure_bar", p)
        object.__setattr__(self, "realized_flow_mode_frac", fm)
        object.__setattr__(self, "shot_time_s", st)
        object.__setattr__(self, "temperature_c", temp)
        if self.applied_target_ratio is not None:
            ar = _require_finite(self.applied_target_ratio, "applied_target_ratio")
            if not self.aborted_or_ignored and not (0.4 <= ar <= 8.0):
                raise ValueError(f"applied_target_ratio out of physical bounds [0.4, 8.0]: {ar}")
            object.__setattr__(self, "applied_target_ratio", ar)
        if self.applied_max_pressure_bar is not None:
            ap = _require_finite(self.applied_max_pressure_bar, "applied_max_pressure_bar")
            if not self.aborted_or_ignored and not (0.5 <= ap <= 13.0):
                raise ValueError(f"applied_max_pressure_bar out of physical bounds [0.5, 13.0]: {ap}")
            object.__setattr__(self, "applied_max_pressure_bar", ap)


@dataclass(frozen=True)
class UnifiedShotProposal:
    """Single-axis proposal emitted by `UnifiedStackelbergController` for the next shot."""

    axis: UnifiedDecisionAxis
    mode: UnifiedControlMode
    grind_step: float
    grind_delta_steps: float
    dose_g: float
    dose_delta_g: float
    intent: Stage2IntentPoint
    style_prior: BrewStylePrior
    target_yield_hint_g: float
    yield_corridor_mult: tuple[float, float]
    predicted_log_g0: float
    predicted_log_g0_std: float
    predicted_timeout_prob: float
    expected_hw_gain: float
    switching_cost: float
    triggered_corridor_unlock: bool
    acquisition_regime: str
    reason: str
    safety_clamped: bool


def unified_intent_to_style_prior(
    intent: Stage2IntentPoint,
    *,
    dose_g: float,
    flow_mode_pressure_threshold_bar: float = 4.0,
    soup_temperature_c: float = 89.0,
    control_mode_override: str | int | None = None,
    allow_flow_mode: bool = True,
) -> tuple[BrewStylePrior, float]:
    """Translate 2D `(target_ratio, max_pressure_bar)` into a SOUP-capable `BrewStylePrior` + yield hint.

    Automatically activates `STYLE_MODE_FLOW` whenever `max_pressure_bar <= flow_mode_pressure_threshold_bar`
    (and `allow_flow_mode` is True), while still respecting an explicit user `control_mode_override`.
    """
    dose = float(np.clip(_require_finite(dose_g, "dose_g"), 8.0, 28.0))
    y_hint = float(np.clip(intent.target_ratio * dose, 15.0, 85.0))
    is_low_p_flow = bool(allow_flow_mode and intent.max_pressure_bar <= float(flow_mode_pressure_threshold_bar))

    if is_low_p_flow or intent.flow_mode_bias >= 0.65:
        mode = STYLE_MODE_FLOW
        min_p = 0.5
        min_q = 1.5
        max_q = 8.0
        temp = min(float(intent.temperature_c), float(soup_temperature_c)) if is_low_p_flow else float(intent.temperature_c)
        style_id = "unified_soup_flow" if is_low_p_flow else "unified_flow_intent"
    else:
        mode = STYLE_MODE_ADAPTIVE
        min_p = 0.5 if intent.max_pressure_bar <= 5.5 else 1.0
        min_q = 0.4
        max_q = 7.5
        temp = float(intent.temperature_c)
        style_id = "unified_adaptive_intent"

    sp = BrewStylePrior(
        style_id=style_id,
        min_pressure_bar=min(min_p, max(0.5, float(intent.max_pressure_bar) - 0.8)),
        max_pressure_bar=float(intent.max_pressure_bar),
        min_flow_ml_s=min_q,
        max_flow_ml_s=max_q,
        default_brew_ratio=float(intent.target_ratio),
        primary_pump_mode=mode,
        default_temperature_c=temp,
    )
    if control_mode_override is not None:
        sp = apply_control_mode_override(sp, control_mode_override)
    return sp, y_hint


def style_prior_to_intent(
    style_prior: BrewStylePrior,
    *,
    ratio_min: float = _GLOBAL_RATIO_MIN,
    ratio_max: float = _GLOBAL_RATIO_MAX,
    pressure_min_bar: float = _GLOBAL_PRESSURE_MIN,
    pressure_max_bar: float = _GLOBAL_PRESSURE_MAX,
) -> Stage2IntentPoint:
    """Convert an equipped `BrewStylePrior` into its canonical clamped `Stage2IntentPoint`."""
    r = float(np.clip(style_prior.default_brew_ratio, ratio_min, ratio_max))
    p = float(np.clip(style_prior.max_pressure_bar, pressure_min_bar, pressure_max_bar))
    fb = 0.85 if style_prior.primary_pump_mode == STYLE_MODE_FLOW else (
        0.15 if style_prior.primary_pump_mode == STYLE_MODE_PRESSURE else 0.45
    )
    temp = float(np.clip(style_prior.default_temperature_c, 80.0, 100.0))
    return Stage2IntentPoint(
        target_ratio=round(r, 3),
        max_pressure_bar=round(p, 3),
        flow_mode_bias=round(fb, 3),
        temperature_c=round(temp, 2),
    )


def _fit_additive_laplace_preference_gp(
    *,
    hw_coords: np.ndarray,
    intent_coords: np.ndarray,
    prior_means: np.ndarray,
    weighted_pairs: Sequence[tuple[int, int, PreferenceLabel, float]],
    hw_lengthscales: tuple[float, float],
    hw_signal_var: float,
    intent_lengthscales: tuple[float, float],
    intent_signal_var: float,
    noise_sigma: float,
    jnd_gamma: float,
    max_iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Newton-Laplace posterior for additive GP `f = m + r_hw(x_hw) + r_intent(u)`.

    Kernel `K = K_hw(x_hw, x_hw') + K_intent(u, u') + eps * I`.
    Returns `(alpha = K^{-1} delta_map, post_cov = (K^{-1} + W)^{-1}, k_inv, f_map, delta_map)`.
    """
    n = int(hw_coords.shape[0])
    ls_hw = np.asarray(hw_lengthscales, dtype=np.float64).reshape(1, 1, 2)
    ls_in = np.asarray(intent_lengthscales, dtype=np.float64).reshape(1, 1, 2)

    d_hw = (hw_coords[:, None, :] - hw_coords[None, :, :]) / ls_hw
    d_in = (intent_coords[:, None, :] - intent_coords[None, :, :]) / ls_in
    k_hw = float(hw_signal_var) * np.exp(-0.5 * np.sum(d_hw * d_hw, axis=-1))
    k_in = float(intent_signal_var) * np.exp(-0.5 * np.sum(d_in * d_in, axis=-1))
    k_mat = k_hw + k_in + 1e-4 * np.eye(n, dtype=np.float64)
    k_inv = np.linalg.inv(k_mat)

    if not weighted_pairs:
        zeros = np.zeros(n, dtype=np.float64)
        return zeros, k_mat, k_inv, prior_means.copy(), zeros

    delta = np.zeros(n, dtype=np.float64)
    inv_sig = 1.0 / max(0.05, math.sqrt(2.0) * float(noise_sigma))

    for _ in range(int(max_iters)):
        grad = -k_inv @ delta
        h_mat = k_inv.copy()
        for idx_new, idx_anc, label, weight in weighted_pairs:
            if weight <= 1e-4 or idx_new == idx_anc:
                continue
            diff_f = float((prior_means[idx_new] + delta[idx_new]) - (prior_means[idx_anc] + delta[idx_anc]))
            if label == PreferenceLabel.NEW_BETTER:
                z = float(np.clip((diff_f - jnd_gamma) * inv_sig, -8.0, 8.0))
                cdf = max(1e-12, min(1.0, _norm_cdf_scalar(z)))
                pdf = _norm_pdf_scalar(z)
                ratio = pdf / cdf
                g_d = weight * inv_sig * ratio
                h_d = weight * (inv_sig * inv_sig) * max(0.0, ratio * (ratio + z))
            elif label == PreferenceLabel.ANCHOR_BETTER:
                z = float(np.clip((-diff_f - jnd_gamma) * inv_sig, -8.0, 8.0))
                cdf = max(1e-12, min(1.0, _norm_cdf_scalar(z)))
                pdf = _norm_pdf_scalar(z)
                ratio = pdf / cdf
                g_d = -weight * inv_sig * ratio
                h_d = weight * (inv_sig * inv_sig) * max(0.0, ratio * (ratio + z))
            else:
                z1 = float(np.clip((jnd_gamma - diff_f) * inv_sig, -8.0, 8.0))
                z2 = float(np.clip((-jnd_gamma - diff_f) * inv_sig, -8.0, 8.0))
                p1 = _norm_pdf_scalar(z1)
                p2 = _norm_pdf_scalar(z2)
                prob = max(1e-12, _norm_cdf_scalar(z1) - _norm_cdf_scalar(z2))
                r = (p2 - p1) / prob
                g_d = weight * inv_sig * r
                num2 = (z1 * p1 - z2 * p2) / prob
                h_d = weight * (inv_sig * inv_sig) * max(0.0, num2 + r * r)

            grad[idx_new] += g_d
            grad[idx_anc] -= g_d
            h_mat[idx_new, idx_new] += h_d
            h_mat[idx_anc, idx_anc] += h_d
            h_mat[idx_new, idx_anc] -= h_d
            h_mat[idx_anc, idx_new] -= h_d

        h_reg = h_mat + 1e-5 * np.eye(n, dtype=np.float64)
        step = np.linalg.solve(h_reg, grad)
        step_norm = float(np.linalg.norm(step))
        if step_norm > 1.5:
            step = step * (1.5 / step_norm)
        delta = delta + step
        if step_norm < 1e-5:
            break

    # Final negative log-likelihood Hessian W at delta_map for exact posterior covariance.
    h_final = k_inv.copy()
    for idx_new, idx_anc, label, weight in weighted_pairs:
        if weight <= 1e-4 or idx_new == idx_anc:
            continue
        diff_f = float((prior_means[idx_new] + delta[idx_new]) - (prior_means[idx_anc] + delta[idx_anc]))
        if label == PreferenceLabel.NEW_BETTER:
            z = float(np.clip((diff_f - jnd_gamma) * inv_sig, -8.0, 8.0))
            ratio = _norm_pdf_scalar(z) / max(1e-12, min(1.0, _norm_cdf_scalar(z)))
            h_d = weight * (inv_sig * inv_sig) * max(0.0, ratio * (ratio + z))
        elif label == PreferenceLabel.ANCHOR_BETTER:
            z = float(np.clip((-diff_f - jnd_gamma) * inv_sig, -8.0, 8.0))
            ratio = _norm_pdf_scalar(z) / max(1e-12, min(1.0, _norm_cdf_scalar(z)))
            h_d = weight * (inv_sig * inv_sig) * max(0.0, ratio * (ratio + z))
        else:
            z1 = float(np.clip((jnd_gamma - diff_f) * inv_sig, -8.0, 8.0))
            z2 = float(np.clip((-jnd_gamma - diff_f) * inv_sig, -8.0, 8.0))
            p1 = _norm_pdf_scalar(z1)
            p2 = _norm_pdf_scalar(z2)
            prob = max(1e-12, _norm_cdf_scalar(z1) - _norm_cdf_scalar(z2))
            r = (p2 - p1) / prob
            num2 = (z1 * p1 - z2 * p2) / prob
            h_d = weight * (inv_sig * inv_sig) * max(0.0, num2 + r * r)
        h_final[idx_new, idx_new] += h_d
        h_final[idx_anc, idx_anc] += h_d
        h_final[idx_new, idx_anc] -= h_d
        h_final[idx_anc, idx_new] -= h_d

    post_cov = np.linalg.inv(h_final + 1e-5 * np.eye(n, dtype=np.float64))
    post_cov = 0.5 * (post_cov + post_cov.T)
    alpha = k_inv @ delta
    f_map = prior_means + delta
    return alpha, post_cov, k_inv, f_map, delta


class UnifiedStackelbergController:
    """Unified Switching-Cost Block-Coordinate Stackelberg Controller (`PROFILE_LOCKED` & `FULL_ADAPTIVE`)."""

    def __init__(
        self,
        *,
        config: UnifiedStackelbergConfig | None = None,
        initial_grind_step: float = 0.0,
        initial_dose_g: float = 18.0,
        equipped_style_prior: BrewStylePrior | None = None,
        follower_value: FollowerValueSurfaceArtifact | None = None,
        grinder_prior: GrinderHydraulicsPrior | None = None,
        kalman_config: KalmanHydraulicsConfig | None = None,
    ) -> None:
        self.cfg = config if config is not None else UnifiedStackelbergConfig()
        init_g = _require_finite(initial_grind_step, "initial_grind_step")
        init_d = _require_finite(initial_dose_g, "initial_dose_g")
        if not (self.cfg.grind_min <= init_g <= self.cfg.grind_max):
            raise ValueError(f"initial_grind_step {init_g} outside [{self.cfg.grind_min}, {self.cfg.grind_max}]")
        if not (self.cfg.dose_min_g <= init_d <= self.cfg.dose_max_g):
            raise ValueError(f"initial_dose_g {init_d} outside [{self.cfg.dose_min_g}, {self.cfg.dose_max_g}]")

        self.initial_grind_step = init_g
        self.initial_dose_g = init_d
        self.follower_value = follower_value

        base_sp = equipped_style_prior if equipped_style_prior is not None else BrewStylePrior.open_adaptive()
        if self.cfg.control_mode_override is not None:
            base_sp = apply_control_mode_override(base_sp, self.cfg.control_mode_override)
        self.equipped_style_prior = base_sp
        self.equipped_intent = style_prior_to_intent(
            base_sp,
            ratio_min=self.cfg.ratio_min,
            ratio_max=self.cfg.ratio_max,
            pressure_min_bar=self.cfg.pressure_min_bar,
            pressure_max_bar=self.cfg.pressure_max_bar,
        )

        self.kalman = PuckHydraulicsKalmanFilter(
            step_direction=self.cfg.step_direction,
            grinder_prior=grinder_prior or GrinderHydraulicsPrior(),
            config=kalman_config or KalmanHydraulicsConfig(reference_dose_g=18.0),
            reference_grind_step=init_g,
        )

        self._observations: list[UnifiedShotObservation] = []
        self._shot_id_to_idx: dict[str, int] = {}
        self._kalman_diags: list[HydraulicsUpdateDiagnostics | None] = []
        self._comparisons: list[tuple[int, int, PreferenceLabel, float]] = []
        self._incumbent_idx: int | None = None
        self._ignored_shot_count: int = 0
        self._prep_outlier_count: int = 0
        self._last_proposal: UnifiedShotProposal | None = None
        self._last_hw_move_lost: bool = False
        self._last_unlock_want_fine_up: bool | None = None
        self._pending_post_unlock_intent_probe: bool = False
        self._pending_unlock_want_fine_up: bool | None = None
        self._post_unlock_eubo_remaining: int = 0
        self._shots_since_incumbent_change: int = 0
        self._hw_moves_proposed: int = 0
        self._intent_moves_proposed: int = 0
        # Track recently requested intent coordinates at the current hardware setting so EUBO never
        # loops on an unachievable request whose realized telemetry landed elsewhere (zero-trust!).
        self._requested_intents_at_cur_hw: list[np.ndarray] = []

        # Deterministic 2D intent grid & cached V_max / Darcy parameters per rounded dose.
        r_vals = np.linspace(self.cfg.ratio_min, self.cfg.ratio_max, self.cfg.intent_grid_ratio_count, dtype=np.float64)
        p_vals = np.linspace(
            self.cfg.pressure_min_bar,
            self.cfg.pressure_max_bar,
            self.cfg.intent_grid_pressure_count,
            dtype=np.float64,
        )
        rr, pp = np.meshgrid(r_vals, p_vals, indexing="ij")
        self._intent_grid_phys = np.stack([rr.ravel(), pp.ravel()], axis=-1)  # (M, 2): [ratio, max_P]
        self._intent_grid_objs: tuple[Stage2IntentPoint, ...] = tuple(
            Stage2IntentPoint(
                target_ratio=round(float(r), 3),
                max_pressure_bar=round(float(p), 3),
                flow_mode_bias=0.80 if float(p) <= self.cfg.flow_mode_pressure_threshold_bar else 0.45,
                temperature_c=(
                    self.cfg.soup_temperature_c
                    if float(p) <= self.cfg.flow_mode_pressure_threshold_bar
                    else self.cfg.default_temperature_c
                ),
            )
            for r, p in self._intent_grid_phys
        )
        self._intent_grid_norm = self._normalize_intent_batch(self._intent_grid_phys)
        # Cache `(v_max, rew_span, darcy_w, darcy_target, darcy_sigma)` per `(style_key, dose_0.5g)`.
        self._style_hyd_cache: dict[tuple[float, float, int, float], tuple[float, float, float, float, float]] = {}

    @property
    def valid_shot_count(self) -> int:
        return len(self._observations)

    @property
    def ignored_shot_count(self) -> int:
        return self._ignored_shot_count

    @property
    def comparison_count(self) -> int:
        return len(self._comparisons)

    @property
    def incumbent_shot_id(self) -> str | None:
        if self._incumbent_idx is None or not (0 <= self._incumbent_idx < len(self._observations)):
            return None
        return self._observations[self._incumbent_idx].shot_id

    @property
    def incumbent_observation(self) -> UnifiedShotObservation | None:
        if self._incumbent_idx is None or not (0 <= self._incumbent_idx < len(self._observations)):
            return None
        return self._observations[self._incumbent_idx]

    @property
    def hardware_moves_proposed(self) -> int:
        return self._hw_moves_proposed

    @property
    def intent_moves_proposed(self) -> int:
        return self._intent_moves_proposed

    def _normalize_hw_batch(self, log_g0: np.ndarray, dose_g: np.ndarray) -> np.ndarray:
        return np.stack([log_g0 / 0.55, (dose_g - 18.0) / 2.0], axis=-1)

    def _normalize_intent_batch(self, ratio_pressure: np.ndarray) -> np.ndarray:
        r_norm = (ratio_pressure[:, 0] - _GLOBAL_RATIO_MIN) / max(_GLOBAL_RATIO_MAX - _GLOBAL_RATIO_MIN, 1e-6)
        p_norm = (ratio_pressure[:, 1] - _GLOBAL_PRESSURE_MIN) / max(_GLOBAL_PRESSURE_MAX - _GLOBAL_PRESSURE_MIN, 1e-6)
        return np.stack([r_norm, p_norm], axis=-1)

    def _is_flow_only_override(self) -> bool:
        if self.cfg.control_mode_override is None:
            return False
        sp = apply_control_mode_override(BrewStylePrior.open_adaptive(), self.cfg.control_mode_override)
        return sp.primary_pump_mode == STYLE_MODE_FLOW

    def verified_intent_for_observation(self, obs: UnifiedShotObservation) -> Stage2IntentPoint:
        """Infer a shot's effective control intent via zero-trust follow-through verification.

        `max_pressure_bar` is a profile ceiling, not a realized peak pressure (e.g., Flow Mode
        voluntarily peaks 1.5-2.5 bar below its ceiling). When `applied_*` telemetry is provided,
        we verify it against actual realized telemetry:
          - If realized peak pressure exceeded `applied_max_pressure_bar + 0.6 bar` (or an adaptive
            high-P request actually ran low-P Flow Mode), the ceiling was not followed -> trust realized P.
          - Otherwise the shot operated inside the applied ceiling -> preserve `applied_max_pressure_bar`
            to prevent monotonic pressure-cap ratcheting during hardware moves and incumbent lock-in.
          - Similarly preserve `applied_target_ratio` only when the shot completed without timeout inside
            the tight yield corridor; otherwise fall back to `realized_ratio`.
        """
        r_real = float(obs.realized_ratio)
        p_real = float(obs.realized_peak_pressure_bar)

        p_followed = False
        if obs.applied_max_pressure_bar is not None:
            ap = float(obs.applied_max_pressure_bar)
            exceeded_cap = p_real > ap + 0.60
            unexpected_low_p_flow = (
                (not self._is_flow_only_override())
                and ap > float(self.cfg.flow_mode_pressure_threshold_bar) + 1.0
                and obs.realized_flow_mode_frac >= 0.70
                and p_real <= float(self.cfg.flow_mode_pressure_threshold_bar) + 0.30
            )
            if not exceeded_cap and not unexpected_low_p_flow:
                p_eff = ap
                p_followed = True
            else:
                p_eff = p_real
        else:
            p_eff = p_real

        if obs.applied_target_ratio is not None and not obs.timed_out:
            ar = float(obs.applied_target_ratio)
            rel_err = abs(r_real - ar) / max(ar, 0.5)
            corridor_tol = max(float(self.cfg.yield_corridor_half_width) + 0.04, 0.16)
            r_eff = ar if rel_err <= corridor_tol else r_real
        else:
            r_eff = r_real

        r = float(np.clip(r_eff, self.cfg.ratio_min, self.cfg.ratio_max))
        p = float(np.clip(p_eff, self.cfg.pressure_min_bar, self.cfg.pressure_max_bar))
        if p_followed:
            fb = 0.80 if p <= self.cfg.flow_mode_pressure_threshold_bar else 0.45
        else:
            fb = 0.80 if (obs.realized_flow_mode_frac >= 0.50 or p <= self.cfg.flow_mode_pressure_threshold_bar) else 0.45
        temp = float(np.clip(obs.temperature_c, 80.0, 100.0))
        return Stage2IntentPoint(
            target_ratio=round(r, 3),
            max_pressure_bar=round(p, 3),
            flow_mode_bias=round(fb, 3),
            temperature_c=round(temp, 2),
        )

    def _intent_from_obs(self, obs: UnifiedShotObservation) -> Stage2IntentPoint:
        return self.verified_intent_for_observation(obs)

    def _style_for_intent(self, intent: Stage2IntentPoint, *, dose_g: float) -> tuple[BrewStylePrior, float]:
        if self.cfg.mode == UnifiedControlMode.PROFILE_LOCKED:
            y_hint = float(np.clip(self.equipped_style_prior.suggested_yield_g(dose_g), self.cfg.yield_min_g, self.cfg.yield_max_g))
            return self.equipped_style_prior, y_hint
        sp, y_hint = unified_intent_to_style_prior(
            intent,
            dose_g=dose_g,
            flow_mode_pressure_threshold_bar=self.cfg.flow_mode_pressure_threshold_bar,
            soup_temperature_c=self.cfg.soup_temperature_c,
            control_mode_override=self.cfg.control_mode_override,
            allow_flow_mode=True,
        )
        return sp, float(np.clip(y_hint, self.cfg.yield_min_g, self.cfg.yield_max_g))

    def _style_hyd_summary(self, style_prior: BrewStylePrior, dose_g: float) -> tuple[float, float, float, float, float]:
        """Compute & cache `(v_max, rew_span, darcy_w, darcy_target, darcy_sigma)` for `(style_prior, dose_g)`."""
        key = (
            round(style_prior.default_brew_ratio, 2),
            round(style_prior.max_pressure_bar, 2),
            int(style_prior.primary_pump_mode),
            round(dose_g * 2.0) / 2.0,
        )
        cached = self._style_hyd_cache.get(key)
        if cached is not None:
            return cached

        darcy = derive_profile_hydraulic_target(style_prior, dose_g=dose_g)
        d_target = float(darcy.log_conductance_target) if darcy.is_informative else -0.30
        d_sigma = max(0.32, float(darcy.log_conductance_sigma)) if darcy.is_informative else 0.55

        if self.follower_value is None:
            out = (0.0, 0.0, max(0.35, self.cfg.darcy_flatness_max_weight), d_target, d_sigma)
            self._style_hyd_cache[key] = out
            return out

        feats = np.stack(
            [
                build_follower_value_features(
                    log_g0=float(g),
                    dose_g=dose_g,
                    style_prior=style_prior,
                    history_dim=self.follower_value.history_dim,
                )
                for g in _LOG_G0_VMAX_GRID
            ],
            axis=0,
        )
        preds = self.follower_value.predict_batch(feats).astype(np.float64)
        rew = preds[:, 0]
        to = np.clip(preds[:, 2], 0.0, 1.0)
        dur = preds[:, 3]
        rew_span = float(np.max(rew) - np.min(rew))
        darcy_w = float(np.clip(self.cfg.darcy_flatness_max_weight * max(0.0, 1.0 - rew_span / 0.60), 0.0, self.cfg.darcy_flatness_max_weight))
        dur_pen = self.cfg.duration_penalty_weight * np.maximum(0.0, (dur - self.cfg.duration_soft_cap_s) / 15.0) ** 2
        darcy_pen = darcy_w * np.log1p(0.5 * ((_LOG_G0_VMAX_GRID - d_target) / d_sigma) ** 2)
        hyd_scores = rew - self.cfg.timeout_penalty_weight * to - dur_pen - darcy_pen
        v_max = float(np.max(hyd_scores))
        out = (v_max, rew_span, darcy_w, d_target, d_sigma)
        self._style_hyd_cache[key] = out
        return out

    def _eval_unified_prior_single(
        self,
        *,
        mean_log_g0: float,
        std_log_g0: float,
        dose_g: float,
        style_prior: BrewStylePrior,
    ) -> tuple[float, float, float]:
        """Evaluate 5-point Gauss-Hermite `(m_unified, raw_hyd_util, timeout_prob)` at `(N(mu, std^2), dose, style)`.

        `m_unified = (raw_hyd_util - v_max) + alpha_style * v_max`
          - For fixed style `u` (hardware moves): exact 100% hydraulic gradient (`raw_hyd_util`)!
          - For fixed hardware `x_hw` (intent moves): strong hydraulic feasibility + light `alpha_style`
            population style bias so 2-3 user clicks override population averages.
        """
        v_max, _, darcy_w, d_target, d_sigma = self._style_hyd_summary(style_prior, dose_g)
        if self.follower_value is None:
            err2 = (mean_log_g0 - d_target) ** 2 + std_log_g0 ** 2
            raw_hyd = float(-0.55 * math.log1p(0.5 * err2 / (d_sigma * d_sigma)))
            bounds = compute_g0_feasible_intent_bounds(mean_log_g0, dose_g=dose_g)
            to_prob = 0.55 if (
                style_prior.max_pressure_bar < bounds.max_pressure_min_bar - 0.1
                or style_prior.default_brew_ratio > bounds.ratio_max + 0.1
            ) else 0.05
            raw_hyd -= self.cfg.timeout_penalty_weight * to_prob
            return raw_hyd, raw_hyd, to_prob

        sig = max(0.0, float(std_log_g0))
        if sig < 1e-4:
            nodes = (0.0,)
            weights = (1.0,)
        else:
            nodes = _GH5_NODES
            weights = _GH5_WEIGHTS

        lgs = np.array([float(mean_log_g0) + sig * z for z in nodes], dtype=np.float64)
        feats = np.stack(
            [
                build_follower_value_features(
                    log_g0=float(g),
                    dose_g=dose_g,
                    style_prior=style_prior,
                    history_dim=self.follower_value.history_dim,
                )
                for g in lgs
            ],
            axis=0,
        )
        preds = self.follower_value.predict_batch(feats).astype(np.float64)
        w_arr = np.asarray(weights, dtype=np.float64)
        rew = preds[:, 0]
        to = np.clip(preds[:, 2], 0.0, 1.0)
        dur = preds[:, 3]
        dur_pen = self.cfg.duration_penalty_weight * np.maximum(0.0, (dur - self.cfg.duration_soft_cap_s) / 15.0) ** 2
        darcy_pen = darcy_w * np.log1p(0.5 * ((lgs - d_target) / d_sigma) ** 2)
        hyd_vals = rew - self.cfg.timeout_penalty_weight * to - dur_pen - darcy_pen

        raw_hyd = float(np.sum(w_arr * hyd_vals))
        exp_to = float(np.clip(np.sum(w_arr * to), 0.0, 1.0))
        m_uni = (raw_hyd - v_max) + float(self.cfg.population_style_prior_weight) * v_max
        return m_uni, raw_hyd, exp_to

    def _eval_unified_prior_hw_grid(
        self,
        *,
        cand_lg: np.ndarray,
        cand_lg_std: np.ndarray,
        cand_dose: np.ndarray,
        style_prior: BrewStylePrior,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized 5-point Gauss-Hermite prior over a hardware candidate grid `(N,)` for fixed `style_prior`."""
        n = int(cand_lg.shape[0])
        if self.follower_value is None:
            m_out = np.empty(n, dtype=np.float64)
            r_out = np.empty(n, dtype=np.float64)
            t_out = np.empty(n, dtype=np.float64)
            for j in range(n):
                m_out[j], r_out[j], t_out[j] = self._eval_unified_prior_single(
                    mean_log_g0=float(cand_lg[j]),
                    std_log_g0=float(cand_lg_std[j]),
                    dose_g=float(cand_dose[j]),
                    style_prior=style_prior,
                )
            return m_out, r_out, t_out

        # Compute style summary per unique dose in the grid (typically 1-5 values).
        v_max_arr = np.empty(n, dtype=np.float64)
        dw_arr = np.empty(n, dtype=np.float64)
        dt_arr = np.empty(n, dtype=np.float64)
        ds_arr = np.empty(n, dtype=np.float64)
        for j in range(n):
            vm, _, dw, dt, ds = self._style_hyd_summary(style_prior, float(cand_dose[j]))
            v_max_arr[j], dw_arr[j], dt_arr[j], ds_arr[j] = vm, dw, dt, ds

        raw_hyd = np.zeros(n, dtype=np.float64)
        exp_to = np.zeros(n, dtype=np.float64)
        for z_node, w_gh in zip(_GH5_NODES, _GH5_WEIGHTS):
            lgs = cand_lg + cand_lg_std * float(z_node)
            feats = np.stack(
                [
                    build_follower_value_features(
                        log_g0=float(lgs[j]),
                        dose_g=float(cand_dose[j]),
                        style_prior=style_prior,
                        history_dim=self.follower_value.history_dim,
                    )
                    for j in range(n)
                ],
                axis=0,
            )
            preds = self.follower_value.predict_batch(feats).astype(np.float64)
            rew = preds[:, 0]
            to = np.clip(preds[:, 2], 0.0, 1.0)
            dur = preds[:, 3]
            dur_pen = self.cfg.duration_penalty_weight * np.maximum(0.0, (dur - self.cfg.duration_soft_cap_s) / 15.0) ** 2
            darcy_pen = dw_arr * np.log1p(0.5 * ((lgs - dt_arr) / ds_arr) ** 2)
            raw_hyd += w_gh * (rew - self.cfg.timeout_penalty_weight * to - dur_pen - darcy_pen)
            exp_to += w_gh * to

        m_uni = (raw_hyd - v_max_arr) + float(self.cfg.population_style_prior_weight) * v_max_arr
        return m_uni, raw_hyd, np.clip(exp_to, 0.0, 1.0)

    def _eval_unified_prior_intent_grid(
        self,
        *,
        mean_log_g0: float,
        std_log_g0: float,
        dose_g: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized prior `(m_uni, raw_hyd, v_max_pop, exp_to)` across the full deterministic 2D intent grid."""
        m_n = len(self._intent_grid_objs)
        styles = [self._style_for_intent(it, dose_g=dose_g)[0] for it in self._intent_grid_objs]

        if self.follower_value is None:
            m_uni = np.empty(m_n, dtype=np.float64)
            raw_hyd = np.empty(m_n, dtype=np.float64)
            v_pop = np.zeros(m_n, dtype=np.float64)
            exp_to = np.empty(m_n, dtype=np.float64)
            for j, sp in enumerate(styles):
                m_uni[j], raw_hyd[j], exp_to[j] = self._eval_unified_prior_single(
                    mean_log_g0=mean_log_g0, std_log_g0=std_log_g0, dose_g=dose_g, style_prior=sp
                )
            return m_uni, raw_hyd, v_pop, exp_to

        v_max_arr = np.empty(m_n, dtype=np.float64)
        dw_arr = np.empty(m_n, dtype=np.float64)
        dt_arr = np.empty(m_n, dtype=np.float64)
        ds_arr = np.empty(m_n, dtype=np.float64)
        for j, sp in enumerate(styles):
            vm, _, dw, dt, ds = self._style_hyd_summary(sp, dose_g)
            v_max_arr[j], dw_arr[j], dt_arr[j], ds_arr[j] = vm, dw, dt, ds

        sig = max(0.0, float(std_log_g0))
        nodes = (0.0,) if sig < 1e-4 else _GH5_NODES
        weights = (1.0,) if sig < 1e-4 else _GH5_WEIGHTS

        raw_hyd = np.zeros(m_n, dtype=np.float64)
        exp_to = np.zeros(m_n, dtype=np.float64)
        for z_node, w_gh in zip(nodes, weights):
            lg = float(mean_log_g0) + sig * float(z_node)
            feats = np.stack(
                [
                    build_follower_value_features(
                        log_g0=lg,
                        dose_g=dose_g,
                        style_prior=sp,
                        history_dim=self.follower_value.history_dim,
                    )
                    for sp in styles
                ],
                axis=0,
            )
            preds = self.follower_value.predict_batch(feats).astype(np.float64)
            rew = preds[:, 0]
            to = np.clip(preds[:, 2], 0.0, 1.0)
            dur = preds[:, 3]
            dur_pen = self.cfg.duration_penalty_weight * np.maximum(0.0, (dur - self.cfg.duration_soft_cap_s) / 15.0) ** 2
            darcy_pen = dw_arr * np.log1p(0.5 * ((lg - dt_arr) / ds_arr) ** 2)
            raw_hyd += w_gh * (rew - self.cfg.timeout_penalty_weight * to - dur_pen - darcy_pen)
            exp_to += w_gh * to

        m_uni = (raw_hyd - v_max_arr) + float(self.cfg.population_style_prior_weight) * v_max_arr
        return m_uni, raw_hyd, v_max_arr, np.clip(exp_to, 0.0, 1.0)

    def _fit_joint_posterior(self) -> dict[str, np.ndarray]:
        """Fit exact additive Laplace GP over all valid realized observations."""
        n = len(self._observations)
        obs_lg = np.empty(n, dtype=np.float64)
        obs_dose = np.empty(n, dtype=np.float64)
        obs_rp = np.empty((n, 2), dtype=np.float64)
        obs_priors = np.empty(n, dtype=np.float64)

        for i, obs in enumerate(self._observations):
            if obs.observed_log_g0 is not None and math.isfinite(obs.observed_log_g0):
                lg_i = float(obs.observed_log_g0)
            else:
                lg_i = self.kalman.predict(obs.actual_grind_step, obs.actual_dose_g, timestamp_s=obs.timestamp_s).mean_log_g0
            obs_lg[i] = lg_i
            obs_dose[i] = float(obs.actual_dose_g)
            it_i = self.equipped_intent if self.cfg.mode == UnifiedControlMode.PROFILE_LOCKED else self._intent_from_obs(obs)
            obs_rp[i, 0] = float(it_i.target_ratio)
            obs_rp[i, 1] = float(it_i.max_pressure_bar)
            sp_i, _ = self._style_for_intent(it_i, dose_g=obs.actual_dose_g)
            m_i, _, _ = self._eval_unified_prior_single(
                mean_log_g0=lg_i, std_log_g0=0.0, dose_g=obs.actual_dose_g, style_prior=sp_i
            )
            obs_priors[i] = m_i

        hw_coords = self._normalize_hw_batch(obs_lg, obs_dose)
        in_coords = self._normalize_intent_batch(obs_rp)

        alpha, post_cov, k_inv, f_map, delta_map = _fit_additive_laplace_preference_gp(
            hw_coords=hw_coords,
            intent_coords=in_coords,
            prior_means=obs_priors,
            weighted_pairs=self._comparisons,
            hw_lengthscales=(self.cfg.hw_lengthscale_log_g, self.cfg.hw_lengthscale_dose),
            hw_signal_var=self.cfg.hw_signal_var,
            intent_lengthscales=(self.cfg.intent_lengthscale_ratio, self.cfg.intent_lengthscale_pressure),
            intent_signal_var=self.cfg.intent_signal_var,
            noise_sigma=self.cfg.gp_noise_sigma,
            jnd_gamma=self.cfg.gp_jnd_gamma,
            max_iters=self.cfg.laplace_max_iters,
        )
        return {
            "obs_lg": obs_lg,
            "obs_dose": obs_dose,
            "obs_rp": obs_rp,
            "hw_coords": hw_coords,
            "in_coords": in_coords,
            "obs_priors": obs_priors,
            "alpha": alpha,
            "post_cov": post_cov,
            "k_inv": k_inv,
            "f_map": f_map,
            "delta_map": delta_map,
        }

    def _k_hw(self, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
        ls = np.array([self.cfg.hw_lengthscale_log_g, self.cfg.hw_lengthscale_dose], dtype=np.float64).reshape(1, 1, 2)
        diff = (c1[:, None, :] - c2[None, :, :]) / ls
        return float(self.cfg.hw_signal_var) * np.exp(-0.5 * np.sum(diff * diff, axis=-1))

    def _k_intent(self, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
        ls = np.array([self.cfg.intent_lengthscale_ratio, self.cfg.intent_lengthscale_pressure], dtype=np.float64).reshape(1, 1, 2)
        diff = (c1[:, None, :] - c2[None, :, :]) / ls
        return float(self.cfg.intent_signal_var) * np.exp(-0.5 * np.sum(diff * diff, axis=-1))

    def record_shot(self, obs: UnifiedShotObservation) -> HydraulicsUpdateDiagnostics | None:
        """Assimilate one realized shot observation (ignores aborted/ignored shots cleanly)."""
        if obs.aborted_or_ignored:
            self._ignored_shot_count += 1
            return None
        if obs.shot_id in self._shot_id_to_idx:
            raise ValueError(f"duplicate shot_id: {obs.shot_id!r}")

        diag: HydraulicsUpdateDiagnostics | None = None
        if obs.observed_log_g0 is not None:
            diag = self.kalman.update(
                HydraulicsObservation(
                    grind_step=obs.actual_grind_step,
                    dose_g=obs.actual_dose_g,
                    observed_log_g0=obs.observed_log_g0,
                    timestamp_s=obs.timestamp_s,
                )
            )
            if diag.is_prep_outlier:
                self._prep_outlier_count += 1

        idx = len(self._observations)
        self._observations.append(obs)
        self._shot_id_to_idx[obs.shot_id] = idx
        self._kalman_diags.append(diag)

        if self._incumbent_idx is None:
            self._incumbent_idx = idx
            self._shots_since_incumbent_change = 0
        else:
            self._shots_since_incumbent_change += 1

        # Track post-unlock state cleanly once the user pulls the shot.
        if self._last_proposal is not None:
            if self._last_proposal.axis == UnifiedDecisionAxis.HARDWARE_GRIND_DOSE:
                self._requested_intents_at_cur_hw.clear()
                if self._last_proposal.triggered_corridor_unlock:
                    self._pending_post_unlock_intent_probe = True
                    self._pending_unlock_want_fine_up = self._last_unlock_want_fine_up
                    self._post_unlock_eubo_remaining = max(
                        self._post_unlock_eubo_remaining, int(self.cfg.post_unlock_eubo_shots)
                    )
            else:
                req_rp = np.array(
                    [[self._last_proposal.intent.target_ratio, self._last_proposal.intent.max_pressure_bar]],
                    dtype=np.float64,
                )
                self._requested_intents_at_cur_hw.append(self._normalize_intent_batch(req_rp)[0])
                self._pending_post_unlock_intent_probe = False
                self._pending_unlock_want_fine_up = None
                if self._post_unlock_eubo_remaining > 0:
                    self._post_unlock_eubo_remaining -= 1
        return diag

    def record_comparison(
        self,
        new_shot_id: str,
        anchor_shot_id: str,
        label: PreferenceLabel,
        *,
        weight: float = 1.0,
    ) -> None:
        """Record a 3-outcome preference comparison between two valid recorded shots."""
        if new_shot_id not in self._shot_id_to_idx:
            raise ValueError(f"unknown or ignored new_shot_id: {new_shot_id!r}")
        if anchor_shot_id not in self._shot_id_to_idx:
            raise ValueError(f"unknown or ignored anchor_shot_id: {anchor_shot_id!r}")
        idx_new = self._shot_id_to_idx[new_shot_id]
        idx_anc = self._shot_id_to_idx[anchor_shot_id]
        if idx_new == idx_anc:
            raise ValueError("cannot compare a shot against itself")
        w = _require_finite(weight, "weight")
        if w <= 0.0:
            raise ValueError("comparison weight must be positive")
        if not isinstance(label, PreferenceLabel):
            label = PreferenceLabel(str(label))

        dn = self._kalman_diags[idx_new]
        da = self._kalman_diags[idx_anc]
        w_n = dn.huber_weight if dn is not None else 1.0
        w_a = da.huber_weight if da is not None else 1.0
        eff_w = float(w * min(w_n, w_a))
        if (dn is not None and dn.is_prep_outlier) or (da is not None and da.is_prep_outlier):
            eff_w *= 0.25

        self._comparisons.append((idx_new, idx_anc, label, eff_w))

        # Track non-improving hardware move cooldown to avoid grind ping-pong.
        if (
            self._last_proposal is not None
            and self._last_proposal.axis == UnifiedDecisionAxis.HARDWARE_GRIND_DOSE
            and idx_new == len(self._observations) - 1
        ):
            self._last_hw_move_lost = bool(label == PreferenceLabel.ANCHOR_BETTER)
        elif idx_new == len(self._observations) - 1:
            self._last_hw_move_lost = False

        if label == PreferenceLabel.NEW_BETTER:
            if self._incumbent_idx is None or idx_anc == self._incumbent_idx:
                self._incumbent_idx = idx_new
                self._shots_since_incumbent_change = 0
        elif label == PreferenceLabel.ANCHOR_BETTER:
            if self._incumbent_idx is None:
                self._incumbent_idx = idx_anc

    def _build_safe_hw_grid(
        self,
        *,
        anchor_grind: float,
        anchor_dose: float,
        eval_ts: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Build deterministic safe `(grind, dose)` candidate grid strictly within hardware & step bounds."""
        step_cap = (
            self.cfg.max_grind_step_calibrated
            if self.kalman.slope_calibrated
            else self.cfg.max_grind_step_uncalibrated
        )
        g_lo_raw = anchor_grind - step_cap
        g_hi_raw = anchor_grind + step_cap
        g_lo = max(self.cfg.grind_min, g_lo_raw)
        g_hi = min(self.cfg.grind_max, g_hi_raw)
        g_grid = np.linspace(g_lo, g_hi, max(3, int(self.cfg.hw_grid_grind_count)), dtype=np.float64)
        # Always include exact current anchor_grind in the grid!
        g_grid = np.unique(np.append(g_grid, np.clip(anchor_grind, g_lo, g_hi)))

        if self.cfg.allow_dose_optimization and self.cfg.max_dose_step_g > 0.0 and self.cfg.hw_grid_dose_count > 1:
            d_lo = max(self.cfg.dose_min_g, anchor_dose - self.cfg.max_dose_step_g)
            d_hi = min(self.cfg.dose_max_g, anchor_dose + self.cfg.max_dose_step_g)
            d_grid = np.linspace(d_lo, d_hi, int(self.cfg.hw_grid_dose_count), dtype=np.float64)
            d_grid = np.unique(np.append(d_grid, np.clip(anchor_dose, d_lo, d_hi)))
        else:
            d_grid = np.array([float(np.clip(anchor_dose, self.cfg.dose_min_g, self.cfg.dose_max_g))], dtype=np.float64)

        gg, dd = np.meshgrid(g_grid, d_grid, indexing="ij")
        cand_g = gg.ravel()
        cand_d = dd.ravel()
        n_c = cand_g.shape[0]
        cand_lg = np.empty(n_c, dtype=np.float64)
        cand_lg_std = np.empty(n_c, dtype=np.float64)
        for j in range(n_c):
            pred = self.kalman.predict(float(cand_g[j]), float(cand_d[j]), timestamp_s=eval_ts)
            cand_lg[j] = pred.mean_log_g0
            cand_lg_std[j] = pred.epistemic_std
        hit_boundary = bool(g_lo > g_lo_raw + 1e-9 or g_hi < g_hi_raw - 1e-9)
        return cand_g, cand_d, cand_lg, cand_lg_std, hit_boundary

    def _evaluate_hw_axis_option(
        self,
        *,
        target_intent: Stage2IntentPoint,
        cur_grind: float,
        cur_dose: float,
        eval_ts: float,
        post: dict[str, np.ndarray],
        include_ucb_explore: bool,
    ) -> dict[str, Any]:
        """Evaluate best safe hardware `(grind, dose)` candidate for a fixed `target_intent`."""
        cand_g, cand_d, cand_lg, cand_lg_std, _ = self._build_safe_hw_grid(
            anchor_grind=cur_grind, anchor_dose=cur_dose, eval_ts=eval_ts
        )
        sp, _ = self._style_for_intent(target_intent, dose_g=cur_dose)
        m_uni, raw_hyd, exp_to = self._eval_unified_prior_hw_grid(
            cand_lg=cand_lg, cand_lg_std=cand_lg_std, cand_dose=cand_d, style_prior=sp
        )

        # Evaluate hardware residual GP component `r_hw(log_g0, dose)` and its uncertainty.
        c_hw = self._normalize_hw_batch(cand_lg, cand_d)
        k_hw_star = self._k_hw(c_hw, post["hw_coords"])  # (C, N)
        r_hw_mean = k_hw_star @ post["alpha"]

        t_in = self._normalize_intent_batch(
            np.array([[target_intent.target_ratio, target_intent.max_pressure_bar]], dtype=np.float64)
        )
        k_in_const = self._k_intent(t_in, post["in_coords"])  # (1, N)
        k_star = k_hw_star + k_in_const
        k_cross = k_star @ post["k_inv"]
        total_var = float(self.cfg.hw_signal_var + self.cfg.intent_signal_var)
        post_var = np.maximum(
            1e-6,
            total_var - np.sum(k_cross * k_star, axis=-1) + np.sum((k_cross @ post["post_cov"]) * k_cross, axis=-1),
        )
        post_std = np.sqrt(post_var)

        # Anchor current physical hardware `(cur_grind, cur_dose)` score cleanly on the exact same surface.
        cur_pred = self.kalman.predict(cur_grind, cur_dose, timestamp_s=eval_ts)
        cur_m, cur_raw_hyd, cur_to = self._eval_unified_prior_single(
            mean_log_g0=cur_pred.mean_log_g0, std_log_g0=cur_pred.epistemic_std, dose_g=cur_dose, style_prior=sp
        )
        cur_hw_c = self._normalize_hw_batch(np.array([cur_pred.mean_log_g0]), np.array([cur_dose]))
        cur_r_hw = float((self._k_hw(cur_hw_c, post["hw_coords"]) @ post["alpha"])[0])
        cur_mean_score = cur_m + cur_r_hw

        mean_score = m_uni + r_hw_mean
        if include_ucb_explore:
            beta_hw = 0.35 * max(0.20, 1.0 - 0.14 * max(0, self.valid_shot_count - 1))
            acq = mean_score + beta_hw * post_std
        else:
            acq = mean_score

        # Reject candidates that make timeout probability materially worse.
        if cur_to >= self.cfg.max_allowed_timeout_prob:
            acq = acq - 0.80 * np.maximum(0.0, exp_to - cur_to)

        best_i = int(np.argmax(acq))
        raw_g = float(cand_g[best_i])
        raw_d = float(cand_d[best_i])

        # Quantize & hard-clamp to safety bounds and step caps.
        step_cap = (
            self.cfg.max_grind_step_calibrated
            if self.kalman.slope_calibrated
            else self.cfg.max_grind_step_uncalibrated
        )
        g_clamped = quantize_to_grid(
            float(np.clip(raw_g, cur_grind - step_cap, cur_grind + step_cap)),
            self.cfg.grind_min,
            self.cfg.grind_max,
            self.cfg.grind_resolution,
        )
        d_clamped = quantize_to_grid(
            float(np.clip(raw_d, cur_dose - self.cfg.max_dose_step_g, cur_dose + self.cfg.max_dose_step_g)),
            self.cfg.dose_min_g,
            self.cfg.dose_max_g,
            self.cfg.dose_resolution_g,
        )
        if not self.cfg.allow_dose_optimization:
            d_clamped = float(np.clip(cur_dose, self.cfg.dose_min_g, self.cfg.dose_max_g))

        # Check whether the raw optimal unconstrained move would have been clipped by hard bounds.
        safety_clamped = bool(
            abs(g_clamped - self.cfg.grind_min) < 1e-6
            or abs(g_clamped - self.cfg.grind_max) < 1e-6
            or abs(g_clamped - cur_grind) >= step_cap - 1e-6
        )

        # Re-evaluate gain at the exact quantized `(g_clamped, d_clamped)`.
        q_pred = self.kalman.predict(g_clamped, d_clamped, timestamp_s=eval_ts)
        q_m, q_raw_hyd, q_to = self._eval_unified_prior_single(
            mean_log_g0=q_pred.mean_log_g0, std_log_g0=q_pred.epistemic_std, dose_g=d_clamped, style_prior=sp
        )
        q_hw_c = self._normalize_hw_batch(np.array([q_pred.mean_log_g0]), np.array([d_clamped]))
        q_r_hw = float((self._k_hw(q_hw_c, post["hw_coords"]) @ post["alpha"])[0])
        q_mean_score = q_m + q_r_hw

        direct_gain = float(q_mean_score - cur_mean_score)
        # Include exploration bonus only during early PROFILE_LOCKED calibration shots.
        eval_gain = float((acq[best_i] - cur_mean_score) if include_ucb_explore else direct_gain)
        to_drop = float(cur_to - q_to)

        return {
            "grind_step": g_clamped,
            "dose_g": d_clamped,
            "pred_lg": q_pred.mean_log_g0,
            "pred_lg_std": q_pred.epistemic_std,
            "pred_to": q_to,
            "cur_to": cur_to,
            "to_drop": to_drop,
            "direct_gain": direct_gain,
            "eval_gain": eval_gain,
            "q_raw_hyd": q_raw_hyd,
            "cur_raw_hyd": cur_raw_hyd,
            "safety_clamped": safety_clamped,
        }

    def _detect_corridor_unlock_move(
        self,
        *,
        cur_grind: float,
        cur_dose: float,
        cur_lg: float,
        cur_lg_std: float,
        eval_ts: float,
        inc_intent: Stage2IntentPoint,
        post: dict[str, np.ndarray],
    ) -> dict[str, Any] | None:
        """Check whether the user's learned intent posterior `u_dream` is blocked by the current G0 hydraulic wall.

        Purely data-driven: requires >= 1 comparison and compares the unconstrained intent peak `u_dream`
        against the current timeout-safe & hydraulically viable intent region. If `u_dream` suffers a
        timeout cliff or material hydraulic deficit (`v_max - raw_hyd > 0.22`) at `cur_lg` AND a single
        safe grind shift unlocks it, returns the hardware move proposal (holding `u_inc` fixed on the
        unlock shot so there is zero confounding!).
        """
        if self.comparison_count < 1:
            return None

        _, raw_hyd_grid, v_max_pop, to_grid = self._eval_unified_prior_intent_grid(
            mean_log_g0=cur_lg, std_log_g0=cur_lg_std, dose_g=cur_dose
        )
        hyd_deficit_grid = v_max_pop - raw_hyd_grid
        r_in_grid = self._k_intent(self._intent_grid_norm, post["in_coords"]) @ post["alpha"]

        # Unconstrained user preference across global intent space (zero population style cliff):
        dream_pop_w = float(self.cfg.population_style_prior_weight)
        dream_score = r_in_grid + dream_pop_w * v_max_pop
        dream_idx = int(np.argmax(dream_score))
        u_dream = self._intent_grid_objs[dream_idx]
        dream_to_cur = float(to_grid[dream_idx])
        dream_def_cur = float(hyd_deficit_grid[dream_idx])

        # Also check current incumbent's own dream score.
        inc_norm = self._normalize_intent_batch(
            np.array([[inc_intent.target_ratio, inc_intent.max_pressure_bar]], dtype=np.float64)
        )
        r_in_inc = float((self._k_intent(inc_norm, post["in_coords"]) @ post["alpha"])[0])
        sp_inc, _ = self._style_for_intent(inc_intent, dose_g=cur_dose)
        v_max_inc = self._style_hyd_summary(sp_inc, cur_dose)[0]
        inc_dream_score = r_in_inc + dream_pop_w * v_max_inc

        # Effective safe pressure floor AND ceiling near the incumbent's ratio (symmetric across fine & coarse pucks!).
        # - For `p_min_safe` (fine-puck floor): preserve `ratio_band` priority so unrelated tiny ratios (1.45x) never
        #   artificially lower the pressure floor for high-ratio SOUP targets.
        # - For `p_max_safe` (coarse-puck ceiling): preserve `hyd_deficit <= 0.16` priority before relaxing to
        #   timeout-only so coarse gushing pucks never report a fake 10.2 bar safe ceiling.
        ratio_band = np.abs(self._intent_grid_phys[:, 0] - float(inc_intent.target_ratio)) <= 0.65
        safe_mask_both = ratio_band & (to_grid <= float(self.cfg.max_allowed_timeout_prob)) & (hyd_deficit_grid <= 0.16)
        safe_mask_lo = safe_mask_both
        if not np.any(safe_mask_lo):
            safe_mask_lo = ratio_band & (to_grid <= float(self.cfg.max_allowed_timeout_prob))
        if not np.any(safe_mask_lo):
            safe_mask_lo = to_grid <= float(self.cfg.max_allowed_timeout_prob)
        p_min_safe = (
            float(np.min(self._intent_grid_phys[safe_mask_lo, 1]))
            if np.any(safe_mask_lo)
            else float(np.min(self._intent_grid_phys[:, 1]))
        )
        safe_mask_hi = safe_mask_both
        if not np.any(safe_mask_hi):
            safe_mask_hi = (to_grid <= float(self.cfg.max_allowed_timeout_prob)) & (hyd_deficit_grid <= 0.16)
        if not np.any(safe_mask_hi):
            safe_mask_hi = safe_mask_lo
        p_max_safe = (
            float(np.max(self._intent_grid_phys[safe_mask_hi, 1]))
            if np.any(safe_mask_hi)
            else float(np.max(self._intent_grid_phys[:, 1]))
        )

        # Condition 1: u_dream itself is timeout-blocked or hydraulically penalized at cur_lg,
        # strictly preferred over u_inc, AND lies in a genuinely distinct/unexplored intent region
        # (so late aging drift on a converged profile NEVER triggers false post-unlock exploration!).
        dream_norm = self._intent_grid_norm[dream_idx]
        dist_dream_to_inc = float(np.linalg.norm(dream_norm - inc_norm[0]))
        dist_dream_to_obs = float(np.min(np.linalg.norm(post["in_coords"] - dream_norm[None, :], axis=-1)))
        dream_is_novel_region = bool(dist_dream_to_inc >= 0.08 and dist_dream_to_obs >= 0.08)
        dream_blocked = bool(
            dream_is_novel_region
            and (dream_to_cur > float(self.cfg.max_allowed_timeout_prob) or dream_def_cur > 0.15)
            and float(dream_score[dream_idx]) >= inc_dream_score + float(self.cfg.corridor_unlock_min_r_intent_gain)
        )
        # Condition 2 (bidirectional):
        #   - Fine-puck floor wall: incumbent is pressed against an elevated `p_min_safe`, user voted lower-P
        #     consistent with the current incumbent, AND the learned GP posterior does not prefer higher P.
        #   - Coarse-puck ceiling wall: incumbent is pressed against a depressed `p_max_safe`, user voted higher-P
        #     consistent with the current incumbent, AND the learned GP posterior does not prefer lower P.
        voted_lower_p = any(
            (
                (
                    lbl == PreferenceLabel.NEW_BETTER
                    and post["obs_rp"][i_n, 1] < post["obs_rp"][i_a, 1] - 0.8
                    and inc_intent.max_pressure_bar <= post["obs_rp"][i_n, 1] + 0.8
                )
                or (
                    lbl == PreferenceLabel.ANCHOR_BETTER
                    and post["obs_rp"][i_a, 1] < post["obs_rp"][i_n, 1] - 0.8
                    and inc_intent.max_pressure_bar <= post["obs_rp"][i_a, 1] + 0.8
                )
            )
            for i_n, i_a, lbl, _ in self._comparisons
        )
        voted_higher_p = any(
            (
                (
                    lbl == PreferenceLabel.NEW_BETTER
                    and post["obs_rp"][i_n, 1] > post["obs_rp"][i_a, 1] + 0.8
                    and inc_intent.max_pressure_bar >= post["obs_rp"][i_n, 1] - 0.8
                )
                or (
                    lbl == PreferenceLabel.ANCHOR_BETTER
                    and post["obs_rp"][i_a, 1] > post["obs_rp"][i_n, 1] + 0.8
                    and inc_intent.max_pressure_bar >= post["obs_rp"][i_a, 1] - 0.8
                )
            )
            for i_n, i_a, lbl, _ in self._comparisons
        )
        pressed_low_p_wall = bool(
            voted_lower_p
            and u_dream.max_pressure_bar <= inc_intent.max_pressure_bar + 0.50
            and p_min_safe > self.cfg.pressure_min_bar + 0.55
            and inc_intent.max_pressure_bar <= p_min_safe + 1.15
            and inc_intent.max_pressure_bar < self.cfg.pressure_max_bar - 1.50
        )
        pressed_high_p_wall = bool(
            voted_higher_p
            and u_dream.max_pressure_bar >= inc_intent.max_pressure_bar - 0.50
            and p_max_safe < self.cfg.pressure_max_bar - 1.20
            and inc_intent.max_pressure_bar >= p_max_safe - 1.15
            and inc_intent.max_pressure_bar < self.cfg.pressure_max_bar - 1.50
        )

        if not (dream_blocked or pressed_low_p_wall or pressed_high_p_wall):
            return None

        # Target intent & required hydraulic direction (coarsen vs. fine-up).
        if dream_blocked:
            target_for_unlock = u_dream
            want_fine_up = bool(
                dream_to_cur <= float(self.cfg.max_allowed_timeout_prob)
                and u_dream.max_pressure_bar > inc_intent.max_pressure_bar + 0.50
                and p_max_safe < self.cfg.pressure_max_bar - 1.00
            )
            unlock_ref_idx = dream_idx
        elif pressed_low_p_wall and (not pressed_high_p_wall or u_dream.max_pressure_bar <= inc_intent.max_pressure_bar):
            target_for_unlock = Stage2IntentPoint(
                target_ratio=round(float(np.clip(max(inc_intent.target_ratio, 3.0), self.cfg.ratio_min, self.cfg.ratio_max)), 3),
                max_pressure_bar=round(
                    float(
                        np.clip(
                            min(self.cfg.flow_mode_pressure_threshold_bar - 0.5, p_min_safe - 2.0),
                            self.cfg.pressure_min_bar,
                            self.cfg.pressure_max_bar,
                        )
                    ),
                    3,
                ),
                flow_mode_bias=0.80,
                temperature_c=self.cfg.soup_temperature_c,
            )
            want_fine_up = False
            t_norm = self._normalize_intent_batch(
                np.array([[target_for_unlock.target_ratio, target_for_unlock.max_pressure_bar]], dtype=np.float64)
            )[0]
            unlock_ref_idx = int(np.argmin(np.linalg.norm(self._intent_grid_norm - t_norm[None, :], axis=-1)))
        else:
            target_for_unlock = Stage2IntentPoint(
                target_ratio=round(float(np.clip(min(inc_intent.target_ratio, 2.2), self.cfg.ratio_min, self.cfg.ratio_max)), 3),
                max_pressure_bar=round(
                    float(
                        np.clip(
                            max(self.cfg.flow_mode_pressure_threshold_bar + 4.3, p_max_safe + 3.0),
                            self.cfg.pressure_min_bar,
                            self.cfg.pressure_max_bar,
                        )
                    ),
                    3,
                ),
                flow_mode_bias=0.45,
                temperature_c=self.cfg.default_temperature_c,
            )
            want_fine_up = True
            t_norm = self._normalize_intent_batch(
                np.array([[target_for_unlock.target_ratio, target_for_unlock.max_pressure_bar]], dtype=np.float64)
            )[0]
            unlock_ref_idx = int(np.argmin(np.linalg.norm(self._intent_grid_norm - t_norm[None, :], axis=-1)))

        hw_opt = self._evaluate_hw_axis_option(
            target_intent=target_for_unlock,
            cur_grind=cur_grind,
            cur_dose=cur_dose,
            eval_ts=eval_ts,
            post=post,
            include_ucb_explore=False,
        )
        # Bidirectional G0-wall corridor unlock: coarsen (`pred_lg > cur_lg + 0.05`) to drop a fine-puck
        # pressure floor (Classic -> SOUP), or fine up (`pred_lg < cur_lg - 0.05`) to raise a coarse-puck
        # pressure ceiling (SOUP -> Classic / Turbo).
        if abs(hw_opt["grind_step"] - cur_grind) < 0.5 * self.cfg.grind_resolution:
            return None
        if want_fine_up:
            if float(hw_opt["pred_lg"]) >= float(cur_lg) - 0.05:
                return None
        else:
            if float(hw_opt["pred_lg"]) <= float(cur_lg) + 0.05:
                return None

        # Verify the new log_g0 materially drops timeout OR hydraulic deficit for `target_for_unlock`!
        _, raw_hyd_new, v_max_new, to_grid_new = self._eval_unified_prior_intent_grid(
            mean_log_g0=hw_opt["pred_lg"], std_log_g0=hw_opt["pred_lg_std"], dose_g=hw_opt["dose_g"]
        )
        def_new = v_max_new - raw_hyd_new
        ref_def_cur = float(hyd_deficit_grid[unlock_ref_idx])
        hyd_def_drop = float(ref_def_cur - def_new[unlock_ref_idx])
        safe_new = ratio_band & (to_grid_new <= float(self.cfg.max_allowed_timeout_prob)) & (def_new <= 0.16)
        if not np.any(safe_new):
            safe_new = (to_grid_new <= float(self.cfg.max_allowed_timeout_prob)) & (def_new <= 0.16)
        p_min_new = float(np.min(self._intent_grid_phys[safe_new, 1])) if np.any(safe_new) else p_min_safe
        p_max_new = float(np.max(self._intent_grid_phys[safe_new, 1])) if np.any(safe_new) else p_max_safe
        p_floor_drop = p_min_safe - p_min_new
        p_ceil_rise = p_max_new - p_max_safe
        corridor_widened = p_ceil_rise if want_fine_up else p_floor_drop

        material_unlock = bool(
            hw_opt["to_drop"] >= float(self.cfg.corridor_unlock_min_to_drop)
            or hyd_def_drop >= 0.12
            or hw_opt["direct_gain"] >= float(self.cfg.switching_cost_hw)
        )
        if not material_unlock:
            return None
        target_unlocked = bool(
            float(to_grid_new[unlock_ref_idx]) <= float(self.cfg.max_allowed_timeout_prob)
            and float(def_new[unlock_ref_idx]) <= max(0.16, ref_def_cur - 0.10)
        )
        if not (target_unlocked or corridor_widened >= float(self.cfg.corridor_unlock_min_p_drop_bar) or hyd_def_drop >= 0.12):
            return None

        # Exact joint switching value: direct hydraulic+r_hw gain on target PLUS learned preference gain over u_inc.
        unlock_gain = float(max(0.0, hw_opt["direct_gain"]) + max(0.0, float(dream_score[dream_idx] - inc_dream_score)))
        hw_opt["unlock_gain"] = unlock_gain
        hw_opt["p_floor_drop"] = p_floor_drop
        hw_opt["p_ceil_rise"] = p_ceil_rise
        hw_opt["u_dream"] = target_for_unlock
        hw_opt["want_fine_up"] = want_fine_up
        return hw_opt

    def _suggest_profile_intent(
        self,
        *,
        cur_grind: float,
        cur_dose: float,
        cur_lg: float,
        cur_lg_std: float,
        post: dict[str, np.ndarray],
        inc_idx: int,
    ) -> tuple[Stage2IntentPoint, float, str, str]:
        """Choose the next 2D `(target_ratio, max_P)` holding hardware FIXED (`grind_delta = 0, dose_delta = 0`).

        Uses EUBO early (Shots 2..eubo_explore_shots and right after a G0-wall grind unlock) and
        smoothly transitions to shrinking Trust-Region / Incumbent Lock-In (no novelty ban!) late.
        """
        m_grid, _, _, to_grid = self._eval_unified_prior_intent_grid(
            mean_log_g0=cur_lg, std_log_g0=cur_lg_std, dose_g=cur_dose
        )
        bounds = compute_g0_feasible_intent_bounds(cur_lg, dose_g=cur_dose)
        box_mask = (
            (self._intent_grid_phys[:, 0] >= bounds.ratio_min - 1e-6)
            & (self._intent_grid_phys[:, 0] <= bounds.ratio_max + 1e-6)
            & (self._intent_grid_phys[:, 1] >= bounds.max_pressure_min_bar - 1e-6)
            & (self._intent_grid_phys[:, 1] <= bounds.max_pressure_max_bar + 1e-6)
        )
        safe_mask = box_mask & (to_grid <= float(self.cfg.max_allowed_timeout_prob))
        if not np.any(safe_mask):
            safe_mask = to_grid <= float(self.cfg.max_allowed_timeout_prob)
        if not np.any(safe_mask):
            thresh = float(np.quantile(to_grid, 0.25)) + 1e-6
            safe_mask = to_grid <= thresh

        cand_indices = np.flatnonzero(safe_mask)
        c_norm = self._intent_grid_norm[cand_indices]
        c_m = m_grid[cand_indices]
        c_to = to_grid[cand_indices]

        # Case 1: Only 1 shot (0 comparisons yet) -> pick a balanced 2-axis diagonal contrasting safe probe!
        if self.comparison_count == 0:
            u0 = post["in_coords"][0]
            delta_u = np.abs(c_norm - u0[None, :])
            dists = np.linalg.norm(delta_u, axis=-1)
            both_axes_sep = np.minimum(delta_u[:, 0], delta_u[:, 1])
            band = (dists >= float(self.cfg.min_shot2_norm_dist)) & (dists <= float(self.cfg.max_shot2_norm_dist))
            if not np.any(band):
                band = dists >= float(self.cfg.min_shot2_norm_dist)
            if np.any(band):
                # Prefer genuine 2-axis contrast (both ratio AND pressure separated) when timeout-safe
                # candidates exist, so starting in Coarse SOUP probes above the 4.2 bar Flow-Mode boundary
                # just as symmetrically as Fine Classic probes below 6 bar.
                diag_band = band & (both_axes_sep >= 0.24)
                sub_idx = np.flatnonzero(diag_band if np.any(diag_band) else band)
                c_m_soft = np.maximum(c_m[sub_idx], -0.45)
                score = 0.45 * c_m_soft + 0.45 * np.minimum(dists[sub_idx], 0.65) + 0.50 * both_axes_sep[sub_idx]
                pick_local = int(sub_idx[int(np.argmax(score))])
            else:
                pick_local = int(np.argmax(dists))
            g_idx = int(cand_indices[pick_local])
            return (
                self._intent_grid_objs[g_idx],
                float(c_to[pick_local]),
                "initial_contrast_probe",
                "shot2_high_contrast_safe_intent_probe",
            )

        # Case 2: >= 1 comparison -> exact additive GP posterior over safe intent candidates at fixed cur_hw!
        cur_hw_c = self._normalize_hw_batch(np.array([cur_lg]), np.array([cur_dose]))
        k_hw_const = self._k_hw(cur_hw_c, post["hw_coords"])  # (1, N)
        k_in_star = self._k_intent(c_norm, post["in_coords"])  # (C, N)
        k_star = k_hw_const + k_in_star  # (C, N)

        mu_c = c_m + k_star @ post["alpha"]
        k_cross = k_star @ post["k_inv"]
        total_var = float(self.cfg.hw_signal_var + self.cfg.intent_signal_var)
        var_c = np.maximum(
            1e-6,
            total_var - np.sum(k_cross * k_star, axis=-1) + np.sum((k_cross @ post["post_cov"]) * k_cross, axis=-1),
        )

        # Reference incumbent for dueling EUBO / Trust-Region Lock-In.
        inc_obs = self._observations[inc_idx]
        inc_intent = self._intent_from_obs(inc_obs)
        u_inc_norm = post["in_coords"][inc_idx]
        mu_inc = float(post["f_map"][inc_idx])
        var_inc = max(float(post["post_cov"][inc_idx, inc_idx]), 1e-6)
        cov_c_inc = k_cross @ post["post_cov"][:, inc_idx]

        # Decide acquisition regime: EUBO (early or post-unlock) vs. Trust-Region / Incumbent Lock-In (late).
        in_post_unlock = bool(self._pending_post_unlock_intent_probe or self._post_unlock_eubo_remaining > 0)
        in_early_explore = self.valid_shot_count < int(self.cfg.eubo_explore_shots)

        if in_post_unlock or in_early_explore:
            regime = "post_unlock_eubo" if in_post_unlock else "early_eubo"
            # Exclude both previously realized intents AND previously requested intents at the current
            # grind setting so EUBO never loops if a puck/machine cannot realize a requested pressure.
            seen_coords = post["in_coords"]
            if self._requested_intents_at_cur_hw:
                seen_coords = np.concatenate(
                    [seen_coords, np.stack(self._requested_intents_at_cur_hw, axis=0)],
                    axis=0,
                )
            d_obs = np.min(np.linalg.norm(c_norm[:, None, :] - seen_coords[None, :, :], axis=-1), axis=-1)
            novel = d_obs >= 0.08
            if np.any(novel):
                cand_indices = cand_indices[novel]
                mu_c = mu_c[novel]
                var_c = var_c[novel]
                cov_c_inc = cov_c_inc[novel]
                c_to = c_to[novel]

            # On the immediate shot after a G0-wall corridor unlock, focus EUBO on the newly unlocked
            # pressure side of `inc_intent` so we actually taste the corridor we moved the grinder to unlock!
            if self._pending_post_unlock_intent_probe and self._pending_unlock_want_fine_up is not None:
                cand_p = self._intent_grid_phys[cand_indices, 1]
                dir_mask = (
                    cand_p >= float(inc_intent.max_pressure_bar) - 0.40
                    if self._pending_unlock_want_fine_up
                    else cand_p <= float(inc_intent.max_pressure_bar) + 0.40
                )
                if np.any(dir_mask):
                    cand_indices = cand_indices[dir_mask]
                    mu_c = mu_c[dir_mask]
                    var_c = var_c[dir_mask]
                    cov_c_inc = cov_c_inc[dir_mask]
                    c_to = c_to[dir_mask]

            var_diff = np.maximum(var_c + var_inc - 2.0 * cov_c_inc, 1e-6)
            s_diff = np.sqrt(var_diff)
            delta = mu_c - mu_inc
            z = delta / s_diff
            eubo = mu_inc + delta * _norm_cdf_arr(z) + s_diff * _norm_pdf_arr(z)
            pick = int(np.argmax(eubo))
            g_idx = int(cand_indices[pick])
            reason = (
                "post_unlock_eubo_samples_newly_feasible_corridor"
                if in_post_unlock
                else "early_eubo_explores_feasible_intent_space"
            )
            return self._intent_grid_objs[g_idx], float(c_to[pick]), regime, reason

        # Late regime: Shrinking Trust-Region + Low-Beta UCB -> Incumbent Lock-In (ZERO novelty ban!).
        late_step = max(0, self.valid_shot_count - int(self.cfg.eubo_explore_shots))
        tr_rad = max(
            float(self.cfg.tr_min_radius),
            float(self.cfg.tr_init_radius) * (float(self.cfg.tr_decay) ** late_step),
        )
        d_to_inc = np.linalg.norm(c_norm - u_inc_norm[None, :], axis=-1)
        tr_mask = d_to_inc <= tr_rad
        if np.any(tr_mask):
            cand_indices = cand_indices[tr_mask]
            mu_c = mu_c[tr_mask]
            var_c = var_c[tr_mask]
            c_to = c_to[tr_mask]
            d_to_inc = d_to_inc[tr_mask]

        beta = max(0.05, 0.35 * (0.65 ** late_step))
        ucb = mu_c + beta * np.sqrt(var_c)
        pick = int(np.argmax(ucb))
        g_idx = int(cand_indices[pick])

        # Lock directly onto incumbent when late refinement shows no material posterior improvement
        # OR the top Trust-Region candidate sits right next to the converged incumbent!
        sp_inc, _ = self._style_for_intent(inc_intent, dose_g=cur_dose)
        _, _, inc_to = self._eval_unified_prior_single(
            mean_log_g0=cur_lg, std_log_g0=cur_lg_std, dose_g=cur_dose, style_prior=sp_inc
        )
        lock_margin = 0.06 + 0.02 * max(0, self._shots_since_incumbent_change - int(self.cfg.exploit_lock_after_non_improve))
        should_lock = bool(
            inc_to <= float(self.cfg.max_allowed_timeout_prob)
            and (
                self._shots_since_incumbent_change >= int(self.cfg.exploit_lock_after_non_improve)
                or late_step >= 3
            )
            and (float(mu_c[pick]) <= mu_inc + lock_margin or float(d_to_inc[pick]) <= 0.10)
        )
        if should_lock:
            return inc_intent, float(inc_to), "incumbent_lock_in", "trust_region_converged_hold_winning_intent"

        return (
            self._intent_grid_objs[g_idx],
            float(c_to[pick]),
            "trust_region_refine",
            "trust_region_micro_refinement_around_incumbent",
        )

    def suggest_next_shot(self, *, now_timestamp_s: float | None = None) -> UnifiedShotProposal:
        """Compute the next strictly single-axis, safety-clamped proposal for the upcoming shot."""
        eval_ts: float | None = None
        if now_timestamp_s is not None:
            eval_ts = _require_finite(now_timestamp_s, "now_timestamp_s")
        elif self._observations:
            eval_ts = float(self._observations[-1].timestamp_s)

        # Shot 1 (0 valid observations): zero hardware friction, safe initial baseline.
        if not self._observations:
            cur_g = quantize_to_grid(
                self.initial_grind_step, self.cfg.grind_min, self.cfg.grind_max, self.cfg.grind_resolution
            )
            cur_d = quantize_to_grid(
                self.initial_dose_g, self.cfg.dose_min_g, self.cfg.dose_max_g, self.cfg.dose_resolution_g
            )
            pred = self.kalman.predict(cur_g, cur_d, timestamp_s=eval_ts)
            if self.cfg.mode == UnifiedControlMode.PROFILE_LOCKED:
                sp = self.equipped_style_prior
                intent = self.equipped_intent
                y_hint = float(np.clip(sp.suggested_yield_g(cur_d), self.cfg.yield_min_g, self.cfg.yield_max_g))
                axis = UnifiedDecisionAxis.HARDWARE_GRIND_DOSE
                corridor = (0.85, 1.15)
                reason = "shot1_profile_locked_baseline"
            else:
                sp = self.equipped_style_prior
                intent = self.equipped_intent
                y_hint = float(np.clip(sp.suggested_yield_g(cur_d), self.cfg.yield_min_g, self.cfg.yield_max_g))
                axis = UnifiedDecisionAxis.PROFILE_INTENT
                corridor = (0.50, 2.00)  # Open adaptive baseline on Shot 1
                reason = "shot1_open_adaptive_baseline"
            _, _, to_p = self._eval_unified_prior_single(
                mean_log_g0=pred.mean_log_g0, std_log_g0=pred.epistemic_std, dose_g=cur_d, style_prior=sp
            )
            prop = UnifiedShotProposal(
                axis=axis,
                mode=self.cfg.mode,
                grind_step=cur_g,
                grind_delta_steps=0.0,
                dose_g=cur_d,
                dose_delta_g=0.0,
                intent=intent,
                style_prior=sp,
                target_yield_hint_g=y_hint,
                yield_corridor_mult=corridor,
                predicted_log_g0=pred.mean_log_g0,
                predicted_log_g0_std=pred.epistemic_std,
                predicted_timeout_prob=to_p,
                expected_hw_gain=0.0,
                switching_cost=float(self.cfg.switching_cost_hw),
                triggered_corridor_unlock=False,
                acquisition_regime="shot1_baseline",
                reason=reason,
                safety_clamped=False,
            )
            self._last_proposal = prop
            return prop

        # Current physical hardware state = where the user's grinder dial ACTUALLY sits right now!
        last_obs = self._observations[-1]
        cur_g = float(np.clip(last_obs.actual_grind_step, self.cfg.grind_min, self.cfg.grind_max))
        cur_d = float(np.clip(last_obs.actual_dose_g, self.cfg.dose_min_g, self.cfg.dose_max_g))
        cur_pred = self.kalman.predict(cur_g, cur_d, timestamp_s=eval_ts)
        post = self._fit_joint_posterior()

        inc_idx = (
            self._incumbent_idx
            if (self._incumbent_idx is not None and 0 <= self._incumbent_idx < len(self._observations))
            else int(np.argmax(post["f_map"]))
        )
        inc_obs = self._observations[inc_idx]
        inc_intent = (
            self.equipped_intent
            if self.cfg.mode == UnifiedControlMode.PROFILE_LOCKED
            else self._intent_from_obs(inc_obs)
        )

        eff_c_hw = float(self.cfg.switching_cost_hw)
        if self._last_hw_move_lost and not last_obs.timed_out:
            eff_c_hw *= float(self.cfg.non_improving_hw_cooldown_mult)

        # ------------------------------------------------------------------
        # Mode 1: PROFILE_LOCKED (Use Cases 1 & 2 — pin u to equipped profile)
        # ------------------------------------------------------------------
        if self.cfg.mode == UnifiedControlMode.PROFILE_LOCKED:
            early_cal = bool(self.valid_shot_count < 4 and not last_obs.timed_out)
            hw_opt = self._evaluate_hw_axis_option(
                target_intent=self.equipped_intent,
                cur_grind=cur_g,
                cur_dose=cur_d,
                eval_ts=float(eval_ts if eval_ts is not None else last_obs.timestamp_s),
                post=post,
                include_ucb_explore=early_cal,
            )
            # In PROFILE_LOCKED, move hardware if direct/UCB gain exceeds c_hw, OR shot timed out,
            # OR grinder slope is uncalibrated and gain is meaningful (> 0.08).
            need_move = bool(
                hw_opt["eval_gain"] > eff_c_hw
                or (last_obs.timed_out and hw_opt["to_drop"] > 0.05)
                or (hw_opt["cur_to"] >= self.cfg.max_allowed_timeout_prob and hw_opt["to_drop"] >= 0.12)
                or (not self.kalman.slope_calibrated and hw_opt["eval_gain"] > 0.08)
            )
            if need_move and (
                abs(hw_opt["grind_step"] - cur_g) >= 0.5 * self.cfg.grind_resolution
                or abs(hw_opt["dose_g"] - cur_d) >= 0.5 * self.cfg.dose_resolution_g
            ):
                next_g, next_d = hw_opt["grind_step"], hw_opt["dose_g"]
                pred_lg, pred_std, pred_to = hw_opt["pred_lg"], hw_opt["pred_lg_std"], hw_opt["pred_to"]
                regime = "profile_locked_hw_dial_in"
                reason = (
                    "profile_locked_choke_rescue"
                    if last_obs.timed_out or hw_opt["cur_to"] >= self.cfg.max_allowed_timeout_prob
                    else "profile_locked_hw_gain_exceeds_switching_cost"
                )
                self._hw_moves_proposed += 1
                clamped = bool(hw_opt["safety_clamped"])
            else:
                next_g, next_d = cur_g, cur_d
                pred_lg, pred_std, pred_to = cur_pred.mean_log_g0, cur_pred.epistemic_std, hw_opt["cur_to"]
                regime = "profile_locked_hold"
                reason = "profile_locked_converged_hold"
                clamped = False

            sp, y_hint = self._style_for_intent(self.equipped_intent, dose_g=next_d)
            prop = UnifiedShotProposal(
                axis=UnifiedDecisionAxis.HARDWARE_GRIND_DOSE,
                mode=self.cfg.mode,
                grind_step=next_g,
                grind_delta_steps=round(next_g - cur_g, 4),
                dose_g=next_d,
                dose_delta_g=round(next_d - cur_d, 4),
                intent=self.equipped_intent,
                style_prior=sp,
                target_yield_hint_g=y_hint,
                yield_corridor_mult=(0.85, 1.15),
                predicted_log_g0=pred_lg,
                predicted_log_g0_std=pred_std,
                predicted_timeout_prob=pred_to,
                expected_hw_gain=float(hw_opt["direct_gain"]),
                switching_cost=eff_c_hw,
                triggered_corridor_unlock=False,
                acquisition_regime=regime,
                reason=reason,
                safety_clamped=clamped,
            )
            self._last_proposal = prop
            return prop

        # ------------------------------------------------------------------
        # Mode 2: FULL_ADAPTIVE (Unified Switching-Cost Block-Coordinate BO)
        # ------------------------------------------------------------------
        ts_val = float(eval_ts if eval_ts is not None else last_obs.timestamp_s)

        # Before any preference comparison exists (Shot 1 -> 2), evaluate hydraulic choke/gusher rescue
        # against the user's starting equipped intent rather than freezing an accidental Shot-1 gusher blowout.
        hw_anchor_intent = self.equipped_intent if self.comparison_count == 0 else inc_intent

        # 1. Evaluate direct hardware upgrade for current winning style `hw_anchor_intent`.
        hw_direct = self._evaluate_hw_axis_option(
            target_intent=hw_anchor_intent,
            cur_grind=cur_g,
            cur_dose=cur_d,
            eval_ts=ts_val,
            post=post,
            include_ucb_explore=False,
        )
        direct_moves_hw = bool(
            abs(hw_direct["grind_step"] - cur_g) >= 0.5 * self.cfg.grind_resolution
            or abs(hw_direct["dose_g"] - cur_d) >= 0.5 * self.cfg.dose_resolution_g
        )
        # Check if user just unlocked a new intent corridor and we should taste it BEFORE moving grind again!
        defer_hw_for_post_unlock_taste = bool(
            self._pending_post_unlock_intent_probe
            and not last_obs.timed_out
            and hw_direct["cur_to"] < self.cfg.max_allowed_timeout_prob
        )

        choose_hw = False
        chosen_hw: dict[str, Any] = hw_direct
        triggered_unlock = False
        hw_reason = ""
        hw_gain_reported = float(hw_direct["direct_gain"])

        if not defer_hw_for_post_unlock_taste:
            # Evaluate BOTH direct hardware gain and G0-wall corridor unlock, then take max(direct, unlock)!
            direct_qualifies = bool(
                direct_moves_hw
                and (
                    hw_direct["direct_gain"] > eff_c_hw
                    or (last_obs.timed_out and hw_direct["to_drop"] >= 0.08)
                    or (hw_direct["cur_to"] >= self.cfg.max_allowed_timeout_prob and hw_direct["to_drop"] >= 0.14)
                )
            )
            unlock_opt = (
                None
                if (last_obs.timed_out or hw_direct["cur_to"] >= self.cfg.max_allowed_timeout_prob)
                else self._detect_corridor_unlock_move(
                    cur_grind=cur_g,
                    cur_dose=cur_d,
                    cur_lg=cur_pred.mean_log_g0,
                    cur_lg_std=cur_pred.epistemic_std,
                    eval_ts=ts_val,
                    inc_intent=inc_intent,
                    post=post,
                )
            )
            unlock_qualifies = bool(unlock_opt is not None and float(unlock_opt["unlock_gain"]) > eff_c_hw)

            if unlock_qualifies and (
                not direct_qualifies or float(unlock_opt["unlock_gain"]) > float(hw_direct["direct_gain"]) + 0.02  # type: ignore[index]
            ):
                assert unlock_opt is not None
                choose_hw = True
                chosen_hw = unlock_opt
                triggered_unlock = True
                hw_gain_reported = float(unlock_opt["unlock_gain"])
                hw_reason = "hardware_g0_wall_corridor_unlock"
            elif direct_qualifies:
                choose_hw = True
                chosen_hw = hw_direct
                triggered_unlock = False
                hw_gain_reported = float(hw_direct["direct_gain"])
                hw_reason = (
                    "hardware_timeout_or_choke_rescue"
                    if (last_obs.timed_out or hw_direct["cur_to"] >= self.cfg.max_allowed_timeout_prob)
                    else "hardware_direct_gain_exceeds_switching_cost"
                )

        if choose_hw:
            # Strict single-axis: move ONLY `(grind, dose)`, hold `u = held_intent` FIXED!
            held_intent = hw_anchor_intent if not triggered_unlock else inc_intent
            next_g = float(chosen_hw["grind_step"])
            next_d = float(chosen_hw["dose_g"])
            sp, y_hint = self._style_for_intent(held_intent, dose_g=next_d)
            # Re-evaluate timeout prob for the actual held intent at `(next_g, next_d)`.
            _, _, held_to = self._eval_unified_prior_single(
                mean_log_g0=float(chosen_hw["pred_lg"]),
                std_log_g0=float(chosen_hw["pred_lg_std"]),
                dose_g=next_d,
                style_prior=sp,
            )
            hw_w = float(self.cfg.yield_corridor_half_width)
            self._hw_moves_proposed += 1
            self._last_unlock_want_fine_up = (
                bool(chosen_hw["want_fine_up"]) if triggered_unlock and "want_fine_up" in chosen_hw else None
            )
            prop = UnifiedShotProposal(
                axis=UnifiedDecisionAxis.HARDWARE_GRIND_DOSE,
                mode=self.cfg.mode,
                grind_step=next_g,
                grind_delta_steps=round(next_g - cur_g, 4),
                dose_g=next_d,
                dose_delta_g=round(next_d - cur_d, 4),
                intent=held_intent,
                style_prior=sp,
                target_yield_hint_g=y_hint,
                yield_corridor_mult=(round(1.0 - hw_w, 3), round(1.0 + hw_w, 3)),
                predicted_log_g0=float(chosen_hw["pred_lg"]),
                predicted_log_g0_std=float(chosen_hw["pred_lg_std"]),
                predicted_timeout_prob=held_to,
                expected_hw_gain=hw_gain_reported,
                switching_cost=eff_c_hw,
                triggered_corridor_unlock=triggered_unlock,
                acquisition_regime="hw_corridor_unlock" if triggered_unlock else "hw_switching_cost_move",
                reason=hw_reason,
                safety_clamped=bool(chosen_hw["safety_clamped"]),
            )
            self._last_proposal = prop
            return prop

        # Otherwise: strict single-axis PROFILE_INTENT — hold `(grind, dose)` FIXED (`delta = 0`)!
        next_intent, next_to, regime, intent_reason = self._suggest_profile_intent(
            cur_grind=cur_g,
            cur_dose=cur_d,
            cur_lg=cur_pred.mean_log_g0,
            cur_lg_std=cur_pred.epistemic_std,
            post=post,
            inc_idx=inc_idx,
        )
        sp, y_hint = self._style_for_intent(next_intent, dose_g=cur_d)
        hw_w = float(self.cfg.yield_corridor_half_width)
        self._intent_moves_proposed += 1
        self._last_unlock_want_fine_up = None
        prop = UnifiedShotProposal(
            axis=UnifiedDecisionAxis.PROFILE_INTENT,
            mode=self.cfg.mode,
            grind_step=cur_g,
            grind_delta_steps=0.0,
            dose_g=cur_d,
            dose_delta_g=0.0,
            intent=next_intent,
            style_prior=sp,
            target_yield_hint_g=y_hint,
            yield_corridor_mult=(round(1.0 - hw_w, 3), round(1.0 + hw_w, 3)),
            predicted_log_g0=cur_pred.mean_log_g0,
            predicted_log_g0_std=cur_pred.epistemic_std,
            predicted_timeout_prob=next_to,
            expected_hw_gain=hw_gain_reported,
            switching_cost=eff_c_hw,
            triggered_corridor_unlock=False,
            acquisition_regime=regime,
            reason=intent_reason,
            safety_clamped=False,
        )
        self._last_proposal = prop
        return prop

    def snapshot_state(self) -> dict[str, Any]:
        """Return a pure-JSON-serializable diagnostic summary of controller state."""
        return {
            "mode": self.cfg.mode.value,
            "valid_shot_count": self.valid_shot_count,
            "ignored_shot_count": self.ignored_shot_count,
            "comparison_count": self.comparison_count,
            "incumbent_shot_id": self.incumbent_shot_id,
            "prep_outlier_count": self._prep_outlier_count,
            "hardware_moves_proposed": self._hw_moves_proposed,
            "intent_moves_proposed": self._intent_moves_proposed,
            "pending_post_unlock_intent_probe": self._pending_post_unlock_intent_probe,
            "post_unlock_eubo_remaining": self._post_unlock_eubo_remaining,
            "kalman": self.kalman.to_dict(),
        }
