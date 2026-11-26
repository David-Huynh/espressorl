from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from espresso_rl.domain.models import FIXED_CADENCE_SAMPLE_INTERVAL_MS, FixedCadenceShotSequence
from espresso_rl.domain.profile import (
    PUMP_TARGET_MODE_FLOW,
    PUMP_TARGET_MODE_PRESSURE,
    PUMP_TARGET_MODE_SIMPLE,
)

SUPPORTED_PUMP_MODES = frozenset(
    {PUMP_TARGET_MODE_SIMPLE, PUMP_TARGET_MODE_PRESSURE, PUMP_TARGET_MODE_FLOW}
)


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _require_positive(value: float, name: str) -> float:
    parsed = _require_finite(value, name)
    if parsed <= 0.0:
        raise ValueError(f"{name} must be positive")
    return parsed


@dataclass(frozen=True)
class HydraulicControlEnvelope:
    """Machine-agnostic safety limits mirroring firmware live-brew validation."""

    min_pressure_bar: float = 0.0
    max_pressure_bar: float = 12.0
    min_flow_ml_s: float = 0.0
    max_flow_ml_s: float = 20.0
    max_pressure_slew_bar_s: float = 3.0
    max_flow_slew_ml_s2: float = 4.0
    max_base_pressure_delta_bar: float = 2.5
    max_base_flow_delta_ml_s: float = 1.2
    min_yield_stop_g: float = 5.0
    max_yield_stop_g: float = 90.0
    min_activation_pressure_bar: float = 1.5
    min_activation_weight_g: float = 0.5
    max_predicted_pressure_bar: float = 11.5
    max_predicted_flow_g_s: float = 6.0

    def __post_init__(self) -> None:
        if _require_finite(self.min_pressure_bar, "min_pressure_bar") < 0.0:
            raise ValueError("min_pressure_bar must be nonnegative")
        if _require_finite(self.max_pressure_bar, "max_pressure_bar") <= self.min_pressure_bar:
            raise ValueError("max_pressure_bar must exceed min_pressure_bar")
        if _require_finite(self.min_flow_ml_s, "min_flow_ml_s") < 0.0:
            raise ValueError("min_flow_ml_s must be nonnegative")
        if _require_finite(self.max_flow_ml_s, "max_flow_ml_s") <= self.min_flow_ml_s:
            raise ValueError("max_flow_ml_s must exceed min_flow_ml_s")
        _require_positive(self.max_pressure_slew_bar_s, "max_pressure_slew_bar_s")
        _require_positive(self.max_flow_slew_ml_s2, "max_flow_slew_ml_s2")
        if _require_finite(self.max_base_pressure_delta_bar, "max_base_pressure_delta_bar") < 0.0:
            raise ValueError("max_base_pressure_delta_bar must be nonnegative")
        if _require_finite(self.max_base_flow_delta_ml_s, "max_base_flow_delta_ml_s") < 0.0:
            raise ValueError("max_base_flow_delta_ml_s must be nonnegative")
        if _require_positive(self.min_yield_stop_g, "min_yield_stop_g") >= _require_positive(
            self.max_yield_stop_g, "max_yield_stop_g"
        ):
            raise ValueError("max_yield_stop_g must exceed min_yield_stop_g")
        if _require_finite(self.min_activation_pressure_bar, "min_activation_pressure_bar") < 0.0:
            raise ValueError("min_activation_pressure_bar must be nonnegative")
        if _require_finite(self.min_activation_weight_g, "min_activation_weight_g") < 0.0:
            raise ValueError("min_activation_weight_g must be nonnegative")
        _require_positive(self.max_predicted_pressure_bar, "max_predicted_pressure_bar")
        _require_positive(self.max_predicted_flow_g_s, "max_predicted_flow_g_s")

    def clamp_pressure_target(
        self,
        proposed_bar: float,
        *,
        base_bar: float,
        previous_bar: float,
        dt_s: float,
    ) -> float:
        base = float(np.clip(_require_finite(base_bar, "base_bar"), self.min_pressure_bar, self.max_pressure_bar))
        prev = float(
            np.clip(_require_finite(previous_bar, "previous_bar"), self.min_pressure_bar, self.max_pressure_bar)
        )
        proposed = _require_finite(proposed_bar, "proposed_bar")
        dt = _require_positive(dt_s, "dt_s")
        corridor_lo = max(self.min_pressure_bar, base - self.max_base_pressure_delta_bar)
        corridor_hi = min(self.max_pressure_bar, base + self.max_base_pressure_delta_bar)
        clamped = float(np.clip(proposed, corridor_lo, corridor_hi))
        max_step = self.max_pressure_slew_bar_s * dt
        slew_clamped = float(np.clip(clamped, prev - max_step, prev + max_step))
        return float(np.clip(slew_clamped, self.min_pressure_bar, self.max_pressure_bar))

    def clamp_flow_target(
        self,
        proposed_ml_s: float,
        *,
        base_ml_s: float,
        previous_ml_s: float,
        dt_s: float,
    ) -> float:
        base = float(np.clip(_require_finite(base_ml_s, "base_ml_s"), self.min_flow_ml_s, self.max_flow_ml_s))
        prev = float(np.clip(_require_finite(previous_ml_s, "previous_ml_s"), self.min_flow_ml_s, self.max_flow_ml_s))
        proposed = _require_finite(proposed_ml_s, "proposed_ml_s")
        dt = _require_positive(dt_s, "dt_s")
        corridor_lo = max(self.min_flow_ml_s, base - self.max_base_flow_delta_ml_s)
        corridor_hi = min(self.max_flow_ml_s, base + self.max_base_flow_delta_ml_s)
        clamped = float(np.clip(proposed, corridor_lo, corridor_hi))
        max_step = self.max_flow_slew_ml_s2 * dt
        slew_clamped = float(np.clip(clamped, prev - max_step, prev + max_step))
        return float(np.clip(slew_clamped, self.min_flow_ml_s, self.max_flow_ml_s))


@dataclass(frozen=True)
class SplineTrajectoryBasis:
    """Smooth clamped quadratic B-spline basis over shot progress s in [0, 1].

    Provides a partition of unity (sum_j B_j(s) == 1) with 3 or 4 knots so a
    compact delta_theta vector can smoothly warp any arbitrary base profile
    curve (flat, declining lever, or mixed pressure/flow) without exceeding
    the configured corridor bound.
    """

    knot_count: int = 3
    max_abs_delta: float = 2.0

    def __post_init__(self) -> None:
        if self.knot_count not in {3, 4}:
            raise ValueError("knot_count must be 3 or 4 for Level 1 spline basis")
        if _require_finite(self.max_abs_delta, "max_abs_delta") < 0.0:
            raise ValueError("max_abs_delta must be nonnegative")

    @property
    def zero_delta(self) -> tuple[float, ...]:
        return tuple(0.0 for _ in range(self.knot_count))

    def validate_delta(self, delta_theta: tuple[float, ...] | np.ndarray) -> np.ndarray:
        arr = np.asarray(delta_theta, dtype=np.float32).reshape(-1)
        if arr.shape != (self.knot_count,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"delta_theta must contain {self.knot_count} finite values")
        return np.clip(arr, -self.max_abs_delta, self.max_abs_delta).astype(np.float32)

    def basis_weights(self, progress: float | np.ndarray) -> np.ndarray:
        """Return B(s) with exact partition of unity for progress s in [0, 1]."""
        s = np.asarray(progress, dtype=np.float32)
        if not np.all(np.isfinite(s)):
            raise ValueError("progress must be finite")
        s = np.clip(s, np.float32(0.0), np.float32(1.0))
        if self.knot_count == 3:
            # Quadratic Bernstein / clamped B-spline basis on [0, 1]:
            # early=(1-s)^2, mid=2s(1-s), late=s^2; exact sum == 1.
            one_minus = np.float32(1.0) - s
            weights = np.stack(
                (one_minus * one_minus, np.float32(2.0) * s * one_minus, s * s),
                axis=-1,
            )
        else:
            # Cubic Bernstein / clamped B-spline basis on [0, 1]: exact sum == 1.
            one_minus = np.float32(1.0) - s
            weights = np.stack(
                (
                    one_minus**3,
                    np.float32(3.0) * s * (one_minus**2),
                    np.float32(3.0) * (s**2) * one_minus,
                    s**3,
                ),
                axis=-1,
            )
        return weights.astype(np.float32)

    def offset_at(
        self,
        progress: float | np.ndarray,
        delta_theta: tuple[float, ...] | np.ndarray,
    ) -> np.ndarray:
        clamped_delta = self.validate_delta(delta_theta)
        weights = self.basis_weights(progress)
        offset = np.sum(weights * clamped_delta, axis=-1, dtype=np.float32)
        return np.clip(offset, -self.max_abs_delta, self.max_abs_delta).astype(np.float32)

    def warp_target(
        self,
        base_target: float | np.ndarray,
        progress: float | np.ndarray,
        delta_theta: tuple[float, ...] | np.ndarray,
        *,
        minimum: float,
        maximum: float,
    ) -> np.ndarray:
        base = np.asarray(base_target, dtype=np.float32)
        if not np.all(np.isfinite(base)):
            raise ValueError("base_target must be finite")
        warped = base + self.offset_at(progress, delta_theta)
        return np.clip(warped, np.float32(minimum), np.float32(maximum)).astype(np.float32)


@dataclass(frozen=True)
class HydraulicState:
    """Instantaneous hydraulic + live state-space GP belief at a 250 ms tick."""

    elapsed_s: float
    pressure_bar: float
    pump_flow_ml_s: float
    beverage_flow_g_s: float
    water_pumped_ml: float
    weight_g: float
    pump_target_mode: int
    live_offset: float = 0.0
    live_rate: float = 0.0
    live_cov_00: float = 0.09
    live_cov_01: float = 0.0
    live_cov_11: float = 0.04

    def __post_init__(self) -> None:
        if self.pump_target_mode not in SUPPORTED_PUMP_MODES:
            raise ValueError("unsupported pump_target_mode")
        for field_name in (
            "elapsed_s",
            "pressure_bar",
            "pump_flow_ml_s",
            "beverage_flow_g_s",
            "water_pumped_ml",
            "weight_g",
            "live_offset",
            "live_rate",
            "live_cov_00",
            "live_cov_01",
            "live_cov_11",
        ):
            _require_finite(getattr(self, field_name), field_name)
        if self.live_cov_00 < 0.0 or self.live_cov_11 < 0.0:
            raise ValueError("live state-space covariance diagonal must be nonnegative")


@dataclass(frozen=True)
class ControlCommand:
    """Bounded canonical target command produced by GP-MPC for one control tick."""

    pump_target_mode: int
    pressure_target_bar: float
    flow_target_ml_s: float
    yield_stop_g: float
    fallback_used: bool = False
    reason: str = "mpc_optimal"

    def __post_init__(self) -> None:
        if self.pump_target_mode not in SUPPORTED_PUMP_MODES:
            raise ValueError("unsupported pump_target_mode")
        _require_finite(self.pressure_target_bar, "pressure_target_bar")
        _require_finite(self.flow_target_ml_s, "flow_target_ml_s")
        _require_positive(self.yield_stop_g, "yield_stop_g")


@dataclass(frozen=True)
class HydraulicReplayShot:
    """Machine-agnostic shot record used for causal hydraulic replay."""

    shot_id: str
    timestamp: int
    bean_context_id: str
    grinder_context_id: str
    profile_id: str
    profile_label: str
    relative_grind_steps: float
    dose_in_g: float
    target_yield_g: float
    beverage_out_g: float
    shot_end_state: str
    sequence: FixedCadenceShotSequence

    def __post_init__(self) -> None:
        if not self.shot_id.strip():
            raise ValueError("shot_id must be non-empty")
        if self.sequence.sample_interval_ms != FIXED_CADENCE_SAMPLE_INTERVAL_MS:
            raise ValueError(f"replay requires {FIXED_CADENCE_SAMPLE_INTERVAL_MS} ms fixed cadence")
        _require_finite(self.relative_grind_steps, "relative_grind_steps")
        _require_positive(self.dose_in_g, "dose_in_g")
        _require_positive(self.target_yield_g, "target_yield_g")
        _require_finite(self.beverage_out_g, "beverage_out_g")

    @property
    def physics_context_key(self) -> tuple[str, str]:
        """Hydraulics depend on bean + grinder across all profiles & taste goals."""
        return (self.bean_context_id or "unknown_bean", self.grinder_context_id or "unknown_grinder")


@dataclass(frozen=True)
class HorizonMetrics:
    horizon_s: float
    sample_count: int
    pressure_rmse_bar: float
    pressure_mae_bar: float
    flow_rmse_g_s: float
    flow_mae_g_s: float
    weight_rmse_g: float
    weight_mae_g: float
    flow_coverage_95: float
    pressure_coverage_95: float
    flow_nll: float
    pressure_nll: float


@dataclass(frozen=True)
class ModelReplayReport:
    model_name: str
    shot_count_evaluated: int
    context_count: int
    horizons: tuple[HorizonMetrics, ...]
    non_finite_count: int
    cholesky_fallback_count: int
    mean_update_ops_per_tick: float
    peak_basis_size: int
