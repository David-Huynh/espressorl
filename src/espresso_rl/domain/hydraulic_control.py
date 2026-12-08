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
class ControlCommand:
    """Bounded canonical target command produced by the closed-loop controller for one 4 Hz tick."""

    pump_target_mode: int
    pressure_target_bar: float
    flow_target_ml_s: float
    yield_stop_g: float
    fallback_used: bool = False
    reason: str = "neubay_dual_limit"

    def __post_init__(self) -> None:
        if self.pump_target_mode not in SUPPORTED_PUMP_MODES:
            raise ValueError("unsupported pump_target_mode")
        _require_finite(self.pressure_target_bar, "pressure_target_bar")
        _require_finite(self.flow_target_ml_s, "flow_target_ml_s")
        _require_positive(self.yield_stop_g, "yield_stop_g")


@dataclass(frozen=True)
class HydraulicReplayShot:
    """Machine-agnostic shot record used to bridge local shots into hydraulic world-model training."""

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
