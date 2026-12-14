from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

from espresso_rl.domain.models import FIXED_CADENCE_SAMPLE_INTERVAL_MS
from espresso_rl.domain.neubay_policy import (
    CONTROL_MODE_ADAPTIVE,
    BrewStylePrior,
    control_mode_override_name,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.domain.recipe_limits import RECIPE_DOMAIN_OUTPUT_MAX_G

MIN_VALID_EPOCH_MS = 1_600_000_000_000
MAX_INT64 = (1 << 63) - 1


def _identifier(value: str, field_name: str, max_length: int = 160) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > max_length
    ):
        raise ValueError(f"{field_name} must be a non-empty short string")
    return value


def _integer(value: int, field_name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(f"{field_name} out of range")
    return value


def _number(value: float, field_name: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(f"{field_name} out of range")
    return parsed


@dataclass(frozen=True)
class LiveShotStartedEvent:
    shot_id: str
    install_id: str
    machine_id: str
    timestamp_ms: int
    sample_interval_ms: int
    weight_source: str
    flow_source: str
    schema_version: int = 1
    bean_context_id: str | None = None
    profile_id: str | None = None
    dose_g: float | None = None
    target_yield_g: float | None = None
    is_adaptive_profile: bool = False
    style_prior: BrewStylePrior | None = None
    live_assist_enabled: bool = False
    dial_in_active: bool = False
    taste_learning_enabled: bool = False
    live_assist_pump_mode: str = CONTROL_MODE_ADAPTIVE

    event_type: ClassVar[str] = "live_shot_started"

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported live-shot schema_version")
        object.__setattr__(self, "shot_id", _identifier(self.shot_id, "shot_id"))
        object.__setattr__(self, "install_id", _identifier(self.install_id, "install_id"))
        object.__setattr__(self, "machine_id", _identifier(self.machine_id, "machine_id"))
        object.__setattr__(
            self,
            "timestamp_ms",
            _integer(self.timestamp_ms, "timestamp_ms", MIN_VALID_EPOCH_MS, MAX_INT64),
        )
        if self.sample_interval_ms != FIXED_CADENCE_SAMPLE_INTERVAL_MS:
            raise ValueError(
                f"sample_interval_ms must be {FIXED_CADENCE_SAMPLE_INTERVAL_MS}"
            )
        object.__setattr__(self, "weight_source", _identifier(self.weight_source, "weight_source", 80))
        object.__setattr__(self, "flow_source", _identifier(self.flow_source, "flow_source", 80))
        if self.bean_context_id is not None:
            object.__setattr__(self, "bean_context_id", _identifier(self.bean_context_id, "bean_context_id"))
        if self.profile_id is not None:
            object.__setattr__(self, "profile_id", _identifier(self.profile_id, "profile_id", 120))
        if self.dose_g is not None:
            object.__setattr__(self, "dose_g", _number(self.dose_g, "dose_g", 1.0, 50.0))
        if self.target_yield_g is not None:
            object.__setattr__(
                self,
                "target_yield_g",
                _number(self.target_yield_g, "target_yield_g", 5.0, RECIPE_DOMAIN_OUTPUT_MAX_G),
            )
        if self.style_prior is not None and not isinstance(self.style_prior, BrewStylePrior):
            object.__setattr__(self, "style_prior", BrewStylePrior.from_dict(self.style_prior))
        for flag_name in ("is_adaptive_profile", "live_assist_enabled", "dial_in_active", "taste_learning_enabled"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"{flag_name} must be boolean")
        object.__setattr__(
            self,
            "live_assist_pump_mode",
            control_mode_override_name(self.live_assist_pump_mode),
        )


@dataclass(frozen=True)
class LiveShotSampleEvent:
    shot_id: str
    install_id: str
    machine_id: str
    timestamp_ms: int
    sequence: int
    elapsed_ms: int
    pressure_bar: float
    pressure_target_bar: float
    pump_flow_ml_s: float
    pump_flow_target_ml_s: float
    beverage_flow_g_s: float
    weight_g: float
    temperature_c: float
    temperature_target_c: float
    pump_target_mode: int
    valve_open: bool
    schema_version: int = 1
    water_pumped_ml: float | None = None

    event_type: ClassVar[str] = "live_shot_sample"

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported live-shot schema_version")
        object.__setattr__(self, "shot_id", _identifier(self.shot_id, "shot_id"))
        object.__setattr__(self, "install_id", _identifier(self.install_id, "install_id"))
        object.__setattr__(self, "machine_id", _identifier(self.machine_id, "machine_id"))
        object.__setattr__(
            self,
            "timestamp_ms",
            _integer(self.timestamp_ms, "timestamp_ms", MIN_VALID_EPOCH_MS, MAX_INT64),
        )
        object.__setattr__(self, "sequence", _integer(self.sequence, "sequence", 0, 65_535))
        object.__setattr__(self, "elapsed_ms", _integer(self.elapsed_ms, "elapsed_ms", 0, 65_535))
        ranges = {
            "pressure_bar": (0.0, 15.0),
            "pressure_target_bar": (0.0, 15.0),
            "pump_flow_ml_s": (0.0, 20.0),
            "pump_flow_target_ml_s": (0.0, 20.0),
            "beverage_flow_g_s": (0.0, 20.0),
            "weight_g": (-1.0, RECIPE_DOMAIN_OUTPUT_MAX_G),
            "temperature_c": (0.0, 160.0),
            "temperature_target_c": (0.0, 160.0),
        }
        for field_name, (minimum, maximum) in ranges.items():
            object.__setattr__(
                self,
                field_name,
                _number(getattr(self, field_name), field_name, minimum, maximum),
            )
        object.__setattr__(
            self,
            "pump_target_mode",
            _integer(self.pump_target_mode, "pump_target_mode", 0, 2),
        )
        if not isinstance(self.valve_open, bool):
            raise ValueError("valve_open must be boolean")
        if self.water_pumped_ml is not None:
            object.__setattr__(
                self,
                "water_pumped_ml",
                _number(self.water_pumped_ml, "water_pumped_ml", 0.0, 500.0),
            )


@dataclass(frozen=True)
class LiveShotEndedEvent:
    shot_id: str
    install_id: str
    machine_id: str
    timestamp_ms: int
    final_sequence: int
    elapsed_ms: int
    end_state: str
    schema_version: int = 1

    event_type: ClassVar[str] = "live_shot_ended"

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported live-shot schema_version")
        object.__setattr__(self, "shot_id", _identifier(self.shot_id, "shot_id"))
        object.__setattr__(self, "install_id", _identifier(self.install_id, "install_id"))
        object.__setattr__(self, "machine_id", _identifier(self.machine_id, "machine_id"))
        object.__setattr__(
            self,
            "timestamp_ms",
            _integer(self.timestamp_ms, "timestamp_ms", MIN_VALID_EPOCH_MS, MAX_INT64),
        )
        object.__setattr__(
            self,
            "final_sequence",
            _integer(self.final_sequence, "final_sequence", 0, 65_535),
        )
        object.__setattr__(self, "elapsed_ms", _integer(self.elapsed_ms, "elapsed_ms", 0, 65_535))
        if self.end_state not in {"finished", "manual_or_interrupted"}:
            raise ValueError("end_state is invalid")


LiveShotEvent = LiveShotStartedEvent | LiveShotSampleEvent | LiveShotEndedEvent


class LiveShotSessionStatus(StrEnum):
    ACTIVE = "active"
    ENDED = "ended"
    RECONCILED = "reconciled"
    EXPIRED = "expired"


@dataclass(frozen=True)
class LiveShotSession:
    shot_id: str
    install_id: str
    machine_id: str
    started_at_ms: int
    sample_interval_ms: int
    weight_source: str
    flow_source: str
    status: LiveShotSessionStatus = LiveShotSessionStatus.ACTIVE
    last_sequence: int | None = None
    sample_count: int = 0
    gap_count: int = 0
    ended_at_ms: int | None = None
    end_state: str | None = None
    reconciled_at_ms: int | None = None
    updated_at_ms: int = 0


@dataclass(frozen=True)
class LiveControlCommandEvent:
    """Canonical safety-validated 4 Hz leased live setpoint command emitted to a machine adapter."""

    shot_id: str
    install_id: str
    machine_id: str
    sequence: int
    timestamp_ms: int
    pump_mode: int
    pressure_target_bar: float
    flow_target_ml_s: float
    yield_stop_g: float
    full_envelope_mode: bool = False
    shadow_mode: bool = True
    lease_duration_ms: int = 750
    actor_inference_us: int = 0
    schema_version: int = 1

    event_type: ClassVar[str] = "live_control_command"

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported live-control schema_version")
        object.__setattr__(self, "shot_id", _identifier(self.shot_id, "shot_id"))
        object.__setattr__(self, "install_id", _identifier(self.install_id, "install_id"))
        object.__setattr__(self, "machine_id", _identifier(self.machine_id, "machine_id"))
        object.__setattr__(self, "sequence", _integer(self.sequence, "sequence", 0, 65_535))
        object.__setattr__(
            self,
            "timestamp_ms",
            _integer(self.timestamp_ms, "timestamp_ms", 0, MAX_INT64),
        )
        mode = _integer(self.pump_mode, "pump_mode", PUMP_TARGET_MODE_PRESSURE, PUMP_TARGET_MODE_FLOW)
        object.__setattr__(self, "pump_mode", mode)
        object.__setattr__(
            self,
            "pressure_target_bar",
            _number(self.pressure_target_bar, "pressure_target_bar", 0.5, 10.5),
        )
        object.__setattr__(
            self,
            "flow_target_ml_s",
            _number(self.flow_target_ml_s, "flow_target_ml_s", 0.4, 8.0),
        )
        object.__setattr__(
            self,
            "yield_stop_g",
            _number(self.yield_stop_g, "yield_stop_g", 10.0, 120.0),
        )
        if not isinstance(self.full_envelope_mode, bool):
            raise ValueError("full_envelope_mode must be boolean")
        if not isinstance(self.shadow_mode, bool):
            raise ValueError("shadow_mode must be boolean")
        object.__setattr__(
            self,
            "lease_duration_ms",
            _integer(self.lease_duration_ms, "lease_duration_ms", 250, 1000),
        )
        object.__setattr__(
            self,
            "actor_inference_us",
            _integer(self.actor_inference_us, "actor_inference_us", 0, 10_000_000),
        )


@dataclass(frozen=True)
class ActorTasteComparison:
    """Canonical Stage-2-only pairwise preference entry conditioning the 4 Hz Actor's H_bean."""

    comparison_id: str
    install_id: str
    machine_id: str
    bean_context_id: str
    winner_shot_id: str
    loser_shot_id: str
    confidence: float = 1.0
    created_at: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "comparison_id", _identifier(self.comparison_id, "comparison_id"))
        object.__setattr__(self, "install_id", _identifier(self.install_id, "install_id"))
        object.__setattr__(self, "machine_id", _identifier(self.machine_id, "machine_id"))
        object.__setattr__(self, "bean_context_id", _identifier(self.bean_context_id, "bean_context_id"))
        object.__setattr__(self, "winner_shot_id", _identifier(self.winner_shot_id, "winner_shot_id"))
        object.__setattr__(self, "loser_shot_id", _identifier(self.loser_shot_id, "loser_shot_id"))
        if self.winner_shot_id == self.loser_shot_id:
            raise ValueError("winner_shot_id and loser_shot_id must differ")
        object.__setattr__(self, "confidence", _number(self.confidence, "confidence", 0.05, 5.0))
        object.__setattr__(self, "created_at", _integer(self.created_at, "created_at", 0, MAX_INT64))
