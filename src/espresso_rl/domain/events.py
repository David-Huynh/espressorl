from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .models import (
    GrinderAdjustmentMode,
    GrinderCalibrationMode,
    GrinderStepDirection,
    MachineState,
    RecommendationApplyStatus,
    RecommendationDecision,
    Recipe,
    ShotType,
)
from .optimization import DEFAULT_OPTIMIZER_MODE, normalize_optimizer_mode
from .cpbo import (
    CPBOProfile,
    ComparisonMode,
    OptimizerControlAction,
    PreferenceLabel,
    RecipeDomain,
)
from .recipe_limits import (
    RECIPE_DOMAIN_DOSE_MAX_G,
    RECIPE_DOMAIN_DOSE_MIN_G,
    RECIPE_DOMAIN_GRIND_RADIUS_MAX_STEPS,
    RECIPE_DOMAIN_OUTPUT_MAX_G,
    RECIPE_DOMAIN_OUTPUT_MIN_G,
)
from .taste_goal import TasteGoal

VALID_CORRECTION_TAGS = {
    "changed_manually",
    "bad_puck_prep",
    "channeling_suspected",
    "utility_brew",
    "did_not_follow_grind",
    "did_not_follow_dose",
    "did_not_follow_yield",
}

VALID_FINAL_PHASE_TYPES = {"preinfusion", "brew"}
VALID_FINAL_PUMP_TARGETS = {"simple", "pressure", "flow"}
VALID_SHOT_END_STATES = {"finished", "manual_or_interrupted", "unknown"}
VALID_PUMP_TARGET_MODES = {0, 1, 2}
_HEX_CHARS = set("0123456789abcdefABCDEF")


def _number(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must contain only finite numbers")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain only finite numbers") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{field_name} must contain only finite numbers")
    return parsed


def _numbers(values: list[Any], field_name: str) -> list[float]:
    try:
        return [_number(v, field_name) for v in values]
    except TypeError as exc:
        raise ValueError(f"{field_name} must contain only finite numbers") from exc


def _pump_target_modes(values: list[Any], field_name: str) -> list[int]:
    try:
        modes = [int(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain only pump target mode codes") from exc
    if any(isinstance(v, bool) for v in values) or any(mode not in VALID_PUMP_TARGET_MODES for mode in modes):
        raise ValueError(f"{field_name} must contain only pump target mode codes")
    return modes


def _optional_string(value: Any, field_name: str, max_len: int = 120) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a short string")
    parsed = value.strip()
    if not parsed:
        return None
    if len(parsed) > max_len:
        raise ValueError(f"{field_name} must be a short string")
    return parsed


def _optional_enum(value: Any, field_name: str, allowed: set[str]) -> str | None:
    parsed = _optional_string(value, field_name, max_len=80)
    if parsed is None:
        return None
    if parsed not in allowed:
        raise ValueError(f"{field_name} is invalid")
    return parsed


def _optional_int_range(value: Any, field_name: str, minimum: int, maximum: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} out of range")
    if not minimum <= value <= maximum:
        raise ValueError(f"{field_name} out of range")
    return value


def _optional_number_range(value: Any, field_name: str, minimum: float, maximum: float) -> float | None:
    if value is None:
        return None
    parsed = _number(value, field_name)
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{field_name} out of range")
    return parsed


@dataclass(frozen=True)
class ShotProfileEvent:
    shot_id: str
    install_id: str
    machine_id: str
    machine_adapter: str
    timestamp: int
    time_ms: list[float]
    pressure: list[float]
    target_pressure: list[float]
    pump_flow: list[float]
    target_flow: list[float]
    beverage_flow: list[float]
    weight: list[float]
    microns_per_step: float
    dose_in_g: float
    target_yield_g: float
    schema_version: int = 1
    grind_observed: bool = True
    dose_observed: bool = True
    dose_target_g: float | None = None
    dose_target_confirmed: bool = False
    target_yield_observed: bool = True
    temperature: list[float] | None = None
    target_temperature: list[float] | None = None
    pump_target_mode: list[int] | None = None
    valve_open: list[bool] | None = None
    relative_grind_steps_from_reference: float | None = None
    beverage_out_g: float | None = None
    beverage_out_observation: str | None = None
    predicted_final_beverage_out_g: float | None = None
    predictive_stop_applied: bool = False
    predictive_stop_delay_ms: float | None = None
    predictive_stop_rate_g_per_s: float | None = None
    predictive_stop_lead_g: float | None = None
    shot_time_s: float | None = None
    bean_context_id: str | None = None
    bean_context_name: str | None = None
    grinder_context_id: str | None = None
    taste_goal: TasteGoal = field(default_factory=TasteGoal.balanced)
    grinder_calibration_mode: GrinderCalibrationMode = GrinderCalibrationMode.RELATIVE_CALIBRATED
    grinder_step_direction: GrinderStepDirection = GrinderStepDirection.HIGHER_IS_FINER
    grinder_adjustment_mode: GrinderAdjustmentMode = GrinderAdjustmentMode.STEPPED
    grinder_reference_label: str = "reference"
    current_absolute_step: float | None = None
    absolute_reference_step: float | None = None
    recommendation_id: str | None = None
    shot_type: ShotType = ShotType.ESPRESSO
    utility: bool = False
    exclude_from_local_optimization: bool = False
    local_optimization_enabled: bool = True
    community_upload_enabled: bool | None = None
    optimization_weight: float | None = None
    weight_source: str | None = None
    flow_source: str | None = None
    flow_units: str | None = None
    pump_flow_source: str | None = None
    pump_flow_units: str | None = None
    pump_flow_calibration_required: bool = False
    profile_id: str | None = None
    profile_label: str | None = None
    raw_profile_hash: str | None = None
    profile_type: str | None = None
    profile_phase_count: int | None = None
    final_phase_index: int | None = None
    final_phase_name: str | None = None
    final_phase_type: str | None = None
    final_phase_elapsed_s: float | None = None
    final_pump_target: str | None = None
    final_target_pressure: float | None = None
    final_target_flow: float | None = None
    final_valve_open: bool | None = None
    profile_temperature_c: float | None = None
    final_phase_temperature_c: float | None = None
    shot_end_state: str | None = None

    event_type: str = field(default="shot_profile", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported shot profile schema_version")
        object.__setattr__(self, "shot_type", ShotType(self.shot_type))
        object.__setattr__(self, "time_ms", _numbers(self.time_ms, "time_ms"))
        for name in ("pressure", "target_pressure", "pump_flow", "target_flow", "beverage_flow", "weight"):
            object.__setattr__(self, name, _numbers(getattr(self, name), name))
        for name in ("temperature", "target_temperature"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _numbers(value, name))
        if self.pump_target_mode is not None:
            object.__setattr__(self, "pump_target_mode", _pump_target_modes(self.pump_target_mode, "pump_target_mode"))
        if self.valve_open is not None:
            if not isinstance(self.valve_open, list) or any(not isinstance(value, bool) for value in self.valve_open):
                raise ValueError("valve_open must contain only booleans")
        object.__setattr__(self, "microns_per_step", _number(self.microns_per_step, "microns_per_step"))
        object.__setattr__(self, "dose_in_g", _number(self.dose_in_g, "dose_in_g"))
        if self.dose_target_g is not None:
            object.__setattr__(
                self,
                "dose_target_g",
                _number(self.dose_target_g, "dose_target_g"),
            )
        elif self.dose_observed:
            # A measured dose is a valid recipe realization when no separate
            # commanded target was supplied by the machine adapter.
            object.__setattr__(self, "dose_target_g", self.dose_in_g)
        object.__setattr__(self, "target_yield_g", _number(self.target_yield_g, "target_yield_g"))
        for field_name in (
            "grind_observed",
            "dose_observed",
            "dose_target_confirmed",
            "target_yield_observed",
            "predictive_stop_applied",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"{field_name} must be boolean")
        if self.relative_grind_steps_from_reference is not None:
            object.__setattr__(self, "relative_grind_steps_from_reference", _number(self.relative_grind_steps_from_reference, "relative_grind_steps_from_reference"))
        else:
            object.__setattr__(self, "grind_observed", False)
        object.__setattr__(
            self,
            "grinder_calibration_mode",
            GrinderCalibrationMode(self.grinder_calibration_mode),
        )
        object.__setattr__(
            self,
            "grinder_step_direction",
            GrinderStepDirection(self.grinder_step_direction),
        )
        object.__setattr__(
            self,
            "grinder_adjustment_mode",
            GrinderAdjustmentMode(self.grinder_adjustment_mode),
        )
        object.__setattr__(
            self,
            "grinder_reference_label",
            _optional_string(self.grinder_reference_label, "grinder_reference_label", 80) or "reference",
        )
        if self.current_absolute_step is not None:
            object.__setattr__(
                self,
                "current_absolute_step",
                _number(self.current_absolute_step, "current_absolute_step"),
            )
        if self.absolute_reference_step is not None:
            object.__setattr__(
                self,
                "absolute_reference_step",
                _number(self.absolute_reference_step, "absolute_reference_step"),
            )
        if self.beverage_out_g is not None:
            object.__setattr__(self, "beverage_out_g", _number(self.beverage_out_g, "beverage_out_g"))
        object.__setattr__(
            self,
            "beverage_out_observation",
            _optional_string(self.beverage_out_observation, "beverage_out_observation", 40),
        )
        for field_name in (
            "predicted_final_beverage_out_g",
            "predictive_stop_delay_ms",
            "predictive_stop_rate_g_per_s",
            "predictive_stop_lead_g",
        ):
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, _number(value, field_name))
        if self.shot_time_s is not None:
            object.__setattr__(self, "shot_time_s", _number(self.shot_time_s, "shot_time_s"))
        object.__setattr__(self, "bean_context_id", _optional_string(self.bean_context_id, "bean_context_id", 160))
        object.__setattr__(self, "bean_context_name", _optional_string(self.bean_context_name, "bean_context_name"))
        object.__setattr__(self, "grinder_context_id", _optional_string(self.grinder_context_id, "grinder_context_id"))
        if not isinstance(self.taste_goal, TasteGoal):
            object.__setattr__(self, "taste_goal", TasteGoal.from_dict(self.taste_goal))
        if self.optimization_weight is not None:
            object.__setattr__(self, "optimization_weight", _number(self.optimization_weight, "optimization_weight"))
        if self.community_upload_enabled is not None and not isinstance(self.community_upload_enabled, bool):
            raise ValueError("community_upload_enabled must be boolean")
        object.__setattr__(self, "weight_source", _optional_string(self.weight_source, "weight_source", 80))
        object.__setattr__(self, "flow_source", _optional_string(self.flow_source, "flow_source", 80))
        object.__setattr__(self, "flow_units", _optional_string(self.flow_units, "flow_units", 40))
        object.__setattr__(self, "pump_flow_source", _optional_string(self.pump_flow_source, "pump_flow_source", 80))
        object.__setattr__(self, "pump_flow_units", _optional_string(self.pump_flow_units, "pump_flow_units", 40))
        object.__setattr__(self, "profile_id", _optional_string(self.profile_id, "profile_id", 120))
        object.__setattr__(self, "profile_label", _optional_string(self.profile_label, "profile_label", 120))
        object.__setattr__(self, "raw_profile_hash", _optional_sha256(self.raw_profile_hash, "raw_profile_hash"))
        object.__setattr__(self, "profile_type", _optional_string(self.profile_type, "profile_type", 80))
        object.__setattr__(
            self,
            "profile_phase_count",
            _optional_int_range(self.profile_phase_count, "profile_phase_count", 0, 100),
        )
        object.__setattr__(
            self,
            "final_phase_index",
            _optional_int_range(self.final_phase_index, "final_phase_index", 0, 100),
        )
        object.__setattr__(self, "final_phase_name", _optional_string(self.final_phase_name, "final_phase_name", 120))
        object.__setattr__(
            self,
            "final_phase_type",
            _optional_enum(self.final_phase_type, "final_phase_type", VALID_FINAL_PHASE_TYPES),
        )
        object.__setattr__(
            self,
            "final_phase_elapsed_s",
            _optional_number_range(self.final_phase_elapsed_s, "final_phase_elapsed_s", 0, 600),
        )
        object.__setattr__(
            self,
            "final_pump_target",
            _optional_enum(self.final_pump_target, "final_pump_target", VALID_FINAL_PUMP_TARGETS),
        )
        object.__setattr__(
            self,
            "final_target_pressure",
            _optional_number_range(self.final_target_pressure, "final_target_pressure", 0, 15),
        )
        object.__setattr__(
            self,
            "final_target_flow",
            _optional_number_range(self.final_target_flow, "final_target_flow", 0, 25),
        )
        if self.final_valve_open is not None and not isinstance(self.final_valve_open, bool):
            raise ValueError("final_valve_open must be boolean")
        object.__setattr__(
            self,
            "profile_temperature_c",
            _optional_number_range(self.profile_temperature_c, "profile_temperature_c", 0, 160),
        )
        object.__setattr__(
            self,
            "final_phase_temperature_c",
            _optional_number_range(self.final_phase_temperature_c, "final_phase_temperature_c", 0, 160),
        )
        object.__setattr__(
            self,
            "shot_end_state",
            _optional_enum(self.shot_end_state, "shot_end_state", VALID_SHOT_END_STATES),
        )
        lengths = {
            len(self.time_ms),
            len(self.pressure),
            len(self.target_pressure),
            len(self.pump_flow),
            len(self.target_flow),
            len(self.beverage_flow),
            len(self.weight),
        }
        if self.temperature is not None:
            lengths.add(len(self.temperature))
        if self.target_temperature is not None:
            lengths.add(len(self.target_temperature))
        if self.pump_target_mode is not None:
            lengths.add(len(self.pump_target_mode))
        if self.valve_open is not None:
            lengths.add(len(self.valve_open))
        if len(lengths) != 1:
            raise ValueError("shot profile arrays must have matching lengths")
        if len(self.time_ms) > 500:
            raise ValueError("shot profile arrays must not exceed 500 samples")
        if any(value < 0 for value in self.time_ms) or any(
            current <= previous
            for previous, current in zip(self.time_ms, self.time_ms[1:])
        ):
            raise ValueError("time_ms must be nonnegative and strictly increasing")
        if self.microns_per_step <= 0:
            raise ValueError("microns_per_step must be positive")
        if self.dose_in_g <= 0:
            raise ValueError("dose_in_g must be positive")
        if self.dose_target_g is not None and self.dose_target_g <= 0:
            raise ValueError("dose_target_g must be positive when present")
        if self.target_yield_g <= 0:
            raise ValueError("target_yield_g must be positive")
        if self.beverage_out_g is not None and self.beverage_out_g <= 0:
            raise ValueError("beverage_out_g must be positive when present")
        if (
            self.predicted_final_beverage_out_g is not None
            and self.predicted_final_beverage_out_g <= 0
        ):
            raise ValueError("predicted_final_beverage_out_g must be positive when present")
        for field_name in (
            "predictive_stop_delay_ms",
            "predictive_stop_rate_g_per_s",
            "predictive_stop_lead_g",
        ):
            value = getattr(self, field_name)
            if value is not None and value < 0:
                raise ValueError(f"{field_name} must be nonnegative when present")
        if self.shot_time_s is not None and self.shot_time_s <= 0:
            raise ValueError("shot_time_s must be positive when present")
        if self.optimization_weight is not None and not 0.0 <= self.optimization_weight <= 1.0:
            raise ValueError("optimization_weight must be between 0 and 1")


@dataclass(frozen=True)
class PreferenceFeedbackEvent:
    optimization_run_id: str
    new_shot_id: str
    anchor_shot_id: str
    label: PreferenceLabel | None
    install_id: str
    machine_id: str
    timestamp: int
    taste_goal: TasteGoal = field(default_factory=TasteGoal.balanced)
    comparison_mode: ComparisonMode | None = None
    source: str = "unknown"
    schema_version: int = 1
    abstained: bool = False

    event_type: str = field(default="preference_feedback", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported preference feedback schema_version")
        for field_name in (
            "optimization_run_id",
            "new_shot_id",
            "anchor_shot_id",
            "install_id",
            "machine_id",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValueError(f"{field_name} is invalid")
        if self.new_shot_id == self.anchor_shot_id:
            raise ValueError("preference feedback requires distinct physical shots")
        if self.timestamp < 0:
            raise ValueError("preference feedback timestamp must be nonnegative")
        if not isinstance(self.source, str) or not self.source.strip() or len(self.source) > 80:
            raise ValueError("preference feedback source is invalid")
        if not isinstance(self.abstained, bool) or self.abstained != (self.label is None):
            raise ValueError("abstention must have no preference label")
        if self.label is not None:
            object.__setattr__(self, "label", PreferenceLabel(self.label))
        if not isinstance(self.taste_goal, TasteGoal):
            object.__setattr__(self, "taste_goal", TasteGoal.from_dict(self.taste_goal))
        if self.comparison_mode is not None:
            object.__setattr__(self, "comparison_mode", ComparisonMode(self.comparison_mode))


@dataclass(frozen=True)
class ShotCorrectionEvent:
    shot_id: str
    install_id: str
    machine_id: str
    timestamp: int
    exclude_from_local_optimization: bool | None = None
    shot_type: ShotType | None = None
    grind_followed: bool | None = None
    dose_followed: bool | None = None
    yield_followed: bool | None = None
    relative_grind_steps_from_reference: float | None = None
    current_absolute_step: float | None = None
    dose_in_g: float | None = None
    target_yield_g: float | None = None
    beverage_out_g: float | None = None
    correction_tags: list[str] = field(default_factory=list)
    source: str = "unknown"
    schema_version: int = 1

    event_type: str = field(default="shot_correction", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported correction schema_version")
        for field_name in ("shot_id", "install_id", "machine_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValueError(f"{field_name} is invalid")
        if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, int) or self.timestamp < 0:
            raise ValueError("shot correction timestamp must be a nonnegative integer")
        for field_name in (
            "exclude_from_local_optimization",
            "grind_followed",
            "dose_followed",
            "yield_followed",
        ):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{field_name} must be boolean")
        if self.shot_type is not None:
            object.__setattr__(self, "shot_type", ShotType(self.shot_type))
        numeric_limits = {
            "relative_grind_steps_from_reference": (
                -RECIPE_DOMAIN_GRIND_RADIUS_MAX_STEPS,
                RECIPE_DOMAIN_GRIND_RADIUS_MAX_STEPS,
            ),
            "current_absolute_step": (-1_000_000.0, 1_000_000.0),
            "dose_in_g": (RECIPE_DOMAIN_DOSE_MIN_G, RECIPE_DOMAIN_DOSE_MAX_G),
            "target_yield_g": (RECIPE_DOMAIN_OUTPUT_MIN_G, RECIPE_DOMAIN_OUTPUT_MAX_G),
            "beverage_out_g": (RECIPE_DOMAIN_OUTPUT_MIN_G, RECIPE_DOMAIN_OUTPUT_MAX_G),
        }
        for field_name, (minimum, maximum) in numeric_limits.items():
            value = getattr(self, field_name)
            if value is None:
                continue
            parsed = _number(value, field_name)
            if not minimum <= parsed <= maximum:
                raise ValueError(f"{field_name} is outside the integrity envelope")
            object.__setattr__(self, field_name, parsed)
        if not isinstance(self.correction_tags, list) or any(
            not isinstance(tag, str) for tag in self.correction_tags
        ):
            raise ValueError("correction_tags must be a string array")
        invalid_tags = set(self.correction_tags) - VALID_CORRECTION_TAGS
        if invalid_tags:
            raise ValueError(f"invalid correction tags: {sorted(invalid_tags)}")
        if not isinstance(self.source, str) or not self.source.strip() or len(self.source) > 80:
            raise ValueError("shot correction source is invalid")
        mutable_fields = (
            self.exclude_from_local_optimization,
            self.shot_type,
            self.grind_followed,
            self.dose_followed,
            self.yield_followed,
            self.relative_grind_steps_from_reference,
            self.current_absolute_step,
            self.dose_in_g,
            self.target_yield_g,
            self.beverage_out_g,
        )
        if not any(value is not None for value in mutable_fields) and not self.correction_tags:
            raise ValueError("shot correction contains no changes")


@dataclass(frozen=True)
class UploadQueueMaintenanceEvent:
    install_id: str
    machine_id: str
    timestamp: int
    action: str = "requeue_valid_rejected"
    limit: int = 25
    bean_context_id: str | None = None
    grinder_context_id: str | None = None
    local_record_id: str | None = None
    source: str = "unknown"
    schema_version: int = 1

    event_type: str = field(default="upload_queue_maintenance", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported upload maintenance schema_version")
        if self.action not in {"requeue_valid_rejected", "purge_rejected"}:
            raise ValueError("unsupported upload maintenance action")
        if not 1 <= int(self.limit) <= 500:
            raise ValueError("upload maintenance limit must be between 1 and 500")
        object.__setattr__(self, "limit", int(self.limit))
        object.__setattr__(self, "grinder_context_id", _optional_string(self.grinder_context_id, "grinder_context_id"))
        object.__setattr__(self, "local_record_id", _optional_string(self.local_record_id, "local_record_id", 160))


@dataclass(frozen=True)
class LocalResetEvent:
    install_id: str
    machine_id: str
    timestamp: int
    scope: str = "all"
    dry_run: bool = False
    source: str = "unknown"
    schema_version: int = 1

    event_type: str = field(default="local_reset", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported local reset schema_version")
        if self.scope != "all":
            raise ValueError("unsupported local reset scope")
        if not isinstance(self.dry_run, bool):
            raise ValueError("dry_run must be boolean")
        object.__setattr__(self, "source", _optional_string(self.source, "source", 80) or "unknown")


@dataclass(frozen=True)
class RecommendationDecisionEvent:
    recommendation_id: str
    decision: RecommendationDecision
    timestamp: int
    install_id: str | None = None
    machine_id: str | None = None
    edited_fields: dict[str, Any] = field(default_factory=dict)
    source: str = "unknown"
    schema_version: int = 1

    event_type: str = field(default="recommendation_decision", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported decision schema_version")
        object.__setattr__(self, "decision", RecommendationDecision(self.decision))
        allowed_edits = {
            "projected_relative_step_from_reference",
            "next_dose_g",
            "target_yield_g",
        }
        unknown = set(self.edited_fields) - allowed_edits
        if unknown:
            raise ValueError(f"unsupported edited fields: {sorted(unknown)}")
        for name, value in self.edited_fields.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"edited field {name} must be numeric and finite")
            if name in {"next_dose_g", "target_yield_g"} and value <= 0:
                raise ValueError(f"edited field {name} must be positive")


@dataclass(frozen=True)
class RecommendationApplyEvent:
    recommendation_id: str
    status: RecommendationApplyStatus
    timestamp: int
    install_id: str | None = None
    machine_id: str | None = None
    applied_fields: dict[str, Any] = field(default_factory=dict)
    manual_fields: list[str] = field(default_factory=list)
    failed_fields: dict[str, Any] = field(default_factory=dict)
    message: str | None = None
    source: str = "unknown"
    schema_version: int = 1

    event_type: str = field(default="recommendation_apply", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported apply schema_version")
        object.__setattr__(self, "status", RecommendationApplyStatus(self.status))
        allowed_fields = {
            "projected_relative_step_from_reference",
            "projected_relative_grind_um_from_reference",
            "next_dose_g",
            "target_yield_g",
            "target_ratio",
        }
        unknown_applied = set(self.applied_fields) - allowed_fields
        if unknown_applied:
            raise ValueError(f"unsupported applied fields: {sorted(unknown_applied)}")
        unknown_failed = set(self.failed_fields) - allowed_fields
        if unknown_failed:
            raise ValueError(f"unsupported failed fields: {sorted(unknown_failed)}")
        unknown_manual = set(self.manual_fields) - allowed_fields
        if unknown_manual:
            raise ValueError(f"unsupported manual fields: {sorted(unknown_manual)}")


@dataclass(frozen=True)
class MachineStateEvent:
    install_id: str
    machine_id: str
    machine_adapter: str
    timestamp: int
    state: MachineState
    schema_version: int = 1
    bean_context_id: str | None = None
    bean_context_name: str | None = None
    grinder_context_id: str | None = None
    taste_goal: TasteGoal = field(default_factory=TasteGoal.balanced)
    grinder_calibration_mode: GrinderCalibrationMode = GrinderCalibrationMode.RELATIVE_CALIBRATED
    grinder_step_direction: GrinderStepDirection = GrinderStepDirection.HIGHER_IS_FINER
    grinder_adjustment_mode: GrinderAdjustmentMode = GrinderAdjustmentMode.STEPPED
    grinder_reference_label: str = "reference"
    relative_grind_steps_from_reference: float | None = None
    microns_per_step: float | None = None
    current_absolute_step: float | None = None
    absolute_reference_step: float | None = None
    dose_in_g: float | None = None
    target_yield_g: float | None = None
    profile_id: str | None = None
    profile_label: str | None = None
    raw_profile_hash: str | None = None
    community_upload_enabled: bool | None = None
    source: str = "unknown"

    event_type: str = field(default="machine_state", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported machine state schema_version")
        object.__setattr__(self, "state", MachineState(self.state))
        object.__setattr__(self, "bean_context_id", _optional_string(self.bean_context_id, "bean_context_id", 160))
        object.__setattr__(self, "bean_context_name", _optional_string(self.bean_context_name, "bean_context_name"))
        object.__setattr__(self, "grinder_context_id", _optional_string(self.grinder_context_id, "grinder_context_id"))
        if not isinstance(self.taste_goal, TasteGoal):
            object.__setattr__(self, "taste_goal", TasteGoal.from_dict(self.taste_goal))
        object.__setattr__(
            self,
            "grinder_calibration_mode",
            GrinderCalibrationMode(self.grinder_calibration_mode),
        )
        object.__setattr__(
            self,
            "grinder_step_direction",
            GrinderStepDirection(self.grinder_step_direction),
        )
        object.__setattr__(
            self,
            "grinder_adjustment_mode",
            GrinderAdjustmentMode(self.grinder_adjustment_mode),
        )
        object.__setattr__(
            self,
            "grinder_reference_label",
            _optional_string(self.grinder_reference_label, "grinder_reference_label", 80) or "reference",
        )
        if self.current_absolute_step is not None:
            object.__setattr__(
                self,
                "current_absolute_step",
                _number(self.current_absolute_step, "current_absolute_step"),
            )
        if self.absolute_reference_step is not None:
            object.__setattr__(
                self,
                "absolute_reference_step",
                _number(self.absolute_reference_step, "absolute_reference_step"),
            )
        if self.microns_per_step is not None and self.microns_per_step <= 0:
            raise ValueError("microns_per_step must be positive when present")
        if self.dose_in_g is not None and self.dose_in_g <= 0:
            raise ValueError("dose_in_g must be positive when present")
        if self.target_yield_g is not None and self.target_yield_g <= 0:
            raise ValueError("target_yield_g must be positive when present")
        if self.community_upload_enabled is not None and not isinstance(self.community_upload_enabled, bool):
            raise ValueError("community_upload_enabled must be boolean")
        object.__setattr__(self, "profile_id", _optional_string(self.profile_id, "profile_id", 120))
        object.__setattr__(self, "profile_label", _optional_string(self.profile_label, "profile_label", 160))
        object.__setattr__(self, "raw_profile_hash", _optional_sha256(self.raw_profile_hash, "raw_profile_hash"))

    def current_recipe(self, *, fallback_microns_per_step: float | None = None) -> Recipe | None:
        effective_microns = (
            self.microns_per_step
            if self.microns_per_step is not None
            else fallback_microns_per_step
        )
        if (
            self.relative_grind_steps_from_reference is None
            or effective_microns is None
            or not math.isfinite(float(effective_microns))
            or float(effective_microns) <= 0.0
            or self.dose_in_g is None
            or self.target_yield_g is None
        ):
            return None
        return Recipe(
            relative_grind_steps_from_reference=self.relative_grind_steps_from_reference,
            microns_per_step=float(effective_microns),
            dose_g=self.dose_in_g,
            target_yield_g=self.target_yield_g,
            grinder_step_direction=self.grinder_step_direction,
            grinder_adjustment_mode=self.grinder_adjustment_mode,
        )


@dataclass(frozen=True)
class OptimizerSettingsEvent:
    install_id: str
    machine_id: str
    timestamp: int
    optimizer_mode: str = DEFAULT_OPTIMIZER_MODE
    cpbo_profile_name: CPBOProfile = CPBOProfile.APPLICATION
    cpbo_comparison_mode: ComparisonMode = ComparisonMode.BEST_INCUMBENT
    schema_version: int = 1
    bean_context_id: str | None = None
    grinder_context_id: str | None = None
    profile_id: str | None = None
    profile_label: str | None = None
    taste_goal: TasteGoal = field(default_factory=TasteGoal.balanced)
    recipe_domain: RecipeDomain | None = None
    live_assist_enabled: bool | None = None
    taste_learning_enabled: bool | None = None
    local_optimization_enabled: bool | None = None
    source: str = "unknown"

    event_type: str = field(default="optimizer_settings", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported optimizer settings schema_version")
        object.__setattr__(self, "optimizer_mode", normalize_optimizer_mode(self.optimizer_mode))
        object.__setattr__(self, "cpbo_profile_name", CPBOProfile(self.cpbo_profile_name))
        object.__setattr__(self, "cpbo_comparison_mode", ComparisonMode(self.cpbo_comparison_mode))
        object.__setattr__(self, "bean_context_id", _optional_string(self.bean_context_id, "bean_context_id", 160))
        object.__setattr__(self, "grinder_context_id", _optional_string(self.grinder_context_id, "grinder_context_id"))
        object.__setattr__(self, "profile_id", _optional_string(self.profile_id, "profile_id"))
        object.__setattr__(self, "profile_label", _optional_string(self.profile_label, "profile_label", 160))
        if not isinstance(self.taste_goal, TasteGoal):
            object.__setattr__(self, "taste_goal", TasteGoal.from_dict(self.taste_goal))
        if self.recipe_domain is not None and not isinstance(self.recipe_domain, RecipeDomain):
            object.__setattr__(self, "recipe_domain", RecipeDomain.from_dict(self.recipe_domain))
        for flag_name in ("live_assist_enabled", "taste_learning_enabled", "local_optimization_enabled"):
            val = getattr(self, flag_name)
            if val is not None and not isinstance(val, bool):
                raise ValueError(f"{flag_name} must be boolean when provided")
        object.__setattr__(self, "source", _optional_string(self.source, "source", 80) or "unknown")


@dataclass(frozen=True)
class OptimizerControlEvent:
    request_id: str
    optimization_run_id: str
    action: OptimizerControlAction
    install_id: str
    machine_id: str
    timestamp: int
    bean_context_id: str | None = None
    source: str = "unknown"
    schema_version: int = 1

    event_type: str = field(default="optimizer_control", init=False)

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("unsupported optimizer control schema_version")
        for field_name in (
            "request_id",
            "optimization_run_id",
            "install_id",
            "machine_id",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValueError(f"optimizer control {field_name} is invalid")
        if (
            isinstance(self.timestamp, bool)
            or not isinstance(self.timestamp, int)
            or self.timestamp < 0
        ):
            raise ValueError("optimizer control timestamp must be a nonnegative integer")
        object.__setattr__(self, "action", OptimizerControlAction(self.action))
        object.__setattr__(
            self,
            "bean_context_id",
            _optional_string(self.bean_context_id, "bean_context_id", 160),
        )
        object.__setattr__(
            self,
            "source",
            _optional_string(self.source, "source", 80) or "unknown",
        )


def _optional_sha256(value: Any, field_name: str) -> str | None:
    parsed = _optional_string(value, field_name, 64)
    if parsed is None:
        return None
    if len(parsed) != 64 or any(ch not in _HEX_CHARS for ch in parsed):
        raise ValueError(f"{field_name} must be a sha256 hex digest")
    return parsed.lower()
