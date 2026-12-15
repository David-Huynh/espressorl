from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping

from espresso_rl.domain.cpbo import (
    CPBO_CONFIGURATION_VERSION,
    ComparisonMode,
    RecipeDomain,
)
from espresso_rl.domain.cpbo_hydraulic_prior import (
    DEFAULT_COMPARISON_DECAY_SCALE,
    DEFAULT_DOSE_CONDUCTANCE_SLOPE,
    DEFAULT_MAX_GRINDER_SLOPE,
    DEFAULT_MIN_GRINDER_SLOPE,
    DEFAULT_MONOTONIC_GRINDER_SLOPE,
    DEFAULT_OBS_NOISE_LOG_G,
    DEFAULT_PRIOR_SLOPE_STD,
    DEFAULT_PRIOR_WEIGHT,
)


@dataclass(frozen=True)
class PreferenceGPConfig:
    """Observation noise and JND margin for the Stackelberg local residual preference GP."""

    sigma_pref: float = 0.20
    initial_gamma: float = 0.20

    def __post_init__(self) -> None:
        if not math.isfinite(self.sigma_pref) or self.sigma_pref <= 0:
            raise ValueError("sigma_pref must be positive and fixed within a run")
        if not math.isfinite(self.initial_gamma) or self.initial_gamma < 0:
            raise ValueError("initial_gamma must be nonnegative")


@dataclass(frozen=True)
class HydraulicPriorConfig:
    """Configuration for the 2D Stackelberg Kalman hydraulic prior and per-grinder warm-start."""

    enabled: bool = True
    prior_weight: float = DEFAULT_PRIOR_WEIGHT
    comparison_decay_scale: float = DEFAULT_COMPARISON_DECAY_SCALE
    default_grinder_slope: float = DEFAULT_MONOTONIC_GRINDER_SLOPE
    prior_slope_std: float = DEFAULT_PRIOR_SLOPE_STD
    min_grinder_slope: float = DEFAULT_MIN_GRINDER_SLOPE
    max_grinder_slope: float = DEFAULT_MAX_GRINDER_SLOPE
    dose_conductance_slope: float = DEFAULT_DOSE_CONDUCTANCE_SLOPE
    observation_noise_std: float = DEFAULT_OBS_NOISE_LOG_G
    max_abs_utility: float = 12.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("hydraulic prior enabled flag must be boolean")
        if not math.isfinite(self.prior_weight) or self.prior_weight < 0.0:
            raise ValueError("hydraulic prior_weight must be finite and nonnegative")
        for name in (
            "comparison_decay_scale",
            "default_grinder_slope",
            "prior_slope_std",
            "min_grinder_slope",
            "max_grinder_slope",
            "observation_noise_std",
            "max_abs_utility",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"hydraulic prior {name} must be positive and finite")
        if not math.isfinite(self.dose_conductance_slope) or self.dose_conductance_slope < 0.0:
            raise ValueError("dose_conductance_slope must be finite and nonnegative")
        if not (self.min_grinder_slope <= self.default_grinder_slope <= self.max_grinder_slope):
            raise ValueError("default_grinder_slope must lie within [min_grinder_slope, max_grinder_slope]")


@dataclass(frozen=True)
class TrustRegionConfig:
    initial_length: float = 0.8
    minimum_length: float = 0.5**7
    maximum_length: float = 1.6
    success_tolerance: int = 3
    failure_tolerance: int = 2
    shape_factor_min: float = 0.20
    shape_factor_max: float = 5.0
    max_grind_step_per_shot: float | None = None
    max_dose_step_per_shot_g: float | None = None
    calibrated_step_expansion_mult: float = 2.0

    def __post_init__(self) -> None:
        if not 0 < self.minimum_length < self.initial_length <= self.maximum_length:
            raise ValueError("trust-region length bounds are invalid")
        if self.success_tolerance < 1 or self.failure_tolerance < 1:
            raise ValueError("trust-region transition tolerances must be positive")
        if not 0 < self.shape_factor_min <= 1 <= self.shape_factor_max:
            raise ValueError("trust-region shape factor bounds are invalid")
        if self.max_grind_step_per_shot is not None:
            v = float(self.max_grind_step_per_shot)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError("max_grind_step_per_shot must be positive and finite")
        if self.max_dose_step_per_shot_g is not None:
            v = float(self.max_dose_step_per_shot_g)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError("max_dose_step_per_shot_g must be positive and finite")
        if not math.isfinite(self.calibrated_step_expansion_mult) or self.calibrated_step_expansion_mult < 1.0:
            raise ValueError("calibrated_step_expansion_mult must be >= 1.0")

    @classmethod
    def safe_wide_search(
        cls,
        *,
        max_grind_step_per_shot: float = 4.0,
        max_dose_step_per_shot_g: float = 1.0,
        initial_length: float = 0.45,
        calibrated_step_expansion_mult: float = 2.0,
    ) -> "TrustRegionConfig":
        """Safe per-shot trust-region policy for wide default grind domains (`+/- 25` steps).

        Caps blind Shot 1->2 grind jumps until the grinder's real sensitivity is observed, then
        permits controlled expansion while keeping every step strictly bounded.
        """
        return cls(
            initial_length=initial_length,
            max_grind_step_per_shot=max_grind_step_per_shot,
            max_dose_step_per_shot_g=max_dose_step_per_shot_g,
            calibrated_step_expansion_mult=calibrated_step_expansion_mult,
        )


@dataclass(frozen=True)
class CPBOConfig:
    profile_name: str = "application"
    comparison_mode: ComparisonMode = ComparisonMode.BEST_INCUMBENT
    random_seed: int = 17
    model: PreferenceGPConfig = field(default_factory=PreferenceGPConfig)
    trust_region: TrustRegionConfig = field(default_factory=TrustRegionConfig)
    hydraulic_prior: HydraulicPriorConfig = field(default_factory=HydraulicPriorConfig)
    recipe_domain: RecipeDomain = field(default_factory=RecipeDomain)
    stepped_grind_resolution: float = 1.0
    stepless_grind_resolution: float = 0.1
    dose_resolution_g: float = 0.1
    target_output_resolution_g: float = 0.1
    checkpoint_max_bytes: int = 4 * 1024 * 1024
    configuration_version: str = CPBO_CONFIGURATION_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "comparison_mode", ComparisonMode(self.comparison_mode))
        if self.profile_name != "application":
            raise ValueError("CPBO profile_name must be application")
        if not self.configuration_version.strip():
            raise ValueError("CPBO configuration_version is required")
        if self.random_seed < 0 or self.checkpoint_max_bytes < 1:
            raise ValueError("CPBO seed and checkpoint limit are invalid")
        for name in (
            "stepped_grind_resolution",
            "stepless_grind_resolution",
            "dose_resolution_g",
            "target_output_resolution_g",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["comparison_mode"] = self.comparison_mode.value
        return value

    @property
    def effective_configuration_version(self) -> str:
        payload = self.to_dict()
        declared_version = str(payload.pop("configuration_version"))
        payload.pop("recipe_domain")
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]
        return f"{declared_version}:{digest}"


def application_cpbo_config() -> CPBOConfig:
    """Default 2D Stackelberg Prior-Mean BO runtime settings."""

    return CPBOConfig(trust_region=TrustRegionConfig(initial_length=0.1))


def cpbo_config_from_dict(value: Mapping[str, Any] | None) -> CPBOConfig:
    if value is None:
        return application_cpbo_config()
    if not isinstance(value, Mapping):
        raise ValueError("cpbo configuration must be an object")
    allowed = set(CPBOConfig.__dataclass_fields__)
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"unknown CPBO configuration fields: {', '.join(unknown)}")
    base = application_cpbo_config()
    kwargs: dict[str, Any] = {}
    nested = {
        "model": PreferenceGPConfig,
        "trust_region": TrustRegionConfig,
        "hydraulic_prior": HydraulicPriorConfig,
        "recipe_domain": RecipeDomain,
    }
    for key, raw in value.items():
        if key in nested:
            if not isinstance(raw, Mapping):
                raise ValueError(f"cpbo.{key} must be an object")
            current = getattr(base, key)
            field_names = set(current.__dataclass_fields__)
            nested_unknown = sorted(set(raw) - field_names)
            if nested_unknown:
                raise ValueError(f"unknown cpbo.{key} fields: {', '.join(nested_unknown)}")
            kwargs[key] = replace(current, **dict(raw))
        elif key == "comparison_mode":
            kwargs[key] = ComparisonMode(raw)
        else:
            kwargs[key] = raw
    return replace(base, **kwargs)
