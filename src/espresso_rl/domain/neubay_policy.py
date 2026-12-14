from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.domain.hydraulic_control import ControlCommand
from espresso_rl.domain.optimization import (
    CONTROL_MODE_ADAPTIVE,
    CONTROL_MODE_FLOW_ONLY,
    CONTROL_MODE_PRESSURE_ONLY,
    VALID_CONTROL_MODE_OVERRIDES,
    control_mode_override_name,
    normalize_control_mode_override,
)
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    BeanPreferenceHistory,
    HistoricalPreferenceObservation,
    PreferenceRewardArtifact,
    RewardShotFeatures,
    standardize_reward_features,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.domain.sequence_preference_reward import (
    SequencePreferenceHistory,
    SequencePreferenceRewardArtifact,
    extract_shot_physical_summary_8d_from_sequence,
)

NEUBAY_POLICY_FORMAT = "espresso_rl_neubay_actor_v1"
POLICY_LIVE_OBS_DIM = 10
DUAL_POLICY_LIVE_OBS_DIM = 12  # adds prev_flow_target_ml_s / 6.0 and prev_is_flow_mode
BEAN_CONTEXT_META_DIM = 4
STYLE_PRIOR_META_DIM = 4       # [max_p/10, min_p/10, max_q/6, mode_flag]
DUAL_BEAN_CONTEXT_META_DIM = BEAN_CONTEXT_META_DIM + STYLE_PRIOR_META_DIM
POLICY_ACTION_DIM = 2          # legacy: [pressure_target_norm, yield_stop_norm]
DUAL_POLICY_ACTION_DIM = 4     # dual-limit: [pressure_cap_norm, flow_cap_norm, yield_stop_norm, pump_mode_norm]

STYLE_MODE_ADAPTIVE = 0        # CV/CC auto-binding dual-limit (whichever ceiling hits first)
STYLE_MODE_PRESSURE = PUMP_TARGET_MODE_PRESSURE
STYLE_MODE_FLOW = PUMP_TARGET_MODE_FLOW


def apply_control_mode_override(
    style_prior: "BrewStylePrior",
    control_mode: str | int | None,
) -> "BrewStylePrior":
    """Apply an explicit Adaptive / Pressure-Only / Flow-Only pump control override to a `BrewStylePrior`.

    - Adaptive (`0` / `'adaptive'`): preserves the equipped profile's `style_prior` unchanged.
    - Pressure-Only (`1` / `'pressure_only'`): pins `primary_pump_mode = STYLE_MODE_PRESSURE`
      while preserving the profile's pressure/flow/ratio/temperature corridor.
    - Flow-Only (`2` / `'flow_only'`): pins `primary_pump_mode = STYLE_MODE_FLOW`
      while preserving the profile's pressure/flow/ratio/temperature corridor.
    """
    code = normalize_control_mode_override(control_mode)
    if code == STYLE_MODE_ADAPTIVE or style_prior.primary_pump_mode == code:
        return style_prior
    return BrewStylePrior(
        style_id=style_prior.style_id,
        min_pressure_bar=style_prior.min_pressure_bar,
        max_pressure_bar=style_prior.max_pressure_bar,
        min_flow_ml_s=style_prior.min_flow_ml_s,
        max_flow_ml_s=style_prior.max_flow_ml_s,
        default_brew_ratio=style_prior.default_brew_ratio,
        primary_pump_mode=code,
        default_temperature_c=style_prior.default_temperature_c,
    )

HISTORY_ENCODING_LEGACY = "legacy_mean_diff"
HISTORY_ENCODING_WINNER_SUMMARY = "winner_summary"
HISTORY_ENCODING_DEEPSETS = "deepsets_attention"
HISTORY_ENCODING_DEEPSETS_H3_ONLY = "deepsets_h3_only"
HISTORY_ENCODING_DEEPSETS_BAG = "deepsets_bag"
VALID_HISTORY_ENCODING_MODES = (
    HISTORY_ENCODING_LEGACY,
    HISTORY_ENCODING_WINNER_SUMMARY,
    HISTORY_ENCODING_DEEPSETS,
    HISTORY_ENCODING_DEEPSETS_H3_ONLY,
    HISTORY_ENCODING_DEEPSETS_BAG,
)
HISTORY_ENCODER_H3_V2 = "h3_v2"
HISTORY_ENCODER_SEQUENCE_A3 = "sequence_rbrl_a3"
VALID_HISTORY_ENCODER_TYPES = (
    HISTORY_ENCODER_H3_V2,
    HISTORY_ENCODER_SEQUENCE_A3,
)
HISTORY_PHYS_SUMMARY_DIM = 8   # [ratio, time, mean_flow, peak_p, mean_p, p_decline, mean_g, preinfusion_frac]
HISTORY_SPLIT_MARGIN_DIM = 4   # [peak_p, mean_p, brew_ratio, total_time] split into repel_low + repel_high
HISTORY_WINNER_SUMMARY_EXTRA_DIM = HISTORY_PHYS_SUMMARY_DIM + 2 * HISTORY_SPLIT_MARGIN_DIM  # 16
# Multi-shot bag state summary: [tried_shot_frac, has_uncompared_anchor, last_shot_phys(8), tried_phys_mean(8), tried_phys_std(8)]
HISTORY_BAG_STATE_EXTRA_DIM = 2 + 3 * HISTORY_PHYS_SUMMARY_DIM  # 26
DEFAULT_HISTORY_SET_HIDDEN_DIM = 64
DEFAULT_HISTORY_SET_OUT_DIM = 32
DEFAULT_MAX_HISTORY_PAIRS = 10
_SPLIT_MARGIN_PHYS_IDX = (3, 4, 0, 1)  # peak_p, mean_p, brew_ratio, total_time inside 8D summary


def validate_history_encoding_mode(mode: str) -> str:
    parsed = str(mode).strip()
    if parsed not in VALID_HISTORY_ENCODING_MODES:
        raise ValueError(
            f"unsupported history_encoding_mode {mode!r}; expected one of {VALID_HISTORY_ENCODING_MODES}"
        )
    return parsed


def validate_history_encoder_type(encoder_type: str) -> str:
    parsed = str(encoder_type).strip()
    if parsed not in VALID_HISTORY_ENCODER_TYPES:
        raise ValueError(
            f"unsupported history_encoder_type {encoder_type!r}; expected one of {VALID_HISTORY_ENCODER_TYPES}"
        )
    return parsed


def uses_history_set_encoder(mode: str) -> bool:
    return validate_history_encoding_mode(mode) in (
        HISTORY_ENCODING_DEEPSETS,
        HISTORY_ENCODING_DEEPSETS_H3_ONLY,
        HISTORY_ENCODING_DEEPSETS_BAG,
    )


def history_pair_feature_dim(
    h3_emb_dim: int = 32,
    *,
    history_encoding_mode: str = HISTORY_ENCODING_DEEPSETS,
) -> int:
    if h3_emb_dim < 4:
        raise ValueError("h3_emb_dim must be >= 4")
    mode = validate_history_encoding_mode(history_encoding_mode)
    if mode == HISTORY_ENCODING_DEEPSETS_H3_ONLY:
        return 2 * int(h3_emb_dim) + 1
    return 2 * int(h3_emb_dim) + 2 * HISTORY_PHYS_SUMMARY_DIM + 1


def bean_context_dim(
    h3_emb_dim: int = 32,
    *,
    has_style_prior: bool = False,
    history_encoding_mode: str = HISTORY_ENCODING_LEGACY,
    history_set_out_dim: int = 0,
) -> int:
    if h3_emb_dim < 4:
        raise ValueError("h3_emb_dim must be >= 4")
    mode = validate_history_encoding_mode(history_encoding_mode)
    meta_dim = DUAL_BEAN_CONTEXT_META_DIM if has_style_prior else BEAN_CONTEXT_META_DIM
    if mode == HISTORY_ENCODING_LEGACY:
        if int(history_set_out_dim) != 0:
            raise ValueError("legacy_mean_diff cannot have non-zero history_set_out_dim")
        return meta_dim + 2 * int(h3_emb_dim)
    if mode == HISTORY_ENCODING_DEEPSETS_H3_ONLY:
        set_d = int(history_set_out_dim)
        if set_d < 0:
            raise ValueError("history_set_out_dim must be >= 0")
        return meta_dim + 2 * int(h3_emb_dim) + set_d
    base_non_cancel = meta_dim + 3 * int(h3_emb_dim) + HISTORY_WINNER_SUMMARY_EXTRA_DIM
    if mode == HISTORY_ENCODING_WINNER_SUMMARY:
        if int(history_set_out_dim) != 0:
            raise ValueError("winner_summary cannot have non-zero history_set_out_dim")
        return base_non_cancel
    set_d = int(history_set_out_dim)
    if set_d < 0:
        raise ValueError("history_set_out_dim must be >= 0")
    if mode == HISTORY_ENCODING_DEEPSETS_BAG:
        return base_non_cancel + HISTORY_BAG_STATE_EXTRA_DIM + set_d
    return base_non_cancel + set_d


def policy_obs_dim(
    h3_emb_dim: int = 32,
    *,
    dual_limit: bool = False,
    history_encoding_mode: str = HISTORY_ENCODING_LEGACY,
    history_set_out_dim: int = DEFAULT_HISTORY_SET_OUT_DIM,
) -> int:
    if h3_emb_dim < 4:
        raise ValueError("h3_emb_dim must be >= 4")
    mode = validate_history_encoding_mode(history_encoding_mode)
    live_dim = DUAL_POLICY_LIVE_OBS_DIM if dual_limit else POLICY_LIVE_OBS_DIM
    has_set = uses_history_set_encoder(mode)
    set_d = int(history_set_out_dim) if has_set else 0
    if has_set and set_d < 4:
        raise ValueError(f"history_set_out_dim must be >= 4 for {mode}")
    return live_dim + bean_context_dim(
        h3_emb_dim,
        has_style_prior=dual_limit,
        history_encoding_mode=mode,
        history_set_out_dim=set_d,
    )


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def nominal_yield_for_dose(
    dose_in_g: float,
    *,
    min_yield_g: float = 15.0,
    max_yield_g: float = 75.0,
) -> float:
    """Canonical 1:2 dose-anchored nominal yield reference when outer-loop CPBO is locked to 2D [grind, dose]."""
    dose = _require_finite(dose_in_g, "dose_in_g")
    return float(np.clip(2.0 * dose, min_yield_g, max_yield_g))


def should_use_actor_preference_history(
    *,
    has_matching_bean_context: bool,
    cpbo_dial_in_active: bool,
    cpbo_locally_converged: bool,
    taste_learning_enabled: bool,
) -> bool:
    """Pure Stage 1 / Stage 2 H_bean gating rule (exact parity with C++ NeubayActorRuntime).

    - Stage 1 (active CPBO Dial-In before convergence): keep H_bean empty so coarse-vs-fine
      grind exploration never confounds the 4 Hz pressure/flow policy.
    - Stage 2 (Dial-In converged or off): enable H_bean only when a matching bean context is
      selected AND per-bean taste learning is explicitly enabled.
    """
    if not has_matching_bean_context:
        return False
    if cpbo_dial_in_active and not cpbo_locally_converged:
        return False
    return bool(taste_learning_enabled)


def resolve_target_yield_hint_g(
    *,
    is_adaptive_profile: bool,
    dose_g: float,
    profile_target_yield_g: float | None,
    style_prior: "BrewStylePrior",
) -> float:
    """Resolve the Actor's target yield hint without feeding back [RL] Adaptive Espresso's fallback stop."""
    nominal = nominal_yield_for_dose(dose_g)
    if is_adaptive_profile:
        ratio_yield = float(dose_g) * float(style_prior.default_brew_ratio)
        if math.isfinite(ratio_yield) and 15.0 <= ratio_yield <= 75.0:
            return ratio_yield
        return nominal
    if profile_target_yield_g is not None and math.isfinite(profile_target_yield_g) and profile_target_yield_g > 5.0:
        return float(np.clip(float(profile_target_yield_g), 15.0, 95.0))
    return nominal


@dataclass(frozen=True)
class BrewStylePrior:
    """User-equipped starting profile / brew style corridor conditioning closed-loop Dual-Limit RL.

    Enforces style-level pressure & flow ceilings from Shot 1 (intersected with hardware safety bounds)
    while keeping outer-loop Bayesian Optimization locked to 2D [grind, dose].
    """

    style_id: str
    min_pressure_bar: float
    max_pressure_bar: float
    min_flow_ml_s: float
    max_flow_ml_s: float
    default_brew_ratio: float = 2.0
    primary_pump_mode: int = STYLE_MODE_ADAPTIVE
    default_temperature_c: float = 93.0

    def __post_init__(self) -> None:
        if not self.style_id or not self.style_id.strip():
            raise ValueError("style_id must be non-empty")
        min_p = _require_finite(self.min_pressure_bar, "min_pressure_bar")
        max_p = _require_finite(self.max_pressure_bar, "max_pressure_bar")
        min_q = _require_finite(self.min_flow_ml_s, "min_flow_ml_s")
        max_q = _require_finite(self.max_flow_ml_s, "max_flow_ml_s")
        ratio = _require_finite(self.default_brew_ratio, "default_brew_ratio")
        temp = _require_finite(self.default_temperature_c, "default_temperature_c")
        mode = int(self.primary_pump_mode)
        if min_p < 0.0 or max_p <= min_p or max_p > 12.0:
            raise ValueError("BrewStylePrior pressure bounds must satisfy 0.0 <= min_p < max_p <= 12.0")
        if min_q < 0.2 or max_q <= min_q or max_q > 10.0:
            raise ValueError("BrewStylePrior flow bounds must satisfy 0.2 <= min_q < max_q <= 10.0")
        if not (1.0 <= ratio <= 5.0):
            raise ValueError("default_brew_ratio must be in [1.0, 5.0]")
        if not (70.0 <= temp <= 105.0):
            raise ValueError("default_temperature_c must be in [70.0, 105.0]")
        if mode not in {STYLE_MODE_ADAPTIVE, STYLE_MODE_PRESSURE, STYLE_MODE_FLOW}:
            raise ValueError("primary_pump_mode must be 0 (adaptive), 1 (pressure), or 2 (flow)")
        object.__setattr__(self, "style_id", self.style_id.strip())
        object.__setattr__(self, "min_pressure_bar", min_p)
        object.__setattr__(self, "max_pressure_bar", max_p)
        object.__setattr__(self, "min_flow_ml_s", min_q)
        object.__setattr__(self, "max_flow_ml_s", max_q)
        object.__setattr__(self, "default_brew_ratio", ratio)
        object.__setattr__(self, "primary_pump_mode", mode)
        object.__setattr__(self, "default_temperature_c", temp)

    @classmethod
    def open_adaptive(cls) -> "BrewStylePrior":
        return cls(
            "open_adaptive",
            0.5,
            10.5,
            0.4,
            8.0,
            default_brew_ratio=2.0,
            primary_pump_mode=STYLE_MODE_ADAPTIVE,
            default_temperature_c=93.0,
        )

    @classmethod
    def soup(cls) -> "BrewStylePrior":
        return cls(
            "soup_low_pressure",
            0.5,
            3.5,
            1.5,
            8.0,
            default_brew_ratio=3.2,
            primary_pump_mode=STYLE_MODE_FLOW,
            default_temperature_c=88.0,
        )

    @classmethod
    def modern_turbo(cls) -> "BrewStylePrior":
        return cls(
            "modern_turbo",
            2.0,
            6.5,
            1.5,
            6.5,
            default_brew_ratio=2.5,
            primary_pump_mode=STYLE_MODE_ADAPTIVE,
            default_temperature_c=92.0,
        )

    @classmethod
    def classic_9bar(cls) -> "BrewStylePrior":
        return cls(
            "classic_9bar",
            1.5,
            10.0,
            0.5,
            5.5,
            default_brew_ratio=2.0,
            primary_pump_mode=STYLE_MODE_PRESSURE,
            default_temperature_c=93.0,
        )

    @classmethod
    def ristretto(cls) -> "BrewStylePrior":
        return cls(
            "ristretto",
            1.5,
            10.0,
            0.4,
            4.0,
            default_brew_ratio=1.5,
            primary_pump_mode=STYLE_MODE_PRESSURE,
            default_temperature_c=92.0,
        )

    @classmethod
    def from_profile_envelope(
        cls,
        *,
        profile_id: str,
        peak_pressure_bar: float,
        peak_flow_ml_s: float,
        primary_pump_mode: int = STYLE_MODE_ADAPTIVE,
        target_brew_ratio: float = 2.0,
        default_temperature_c: float = 93.0,
        pressure_margin_bar: float = 1.5,
        flow_margin_ml_s: float = 1.5,
    ) -> "BrewStylePrior":
        """Build a safe BrewStylePrior corridor around any user-selected starting espresso profile."""
        pk_p = _require_finite(peak_pressure_bar, "peak_pressure_bar")
        pk_q = _require_finite(peak_flow_ml_s, "peak_flow_ml_s")
        m_p = max(0.25, _require_finite(pressure_margin_bar, "pressure_margin_bar"))
        m_q = max(0.25, _require_finite(flow_margin_ml_s, "flow_margin_ml_s"))
        min_p = float(np.clip(min(1.0, pk_p - m_p), 0.5, 10.0))
        max_p = float(np.clip(max(pk_p + 0.5 * m_p, min_p + 1.0), 1.5, 10.5))
        min_q = float(np.clip(pk_q - m_q, 0.4, 7.0))
        max_q = float(np.clip(max(pk_q + m_q, min_q + 0.8), 1.2, 8.0))
        temp = float(np.clip(_require_finite(default_temperature_c, "default_temperature_c"), 70.0, 105.0))
        return cls(
            style_id=f"profile:{profile_id.strip() or 'custom'}",
            min_pressure_bar=min_p,
            max_pressure_bar=max_p,
            min_flow_ml_s=min_q,
            max_flow_ml_s=max_q,
            default_brew_ratio=float(np.clip(target_brew_ratio, 1.0, 5.0)),
            primary_pump_mode=int(primary_pump_mode),
            default_temperature_c=temp,
        )

    def suggested_yield_g(self, dose_in_g: float, *, min_yield_g: float = 15.0, max_yield_g: float = 85.0) -> float:
        dose = _require_finite(dose_in_g, "dose_in_g")
        return float(np.clip(dose * self.default_brew_ratio, min_yield_g, max_yield_g))

    def style_meta_features(self) -> tuple[float, float, float, float]:
        mode_flag = (
            1.0
            if self.primary_pump_mode == STYLE_MODE_FLOW
            else (0.5 if self.primary_pump_mode == STYLE_MODE_ADAPTIVE else 0.0)
        )
        return (
            float(self.max_pressure_bar / 10.0),
            float(self.min_pressure_bar / 10.0),
            float(self.max_flow_ml_s / 6.0),
            mode_flag,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "style_id": self.style_id,
            "min_pressure_bar": self.min_pressure_bar,
            "max_pressure_bar": self.max_pressure_bar,
            "min_flow_ml_s": self.min_flow_ml_s,
            "max_flow_ml_s": self.max_flow_ml_s,
            "default_brew_ratio": self.default_brew_ratio,
            "primary_pump_mode": self.primary_pump_mode,
            "default_temperature_c": self.default_temperature_c,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BrewStylePrior":
        if not isinstance(data, Mapping):
            raise ValueError("style_prior must be a mapping")
        return cls(
            style_id=str(data.get("style_id", "open_adaptive")),
            min_pressure_bar=float(data.get("min_pressure_bar", 0.5)),
            max_pressure_bar=float(data.get("max_pressure_bar", 10.5)),
            min_flow_ml_s=float(data.get("min_flow_ml_s", 0.4)),
            max_flow_ml_s=float(data.get("max_flow_ml_s", 8.0)),
            default_brew_ratio=float(data.get("default_brew_ratio", 2.0)),
            primary_pump_mode=int(data.get("primary_pump_mode", STYLE_MODE_ADAPTIVE)),
            default_temperature_c=float(data.get("default_temperature_c", 93.0)),
        )


def resolve_initial_live_targets(
    *,
    is_adaptive_profile: bool,
    style_prior: BrewStylePrior,
    safety_config: "PolicySafetyConfig",
    base_pump_mode: int,
    base_pressure_target_bar: float,
    base_flow_target_ml_s: float,
) -> tuple[float, float, int]:
    """Resolve initial slew-state targets on the first valve-open tick (`valve_open: False -> True`).

    - On `[RL] Adaptive Espresso` (`is_adaptive_profile=True`), always preserve the neutral
      training initialization (`min_pressure_bar + 0.5`, `max_flow_ml_s * 0.6`, style primary mode)
      so deadman fallback preview curves never bias the Actor's starting state.
    - On standard profiles (`is_adaptive_profile=False`), seed any explicitly positive finite
      Phase-0 base target clamped to the effective safety corridor and seed `PRESSURE` / `FLOW`
      mode so high-pressure or low-flow starting phases do not experience an artificial slew dip.
    """
    p_lo, p_hi = safety_config.effective_pressure_corridor(style_prior)
    q_lo, q_hi = safety_config.effective_flow_corridor(style_prior)

    out_p = float(np.clip(float(style_prior.min_pressure_bar) + 0.5, p_lo, p_hi))
    out_q = float(np.clip(float(style_prior.max_flow_ml_s) * 0.6, q_lo, q_hi))
    out_mode = PUMP_TARGET_MODE_FLOW if style_prior.primary_pump_mode == STYLE_MODE_FLOW else PUMP_TARGET_MODE_PRESSURE

    if not is_adaptive_profile:
        if math.isfinite(base_pressure_target_bar) and base_pressure_target_bar > 0.0:
            out_p = float(np.clip(float(base_pressure_target_bar), p_lo, p_hi))
        if math.isfinite(base_flow_target_ml_s) and base_flow_target_ml_s > 0.0:
            out_q = float(np.clip(float(base_flow_target_ml_s), q_lo, q_hi))
        if int(base_pump_mode) in {PUMP_TARGET_MODE_PRESSURE, PUMP_TARGET_MODE_FLOW}:
            out_mode = int(base_pump_mode)

    # Single-mode override semantics: hold the inactive ceiling open at p_hi / q_hi (never zeroed)
    # and enforce the locked pump mode from tick 0 so the actor stays strictly in-distribution.
    if style_prior.primary_pump_mode == STYLE_MODE_PRESSURE:
        out_mode = PUMP_TARGET_MODE_PRESSURE
        out_q = q_hi
    elif style_prior.primary_pump_mode == STYLE_MODE_FLOW:
        out_mode = PUMP_TARGET_MODE_FLOW
        out_p = p_hi
    return out_p, out_q, out_mode


ADAPTIVE_SYSTEM_PROFILE_ID = "espressorl_adaptive"
ADAPTIVE_SYSTEM_PROFILE_LABEL = "[RL] Adaptive Espresso"


@dataclass(frozen=True)
class ImaginedPreviewPhase:
    """One compressed phase of a predicted / deadman-fallback espresso profile."""

    name: str
    phase_kind: str  # "preinfusion" or "brew"
    duration_s: float
    pump_target_mode: int
    pressure_target_bar: float
    flow_target_ml_s: float
    temperature_c: float
    stop_weight_g: float | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("phase name must be non-empty")
        if self.phase_kind not in {"preinfusion", "brew"}:
            raise ValueError("phase_kind must be 'preinfusion' or 'brew'")
        if _require_finite(self.duration_s, "duration_s") <= 0.0:
            raise ValueError("duration_s must be positive")
        if int(self.pump_target_mode) not in {PUMP_TARGET_MODE_PRESSURE, PUMP_TARGET_MODE_FLOW}:
            raise ValueError("pump_target_mode must be PRESSURE (1) or FLOW (2)")
        p = _require_finite(self.pressure_target_bar, "pressure_target_bar")
        q = _require_finite(self.flow_target_ml_s, "flow_target_ml_s")
        t = _require_finite(self.temperature_c, "temperature_c")
        if not (0.0 <= p <= 12.0) or not (0.0 <= q <= 10.0) or not (70.0 <= t <= 105.0):
            raise ValueError("phase targets out of safe physical bounds")
        if self.stop_weight_g is not None:
            w = _require_finite(self.stop_weight_g, "stop_weight_g")
            if not (1.0 <= w <= 95.0):
                raise ValueError("stop_weight_g must be in [1.0, 95.0]")
            object.__setattr__(self, "stop_weight_g", w)


@dataclass(frozen=True)
class ImaginedBrewPreview:
    """Machine-agnostic imagined median brew curve + uncertainty band for UI preview & deadman fallback."""

    profile_id: str
    label: str
    description: str
    temperature_c: float
    expected_yield_g: float
    expected_duration_s: float
    phases: tuple[ImaginedPreviewPhase, ...]
    style_prior: BrewStylePrior
    pressure_p10_bar: tuple[float, ...] = ()
    pressure_p50_bar: tuple[float, ...] = ()
    pressure_p90_bar: tuple[float, ...] = ()
    ensemble_size_used: int = 0

    def __post_init__(self) -> None:
        if not self.profile_id.strip() or not self.label.strip():
            raise ValueError("profile_id and label must be non-empty")
        if not self.phases:
            raise ValueError("ImaginedBrewPreview must contain at least one phase")
        _require_finite(self.temperature_c, "temperature_c")
        _require_finite(self.expected_yield_g, "expected_yield_g")
        _require_finite(self.expected_duration_s, "expected_duration_s")


@dataclass(frozen=True)
class PolicySafetyConfig:
    """Hard machine-agnostic safety bounds enforced on every closed-loop NEUBAY action."""

    min_pressure_bar: float = 1.0
    max_pressure_bar: float = 10.5
    max_pressure_slew_bar_s: float = 3.0
    default_flow_limit_ml_s: float = 6.0
    min_yield_stop_g: float = 15.0
    max_yield_stop_g: float = 75.0
    min_yield_ratio_mult: float = 0.75
    max_yield_ratio_mult: float = 1.30
    min_shot_steps: int = 20
    max_shot_steps: int = 240
    min_flow_ml_s: float = 0.4
    max_flow_ml_s: float = 8.0
    max_flow_slew_ml_s2: float = 4.0

    def __post_init__(self) -> None:
        if _require_finite(self.min_pressure_bar, "min_pressure_bar") < 0.0:
            raise ValueError("min_pressure_bar must be >= 0")
        if _require_finite(self.max_pressure_bar, "max_pressure_bar") <= self.min_pressure_bar:
            raise ValueError("max_pressure_bar must exceed min_pressure_bar")
        if self.max_pressure_bar > 12.0:
            raise ValueError("max_pressure_bar cannot exceed hardware 12.0 bar ceiling")
        if _require_finite(self.max_pressure_slew_bar_s, "max_pressure_slew_bar_s") <= 0.0:
            raise ValueError("max_pressure_slew_bar_s must be > 0")
        if _require_finite(self.default_flow_limit_ml_s, "default_flow_limit_ml_s") <= 0.0:
            raise ValueError("default_flow_limit_ml_s must be > 0")
        if _require_finite(self.min_flow_ml_s, "min_flow_ml_s") < 0.1:
            raise ValueError("min_flow_ml_s must be >= 0.1")
        if _require_finite(self.max_flow_ml_s, "max_flow_ml_s") <= self.min_flow_ml_s or self.max_flow_ml_s > 10.0:
            raise ValueError("max_flow_ml_s must be in (min_flow_ml_s, 10.0]")
        if _require_finite(self.max_flow_slew_ml_s2, "max_flow_slew_ml_s2") <= 0.0:
            raise ValueError("max_flow_slew_ml_s2 must be > 0")
        if _require_finite(self.min_yield_stop_g, "min_yield_stop_g") < 5.0:
            raise ValueError("min_yield_stop_g must be >= 5.0")
        if _require_finite(self.max_yield_stop_g, "max_yield_stop_g") <= self.min_yield_stop_g or self.max_yield_stop_g > 90.0:
            raise ValueError("max_yield_stop_g must be in (min_yield_stop_g, 90.0]")
        if not (0.25 <= _require_finite(self.min_yield_ratio_mult, "min_yield_ratio_mult") <= 1.0):
            raise ValueError("min_yield_ratio_mult must be in [0.25, 1.0]")
        if not (1.0 <= _require_finite(self.max_yield_ratio_mult, "max_yield_ratio_mult") <= 4.0):
            raise ValueError("max_yield_ratio_mult must be in [1.0, 4.0]")
        if int(self.min_shot_steps) < 4 or int(self.max_shot_steps) <= int(self.min_shot_steps):
            raise ValueError("invalid min_shot_steps / max_shot_steps")

    def effective_pressure_corridor(self, style_prior: BrewStylePrior | None = None) -> tuple[float, float]:
        if style_prior is None:
            return self.min_pressure_bar, self.max_pressure_bar
        lo = max(self.min_pressure_bar, style_prior.min_pressure_bar)
        hi = min(self.max_pressure_bar, style_prior.max_pressure_bar)
        if hi <= lo:
            lo = hi = float(np.clip(style_prior.max_pressure_bar, self.min_pressure_bar, self.max_pressure_bar))
        return lo, hi

    def effective_flow_corridor(self, style_prior: BrewStylePrior | None = None) -> tuple[float, float]:
        if style_prior is None:
            return self.min_flow_ml_s, self.max_flow_ml_s
        lo = max(self.min_flow_ml_s, style_prior.min_flow_ml_s)
        hi = min(self.max_flow_ml_s, style_prior.max_flow_ml_s)
        if hi <= lo:
            lo = hi = float(np.clip(style_prior.max_flow_ml_s, self.min_flow_ml_s, self.max_flow_ml_s))
        return lo, hi

    @classmethod
    def for_actor_owned_yield(cls) -> "PolicySafetyConfig":
        """Safety bounds for 2D [grind, dose] CPBO where the Actor owns yield across [1.0x, 4.0x] dose."""
        return cls(
            min_yield_ratio_mult=0.50,
            max_yield_ratio_mult=2.00,
        )

    def yield_corridor(self, target_yield_hint_g: float) -> tuple[float, float]:
        hint = float(np.clip(_require_finite(target_yield_hint_g, "target_yield_hint_g"), self.min_yield_stop_g, self.max_yield_stop_g))
        lo = max(self.min_yield_stop_g, hint * self.min_yield_ratio_mult)
        hi = min(self.max_yield_stop_g, hint * self.max_yield_ratio_mult)
        if hi < lo:
            lo = hi = float(np.clip(hint, self.min_yield_stop_g, self.max_yield_stop_g))
        return lo, hi

    def decode_safe_action(
        self,
        raw_action_norm: Sequence[float] | np.ndarray,
        *,
        previous_pressure_bar: float,
        target_yield_hint_g: float,
        dt_s: float = 0.25,
    ) -> ControlCommand:
        """Map raw bounded actor output `[-1, 1]^2` into a strictly safe `ControlCommand`."""
        arr = np.asarray(raw_action_norm, dtype=np.float64).reshape(-1)
        if arr.shape != (POLICY_ACTION_DIM,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"raw_action_norm must contain {POLICY_ACTION_DIM} finite values")
        prev_p = _require_finite(previous_pressure_bar, "previous_pressure_bar")
        dt = _require_finite(dt_s, "dt_s")
        if dt <= 0.0:
            raise ValueError("dt_s must be positive")

        a_p = float(np.clip(arr[0], -1.0, 1.0))
        a_y = float(np.clip(arr[1], -1.0, 1.0))

        proposed_p = self.min_pressure_bar + 0.5 * (a_p + 1.0) * (self.max_pressure_bar - self.min_pressure_bar)
        max_step = self.max_pressure_slew_bar_s * dt
        prev_clamped = float(np.clip(prev_p, self.min_pressure_bar, self.max_pressure_bar))
        slew_p = float(np.clip(proposed_p, prev_clamped - max_step, prev_clamped + max_step))
        safe_p = float(np.clip(slew_p, self.min_pressure_bar, self.max_pressure_bar))

        y_lo, y_hi = self.yield_corridor(target_yield_hint_g)
        safe_y = float(np.clip(y_lo + 0.5 * (a_y + 1.0) * (y_hi - y_lo), self.min_yield_stop_g, self.max_yield_stop_g))

        return ControlCommand(
            pump_target_mode=PUMP_TARGET_MODE_PRESSURE,
            pressure_target_bar=safe_p,
            flow_target_ml_s=self.default_flow_limit_ml_s,
            yield_stop_g=safe_y,
            fallback_used=False,
            reason="neubay_closed_loop",
        )

    def encode_action_from_physical(
        self,
        *,
        pressure_target_bar: float,
        yield_stop_g: float,
        target_yield_hint_g: float,
    ) -> np.ndarray:
        """Inverse mapping from physical targets into normalized `[-1, 1]^2` for real replay."""
        p_norm = 2.0 * (float(pressure_target_bar) - self.min_pressure_bar) / max(
            self.max_pressure_bar - self.min_pressure_bar, 1e-6
        ) - 1.0
        y_lo, y_hi = self.yield_corridor(target_yield_hint_g)
        if y_hi - y_lo > 1e-6:
            y_norm = 2.0 * (float(yield_stop_g) - y_lo) / (y_hi - y_lo) - 1.0
        else:
            y_norm = 0.0
        return np.clip(np.asarray([p_norm, y_norm], dtype=np.float32), -1.0, 1.0)

    def decode_safe_dual_action(
        self,
        raw_action_norm: Sequence[float] | np.ndarray,
        *,
        previous_pressure_bar: float,
        previous_flow_ml_s: float,
        target_yield_hint_g: float,
        style_prior: BrewStylePrior | None = None,
        dt_s: float = 0.25,
    ) -> ControlCommand:
        """Map raw bounded 4D dual-limit actor output `[-1, 1]^4` into a strictly safe `ControlCommand`.

        Outputs simultaneous `(pressure_cap_bar, flow_cap_ml_s, yield_stop_g)` plus the Actor's learned
        `pump_target_mode` (`a_m > 0` -> Flow Mode, `a_m <= 0` -> Pressure Mode when style_prior is adaptive),
        always intersected with the equipped `BrewStylePrior` and hard hardware safety bounds.
        """
        arr = np.asarray(raw_action_norm, dtype=np.float64).reshape(-1)
        if arr.shape != (DUAL_POLICY_ACTION_DIM,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"raw_action_norm must contain {DUAL_POLICY_ACTION_DIM} finite values")
        prev_p = _require_finite(previous_pressure_bar, "previous_pressure_bar")
        prev_q = _require_finite(previous_flow_ml_s, "previous_flow_ml_s")
        dt = _require_finite(dt_s, "dt_s")
        if dt <= 0.0:
            raise ValueError("dt_s must be positive")

        a_p = float(np.clip(arr[0], -1.0, 1.0))
        a_q = float(np.clip(arr[1], -1.0, 1.0))
        a_y = float(np.clip(arr[2], -1.0, 1.0))
        a_m = float(np.clip(arr[3], -1.0, 1.0))

        p_lo, p_hi = self.effective_pressure_corridor(style_prior)
        q_lo, q_hi = self.effective_flow_corridor(style_prior)

        proposed_p = p_lo + 0.5 * (a_p + 1.0) * (p_hi - p_lo)
        max_dp = self.max_pressure_slew_bar_s * dt
        prev_p_c = float(np.clip(prev_p, p_lo, p_hi))
        safe_p = float(np.clip(np.clip(proposed_p, prev_p_c - max_dp, prev_p_c + max_dp), p_lo, p_hi))

        proposed_q = q_lo + 0.5 * (a_q + 1.0) * (q_hi - q_lo)
        max_dq = self.max_flow_slew_ml_s2 * dt
        prev_q_c = float(np.clip(prev_q, q_lo, q_hi))
        safe_q = float(np.clip(np.clip(proposed_q, prev_q_c - max_dq, prev_q_c + max_dq), q_lo, q_hi))

        y_lo, y_hi = self.yield_corridor(target_yield_hint_g)
        safe_y = float(np.clip(y_lo + 0.5 * (a_y + 1.0) * (y_hi - y_lo), self.min_yield_stop_g, self.max_yield_stop_g))

        # Respect explicit single-mode starting profiles or user control-mode overrides:
        # hold the inactive ceiling open at p_hi (Flow-Only) or q_hi (Pressure-Only) rather than
        # zeroing or artificially pinching the pump; in Adaptive mode all 4 channels are active.
        pref_mode = style_prior.primary_pump_mode if style_prior is not None else STYLE_MODE_ADAPTIVE
        if pref_mode == STYLE_MODE_FLOW:
            pump_mode = PUMP_TARGET_MODE_FLOW
            safe_p = p_hi
        elif pref_mode == STYLE_MODE_PRESSURE:
            pump_mode = PUMP_TARGET_MODE_PRESSURE
            safe_q = q_hi
        else:
            pump_mode = PUMP_TARGET_MODE_FLOW if (a_m > 0.0) else PUMP_TARGET_MODE_PRESSURE

        return ControlCommand(
            pump_target_mode=pump_mode,
            pressure_target_bar=safe_p,
            flow_target_ml_s=safe_q,
            yield_stop_g=safe_y,
            fallback_used=False,
            reason="neubay_dual_limit",
        )

    def encode_dual_action_from_physical(
        self,
        *,
        pressure_cap_bar: float,
        flow_cap_ml_s: float,
        yield_stop_g: float,
        target_yield_hint_g: float,
        pump_target_mode: int = PUMP_TARGET_MODE_PRESSURE,
        style_prior: BrewStylePrior | None = None,
    ) -> np.ndarray:
        """Inverse mapping from physical `(pressure_cap, flow_cap, yield_stop, pump_mode)` into `[-1, 1]^4`."""
        p_lo, p_hi = self.effective_pressure_corridor(style_prior)
        q_lo, q_hi = self.effective_flow_corridor(style_prior)
        p_norm = (
            2.0 * (float(pressure_cap_bar) - p_lo) / (p_hi - p_lo) - 1.0
            if (p_hi - p_lo) > 1e-6
            else 0.0
        )
        q_norm = (
            2.0 * (float(flow_cap_ml_s) - q_lo) / (q_hi - q_lo) - 1.0
            if (q_hi - q_lo) > 1e-6
            else 0.0
        )
        y_lo, y_hi = self.yield_corridor(target_yield_hint_g)
        y_norm = (
            2.0 * (float(yield_stop_g) - y_lo) / (y_hi - y_lo) - 1.0
            if (y_hi - y_lo) > 1e-6
            else 0.0
        )
        m_norm = 0.8 if int(pump_target_mode) == PUMP_TARGET_MODE_FLOW else -0.8
        return np.clip(np.asarray([p_norm, q_norm, y_norm, m_norm], dtype=np.float32), -1.0, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_pressure_bar": self.min_pressure_bar,
            "max_pressure_bar": self.max_pressure_bar,
            "max_pressure_slew_bar_s": self.max_pressure_slew_bar_s,
            "default_flow_limit_ml_s": self.default_flow_limit_ml_s,
            "min_flow_ml_s": self.min_flow_ml_s,
            "max_flow_ml_s": self.max_flow_ml_s,
            "max_flow_slew_ml_s2": self.max_flow_slew_ml_s2,
            "min_yield_stop_g": self.min_yield_stop_g,
            "max_yield_stop_g": self.max_yield_stop_g,
            "min_yield_ratio_mult": self.min_yield_ratio_mult,
            "max_yield_ratio_mult": self.max_yield_ratio_mult,
            "min_shot_steps": self.min_shot_steps,
            "max_shot_steps": self.max_shot_steps,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PolicySafetyConfig":
        if not isinstance(data, Mapping):
            raise ValueError("safety_config must be a mapping")
        return cls(
            min_pressure_bar=float(data.get("min_pressure_bar", 1.0)),
            max_pressure_bar=float(data.get("max_pressure_bar", 10.5)),
            max_pressure_slew_bar_s=float(data.get("max_pressure_slew_bar_s", 3.0)),
            default_flow_limit_ml_s=float(data.get("default_flow_limit_ml_s", 6.0)),
            min_flow_ml_s=float(data.get("min_flow_ml_s", 0.4)),
            max_flow_ml_s=float(data.get("max_flow_ml_s", 6.0)),
            max_flow_slew_ml_s2=float(data.get("max_flow_slew_ml_s2", 2.5)),
            min_yield_stop_g=float(data.get("min_yield_stop_g", 15.0)),
            max_yield_stop_g=float(data.get("max_yield_stop_g", 75.0)),
            min_yield_ratio_mult=float(data.get("min_yield_ratio_mult", 0.75)),
            max_yield_ratio_mult=float(data.get("max_yield_ratio_mult", 1.30)),
            min_shot_steps=int(data.get("min_shot_steps", 20)),
            max_shot_steps=int(data.get("max_shot_steps", 240)),
        )


def extract_shot_physical_summary_8d(features: RewardShotFeatures | np.ndarray) -> np.ndarray:
    """Extract 8 normalized physical control-axis summary scalars from a 22D shot feature vector."""
    arr = features.as_array() if isinstance(features, RewardShotFeatures) else np.asarray(features, dtype=np.float64).reshape(-1)
    if arr.shape != (REWARD_FEATURE_DIM,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"features must be a finite vector of length {REWARD_FEATURE_DIM}")
    return np.asarray(
        [
            float(np.clip((float(arr[0]) - 2.0) / 1.5, -2.5, 4.0)),   # 0: brew_ratio
            float(np.clip((float(arr[2]) - 30.0) / 15.0, -2.5, 4.0)), # 1: total_time_s
            float(np.clip(float(arr[4]) / 2.5, 0.0, 4.0)),            # 2: mean_flow_gs
            float(np.clip(float(arr[9]) / 10.0, 0.0, 1.5)),           # 3: peak_pressure_bar
            float(np.clip(float(arr[10]) / 10.0, 0.0, 1.5)),          # 4: mean_pressure_bar
            float(np.clip(float(arr[11]) / 5.0, -2.0, 2.0)),          # 5: pressure_decline_bar
            float(np.clip(float(arr[14]) / 2.0, 0.0, 3.0)),           # 6: mean_conductance
            float(np.clip(float(arr[19]), 0.0, 1.0)),                 # 7: preinfusion_frac
        ],
        dtype=np.float32,
    )


def invert_preference_history(history: BeanPreferenceHistory) -> BeanPreferenceHistory:
    """Return a copy of `history` with every decisive comparison's winner and loser swapped."""
    swapped = tuple(
        HistoricalPreferenceObservation(
            winner_features=obs.loser_features,
            loser_features=obs.winner_features,
            confidence=obs.confidence,
        )
        for obs in history.comparisons
    )
    return BeanPreferenceHistory(comparisons=swapped, prior_shot_features=history.prior_shot_features)


def extract_history_pair_tensors_from_embeddings(
    w_emb: np.ndarray,
    l_emb: np.ndarray,
    confidences: np.ndarray | Sequence[float],
    *,
    emb_dim: int,
    max_pairs: int = DEFAULT_MAX_HISTORY_PAIRS,
    w_phys: np.ndarray | None = None,
    l_phys: np.ndarray | None = None,
    history_encoding_mode: str = HISTORY_ENCODING_DEEPSETS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack pre-encoded `(w_emb, l_emb, w_phys, l_phys, confidences)` into padded DeepSets tensors."""
    mode = validate_history_encoding_mode(history_encoding_mode)
    n_max = int(max_pairs)
    if n_max < 1:
        raise ValueError("max_pairs must be >= 1")
    p_dim = history_pair_feature_dim(int(emb_dim), history_encoding_mode=mode)
    feats_out = np.zeros((n_max, p_dim), dtype=np.float32)
    log_conf_out = np.zeros((n_max,), dtype=np.float32)
    mask_out = np.zeros((n_max,), dtype=np.float32)

    conf_arr = np.asarray(confidences, dtype=np.float32).reshape(-1)
    n = int(conf_arr.shape[0])
    if n == 0:
        return feats_out, log_conf_out, mask_out
    if n > n_max:
        w_emb = w_emb[-n_max:]
        l_emb = l_emb[-n_max:]
        conf_arr = conf_arr[-n_max:]
        if w_phys is not None:
            w_phys = w_phys[-n_max:]
        if l_phys is not None:
            l_phys = l_phys[-n_max:]
        n = n_max

    w_e = np.clip(np.asarray(w_emb, dtype=np.float32), -6.0, 6.0)
    l_e = np.clip(np.asarray(l_emb, dtype=np.float32), -6.0, 6.0)
    log_c = np.clip(np.log(np.maximum(conf_arr, 0.05)), -3.0, 2.0)

    if mode == HISTORY_ENCODING_DEEPSETS_H3_ONLY:
        feats_out[:n] = np.concatenate([w_e, l_e, log_c[:, None]], axis=-1)
    else:
        if w_phys is None or l_phys is None:
            raise ValueError(f"w_phys and l_phys are required for history_encoding_mode={mode!r}")
        wp = np.asarray(w_phys, dtype=np.float32)
        lp = np.asarray(l_phys, dtype=np.float32)
        feats_out[:n] = np.concatenate([w_e, l_e, wp, lp, log_c[:, None]], axis=-1)
    log_conf_out[:n] = log_c
    mask_out[:n] = 1.0
    return feats_out, log_conf_out, mask_out


def extract_history_pair_tensors(
    reward_artifact: PreferenceRewardArtifact,
    history: BeanPreferenceHistory | None,
    *,
    max_pairs: int | None = None,
    history_encoding_mode: str = HISTORY_ENCODING_DEEPSETS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode up to `max_pairs` decisive preference pairs into padded tensors for DeepSets/Attention.

    Returns `(pair_feats [N_max, P_in], pair_log_conf [N_max], pair_mask [N_max])` as `float32`.
    """
    mode = validate_history_encoding_mode(history_encoding_mode)
    n_max = int(max_pairs if max_pairs is not None else reward_artifact.max_history_pairs)
    hist = history if history is not None else BeanPreferenceHistory.empty()
    recent = hist.comparisons[-n_max:]
    if not recent:
        return extract_history_pair_tensors_from_embeddings(
            np.zeros((0, reward_artifact.emb_dim), dtype=np.float32),
            np.zeros((0, reward_artifact.emb_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            emb_dim=reward_artifact.emb_dim,
            max_pairs=n_max,
            history_encoding_mode=mode,
        )

    med = np.asarray(reward_artifact.feature_median, dtype=np.float32)
    sc = np.asarray(reward_artifact.feature_scale, dtype=np.float32)
    if hist.prior_shot_features:
        pts = np.stack([f.as_array() for f in hist.prior_shot_features], axis=0)
    else:
        pts = np.stack(
            [p for obs in recent for p in (obs.winner_features.as_array(), obs.loser_features.as_array())],
            axis=0,
        )
    x_mean_s = np.mean(standardize_reward_features(pts, med, sc).astype(np.float64), axis=0)
    w_raw = np.stack([o.winner_features.as_array() for o in recent], axis=0)
    l_raw = np.stack([o.loser_features.as_array() for o in recent], axis=0)
    w_s = standardize_reward_features(w_raw, med, sc).astype(np.float64)
    l_s = standardize_reward_features(l_raw, med, sc).astype(np.float64)
    w_emb = reward_artifact._encode_np(w_s, w_s - x_mean_s[None, :]).astype(np.float32)
    l_emb = reward_artifact._encode_np(l_s, l_s - x_mean_s[None, :]).astype(np.float32)
    confs = np.asarray([o.confidence for o in recent], dtype=np.float32)
    w_phys = (
        None
        if mode == HISTORY_ENCODING_DEEPSETS_H3_ONLY
        else np.stack([extract_shot_physical_summary_8d(o.winner_features) for o in recent], axis=0)
    )
    l_phys = (
        None
        if mode == HISTORY_ENCODING_DEEPSETS_H3_ONLY
        else np.stack([extract_shot_physical_summary_8d(o.loser_features) for o in recent], axis=0)
    )
    return extract_history_pair_tensors_from_embeddings(
        w_emb,
        l_emb,
        confs,
        emb_dim=reward_artifact.emb_dim,
        max_pairs=n_max,
        w_phys=w_phys,
        l_phys=l_phys,
        history_encoding_mode=mode,
    )


def extract_history_pair_tensors_sequence(
    seq_artifact: SequencePreferenceRewardArtifact,
    history: SequencePreferenceHistory | None,
    *,
    max_pairs: int | None = None,
    history_encoding_mode: str = HISTORY_ENCODING_DEEPSETS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode up to `max_pairs` full 2 Hz trajectory preference pairs using `A3` (`SequencePreferenceRewardArtifact`)."""
    mode = validate_history_encoding_mode(history_encoding_mode)
    n_max = int(max_pairs if max_pairs is not None else seq_artifact.max_history_pairs)
    hist = history if history is not None else SequencePreferenceHistory.empty()
    recent = hist.comparisons[-n_max:]
    if not recent:
        return extract_history_pair_tensors_from_embeddings(
            np.zeros((0, seq_artifact.emb_dim), dtype=np.float32),
            np.zeros((0, seq_artifact.emb_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            emb_dim=seq_artifact.emb_dim,
            max_pairs=n_max,
            history_encoding_mode=mode,
        )

    w_base = np.stack([seq_artifact.encode_trajectory(o.winner_obs)[2] for o in recent], axis=0)
    l_base = np.stack([seq_artifact.encode_trajectory(o.loser_obs)[2] for o in recent], axis=0)
    if hist.prior_shot_observations:
        p_base = np.stack([seq_artifact.encode_trajectory(o)[2] for o in hist.prior_shot_observations], axis=0)
        e_mean = np.mean(p_base, axis=0)
    else:
        e_mean = np.mean(np.concatenate([w_base, l_base], axis=0), axis=0)
    w_emb = seq_artifact.encode_phi_from_base(w_base, e_mean)
    l_emb = seq_artifact.encode_phi_from_base(l_base, e_mean)
    confs = np.asarray([o.confidence for o in recent], dtype=np.float32)
    w_phys = (
        None
        if mode == HISTORY_ENCODING_DEEPSETS_H3_ONLY
        else np.stack([extract_shot_physical_summary_8d_from_sequence(o.winner_obs) for o in recent], axis=0)
    )
    l_phys = (
        None
        if mode == HISTORY_ENCODING_DEEPSETS_H3_ONLY
        else np.stack([extract_shot_physical_summary_8d_from_sequence(o.loser_obs) for o in recent], axis=0)
    )
    return extract_history_pair_tensors_from_embeddings(
        w_emb,
        l_emb,
        confs,
        emb_dim=seq_artifact.emb_dim,
        max_pairs=n_max,
        w_phys=w_phys,
        l_phys=l_phys,
        history_encoding_mode=mode,
    )


@dataclass(frozen=True)
class BeanTasteContext:
    """Compact fixed-size summary of shot recipe, optional style prior, and H3 bean preference history."""

    vector: tuple[float, ...]
    emb_dim: int
    history_pair_count: int
    has_style_prior: bool = False
    history_encoding_mode: str = HISTORY_ENCODING_LEGACY
    history_set_out_dim: int = 0

    def __post_init__(self) -> None:
        mode = validate_history_encoding_mode(self.history_encoding_mode)
        set_d = int(self.history_set_out_dim)
        expected = bean_context_dim(
            int(self.emb_dim),
            has_style_prior=bool(self.has_style_prior),
            history_encoding_mode=mode,
            history_set_out_dim=set_d,
        )
        if len(self.vector) != expected:
            raise ValueError(f"BeanTasteContext expected length {expected}, got {len(self.vector)}")
        cleaned = tuple(_require_finite(v, f"bean_ctx[{i}]") for i, v in enumerate(self.vector))
        object.__setattr__(self, "vector", cleaned)
        object.__setattr__(self, "emb_dim", int(self.emb_dim))
        object.__setattr__(self, "history_pair_count", int(self.history_pair_count))
        object.__setattr__(self, "has_style_prior", bool(self.has_style_prior))
        object.__setattr__(self, "history_encoding_mode", mode)
        object.__setattr__(self, "history_set_out_dim", set_d)

    @property
    def meta_dim(self) -> int:
        return DUAL_BEAN_CONTEXT_META_DIM if self.has_style_prior else BEAN_CONTEXT_META_DIM

    def as_array(self) -> np.ndarray:
        return np.asarray(self.vector, dtype=np.float32)


def build_bean_taste_context_from_embeddings(
    w_emb: np.ndarray,
    l_emb: np.ndarray,
    confidences: np.ndarray | Sequence[float],
    *,
    emb_dim: int,
    dose_in_g: float,
    target_yield_hint_g: float,
    roast_level_code: float = 0.0,
    style_prior: BrewStylePrior | None = None,
    history_encoding_mode: str = HISTORY_ENCODING_LEGACY,
    w_phys: np.ndarray | None = None,
    l_phys: np.ndarray | None = None,
    tried_phys: np.ndarray | None = None,
) -> BeanTasteContext:
    """Pack pre-encoded preference pair embeddings & physical summaries into a fixed-size `BeanTasteContext`."""
    mode = validate_history_encoding_mode(history_encoding_mode)
    dose_norm = float(np.clip((_require_finite(dose_in_g, "dose_in_g") - 18.0) / 4.0, -3.0, 3.0))
    yield_norm = float(np.clip((_require_finite(target_yield_hint_g, "target_yield_hint_g") - 36.0) / 18.0, -3.0, 3.0))
    roast_c = _require_finite(roast_level_code, "roast_level_code")
    roast_norm = (roast_c - 3.0) / 2.0 if 1.0 <= roast_c <= 5.0 else 0.0
    style_meta = list(style_prior.style_meta_features()) if style_prior is not None else []
    has_style = style_prior is not None

    conf = np.asarray(confidences, dtype=np.float64).reshape(-1)
    n_pairs = int(conf.shape[0])

    def _bag_state_summary_26d() -> np.ndarray:
        if tried_phys is not None and tried_phys.shape[0] > 0:
            phys_mat = np.asarray(tried_phys, dtype=np.float64)
        elif n_pairs > 0 and w_phys is not None and l_phys is not None:
            interleaved = np.empty((2 * n_pairs, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float64)
            interleaved[0::2] = np.asarray(w_phys, dtype=np.float64)
            interleaved[1::2] = np.asarray(l_phys, dtype=np.float64)
            phys_mat = interleaved
        else:
            return np.zeros((HISTORY_BAG_STATE_EXTRA_DIM,), dtype=np.float32)
        tried_shot_frac = float(min(phys_mat.shape[0], 6)) / 6.0
        has_uncompared_anchor = 1.0 if n_pairs == 0 else 0.0
        last_phys = phys_mat[-1]
        mean_phys = np.mean(phys_mat, axis=0)
        std_phys = np.std(phys_mat, axis=0) if phys_mat.shape[0] > 1 else np.zeros((HISTORY_PHYS_SUMMARY_DIM,), dtype=np.float64)
        return np.concatenate(
            [
                np.asarray([tried_shot_frac, has_uncompared_anchor], dtype=np.float32),
                np.clip(last_phys, -4.0, 4.0).astype(np.float32),
                np.clip(mean_phys, -4.0, 4.0).astype(np.float32),
                np.clip(std_phys, 0.0, 4.0).astype(np.float32),
            ],
            axis=0,
        )

    if n_pairs == 0:
        meta = np.asarray([dose_norm, yield_norm, roast_norm, 0.0, *style_meta], dtype=np.float32)
        hist_len = (
            2 * int(emb_dim)
            if mode in (HISTORY_ENCODING_LEGACY, HISTORY_ENCODING_DEEPSETS_H3_ONLY)
            else 3 * int(emb_dim) + HISTORY_WINNER_SUMMARY_EXTRA_DIM
        )
        parts = [meta, np.zeros(hist_len, dtype=np.float32)]
        if mode == HISTORY_ENCODING_DEEPSETS_BAG:
            parts.append(_bag_state_summary_26d())
        vec = np.concatenate(parts, axis=0)
        return BeanTasteContext(
            vector=tuple(float(v) for v in vec),
            emb_dim=int(emb_dim),
            history_pair_count=0,
            has_style_prior=has_style,
            history_encoding_mode=mode,
            history_set_out_dim=0,
        )

    w_e = np.asarray(w_emb, dtype=np.float64)
    l_e = np.asarray(l_emb, dtype=np.float64)
    conf_w = conf / max(float(np.sum(conf)), 1e-6)
    mean_win_emb = np.sum(w_e * conf_w[:, None], axis=0)
    hist_conf = float(n_pairs) / float(n_pairs + 2.0)
    meta = np.asarray([dose_norm, yield_norm, roast_norm, hist_conf, *style_meta], dtype=np.float32)

    if mode in (HISTORY_ENCODING_LEGACY, HISTORY_ENCODING_DEEPSETS_H3_ONLY):
        taste_dir_emb = np.sum((w_e - l_e) * conf_w[:, None], axis=0)
        vec = np.concatenate(
            [
                meta,
                np.clip(mean_win_emb, -6.0, 6.0).astype(np.float32),
                np.clip(taste_dir_emb, -6.0, 6.0).astype(np.float32),
            ],
            axis=0,
        )
    else:
        if w_phys is None or l_phys is None:
            raise ValueError(f"w_phys and l_phys are required for history_encoding_mode={mode!r}")
        diff_emb = w_e - l_e
        emb_pos = np.sum(np.maximum(0.0, diff_emb) * conf_w[:, None], axis=0)
        emb_neg = np.sum(np.maximum(0.0, -diff_emb) * conf_w[:, None], axis=0)
        wp = np.asarray(w_phys, dtype=np.float64)
        lp = np.asarray(l_phys, dtype=np.float64)
        win_phys_mean = np.sum(wp * conf_w[:, None], axis=0)
        w_key = wp[:, _SPLIT_MARGIN_PHYS_IDX]
        l_key = lp[:, _SPLIT_MARGIN_PHYS_IDX]
        phys_repel_low = np.sum(np.maximum(0.0, w_key - l_key) * conf_w[:, None], axis=0)
        phys_repel_high = np.sum(np.maximum(0.0, l_key - w_key) * conf_w[:, None], axis=0)
        parts = [
            meta,
            np.clip(mean_win_emb, -6.0, 6.0).astype(np.float32),
            np.clip(emb_pos, 0.0, 6.0).astype(np.float32),
            np.clip(emb_neg, 0.0, 6.0).astype(np.float32),
            np.clip(win_phys_mean, -4.0, 4.0).astype(np.float32),
            np.clip(phys_repel_low, 0.0, 4.0).astype(np.float32),
            np.clip(phys_repel_high, 0.0, 4.0).astype(np.float32),
        ]
        if mode == HISTORY_ENCODING_DEEPSETS_BAG:
            parts.append(_bag_state_summary_26d())
        vec = np.concatenate(parts, axis=0)
    return BeanTasteContext(
        vector=tuple(float(v) for v in vec),
        emb_dim=int(emb_dim),
        history_pair_count=n_pairs,
        has_style_prior=has_style,
        history_encoding_mode=mode,
        history_set_out_dim=0,
    )


def build_bean_taste_context(
    reward_artifact: PreferenceRewardArtifact,
    history: BeanPreferenceHistory | None,
    *,
    dose_in_g: float,
    target_yield_hint_g: float,
    roast_level_code: float = 0.0,
    style_prior: BrewStylePrior | None = None,
    history_encoding_mode: str = HISTORY_ENCODING_LEGACY,
) -> BeanTasteContext:
    """Encode bean preference history H_bean (+ optional BrewStylePrior) using an H3-v2 artifact."""
    mode = validate_history_encoding_mode(history_encoding_mode)
    hist = history if history is not None else BeanPreferenceHistory.empty()
    recent = hist.comparisons[-reward_artifact.max_history_pairs :]
    emb_dim = reward_artifact.emb_dim

    tried_phys: np.ndarray | None = None
    if mode == HISTORY_ENCODING_DEEPSETS_BAG and hist.prior_shot_features:
        tried_phys = np.stack([extract_shot_physical_summary_8d(f) for f in hist.prior_shot_features], axis=0)

    if not recent:
        return build_bean_taste_context_from_embeddings(
            np.zeros((0, emb_dim), dtype=np.float32),
            np.zeros((0, emb_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            emb_dim=emb_dim,
            dose_in_g=dose_in_g,
            target_yield_hint_g=target_yield_hint_g,
            roast_level_code=roast_level_code,
            style_prior=style_prior,
            history_encoding_mode=mode,
            tried_phys=tried_phys,
        )

    med = np.asarray(reward_artifact.feature_median, dtype=np.float32)
    sc = np.asarray(reward_artifact.feature_scale, dtype=np.float32)
    if hist.prior_shot_features:
        pts = np.stack([f.as_array() for f in hist.prior_shot_features], axis=0)
    else:
        pts = np.stack(
            [p for obs in recent for p in (obs.winner_features.as_array(), obs.loser_features.as_array())],
            axis=0,
        )
    x_mean_s = np.mean(standardize_reward_features(pts, med, sc).astype(np.float64), axis=0)
    w_s = standardize_reward_features(np.stack([o.winner_features.as_array() for o in recent], axis=0), med, sc).astype(np.float64)
    l_s = standardize_reward_features(np.stack([o.loser_features.as_array() for o in recent], axis=0), med, sc).astype(np.float64)
    w_emb = reward_artifact._encode_np(w_s, w_s - x_mean_s[None, :])
    l_emb = reward_artifact._encode_np(l_s, l_s - x_mean_s[None, :])
    confs = np.asarray([o.confidence for o in recent], dtype=np.float64)
    w_phys = (
        None
        if mode in (HISTORY_ENCODING_LEGACY, HISTORY_ENCODING_DEEPSETS_H3_ONLY)
        else np.stack([extract_shot_physical_summary_8d(o.winner_features) for o in recent], axis=0)
    )
    l_phys = (
        None
        if mode in (HISTORY_ENCODING_LEGACY, HISTORY_ENCODING_DEEPSETS_H3_ONLY)
        else np.stack([extract_shot_physical_summary_8d(o.loser_features) for o in recent], axis=0)
    )
    return build_bean_taste_context_from_embeddings(
        w_emb,
        l_emb,
        confs,
        emb_dim=emb_dim,
        dose_in_g=dose_in_g,
        target_yield_hint_g=target_yield_hint_g,
        roast_level_code=roast_level_code,
        style_prior=style_prior,
        history_encoding_mode=mode,
        w_phys=w_phys,
        l_phys=l_phys,
        tried_phys=tried_phys,
    )


def build_bean_taste_context_sequence(
    seq_artifact: SequencePreferenceRewardArtifact,
    history: SequencePreferenceHistory | None,
    *,
    dose_in_g: float,
    target_yield_hint_g: float,
    roast_level_code: float = 0.0,
    style_prior: BrewStylePrior | None = None,
    history_encoding_mode: str = HISTORY_ENCODING_DEEPSETS,
) -> BeanTasteContext:
    """Encode full 2 Hz trajectory preference history `H_bean` directly using `A3` (`SequencePreferenceRewardArtifact`)."""
    mode = validate_history_encoding_mode(history_encoding_mode)
    hist = history if history is not None else SequencePreferenceHistory.empty()
    recent = hist.comparisons[-seq_artifact.max_history_pairs :]
    emb_dim = seq_artifact.emb_dim

    tried_phys: np.ndarray | None = None
    if mode == HISTORY_ENCODING_DEEPSETS_BAG and hist.prior_shot_observations:
        tried_phys = np.stack([extract_shot_physical_summary_8d_from_sequence(o) for o in hist.prior_shot_observations], axis=0)

    if not recent:
        return build_bean_taste_context_from_embeddings(
            np.zeros((0, emb_dim), dtype=np.float32),
            np.zeros((0, emb_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            emb_dim=emb_dim,
            dose_in_g=dose_in_g,
            target_yield_hint_g=target_yield_hint_g,
            roast_level_code=roast_level_code,
            style_prior=style_prior,
            history_encoding_mode=mode,
            tried_phys=tried_phys,
        )

    w_base = np.stack([seq_artifact.encode_trajectory(o.winner_obs)[2] for o in recent], axis=0)
    l_base = np.stack([seq_artifact.encode_trajectory(o.loser_obs)[2] for o in recent], axis=0)
    if hist.prior_shot_observations:
        p_base = np.stack([seq_artifact.encode_trajectory(o)[2] for o in hist.prior_shot_observations], axis=0)
        e_mean = np.mean(p_base, axis=0)
    else:
        e_mean = np.mean(np.concatenate([w_base, l_base], axis=0), axis=0)
    w_emb = seq_artifact.encode_phi_from_base(w_base, e_mean)
    l_emb = seq_artifact.encode_phi_from_base(l_base, e_mean)
    confs = np.asarray([o.confidence for o in recent], dtype=np.float64)
    w_phys = (
        None
        if mode in (HISTORY_ENCODING_LEGACY, HISTORY_ENCODING_DEEPSETS_H3_ONLY)
        else np.stack([extract_shot_physical_summary_8d_from_sequence(o.winner_obs) for o in recent], axis=0)
    )
    l_phys = (
        None
        if mode in (HISTORY_ENCODING_LEGACY, HISTORY_ENCODING_DEEPSETS_H3_ONLY)
        else np.stack([extract_shot_physical_summary_8d_from_sequence(o.loser_obs) for o in recent], axis=0)
    )
    return build_bean_taste_context_from_embeddings(
        w_emb,
        l_emb,
        confs,
        emb_dim=emb_dim,
        dose_in_g=dose_in_g,
        target_yield_hint_g=target_yield_hint_g,
        roast_level_code=roast_level_code,
        style_prior=style_prior,
        history_encoding_mode=mode,
        w_phys=w_phys,
        l_phys=l_phys,
        tried_phys=tried_phys,
    )


def build_live_policy_obs(
    *,
    pressure_bar: float,
    pump_flow_ml_s: float,
    beverage_flow_g_s: float,
    weight_g: float,
    water_pumped_ml: float,
    temperature_c: float,
    elapsed_s: float,
    prev_pressure_target_bar: float,
    prev_yield_stop_g: float,
    target_yield_hint_g: float,
    bean_context: BeanTasteContext,
    prev_flow_target_ml_s: float | None = None,
    prev_pump_mode: int = PUMP_TARGET_MODE_PRESSURE,
) -> np.ndarray:
    """Build one canonical 4 Hz observation vector for the recurrent Actor (legacy 10+68 or dual-limit 12+72)."""
    base_live = [
        float(pressure_bar) / 10.0,
        float(pump_flow_ml_s) / 6.0,
        float(beverage_flow_g_s) / 4.0,
        float(weight_g) / 50.0,
        float(water_pumped_ml) / 60.0,
        (float(temperature_c) - 90.0) / 10.0,
        float(elapsed_s) / 60.0,
        float(prev_pressure_target_bar) / 10.0,
        float(prev_yield_stop_g) / 50.0,
        float(weight_g) / max(float(target_yield_hint_g), 1.0),
    ]
    if bean_context.has_style_prior or prev_flow_target_ml_s is not None:
        q_prev = float(prev_flow_target_ml_s) if prev_flow_target_ml_s is not None else 4.0
        base_live.append(q_prev / 6.0)
        base_live.append(1.0 if int(prev_pump_mode) == PUMP_TARGET_MODE_FLOW else 0.0)
    live = np.asarray(base_live, dtype=np.float32)
    if not np.all(np.isfinite(live)):
        raise ValueError("live policy observation contains non-finite telemetry")
    return np.concatenate([live, bean_context.as_array()], axis=0)


@dataclass(frozen=True)
class DistributionSummary:
    mean: float
    p05: float
    p50: float
    p95: float

    @classmethod
    def from_values(cls, values: Sequence[float] | np.ndarray) -> "DistributionSummary":
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("DistributionSummary requires non-empty finite values")
        return cls(
            mean=float(np.mean(arr)),
            p05=float(np.percentile(arr, 5)),
            p50=float(np.percentile(arr, 50)),
            p95=float(np.percentile(arr, 95)),
        )

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "p05": self.p05, "p50": self.p50, "p95": self.p95}


@dataclass(frozen=True)
class AntiHackAuditMetrics:
    """Read-only shot realism & reward-hacking diagnostic comparing Actor vs. Real Human Shots."""

    shot_time_s: DistributionSummary
    peak_pressure_bar: DistributionSummary
    mean_pressure_bar: DistributionSummary
    final_yield_g: DistributionSummary
    brew_ratio: DistributionSummary
    mean_slew_bar_s: DistributionSummary
    max_abs_z_feat: DistributionSummary
    safety_violations: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "shot_time_s": self.shot_time_s.to_dict(),
            "peak_pressure_bar": self.peak_pressure_bar.to_dict(),
            "mean_pressure_bar": self.mean_pressure_bar.to_dict(),
            "final_yield_g": self.final_yield_g.to_dict(),
            "brew_ratio": self.brew_ratio.to_dict(),
            "mean_slew_bar_s": self.mean_slew_bar_s.to_dict(),
            "max_abs_z_feat": self.max_abs_z_feat.to_dict(),
            "safety_violations": self.safety_violations,
        }


@dataclass(frozen=True)
class NeubayPolicyEvalMetrics:
    """Offline evaluation summary for a closed-loop Recurrent REDQ NEUBAY Actor."""

    eval_episodes: int
    unseen_user_count: int
    world_model_ensemble_size: int
    mean_h3_reward_human: float
    mean_h3_reward_actor: float
    mean_h3_reward_gain: float
    actor_win_rate_vs_human: float
    actor_cvar10_reward: float
    history_personalization_action_l1: float
    human_audit: AntiHackAuditMetrics
    actor_audit: AntiHackAuditMetrics
    cold_eval_episodes: int = 0
    cold_h3_reward_gain: float = 0.0
    cold_win_rate_vs_human: float = 0.0
    warm_eval_episodes: int = 0
    warm_h3_reward_gain: float = 0.0
    warm_win_rate_vs_human: float = 0.0
    rollout_personalization_action_l1: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_episodes": self.eval_episodes,
            "unseen_user_count": self.unseen_user_count,
            "world_model_ensemble_size": self.world_model_ensemble_size,
            "mean_h3_reward_human": self.mean_h3_reward_human,
            "mean_h3_reward_actor": self.mean_h3_reward_actor,
            "mean_h3_reward_gain": self.mean_h3_reward_gain,
            "actor_win_rate_vs_human": self.actor_win_rate_vs_human,
            "actor_cvar10_reward": self.actor_cvar10_reward,
            "history_personalization_action_l1": self.history_personalization_action_l1,
            "rollout_personalization_action_l1": self.rollout_personalization_action_l1,
            "cold_eval_episodes": self.cold_eval_episodes,
            "cold_h3_reward_gain": self.cold_h3_reward_gain,
            "cold_win_rate_vs_human": self.cold_win_rate_vs_human,
            "warm_eval_episodes": self.warm_eval_episodes,
            "warm_h3_reward_gain": self.warm_h3_reward_gain,
            "warm_win_rate_vs_human": self.warm_win_rate_vs_human,
            "human_audit": self.human_audit.to_dict(),
            "actor_audit": self.actor_audit.to_dict(),
        }


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _leaky_relu_np(x: np.ndarray, slope: float = 0.01) -> np.ndarray:
    return np.where(x >= 0.0, x, slope * x)


def _layer_norm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w + b


def _encode_f32_b64(arr: np.ndarray) -> dict[str, Any]:
    c = np.ascontiguousarray(arr, dtype="<f4")
    if not np.all(np.isfinite(c)):
        raise ValueError("cannot serialize non-finite actor parameter")
    return {
        "shape": list(c.shape),
        "dtype": "float32",
        "b64": base64.b64encode(c.tobytes()).decode("ascii"),
    }


def _decode_f32_b64(entry: Any, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    if not isinstance(entry, Mapping):
        raise ValueError(f"invalid weight entry for {name}")
    shape = tuple(int(d) for d in entry.get("shape", ()))
    if shape != expected_shape:
        raise ValueError(f"shape mismatch for {name}: expected {expected_shape}, got {shape}")
    if entry.get("dtype") != "float32" or not isinstance(entry.get("b64"), str):
        raise ValueError(f"invalid float32 base64 payload for {name}")
    try:
        raw = base64.b64decode(entry["b64"].encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError(f"corrupt base64 payload for {name}") from exc
    expected_bytes = int(np.prod(expected_shape)) * 4
    if len(raw) != expected_bytes:
        raise ValueError(f"byte length mismatch for {name}")
    arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True).reshape(expected_shape)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"non-finite values in {name}")
    return arr


@dataclass(frozen=True)
class NeubayActorArtifact:
    """Pickle-free, zero-trust closed-loop Recurrent NEUBAY Actor artifact.

    Supports deterministic, zero-PyTorch CPU inference (`step_numpy`) at < 2 ms per 4 Hz tick,
    always mapping outputs through `PolicySafetyConfig.decode_safe_action`.
    """

    obs_dim: int
    h3_emb_dim: int
    rnn_hidden_dim: int
    mlp_hidden_dim: int
    safety_config: PolicySafetyConfig
    weights: Mapping[str, np.ndarray]
    world_model_ensemble_size: int = 100
    training_steps: int = 0
    skip_bean_context: bool = False
    dual_limit: bool = False
    history_encoding_mode: str = HISTORY_ENCODING_LEGACY
    history_set_hidden_dim: int = DEFAULT_HISTORY_SET_HIDDEN_DIM
    history_set_out_dim: int = DEFAULT_HISTORY_SET_OUT_DIM
    history_encoder_type: str = HISTORY_ENCODER_H3_V2
    format: str = NEUBAY_POLICY_FORMAT

    def __post_init__(self) -> None:
        if self.format != NEUBAY_POLICY_FORMAT:
            raise ValueError(f"unsupported NEUBAY actor format: {self.format!r}")
        if not isinstance(self.dual_limit, bool):
            raise ValueError("dual_limit must be a boolean")
        mode = validate_history_encoding_mode(self.history_encoding_mode)
        object.__setattr__(self, "history_encoding_mode", mode)
        enc_type = validate_history_encoder_type(self.history_encoder_type)
        object.__setattr__(self, "history_encoder_type", enc_type)
        has_set = uses_history_set_encoder(mode)
        set_h = int(self.history_set_hidden_dim) if has_set else 0
        set_o = int(self.history_set_out_dim) if has_set else 0
        if has_set and (set_h < 8 or set_o < 4):
            raise ValueError(f"history_set_hidden_dim must be >= 8 and history_set_out_dim >= 4 for {mode}")
        object.__setattr__(self, "history_set_hidden_dim", set_h)
        object.__setattr__(self, "history_set_out_dim", set_o)

        expected_obs = policy_obs_dim(
            self.h3_emb_dim,
            dual_limit=self.dual_limit,
            history_encoding_mode=mode,
            history_set_out_dim=set_o if has_set else DEFAULT_HISTORY_SET_OUT_DIM,
        )
        if self.obs_dim != expected_obs:
            raise ValueError(f"obs_dim {self.obs_dim} does not match expected {expected_obs} for mode={mode}")
        if self.rnn_hidden_dim < 8 or self.mlp_hidden_dim < 8:
            raise ValueError("rnn_hidden_dim and mlp_hidden_dim must be >= 8")
        if not isinstance(self.skip_bean_context, bool):
            raise ValueError("skip_bean_context must be a boolean")

        expected_shapes = self.expected_weight_shapes(
            self.obs_dim,
            self.rnn_hidden_dim,
            self.mlp_hidden_dim,
            skip_bean_context=self.skip_bean_context,
            dual_limit=self.dual_limit,
            h3_emb_dim=self.h3_emb_dim,
            history_encoding_mode=mode,
            history_set_hidden_dim=set_h,
            history_set_out_dim=set_o,
        )
        if set(self.weights.keys()) != set(expected_shapes.keys()):
            raise ValueError("actor artifact weight keys do not match architecture")
        validated: dict[str, np.ndarray] = {}
        for k, exp_shape in expected_shapes.items():
            arr = np.asarray(self.weights[k], dtype=np.float32)
            if arr.shape != exp_shape or not np.all(np.isfinite(arr)):
                raise ValueError(f"invalid weight array {k}: expected finite shape {exp_shape}, got {arr.shape}")
            validated[k] = arr.copy()
        object.__setattr__(self, "weights", validated)

    @property
    def action_dim(self) -> int:
        return DUAL_POLICY_ACTION_DIM if self.dual_limit else POLICY_ACTION_DIM

    @property
    def live_obs_dim(self) -> int:
        return DUAL_POLICY_LIVE_OBS_DIM if self.dual_limit else POLICY_LIVE_OBS_DIM

    @property
    def has_history_set_encoder(self) -> bool:
        return uses_history_set_encoder(self.history_encoding_mode)

    @staticmethod
    def expected_weight_shapes(
        obs_dim: int,
        rnn_h: int,
        mlp_h: int,
        *,
        skip_bean_context: bool = False,
        dual_limit: bool = False,
        h3_emb_dim: int = 32,
        history_encoding_mode: str = HISTORY_ENCODING_LEGACY,
        history_set_hidden_dim: int = DEFAULT_HISTORY_SET_HIDDEN_DIM,
        history_set_out_dim: int = DEFAULT_HISTORY_SET_OUT_DIM,
    ) -> dict[str, tuple[int, ...]]:
        mode = validate_history_encoding_mode(history_encoding_mode)
        live_dim = DUAL_POLICY_LIVE_OBS_DIM if dual_limit else POLICY_LIVE_OBS_DIM
        act_dim = DUAL_POLICY_ACTION_DIM if dual_limit else POLICY_ACTION_DIM
        bean_dim = obs_dim - live_dim
        fc1_in = rnn_h + bean_dim if skip_bean_context else rnn_h
        shapes: dict[str, tuple[int, ...]] = {
            "enc_in_w": (rnn_h, obs_dim),
            "enc_in_b": (rnn_h,),
            "enc_ln_w": (rnn_h,),
            "enc_ln_b": (rnn_h,),
            "gru_w_ih": (3 * rnn_h, rnn_h),
            "gru_b_ih": (3 * rnn_h,),
            "gru_w_hh": (3 * rnn_h, rnn_h),
            "gru_b_hh": (3 * rnn_h,),
            "fc1_w": (mlp_h, fc1_in),
            "fc1_b": (mlp_h,),
            "ln1_w": (mlp_h,),
            "ln1_b": (mlp_h,),
            "fc2_w": (mlp_h, mlp_h),
            "fc2_b": (mlp_h,),
            "ln2_w": (mlp_h,),
            "ln2_b": (mlp_h,),
            "mu_w": (act_dim, mlp_h),
            "mu_b": (act_dim,),
        }
        if uses_history_set_encoder(mode):
            p_in = history_pair_feature_dim(h3_emb_dim, history_encoding_mode=mode)
            hs = int(history_set_hidden_dim)
            ds = int(history_set_out_dim)
            shapes.update(
                {
                    "hist_fc1_w": (hs, p_in),
                    "hist_fc1_b": (hs,),
                    "hist_ln1_w": (hs,),
                    "hist_ln1_b": (hs,),
                    "hist_val_w": (ds, hs),
                    "hist_val_b": (ds,),
                    "hist_attn_w": (1, hs),
                    "hist_attn_b": (1,),
                    "hist_pool_w": (ds, 2 * ds),
                    "hist_pool_b": (ds,),
                    "hist_pool_ln_w": (ds,),
                    "hist_pool_ln_b": (ds,),
                }
            )
        return shapes

    def encode_history_set_numpy(
        self,
        pair_feats: np.ndarray,
        pair_log_conf: np.ndarray,
        pair_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Permutation-invariant DeepSets + Attention history encoder in pure NumPy (runs once pre-shot)."""
        if not self.has_history_set_encoder:
            raise ValueError("encode_history_set_numpy requires a DeepSets history encoding mode")
        p_in = history_pair_feature_dim(self.h3_emb_dim, history_encoding_mode=self.history_encoding_mode)
        pf = np.asarray(pair_feats, dtype=np.float32)
        lc = np.asarray(pair_log_conf, dtype=np.float32).reshape(-1)
        if pf.ndim != 2 or pf.shape[1] != p_in or pf.shape[0] != lc.shape[0]:
            raise ValueError(f"pair_feats must have shape (N, {p_in}) matching pair_log_conf (N,)")
        if not np.all(np.isfinite(pf)) or not np.all(np.isfinite(lc)):
            raise ValueError("pair_feats and pair_log_conf must be finite")
        if pair_mask is None:
            valid = np.ones((pf.shape[0],), dtype=bool)
        else:
            pm = np.asarray(pair_mask, dtype=np.float32).reshape(-1)
            if pm.shape != (pf.shape[0],) or not np.all(np.isfinite(pm)):
                raise ValueError("pair_mask must be finite with shape (N,)")
            valid = pm > 0.5
        if not bool(np.any(valid)):
            return np.zeros((self.history_set_out_dim,), dtype=np.float32)

        pf_v = pf[valid].astype(np.float64)
        lc_v = lc[valid].astype(np.float64)
        w = self.weights
        h = _leaky_relu_np(
            _layer_norm_np(pf_v @ w["hist_fc1_w"].astype(np.float64).T + w["hist_fc1_b"].astype(np.float64), w["hist_ln1_w"].astype(np.float64), w["hist_ln1_b"].astype(np.float64)),
            0.01,
        )
        val = h @ w["hist_val_w"].astype(np.float64).T + w["hist_val_b"].astype(np.float64)
        logits = (h @ w["hist_attn_w"].astype(np.float64).T + w["hist_attn_b"].astype(np.float64)).reshape(-1) + lc_v
        logits = logits - float(np.max(logits))
        exp_l = np.exp(logits)
        attn = exp_l / max(float(np.sum(exp_l)), 1e-8)
        z_attn = np.sum(val * attn[:, None], axis=0)
        z_max = np.max(val, axis=0)
        pooled = np.concatenate([z_attn, z_max], axis=-1)
        out = _leaky_relu_np(
            _layer_norm_np(
                pooled @ w["hist_pool_w"].astype(np.float64).T + w["hist_pool_b"].astype(np.float64),
                w["hist_pool_ln_w"].astype(np.float64),
                w["hist_pool_ln_b"].astype(np.float64),
            ),
            0.01,
        )
        return out.astype(np.float32)

    def build_runtime_bean_context(
        self,
        reward_artifact: PreferenceRewardArtifact,
        history: BeanPreferenceHistory | None,
        *,
        dose_in_g: float,
        target_yield_hint_g: float,
        roast_level_code: float = 0.0,
        style_prior: BrewStylePrior | None = None,
    ) -> BeanTasteContext:
        """Build the exact pre-shot runtime `BeanTasteContext` matching this artifact's history encoder."""
        sp = style_prior if self.dual_limit else None
        base_ctx = build_bean_taste_context(
            reward_artifact,
            history,
            dose_in_g=dose_in_g,
            target_yield_hint_g=target_yield_hint_g,
            roast_level_code=roast_level_code,
            style_prior=sp,
            history_encoding_mode=self.history_encoding_mode,
        )
        if not self.has_history_set_encoder:
            return base_ctx
        p_feats, p_lconf, p_mask = extract_history_pair_tensors(
            reward_artifact,
            history,
            history_encoding_mode=self.history_encoding_mode,
        )
        set_emb = self.encode_history_set_numpy(p_feats, p_lconf, p_mask)
        full_vec = np.concatenate([base_ctx.as_array(), set_emb], axis=0)
        return BeanTasteContext(
            vector=tuple(float(v) for v in full_vec),
            emb_dim=base_ctx.emb_dim,
            history_pair_count=base_ctx.history_pair_count,
            has_style_prior=base_ctx.has_style_prior,
            history_encoding_mode=self.history_encoding_mode,
            history_set_out_dim=self.history_set_out_dim,
        )

    def build_runtime_bean_context_sequence(
        self,
        seq_artifact: SequencePreferenceRewardArtifact,
        history: SequencePreferenceHistory | None,
        *,
        dose_in_g: float,
        target_yield_hint_g: float,
        roast_level_code: float = 0.0,
        style_prior: BrewStylePrior | None = None,
    ) -> BeanTasteContext:
        """Build the exact pre-shot runtime `BeanTasteContext` using `A3` (`SequencePreferenceRewardArtifact`)."""
        if self.history_encoder_type != HISTORY_ENCODER_SEQUENCE_A3:
            raise ValueError(
                f"actor artifact uses history_encoder_type={self.history_encoder_type!r}, not {HISTORY_ENCODER_SEQUENCE_A3!r}"
            )
        sp = style_prior if self.dual_limit else None
        base_ctx = build_bean_taste_context_sequence(
            seq_artifact,
            history,
            dose_in_g=dose_in_g,
            target_yield_hint_g=target_yield_hint_g,
            roast_level_code=roast_level_code,
            style_prior=sp,
            history_encoding_mode=self.history_encoding_mode,
        )
        if not self.has_history_set_encoder:
            return base_ctx
        p_feats, p_lconf, p_mask = extract_history_pair_tensors_sequence(
            seq_artifact,
            history,
            history_encoding_mode=self.history_encoding_mode,
        )
        set_emb = self.encode_history_set_numpy(p_feats, p_lconf, p_mask)
        full_vec = np.concatenate([base_ctx.as_array(), set_emb], axis=0)
        return BeanTasteContext(
            vector=tuple(float(v) for v in full_vec),
            emb_dim=base_ctx.emb_dim,
            history_pair_count=base_ctx.history_pair_count,
            has_style_prior=base_ctx.has_style_prior,
            history_encoding_mode=self.history_encoding_mode,
            history_set_out_dim=self.history_set_out_dim,
        )

    def initial_hidden(self) -> np.ndarray:
        return np.zeros((self.rnn_hidden_dim,), dtype=np.float32)

    def step_raw_numpy(
        self,
        obs: np.ndarray,
        hidden: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic 1-tick recurrent Actor forward pass in pure NumPy (zero PyTorch)."""
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        if x.shape != (self.obs_dim,) or not np.all(np.isfinite(x)):
            raise ValueError(f"obs must be finite vector of length {self.obs_dim}")
        h_prev = self.initial_hidden() if hidden is None else np.asarray(hidden, dtype=np.float32).reshape(-1)
        if h_prev.shape != (self.rnn_hidden_dim,) or not np.all(np.isfinite(h_prev)):
            raise ValueError(f"hidden must be finite vector of length {self.rnn_hidden_dim}")

        w = self.weights
        emb = _leaky_relu_np(_layer_norm_np(x @ w["enc_in_w"].T + w["enc_in_b"], w["enc_ln_w"], w["enc_ln_b"]), 0.01)

        gi = emb @ w["gru_w_ih"].T + w["gru_b_ih"]
        gh = h_prev @ w["gru_w_hh"].T + w["gru_b_hh"]
        h = self.rnn_hidden_dim
        r = _sigmoid_np(gi[:h] + gh[:h])
        z = _sigmoid_np(gi[h : 2 * h] + gh[h : 2 * h])
        n = np.tanh(gi[2 * h :] + r * gh[2 * h :])
        h_next = ((1.0 - z) * n + z * h_prev).astype(np.float32)

        head_in = np.concatenate([h_next, x[self.live_obs_dim :]], axis=-1) if self.skip_bean_context else h_next
        u1 = _leaky_relu_np(_layer_norm_np(head_in @ w["fc1_w"].T + w["fc1_b"], w["ln1_w"], w["ln1_b"]), 0.01)
        u2 = _leaky_relu_np(_layer_norm_np(u1 @ w["fc2_w"].T + w["fc2_b"], w["ln2_w"], w["ln2_b"]), 0.01)
        mu = u2 @ w["mu_w"].T + w["mu_b"]
        action_norm = np.tanh(mu).astype(np.float32)
        return action_norm, h_next

    def act_safe(
        self,
        obs: np.ndarray,
        hidden: np.ndarray | None,
        *,
        previous_pressure_bar: float,
        target_yield_hint_g: float,
        previous_flow_ml_s: float = 4.0,
        style_prior: BrewStylePrior | None = None,
        dt_s: float = 0.25,
    ) -> tuple[ControlCommand, np.ndarray]:
        """Compute one strictly safety-clamped `ControlCommand` and next GRU state on CPU."""
        raw_act, next_h = self.step_raw_numpy(obs, hidden)
        if self.dual_limit:
            cmd = self.safety_config.decode_safe_dual_action(
                raw_act,
                previous_pressure_bar=previous_pressure_bar,
                previous_flow_ml_s=previous_flow_ml_s,
                target_yield_hint_g=target_yield_hint_g,
                style_prior=style_prior,
                dt_s=dt_s,
            )
            return cmd, next_h
        cmd = self.safety_config.decode_safe_action(
            raw_act,
            previous_pressure_bar=previous_pressure_bar,
            target_yield_hint_g=target_yield_hint_g,
            dt_s=dt_s,
        )
        return cmd, next_h

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": self.format,
            "obs_dim": self.obs_dim,
            "h3_emb_dim": self.h3_emb_dim,
            "rnn_hidden_dim": self.rnn_hidden_dim,
            "mlp_hidden_dim": self.mlp_hidden_dim,
            "safety_config": self.safety_config.to_dict(),
            "world_model_ensemble_size": self.world_model_ensemble_size,
            "training_steps": self.training_steps,
            "skip_bean_context": self.skip_bean_context,
            "dual_limit": self.dual_limit,
            "weights": {k: _encode_f32_b64(v) for k, v in self.weights.items()},
        }
        if self.history_encoding_mode != HISTORY_ENCODING_LEGACY:
            payload["history_encoding_mode"] = self.history_encoding_mode
        if self.has_history_set_encoder:
            payload["history_set_hidden_dim"] = self.history_set_hidden_dim
            payload["history_set_out_dim"] = self.history_set_out_dim
        if self.history_encoder_type != HISTORY_ENCODER_H3_V2:
            payload["history_encoder_type"] = self.history_encoder_type
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NeubayActorArtifact":
        if not isinstance(data, Mapping):
            raise ValueError("NEUBAY actor artifact must be a mapping")
        if data.get("format") != NEUBAY_POLICY_FORMAT:
            raise ValueError(f"unsupported NEUBAY actor format: {data.get('format')!r}")
        obs_dim = int(data["obs_dim"])
        h3_emb_dim = int(data["h3_emb_dim"])
        rnn_h = int(data["rnn_hidden_dim"])
        mlp_h = int(data["mlp_hidden_dim"])
        raw_skip = data.get("skip_bean_context", False)
        if not isinstance(raw_skip, bool):
            raise ValueError("skip_bean_context must be a boolean")
        raw_dual = data.get("dual_limit", False)
        if not isinstance(raw_dual, bool):
            raise ValueError("dual_limit must be a boolean")
        hist_mode = validate_history_encoding_mode(str(data.get("history_encoding_mode", HISTORY_ENCODING_LEGACY)))
        enc_type = validate_history_encoder_type(str(data.get("history_encoder_type", HISTORY_ENCODER_H3_V2)))
        has_set = uses_history_set_encoder(hist_mode)
        hist_set_h = int(data.get("history_set_hidden_dim", DEFAULT_HISTORY_SET_HIDDEN_DIM)) if has_set else 0
        hist_set_o = int(data.get("history_set_out_dim", DEFAULT_HISTORY_SET_OUT_DIM)) if has_set else 0
        safety = PolicySafetyConfig.from_dict(data["safety_config"])
        raw_w = data.get("weights")
        if not isinstance(raw_w, Mapping):
            raise ValueError("NEUBAY actor artifact missing weights mapping")
        expected = cls.expected_weight_shapes(
            obs_dim,
            rnn_h,
            mlp_h,
            skip_bean_context=raw_skip,
            dual_limit=raw_dual,
            h3_emb_dim=h3_emb_dim,
            history_encoding_mode=hist_mode,
            history_set_hidden_dim=hist_set_h,
            history_set_out_dim=hist_set_o,
        )
        if set(raw_w.keys()) != set(expected.keys()):
            raise ValueError("NEUBAY actor artifact weight keys mismatch")
        decoded = {k: _decode_f32_b64(raw_w[k], shape, k) for k, shape in expected.items()}
        return cls(
            obs_dim=obs_dim,
            h3_emb_dim=h3_emb_dim,
            rnn_hidden_dim=rnn_h,
            mlp_hidden_dim=mlp_h,
            safety_config=safety,
            weights=decoded,
            world_model_ensemble_size=int(data.get("world_model_ensemble_size", 100)),
            training_steps=int(data.get("training_steps", 0)),
            skip_bean_context=raw_skip,
            dual_limit=raw_dual,
            history_encoding_mode=hist_mode,
            history_set_hidden_dim=hist_set_h,
            history_set_out_dim=hist_set_o,
            history_encoder_type=enc_type,
            format=str(data["format"]),
        )
