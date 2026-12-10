from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

SYSTEM_INFO_EXTENDED_RECORDING: int = 1 << 4

TRAJECTORY_FEATURE_NAMES: tuple[str, ...] = (
    "brew_ratio",
    "dose_g",
    "total_time_s",
    "time_to_first_drop_s",
    "mean_flow_gs",
    "early_flow_gs",
    "mid_flow_gs",
    "late_flow_gs",
    "flow_slope_gs",
    "peak_pressure_bar",
    "mean_pressure_bar",
    "pressure_decline_bar",
    "flow_roughness_gs",
    "mean_temp_c",
)
TRAJECTORY_FEATURE_DIM: int = len(TRAJECTORY_FEATURE_NAMES)


@dataclass(frozen=True)
class TrajectoryFeatures:
    """Profile-agnostic 14D summary of a realized physical extraction trajectory."""

    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.values) != TRAJECTORY_FEATURE_DIM:
            raise ValueError(f"expected {TRAJECTORY_FEATURE_DIM} trajectory features, got {len(self.values)}")
        cleaned = tuple(_require_finite(v, f"feature[{i}]") for i, v in enumerate(self.values))
        object.__setattr__(self, "values", cleaned)

    def as_array(self) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float64)

    def to_dict(self) -> dict[str, float]:
        return {name: self.values[i] for i, name in enumerate(TRAJECTORY_FEATURE_NAMES)}


def extract_trajectory_features(
    *,
    elapsed_s: Sequence[float] | np.ndarray,
    pressure_bar: Sequence[float] | np.ndarray,
    beverage_flow_gs: Sequence[float] | np.ndarray,
    weight_g: Sequence[float] | np.ndarray,
    temperature_c: Sequence[float] | np.ndarray | None = None,
    valve_open: Sequence[bool | int] | np.ndarray | None = None,
    system_info: Sequence[int] | np.ndarray | None = None,
    dose_g: float,
    beverage_out_g: float | None = None,
    shot_time_s: float | None = None,
) -> TrajectoryFeatures:
    """Compute canonical 14D physical trajectory features identically across Python and C++.

    Zero-trust filtering:
    - Ignores samples with SYSTEM_INFO_EXTENDED_RECORDING bit set.
    - Ignores post-cup-removal weight drops (> 1.0 g drop below running max weight).
    - Ignores non-finite samples cleanly.
    """
    dose = _require_finite(dose_g, "dose_g")
    if dose <= 0.1 or dose > 100.0:
        raise ValueError("dose_g must be within (0.1, 100.0]")

    t = np.asarray(elapsed_s, dtype=np.float64)
    p = np.asarray(pressure_bar, dtype=np.float64)
    q = np.asarray(beverage_flow_gs, dtype=np.float64)
    w = np.asarray(weight_g, dtype=np.float64)
    n = len(t)
    if n < 2 or len(p) != n or len(q) != n or len(w) != n:
        raise ValueError("trajectory arrays must have equal length >= 2")

    temp = (
        np.asarray(temperature_c, dtype=np.float64)
        if temperature_c is not None and len(temperature_c) == n
        else np.full(n, 93.0, dtype=np.float64)
    )
    valve = (
        np.asarray(valve_open, dtype=bool)
        if valve_open is not None and len(valve_open) == n
        else np.ones(n, dtype=bool)
    )
    sysinfo = (
        np.asarray(system_info, dtype=np.int64)
        if system_info is not None and len(system_info) == n
        else np.zeros(n, dtype=np.int64)
    )

    valid_indices: list[int] = []
    max_w = 0.0
    for i in range(n):
        if (int(sysinfo[i]) & SYSTEM_INFO_EXTENDED_RECORDING) != 0:
            continue
        if not (math.isfinite(t[i]) and math.isfinite(p[i]) and math.isfinite(q[i]) and math.isfinite(w[i])):
            continue
        if w[i] + 1.0 < max_w:
            continue
        if w[i] > max_w:
            max_w = float(w[i])
        valid_indices.append(i)

    if len(valid_indices) < 2:
        raise ValueError("insufficient valid trajectory samples after filtering")

    idx = np.asarray(valid_indices, dtype=np.int64)
    t_v = np.clip(t[idx], 0.0, 300.0)
    p_v = np.clip(p[idx], 0.0, 15.0)
    q_v = np.clip(q[idx], 0.0, 12.0)
    w_v = np.clip(w[idx], 0.0, 300.0)
    temp_v = np.where(np.isfinite(temp[idx]) & (temp[idx] >= 60.0) & (temp[idx] <= 110.0), temp[idx], 93.0)
    valve_v = valve[idx]

    final_weight = (
        float(beverage_out_g)
        if beverage_out_g is not None and math.isfinite(float(beverage_out_g)) and float(beverage_out_g) > 0.0
        else float(np.max(w_v))
    )
    final_weight = float(np.clip(final_weight, 0.5, 300.0))
    brew_ratio = float(np.clip(final_weight / dose, 0.2, 20.0))

    total_time = (
        float(shot_time_s)
        if shot_time_s is not None and math.isfinite(float(shot_time_s)) and float(shot_time_s) > 0.0
        else float(t_v[-1] - t_v[0])
    )
    total_time = float(np.clip(total_time, 1.0, 180.0))

    first_drop_mask = w_v >= 0.5
    if np.any(first_drop_mask):
        ttfd = float(t_v[int(np.argmax(first_drop_mask))] - t_v[0])
    else:
        ttfd = min(total_time, 10.0)
    ttfd = float(np.clip(ttfd, 0.0, total_time))

    active_mask = valve_v & (p_v >= 1.0) & ((w_v >= 0.5) | (q_v >= 0.15))
    if int(np.sum(active_mask)) < 2:
        active_mask = valve_v & (p_v >= 0.5)
    if int(np.sum(active_mask)) < 2:
        active_mask = np.ones(len(t_v), dtype=bool)

    q_act = q_v[active_mask]
    p_act = p_v[active_mask]
    w_act = w_v[active_mask]
    temp_act = temp_v[active_mask]

    mean_flow = float(np.mean(q_act))
    progress = np.clip(w_act / max(final_weight, 1.0), 0.0, 1.0)

    def _band_mean(values: np.ndarray, lo: float, hi: float, fallback: float) -> float:
        band = (progress >= lo) & (progress <= hi if hi >= 1.0 else progress < hi)
        if np.any(band):
            return float(np.mean(values[band]))
        return fallback

    early_flow = _band_mean(q_act, 0.0, 1.0 / 3.0, mean_flow)
    mid_flow = _band_mean(q_act, 1.0 / 3.0, 2.0 / 3.0, mean_flow)
    late_flow = _band_mean(q_act, 2.0 / 3.0, 1.0, mean_flow)
    flow_slope = late_flow - early_flow

    peak_pressure = float(np.max(p_act))
    mean_pressure = float(np.mean(p_act))
    tail_pressure = _band_mean(p_act, 0.75, 1.0, float(p_act[-1]))
    pressure_decline = float(np.clip(peak_pressure - tail_pressure, -5.0, 15.0))

    if len(q_act) >= 2:
        diffs = np.diff(q_act)
        flow_roughness = float(np.sqrt(np.mean(diffs * diffs)))
    else:
        flow_roughness = 0.0

    mean_temp = float(np.mean(temp_act))

    return TrajectoryFeatures(
        values=(
            brew_ratio,
            dose,
            total_time,
            ttfd,
            mean_flow,
            early_flow,
            mid_flow,
            late_flow,
            flow_slope,
            peak_pressure,
            mean_pressure,
            pressure_decline,
            flow_roughness,
            mean_temp,
        )
    )

PREFERENCE_REWARD_FORMAT = "espresso_rl_preference_reward_h3_v1"

EXTRA_HYDRAULIC_FEATURE_NAMES: tuple[str, ...] = (
    "mean_conductance",
    "peak_conductance",
    "conductance_slope",
    "conductance_breakdown_ratio",
    "p95_conductance_rate",
    "preinfusion_fraction",
    "pressure_tracking_error_bar",
    "roast_level_norm",
)

REWARD_FEATURE_NAMES: tuple[str, ...] = TRAJECTORY_FEATURE_NAMES + EXTRA_HYDRAULIC_FEATURE_NAMES
REWARD_FEATURE_DIM: int = len(REWARD_FEATURE_NAMES)
REWARD_STANDARDIZED_CLIP: float = 4.0
_CURVE_RESAMPLE_STEPS: int = 64

_ROAST_MAP: dict[str, float] = {
    "light": 1.0,
    "light-medium": 2.0,
    "medium-light": 2.0,
    "medium": 3.0,
    "medium-dark": 4.0,
    "dark-medium": 4.0,
    "dark": 5.0,
}


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def parse_roast_level_code(raw: object) -> float:
    """Map free-text or numeric roast level onto canonical 1..5 scale (0.0 when unknown)."""
    if raw is None or isinstance(raw, bool):
        return 0.0
    if isinstance(raw, (int, float)):
        val = float(raw)
        if math.isfinite(val) and 1.0 <= val <= 5.0:
            return val
        return 0.0
    text = str(raw).strip().lower()
    if not text:
        return 0.0
    if text in _ROAST_MAP:
        return _ROAST_MAP[text]
    if "light" in text and "med" in text:
        return 2.0
    if "dark" in text and "med" in text:
        return 4.0
    if "light" in text:
        return 1.0
    if "dark" in text:
        return 5.0
    if "med" in text:
        return 3.0
    return 0.0


@dataclass(frozen=True)
class RewardShotFeatures:
    """Canonical machine-agnostic 22D hydraulic + conductance representation of a shot."""

    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.values) != REWARD_FEATURE_DIM:
            raise ValueError(f"expected {REWARD_FEATURE_DIM} reward features, got {len(self.values)}")
        cleaned = tuple(_require_finite(v, f"reward_feature[{i}]") for i, v in enumerate(self.values))
        object.__setattr__(self, "values", cleaned)

    def as_array(self) -> np.ndarray:
        return np.asarray(self.values, dtype=np.float32)

    def to_dict(self) -> dict[str, float]:
        return {name: self.values[i] for i, name in enumerate(REWARD_FEATURE_NAMES)}


def extract_reward_features_22d(
    *,
    elapsed_s: Sequence[float] | np.ndarray,
    pressure_bar: Sequence[float] | np.ndarray,
    beverage_flow_gs: Sequence[float] | np.ndarray,
    weight_g: Sequence[float] | np.ndarray,
    dose_g: float,
    pressure_target_bar: Sequence[float] | np.ndarray | None = None,
    temperature_c: Sequence[float] | np.ndarray | None = None,
    valve_open: Sequence[bool | int] | np.ndarray | None = None,
    system_info: Sequence[int] | np.ndarray | None = None,
    beverage_out_g: float | None = None,
    shot_time_s: float | None = None,
    roast_level_code: float = 0.0,
) -> RewardShotFeatures:
    """Compute canonical 22D physics + puck-conductance features from any machine trajectory.

    Combines the 14D `extract_trajectory_features` summary with 8 hydraulic conductance,
    puck-breakdown, channeling, preinfusion, pressure-tracking, and roast features.
    Applies zero-trust filtering identical to `extract_trajectory_features`.
    """
    feat14 = extract_trajectory_features(
        elapsed_s=elapsed_s,
        pressure_bar=pressure_bar,
        beverage_flow_gs=beverage_flow_gs,
        weight_g=weight_g,
        temperature_c=temperature_c,
        valve_open=valve_open,
        system_info=system_info,
        dose_g=dose_g,
        beverage_out_g=beverage_out_g,
        shot_time_s=shot_time_s,
    )

    t = np.asarray(elapsed_s, dtype=np.float64)
    p = np.asarray(pressure_bar, dtype=np.float64)
    q = np.asarray(beverage_flow_gs, dtype=np.float64)
    w = np.asarray(weight_g, dtype=np.float64)
    n = len(t)

    pt = (
        np.asarray(pressure_target_bar, dtype=np.float64)
        if pressure_target_bar is not None and len(pressure_target_bar) == n
        else p.copy()
    )
    valve = (
        np.asarray(valve_open, dtype=bool)
        if valve_open is not None and len(valve_open) == n
        else np.ones(n, dtype=bool)
    )
    sysinfo = (
        np.asarray(system_info, dtype=np.int64)
        if system_info is not None and len(system_info) == n
        else np.zeros(n, dtype=np.int64)
    )

    valid_idx: list[int] = []
    max_w = 0.0
    for i in range(n):
        if (int(sysinfo[i]) & SYSTEM_INFO_EXTENDED_RECORDING) != 0:
            continue
        if not (math.isfinite(t[i]) and math.isfinite(p[i]) and math.isfinite(q[i]) and math.isfinite(w[i])):
            continue
        if w[i] + 1.0 < max_w:
            continue
        if w[i] > max_w:
            max_w = float(w[i])
        valid_idx.append(i)

    if len(valid_idx) < 2:
        raise ValueError("insufficient valid samples for 22D reward feature extraction")

    idx = np.asarray(valid_idx, dtype=np.int64)
    t_v = t[idx]
    p_v = np.clip(p[idx], 0.0, 20.0)
    pt_v = np.where(np.isfinite(pt[idx]), np.clip(pt[idx], 0.0, 20.0), p_v)
    q_v = np.clip(q[idx], 0.0, 20.0)
    valve_v = valve[idx]

    active_pos = np.flatnonzero(valve_v)
    end_pos = int(active_pos[-1]) + 1 if len(active_pos) >= 2 else len(idx)
    end_pos = max(2, min(end_pos, len(idx)))

    t_a = t_v[:end_pos]
    p_a = p_v[:end_pos]
    pt_a = pt_v[:end_pos]
    q_a = q_v[:end_pos]

    g_raw = np.clip(q_a / np.sqrt(np.maximum(p_a, 0.25)), 0.0, 4.0)
    dg_raw = np.zeros_like(g_raw)
    if len(g_raw) >= 2:
        dt = np.maximum(np.diff(t_a), 1e-3)
        dg_raw[1:] = np.clip(np.diff(g_raw) / dt, -4.0, 4.0)

    src_u = np.linspace(0.0, 1.0, len(p_a))
    dst_u = np.linspace(0.0, 1.0, _CURVE_RESAMPLE_STEPS)
    p_64 = np.interp(dst_u, src_u, p_a)
    pt_64 = np.interp(dst_u, src_u, pt_a)
    g_64 = np.interp(dst_u, src_u, g_raw)
    dg_64 = np.interp(dst_u, src_u, dg_raw)

    mean_g = float(np.mean(g_64))
    peak_g = float(np.max(g_64))
    early_g = float(np.mean(g_64[8:24]))
    mid_g = float(np.mean(g_64[24:44]))
    late_g = float(np.mean(g_64[44:60]))
    g_slope = late_g - early_g
    g_breakdown_ratio = float(np.clip(late_g / max(mid_g, 0.05), 0.0, 5.0))
    p95_dg = float(np.percentile(dg_64[8:], 95))
    preinfusion_frac = float(np.mean(p_64 < 3.0))
    p_track_err = float(np.mean(np.abs(p_64 - pt_64)))

    roast_clean = _require_finite(roast_level_code, "roast_level_code")
    roast_norm = (roast_clean - 3.0) / 2.0 if 1.0 <= roast_clean <= 5.0 else 0.0

    values = tuple(feat14.values) + (
        mean_g,
        peak_g,
        g_slope,
        g_breakdown_ratio,
        p95_dg,
        preinfusion_frac,
        p_track_err,
        roast_norm,
    )
    return RewardShotFeatures(values=values)


@dataclass(frozen=True)
class RatedPreferenceShot:
    """Canonical shot observation carrying 22D physics features for preference reward modeling."""

    shot_id: str
    user_id: str
    bean_session_key: str
    timestamp: int
    features: RewardShotFeatures
    trust_weight: float = 0.25
    excluded: bool = False

    def __post_init__(self) -> None:
        if not self.shot_id.strip():
            raise ValueError("shot_id must be non-empty")
        if not self.user_id.strip():
            raise ValueError("user_id must be non-empty")
        if not self.bean_session_key.strip():
            raise ValueError("bean_session_key must be non-empty")
        if int(self.timestamp) < 0:
            raise ValueError("timestamp must be >= 0")
        tw = _require_finite(self.trust_weight, "trust_weight")
        if not (0.0 < tw <= 1.0):
            raise ValueError("trust_weight must be in (0.0, 1.0]")
        object.__setattr__(self, "timestamp", int(self.timestamp))
        object.__setattr__(self, "trust_weight", tw)


@dataclass(frozen=True)
class BeanPreferencePair:
    """Validated same-user, same-bean-session preference comparison between two shots."""

    pair_id: str
    user_id: str
    bean_session_key: str
    new_shot_id: str
    anchor_shot_id: str
    label: int  # 1 = new preferred over anchor, -1 = anchor preferred over new, 0 = tie/indifferent
    z_margin: float
    timestamp: int
    trust_weight: float = 0.25
    grind_observed: bool = False
    grind_changed: bool = False
    delta_u_grind: float = 0.0
    delta_dose_g: float = 0.0

    def __post_init__(self) -> None:
        if not self.pair_id.strip():
            raise ValueError("pair_id must be non-empty")
        if not self.user_id.strip() or not self.bean_session_key.strip():
            raise ValueError("user_id and bean_session_key must be non-empty")
        if not self.new_shot_id.strip() or not self.anchor_shot_id.strip():
            raise ValueError("new_shot_id and anchor_shot_id must be non-empty")
        if self.new_shot_id == self.anchor_shot_id:
            raise ValueError("preference pair cannot compare a shot against itself")
        if int(self.label) not in {-1, 0, 1}:
            raise ValueError("label must be in {-1, 0, 1}")
        z = _require_finite(self.z_margin, "z_margin")
        if z < 0.0:
            raise ValueError("z_margin must be >= 0")
        if int(self.timestamp) < 0:
            raise ValueError("timestamp must be >= 0")
        tw = _require_finite(self.trust_weight, "trust_weight")
        if not (0.0 < tw <= 1.0):
            raise ValueError("trust_weight must be in (0.0, 1.0]")
        du = _require_finite(self.delta_u_grind, "delta_u_grind")
        dd = _require_finite(self.delta_dose_g, "delta_dose_g")
        object.__setattr__(self, "label", int(self.label))
        object.__setattr__(self, "z_margin", z)
        object.__setattr__(self, "timestamp", int(self.timestamp))
        object.__setattr__(self, "trust_weight", tw)
        object.__setattr__(self, "grind_observed", bool(self.grind_observed))
        object.__setattr__(self, "grind_changed", bool(self.grind_changed))
        object.__setattr__(self, "delta_u_grind", du)
        object.__setattr__(self, "delta_dose_g", dd)


@dataclass(frozen=True)
class HistoricalPreferenceObservation:
    """One verified past decisive preference (winner preferred over loser) on a bean."""

    winner_features: RewardShotFeatures
    loser_features: RewardShotFeatures
    confidence: float = 1.0

    def __post_init__(self) -> None:
        conf = _require_finite(self.confidence, "confidence")
        if conf <= 0.0 or conf > 5.0:
            raise ValueError("confidence must be in (0, 5]")
        object.__setattr__(self, "confidence", conf)


@dataclass(frozen=True)
class BeanPreferenceHistory:
    """Causal prior preference history H_bean used to condition H3 reward scoring."""

    comparisons: tuple[HistoricalPreferenceObservation, ...] = ()
    prior_shot_features: tuple[RewardShotFeatures, ...] = ()

    @classmethod
    def empty(cls) -> "BeanPreferenceHistory":
        return cls()

    @property
    def pair_count(self) -> int:
        return len(self.comparisons)

    def prior_feature_mean(self) -> np.ndarray | None:
        if self.prior_shot_features:
            arr = np.stack([f.as_array() for f in self.prior_shot_features], axis=0)
            return np.mean(arr, axis=0).astype(np.float32)
        if self.comparisons:
            pts: list[np.ndarray] = []
            for obs in self.comparisons:
                pts.append(obs.winner_features.as_array())
                pts.append(obs.loser_features.as_array())
            return np.mean(np.stack(pts, axis=0), axis=0).astype(np.float32)
        return None


@dataclass(frozen=True)
class PreferenceRewardEvalMetrics:
    """Out-of-fold strictly-disjoint unseen-user evaluation report for H3."""

    total_queries: int
    unseen_user_count: int
    overall_accuracy: float
    z12_accuracy: float | None
    z20_accuracy: float | None
    high_contrast_accuracy: float | None
    calibrated_nll: float
    temperature: float
    hist0_count: int = 0
    hist0_accuracy: float | None = None
    hist1_count: int = 0
    hist1_accuracy: float | None = None
    hist3_count: int = 0
    hist3_accuracy: float | None = None
    hist5_count: int = 0
    hist5_accuracy: float | None = None
    hist5_z20_accuracy: float | None = None
    hist5_nll: float | None = None
    same_profile_count: int = 0
    same_profile_accuracy: float | None = None
    cross_profile_count: int = 0
    cross_profile_accuracy: float | None = None
    cross_profile_z20_accuracy: float | None = None
    cross_profile_nll: float | None = None
    cross_profile_hist3_count: int = 0
    cross_profile_hist3_accuracy: float | None = None
    cross_profile_hist3_z20_accuracy: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "unseen_user_count": self.unseen_user_count,
            "overall_accuracy": self.overall_accuracy,
            "z12_accuracy": self.z12_accuracy,
            "z20_accuracy": self.z20_accuracy,
            "high_contrast_accuracy": self.high_contrast_accuracy,
            "calibrated_nll": self.calibrated_nll,
            "temperature": self.temperature,
            "hist0_count": self.hist0_count,
            "hist0_accuracy": self.hist0_accuracy,
            "hist1_count": self.hist1_count,
            "hist1_accuracy": self.hist1_accuracy,
            "hist3_count": self.hist3_count,
            "hist3_accuracy": self.hist3_accuracy,
            "hist5_count": self.hist5_count,
            "hist5_accuracy": self.hist5_accuracy,
            "hist5_z20_accuracy": self.hist5_z20_accuracy,
            "hist5_nll": self.hist5_nll,
            "same_profile_count": self.same_profile_count,
            "same_profile_accuracy": self.same_profile_accuracy,
            "cross_profile_count": self.cross_profile_count,
            "cross_profile_accuracy": self.cross_profile_accuracy,
            "cross_profile_z20_accuracy": self.cross_profile_z20_accuracy,
            "cross_profile_nll": self.cross_profile_nll,
            "cross_profile_hist3_count": self.cross_profile_hist3_count,
            "cross_profile_hist3_accuracy": self.cross_profile_hist3_accuracy,
            "cross_profile_hist3_z20_accuracy": self.cross_profile_hist3_z20_accuracy,
        }


def compute_robust_feature_stats(raw_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free per-dimension median and IQR/std scale on training data."""
    arr = np.asarray(raw_features, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != REWARD_FEATURE_DIM:
        raise ValueError(f"expected (N, {REWARD_FEATURE_DIM}) feature matrix")
    if not np.all(np.isfinite(arr)):
        raise ValueError("raw_features must be finite")
    med = np.median(arr, axis=0)
    q75 = np.percentile(arr, 75, axis=0)
    q25 = np.percentile(arr, 25, axis=0)
    iqr_scale = (q75 - q25) / 1.349
    std_scale = np.std(arr, axis=0)
    scale = np.where(iqr_scale > 1e-4, iqr_scale, np.where(std_scale > 1e-4, std_scale, 1.0))
    return med.astype(np.float32), scale.astype(np.float32)


def standardize_reward_features(
    raw_features: np.ndarray,
    median: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    arr = np.asarray(raw_features, dtype=np.float32)
    med = np.asarray(median, dtype=np.float32)
    sc = np.asarray(scale, dtype=np.float32)
    z = (arr - med) / np.maximum(sc, np.float32(1e-4))
    return np.clip(z, -REWARD_STANDARDIZED_CLIP, REWARD_STANDARDIZED_CLIP).astype(np.float32)


def _silu_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return x_clip / (1.0 + np.exp(-x_clip))


def _layer_norm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


@dataclass(frozen=True)
class PreferenceRewardArtifact:
    """Pickle-free, zero-trust H3 History-Conditioned Neural-Kernel Preference GP artifact.

    Pure domain representation capable of deterministic, zero-PyTorch CPU scoring `R_psi(tau | H_bean)`
    as well as reconstruction into a differentiable PyTorch module for Step 3 RL training.
    """

    feature_median: tuple[float, ...]
    feature_scale: tuple[float, ...]
    g_lin: tuple[float, ...]
    g_quad: tuple[float, ...]
    g_rel_quad: tuple[float, ...]
    phi_fc1_weight: tuple[tuple[float, ...], ...]  # (H, 2*D)
    phi_fc1_bias: tuple[float, ...]                # (H,)
    phi_ln_weight: tuple[float, ...]               # (H,)
    phi_ln_bias: tuple[float, ...]                 # (H,)
    phi_fc2_weight: tuple[tuple[float, ...], ...]  # (E, H)
    phi_fc2_bias: tuple[float, ...]                # (E,)
    log_lengthscale: float
    kernel_weight: float
    temperature: float
    max_history_pairs: int = 10
    training_shot_count: int = 0
    training_pair_count: int = 0
    training_user_count: int = 0
    use_local_override: bool = False
    prior_strength: float = 2.0
    local_prior_decay: float = 0.0
    g_int_fc1_weight: tuple[tuple[float, ...], ...] | None = None  # (H_int, D)
    g_int_fc1_bias: tuple[float, ...] | None = None                # (H_int,)
    g_int_ln_weight: tuple[float, ...] | None = None               # (H_int,)
    g_int_ln_bias: tuple[float, ...] | None = None                 # (H_int,)
    g_int_fc2_weight: tuple[float, ...] | None = None              # (H_int,)
    g_int_fc2_bias: float | None = None
    format: str = PREFERENCE_REWARD_FORMAT

    def __post_init__(self) -> None:
        if self.format != PREFERENCE_REWARD_FORMAT:
            raise ValueError(f"unsupported preference reward artifact format: {self.format!r}")
        for name in ("feature_median", "feature_scale", "g_lin", "g_quad", "g_rel_quad"):
            vec = tuple(_require_finite(v, f"{name}[{i}]") for i, v in enumerate(getattr(self, name)))
            if len(vec) != REWARD_FEATURE_DIM:
                raise ValueError(f"{name} must have length {REWARD_FEATURE_DIM}")
            object.__setattr__(self, name, vec)
        if any(s <= 0.0 for s in self.feature_scale):
            raise ValueError("feature_scale entries must be strictly positive")

        w1 = np.asarray(self.phi_fc1_weight, dtype=np.float64)
        b1 = np.asarray(self.phi_fc1_bias, dtype=np.float64)
        ln_w = np.asarray(self.phi_ln_weight, dtype=np.float64)
        ln_b = np.asarray(self.phi_ln_bias, dtype=np.float64)
        w2 = np.asarray(self.phi_fc2_weight, dtype=np.float64)
        b2 = np.asarray(self.phi_fc2_bias, dtype=np.float64)

        if w1.ndim != 2 or w1.shape[1] != 2 * REWARD_FEATURE_DIM or w1.shape[0] < 4:
            raise ValueError(f"phi_fc1_weight must have shape (H>=4, {2 * REWARD_FEATURE_DIM})")
        h = w1.shape[0]
        if b1.shape != (h,) or ln_w.shape != (h,) or ln_b.shape != (h,):
            raise ValueError("phi layer-1 bias / LayerNorm shapes do not match hidden_dim")
        if w2.ndim != 2 or w2.shape[1] != h or w2.shape[0] < 4:
            raise ValueError("phi_fc2_weight must have shape (E>=4, H)")
        e = w2.shape[0]
        if b2.shape != (e,):
            raise ValueError("phi_fc2_bias shape does not match emb_dim")
        for arr_name, arr in (("w1", w1), ("b1", b1), ("ln_w", ln_w), ("ln_b", ln_b), ("w2", w2), ("b2", b2)):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"non-finite values in {arr_name}")

        ls = _require_finite(self.log_lengthscale, "log_lengthscale")
        kw = _require_finite(self.kernel_weight, "kernel_weight")
        temp = _require_finite(self.temperature, "temperature")
        if not (0.05 <= temp <= 20.0):
            raise ValueError("temperature must be in [0.05, 20.0]")
        if int(self.max_history_pairs) < 1 or int(self.max_history_pairs) > 100:
            raise ValueError("max_history_pairs must be in [1, 100]")
        ps = _require_finite(self.prior_strength, "prior_strength")
        if ps < 0.05 or ps > 100.0:
            raise ValueError("prior_strength must be in [0.05, 100.0]")
        lpd = _require_finite(self.local_prior_decay, "local_prior_decay")
        if not (0.0 <= lpd <= 1.0):
            raise ValueError("local_prior_decay must be in [0.0, 1.0]")

        object.__setattr__(self, "phi_fc1_weight", tuple(tuple(float(x) for x in row) for row in w1))
        object.__setattr__(self, "phi_fc1_bias", tuple(float(x) for x in b1))
        object.__setattr__(self, "phi_ln_weight", tuple(float(x) for x in ln_w))
        object.__setattr__(self, "phi_ln_bias", tuple(float(x) for x in ln_b))
        object.__setattr__(self, "phi_fc2_weight", tuple(tuple(float(x) for x in row) for row in w2))
        object.__setattr__(self, "phi_fc2_bias", tuple(float(x) for x in b2))
        object.__setattr__(self, "log_lengthscale", ls)
        object.__setattr__(self, "kernel_weight", kw)
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "max_history_pairs", int(self.max_history_pairs))
        object.__setattr__(self, "use_local_override", bool(self.use_local_override))
        object.__setattr__(self, "prior_strength", ps)
        object.__setattr__(self, "local_prior_decay", lpd)

        int_fields = (
            self.g_int_fc1_weight,
            self.g_int_fc1_bias,
            self.g_int_ln_weight,
            self.g_int_ln_bias,
            self.g_int_fc2_weight,
            self.g_int_fc2_bias,
        )
        present_int = sum(v is not None for v in int_fields)
        if present_int not in (0, len(int_fields)):
            raise ValueError("g_int interaction prior parameters must be either all provided or all None")
        if present_int == len(int_fields):
            iw1 = np.asarray(self.g_int_fc1_weight, dtype=np.float64)
            ib1 = np.asarray(self.g_int_fc1_bias, dtype=np.float64)
            iln_w = np.asarray(self.g_int_ln_weight, dtype=np.float64)
            iln_b = np.asarray(self.g_int_ln_bias, dtype=np.float64)
            iw2 = np.asarray(self.g_int_fc2_weight, dtype=np.float64)
            ib2 = _require_finite(float(self.g_int_fc2_bias), "g_int_fc2_bias")  # type: ignore[arg-type]
            if iw1.ndim != 2 or iw1.shape[1] != REWARD_FEATURE_DIM or iw1.shape[0] < 4 or iw1.shape[0] > 256:
                raise ValueError(f"g_int_fc1_weight must have shape (4<=H_int<=256, {REWARD_FEATURE_DIM})")
            h_int = iw1.shape[0]
            if ib1.shape != (h_int,) or iln_w.shape != (h_int,) or iln_b.shape != (h_int,) or iw2.shape != (h_int,):
                raise ValueError("g_int layer shapes do not match interaction_hidden_dim")
            for arr_name, arr in (("g_int_w1", iw1), ("g_int_b1", ib1), ("g_int_ln_w", iln_w), ("g_int_ln_b", iln_b), ("g_int_w2", iw2)):
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"non-finite values in {arr_name}")
            object.__setattr__(self, "g_int_fc1_weight", tuple(tuple(float(x) for x in row) for row in iw1))
            object.__setattr__(self, "g_int_fc1_bias", tuple(float(v) for v in ib1))
            object.__setattr__(self, "g_int_ln_weight", tuple(float(v) for v in iln_w))
            object.__setattr__(self, "g_int_ln_bias", tuple(float(v) for v in iln_b))
            object.__setattr__(self, "g_int_fc2_weight", tuple(float(v) for v in iw2))
            object.__setattr__(self, "g_int_fc2_bias", ib2)

    @property
    def hidden_dim(self) -> int:
        return len(self.phi_fc1_bias)

    @property
    def emb_dim(self) -> int:
        return len(self.phi_fc2_bias)

    @property
    def has_interaction_prior(self) -> bool:
        return self.g_int_fc1_weight is not None

    @property
    def interaction_hidden_dim(self) -> int:
        return len(self.g_int_fc1_bias) if self.g_int_fc1_bias is not None else 0

    def _interaction_prior_np(self, x_std: np.ndarray) -> float:
        if not self.has_interaction_prior:
            return 0.0
        w1 = np.asarray(self.g_int_fc1_weight, dtype=np.float64)
        b1 = np.asarray(self.g_int_fc1_bias, dtype=np.float64)
        ln_w = np.asarray(self.g_int_ln_weight, dtype=np.float64)
        ln_b = np.asarray(self.g_int_ln_bias, dtype=np.float64)
        w2 = np.asarray(self.g_int_fc2_weight, dtype=np.float64)
        b2 = float(self.g_int_fc2_bias or 0.0)
        h = _silu_np(_layer_norm_np(x_std[None, :] @ w1.T + b1, ln_w, ln_b))[0]
        return float(np.dot(h, w2) + b2)

    def _encode_np(self, x_std: np.ndarray, rel_std: np.ndarray) -> np.ndarray:
        inp = np.concatenate([x_std, rel_std], axis=-1).astype(np.float64)
        w1 = np.asarray(self.phi_fc1_weight, dtype=np.float64)
        b1 = np.asarray(self.phi_fc1_bias, dtype=np.float64)
        ln_w = np.asarray(self.phi_ln_weight, dtype=np.float64)
        ln_b = np.asarray(self.phi_ln_bias, dtype=np.float64)
        w2 = np.asarray(self.phi_fc2_weight, dtype=np.float64)
        b2 = np.asarray(self.phi_fc2_bias, dtype=np.float64)
        h = _silu_np(_layer_norm_np(inp @ w1.T + b1, ln_w, ln_b))
        return h @ w2.T + b2

    def score_raw(
        self,
        features: RewardShotFeatures | np.ndarray,
        history: BeanPreferenceHistory | None = None,
    ) -> float:
        """Compute unscaled history-conditioned taste utility R_psi(tau | H_bean)."""
        raw_x = features.as_array() if isinstance(features, RewardShotFeatures) else np.asarray(features, dtype=np.float32)
        if raw_x.shape != (REWARD_FEATURE_DIM,) or not np.all(np.isfinite(raw_x)):
            raise ValueError(f"features must be a finite 1D vector of length {REWARD_FEATURE_DIM}")

        med = np.asarray(self.feature_median, dtype=np.float32)
        sc = np.asarray(self.feature_scale, dtype=np.float32)
        x_s = standardize_reward_features(raw_x, med, sc).astype(np.float64)

        hist = history if history is not None else BeanPreferenceHistory.empty()
        recent = hist.comparisons[-self.max_history_pairs :]
        raw_mean = hist.prior_feature_mean()
        if raw_mean is not None:
            # Compute mean in standardized feature space matching training pipeline.
            if hist.prior_shot_features:
                pts = np.stack([f.as_array() for f in hist.prior_shot_features], axis=0)
            else:
                pts = np.stack(
                    [p for obs in hist.comparisons for p in (obs.winner_features.as_array(), obs.loser_features.as_array())],
                    axis=0,
                )
            x_mean_s = np.mean(standardize_reward_features(pts, med, sc).astype(np.float64), axis=0)
            rel_s = x_s - x_mean_s
        else:
            x_mean_s = np.zeros(REWARD_FEATURE_DIM, dtype=np.float64)
            rel_s = np.zeros(REWARD_FEATURE_DIM, dtype=np.float64)

        g_lin = np.asarray(self.g_lin, dtype=np.float64)
        g_quad = np.asarray(self.g_quad, dtype=np.float64)
        g_rel_quad = np.asarray(self.g_rel_quad, dtype=np.float64)
        g_val = float(
            np.sum(x_s * g_lin)
            + np.sum((x_s * x_s) * g_quad)
            + np.sum((rel_s * rel_s) * g_rel_quad)
            + self._interaction_prior_np(x_s)
        )

        if not recent:
            return g_val

        q_emb = self._encode_np(x_s[None, :], rel_s[None, :])[0]
        w_raw = np.stack([obs.winner_features.as_array() for obs in recent], axis=0)
        l_raw = np.stack([obs.loser_features.as_array() for obs in recent], axis=0)
        conf = np.asarray([obs.confidence for obs in recent], dtype=np.float64)

        w_s = standardize_reward_features(w_raw, med, sc).astype(np.float64)
        l_s = standardize_reward_features(l_raw, med, sc).astype(np.float64)
        w_emb = self._encode_np(w_s, w_s - x_mean_s[None, :])
        l_emb = self._encode_np(l_s, l_s - x_mean_s[None, :])

        ls2 = math.exp(2.0 * min(max(self.log_lengthscale, -1.5), 2.5))
        d2_w = np.mean((q_emb[None, :] - w_emb) ** 2, axis=-1) / ls2
        d2_l = np.mean((q_emb[None, :] - l_emb) ** 2, axis=-1) / ls2
        k_w = np.exp(-d2_w)
        k_l = np.exp(-d2_l)
        if self.use_local_override:
            s_loc = float(np.sum((k_w + k_l) * conf))
            d_loc = float(np.sum((k_w - k_l) * conf))
            denom = s_loc + self.prior_strength
            alpha_loc = s_loc / denom
            vote = d_loc / denom
            return (1.0 - self.local_prior_decay * alpha_loc) * g_val + self.kernel_weight * vote
        vote = float(np.sum((k_w - k_l) * conf) / (len(recent) + 2.0))
        return g_val + self.kernel_weight * vote

    def score(
        self,
        features: RewardShotFeatures | np.ndarray,
        history: BeanPreferenceHistory | None = None,
    ) -> float:
        """Return temperature-calibrated taste reward R_psi(tau | H_bean) / temperature."""
        return self.score_raw(features, history) / self.temperature

    def compare_probability(
        self,
        features_a: RewardShotFeatures | np.ndarray,
        features_b: RewardShotFeatures | np.ndarray,
        history: BeanPreferenceHistory | None = None,
    ) -> float:
        """Strictly antisymmetric calibrated win probability P(A > B | H_bean)."""
        ra = self.score(features_a, history)
        rb = self.score(features_b, history)
        logit = max(-20.0, min(20.0, ra - rb))
        return 1.0 / (1.0 + math.exp(-logit))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "format": self.format,
            "feature_names": list(REWARD_FEATURE_NAMES),
            "feature_median": list(self.feature_median),
            "feature_scale": list(self.feature_scale),
            "g_lin": list(self.g_lin),
            "g_quad": list(self.g_quad),
            "g_rel_quad": list(self.g_rel_quad),
            "phi_fc1_weight": [list(row) for row in self.phi_fc1_weight],
            "phi_fc1_bias": list(self.phi_fc1_bias),
            "phi_ln_weight": list(self.phi_ln_weight),
            "phi_ln_bias": list(self.phi_ln_bias),
            "phi_fc2_weight": [list(row) for row in self.phi_fc2_weight],
            "phi_fc2_bias": list(self.phi_fc2_bias),
            "log_lengthscale": self.log_lengthscale,
            "kernel_weight": self.kernel_weight,
            "temperature": self.temperature,
            "max_history_pairs": self.max_history_pairs,
            "training_shot_count": self.training_shot_count,
            "training_pair_count": self.training_pair_count,
            "training_user_count": self.training_user_count,
            "use_local_override": self.use_local_override,
            "prior_strength": self.prior_strength,
            "local_prior_decay": self.local_prior_decay,
        }
        if self.has_interaction_prior:
            assert (
                self.g_int_fc1_weight is not None
                and self.g_int_fc1_bias is not None
                and self.g_int_ln_weight is not None
                and self.g_int_ln_bias is not None
                and self.g_int_fc2_weight is not None
                and self.g_int_fc2_bias is not None
            )
            out["g_int_fc1_weight"] = [list(row) for row in self.g_int_fc1_weight]
            out["g_int_fc1_bias"] = list(self.g_int_fc1_bias)
            out["g_int_ln_weight"] = list(self.g_int_ln_weight)
            out["g_int_ln_bias"] = list(self.g_int_ln_bias)
            out["g_int_fc2_weight"] = list(self.g_int_fc2_weight)
            out["g_int_fc2_bias"] = float(self.g_int_fc2_bias)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PreferenceRewardArtifact":
        if not isinstance(data, Mapping):
            raise ValueError("preference reward artifact must be a mapping")
        if data.get("format") != PREFERENCE_REWARD_FORMAT:
            raise ValueError(f"unsupported preference reward artifact format: {data.get('format')!r}")
        names = data.get("feature_names")
        if names is not None and tuple(names) != REWARD_FEATURE_NAMES:
            raise ValueError("preference reward artifact feature_names mismatch")
        try:
            has_int = any(
                k in data and data[k] is not None
                for k in (
                    "g_int_fc1_weight",
                    "g_int_fc1_bias",
                    "g_int_ln_weight",
                    "g_int_ln_bias",
                    "g_int_fc2_weight",
                    "g_int_fc2_bias",
                )
            )
            return cls(
                feature_median=tuple(float(v) for v in data["feature_median"]),
                feature_scale=tuple(float(v) for v in data["feature_scale"]),
                g_lin=tuple(float(v) for v in data["g_lin"]),
                g_quad=tuple(float(v) for v in data["g_quad"]),
                g_rel_quad=tuple(float(v) for v in data["g_rel_quad"]),
                phi_fc1_weight=tuple(tuple(float(x) for x in row) for row in data["phi_fc1_weight"]),
                phi_fc1_bias=tuple(float(v) for v in data["phi_fc1_bias"]),
                phi_ln_weight=tuple(float(v) for v in data["phi_ln_weight"]),
                phi_ln_bias=tuple(float(v) for v in data["phi_ln_bias"]),
                phi_fc2_weight=tuple(tuple(float(x) for x in row) for row in data["phi_fc2_weight"]),
                phi_fc2_bias=tuple(float(v) for v in data["phi_fc2_bias"]),
                log_lengthscale=float(data["log_lengthscale"]),
                kernel_weight=float(data["kernel_weight"]),
                temperature=float(data["temperature"]),
                max_history_pairs=int(data.get("max_history_pairs", 10)),
                training_shot_count=int(data.get("training_shot_count", 0)),
                training_pair_count=int(data.get("training_pair_count", 0)),
                training_user_count=int(data.get("training_user_count", 0)),
                use_local_override=bool(data.get("use_local_override", False)),
                prior_strength=float(data.get("prior_strength", 2.0)),
                local_prior_decay=float(data.get("local_prior_decay", 0.0)),
                g_int_fc1_weight=(
                    tuple(tuple(float(x) for x in row) for row in data["g_int_fc1_weight"]) if has_int else None
                ),
                g_int_fc1_bias=(tuple(float(v) for v in data["g_int_fc1_bias"]) if has_int else None),
                g_int_ln_weight=(tuple(float(v) for v in data["g_int_ln_weight"]) if has_int else None),
                g_int_ln_bias=(tuple(float(v) for v in data["g_int_ln_bias"]) if has_int else None),
                g_int_fc2_weight=(tuple(float(v) for v in data["g_int_fc2_weight"]) if has_int else None),
                g_int_fc2_bias=(float(data["g_int_fc2_bias"]) if has_int else None),
                format=str(data["format"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid preference reward artifact payload: {exc}") from exc
