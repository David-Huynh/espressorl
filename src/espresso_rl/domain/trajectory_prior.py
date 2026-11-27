from __future__ import annotations

import hashlib
import math
import struct
import zlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.domain.ed25519 import (
    ED25519_SIGNATURE_BYTES,
    sign as ed25519_sign,
    verify as ed25519_verify,
)
from espresso_rl.domain.taste_goal import TasteGoal

ETP1_MAGIC = 0x31505445  # "ETP1" little-endian
ETP1_VERSION = 1
ETP1_HEADER_SIZE = 16
ETP1_MAX_BYTES = 4096
ETP1_MAX_GOAL_BUCKETS = 8
ETP1_FLAG_SIGNED = 0x0001
ETP1_SIGNATURE_SIZE = ED25519_SIGNATURE_BYTES  # 64 bytes trailing Ed25519 signature when ETP1_FLAG_SIGNED is set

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
TRAJECTORY_FEATURE_DIM = len(TRAJECTORY_FEATURE_NAMES)

MAX_PRIOR_SCALE = 0.60
MAX_ABS_LINEAR_WEIGHT = 5.0
MAX_ABS_QUAD_WEIGHT = 2.0
STANDARDIZED_FEATURE_CLIP = 4.0
DEFAULT_LOCAL_DECAY_COMPARISONS = 4.0

SYSTEM_INFO_EXTENDED_RECORDING = 1 << 4


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def taste_goal_bucket_hash(goal: TasteGoal | None) -> int:
    """Deterministic 64-bit FNV-1a hash matching C++ firmware TasteGoal bucket lookup.

    Balanced goals always map to 0 so the default fallback bucket is unambiguous.
    """
    if goal is None or goal.mode.value == "balanced":
        return 0
    fp = goal.fingerprint.encode("utf-8")
    h = 14695981039346656037
    for b in fp:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h if h != 0 else 1


def fnv1a_64_str(text: str) -> int:
    h = 14695981039346656037
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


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


def extract_trajectory_features_from_shot_payload(payload: Mapping[str, Any]) -> TrajectoryFeatures | None:
    """Extract canonical 14D features from a community_validated_shots JSON payload."""
    dose = payload.get("dose_in_g") or payload.get("dose_target_g")
    if dose is None:
        return None
    try:
        dose_f = float(dose)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(dose_f) or dose_f <= 0.1 or dose_f > 100.0:
        return None

    bev_out = payload.get("beverage_out_g")
    shot_time = payload.get("shot_time_s")
    bev_out_f = float(bev_out) if bev_out is not None and math.isfinite(float(bev_out)) else None
    shot_time_f = float(shot_time) if shot_time is not None and math.isfinite(float(shot_time)) else None

    seq = payload.get("fixed_cadence_sequence") or payload.get("fixed_cadence_sequence_json")
    if isinstance(seq, Mapping) and isinstance(seq.get("samples"), list) and len(seq["samples"]) >= 2:
        samples = seq["samples"]
        elapsed_s: list[float] = []
        pressure_bar: list[float] = []
        bev_flow_gs: list[float] = []
        weight_g: list[float] = []
        temp_c: list[float] = []
        valve_open: list[bool] = []
        sys_info: list[int] = []
        for s in samples:
            if not isinstance(s, Mapping):
                continue
            t_ms = s.get("elapsed_ms", s.get("t"))
            p_val = s.get("pressure_bar", s.get("cp", 0.0))
            q_val = s.get("beverage_flow_g_s", s.get("vf", s.get("fl", 0.0)))
            w_val = s.get("weight_g", s.get("v", 0.0))
            temp_val = s.get("temperature_c", s.get("ct", 93.0))
            v_open = s.get("valve_open", True)
            si = s.get("system_info", 0)
            if isinstance(si, Mapping):
                si = int(si.get("raw", 0))
            if t_ms is None:
                continue
            elapsed_s.append(float(t_ms) / 1000.0)
            pressure_bar.append(float(p_val))
            bev_flow_gs.append(float(q_val))
            weight_g.append(float(w_val))
            temp_c.append(float(temp_val))
            valve_open.append(bool(v_open))
            sys_info.append(int(si))
        if len(elapsed_s) >= 2:
            try:
                return extract_trajectory_features(
                    elapsed_s=elapsed_s,
                    pressure_bar=pressure_bar,
                    beverage_flow_gs=bev_flow_gs,
                    weight_g=weight_g,
                    temperature_c=temp_c,
                    valve_open=valve_open,
                    system_info=sys_info,
                    dose_g=dose_f,
                    beverage_out_g=bev_out_f,
                    shot_time_s=shot_time_f,
                )
            except ValueError:
                return None

    # Fallback: canonical 5-channel resampled profile matrix [pressure, target_p, flow, target_f, weight].
    prof = payload.get("profile")
    if isinstance(prof, list) and len(prof) >= 5 and isinstance(prof[0], list) and len(prof[0]) >= 2:
        n = len(prof[0])
        dur = shot_time_f if shot_time_f is not None and shot_time_f > 1.0 else 30.0
        elapsed_arr = np.linspace(0.0, dur, n, dtype=np.float64)
        p_arr = np.asarray(prof[0], dtype=np.float64)
        q_raw = payload.get("beverage_flow_profile")
        q_arr = np.asarray(q_raw, dtype=np.float64) if isinstance(q_raw, list) and len(q_raw) == n else np.asarray(prof[2], dtype=np.float64)
        w_arr = np.asarray(prof[4], dtype=np.float64)
        temp_raw = payload.get("temperature_profile")
        temp_arr = np.asarray(temp_raw, dtype=np.float64) if isinstance(temp_raw, list) and len(temp_raw) == n else None
        try:
            return extract_trajectory_features(
                elapsed_s=elapsed_arr,
                pressure_bar=p_arr,
                beverage_flow_gs=q_arr,
                weight_g=w_arr,
                temperature_c=temp_arr,
                dose_g=dose_f,
                beverage_out_g=bev_out_f,
                shot_time_s=shot_time_f,
            )
        except ValueError:
            return None
    return None


@dataclass(frozen=True)
class CommunityTrajectoryShot:
    shot_id: str
    install_id: str
    profile_id: str
    taste_goal: TasteGoal
    features: TrajectoryFeatures
    trust_weight: float
    excluded: bool = False


@dataclass(frozen=True)
class CommunityPreferencePair:
    comparison_id: str
    install_id: str
    new_shot_id: str
    anchor_shot_id: str
    label: str  # "new_better" | "anchor_better" | "tie"
    taste_goal: TasteGoal
    trust_weight: float


@dataclass(frozen=True)
class GoalPriorBucket:
    """Compact diagonal-quadratic + linear trajectory taste utility weights for one TasteGoal."""

    goal_hash: int  # 0 for Balanced; FNV-1a 64-bit of TasteGoal.fingerprint for Custom
    goal_summary: str
    linear_weights: tuple[float, ...]
    quad_weights: tuple[float, ...]
    prior_scale: float
    confidence: float
    comparison_count: int
    install_count: int

    def __post_init__(self) -> None:
        if len(self.linear_weights) != TRAJECTORY_FEATURE_DIM:
            raise ValueError("linear_weights length mismatch")
        if len(self.quad_weights) != TRAJECTORY_FEATURE_DIM:
            raise ValueError("quad_weights length mismatch")
        for i, w in enumerate(self.linear_weights):
            v = _require_finite(w, f"linear_weights[{i}]")
            if abs(v) > MAX_ABS_LINEAR_WEIGHT + 1e-6:
                raise ValueError(f"linear_weights[{i}] exceeds safety bound")
        for i, q in enumerate(self.quad_weights):
            v = _require_finite(q, f"quad_weights[{i}]")
            if abs(v) > MAX_ABS_QUAD_WEIGHT + 1e-6:
                raise ValueError(f"quad_weights[{i}] exceeds safety bound")
        ps = _require_finite(self.prior_scale, "prior_scale")
        if ps < 0.0 or ps > MAX_PRIOR_SCALE + 1e-6:
            raise ValueError("prior_scale must be within [0, 0.60]")
        conf = _require_finite(self.confidence, "confidence")
        if conf < 0.0 or conf > 1.0 + 1e-6:
            raise ValueError("confidence must be within [0, 1]")


@dataclass(frozen=True)
class PriorCrossValidationReport:
    approved: bool
    rejection_reasons: tuple[str, ...]
    total_comparisons: int
    distinct_installs: int
    distinct_profiles: int
    mean_cv_log_loss: float
    null_log_loss: float
    skill_gain_nats: float
    pairwise_accuracy: float
    cross_profile_accuracy: float | None = None
    flagged_outlier_installs: int = 0
    downweighted_installs: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "rejection_reasons": list(self.rejection_reasons),
            "total_comparisons": self.total_comparisons,
            "distinct_installs": self.distinct_installs,
            "distinct_profiles": self.distinct_profiles,
            "mean_cv_log_loss": round(self.mean_cv_log_loss, 6),
            "null_log_loss": round(self.null_log_loss, 6),
            "skill_gain_nats": round(self.skill_gain_nats, 6),
            "pairwise_accuracy": round(self.pairwise_accuracy, 6),
            "cross_profile_accuracy": (
                None if self.cross_profile_accuracy is None else round(self.cross_profile_accuracy, 6)
            ),
            "flagged_outlier_installs": int(self.flagged_outlier_installs),
            "downweighted_install_count": len(self.downweighted_installs),
        }


@dataclass(frozen=True)
class TrajectoryTastePriorArtifact:
    """Versioned, portable community trajectory taste prior artifact (ETP1)."""

    created_at: int
    approved: bool
    decay_comparisons: float
    feature_mean: tuple[float, ...]
    feature_scale: tuple[float, ...]
    buckets: tuple[GoalPriorBucket, ...]
    validation_report: PriorCrossValidationReport | None = None

    def __post_init__(self) -> None:
        if len(self.feature_mean) != TRAJECTORY_FEATURE_DIM:
            raise ValueError("feature_mean length mismatch")
        if len(self.feature_scale) != TRAJECTORY_FEATURE_DIM:
            raise ValueError("feature_scale length mismatch")
        for i, m in enumerate(self.feature_mean):
            _require_finite(m, f"feature_mean[{i}]")
        for i, s in enumerate(self.feature_scale):
            sv = _require_finite(s, f"feature_scale[{i}]")
            if sv < 1e-4:
                raise ValueError(f"feature_scale[{i}] must be >= 1e-4")
        dc = _require_finite(self.decay_comparisons, "decay_comparisons")
        if dc < 0.5 or dc > 50.0:
            raise ValueError("decay_comparisons must be within [0.5, 50.0]")
        if len(self.buckets) > ETP1_MAX_GOAL_BUCKETS:
            raise ValueError(f"at most {ETP1_MAX_GOAL_BUCKETS} goal buckets allowed")

    def bucket_for_goal(self, goal_hash: int) -> GoalPriorBucket | None:
        fallback: GoalPriorBucket | None = None
        for b in self.buckets:
            if b.goal_hash == goal_hash:
                return b
            if b.goal_hash == 0:
                fallback = b
        return fallback

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "ETP1",
            "version": ETP1_VERSION,
            "created_at": self.created_at,
            "approved": self.approved,
            "decay_comparisons": self.decay_comparisons,
            "feature_names": list(TRAJECTORY_FEATURE_NAMES),
            "feature_mean": [float(v) for v in self.feature_mean],
            "feature_scale": [float(v) for v in self.feature_scale],
            "buckets": [
                {
                    "goal_hash": b.goal_hash,
                    "goal_summary": b.goal_summary,
                    "linear_weights": [float(v) for v in b.linear_weights],
                    "quad_weights": [float(v) for v in b.quad_weights],
                    "prior_scale": float(b.prior_scale),
                    "confidence": float(b.confidence),
                    "comparison_count": int(b.comparison_count),
                    "install_count": int(b.install_count),
                }
                for b in self.buckets
            ],
            "validation_report": None if self.validation_report is None else self.validation_report.to_dict(),
        }


def local_override_prior_weight(
    prior_scale: float,
    local_comparison_count: int,
    decay_comparisons: float = DEFAULT_LOCAL_DECAY_COMPARISONS,
) -> float:
    """Monotone decay ensuring local user comparisons always override community priors."""
    scale = float(np.clip(prior_scale, 0.0, MAX_PRIOR_SCALE))
    n_local = max(0, int(local_comparison_count))
    decay = max(0.5, float(decay_comparisons))
    return scale / (1.0 + float(n_local) / decay)


def evaluate_trajectory_prior(
    artifact: TrajectoryTastePriorArtifact,
    features: TrajectoryFeatures,
    *,
    goal_hash: int = 0,
    local_comparison_count: int = 0,
) -> float:
    """Evaluate scaled prior utility m_0(tau) matching C++ float32 evaluation."""
    if not artifact.approved or not artifact.buckets:
        return 0.0
    bucket = artifact.bucket_for_goal(goal_hash)
    if bucket is None or bucket.prior_scale <= 0.0:
        return 0.0

    # If falling back from a custom goal to Balanced (goal_hash == 0), dampen by 0.5x.
    fallback_factor = 0.5 if (goal_hash != 0 and bucket.goal_hash == 0) else 1.0
    weight = local_override_prior_weight(
        bucket.prior_scale * fallback_factor,
        local_comparison_count,
        artifact.decay_comparisons,
    )
    if weight <= 0.0:
        return 0.0

    raw_score = 0.0
    for i in range(TRAJECTORY_FEATURE_DIM):
        z = (features.values[i] - artifact.feature_mean[i]) / artifact.feature_scale[i]
        z = max(-STANDARDIZED_FEATURE_CLIP, min(STANDARDIZED_FEATURE_CLIP, z))
        raw_score += bucket.linear_weights[i] * z + bucket.quad_weights[i] * (z * z)

    # Smooth tanh squash prevents extreme OOD trajectories from overwhelming the GP kernel.
    return float(weight * math.tanh(raw_score))


def encode_etp1(
    artifact: TrajectoryTastePriorArtifact,
    *,
    signing_private_seed: bytes | None = None,
) -> bytes:
    """Encode TrajectoryTastePriorArtifact into deterministic little-endian ETP1 binary.

    When ``signing_private_seed`` (32-byte RFC 8032 Ed25519 seed) is supplied,
    sets ``ETP1_FLAG_SIGNED`` in the header flags field and appends a 64-byte
    Ed25519 signature computed over ``header + payload``.
    """
    payload = bytearray()
    payload.extend(struct.pack("<qBfB", int(artifact.created_at), 1 if artifact.approved else 0, float(artifact.decay_comparisons), len(artifact.buckets)))
    for v in artifact.feature_mean:
        payload.extend(struct.pack("<f", float(v)))
    for v in artifact.feature_scale:
        payload.extend(struct.pack("<f", float(v)))
    for b in artifact.buckets:
        payload.extend(struct.pack("<QffHH", int(b.goal_hash), float(b.prior_scale), float(b.confidence), int(min(b.comparison_count, 65535)), int(min(b.install_count, 65535))))
        for v in b.linear_weights:
            payload.extend(struct.pack("<f", float(v)))
        for v in b.quad_weights:
            payload.extend(struct.pack("<f", float(v)))

    flags = ETP1_FLAG_SIGNED if signing_private_seed is not None else 0
    total_size = ETP1_HEADER_SIZE + len(payload) + (ETP1_SIGNATURE_SIZE if flags & ETP1_FLAG_SIGNED else 0)
    if total_size > ETP1_MAX_BYTES:
        raise ValueError("encoded ETP1 payload exceeds maximum byte cap")

    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack("<IHHII", ETP1_MAGIC, ETP1_VERSION, flags, len(payload), checksum)
    body = bytes(header + payload)
    if signing_private_seed is not None:
        signature = ed25519_sign(signing_private_seed, body)
        return body + signature
    return body


def verify_etp1_signature(data: bytes, trusted_public_key: bytes) -> bool:
    """Verify the Ed25519 signature on a signed ETP1 binary artifact."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < ETP1_HEADER_SIZE + ETP1_SIGNATURE_SIZE:
        return False
    if len(data) > ETP1_MAX_BYTES:
        return False
    magic, version, flags, payload_len, _crc = struct.unpack_from("<IHHII", data, 0)
    if magic != ETP1_MAGIC or version != ETP1_VERSION or (flags & ETP1_FLAG_SIGNED) == 0:
        return False
    body_end = ETP1_HEADER_SIZE + payload_len
    if body_end + ETP1_SIGNATURE_SIZE != len(data):
        return False
    return ed25519_verify(trusted_public_key, bytes(data[:body_end]), bytes(data[body_end:]))


def decode_etp1(
    data: bytes,
    *,
    trusted_public_key: bytes | None = None,
    require_signature: bool = False,
) -> TrajectoryTastePriorArtifact:
    """Zero-trust decode of ETP1 binary with CRC32, optional Ed25519 signature, finiteness, and bounds checks."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < ETP1_HEADER_SIZE or len(data) > ETP1_MAX_BYTES:
        raise ValueError("ETP1 buffer size invalid")
    magic, version, flags, payload_len, expected_crc = struct.unpack_from("<IHHII", data, 0)
    if magic != ETP1_MAGIC or version != ETP1_VERSION:
        raise ValueError("ETP1 magic or version invalid")
    if flags & ~ETP1_FLAG_SIGNED:
        raise ValueError("ETP1 unknown header flags")

    is_signed = bool(flags & ETP1_FLAG_SIGNED)
    if require_signature and not is_signed:
        raise ValueError("ETP1 signature is required")
    body_end = ETP1_HEADER_SIZE + payload_len
    expected_total = body_end + (ETP1_SIGNATURE_SIZE if is_signed else 0)
    if expected_total != len(data):
        raise ValueError("ETP1 payload length mismatch")

    payload_bytes = data[ETP1_HEADER_SIZE:body_end]
    actual_crc = zlib.crc32(payload_bytes) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError("ETP1 CRC32 checksum mismatch")

    if is_signed and trusted_public_key is not None:
        if not ed25519_verify(trusted_public_key, bytes(data[:body_end]), bytes(data[body_end:])):
            raise ValueError("ETP1 Ed25519 signature verification failed")
    elif require_signature and trusted_public_key is None:
        raise ValueError("trusted_public_key is required when require_signature=True")

    pos = ETP1_HEADER_SIZE
    created_at, approved_byte, decay_comp, bucket_count = struct.unpack_from("<qBfB", data, pos)
    pos += struct.calcsize("<qBfB")
    if approved_byte not in (0, 1) or bucket_count > ETP1_MAX_GOAL_BUCKETS:
        raise ValueError("ETP1 header flags or bucket count invalid")

    mean = struct.unpack_from(f"<{TRAJECTORY_FEATURE_DIM}f", data, pos)
    pos += 4 * TRAJECTORY_FEATURE_DIM
    scale = struct.unpack_from(f"<{TRAJECTORY_FEATURE_DIM}f", data, pos)
    pos += 4 * TRAJECTORY_FEATURE_DIM

    buckets: list[GoalPriorBucket] = []
    bucket_hdr_fmt = "<QffHH"
    bucket_hdr_sz = struct.calcsize(bucket_hdr_fmt)
    for _ in range(bucket_count):
        if pos + bucket_hdr_sz + 8 * TRAJECTORY_FEATURE_DIM > body_end:
            raise ValueError("ETP1 truncated inside bucket")
        goal_hash, prior_scale, confidence, comp_count, inst_count = struct.unpack_from(bucket_hdr_fmt, data, pos)
        pos += bucket_hdr_sz
        lin_w = struct.unpack_from(f"<{TRAJECTORY_FEATURE_DIM}f", data, pos)
        pos += 4 * TRAJECTORY_FEATURE_DIM
        quad_w = struct.unpack_from(f"<{TRAJECTORY_FEATURE_DIM}f", data, pos)
        pos += 4 * TRAJECTORY_FEATURE_DIM
        buckets.append(
            GoalPriorBucket(
                goal_hash=int(goal_hash),
                goal_summary="Balanced" if goal_hash == 0 else f"custom:{goal_hash:016x}",
                linear_weights=tuple(float(v) for v in lin_w),
                quad_weights=tuple(float(v) for v in quad_w),
                prior_scale=float(prior_scale),
                confidence=float(confidence),
                comparison_count=int(comp_count),
                install_count=int(inst_count),
            )
        )

    if pos != body_end:
        raise ValueError("ETP1 trailing bytes detected")

    return TrajectoryTastePriorArtifact(
        created_at=int(created_at),
        approved=bool(approved_byte),
        decay_comparisons=float(decay_comp),
        feature_mean=tuple(float(v) for v in mean),
        feature_scale=tuple(float(v) for v in scale),
        buckets=tuple(buckets),
    )


def artifact_sha256(artifact: TrajectoryTastePriorArtifact) -> str:
    return hashlib.sha256(encode_etp1(artifact)).hexdigest()
