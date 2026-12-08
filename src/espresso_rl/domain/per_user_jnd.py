from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

MAX_DERIVED_PAIR_TRUST_WEIGHT = 0.25

_MILK_PROFILE_RE = re.compile(
    r"\b(milk|milky|latte|cappuccino|cortado|flat\s*white|macchiato|piccolo|gibraltar)\b",
    re.IGNORECASE,
)


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


@dataclass(frozen=True)
class RatedShotObservation:
    """Canonical rated-shot metadata used to infer per-user JND preference pairs."""

    shot_id: str
    user_id: str
    bean_key: str
    profile_key: str
    timestamp: int
    rating: float

    def __post_init__(self) -> None:
        if not self.shot_id or not self.shot_id.strip():
            raise ValueError("shot_id must be non-empty")
        if not self.user_id or not self.user_id.strip():
            raise ValueError("user_id must be non-empty")
        if not self.bean_key or not self.bean_key.strip():
            raise ValueError("bean_key must be non-empty")
        r = _require_finite(self.rating, "rating")
        if not (0.0 < r <= 100.0):
            raise ValueError("rating must be in (0, 100]")
        object.__setattr__(self, "rating", r)


@dataclass(frozen=True)
class PerUserJndConfig:
    """Empirical-Bayes per-user rating scale & JND configuration."""

    prior_sigma: float = 6.0
    prior_strength_df: float = 4.0
    min_sigma: float = 1.5
    win_z_threshold: float = 0.65
    tie_z_threshold: float = 0.25
    max_pair_gap_days: float = 21.0
    max_pairs_per_bean_group: int = 36
    base_trust_weight: float = 0.15
    exclude_milk_style_mismatch: bool = True

    def __post_init__(self) -> None:
        if _require_finite(self.prior_sigma, "prior_sigma") <= 0.0:
            raise ValueError("prior_sigma must be positive")
        if _require_finite(self.prior_strength_df, "prior_strength_df") <= 0.0:
            raise ValueError("prior_strength_df must be positive")
        if _require_finite(self.min_sigma, "min_sigma") <= 0.0:
            raise ValueError("min_sigma must be positive")
        win_z = _require_finite(self.win_z_threshold, "win_z_threshold")
        tie_z = _require_finite(self.tie_z_threshold, "tie_z_threshold")
        if tie_z < 0.0 or win_z <= tie_z:
            raise ValueError("require 0 <= tie_z_threshold < win_z_threshold")
        if _require_finite(self.max_pair_gap_days, "max_pair_gap_days") <= 0.0:
            raise ValueError("max_pair_gap_days must be positive")
        if self.max_pairs_per_bean_group < 1:
            raise ValueError("max_pairs_per_bean_group must be >= 1")
        bt = _require_finite(self.base_trust_weight, "base_trust_weight")
        if not (0.0 < bt <= MAX_DERIVED_PAIR_TRUST_WEIGHT):
            raise ValueError(f"base_trust_weight must be in (0, {MAX_DERIVED_PAIR_TRUST_WEIGHT}]")


@dataclass(frozen=True)
class UserRatingCalibration:
    """Learned per-user scale ceiling, shrunk dispersion, and JND thresholds (on canonical 0..100 scale)."""

    user_id: str
    rated_shot_count: int
    within_bean_df: int
    detected_scale_max: float
    scale_multiplier: float
    within_bean_std: float | None
    shrunk_sigma: float
    detected_step_granularity: float
    jnd_win_delta: float
    jnd_tie_delta: float


@dataclass(frozen=True)
class DerivedPreferencePair:
    """Canonical pairwise comparison derived from same-user, same-bean ratings."""

    comparison_id: str
    user_id: str
    bean_key: str
    new_shot_id: str
    anchor_shot_id: str
    label: str  # "new_better" | "anchor_better" | "tie"
    normalized_rating_diff: float
    z_score: float
    trust_weight: float


@dataclass(frozen=True)
class PerUserJndResult:
    pairs: tuple[DerivedPreferencePair, ...]
    calibrations: dict[str, UserRatingCalibration]
    skipped_gray_zone: int
    skipped_time_gap: int
    skipped_drink_style: int


def _detect_scale(ratings: Sequence[float]) -> tuple[float, float]:
    """Detect whether a user rates on a 1..5, 1..10, or 0..100 scale."""
    if len(ratings) < 2:
        return 100.0, 1.0
    max_r = max(ratings)
    if max_r <= 5.0:
        return 5.0, 20.0
    if max_r <= 10.0:
        return 10.0, 10.0
    return 100.0, 1.0


def _detect_step_granularity(normalized_ratings: Sequence[float]) -> float:
    """Detect natural rating rounding step (e.g. 1.0, 5.0, 10.0) from a user's normalized scores."""
    unique = sorted({round(float(v), 3) for v in normalized_ratings})
    if len(unique) < 2:
        return 1.0
    diffs = [round(unique[i + 1] - unique[i], 3) for i in range(len(unique) - 1)]
    positive = [d for d in diffs if d >= 0.5]
    if not positive:
        return 1.0
    min_step = min(positive)
    if min_step >= 9.5 and all(abs(round(v / 10.0) * 10.0 - v) < 0.25 for v in unique):
        return 10.0
    if min_step >= 4.5 and all(abs(round(v / 5.0) * 5.0 - v) < 0.25 for v in unique):
        return 5.0
    return 1.0


def _is_milk_profile(profile_key: str) -> bool:
    return bool(_MILK_PROFILE_RE.search(profile_key or ""))


def fit_per_user_jnd_calibrations(
    observations: Sequence[RatedShotObservation],
    config: PerUserJndConfig | None = None,
) -> dict[str, UserRatingCalibration]:
    """Learn per-user scale ceiling, pooled within-bean Empirical-Bayes sigma, and JND thresholds."""
    cfg = config or PerUserJndConfig()

    by_id: dict[str, RatedShotObservation] = {}
    for obs in observations:
        by_id.setdefault(obs.shot_id, obs)

    by_user: dict[str, list[RatedShotObservation]] = {}
    for obs in by_id.values():
        by_user.setdefault(obs.user_id, []).append(obs)

    calibrations: dict[str, UserRatingCalibration] = {}
    prior_var = cfg.prior_sigma * cfg.prior_sigma

    for user_id in sorted(by_user.keys()):
        items = by_user[user_id]
        raw_ratings = [item.rating for item in items]
        scale_max, mult = _detect_scale(raw_ratings)
        norm_ratings = [r * mult for r in raw_ratings]

        # Pooled within-bean sum of squares avoids conflating bean-quality differences with rating noise.
        by_bean: dict[str, list[float]] = {}
        for item, nr in zip(items, norm_ratings):
            by_bean.setdefault(item.bean_key, []).append(nr)

        ss_within = 0.0
        df_within = 0
        for vals in by_bean.values():
            if len(vals) >= 2:
                arr = np.asarray(vals, dtype=np.float64)
                mean_val = float(np.mean(arr))
                ss_within += float(np.sum((arr - mean_val) ** 2))
                df_within += len(vals) - 1

        if df_within >= 1:
            sample_var = ss_within / float(df_within)
            sample_std: float | None = math.sqrt(sample_var)
            shrunk_var = (ss_within + cfg.prior_strength_df * prior_var) / (
                float(df_within) + cfg.prior_strength_df
            )
        else:
            sample_std = None
            shrunk_var = prior_var

        shrunk_sigma = max(cfg.min_sigma, math.sqrt(shrunk_var))
        step_gran = _detect_step_granularity(norm_ratings)

        win_delta = max(step_gran, cfg.win_z_threshold * shrunk_sigma)
        tie_delta = min(cfg.tie_z_threshold * shrunk_sigma, 0.5 * win_delta)
        # For coarse step raters (e.g. 5-pt or 10-pt steps), only exact equal ratings are ties.
        if step_gran >= 5.0:
            tie_delta = min(tie_delta, 0.25)

        calibrations[user_id] = UserRatingCalibration(
            user_id=user_id,
            rated_shot_count=len(items),
            within_bean_df=df_within,
            detected_scale_max=scale_max,
            scale_multiplier=mult,
            within_bean_std=sample_std,
            shrunk_sigma=shrunk_sigma,
            detected_step_granularity=step_gran,
            jnd_win_delta=win_delta,
            jnd_tie_delta=tie_delta,
        )

    return calibrations


def derive_per_user_jnd_pairs(
    observations: Sequence[RatedShotObservation],
    config: PerUserJndConfig | None = None,
) -> PerUserJndResult:
    """Derive strictly same-user, same-bean preference pairs using per-user learned JND."""
    cfg = config or PerUserJndConfig()
    calibrations = fit_per_user_jnd_calibrations(observations, cfg)

    # Deduplicate by shot_id deterministically.
    by_id: dict[str, RatedShotObservation] = {}
    for obs in observations:
        by_id.setdefault(obs.shot_id, obs)

    grouped: dict[tuple[str, str], list[RatedShotObservation]] = {}
    for obs in by_id.values():
        grouped.setdefault((obs.user_id, obs.bean_key), []).append(obs)

    max_gap_s = cfg.max_pair_gap_days * 86_400.0
    pairs: list[DerivedPreferencePair] = []
    skipped_gray = 0
    skipped_time = 0
    skipped_style = 0

    for (user_id, bean_key) in sorted(grouped.keys()):
        full_group = sorted(grouped[(user_id, bean_key)], key=lambda o: (o.timestamp, o.shot_id))
        if len(full_group) < 2:
            continue
        cal = calibrations[user_id]

        # Split same-named beans separated by > max_pair_gap_days into distinct bag sessions
        # so repeat purchases months apart each get their own pair budget without starving one another.
        sessions: list[list[RatedShotObservation]] = []
        for obs in full_group:
            if not sessions:
                sessions.append([obs])
                continue
            prev_ts = sessions[-1][-1].timestamp
            if prev_ts > 0 and obs.timestamp > 0 and (obs.timestamp - prev_ts) > max_gap_s:
                sessions.append([obs])
            else:
                sessions[-1].append(obs)
        if len(sessions) > 1:
            # Count cross-session pairs skipped due to > max_pair_gap_days for transparent diagnostics.
            for s_idx in range(len(sessions)):
                for s_jdx in range(s_idx + 1, len(sessions)):
                    skipped_time += len(sessions[s_idx]) * len(sessions[s_jdx])

        for group in sessions:
            if len(group) < 2:
                continue
            # Build candidate (anchor=older, new=newer) pairs: consecutive first, then highest contrast.
            candidates: list[tuple[int, float, RatedShotObservation, RatedShotObservation]] = []
            n = len(group)
            for i in range(n):
                for j in range(i + 1, n):
                    anchor = group[i]
                    newer = group[j]
                    if anchor.timestamp > 0 and newer.timestamp > 0:
                        if abs(newer.timestamp - anchor.timestamp) > max_gap_s:
                            skipped_time += 1
                            continue
                    if cfg.exclude_milk_style_mismatch and (
                        _is_milk_profile(anchor.profile_key) != _is_milk_profile(newer.profile_key)
                    ):
                        skipped_style += 1
                        continue
                    is_consec = 0 if (j == i + 1) else 1
                    norm_diff = (newer.rating - anchor.rating) * cal.scale_multiplier
                    candidates.append((is_consec, -abs(norm_diff), anchor, newer))

            candidates.sort(key=lambda row: (row[0], row[1], row[2].shot_id, row[3].shot_id))

            emitted_for_group = 0
            for _is_consec, _neg_abs, anchor, newer in candidates:
                if emitted_for_group >= cfg.max_pairs_per_bean_group:
                    break
                norm_diff = (newer.rating - anchor.rating) * cal.scale_multiplier
                abs_diff = abs(norm_diff)
                z_score = abs_diff / max(cal.shrunk_sigma, 1e-6)

                if abs_diff >= cal.jnd_win_delta - 1e-9:
                    label = "new_better" if norm_diff > 0.0 else "anchor_better"
                elif abs_diff <= cal.jnd_tie_delta + 1e-9:
                    label = "tie"
                else:
                    skipped_gray += 1
                    continue

                # Reliability scales gently with user within-bean calibration degrees of freedom.
                user_rel = float(cal.within_bean_df) / (float(cal.within_bean_df) + 2.0)
                trust_weight = min(
                    MAX_DERIVED_PAIR_TRUST_WEIGHT,
                    cfg.base_trust_weight * (0.5 + 0.5 * user_rel),
                )
                comp_hash = hashlib.sha256(
                    f"{user_id}:{bean_key}:{newer.shot_id}:{anchor.shot_id}".encode("utf-8")
                ).hexdigest()[:16]
                pairs.append(
                    DerivedPreferencePair(
                        comparison_id=f"vjnd_{comp_hash}",
                        user_id=user_id,
                        bean_key=bean_key,
                        new_shot_id=newer.shot_id,
                        anchor_shot_id=anchor.shot_id,
                        label=label,
                        normalized_rating_diff=norm_diff,
                        z_score=z_score,
                        trust_weight=trust_weight,
                    )
                )
                emitted_for_group += 1

    return PerUserJndResult(
        pairs=tuple(pairs),
        calibrations=calibrations,
        skipped_gray_zone=skipped_gray,
        skipped_time_gap=skipped_time,
        skipped_drink_style=skipped_style,
    )
