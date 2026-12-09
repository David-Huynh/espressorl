"""Pure domain grinder/burr catalog models, deterministic setting parser, and hydraulic slope resolution.

Zero external framework or infrastructure dependencies (stdlib + math only).
Enforces zero-trust validation and guarantees:
  - Raw absolute grinder settings are NEVER shared across users (manufacturing tolerances and
    burr swaps create user-specific zero-point offsets).
  - Only zero-point-invariant physical metadata is stored in the catalog: canonical name, aliases,
    burr geometry class, adjustment mode, dial direction, optional `microns_per_step`, and
    physics-verified empirical hydraulic slope `a_step = d(log G) / d(coarser_step)`.
  - Blank / missing `microns_per_step` is ALWAYS allowed; local fitted observations always override
    catalog and default priors.
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

from espresso_rl.domain.cpbo_hydraulic_prior import (
    DEFAULT_MAX_GRINDER_SLOPE,
    DEFAULT_MIN_GRINDER_SLOPE,
    DEFAULT_MONOTONIC_GRINDER_SLOPE,
    DEFAULT_PRIOR_SLOPE_STD,
    UNIVERSAL_HYDRAULIC_SLOPE_PER_UM,
    prior_slope_from_microns,
)
from espresso_rl.domain.models import GrinderAdjustmentMode, GrinderStepDirection


class BurrGeometry(str, Enum):
    FLAT_UNIMODAL = "flat_unimodal"
    FLAT_CLASSIC = "flat_classic"
    CONICAL = "conical"
    HYBRID = "hybrid"
    UNKNOWN = "unknown"


VALID_BURR_GEOMETRIES = frozenset(item.value for item in BurrGeometry)

# Matches single numeric setting with optional RPM suffix via "/" or "@" (e.g. "0.2/250rpm", "4.4@800/ff")
_RPM_SUFFIX_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+))\s*(?:[/@]\s*\d{2,4}\s*(?:rpm)?(?:/[a-zA-Z0-9_-]+)?)\s*$",
    re.IGNORECASE,
)
# Matches clean numeric setting with optional trailing +/- micro-nudge or unit/RPM annotation
# (e.g. "10.0", "3,5", ".5", "-.1", "16+", "16-", "290 400rpm", "10.0 slowfeed", "14 (slow)")
_CLEAN_SETTING_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+))\s*([+-])?\s*"
    r"(?:$|(?:\s+\d{2,4}\s*rpm\b.*)|(?:\s*(?:rpm|um|µm|clicks?|steps?|marks?|div|slowfeed|slow|sf|ff)\b.*)|(?:\s*\([^)]*\)\s*))",
    re.IGNORECASE,
)
_RPM_VALUE_RE = re.compile(r"(?:[/@\s])(\d{2,4})\s*rpm\b|@(\d{2,4})(?:/|$|\s)", re.IGNORECASE)
_COMPOUND_REJECT_RE = re.compile(r"[/\\:]|^\d+\.\d+\.\d+|^\d+(?:[.,]\d+)?\s*-\s*\d+")
_SEARCH_NON_ALNUM_RE = re.compile(r"[^a-z0-9._ -]+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ParsedGrinderSetting:
    """Result of deterministic zero-trust parsing of a raw grinder setting string."""

    value: float
    rpm: int | None = None
    slow_feed: bool = False
    nudge: str | None = None  # "+", "-", or None


def normalize_grinder_text(value: str) -> str:
    """Canonical lowercase ASCII search key matching Supabase `espressorl_grinder_aliases`."""
    decomposed = unicodedata.normalize("NFKD", str(value or "").lower())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    cleaned = _SEARCH_NON_ALNUM_RE.sub(" ", stripped)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()[:160]


def parse_grinder_setting(raw: Any) -> ParsedGrinderSetting | None:
    """Deterministically parse free-text grinder settings while rejecting ambiguous compound strings.

    Supported examples:
      - `"10.0"`, `18.5`, `"3,5"`, `".5"`, `"-.1"`
      - `"16+"`, `"16-"` (keeps base numeric value and records micro-nudge)
      - `"290 400rpm"`, `"0.2/250rpm"`, `"4.4@800/ff"`, `"10.0 slowfeed"`
    Rejected examples:
      - `"0.8 / 3"`, `"2-3"`, `"1.4.2"`, `"fine"`, `""`, `None`, `True`, `NaN`, `Inf`
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        parsed = float(raw)
        if not math.isfinite(parsed) or abs(parsed) > 10_000.0:
            return None
        return ParsedGrinderSetting(value=parsed)

    text = str(raw).strip()
    if not text or len(text) > 80:
        return None

    slow_feed = bool(re.search(r"\b(?:slow\s*feed|slowfeed|sf)\b", text, re.IGNORECASE))
    rpm_match = _RPM_VALUE_RE.search(text)
    rpm_val: int | None = None
    if rpm_match:
        rpm_raw = rpm_match.group(1) or rpm_match.group(2)
        if rpm_raw is not None:
            cand_rpm = int(rpm_raw)
            if 50 <= cand_rpm <= 3000:
                rpm_val = cand_rpm

    m_rpm = _RPM_SUFFIX_RE.match(text)
    if m_rpm:
        try:
            parsed = float(m_rpm.group(1).replace(",", "."))
        except ValueError:
            return None
        if not math.isfinite(parsed) or abs(parsed) > 10_000.0:
            return None
        return ParsedGrinderSetting(value=parsed, rpm=rpm_val, slow_feed=slow_feed)

    if _COMPOUND_REJECT_RE.search(text):
        return None

    m_clean = _CLEAN_SETTING_RE.match(text)
    if not m_clean:
        return None
    try:
        parsed = float(m_clean.group(1).replace(",", "."))
    except ValueError:
        return None
    if not math.isfinite(parsed) or abs(parsed) > 10_000.0:
        return None
    nudge = m_clean.group(2) if m_clean.group(2) in {"+", "-"} else None
    return ParsedGrinderSetting(value=parsed, rpm=rpm_val, slow_feed=slow_feed, nudge=nudge)


@dataclass(frozen=True)
class GrinderCatalogEntry:
    """Zero-point-invariant canonical grinder + burr physics metadata."""

    grinder_id: str
    canonical_name: str
    manufacturer: str
    model: str
    step_direction: GrinderStepDirection = GrinderStepDirection.HIGHER_IS_COARSER
    adjustment_mode: GrinderAdjustmentMode = GrinderAdjustmentMode.STEPLESS
    burr_name: str | None = None
    burr_geometry: BurrGeometry = BurrGeometry.UNKNOWN
    burr_size_mm: int | None = None
    microns_per_step: float | None = None
    min_steps: int | None = None
    max_steps: int | None = None
    empirical_hydraulic_slope_per_step: float | None = None
    empirical_slope_iqr: tuple[float, float] | None = None
    empirical_pair_count: int = 0
    empirical_user_count: int = 0
    physics_verified_direction: bool = False
    aliases: tuple[str, ...] = ()
    source: str = "visualizer_verified"
    confidence: float = 0.5
    notes: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        gid = str(self.grinder_id or "").strip()
        cname = str(self.canonical_name or "").strip()
        if not (1 <= len(gid) <= 128):
            raise ValueError("grinder_id must be 1..128 characters")
        if not (1 <= len(cname) <= 160):
            raise ValueError("canonical_name must be 1..160 characters")
        object.__setattr__(self, "grinder_id", gid)
        object.__setattr__(self, "canonical_name", cname)
        object.__setattr__(self, "manufacturer", str(self.manufacturer or "").strip()[:80])
        object.__setattr__(self, "model", str(self.model or "").strip()[:80])
        object.__setattr__(self, "step_direction", GrinderStepDirection(self.step_direction))
        object.__setattr__(self, "adjustment_mode", GrinderAdjustmentMode(self.adjustment_mode))
        object.__setattr__(self, "burr_geometry", BurrGeometry(self.burr_geometry))
        if self.burr_name is not None:
            bname = str(self.burr_name).strip()[:80]
            object.__setattr__(self, "burr_name", bname or None)
        if self.burr_size_mm is not None:
            bs = int(self.burr_size_mm)
            if not (25 <= bs <= 130):
                raise ValueError("burr_size_mm must be in [25, 130]")
            object.__setattr__(self, "burr_size_mm", bs)
        if self.microns_per_step is not None:
            mps = float(self.microns_per_step)
            if not math.isfinite(mps) or not (0.1 <= mps <= 500.0):
                raise ValueError("microns_per_step must be finite and in [0.1, 500.0]")
            object.__setattr__(self, "microns_per_step", mps)
        if self.min_steps is not None and int(self.min_steps) < 0:
            raise ValueError("min_steps must be nonnegative")
        if self.max_steps is not None and int(self.max_steps) <= 0:
            raise ValueError("max_steps must be positive")
        if self.min_steps is not None and self.max_steps is not None and int(self.min_steps) >= int(self.max_steps):
            raise ValueError("min_steps must be < max_steps")
        if self.empirical_hydraulic_slope_per_step is not None:
            sl = float(self.empirical_hydraulic_slope_per_step)
            if not math.isfinite(sl) or not (DEFAULT_MIN_GRINDER_SLOPE <= sl <= DEFAULT_MAX_GRINDER_SLOPE):
                raise ValueError(
                    f"empirical_hydraulic_slope_per_step must lie in "
                    f"[{DEFAULT_MIN_GRINDER_SLOPE}, {DEFAULT_MAX_GRINDER_SLOPE}]"
                )
            object.__setattr__(self, "empirical_hydraulic_slope_per_step", sl)
        if self.empirical_slope_iqr is not None:
            lo, hi = float(self.empirical_slope_iqr[0]), float(self.empirical_slope_iqr[1])
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError("empirical_slope_iqr must be finite with lo <= hi")
            object.__setattr__(self, "empirical_slope_iqr", (lo, hi))
        conf = float(self.confidence)
        if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError("confidence must be in [0.0, 1.0]")
        object.__setattr__(self, "confidence", conf)
        object.__setattr__(self, "empirical_pair_count", max(0, int(self.empirical_pair_count)))
        object.__setattr__(self, "empirical_user_count", max(0, int(self.empirical_user_count)))
        clean_aliases = tuple(dict.fromkeys(str(a).strip()[:160] for a in self.aliases if str(a).strip()))
        object.__setattr__(self, "aliases", clean_aliases)

    def effective_microns_per_step(self) -> float | None:
        """Return explicit mechanical `microns_per_step`, else physics-inferred estimate from slope."""
        if self.microns_per_step is not None:
            return self.microns_per_step
        if self.empirical_hydraulic_slope_per_step is not None and self.empirical_pair_count >= 15:
            est = self.empirical_hydraulic_slope_per_step / UNIVERSAL_HYDRAULIC_SLOPE_PER_UM
            if 0.5 <= est <= 250.0:
                return round(est, 1)
        return None

    def effective_hydraulic_slope(self) -> float | None:
        """Return empirical within-user hydraulic slope if verified, else `UNIVERSAL_HYDRAULIC_SLOPE_PER_UM * microns_per_step`."""
        if self.empirical_hydraulic_slope_per_step is not None and self.empirical_pair_count >= 10:
            return self.empirical_hydraulic_slope_per_step
        if self.microns_per_step is not None:
            return prior_slope_from_microns(self.microns_per_step)
        return None

    def to_search_suggestion(self, *, matched_alias: str | None = None) -> dict[str, Any]:
        """Serialize into the exact schema consumed by Gaggimate Web UI grinder search."""
        meta = dict(self.metadata)
        meta.setdefault("grinder_adjustment_mode", self.adjustment_mode.value)
        meta.setdefault("burr_geometry", self.burr_geometry.value)
        if self.burr_name:
            meta.setdefault("burr_name", self.burr_name)
        if self.burr_size_mm is not None:
            meta.setdefault("burr_size_mm", self.burr_size_mm)
        if self.empirical_hydraulic_slope_per_step is not None:
            meta["empirical_hydraulic_slope_per_step"] = round(self.empirical_hydraulic_slope_per_step, 4)
            meta["empirical_pair_count"] = self.empirical_pair_count
            meta["empirical_user_count"] = self.empirical_user_count
            meta["physics_verified_direction"] = self.physics_verified_direction
        if self.notes:
            meta.setdefault("notes", self.notes)
        return {
            "grinder_id": self.grinder_id,
            "name": self.canonical_name,
            "alias": matched_alias or self.canonical_name,
            "manufacturer": self.manufacturer,
            "model": self.model,
            "microns_per_step": self.effective_microns_per_step(),
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "step_direction": self.step_direction.value,
            "grinder_adjustment_mode": self.adjustment_mode.value,
            "metadata": meta,
            "confidence": round(self.confidence, 3),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "grinder_id": self.grinder_id,
            "canonical_name": self.canonical_name,
            "manufacturer": self.manufacturer,
            "model": self.model,
            "step_direction": self.step_direction.value,
            "adjustment_mode": self.adjustment_mode.value,
            "burr_name": self.burr_name,
            "burr_geometry": self.burr_geometry.value,
            "burr_size_mm": self.burr_size_mm,
            "microns_per_step": self.microns_per_step,
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "empirical_hydraulic_slope_per_step": self.empirical_hydraulic_slope_per_step,
            "empirical_slope_iqr": list(self.empirical_slope_iqr) if self.empirical_slope_iqr else None,
            "empirical_pair_count": self.empirical_pair_count,
            "empirical_user_count": self.empirical_user_count,
            "physics_verified_direction": self.physics_verified_direction,
            "aliases": list(self.aliases),
            "source": self.source,
            "confidence": self.confidence,
            "notes": self.notes,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "GrinderCatalogEntry":
        iqr_raw = raw.get("empirical_slope_iqr")
        iqr = (float(iqr_raw[0]), float(iqr_raw[1])) if isinstance(iqr_raw, (list, tuple)) and len(iqr_raw) == 2 else None
        return cls(
            grinder_id=str(raw["grinder_id"]),
            canonical_name=str(raw["canonical_name"]),
            manufacturer=str(raw.get("manufacturer") or ""),
            model=str(raw.get("model") or ""),
            step_direction=GrinderStepDirection(raw.get("step_direction") or GrinderStepDirection.HIGHER_IS_COARSER.value),
            adjustment_mode=GrinderAdjustmentMode(raw.get("adjustment_mode") or GrinderAdjustmentMode.STEPLESS.value),
            burr_name=raw.get("burr_name"),
            burr_geometry=BurrGeometry(raw.get("burr_geometry") or BurrGeometry.UNKNOWN.value),
            burr_size_mm=int(raw["burr_size_mm"]) if raw.get("burr_size_mm") is not None else None,
            microns_per_step=float(raw["microns_per_step"]) if raw.get("microns_per_step") is not None else None,
            min_steps=int(raw["min_steps"]) if raw.get("min_steps") is not None else None,
            max_steps=int(raw["max_steps"]) if raw.get("max_steps") is not None else None,
            empirical_hydraulic_slope_per_step=(
                float(raw["empirical_hydraulic_slope_per_step"])
                if raw.get("empirical_hydraulic_slope_per_step") is not None
                else None
            ),
            empirical_slope_iqr=iqr,
            empirical_pair_count=int(raw.get("empirical_pair_count") or 0),
            empirical_user_count=int(raw.get("empirical_user_count") or 0),
            physics_verified_direction=bool(raw.get("physics_verified_direction", False)),
            aliases=tuple(raw.get("aliases") or ()),
            source=str(raw.get("source") or "visualizer_verified"),
            confidence=float(raw.get("confidence", 0.5)),
            notes=str(raw.get("notes") or ""),
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ResolvedHydraulicSlope:
    """Resolved Shot-1 hydraulic prior slope + uncertainty with full provenance."""

    slope: float
    prior_slope_std: float
    source: str  # "local_fitted" | "user_microns_per_step" | "catalog_empirical" | "catalog_microns" | "uncalibrated_default"
    matched_grinder_id: str | None = None


def resolve_grinder_hydraulic_slope(
    *,
    local_fitted_slope: float | None = None,
    user_microns_per_step: float | None = None,
    catalog_entry: GrinderCatalogEntry | None = None,
) -> ResolvedHydraulicSlope:
    """Resolve initial `d(log G) / d(coarser_step)` with strict zero-trust priority.

    Priority order (local ALWAYS overrides priors; blank `microns_per_step` always works):
      1. `local_fitted_slope` from >= 2 distinct grind settings on this user's own grinder.
      2. `catalog_entry.empirical_hydraulic_slope_per_step` when physics-verified (>= 10 pairs) AND
         consistent with user's `microns_per_step` (or when `user_microns_per_step` is blank).
      3. `user_microns_per_step * 0.021` when user explicitly entered a valid mechanical pitch.
      4. `catalog_entry.microns_per_step * 0.021` when catalog provides mechanical pitch.
      5. Conservative uncalibrated default (`0.08`, wide uncertainty `0.25`) so Shot 2 adapts fast.
    """
    if local_fitted_slope is not None and math.isfinite(float(local_fitted_slope)):
        clamped = min(max(float(local_fitted_slope), DEFAULT_MIN_GRINDER_SLOPE), DEFAULT_MAX_GRINDER_SLOPE)
        return ResolvedHydraulicSlope(
            slope=clamped,
            prior_slope_std=max(DEFAULT_PRIOR_SLOPE_STD, 0.35 * clamped),
            source="local_fitted",
            matched_grinder_id=catalog_entry.grinder_id if catalog_entry else None,
        )

    user_slope: float | None = None
    if user_microns_per_step is not None and math.isfinite(float(user_microns_per_step)) and float(user_microns_per_step) > 0.0:
        user_slope = prior_slope_from_microns(float(user_microns_per_step))

    if catalog_entry is not None and catalog_entry.empirical_hydraulic_slope_per_step is not None and catalog_entry.empirical_pair_count >= 10:
        cat_slope = min(
            max(float(catalog_entry.empirical_hydraulic_slope_per_step), DEFAULT_MIN_GRINDER_SLOPE),
            DEFAULT_MAX_GRINDER_SLOPE,
        )
        # If user explicitly entered microns_per_step in a different scale (e.g. logging 250 microns on a P64
        # while the catalog uses 2.5 major marks — >3x apart), trust the user's explicit unit scale!
        if user_slope is None or (0.33 <= (cat_slope / max(user_slope, 1e-6)) <= 3.0):
            return ResolvedHydraulicSlope(
                slope=cat_slope,
                prior_slope_std=max(DEFAULT_PRIOR_SLOPE_STD, 0.50 * cat_slope),
                source="catalog_empirical",
                matched_grinder_id=catalog_entry.grinder_id,
            )

    if user_slope is not None:
        return ResolvedHydraulicSlope(
            slope=user_slope,
            prior_slope_std=max(DEFAULT_PRIOR_SLOPE_STD, 0.50 * user_slope),
            source="user_microns_per_step",
            matched_grinder_id=catalog_entry.grinder_id if catalog_entry else None,
        )

    if catalog_entry is not None and catalog_entry.microns_per_step is not None:
        cat_um_slope = prior_slope_from_microns(catalog_entry.microns_per_step)
        return ResolvedHydraulicSlope(
            slope=cat_um_slope,
            prior_slope_std=max(DEFAULT_PRIOR_SLOPE_STD, 0.60 * cat_um_slope),
            source="catalog_microns",
            matched_grinder_id=catalog_entry.grinder_id,
        )

    return ResolvedHydraulicSlope(
        slope=DEFAULT_MONOTONIC_GRINDER_SLOPE,
        prior_slope_std=0.25,
        source="uncalibrated_default",
        matched_grinder_id=catalog_entry.grinder_id if catalog_entry else None,
    )


def search_catalog_entries(
    entries: Sequence[GrinderCatalogEntry],
    query: str,
    *,
    limit: int = 8,
) -> list[tuple[GrinderCatalogEntry, str, float]]:
    """Deterministic prefix/substring/token matcher over canonical names and aliases."""
    norm_q = normalize_grinder_text(query)
    if len(norm_q) < 2:
        return []
    cap = max(1, min(20, int(limit)))
    q_tokens = tuple(tok for tok in norm_q.split(" ") if tok)
    scored: list[tuple[float, int, GrinderCatalogEntry, str]] = []
    for entry in entries:
        candidates = (entry.canonical_name, *entry.aliases)
        best_score = -1.0
        best_alias = entry.canonical_name
        for cand in candidates:
            norm_c = normalize_grinder_text(cand)
            if not norm_c:
                continue
            score = -1.0
            if norm_c == norm_q:
                score = 100.0
            elif norm_c.startswith(norm_q):
                score = 80.0 - min(15.0, float(len(norm_c) - len(norm_q)) * 0.25)
            elif norm_q in norm_c:
                score = 60.0 - min(15.0, float(len(norm_c) - len(norm_q)) * 0.2)
            elif q_tokens and all(tok in norm_c for tok in q_tokens):
                score = 45.0
            if score > best_score:
                best_score = score
                best_alias = cand
        if best_score > 0.0:
            scored.append((best_score + 5.0 * entry.confidence, entry.empirical_pair_count, entry, best_alias))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [(entry, alias, score) for score, _pairs, entry, alias in scored[:cap]]


def resolve_catalog_entry(
    entries: Sequence[GrinderCatalogEntry],
    grinder_name: str | None,
) -> GrinderCatalogEntry | None:
    """Resolve a user-entered grinder name or context label to a canonical catalog entry (or None)."""
    norm_q = normalize_grinder_text(grinder_name or "")
    if len(norm_q) < 2:
        return None
    # 1. Exact canonical or alias match
    for entry in entries:
        if normalize_grinder_text(entry.canonical_name) == norm_q:
            return entry
        for alias in entry.aliases:
            if normalize_grinder_text(alias) == norm_q:
                return entry
    # 2. Longest alias substring contained inside user's string (e.g. "DF64 Gen 2 SSP MP" -> "DF64 Gen 2")
    best_match: tuple[int, float, GrinderCatalogEntry] | None = None
    for entry in entries:
        for cand in (entry.canonical_name, *entry.aliases):
            norm_c = normalize_grinder_text(cand)
            if len(norm_c) < 3:
                continue
            if re.search(rf"(?:^|\s){re.escape(norm_c)}(?:$|\s)", norm_q):
                key = (len(norm_c), entry.confidence, entry)
                if best_match is None or (key[0], key[1]) > (best_match[0], best_match[1]):
                    best_match = key
    return best_match[2] if best_match is not None else None
