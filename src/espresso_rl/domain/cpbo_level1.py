from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.domain.cpbo import (
    ControllerMode,
    PreferenceLabel,
    RecipePoint,
    RecipeSpace,
    TrustRegionAction,
)
from espresso_rl.domain.hydraulic_control import SplineTrajectoryBasis

_TOL = 1e-9


def _normalized_vector(values: Sequence[float], expected_dim: int, name: str) -> tuple[float, ...]:
    if len(values) != expected_dim:
        raise ValueError(f"{name} must have length {expected_dim}")
    out: list[float] = []
    for item in values:
        parsed = float(item)
        if not math.isfinite(parsed) or parsed < -_TOL or parsed > 1.0 + _TOL:
            raise ValueError(f"{name} entries must be finite and within [0, 1]")
        out.append(min(1.0, max(0.0, parsed)))
    return tuple(out)


@dataclass(frozen=True)
class Level1ControlSpace:
    """Opt-in CPBO control space combining 3D recipe + optional B-spline profile knots.

    Works on top of any arbitrary multi-phase Gaggimate base profile:
    - controller_mode=STATIC_PROFILE or LEVEL1_ASSIST -> knot_count=0 (3D recipe space)
    - controller_mode=LEVEL1_SPLINE_MPC -> knot_count in {3, 4} (3+K dims, or K dims
      when tune_recipe=False). Spline delta 0.0 maps to normalized 0.5 ("unmodified base").
    """

    recipe_space: RecipeSpace
    controller_mode: ControllerMode = ControllerMode.LEVEL1_SPLINE_MPC
    spline_basis: SplineTrajectoryBasis | None = None
    spline_resolution: float = 0.05
    tune_recipe: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "controller_mode", ControllerMode(self.controller_mode))
        if self.controller_mode in {ControllerMode.STATIC_PROFILE, ControllerMode.LEVEL1_ASSIST}:
            if self.spline_basis is not None:
                raise ValueError("static_profile and level1_assist modes must not attach spline knots")
            if not self.tune_recipe:
                raise ValueError("tune_recipe must be True when spline_basis is absent")
        else:
            basis = self.spline_basis or SplineTrajectoryBasis(knot_count=3, max_abs_delta=1.0)
            object.__setattr__(self, "spline_basis", basis)
            if not math.isfinite(self.spline_resolution) or self.spline_resolution <= 0:
                raise ValueError("spline_resolution must be positive and finite")
            if basis.max_abs_delta > 0 and self.spline_resolution > 2.0 * basis.max_abs_delta:
                raise ValueError("spline_resolution exceeds spline delta range")

    @property
    def spline_knot_count(self) -> int:
        return 0 if self.spline_basis is None else self.spline_basis.knot_count

    @property
    def dimension(self) -> int:
        return (3 if self.tune_recipe else 0) + self.spline_knot_count

    @property
    def zero_spline_deltas(self) -> tuple[float, ...]:
        return tuple(0.0 for _ in range(self.spline_knot_count))

    def quantize_spline_deltas(self, deltas: Sequence[float]) -> tuple[float, ...]:
        k = self.spline_knot_count
        if len(deltas) != k:
            raise ValueError(f"expected {k} spline deltas")
        if k == 0:
            return ()
        assert self.spline_basis is not None
        limit = self.spline_basis.max_abs_delta
        res = self.spline_resolution
        out: list[float] = []
        for raw in deltas:
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError("spline delta must be finite")
            clipped = min(limit, max(-limit, val))
            step = math.floor(((clipped + limit) / res) + 0.5 + 1e-12)
            quantized = -limit + step * res
            quantized = min(limit, max(-limit, quantized))
            if abs(quantized) < 1e-9:
                quantized = 0.0
            out.append(float(round(quantized, 6)))
        return tuple(out)

    def normalize_spline_deltas(self, deltas: Sequence[float]) -> tuple[float, ...]:
        k = self.spline_knot_count
        if len(deltas) != k:
            raise ValueError(f"expected {k} spline deltas")
        if k == 0:
            return ()
        assert self.spline_basis is not None
        limit = self.spline_basis.max_abs_delta
        if limit <= 0.0:
            return tuple(0.5 for _ in range(k))
        return tuple(float((float(v) + limit) / (2.0 * limit)) for v in deltas)

    def inverse_spline_deltas(
        self,
        normalized_knots: Sequence[float],
        *,
        quantize: bool = True,
    ) -> tuple[float, ...]:
        k = self.spline_knot_count
        if len(normalized_knots) != k:
            raise ValueError(f"expected {k} normalized spline knots")
        if k == 0:
            return ()
        assert self.spline_basis is not None
        limit = self.spline_basis.max_abs_delta
        clamped = _normalized_vector(normalized_knots, k, "normalized spline knots")
        raw = tuple(-limit + u * (2.0 * limit) for u in clamped)
        return self.quantize_spline_deltas(raw) if quantize else raw

    def encode_point(
        self,
        run_id: str,
        *,
        grind_size: float,
        dose_g: float,
        target_output_g: float,
        spline_deltas: Sequence[float] = (),
        created_at: int = 0,
    ) -> "Level1ControlPoint":
        recipe_pt = RecipePoint.create(
            run_id,
            self.recipe_space,
            grind_size,
            dose_g,
            target_output_g,
            created_at=created_at,
        )
        deltas = self.quantize_spline_deltas(
            self.zero_spline_deltas if (not spline_deltas and self.spline_knot_count > 0) else spline_deltas
        )
        norm_knots = self.normalize_spline_deltas(deltas)
        norm_x = (
            (*recipe_pt.normalized_x, *norm_knots)
            if self.tune_recipe
            else norm_knots
        )
        key = json.dumps(
            [
                run_id,
                self.controller_mode.value,
                self.recipe_space.version,
                recipe_pt.grind_size,
                recipe_pt.dose_g,
                recipe_pt.target_output_g,
                *deltas,
            ],
            separators=(",", ":"),
        )
        point_id = f"l1pt_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]}"
        return Level1ControlPoint(
            point_id=point_id,
            optimization_run_id=run_id,
            recipe=recipe_pt,
            spline_deltas=deltas,
            normalized_x=tuple(float(v) for v in norm_x),
            created_at=created_at,
        )

    def decode_normalized(
        self,
        run_id: str,
        normalized_x: Sequence[float],
        *,
        fixed_recipe: tuple[float, float, float] | None = None,
        created_at: int = 0,
    ) -> "Level1ControlPoint":
        norm = _normalized_vector(normalized_x, self.dimension, "Level 1 normalized_x")
        if self.tune_recipe:
            grind, dose, output = self.recipe_space.inverse_recipe(norm[:3], quantize=True)
            deltas = self.inverse_spline_deltas(norm[3:], quantize=True)
        else:
            if fixed_recipe is None:
                raise ValueError("fixed_recipe is required when tune_recipe=False")
            grind, dose, output = self.recipe_space.quantize_recipe(*fixed_recipe)
            deltas = self.inverse_spline_deltas(norm, quantize=True)
        return self.encode_point(
            run_id,
            grind_size=grind,
            dose_g=dose,
            target_output_g=output,
            spline_deltas=deltas,
            created_at=created_at,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller_mode": self.controller_mode.value,
            "recipe_space": self.recipe_space.to_dict(),
            "spline_knot_count": self.spline_knot_count,
            "spline_max_abs_delta": (
                0.0 if self.spline_basis is None else float(self.spline_basis.max_abs_delta)
            ),
            "spline_resolution": float(self.spline_resolution),
            "tune_recipe": bool(self.tune_recipe),
        }


@dataclass(frozen=True)
class Level1ControlPoint:
    """Immutable quantized control candidate combining recipe + Level 1 spline deltas."""

    point_id: str
    optimization_run_id: str
    recipe: RecipePoint
    spline_deltas: tuple[float, ...]
    normalized_x: tuple[float, ...]
    created_at: int = 0

    def __post_init__(self) -> None:
        if not self.point_id.strip() or not self.optimization_run_id.strip():
            raise ValueError("Level1ControlPoint requires point_id and optimization_run_id")
        if not all(math.isfinite(float(v)) for v in self.spline_deltas):
            raise ValueError("spline_deltas must be finite")
        if not self.normalized_x or not all(math.isfinite(float(v)) for v in self.normalized_x):
            raise ValueError("normalized_x must be nonempty and finite")

    @property
    def inside_search_space(self) -> bool:
        return all(-_TOL <= v <= 1.0 + _TOL for v in self.normalized_x)


@dataclass(frozen=True)
class Level1TrustRegionState:
    """Dimension-generic TuRPBO q=1 trust region for 3D or 3+K Level 1 spaces."""

    center: tuple[float, ...]
    length: float = 0.1
    success_count: int = 0
    failure_count: int = 0
    locally_converged: bool = False
    last_action: TrustRegionAction | None = None

    def __post_init__(self) -> None:
        if not self.center:
            raise ValueError("trust-region center cannot be empty")
        object.__setattr__(self, "center", _normalized_vector(self.center, len(self.center), "center"))
        if not math.isfinite(self.length) or self.length <= 0:
            raise ValueError("trust-region length must be positive and finite")
        if self.success_count < 0 or self.failure_count < 0:
            raise ValueError("trust-region counters must be nonnegative")
        if self.success_count and self.failure_count:
            raise ValueError("trust-region success and failure counters cannot both be nonzero")


def update_level1_trust_region(
    state: Level1TrustRegionState,
    label: PreferenceLabel,
    *,
    candidate_center: Sequence[float],
    minimum_length: float = 0.5**7,
    maximum_length: float = 1.6,
    success_tolerance: int = 3,
    failure_tolerance: int = 2,
) -> Level1TrustRegionState:
    label = PreferenceLabel(label)
    if state.locally_converged:
        raise ValueError("converged Level 1 trust region must be resumed before updating")
    dim = len(state.center)
    if label == PreferenceLabel.NEW_BETTER:
        center = _normalized_vector(candidate_center, dim, "candidate_center")
        successes = state.success_count + 1
        failures = 0
        action = TrustRegionAction.IMPROVED
    else:
        center = state.center
        successes = 0
        failures = state.failure_count + 1
        action = TrustRegionAction.NON_IMPROVEMENT

    length = state.length
    converged = False
    if successes >= success_tolerance:
        length = min(2.0 * length, maximum_length)
        successes = 0
        failures = 0
        action = TrustRegionAction.EXPANDED
    elif failures >= failure_tolerance:
        length = max(minimum_length, length / 2.0)
        successes = 0
        failures = 0
        converged = length <= minimum_length
        action = TrustRegionAction.CONVERGED if converged else TrustRegionAction.CONTRACTED

    return Level1TrustRegionState(
        center=center,
        length=length,
        success_count=successes,
        failure_count=failures,
        locally_converged=converged,
        last_action=action,
    )


def level1_trust_region_bounds(
    state: Level1TrustRegionState,
    lengthscales: Sequence[float],
    *,
    shape_factor_min: float = 0.20,
    shape_factor_max: float = 5.0,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    dim = len(state.center)
    ls = np.asarray(lengthscales, dtype=np.float64).reshape(-1)
    if ls.shape != (dim,) or not np.all(np.isfinite(ls)) or np.any(ls <= 0.0):
        raise ValueError(f"trust-region lengthscales must contain {dim} positive finite values")
    geom = math.exp(float(np.mean(np.log(ls))))
    shape = np.clip(ls / geom, shape_factor_min, shape_factor_max)
    shape = np.clip(shape / math.exp(float(np.mean(np.log(shape)))), shape_factor_min, shape_factor_max)
    center = np.asarray(state.center, dtype=np.float64)
    half = 0.5 * state.length * shape
    lower = np.clip(center - half, 0.0, 1.0)
    upper = np.clip(center + half, 0.0, 1.0)
    return tuple(float(v) for v in lower), tuple(float(v) for v in upper)
