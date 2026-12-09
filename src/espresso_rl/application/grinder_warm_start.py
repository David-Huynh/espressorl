"""Hexagonal Application Service for local per-grinder Shot-1 warm start and safe wide CPBO setup.

Depends strictly on `ShotRepository` port + pure domain logic (zero concrete database/UI imports).
Reads ONLY the local user's own valid espresso shots on the matching `grinder_context_id` — never
mixes raw grinder settings across users or across grinders.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from espresso_rl.domain.cpbo import RecipeDomain
from espresso_rl.domain.cpbo_hydraulic_prior import (
    LocalGrinderObservation,
    LocalGrinderWarmStart,
    compute_shot_conductance,
    estimate_local_grinder_warm_start,
)
from espresso_rl.domain.grinder_catalog import (
    ResolvedHydraulicSlope,
    resolve_grinder_hydraulic_slope,
)
from espresso_rl.domain.models import (
    GrinderCalibrationMode,
    GrinderStepDirection,
    ShotRecord,
    ShotType,
)
from espresso_rl.domain.neubay_policy import BrewStylePrior
from espresso_rl.optimizers.cpbo_config import HydraulicPriorConfig, TrustRegionConfig
from espresso_rl.ports.grinder_catalog import GrinderCatalogPort
from espresso_rl.ports.repositories import ShotRepository


@dataclass(frozen=True)
class NewBagCPBOPlan:
    """Ready-to-use CPBO initialization bundle for a new bean bag on a specific grinder & profile."""

    warm_start: LocalGrinderWarmStart
    recipe_domain: RecipeDomain
    trust_region_config: TrustRegionConfig
    hydraulic_prior_config: HydraulicPriorConfig
    resolved_slope: ResolvedHydraulicSlope | None = None


def _shot_conductance_from_record(shot: ShotRecord) -> float | None:
    if shot.fixed_cadence_sequence is not None:
        seq = shot.fixed_cadence_sequence
        active = seq.valve_open > 0
        if bool(np.any(active)):
            p_mean = float(np.mean(seq.pressure_bar[active]))
            q_mean = float(np.mean(seq.beverage_flow_g_s[active]))
            g = compute_shot_conductance(q_mean, p_mean)
            if g is not None:
                return g
    if shot.beverage_out_g is not None and shot.shot_time_s is not None and shot.shot_time_s > 2.0:
        q_est = float(shot.beverage_out_g) / float(shot.shot_time_s)
        # Channel 0 of canonical 3xN profile is pressure_bar.
        p_vec = np.asarray(shot.profile[0], dtype=np.float64)
        p_pos = p_vec[p_vec > 0.1]
        p_est = float(np.mean(p_pos)) if len(p_pos) > 0 else float(shot.final_target_pressure or 0.0)
        if p_est > 0.05:
            return compute_shot_conductance(q_est, p_est)
    return None


def _absolute_grind_from_record(shot: ShotRecord) -> float | None:
    if not shot.grind_observed:
        return None
    if shot.current_absolute_step is not None:
        return float(shot.current_absolute_step)
    if shot.absolute_reference_step is not None and shot.relative_grind_steps_from_reference is not None:
        return float(shot.absolute_reference_step + shot.relative_grind_steps_from_reference)
    return None


class LocalGrinderWarmStartService:
    """Computes local per-grinder Shot-1 warm-starts and safe basket-tight CPBO search configs."""

    def __init__(
        self,
        shots: ShotRepository,
        grinder_catalog: GrinderCatalogPort | None = None,
    ) -> None:
        self._shots = shots
        self._grinder_catalog = grinder_catalog

    def _collect_local_observations(
        self,
        *,
        install_id: str,
        machine_id: str,
        grinder_context_id: str,
        winner_shot_ids: Sequence[str] = (),
        shot_roast_levels: Mapping[str, str] | None = None,
        shot_style_ids: Mapping[str, str] | None = None,
        history_limit: int = 500,
    ) -> list[LocalGrinderObservation]:
        winner_set = set(winner_shot_ids)
        roast_map = shot_roast_levels or {}
        style_map = shot_style_ids or {}

        records = self._shots.list_machine_shots(install_id, machine_id, limit=max(1, int(history_limit)))
        observations: list[LocalGrinderObservation] = []
        for rec in records:
            if rec.shot_type != ShotType.ESPRESSO or rec.exclude_from_local_optimization:
                continue
            if rec.grinder_context_id != grinder_context_id:
                continue
            abs_grind = _absolute_grind_from_record(rec)
            if abs_grind is None or not rec.dose_observed:
                continue
            observations.append(
                LocalGrinderObservation(
                    grinder_context_id=grinder_context_id,
                    absolute_grind_setting=abs_grind,
                    dose_g=float(rec.dose_in_g),
                    observed_conductance=_shot_conductance_from_record(rec),
                    style_id=style_map.get(rec.shot_id),
                    profile_id=rec.profile_id,
                    roast_level=roast_map.get(rec.shot_id),
                    is_dialed_in_winner=(rec.shot_id in winner_set),
                    timestamp_ms=int(rec.timestamp),
                    excluded=rec.exclude_from_local_optimization,
                )
            )
        return observations

    def resolve_hydraulic_prior_for_shot(
        self,
        shot: ShotRecord,
        *,
        grinder_name: str | None = None,
        history_limit: int = 200,
    ) -> HydraulicPriorConfig:
        """Resolve per-grinder hydraulic slope for a live CPBO suggestion.

        Priority (zero-trust, local-overrides-prior):
          1. Local fitted per-grinder slope from this machine's own prior shots on `grinder_context_id`
          2. Verified catalog empirical slope (matched by `grinder_name` or `grinder_context_id`)
          3. Explicit calibrated `shot.microns_per_step` (skipped when `UNCALIBRATED` so a nominal
             placeholder never masks a verified catalog entry or wide uncalibrated prior)
          4. Catalog mechanical `microns_per_step`
          5. Conservative wide uncalibrated default (`0.08`, `prior_slope_std=0.25`)
        """
        catalog_entry = None
        if self._grinder_catalog is not None:
            for candidate_name in (grinder_name, shot.grinder_context_id):
                if candidate_name:
                    catalog_entry = self._grinder_catalog.resolve_by_name(candidate_name)
                    if catalog_entry is not None:
                        break

        explicit_microns: float | None = (
            None
            if shot.grinder_calibration_mode == GrinderCalibrationMode.UNCALIBRATED
            else float(shot.microns_per_step)
        )
        base_prior = resolve_grinder_hydraulic_slope(
            local_fitted_slope=None,
            user_microns_per_step=explicit_microns,
            catalog_entry=catalog_entry,
        )

        local_slope: float | None = None
        if shot.grinder_context_id:
            observations = self._collect_local_observations(
                install_id=shot.install_id,
                machine_id=shot.machine_id,
                grinder_context_id=shot.grinder_context_id,
                history_limit=history_limit,
            )
            if len(observations) >= 2:
                ws = estimate_local_grinder_warm_start(
                    observations,
                    grinder_context_id=shot.grinder_context_id,
                    grinder_step_direction=shot.grinder_step_direction,
                    profile_id=shot.profile_id,
                    prior_slope=base_prior.slope,
                    prior_slope_std=max(base_prior.prior_slope_std, 0.50),
                )
                local_slope = ws.estimated_grinder_slope

        resolved = resolve_grinder_hydraulic_slope(
            local_fitted_slope=local_slope,
            user_microns_per_step=explicit_microns,
            catalog_entry=catalog_entry,
        )
        return HydraulicPriorConfig(
            enabled=True,
            default_grinder_slope=resolved.slope,
            prior_slope_std=resolved.prior_slope_std,
        )

    def prepare_new_bag(
        self,
        *,
        install_id: str,
        machine_id: str,
        grinder_context_id: str,
        grinder_step_direction: GrinderStepDirection,
        grinder_name: str | None = None,
        microns_per_step: float | None = None,
        style_prior: BrewStylePrior | None = None,
        profile_id: str | None = None,
        roast_level: str | None = None,
        basket_size_g: float = 18.0,
        dose_margin_g: float = 2.0,
        grind_radius_steps: float = 25.0,
        max_grind_step_per_shot: float = 4.0,
        max_dose_step_per_shot_g: float = 1.0,
        winner_shot_ids: Sequence[str] = (),
        shot_roast_levels: Mapping[str, str] | None = None,
        shot_style_ids: Mapping[str, str] | None = None,
        history_limit: int = 500,
    ) -> NewBagCPBOPlan:
        """Build a local Shot-1 warm-start + safe wide CPBO domain strictly from local grinder shots."""
        observations = self._collect_local_observations(
            install_id=install_id,
            machine_id=machine_id,
            grinder_context_id=grinder_context_id,
            winner_shot_ids=winner_shot_ids,
            shot_roast_levels=shot_roast_levels,
            shot_style_ids=shot_style_ids,
            history_limit=history_limit,
        )

        catalog_entry = None
        if self._grinder_catalog is not None:
            for candidate_name in (grinder_name, grinder_context_id):
                if candidate_name:
                    catalog_entry = self._grinder_catalog.resolve_by_name(candidate_name)
                    if catalog_entry is not None:
                        break
        base_prior = resolve_grinder_hydraulic_slope(
            local_fitted_slope=None,
            user_microns_per_step=microns_per_step,
            catalog_entry=catalog_entry,
        )
        warm_start = estimate_local_grinder_warm_start(
            observations,
            grinder_context_id=grinder_context_id,
            grinder_step_direction=grinder_step_direction,
            style_prior=style_prior,
            profile_id=profile_id,
            roast_level=roast_level,
            basket_size_g=basket_size_g,
            dose_margin_g=dose_margin_g,
            prior_slope=base_prior.slope,
            prior_slope_std=max(base_prior.prior_slope_std, 0.50),
        )
        recipe_domain = RecipeDomain.for_basket(
            basket_size_g=basket_size_g,
            dose_margin_g=dose_margin_g,
            grind_radius_steps=grind_radius_steps,
        )
        trust_region_cfg = TrustRegionConfig.safe_wide_search(
            max_grind_step_per_shot=max_grind_step_per_shot,
            max_dose_step_per_shot_g=max_dose_step_per_shot_g,
        )
        resolved = resolve_grinder_hydraulic_slope(
            local_fitted_slope=warm_start.estimated_grinder_slope,
            user_microns_per_step=microns_per_step,
            catalog_entry=catalog_entry,
        )
        hydraulic_prior_cfg = HydraulicPriorConfig(
            enabled=True,
            default_grinder_slope=resolved.slope,
            prior_slope_std=resolved.prior_slope_std,
        )
        return NewBagCPBOPlan(
            warm_start=warm_start,
            recipe_domain=recipe_domain,
            trust_region_config=trust_region_cfg,
            hydraulic_prior_config=hydraulic_prior_cfg,
            resolved_slope=resolved,
        )
