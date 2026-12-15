"""Production Candidate A (`StackelbergPriorMeanOptimizer`) implementing `PreferentialOptimizerEngine`.

Replaces slow 3D ZeroMean Variational/MES CPBO in production with 2D `[grind, dose]`
Time-Aware Robust Kalman Hydraulics + Gauss-Hermite `V^{pi*}` Prior-Mean + Exact Newton-Laplace
Local Residual Preference GP (`domain/stackelberg_outer_core.py`):
  - Pure deterministic NumPy/math (zero PyTorch/GPyTorch/Monte Carlo MES degeneracy, < 1 ms/step).
  - Strictly 2D `[grind, dose]` (always locks `target_output_g` to anchor — 3D yield search removed).
  - Local user taste comparisons ALWAYS override the population `V^{pi*}` prior.
  - Gracefully falls back to pure Kalman Darcy prior + residual GP if `fv.bin` is absent.
"""
from __future__ import annotations

import json
import math
from typing import Sequence

from espresso_rl.domain.cpbo import (
    CPBO_MODEL_VERSION,
    AcquisitionDiagnostics,
    ComparisonMode,
    LocalOptimizationConvergedError,
    ModelRecommendation,
    OptimizationRun,
    OptimizerState,
    PhysicalShotStatus,
    PreferenceComparison,
    PreferenceLabel,
    PreferenceShot,
    RecipePoint,
    Suggestion,
    SuggestionComputation,
    TrustRegionDiagnostics,
    TrustRegionState,
    new_cpbo_id,
)
from espresso_rl.domain.cpbo_hydraulic_prior import compute_shot_conductance
from espresso_rl.domain.puck_hydraulics_kalman import GrinderHydraulicsPrior, KalmanHydraulicsConfig
from espresso_rl.domain.stackelberg_follower_value import FollowerValueSurfaceArtifact
from espresso_rl.domain.stackelberg_outer_core import (
    StackelbergComparison,
    StackelbergShotPoint,
    StackelbergStepConfig,
    run_stackelberg_2d_bo_step,
)
from espresso_rl.optimizers.cpbo_config import CPBOConfig, HydraulicPriorConfig
from espresso_rl.optimizers.cpbo_trust_region import (
    apply_per_shot_step_cap,
    resume_trust_region,
    trust_region_bounds,
    update_trust_region,
    validate_q_one,
)


def _validate_comparison_history(
    run: OptimizationRun,
    valid_shots: Sequence[PreferenceShot],
    comparisons: Sequence[PreferenceComparison],
    shot_by_id: dict[str, PreferenceShot],
) -> None:
    ordered = sorted(comparisons, key=lambda row: (row.created_at, row.comparison_id))
    incumbent_id = valid_shots[0].shot_id
    previous_id = valid_shots[0].shot_id
    seen_new_shots: set[str] = set()
    for row in ordered:
        if row.optimization_run_id != run.run_id:
            raise ValueError("comparison belongs to another run")
        if row.new_shot_id not in shot_by_id or row.anchor_shot_id not in shot_by_id:
            raise ValueError("comparison references an unknown shot")
        new_shot = shot_by_id[row.new_shot_id]
        anchor_shot = shot_by_id[row.anchor_shot_id]
        if new_shot.status != PhysicalShotStatus.VALID or anchor_shot.status != PhysicalShotStatus.VALID:
            raise ValueError("failed or aborted shots cannot create preference comparisons")
        if row.new_shot_id in seen_new_shots:
            raise ValueError("a physical shot cannot have two preference labels")
        expected_anchor = previous_id if row.comparison_mode == ComparisonMode.GLOBAL_PREVIOUS else incumbent_id
        if row.anchor_shot_id != expected_anchor:
            raise ValueError("comparison orientation or anchor history is invalid")
        if new_shot.sequence_number <= anchor_shot.sequence_number:
            raise ValueError("new shot must occur after its anchor")
        seen_new_shots.add(row.new_shot_id)
        previous_id = row.new_shot_id
        if row.anchor_shot_id == incumbent_id and row.label == PreferenceLabel.NEW_BETTER:
            incumbent_id = row.new_shot_id


def _validate_run_data(
    run: OptimizationRun,
    recipes: Sequence[RecipePoint],
    shots: Sequence[PreferenceShot],
    comparisons: Sequence[PreferenceComparison],
    state: OptimizerState,
) -> tuple[list[PreferenceShot], dict[str, RecipePoint], dict[str, PreferenceShot]]:
    if state.optimization_run_id != run.run_id:
        raise ValueError("optimizer state belongs to another run")
    recipe_by_id = {recipe.recipe_id: recipe for recipe in recipes}
    shot_by_id = {shot.shot_id: shot for shot in shots}
    if len(recipe_by_id) != len(recipes) or len(shot_by_id) != len(shots):
        raise ValueError("duplicate recipe or shot identifiers were loaded")
    if any(recipe.optimization_run_id != run.run_id for recipe in recipes):
        raise ValueError("recipe belongs to another optimization run")
    if any(shot.optimization_run_id != run.run_id for shot in shots):
        raise ValueError("shot belongs to another optimization run")
    if any(shot.recipe_id not in recipe_by_id for shot in shots):
        raise ValueError("shot references an unknown recipe")
    for shot in shots:
        observed = shot.observed_recipe
        if observed is None:
            if not recipe_by_id[shot.recipe_id].inside_search_space:
                raise ValueError("out-of-space shot is missing its observed recipe")
            continue
        canonical = RecipePoint.observe(
            run.run_id,
            run.recipe_space,
            observed.grind_size,
            observed.dose_g,
            observed.target_output_g,
            created_at=recipe_by_id[shot.recipe_id].created_at,
        )
        if canonical.recipe_id != shot.recipe_id:
            raise ValueError("shot recipe differs from its observed recipe")
    valid_shots = sorted(
        (shot for shot in shots if shot.status == PhysicalShotStatus.VALID),
        key=lambda shot: shot.sequence_number,
    )
    if not valid_shots:
        raise ValueError("optimization run has no valid physical shot")
    if len({shot.sequence_number for shot in shots}) != len(shots):
        raise ValueError("shot sequence numbers must be unique within a run")
    _validate_comparison_history(run, valid_shots, comparisons, shot_by_id)
    for identifier in (state.previous_valid_shot_id, state.incumbent_shot_id):
        if identifier is not None and (
            identifier not in shot_by_id
            or shot_by_id[identifier].status != PhysicalShotStatus.VALID
        ):
            raise ValueError("optimizer state references a missing or invalid shot")
    return valid_shots, recipe_by_id, shot_by_id


def _extract_shot_log_g0(shot: PreferenceShot) -> tuple[bool, float]:
    """Extract canonical Darcy-Forchheimer `log(G_0)` (or conductance fallback) from a `PreferenceShot`."""
    meta = shot.metadata or {}
    raw_lg = meta.get("observed_log_g0")
    if isinstance(raw_lg, (int, float)) and not isinstance(raw_lg, bool) and math.isfinite(float(raw_lg)):
        lg = float(raw_lg)
        if -2.7 <= lg <= 3.1:
            return True, lg
    if shot.trace_features is not None and shot.trace_feature_names:
        by_name = dict(zip(shot.trace_feature_names, shot.trace_features))
        p = by_name.get("mean_pressure_bar")
        q = by_name.get("mean_beverage_flow_g_s")
        if p is not None and q is not None and p >= 0.15 and q > 0.05:
            phi = float(p) / math.sqrt(max(float(p), 0.0) + 1.0)
            if phi > 1e-6:
                g = float(q) / phi
                if 0.02 < g <= 14.0:
                    return True, float(math.log(g))
    raw_g = meta.get("observed_conductance")
    if isinstance(raw_g, (int, float)) and not isinstance(raw_g, bool):
        g = float(raw_g)
        if 0.02 < g <= 14.0:
            return True, float(math.log(g))
    p_m = meta.get("mean_pressure_bar")
    q_m = meta.get("mean_beverage_flow_g_s")
    if (
        isinstance(p_m, (int, float))
        and isinstance(q_m, (int, float))
        and not isinstance(p_m, bool)
        and not isinstance(q_m, bool)
    ):
        g_opt = compute_shot_conductance(float(q_m), float(p_m))
        if g_opt is not None and g_opt > 0.02:
            return True, float(math.log(g_opt))
    return False, -0.25


class StackelbergPriorMeanOptimizer:
    """Production Candidate A 2D `[grind, dose]` engine implementing `PreferentialOptimizerEngine`."""

    def __init__(
        self,
        config: CPBOConfig,
        *,
        follower_value: FollowerValueSurfaceArtifact | None = None,
    ) -> None:
        self.config = config
        self.follower_value = follower_value
        validate_q_one()

    def _validate_configuration_version(self, run: OptimizationRun, state: OptimizerState) -> None:
        expected = self.config.effective_configuration_version
        if run.configuration_version != expected:
            raise ValueError("optimization run configuration version does not match optimizer config")
        if state.configuration_version != expected:
            raise ValueError("optimizer state configuration version does not match optimizer config")

    def suggest(
        self,
        *,
        run: OptimizationRun,
        recipes: Sequence[RecipePoint],
        shots: Sequence[PreferenceShot],
        comparisons: Sequence[PreferenceComparison],
        state: OptimizerState,
        now: int,
        hydraulic_prior_override: HydraulicPriorConfig | None = None,
    ) -> SuggestionComputation:
        self._validate_configuration_version(run, state)
        if (
            run.comparison_mode == ComparisonMode.BEST_INCUMBENT
            and state.trust_region_state.locally_converged
        ):
            raise LocalOptimizationConvergedError(
                "local CPBO converged; resume exploration before requesting another suggestion"
            )
        valid_shots, recipe_by_id, shot_by_id = _validate_run_data(
            run,
            recipes,
            shots,
            comparisons,
            state,
        )
        if state.pending_recipe_id is not None:
            raise ValueError("an unresolved CPBO suggestion already exists")
        anchor_shot_id = (
            state.previous_valid_shot_id
            if run.comparison_mode == ComparisonMode.GLOBAL_PREVIOUS
            else state.incumbent_shot_id
        )
        if anchor_shot_id is None:
            raise ValueError("CPBO requires a valid baseline shot before suggesting")
        anchor_shot = shot_by_id[anchor_shot_id]
        anchor_recipe = recipe_by_id[anchor_shot.recipe_id]

        # Chronological shot points for the Time-Aware Robust Kalman Hydraulics Filter.
        ordered_shots = sorted(valid_shots, key=lambda s: (s.sequence_number, s.started_at, s.shot_id))
        shot_idx_by_id = {s.shot_id: idx for idx, s in enumerate(ordered_shots)}
        anchor_idx = shot_idx_by_id[anchor_shot_id]

        stack_points: list[StackelbergShotPoint] = []
        distinct_grinds: set[float] = set()
        for s in ordered_shots:
            rec = recipe_by_id[s.recipe_id]
            has_lg, obs_lg = _extract_shot_log_g0(s)
            ts = float(s.completed_at if s.completed_at is not None else s.started_at)
            stack_points.append(
                StackelbergShotPoint(
                    grind_step=float(rec.grind_size),
                    dose_g=float(rec.dose_g),
                    target_yield_g=float(rec.target_output_g),
                    timestamp_s=ts,
                    has_observed_log_g0=has_lg,
                    observed_log_g0=obs_lg,
                )
            )
            distinct_grinds.add(round(float(rec.grind_size), 3))

        stack_comps = [
            StackelbergComparison(
                new_idx=shot_idx_by_id[c.new_shot_id],
                anchor_idx=shot_idx_by_id[c.anchor_shot_id],
                label=c.label,
            )
            for c in comparisons
            if c.new_shot_id in shot_idx_by_id and c.anchor_shot_id in shot_idx_by_id
        ]

        # Respect trust-region bounds & per-shot physical step caps (strictly 2D [grind, dose]!).
        full_domain = run.comparison_mode == ComparisonMode.GLOBAL_PREVIOUS
        if full_domain:
            lower_bounds = (0.0, 0.0, anchor_recipe.normalized_x[2])
            upper_bounds = (1.0, 1.0, anchor_recipe.normalized_x[2])
        else:
            lower_bounds, upper_bounds = trust_region_bounds(
                state.trust_region_state,
                (1.0, 1.0, 1.0),
                self.config.trust_region,
            )
        lower_bounds, upper_bounds = apply_per_shot_step_cap(
            lower_bounds,
            upper_bounds,
            anchor_normalized_x=anchor_recipe.normalized_x,
            recipe_space=run.recipe_space,
            config=self.config.trust_region,
            grinder_slope_calibrated=(len(distinct_grinds) >= 2),
        )
        locked_y = float(min(1.0, max(0.0, anchor_recipe.normalized_x[2])))
        lower_bounds = (lower_bounds[0], lower_bounds[1], locked_y)
        upper_bounds = (upper_bounds[0], upper_bounds[1], locked_y)

        # Convert normalized fineness/dose trust-region + step-cap bounds into physical grind/dose box,
        # honoring GrinderStepDirection (HIGHER_IS_COARSER inverts fineness <-> physical grind step!).
        g_space = run.recipe_space.grind
        d_space = run.recipe_space.dose
        g_a, tr_d_lo, _ = run.recipe_space.inverse_recipe(lower_bounds, quantize=False)
        g_b, tr_d_hi, _ = run.recipe_space.inverse_recipe(upper_bounds, quantize=False)
        tr_g_lo = min(g_a, g_b)
        tr_g_hi = max(g_a, g_b)
        if tr_g_hi - tr_g_lo < 1e-6:
            tr_g_lo = g_space.physical_min
            tr_g_hi = g_space.physical_max
        if tr_d_hi - tr_d_lo < 1e-6:
            tr_d_lo = d_space.physical_min
            tr_d_hi = d_space.physical_max

        hp_cfg = hydraulic_prior_override if hydraulic_prior_override is not None else self.config.hydraulic_prior
        grinder_prior = GrinderHydraulicsPrior(
            beta_g_mean=float(hp_cfg.default_grinder_slope),
            beta_g_std=float(hp_cfg.prior_slope_std),
            beta_d_mean=float(hp_cfg.dose_conductance_slope),
            beta_g_min=float(hp_cfg.min_grinder_slope),
            beta_g_max=float(hp_cfg.max_grinder_slope),
        )
        step_cap_uncal = max(
            float(g_space.resolution),
            max(abs(tr_g_hi - anchor_recipe.grind_size), abs(anchor_recipe.grind_size - tr_g_lo)),
        )
        dose_cap = max(
            float(d_space.resolution),
            max(abs(tr_d_hi - anchor_recipe.dose_g), abs(anchor_recipe.dose_g - tr_d_lo)),
        )

        step_cfg = StackelbergStepConfig(
            grind_min=float(max(g_space.physical_min, tr_g_lo)),
            grind_max=float(min(g_space.physical_max, tr_g_hi)),
            grind_resolution=float(g_space.resolution),
            dose_min_g=float(max(d_space.physical_min, tr_d_lo)),
            dose_max_g=float(min(d_space.physical_max, tr_d_hi)),
            dose_resolution_g=float(d_space.resolution),
            step_direction=run.recipe_space.grinder_step_direction,
            max_grind_step_uncalibrated=step_cap_uncal,
            max_grind_step_calibrated=step_cap_uncal,
            max_dose_step_g=dose_cap,
            gp_noise_sigma=max(0.08, float(self.config.model.sigma_pref)),
            gp_jnd_gamma=max(0.02, min(0.25, float(self.config.model.initial_gamma) * 0.35)),
        )
        res = run_stackelberg_2d_bo_step(
            points=stack_points,
            comparisons=stack_comps,
            anchor_index=anchor_idx,
            config=step_cfg,
            style_prior=run.context.style_prior,
            follower_value=self.follower_value,
            grinder_prior=grinder_prior,
            kalman_config=KalmanHydraulicsConfig(
                obs_noise_std=float(hp_cfg.observation_noise_std),
                reference_dose_g=18.0,
            ),
            query_timestamp_s=float(now),
        )

        selected_recipe = RecipePoint.create(
            run.run_id,
            run.recipe_space,
            res.next_grind_step,
            res.next_dose_g,
            anchor_recipe.target_output_g,
            created_at=now,
        )

        warnings: list[str] = []
        if not res.used_follower_value:
            warnings.append("stackelberg_follower_value_unavailable_using_darcy_fallback")
        if res.prep_outlier_count > 0:
            warnings.append(f"kalman_prep_outliers_downweighted:{res.prep_outlier_count}")

        acquisition = AcquisitionDiagnostics(
            acquisition_value=max(0.0, float(res.acquisition_value)),
            unclipped_acquisition_value=max(0.0, float(res.acquisition_value)),
            outcome_probabilities=res.outcome_probabilities,
            learned_gamma=float(step_cfg.gp_jnd_gamma),
            kernel_weights={"raw": 0.0, "physics": 1.0, "trace": 0.0},
            raw_kernel_lengthscales=(1.0, 1.0, 1.0),
            physics_kernel_lengthscales=(step_cfg.gp_lengthscale_log_g, step_cfg.gp_lengthscale_dose),
            trace_kernel_enabled=False,
            fit_warnings=tuple(warnings),
            maximum_strategy="direct_max_samples",
            truncation_fallback_count=0,
            random_seed=state.random_seed + state.iteration * 101,
            trace_kernel_lengthscales=(),
        )
        trust_diagnostics = TrustRegionDiagnostics(
            length=state.trust_region_state.length,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            success_count=state.trust_region_state.success_count,
            failure_count=state.trust_region_state.failure_count,
            restart_pending=state.trust_region_state.restart_pending,
            full_domain_proposal=full_domain,
            locally_converged=state.trust_region_state.locally_converged,
            last_transition_action=(
                state.trust_region_state.transitions[-1].action
                if state.trust_region_state.transitions
                else None
            ),
        )
        suggestion = Suggestion(
            suggestion_id=new_cpbo_id("suggestion"),
            optimization_run_id=run.run_id,
            recipe=selected_recipe,
            anchor_shot_id=anchor_shot_id,
            comparison_mode=run.comparison_mode,
            acquisition=acquisition,
            trust_region=trust_diagnostics,
            model_version=CPBO_MODEL_VERSION,
            iteration=state.iteration + 1,
            created_at=now,
        )
        checkpoint = json.dumps(
            {
                "engine": "stackelberg_prior_mean_2d_v1",
                "kalman_theta0": round(res.kalman_theta0, 5),
                "kalman_beta_g": round(res.kalman_beta_g, 5),
                "kalman_beta_d": round(res.kalman_beta_d, 5),
                "used_follower_value": res.used_follower_value,
                "prep_outlier_count": res.prep_outlier_count,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return SuggestionComputation(
            suggestion=suggestion,
            model_checkpoint=checkpoint,
            trace_model_checkpoint=None,
        )

    def recommend_evaluated(
        self,
        *,
        run: OptimizationRun,
        recipes: Sequence[RecipePoint],
        shots: Sequence[PreferenceShot],
        comparisons: Sequence[PreferenceComparison],
        state: OptimizerState,
    ) -> ModelRecommendation:
        self._validate_configuration_version(run, state)
        valid_shots, recipe_by_id, shot_by_id = _validate_run_data(
            run,
            recipes,
            shots,
            comparisons,
            state,
        )
        if state.incumbent_shot_id is not None and state.incumbent_shot_id in shot_by_id:
            incumbent = shot_by_id[state.incumbent_shot_id]
            incumbent_recipe = recipe_by_id[incumbent.recipe_id]
            if incumbent_recipe.inside_search_space:
                return ModelRecommendation(
                    optimization_run_id=run.run_id,
                    recipe=incumbent_recipe,
                    source="direct_incumbent",
                    directly_established=True,
                    incumbent_shot_id=incumbent.shot_id,
                )

        # Fallback: pick evaluated valid shot inside search space with highest win-loss score.
        wins: dict[str, int] = {s.shot_id: 0 for s in valid_shots}
        for c in comparisons:
            if c.label == PreferenceLabel.NEW_BETTER and c.new_shot_id in wins:
                wins[c.new_shot_id] += 1
            elif c.label == PreferenceLabel.ANCHOR_BETTER and c.anchor_shot_id in wins:
                wins[c.anchor_shot_id] += 1
        feasible = [s for s in valid_shots if recipe_by_id[s.recipe_id].inside_search_space]
        if not feasible:
            raise ValueError("optimization run has no evaluated recipe inside the search space")
        best_shot = max(feasible, key=lambda s: (wins.get(s.shot_id, 0), s.sequence_number))
        return ModelRecommendation(
            optimization_run_id=run.run_id,
            recipe=recipe_by_id[best_shot.recipe_id],
            source="maximum_posterior_mean_evaluated_recipe",
            directly_established=False,
            incumbent_shot_id=state.incumbent_shot_id,
        )

    def update_trust_region_state(
        self,
        state: TrustRegionState,
        label: PreferenceLabel,
        *,
        candidate_center: tuple[float, float, float],
    ) -> TrustRegionState:
        return update_trust_region(
            state,
            label,
            candidate_center=candidate_center,
            config=self.config.trust_region,
        )

    def resume_trust_region_state(
        self,
        state: TrustRegionState,
        *,
        center: tuple[float, float, float],
        after_comparison_id: str | None,
        incumbent_shot_id: str,
        created_at: int,
        control_event_id: str | None = None,
    ) -> TrustRegionState:
        return resume_trust_region(
            state,
            center=center,
            config=self.config.trust_region,
            after_comparison_id=after_comparison_id,
            incumbent_shot_id=incumbent_shot_id,
            created_at=created_at,
            control_event_id=control_event_id,
        )
