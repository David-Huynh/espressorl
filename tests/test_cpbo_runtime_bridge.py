from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from espresso_rl.adapters.sqlite_repositories import (
    SQLitePreferentialOptimizationRepository,
    SQLiteStore,
)
from espresso_rl.application.cpbo_runtime import CPBORuntimeBridge, strict_context_from_shot
from espresso_rl.application.preference_optimization import (
    ConsecutivePreferenceOptimizationService,
)
from espresso_rl.application.upload_payloads import recommendation_upload_payload
from espresso_rl.application.upload_validation import validate_upload_payload
from espresso_rl.domain.cpbo import (
    AcquisitionDiagnostics,
    ComparisonMode,
    ModelRecommendation,
    PhysicalShotStatus,
    PreferenceLabel,
    RecipeDomain,
    RecipeParameter,
    RecipePoint,
    RecipeSpace,
    Suggestion,
    SuggestionComputation,
    TrustRegionDiagnostics,
)
from espresso_rl.domain.events import (
    MachineStateEvent,
    OptimizerSettingsEvent,
    OptimizerControlEvent,
    PreferenceFeedbackEvent,
)
from espresso_rl.domain.models import (
    GrinderCalibrationMode,
    GrinderStepDirection,
    MachineState,
    Recipe,
    ShotRecord,
)
from espresso_rl.domain.taste_goal import TasteGoal
from espresso_rl.optimizers.cpbo_config import TrustRegionConfig
from espresso_rl.optimizers.cpbo_trust_region import update_trust_region


class _ShotRepository:
    def __init__(self) -> None:
        self.rows: dict[str, ShotRecord] = {}

    def get(self, shot_id: str) -> ShotRecord | None:
        return self.rows.get(shot_id)

    def list_recent(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None = None,
        limit: int = 200,
        grinder_context_id: str | None = None,
    ) -> list[ShotRecord]:
        matching = [
            shot
            for shot in self.rows.values()
            if shot.install_id == install_id
            and shot.machine_id == machine_id
            and shot.bean_context_id == bean_context_id
            and shot.grinder_context_id == grinder_context_id
        ]
        return sorted(matching, key=lambda shot: (shot.timestamp, shot.shot_id))[-limit:]


class _Engine:
    def __init__(self, grinds: list[float]) -> None:
        self.grinds = list(grinds)

    def suggest(self, *, run, recipes, shots, comparisons, state, now):
        anchor = (
            state.previous_valid_shot_id
            if run.comparison_mode == ComparisonMode.GLOBAL_PREVIOUS
            else state.incumbent_shot_id
        )
        recipe = RecipePoint.create(
            run.run_id,
            run.recipe_space,
            self.grinds.pop(0),
            18.0,
            36.0,
            created_at=now,
        )
        suggestion = Suggestion(
            suggestion_id=f"suggestion_{state.iteration + 1}",
            optimization_run_id=run.run_id,
            recipe=recipe,
            anchor_shot_id=anchor,
            comparison_mode=run.comparison_mode,
            acquisition=AcquisitionDiagnostics(
                acquisition_value=0.2,
                unclipped_acquisition_value=0.2,
                outcome_probabilities={
                    "new_better": 0.45,
                    "tie": 0.10,
                    "anchor_better": 0.45,
                },
                learned_gamma=0.2,
                kernel_weights={"raw": 0.8, "physics": 0.2, "trace": 0.0},
                raw_kernel_lengthscales=(1.0, 1.0, 1.0),
                physics_kernel_lengthscales=(1.0,),
                trace_kernel_enabled=False,
                fit_warnings=(),
                maximum_strategy="paper_gumbel",
                truncation_fallback_count=0,
            ),
            trust_region=TrustRegionDiagnostics(
                length=state.trust_region_state.length,
                lower_bounds=(0.0, 0.0, 0.0),
                upper_bounds=(1.0, 1.0, 1.0),
                success_count=state.trust_region_state.success_count,
                failure_count=state.trust_region_state.failure_count,
                restart_pending=state.trust_region_state.restart_pending,
                full_domain_proposal=False,
            ),
            model_version="test_cpbo",
            iteration=state.iteration + 1,
            created_at=now,
        )
        return SuggestionComputation(suggestion, '{"model":"safe"}', None)

    def recommend_evaluated(self, *, run, recipes, shots, comparisons, state):
        shot_id = state.incumbent_shot_id or state.previous_valid_shot_id
        shot = next(row for row in shots if row.shot_id == shot_id)
        recipe = next(row for row in recipes if row.recipe_id == shot.recipe_id)
        return ModelRecommendation(run.run_id, recipe, "test", True, shot_id)

    def update_trust_region_state(self, state, label, *, candidate_center):
        return update_trust_region(
            state,
            label,
            candidate_center=candidate_center,
            config=TrustRegionConfig(),
        )


class CPBORuntimeBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.store = SQLiteStore(Path(self.temp.name) / "runtime.db")
        self.repository = SQLitePreferentialOptimizationRepository(self.store)
        self.shots = _ShotRepository()
        self.recommendations = []
        self.clock_value = 1_700_000_000

    def tearDown(self) -> None:
        self.store.close()
        self.temp.cleanup()

    def bridge(self, grinds: list[float], comparison_sink=None) -> CPBORuntimeBridge:
        service = ConsecutivePreferenceOptimizationService(
            self.repository,
            _Engine(grinds),
            _recipe_space,
            random_seed=7,
            clock=self.clock,
        )
        return CPBORuntimeBridge(
            service,
            self.shots,
            self.recommendations.append,
            strict_context_from_shot,
            comparison_sink,
            comparison_mode=ComparisonMode.BEST_INCUMBENT,
        )

    def clock(self) -> int:
        self.clock_value += 1
        return self.clock_value

    def test_baseline_candidate_and_preference_advance_without_numeric_rating(self) -> None:
        uploaded_comparisons = []
        bridge = self.bridge([6.0, 7.0], uploaded_comparisons.append)
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline

        baseline_outcome = bridge.handle_shot(baseline)

        self.assertIsNotNone(baseline_outcome.recommendation)
        first = baseline_outcome.recommendation
        self.assertTrue(first.preference_feedback_required)
        self.assertEqual(first.comparison_anchor_shot_id, "baseline")
        self.assertEqual(first.projected_relative_step_from_reference, 6.0)
        self.assertTrue(validate_upload_payload(recommendation_upload_payload(first)).ok)

        candidate = _shot("candidate", grind=6.0)
        self.shots.rows[candidate.shot_id] = candidate
        candidate_outcome = bridge.handle_shot(candidate)
        self.assertTrue(candidate_outcome.awaiting_preference)
        self.assertIsNone(candidate_outcome.recommendation)
        self.assertIsNotNone(candidate_outcome.preference_request)
        self.assertEqual(candidate_outcome.preference_request.new_shot_id, "candidate")
        self.assertEqual(candidate_outcome.preference_request.anchor_shot_id, "baseline")
        self.assertEqual(
            candidate_outcome.preference_request.comparison_mode,
            ComparisonMode.BEST_INCUMBENT,
        )
        replayed_candidate = bridge.handle_shot(candidate)
        self.assertEqual(replayed_candidate.skipped_reason, "shot_already_processed")
        self.assertEqual(
            replayed_candidate.preference_request,
            candidate_outcome.preference_request,
        )

        next_recommendation = bridge.handle_preference(
            PreferenceFeedbackEvent(
                optimization_run_id=first.optimization_run_id,
                new_shot_id="candidate",
                anchor_shot_id="baseline",
                label=PreferenceLabel.ANCHOR_BETTER,
                comparison_mode=ComparisonMode.BEST_INCUMBENT,
                install_id="install",
                machine_id="gaggimate:AA_BB",
                timestamp=200,
            )
        )

        comparisons = self.repository.list_comparisons(first.optimization_run_id)
        self.assertEqual([row.label for row in comparisons], [PreferenceLabel.ANCHOR_BETTER])
        self.assertEqual(len(uploaded_comparisons), 1)
        self.assertEqual(uploaded_comparisons[0].new_shot_id, "candidate")
        self.assertEqual(uploaded_comparisons[0].anchor_shot_id, "baseline")
        self.assertEqual(uploaded_comparisons[0].label, "anchor_better")
        self.assertEqual(uploaded_comparisons[0].taste_goal, TasteGoal.balanced())
        self.assertEqual(next_recommendation.comparison_anchor_shot_id, "baseline")
        self.assertEqual(next_recommendation.projected_relative_step_from_reference, 7.0)

    def test_reported_recipe_outside_search_is_kept_as_the_next_baseline(self):
        bridge = self.bridge([6.0, 8.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        candidate = _shot("candidate", grind=6.0)
        self.shots.rows[candidate.shot_id] = candidate
        bridge.handle_shot(candidate)
        # User reports using a different grind and 24 g in a 14-22 g search.
        corrected = _shot("candidate", grind=7.0, dose_observed=False,
                          dose_target_g=24.0, dose_target_confirmed=True)
        corrected.dose_in_g = 24.0
        self.shots.rows[corrected.shot_id] = corrected
        self.assertTrue(bridge.handle_shot_correction(corrected).awaiting_preference)
        stored = self.repository.get_recipe(self.repository.get_shot("candidate").recipe_id)
        self.assertEqual(stored.dose_g, 24.0)
        self.assertEqual(stored.grind_size, 7.0)
        self.assertFalse(stored.inside_search_space)
        next_rec = bridge.handle_preference(PreferenceFeedbackEvent(
            optimization_run_id=first.optimization_run_id, new_shot_id="candidate", anchor_shot_id="baseline",
            label=PreferenceLabel.ANCHOR_BETTER, comparison_mode=ComparisonMode.BEST_INCUMBENT,
            install_id="install", machine_id="gaggimate:AA_BB", timestamp=200))
        self.assertEqual(next_rec.projected_relative_step_from_reference, 8.0)
        self.assertEqual(next_rec.grind_delta_steps_from_current, 1.0)
        self.assertLessEqual(next_rec.next_dose_g, 22.0)
        self.assertEqual(self.repository.get_recipe(self.repository.get_shot("candidate").recipe_id).dose_g, 24.0)

    def test_recommendation_includes_absolute_grinder_transition(self) -> None:
        bridge = self.bridge([6.0])
        baseline = _shot(
            "baseline",
            grind=5.0,
            grinder_calibration_mode=GrinderCalibrationMode.ABSOLUTE_DISPLAY_CALIBRATED,
            current_absolute_step=42.0,
            absolute_reference_step=37.0,
        )
        self.shots.rows[baseline.shot_id] = baseline

        recommendation = bridge.handle_shot(baseline).recommendation

        self.assertIsNotNone(recommendation)
        self.assertEqual(recommendation.current_absolute_step, 42.0)
        self.assertEqual(recommendation.absolute_reference_step, 37.0)
        self.assertEqual(recommendation.projected_absolute_step, 43.0)
        self.assertEqual(
            recommendation.grinder_calibration_mode,
            GrinderCalibrationMode.ABSOLUTE_DISPLAY_CALIBRATED,
        )

    def test_preference_cannot_cross_taste_goal_contexts(self) -> None:
        goal = TasteGoal.custom({"sweet": "high", "bitter": "low"})
        bridge = self.bridge([6.0, 7.0])
        baseline = _shot("baseline", grind=5.0, taste_goal=goal)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        candidate = _shot("candidate", grind=6.0, taste_goal=goal)
        self.shots.rows[candidate.shot_id] = candidate
        bridge.handle_shot(candidate)

        with self.assertRaisesRegex(ValueError, "taste goal"):
            bridge.handle_preference(
                PreferenceFeedbackEvent(
                    optimization_run_id=first.optimization_run_id,
                    new_shot_id="candidate",
                    anchor_shot_id="baseline",
                    label=PreferenceLabel.NEW_BETTER,
                    comparison_mode=ComparisonMode.BEST_INCUMBENT,
                    install_id="install",
                    machine_id="gaggimate:AA_BB",
                    timestamp=200,
                    taste_goal=TasteGoal.balanced(),
                )
            )
        self.assertEqual(self.repository.list_comparisons(first.optimization_run_id), [])

    def test_unknown_recipe_control_is_not_fabricated(self) -> None:
        bridge = self.bridge([6.0])
        shot = _shot("unknown", grind=None)
        self.shots.rows[shot.shot_id] = shot

        outcome = bridge.handle_shot(shot)

        self.assertEqual(outcome.skipped_reason, "recipe_controls_not_fully_known")
        self.assertEqual(self.recommendations, [])

    def test_confirmed_dose_target_allows_cpbo_without_a_measured_dose(self) -> None:
        bridge = self.bridge([6.0, 7.0])
        shot = _shot(
            "manual-dose",
            grind=5.0,
            dose_observed=False,
            dose_target_g=18.0,
            dose_target_confirmed=True,
        )
        self.shots.rows[shot.shot_id] = shot

        outcome = bridge.handle_shot(shot)

        self.assertIsNotNone(outcome.recommendation)
        stored = self.repository.get_shot("manual-dose")
        recipe = self.repository.get_recipe(stored.recipe_id)
        self.assertEqual(recipe.dose_g, 18.0)
        self.assertFalse(stored.metadata["dose_measured"])

        candidate = _shot(
            "manual-dose-candidate",
            grind=6.0,
            dose_observed=False,
            dose_target_g=18.0,
            dose_target_confirmed=True,
        )
        self.shots.rows[candidate.shot_id] = candidate
        candidate_outcome = bridge.handle_shot(candidate)
        self.assertTrue(candidate_outcome.awaiting_preference)

    def test_unconfirmed_manual_dose_is_not_a_cpbo_recipe_coordinate(self) -> None:
        bridge = self.bridge([6.0])
        shot = _shot(
            "unconfirmed-dose",
            grind=5.0,
            dose_observed=False,
            dose_target_g=18.0,
            dose_target_confirmed=False,
        )

        outcome = bridge.handle_shot(shot)

        self.assertEqual(outcome.skipped_reason, "recipe_controls_not_fully_known")

    def test_unmeasured_dose_without_an_explicit_target_is_not_fabricated(self) -> None:
        bridge = self.bridge([6.0])
        shot = _shot(
            "unknown-dose",
            grind=5.0,
            dose_observed=False,
            dose_target_g=None,
        )
        self.shots.rows[shot.shot_id] = shot

        outcome = bridge.handle_shot(shot)

        self.assertEqual(outcome.skipped_reason, "recipe_controls_not_fully_known")
        self.assertEqual(self.recommendations, [])

    def test_machine_failure_is_not_stored_as_tie(self) -> None:
        bridge = self.bridge([6.0, 7.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        failed = _shot("failed", grind=6.0, shot_end_state="machine_failure")
        self.shots.rows[failed.shot_id] = failed

        outcome = bridge.handle_shot(failed)

        self.assertIsNotNone(outcome.recommendation)
        self.assertEqual(self.repository.list_comparisons(first.optimization_run_id), [])
        self.assertEqual(
            self.repository.get_shot("failed").status.value,
            "machine_failure",
        )

    def test_new_shot_does_not_replace_an_unanswered_comparison(self) -> None:
        bridge = self.bridge([6.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        candidate = _shot("candidate", grind=6.0)
        self.shots.rows[candidate.shot_id] = candidate
        bridge.handle_shot(candidate)
        extra = _shot("extra", grind=7.0)
        self.shots.rows[extra.shot_id] = extra

        outcome = bridge.handle_shot(extra)

        self.assertTrue(outcome.awaiting_preference)
        self.assertEqual(outcome.skipped_reason, "preference_feedback_pending")
        self.assertIsNone(self.repository.get_shot("extra"))
        state = self.repository.get_state(first.optimization_run_id)
        self.assertEqual(state.pending_shot_id, "candidate")
        self.assertEqual(state.previous_valid_shot_id, "baseline")

    def test_profile_content_hash_does_not_split_a_stable_profile_id(self) -> None:
        first = _shot("first", grind=5.0, raw_profile_hash="a" * 64)
        changed = _shot("changed", grind=5.0, raw_profile_hash="b" * 64)
        self.assertEqual(
            strict_context_from_shot(first).fingerprint,
            strict_context_from_shot(changed).fingerprint,
        )
        self.assertIsNone(strict_context_from_shot(first).raw_profile_hash)

    def test_profile_content_hash_separates_hash_only_profile_contexts(self) -> None:
        first = _shot(
            "first",
            grind=5.0,
            raw_profile_hash="a" * 64,
            profile_id=None,
        )
        changed = _shot(
            "changed",
            grind=5.0,
            raw_profile_hash="b" * 64,
            profile_id=None,
        )
        self.assertNotEqual(
            strict_context_from_shot(first).fingerprint,
            strict_context_from_shot(changed).fingerprint,
        )

    def test_corrected_compared_recipe_preserves_label_and_replaces_recommendation(self) -> None:
        bridge = self.bridge([6.0, 7.0, 8.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        candidate = _shot("candidate", grind=6.0)
        self.shots.rows[candidate.shot_id] = candidate
        bridge.handle_shot(candidate)
        bridge.handle_preference(
            PreferenceFeedbackEvent(
                optimization_run_id=first.optimization_run_id,
                new_shot_id="candidate",
                anchor_shot_id="baseline",
                label=PreferenceLabel.ANCHOR_BETTER,
                comparison_mode=ComparisonMode.BEST_INCUMBENT,
                install_id="install",
                machine_id="gaggimate:AA_BB",
                timestamp=200,
            )
        )
        corrected = _shot("baseline", grind=4.0)
        self.shots.rows[corrected.shot_id] = corrected

        active_state = MachineStateEvent(
            install_id="install",
            machine_id="gaggimate:AA_BB",
            machine_adapter="gaggimate",
            timestamp=300,
            state=MachineState.IDLE,
            bean_context_id="bean",
            grinder_context_id="grinder",
            taste_goal=TasteGoal.balanced(),
            grinder_calibration_mode=GrinderCalibrationMode.ABSOLUTE_DISPLAY_CALIBRATED,
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_FINER,
            relative_grind_steps_from_reference=0.0,
            microns_per_step=10.0,
            current_absolute_step=19.0,
            absolute_reference_step=19.0,
            dose_in_g=18.0,
            target_yield_g=36.0,
            profile_id="profile",
        )

        outcome = bridge.handle_shot_correction(corrected, active_state)

        self.assertIsNotNone(outcome.recommendation)
        self.assertEqual(outcome.recommendation.projected_relative_step_from_reference, 8.0)
        self.assertEqual(outcome.recommendation.grind_delta_steps_from_current, 8.0)
        self.assertEqual(outcome.recommendation.current_absolute_step, 19.0)
        self.assertEqual(outcome.recommendation.projected_absolute_step, 27.0)
        comparisons = self.repository.list_comparisons(first.optimization_run_id)
        self.assertEqual(len(comparisons), 1)
        self.assertEqual(comparisons[0].label, PreferenceLabel.ANCHOR_BETTER)
        stored_shot = self.repository.get_shot("baseline")
        stored_recipe = self.repository.get_recipe(stored_shot.recipe_id)
        self.assertEqual(stored_recipe.grind_size, 4.0)

    def test_correcting_unanswered_candidate_keeps_single_pending_comparison(self) -> None:
        bridge = self.bridge([6.0, 8.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        candidate = _shot("candidate", grind=6.0)
        self.shots.rows[candidate.shot_id] = candidate
        bridge.handle_shot(candidate)
        corrected = _shot("candidate", grind=7.0)
        self.shots.rows[corrected.shot_id] = corrected

        outcome = bridge.handle_shot_correction(corrected)

        self.assertTrue(outcome.awaiting_preference)
        self.assertEqual(outcome.skipped_reason, "existing_preference_feedback_pending")
        self.assertIsNone(outcome.recommendation)
        self.assertEqual(self.repository.list_comparisons(first.optimization_run_id), [])
        state = self.repository.get_state(first.optimization_run_id)
        self.assertEqual(state.pending_shot_id, "candidate")
        self.assertEqual(len(self.recommendations), 1)

    def test_excluding_unanswered_candidate_preserves_history_and_accepts_next_shot(
        self,
    ) -> None:
        bridge = self.bridge([6.0, 7.0, 8.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        candidate = _shot("candidate", grind=6.0)
        self.shots.rows[candidate.shot_id] = candidate
        bridge.handle_shot(candidate)
        bridge.handle_preference(
            PreferenceFeedbackEvent(
                optimization_run_id=first.optimization_run_id,
                new_shot_id="candidate",
                anchor_shot_id="baseline",
                label=PreferenceLabel.NEW_BETTER,
                comparison_mode=ComparisonMode.BEST_INCUMBENT,
                install_id="install",
                machine_id="gaggimate:AA_BB",
                timestamp=200,
            )
        )
        unwanted = _shot("unwanted", grind=7.0)
        self.shots.rows[unwanted.shot_id] = unwanted
        self.assertTrue(bridge.handle_shot(unwanted).awaiting_preference)

        excluded = replace(unwanted, exclude_from_local_optimization=True)
        self.shots.rows[excluded.shot_id] = excluded
        exclusion = bridge.handle_shot_correction(excluded)

        self.assertIsNotNone(exclusion.recommendation)
        self.assertEqual(
            exclusion.recommendation.comparison_anchor_shot_id,
            "candidate",
        )
        self.assertEqual(
            exclusion.recommendation.projected_relative_step_from_reference,
            8.0,
        )
        self.assertEqual(
            self.repository.get_shot("unwanted").status,
            PhysicalShotStatus.EXCLUDED,
        )
        comparisons = self.repository.list_comparisons(first.optimization_run_id)
        self.assertEqual(len(comparisons), 1)
        self.assertEqual(comparisons[0].new_shot_id, "candidate")
        state = self.repository.get_state(first.optimization_run_id)
        self.assertEqual(state.previous_valid_shot_id, "candidate")
        self.assertEqual(state.incumbent_shot_id, "candidate")
        self.assertIsNone(state.pending_shot_id)

        intended = _shot("intended", grind=7.5)
        self.shots.rows[intended.shot_id] = intended
        intended_outcome = bridge.handle_shot(intended)

        self.assertTrue(intended_outcome.awaiting_preference)
        state = self.repository.get_state(first.optimization_run_id)
        self.assertEqual(state.pending_shot_id, "intended")
        self.assertEqual(state.pending_anchor_shot_id, "candidate")

        recommendation_count = len(self.recommendations)
        duplicate = bridge.handle_shot_correction(excluded)

        self.assertEqual(duplicate.skipped_reason, "shot_already_excluded")
        self.assertIsNone(duplicate.recommendation)
        self.assertEqual(len(self.recommendations), recommendation_count)
        self.assertEqual(
            self.repository.get_state(first.optimization_run_id).pending_shot_id,
            "intended",
        )

    def test_out_of_space_correction_remains_active_without_losing_comparison(self) -> None:
        bridge = self.bridge([6.0, 7.0, 8.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        candidate = _shot("candidate", grind=6.0)
        self.shots.rows[candidate.shot_id] = candidate
        bridge.handle_shot(candidate)
        bridge.handle_preference(
            PreferenceFeedbackEvent(
                optimization_run_id=first.optimization_run_id,
                new_shot_id="candidate",
                anchor_shot_id="baseline",
                label=PreferenceLabel.ANCHOR_BETTER,
                comparison_mode=ComparisonMode.BEST_INCUMBENT,
                install_id="install",
                machine_id="gaggimate:AA_BB",
                timestamp=200,
            )
        )
        corrected = _shot("baseline", grind=20.0)
        self.shots.rows[corrected.shot_id] = corrected

        outcome = bridge.handle_shot_correction(corrected)

        stored_shot = self.repository.get_shot("baseline")
        self.assertEqual(stored_shot.observed_recipe.grind_size, 20.0)
        stored_recipe = self.repository.get_recipe(stored_shot.recipe_id)
        self.assertEqual(stored_recipe.normalized_x[0], 2.0)
        self.assertFalse(stored_recipe.inside_search_space)
        self.assertEqual(len(self.repository.list_comparisons(first.optimization_run_id)), 1)
        self.assertEqual(
            self.repository.list_comparisons(first.optimization_run_id)[0].label,
            PreferenceLabel.ANCHOR_BETTER,
        )
        self.assertIsNotNone(outcome.recommendation)
        self.assertEqual(outcome.recommendation.projected_relative_step_from_reference, 8.0)
        state = self.repository.get_state(first.optimization_run_id)
        self.assertEqual(state.previous_valid_shot_id, "candidate")
        self.assertEqual(state.incumbent_shot_id, "baseline")

    def test_out_of_space_unanswered_candidate_keeps_comparison_prompt(self) -> None:
        bridge = self.bridge([6.0, 7.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        candidate = _shot("candidate", grind=6.0)
        self.shots.rows[candidate.shot_id] = candidate
        bridge.handle_shot(candidate)
        corrected = _shot("candidate", grind=20.0)
        self.shots.rows[corrected.shot_id] = corrected

        outcome = bridge.handle_shot_correction(corrected)

        self.assertTrue(outcome.awaiting_preference)
        self.assertIsNone(outcome.recommendation)
        self.assertEqual(outcome.skipped_reason, "existing_preference_feedback_pending")
        self.assertEqual(self.repository.list_comparisons(first.optimization_run_id), [])
        stored = self.repository.get_shot("candidate")
        self.assertEqual(stored.observed_recipe.grind_size, 20.0)
        self.assertFalse(self.repository.get_recipe(stored.recipe_id).inside_search_space)
        state = self.repository.get_state(first.optimization_run_id)
        self.assertEqual(state.pending_shot_id, "candidate")

    def test_out_of_space_only_observation_replaces_unbrewed_candidate(self) -> None:
        bridge = self.bridge([6.0, 7.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        corrected = _shot("baseline", grind=20.0)
        self.shots.rows[corrected.shot_id] = corrected

        outcome = bridge.handle_shot_correction(corrected)

        self.assertIsNotNone(outcome.recommendation)
        self.assertEqual(outcome.recommendation.projected_relative_step_from_reference, 7.0)
        self.assertFalse(outcome.awaiting_preference)
        self.assertIsNone(outcome.skipped_reason)
        pending = self.repository.get_pending_suggestion(first.optimization_run_id)
        self.assertIsNotNone(pending)
        self.assertTrue(pending.recipe.inside_search_space)
        state = self.repository.get_state(first.optimization_run_id)
        self.assertEqual(state.previous_valid_shot_id, "baseline")
        self.assertEqual(state.incumbent_shot_id, "baseline")

    def test_optimizer_settings_refresh_reuses_run_and_replaces_pending_candidate(self) -> None:
        bridge = self.bridge([6.0])
        baseline = _shot("baseline", grind=5.0)
        self.shots.rows[baseline.shot_id] = baseline
        first = bridge.handle_shot(baseline).recommendation
        new_domain = RecipeDomain(
            grind_radius_steps=3.0,
            dose_min_g=16.0,
            dose_max_g=22.0,
            target_output_min_g=34.0,
            target_output_max_g=50.0,
        )
        replacement = ConsecutivePreferenceOptimizationService(
            self.repository,
            _Engine([7.0]),
            _recipe_space,
            random_seed=7,
            recipe_domain=new_domain,
            clock=self.clock,
        )
        bridge.configure_optimizer(
            replacement,
            comparison_mode=ComparisonMode.BEST_INCUMBENT,
        )

        outcome = bridge.refresh_after_optimizer_settings(
            OptimizerSettingsEvent(
                install_id="install",
                machine_id="gaggimate:AA_BB",
                timestamp=200,
                bean_context_id="bean",
                grinder_context_id="grinder",
                profile_id="profile",
                taste_goal=TasteGoal.balanced(),
                recipe_domain=new_domain,
            )
        )

        self.assertEqual(outcome.optimization_run_id, first.optimization_run_id)
        self.assertIsNotNone(outcome.recommendation)
        self.assertNotEqual(
            outcome.recommendation.recommendation_id,
            first.recommendation_id,
        )
        self.assertEqual(
            outcome.recommendation.projected_relative_step_from_reference,
            7.0,
        )
        self.assertEqual(outcome.recommendation.target_yield_g, 36.0)
        self.assertEqual(len(self.recommendations), 2)
        run = self.repository.get_run(first.optimization_run_id)
        self.assertEqual(run.recipe_space.version, new_domain.effective_version)
        self.assertEqual(run.recipe_space.target_output.physical_min, 34.0)
        pending = self.repository.get_pending_suggestion(first.optimization_run_id)
        self.assertEqual(
            pending.suggestion_id,
            outcome.recommendation.recommendation_id,
        )
        self.assertTrue(pending.recipe.inside_search_space)

    def stop_fixture(self):
        bridge = self.bridge([6.0, 7.0, 8.0])
        shot = _shot("best", grind=5.0)
        self.shots.rows[shot.shot_id] = shot
        run_id = bridge.handle_shot(shot).optimization_run_id
        control = OptimizerControlEvent(request_id="stop-1", optimization_run_id=run_id,
            action="stop_and_restore_best", install_id="install", machine_id="gaggimate:AA_BB", timestamp=300)
        machine = MachineStateEvent(install_id="install", machine_id="gaggimate:AA_BB",
            machine_adapter="gaggimate", timestamp=300, state=MachineState.IDLE,
            bean_context_id="bean", grinder_context_id="grinder", profile_id="profile",
            relative_grind_steps_from_reference=6.0, microns_per_step=10.0,
            dose_in_g=19.0, target_yield_g=40.0)
        return bridge, control, machine

    def test_stop_restores_best_without_fitting_or_manufacturing_feedback(self):
        bridge, control, machine = self.stop_fixture()
        candidate = _shot("pending", grind=6.0)
        self.shots.rows[candidate.shot_id] = candidate
        self.assertTrue(bridge.handle_shot(candidate).awaiting_preference)
        result = bridge.handle_optimizer_control(control, machine)
        rec = result.recommendation
        self.assertEqual(rec.mode.value, "restore_best")
        self.assertEqual(rec.recommendation_id, control.request_id)
        self.assertEqual((rec.next_dose_g, rec.target_yield_g), (18.0, 36.0))
        self.assertEqual(rec.grind_delta_steps_from_current, -1.0)
        self.assertFalse(rec.preference_feedback_required)
        self.assertEqual(self.repository.list_comparisons(control.optimization_run_id), [])
        self.assertIsNone(self.repository.get_pending_suggestion(control.optimization_run_id))
        state = self.repository.get_state(control.optimization_run_id)
        self.assertTrue(state.stopped_by_user)
        self.assertIsNone(state.pending_shot_id)
        # Recreate the service as after a container restart; the stop survives.
        restarted = self.bridge([7.0])
        next_shot = _shot("after-stop", grind=5.0)
        self.shots.rows[next_shot.shot_id] = next_shot
        self.assertIsNone(restarted.handle_shot(next_shot).recommendation)
        replay = restarted.handle_optimizer_control(control, machine)
        self.assertEqual(replay.recommendation.recommendation_id, rec.recommendation_id)
        resumed = restarted.handle_optimizer_control(replace(control, request_id="resume-1", action="resume_local_exploration"), machine)
        self.assertIsNotNone(resumed.recommendation)
        self.assertFalse(self.repository.get_state(control.optimization_run_id).stopped_by_user)
        with self.assertRaisesRegex(ValueError, "predates"):
            restarted.handle_optimizer_control(control, machine)

    def test_stop_state_storage_validates_input_and_reads_older_records(self):
        from espresso_rl.adapters.cpbo_serialization import state_from_json, state_to_json
        import json
        bridge, control, machine = self.stop_fixture()
        state = self.repository.get_state(control.optimization_run_id)
        raw = json.loads(state_to_json(state))
        for key in ("stopped_by_user", "stop_request_id", "resume_request_id"):
            raw.pop(key)
        self.assertFalse(state_from_json(json.dumps(raw)).stopped_by_user)
        for key, value in (("stopped_by_user", "true"), ("stop_request_id", 1),
                           ("resume_request_id", ""), ("stopped_by_user", True)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                state_from_json(json.dumps({**raw, key: value}))
        with self.assertRaises(ValueError):
            replace(control, action="unknown_stop_action")

    def test_stop_recovery_after_sink_failure_and_resume_retry(self):
        bridge, control, machine = self.stop_fixture()
        original_sink = bridge._recommendation_sink
        def fail(_):
            raise RuntimeError("storage unavailable")
        bridge._recommendation_sink = fail
        with self.assertRaisesRegex(RuntimeError, "storage unavailable"):
            bridge.handle_optimizer_control(control, machine)
        self.assertTrue(self.repository.get_state(control.optimization_run_id).stopped_by_user)
        bridge._recommendation_sink = original_sink
        self.assertEqual(bridge.handle_optimizer_control(control, machine).recommendation.mode.value, "restore_best")
        resume = replace(control, request_id="resume-retry", action="resume_local_exploration")
        bridge._recommendation_sink = fail
        with self.assertRaises(RuntimeError):
            bridge.handle_optimizer_control(resume, machine)
        bridge._recommendation_sink = original_sink
        self.assertIsNotNone(bridge.handle_optimizer_control(resume, machine).recommendation)

    def test_stop_rejects_best_outside_bounds_and_invalid_canonical_shot(self):
        bridge, control, machine = self.stop_fixture()
        self.shots.rows["best"].dose_target_g = 23
        with self.assertRaises(ValueError):
            bridge.handle_optimizer_control(control, machine)
        self.assertFalse(self.repository.get_state(control.optimization_run_id).stopped_by_user)
        self.shots.rows["best"].dose_target_g = 18
        self.shots.rows["best"].shot_end_state = "manual_or_interrupted"
        with self.assertRaises(ValueError):
            bridge.handle_optimizer_control(control, machine)
        self.assertFalse(self.repository.get_state(control.optimization_run_id).stopped_by_user)

    def test_stop_checks_context_and_machine_state_before_mutation(self):
        bridge, control, machine = self.stop_fixture()
        for changed in (replace(machine, profile_id="other"), replace(machine, bean_context_id="other"),
                        replace(machine, grinder_context_id="other"), replace(machine, state=MachineState.BREWING),
                        replace(machine, microns_per_step=20.0),
                        replace(machine, grinder_step_direction=GrinderStepDirection.HIGHER_IS_COARSER)):
            with self.subTest(machine=changed), self.assertRaises(ValueError):
                bridge.handle_optimizer_control(control, changed)
            self.assertFalse(self.repository.get_state(control.optimization_run_id).stopped_by_user)
        with self.assertRaises(ValueError):
            bridge.handle_optimizer_control(replace(control, install_id="other"), machine)
        with self.assertRaises(RuntimeError):
            bridge.handle_optimizer_control(control, None)
        self.shots.rows["best"].exclude_from_local_optimization = True
        with self.assertRaises(ValueError):
            bridge.handle_optimizer_control(control, machine)
        self.assertFalse(self.repository.get_state(control.optimization_run_id).stopped_by_user)

    def test_actor_only_taste_learning_records_comparisons_without_recommendations(self) -> None:
        uploaded_comparisons = []
        bridge = self.bridge([6.0, 7.0], uploaded_comparisons.append)
        bridge.set_emit_recommendations(False)

        s1 = _shot("manual_1", grind=5.0)
        self.shots.rows[s1.shot_id] = s1
        out1 = bridge.handle_shot(s1)
        self.assertIsNone(out1.recommendation)
        self.assertFalse(out1.awaiting_preference)
        self.assertEqual(out1.skipped_reason, "taste_learning_only_no_recommendation")
        self.assertEqual(len(self.recommendations), 0)

        s2 = _shot("manual_2", grind=6.0)
        self.shots.rows[s2.shot_id] = s2
        out2 = bridge.handle_shot(s2)
        self.assertIsNone(out2.recommendation)
        self.assertTrue(out2.awaiting_preference)
        self.assertIsNotNone(out2.preference_request)
        assert out2.preference_request is not None

        pref_rec = bridge.handle_preference(
            PreferenceFeedbackEvent(
                install_id="install",
                machine_id="gaggimate:AA_BB",
                optimization_run_id=out2.preference_request.optimization_run_id,
                new_shot_id="manual_2",
                anchor_shot_id="manual_1",
                label=PreferenceLabel.NEW_BETTER,
                comparison_mode=ComparisonMode.BEST_INCUMBENT,
                timestamp=200,
            )
        )
        self.assertIsNone(pref_rec)
        self.assertEqual(len(self.recommendations), 0)
        self.assertEqual(len(uploaded_comparisons), 1)
        self.assertEqual(uploaded_comparisons[0].new_shot_id, "manual_2")
        self.assertEqual(uploaded_comparisons[0].label, PreferenceLabel.NEW_BETTER.value)


def _recipe_space(recipe: Recipe, _recipe_domain: object) -> RecipeSpace:
    return RecipeSpace(
        RecipeParameter("grind_size", 0.0, 10.0, 1.0, "step"),
        RecipeParameter("dose_g", 14.0, 22.0, 0.1, "g"),
        RecipeParameter("target_output_g", 20.0, 60.0, 0.1, "g"),
        recipe.grinder_step_direction,
    )


def _shot(
    shot_id: str,
    *,
    grind: float | None,
    shot_end_state: str = "finished",
    raw_profile_hash: str | None = None,
    taste_goal: TasteGoal | None = None,
    dose_observed: bool = True,
    dose_target_g: float | None = None,
    dose_target_confirmed: bool = False,
    grinder_calibration_mode: GrinderCalibrationMode = GrinderCalibrationMode.RELATIVE_CALIBRATED,
    current_absolute_step: float | None = None,
    absolute_reference_step: float | None = None,
    profile_id: str | None = "profile",
) -> ShotRecord:
    return ShotRecord(
        shot_id=shot_id,
        timestamp=100,
        install_id="install",
        machine_id="gaggimate:AA_BB",
        machine_adapter="gaggimate",
        profile=np.zeros((5, 100), dtype=np.float32),
        microns_per_step=10.0,
        relative_grind_steps_from_reference=grind,
        grind_observed=grind is not None,
        dose_in_g=18.0,
        dose_observed=dose_observed,
        dose_target_g=dose_target_g,
        dose_target_confirmed=dose_target_confirmed,
        target_yield_g=36.0,
        target_yield_observed=True,
        beverage_out_g=35.5,
        shot_time_s=30.0,
        bean_context_id="bean",
        grinder_context_id="grinder",
        taste_goal=taste_goal or TasteGoal.balanced(),
        profile_id=profile_id,
        raw_profile_hash=raw_profile_hash,
        grinder_step_direction=GrinderStepDirection.HIGHER_IS_FINER,
        grinder_calibration_mode=grinder_calibration_mode,
        current_absolute_step=current_absolute_step,
        absolute_reference_step=absolute_reference_step,
        shot_end_state=shot_end_state,
    )


if __name__ == "__main__":
    unittest.main()
