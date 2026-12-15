from __future__ import annotations

import unittest

from espresso_rl.domain.cpbo import (
    ComparisonMode,
    OptimizationRunContext,
    PhysicalShotStatus,
    PreferenceComparison,
    PreferenceLabel,
    PreferenceShot,
    RecipeDomain,
    RecipeParameter,
    RecipePoint,
    RecipeSpace,
    ShotRequest,
    TrustRegionState,
)
from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.domain.taste_goal import TasteGoal
from espresso_rl.optimizers.cpbo_config import (
    TrustRegionConfig,
    cpbo_config_from_dict,
)
from espresso_rl.optimizers.cpbo_trust_region import (
    resume_trust_region,
    trust_region_bounds,
    update_trust_region,
)


class RecipeSpaceTests(unittest.TestCase):
    def test_cpbo_config_allows_stackelberg_fields_and_rejects_removed_legacy_keys(self) -> None:
        application = cpbo_config_from_dict(
            {
                "model": {"sigma_pref": 0.35, "initial_gamma": 0.12},
                "hydraulic_prior": {"prior_weight": 0.8},
            }
        )
        self.assertEqual(application.profile_name, "application")
        self.assertEqual(application.model.sigma_pref, 0.35)
        self.assertEqual(application.model.initial_gamma, 0.12)
        self.assertEqual(application.hydraulic_prior.prior_weight, 0.8)
        for legacy_payload in (
            {"ordinary_acquisition": "EI"},
            {"acquisition": {"gumbel_maximum_samples": 25_000}},
            {"physics": {"bulk_density_g_cm3": 0.35}},
            {"trace": {"fit_steps": 150}},
            {"feature_version": "espresso_physics_trace_v1"},
        ):
            with self.subTest(payload=legacy_payload), self.assertRaisesRegex(ValueError, "unknown CPBO"):
                cpbo_config_from_dict(legacy_payload)
        for legacy_model_key in ("fit_steps", "likelihood_samples", "learn_gamma", "initial_raw_kernel_weight"):
            with self.subTest(model_key=legacy_model_key), self.assertRaisesRegex(ValueError, "unknown cpbo.model"):
                cpbo_config_from_dict({"model": {legacy_model_key: 1}})
        for bad_profile in ("paper_fidelity", "typo"):
            with self.subTest(profile_name=bad_profile), self.assertRaisesRegex(ValueError, "profile_name"):
                cpbo_config_from_dict({"profile_name": bad_profile})
        with self.assertRaisesRegex(ValueError, "sigma_pref"):
            cpbo_config_from_dict({"model": {"sigma_pref": 0.0}})
        with self.assertRaisesRegex(ValueError, "initial_gamma"):
            cpbo_config_from_dict({"model": {"initial_gamma": -0.1}})

    def test_effective_configuration_version_tracks_every_runtime_setting(self) -> None:
        first = cpbo_config_from_dict({"model": {"sigma_pref": 0.20}})
        equivalent = cpbo_config_from_dict({"model": {"sigma_pref": 0.20}})
        changed = cpbo_config_from_dict({"model": {"sigma_pref": 0.21}})
        self.assertEqual(
            first.effective_configuration_version,
            equivalent.effective_configuration_version,
        )
        self.assertNotEqual(
            first.effective_configuration_version,
            changed.effective_configuration_version,
        )

    def test_fineness_always_increases_toward_finer_setting(self) -> None:
        finer_scale = recipe_space(GrinderStepDirection.HIGHER_IS_FINER)
        coarser_scale = recipe_space(GrinderStepDirection.HIGHER_IS_COARSER)
        self.assertLess(
            finer_scale.normalize_recipe(2.0, 18.0, 36.0)[0],
            finer_scale.normalize_recipe(8.0, 18.0, 36.0)[0],
        )
        self.assertLess(
            coarser_scale.normalize_recipe(8.0, 18.0, 36.0)[0],
            coarser_scale.normalize_recipe(2.0, 18.0, 36.0)[0],
        )

    def test_quantization_precedes_recipe_identity(self) -> None:
        space = recipe_space(GrinderStepDirection.HIGHER_IS_FINER)
        first = RecipePoint.create("run", space, 4.49, 18.04, 35.96, created_at=1)
        second = RecipePoint.create("run", space, 4.1, 18.0, 36.0, created_at=2)
        self.assertEqual(first.recipe_id, second.recipe_id)
        self.assertEqual(first.grind_size, 4.0)
        self.assertEqual(first.dose_g, 18.0)
        self.assertEqual(first.target_output_g, 36.0)
        self.assertAlmostEqual(first.brew_ratio, 2.0)

    def test_observation_coordinates_can_extend_beyond_candidate_domain(self) -> None:
        space = recipe_space(GrinderStepDirection.HIGHER_IS_FINER)
        with self.assertRaisesRegex(ValueError, "outside physical bounds"):
            RecipePoint.create("run", space, 20.0, 18.0, 36.0, created_at=1)

        observed = RecipePoint.observe("run", space, 20.0, 18.0, 36.0, created_at=1)

        self.assertEqual(observed.normalized_x, (2.0, 0.5, 0.4))
        self.assertFalse(observed.inside_search_space)
        with self.assertRaisesRegex(ValueError, "shot request recipe must be inside"):
            ShotRequest("run", observed, None, ComparisonMode.BEST_INCUMBENT, True)

    def test_recipe_space_domain_change_preserves_physical_observations(self) -> None:
        original = recipe_space(GrinderStepDirection.HIGHER_IS_FINER)
        domain = RecipeDomain(
            grind_radius_steps=2.0,
            dose_min_g=18.0,
            dose_max_g=23.0,
            target_output_min_g=30.0,
            target_output_max_g=50.0,
        )

        changed = original.with_domain(domain)
        observed = RecipePoint.observe(
            "run",
            changed,
            2.0,
            17.0,
            25.0,
            created_at=1,
        )

        self.assertEqual(changed.grind.physical_min, 3.0)
        self.assertEqual(changed.grind.physical_max, 7.0)
        self.assertEqual(changed.grind.resolution, original.grind.resolution)
        self.assertEqual(changed.version, domain.effective_version)
        self.assertEqual(observed.grind_size, 2.0)
        self.assertEqual(observed.dose_g, 17.0)
        self.assertEqual(observed.target_output_g, 25.0)
        self.assertEqual(observed.normalized_x, (-0.25, -0.2, -0.25))
        self.assertFalse(observed.inside_search_space)
        with self.assertRaisesRegex(ValueError, "outside physical bounds"):
            RecipePoint.create("run", changed, 2.0, 17.0, 25.0, created_at=1)

    def test_in_space_observation_has_same_identity_as_candidate(self) -> None:
        space = recipe_space(GrinderStepDirection.HIGHER_IS_FINER)
        candidate = RecipePoint.create("run", space, 4.49, 18.04, 35.96, created_at=1)
        observed = RecipePoint.observe("run", space, 4.49, 18.04, 35.96, created_at=2)

        self.assertEqual(observed.recipe_id, candidate.recipe_id)
        self.assertEqual(observed.normalized_x, candidate.normalized_x)

    def test_brew_ratio_is_derived_without_an_independent_ratio_bound(self) -> None:
        space = recipe_space(GrinderStepDirection.HIGHER_IS_FINER)
        point = RecipePoint.create("run", space, 5.0, 18.0, 38.0, created_at=1)
        self.assertAlmostEqual(point.brew_ratio, 38.0 / 18.0)
        one_to_one = RecipePoint.create("run", space, 5.0, 20.0, 20.0, created_at=1)
        self.assertEqual(one_to_one.brew_ratio, 1.0)

    def test_recipe_domain_accepts_wide_defaults_but_rejects_abusive_extremes(self) -> None:
        domain = RecipeDomain()
        self.assertEqual(domain.dose_min_g, 6.0)
        self.assertEqual(domain.dose_max_g, 30.0)
        self.assertEqual(domain.target_output_max_g, 250.0)
        with self.assertRaisesRegex(ValueError, "integrity envelope"):
            RecipeDomain(dose_max_g=101.0)
        with self.assertRaisesRegex(ValueError, "integrity envelope"):
            RecipeDomain(target_output_max_g=1_001.0)

    def test_context_fingerprint_partitions_material_context(self) -> None:
        base = OptimizationRunContext("install", "machine", "bean", "grinder", "profile")
        other_profile = OptimizationRunContext("install", "machine", "bean", "grinder", "other")
        other_water = OptimizationRunContext(
            "install", "machine", "bean", "grinder", "profile", water_id="water_b"
        )
        self.assertNotEqual(base.fingerprint, other_profile.fingerprint)
        self.assertNotEqual(base.fingerprint, other_water.fingerprint)

    def test_context_fingerprint_partitions_taste_goal_without_changing_recipe_space(self) -> None:
        balanced = OptimizationRunContext("install", "machine", "bean", "grinder", "profile")
        sweet = OptimizationRunContext(
            "install",
            "machine",
            "bean",
            "grinder",
            "profile",
            taste_goal=TasteGoal.custom({"sweet": "high", "bitter": "low"}),
        )
        self.assertNotEqual(balanced.fingerprint, sweet.fingerprint)
        self.assertEqual(
            sweet.taste_goal.to_dict(),
            {
                "schema_version": 1,
                "mode": "custom",
                "targets": {"sweet": "high", "bitter": "low"},
            },
        )

    def test_taste_goal_schema_is_strict_and_canonical(self) -> None:
        first = TasteGoal.custom({"bitter": "low", "sweet": "high"})
        second = TasteGoal.custom({"sweet": "high", "bitter": "low"})
        self.assertEqual(first, second)
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.summary, "sweet high, bitter low")
        for invalid in (
            {"schema_version": 1, "mode": "balanced", "targets": {"sweet": "high"}},
            {"schema_version": 1, "mode": "custom", "targets": {}},
            {"schema_version": 1, "mode": "custom", "targets": {"unknown": "high"}},
            {"schema_version": 1, "mode": "custom", "targets": {"sweet": "maximum"}},
            {"schema_version": 1, "mode": "balanced", "targets": {}, "extra": True},
        ):
            with self.assertRaises(ValueError):
                TasteGoal.from_dict(invalid)

    def test_repeated_recipe_shots_are_distinct_physical_records(self) -> None:
        first = PreferenceShot(
            "shot_1",
            "recipe_1",
            "run_1",
            1,
            1,
            2,
            PhysicalShotStatus.VALID,
            False,
        )
        second = PreferenceShot(
            "shot_2",
            "recipe_1",
            "run_1",
            2,
            3,
            4,
            PhysicalShotStatus.VALID,
            False,
        )
        comparison = PreferenceComparison(
            "cmp",
            "run_1",
            second.shot_id,
            first.shot_id,
            PreferenceLabel.TIE,
            "global_previous",
            5,
        )
        self.assertNotEqual(first.shot_id, second.shot_id)
        self.assertEqual(first.recipe_id, second.recipe_id)
        self.assertEqual(comparison.label, PreferenceLabel.TIE)


class TrustRegionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = TrustRegionConfig()
        self.state = TrustRegionState(center=(0.5, 0.5, 0.5))

    def test_success_and_failure_counters_reset_each_other(self) -> None:
        success = update_trust_region(
            self.state,
            PreferenceLabel.NEW_BETTER,
            candidate_center=(0.6, 0.5, 0.5),
            config=self.config,
        )
        self.assertEqual(success.success_count, 1)
        self.assertEqual(success.failure_count, 0)
        loss = update_trust_region(
            success,
            PreferenceLabel.ANCHOR_BETTER,
            candidate_center=(0.7, 0.5, 0.5),
            config=self.config,
        )
        self.assertEqual(loss.success_count, 0)
        self.assertEqual(loss.failure_count, 1)
        tie = update_trust_region(
            success,
            PreferenceLabel.TIE,
            candidate_center=(0.7, 0.5, 0.5),
            config=self.config,
        )
        self.assertEqual(tie.center, success.center)
        self.assertEqual(tie.failure_count, 1)

    def test_expansion_and_contraction_thresholds(self) -> None:
        state = self.state
        for index in range(3):
            state = update_trust_region(
                state,
                PreferenceLabel.NEW_BETTER,
                candidate_center=(0.5 + index * 0.01, 0.5, 0.5),
                config=self.config,
            )
        self.assertEqual(state.length, 1.6)
        for _ in range(2):
            state = update_trust_region(
                state,
                PreferenceLabel.ANCHOR_BETTER,
                candidate_center=(0.2, 0.2, 0.2),
                config=self.config,
            )
        self.assertEqual(state.length, 0.8)

    def test_bounds_are_lengthscale_shaped_and_feasible(self) -> None:
        lower, upper = trust_region_bounds(
            self.state,
            (0.2, 1.0, 2.0),
            self.config,
        )
        self.assertTrue(all(0.0 <= value <= 1.0 for value in (*lower, *upper)))
        self.assertTrue(all(low <= high for low, high in zip(lower, upper)))
        self.assertNotAlmostEqual(upper[0] - lower[0], upper[2] - lower[2])

    def test_minimum_contraction_converges_without_full_domain_restart(self) -> None:
        tiny = TrustRegionState(
            center=(0.4, 0.5, 0.6),
            length=self.config.minimum_length * 1.1,
            failure_count=1,
        )
        converged = update_trust_region(
            tiny,
            PreferenceLabel.TIE,
            candidate_center=(0.9, 0.9, 0.9),
            config=self.config,
        )
        self.assertTrue(converged.locally_converged)
        self.assertFalse(converged.restart_pending)
        self.assertEqual(converged.center, tiny.center)
        self.assertEqual(converged.length, self.config.minimum_length)
        self.assertEqual(converged.transitions[-1].action.value, "converged")
        with self.assertRaisesRegex(ValueError, "must be resumed"):
            update_trust_region(
                converged,
                PreferenceLabel.ANCHOR_BETTER,
                candidate_center=(0.9, 0.9, 0.9),
                config=self.config,
            )

    def test_resume_restores_initial_radius_around_incumbent(self) -> None:
        converged = TrustRegionState(
            center=(0.4, 0.5, 0.6),
            length=self.config.minimum_length,
            locally_converged=True,
        )
        resumed = resume_trust_region(
            converged,
            center=(0.3, 0.4, 0.5),
            config=self.config,
            after_comparison_id="comparison_7",
            incumbent_shot_id="shot_3",
            created_at=123,
        )
        self.assertFalse(resumed.locally_converged)
        self.assertEqual(resumed.length, self.config.initial_length)
        self.assertEqual(resumed.center, (0.3, 0.4, 0.5))
        self.assertEqual(resumed.transitions[-1].action.value, "resumed")
        self.assertEqual(resumed.transitions[-1].after_comparison_id, "comparison_7")


def recipe_space(direction: GrinderStepDirection) -> RecipeSpace:
    return RecipeSpace(
        grind=RecipeParameter("grind_size", 0.0, 10.0, 1.0, "step"),
        dose=RecipeParameter("dose_g", 14.0, 22.0, 0.1, "g"),
        target_output=RecipeParameter("target_output_g", 20.0, 60.0, 0.1, "g"),
        grinder_step_direction=direction,
    )


if __name__ == "__main__":
    unittest.main()
