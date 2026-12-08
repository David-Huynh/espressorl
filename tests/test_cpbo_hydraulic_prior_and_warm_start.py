from __future__ import annotations

import math
import unittest

import numpy as np

from espresso_rl.adapters.gaggimate_profile_adapter import parse_gaggimate_profile_to_style_prior
from espresso_rl.application.grinder_warm_start import LocalGrinderWarmStartService
from espresso_rl.domain.cpbo import (
    ComparisonMode,
    ControllerMode,
    OptimizationRun,
    OptimizationRunContext,
    OptimizerState,
    PhysicalShotStatus,
    PreferenceComparison,
    PreferenceLabel,
    PreferenceShot,
    RecipeDomain,
    RecipeParameter,
    RecipePoint,
    RecipeSpace,
    TrustRegionState,
)
from espresso_rl.domain.cpbo_hydraulic_prior import (
    ConductanceObservation,
    LocalGrinderObservation,
    MonotonicConductanceModel,
    compute_shot_conductance,
    derive_profile_hydraulic_target,
    estimate_local_grinder_warm_start,
)
from espresso_rl.domain.models import (
    FIXED_CADENCE_SAMPLE_INTERVAL_MS,
    PROFILE_SHAPE,
    FixedCadenceShotSequence,
    GrinderStepDirection,
    ShotRecord,
    ShotType,
)
from espresso_rl.domain.neubay_policy import STYLE_MODE_FLOW, BrewStylePrior
from espresso_rl.optimizers.cpbo import ConsecutivePreferentialBayesianOptimizer
from espresso_rl.optimizers.cpbo_config import (
    CPBOConfig,
    HydraulicPriorConfig,
    MESConfig,
    PreferenceGPConfig,
    TrustRegionConfig,
)
from espresso_rl.optimizers.cpbo_embedded_ref import suggest_embedded_cpbo
from espresso_rl.optimizers.cpbo_trace import TRACE_FEATURE_NAMES
from espresso_rl.optimizers.cpbo_trust_region import apply_per_shot_step_cap


class _InMemoryShotRepo:
    def __init__(self, records: list[ShotRecord]) -> None:
        self._records = list(records)

    def upsert(self, shot: ShotRecord) -> None:
        self._records.append(shot)

    def get(self, shot_id: str) -> ShotRecord | None:
        for r in self._records:
            if r.shot_id == shot_id:
                return r
        return None

    def list_recent(self, install_id, machine_id, bean_context_id=None, limit=200, grinder_context_id=None):
        return self._records[-limit:]

    def list_machine_shots(self, install_id: str, machine_id: str, limit: int = 500) -> list[ShotRecord]:
        return [r for r in self._records if r.install_id == install_id and r.machine_id == machine_id][-limit:]


def _make_shot_record(
    shot_id: str,
    *,
    grinder_id: str,
    grind_step: float,
    dose_g: float,
    mean_p: float,
    mean_q: float,
    profile_id: str = "classic",
    step_dir: GrinderStepDirection = GrinderStepDirection.HIGHER_IS_COARSER,
    timestamp: int = 1_700_000_000_000,
    excluded: bool = False,
    shot_type: ShotType = ShotType.ESPRESSO,
) -> ShotRecord:
    n = 40
    seq = FixedCadenceShotSequence(
        sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
        pressure_bar=np.full(n, mean_p, dtype=np.float32),
        pressure_target_bar=np.full(n, mean_p, dtype=np.float32),
        pump_flow_ml_s=np.full(n, mean_q, dtype=np.float32),
        pump_flow_target_ml_s=np.full(n, mean_q, dtype=np.float32),
        beverage_flow_g_s=np.full(n, mean_q, dtype=np.float32),
        weight_g=np.cumsum(np.full(n, mean_q * 0.25, dtype=np.float32)),
        temperature_c=np.full(n, 92.0, dtype=np.float32),
        temperature_target_c=np.full(n, 92.0, dtype=np.float32),
        pump_target_mode=np.ones(n, dtype=np.uint8),
        valve_open=np.ones(n, dtype=np.uint8),
    )
    prof = np.zeros(PROFILE_SHAPE, dtype=np.float32)
    prof[0] = mean_p
    prof[1] = mean_q
    return ShotRecord(
        shot_id=shot_id,
        timestamp=timestamp,
        install_id="inst1",
        machine_id="gm1",
        machine_adapter="gaggimate",
        profile=prof,
        microns_per_step=15.0,
        dose_in_g=dose_g,
        target_yield_g=36.0,
        relative_grind_steps_from_reference=0.0,
        current_absolute_step=grind_step,
        absolute_reference_step=grind_step,
        grinder_context_id=grinder_id,
        grinder_step_direction=step_dir,
        profile_id=profile_id,
        fixed_cadence_sequence=seq,
        shot_type=shot_type,
        exclude_from_local_optimization=excluded,
    )


def _trace_features_for(mean_p: float, mean_q: float) -> tuple[float, ...]:
    vals = [0.0] * len(TRACE_FEATURE_NAMES)
    idx_p = TRACE_FEATURE_NAMES.index("mean_pressure_bar")
    idx_q = TRACE_FEATURE_NAMES.index("mean_beverage_flow_g_s")
    vals[idx_p] = float(mean_p)
    vals[idx_q] = float(mean_q)
    return tuple(vals)


class TestCPBOHydraulicPriorAndWarmStart(unittest.TestCase):
    def test_recipe_domain_for_basket_wide_grind_and_tight_dose_limits(self) -> None:
        dom18 = RecipeDomain.for_basket(18.0)
        self.assertEqual(dom18.grind_radius_steps, 25.0)
        self.assertEqual(dom18.dose_min_g, 16.0)
        self.assertEqual(dom18.dose_max_g, 20.0)

        dom15 = RecipeDomain.for_basket(15.0, dose_margin_g=1.5, grind_radius_steps=30.0)
        self.assertEqual(dom15.dose_min_g, 13.5)
        self.assertEqual(dom15.dose_max_g, 16.5)
        self.assertEqual(dom15.grind_radius_steps, 30.0)

        # Invalid basket sizes / margins strictly rejected.
        with self.assertRaises(ValueError):
            RecipeDomain.for_basket(45.0)
        with self.assertRaises(ValueError):
            RecipeDomain.for_basket(18.0, dose_margin_g=0.05)
        with self.assertRaises(ValueError):
            RecipeDomain.for_basket(True)  # type: ignore[arg-type]

    def test_profile_hydraulic_targets_follow_darcy_physics_and_stay_wide_when_ambiguous(self) -> None:
        t_rist = derive_profile_hydraulic_target(BrewStylePrior.ristretto(), dose_g=18.0)
        t_classic = derive_profile_hydraulic_target(BrewStylePrior.classic_9bar(), dose_g=18.0)
        t_turbo = derive_profile_hydraulic_target(BrewStylePrior.modern_turbo(), dose_g=18.0)
        t_soup = derive_profile_hydraulic_target(BrewStylePrior.soup(), dose_g=18.0)
        t_open = derive_profile_hydraulic_target(BrewStylePrior.open_adaptive(), dose_g=18.0)

        for t in (t_rist, t_classic, t_turbo, t_soup):
            self.assertTrue(t.is_informative)
        self.assertFalse(t_open.is_informative)
        # Strict Darcy ordering: Ristretto < Classic < Modern Turbo < SOUP!
        self.assertLess(t_rist.target_conductance, t_classic.target_conductance)
        self.assertLess(t_classic.target_conductance, t_turbo.target_conductance)
        self.assertLess(t_turbo.target_conductance, t_soup.target_conductance)

        # Real Gaggimate Big Sur Soup JSON -> sharp coarse SOUP target!
        big_sur_json = {
            "label": "Big Sur Soup",
            "description": "17g light roast 1:4 flow soup pressure under 1 bar",
            "temperature": 86,
            "phases": [
                {"name": "Fill", "phase": "preinfusion", "duration": 6, "pump": {"target": "flow", "pressure": 0, "flow": 5.2}},
                {"name": "Pull", "phase": "brew", "duration": 20, "pump": {"target": "flow", "pressure": 0, "flow": 5.2}, "targets": [{"type": "volumetric", "value": 68}]},
            ],
        }
        sp_soup = parse_gaggimate_profile_to_style_prior(big_sur_json, nominal_dose_g=17.0)
        t_big_sur = derive_profile_hydraulic_target(sp_soup, dose_g=17.0)
        self.assertTrue(t_big_sur.is_informative)
        self.assertGreater(t_big_sur.target_conductance, 1.4)

        # Ambiguous moderate Flow Mode with unconstrained pressure (valid at both 2 bar & 8 bar) -> NOT forced!
        sp_ambig = BrewStylePrior("flow_2ml", 0.5, 10.5, 0.4, 2.5, default_brew_ratio=2.2, primary_pump_mode=STYLE_MODE_FLOW)
        t_ambig = derive_profile_hydraulic_target(sp_ambig, dose_g=18.0)
        self.assertFalse(t_ambig.is_informative)

    def test_monotonic_conductance_model_shot1_and_noisy_inversion_clamping(self) -> None:
        # 1. Shot 1 (n=1) works immediately and monotonically prefers coarser when G_1 << G_target!
        m1 = MonotonicConductanceModel.fit([ConductanceObservation(coarser_steps=25.0, dose_g=18.0, conductance=0.45)])
        self.assertGreater(m1.slope_a, 0.0)
        t_soup = derive_profile_hydraulic_target(BrewStylePrior.soup(), dose_g=18.0)
        s_grid = np.asarray([15.0, 25.0, 35.0, 45.0], dtype=np.float64)
        d_grid = np.full_like(s_grid, 18.0)
        u0 = m1.prior_utility_mean(s_grid, d_grid, target=t_soup, comparison_count=0)
        # Coarser steps (35, 45) strictly score higher than Shot 1 (25) which beats finer (15)!
        self.assertGreater(u0[2], u0[1])
        self.assertGreater(u0[1], u0[0])

        # Smooth decay as real comparisons arrive (local taste overrides physics prior!).
        u6 = m1.prior_utility_mean(s_grid, d_grid, target=t_soup, comparison_count=6)
        self.assertLess(abs(float(u6[0])), abs(float(u0[0])))

        # 2. True grinder slope learned accurately from 3 clean shots.
        true_a = 0.14
        clean_obs = [
            ConductanceObservation(coarser_steps=20.0, dose_g=18.0, conductance=math.exp(-0.8 + true_a * 0.0)),
            ConductanceObservation(coarser_steps=26.0, dose_g=18.0, conductance=math.exp(-0.8 + true_a * 6.0)),
            ConductanceObservation(coarser_steps=32.0, dose_g=18.0, conductance=math.exp(-0.8 + true_a * 12.0)),
        ]
        m3 = MonotonicConductanceModel.fit(clean_obs)
        self.assertAlmostEqual(m3.slope_a, true_a, delta=0.025)

        # 3. Noisy inverted channeling shot STILL strictly preserves a >= min_slope > 0!
        noisy_obs = [
            ConductanceObservation(coarser_steps=20.0, dose_g=18.0, conductance=1.8),
            ConductanceObservation(coarser_steps=30.0, dose_g=18.0, conductance=0.5),
        ]
        m_noisy = MonotonicConductanceModel.fit(noisy_obs, min_slope=0.015)
        self.assertGreaterEqual(m_noisy.slope_a, 0.015)

        # Open Adaptive target returns exact zeros!
        t_open = derive_profile_hydraulic_target(BrewStylePrior.open_adaptive(), dose_g=18.0)
        np.testing.assert_array_equal(m3.prior_utility_mean(s_grid, d_grid, target=t_open, comparison_count=0), np.zeros(4))

    def test_per_shot_step_cap_prevents_wild_blind_jumps_on_wide_domains(self) -> None:
        space = RecipeSpace(
            grind=RecipeParameter("grind_size", 0.0, 50.0, 0.5, "step"),
            dose=RecipeParameter("dose_g", 16.0, 20.0, 0.1, "g"),
            target_output=RecipeParameter("target_output_g", 15.0, 95.0, 0.5, "g"),
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
        )
        t_cfg = TrustRegionConfig.safe_wide_search(max_grind_step_per_shot=4.0, max_dose_step_per_shot_g=1.0)
        anchor = (0.5, 0.5, 0.5)  # grind=25.0, dose=18.0
        lo_uncal, hi_uncal = apply_per_shot_step_cap(
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            anchor_normalized_x=anchor,
            recipe_space=space,
            config=t_cfg,
            grinder_slope_calibrated=False,
        )
        # +/- 4.0 steps out of 50.0 span == +/- 0.08 normalized!
        self.assertAlmostEqual(hi_uncal[0] - anchor[0], 4.0 / 50.0, places=6)
        self.assertAlmostEqual(anchor[0] - lo_uncal[0], 4.0 / 50.0, places=6)
        # +/- 1.0 g out of 4.0 g basket span == +/- 0.25 normalized!
        self.assertAlmostEqual(hi_uncal[1] - anchor[1], 1.0 / 4.0, places=6)

        # Once calibrated, allows controlled 2x expansion (+/- 8.0 steps, still far below blind +/- 25).
        lo_cal, hi_cal = apply_per_shot_step_cap(
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            anchor_normalized_x=anchor,
            recipe_space=space,
            config=t_cfg,
            grinder_slope_calibrated=True,
        )
        self.assertAlmostEqual(hi_cal[0] - anchor[0], 8.0 / 50.0, places=6)

    def test_local_grinder_warm_start_isolates_grinder_matches_style_and_projects_new_style(self) -> None:
        # Grinder A (DF64, HIGHER_IS_COARSER): Classic around 12 (G~0.45), SOUP around 34 (G~1.95).
        # Grinder B (Niche): Classic at 99 (MUST be ignored when querying Grinder A!).
        records = [
            _make_shot_record("s1", grinder_id="df64", grind_step=11.0, dose_g=18.0, mean_p=9.0, mean_q=1.20, profile_id="classic_9bar"),
            _make_shot_record("s2", grinder_id="df64", grind_step=13.0, dose_g=18.0, mean_p=9.0, mean_q=1.50, profile_id="classic_9bar"),
            _make_shot_record("s3", grinder_id="df64", grind_step=33.0, dose_g=17.5, mean_p=1.6, mean_q=2.45, profile_id="big_sur_soup"),
            _make_shot_record("s4", grinder_id="df64", grind_step=35.0, dose_g=17.5, mean_p=1.5, mean_q=2.65, profile_id="big_sur_soup"),
            _make_shot_record("s_other", grinder_id="niche", grind_step=99.0, dose_g=18.0, mean_p=1.5, mean_q=2.60, profile_id="big_sur_soup"),
            _make_shot_record("s_excl", grinder_id="df64", grind_step=5.0, dose_g=18.0, mean_p=1.5, mean_q=2.60, profile_id="big_sur_soup", excluded=True),
        ]
        svc = LocalGrinderWarmStartService(_InMemoryShotRepo(records))

        plan_soup = svc.prepare_new_bag(
            install_id="inst1",
            machine_id="gm1",
            grinder_context_id="df64",
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            style_prior=BrewStylePrior.soup(),
            profile_id="big_sur_soup",
            basket_size_g=18.0,
            winner_shot_ids=("s4",),
        )
        self.assertIsNotNone(plan_soup.warm_start.suggested_grind_setting)
        assert plan_soup.warm_start.suggested_grind_setting is not None
        self.assertGreater(plan_soup.warm_start.suggested_grind_setting, 32.0)
        self.assertLess(plan_soup.warm_start.suggested_grind_setting, 36.0)
        self.assertEqual(plan_soup.recipe_domain.dose_min_g, 16.0)
        self.assertEqual(plan_soup.recipe_domain.dose_max_g, 20.0)
        self.assertEqual(plan_soup.recipe_domain.grind_radius_steps, 25.0)
        self.assertIsNotNone(plan_soup.warm_start.estimated_grinder_slope)
        self.assertEqual(plan_soup.trust_region_config.max_grind_step_per_shot, 4.0)

        plan_classic = svc.prepare_new_bag(
            install_id="inst1",
            machine_id="gm1",
            grinder_context_id="df64",
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            style_prior=BrewStylePrior.classic_9bar(),
            profile_id="classic_9bar",
            basket_size_g=18.0,
        )
        assert plan_classic.warm_start.suggested_grind_setting is not None
        self.assertGreater(plan_classic.warm_start.suggested_grind_setting, 10.5)
        self.assertLess(plan_classic.warm_start.suggested_grind_setting, 14.0)

        # First-ever SOUP bag on a Classic-only grinder -> projects COARSER instead of returning Classic dial!
        classic_only = records[:2]
        svc_classic_only = LocalGrinderWarmStartService(_InMemoryShotRepo(classic_only))
        plan_first_soup = svc_classic_only.prepare_new_bag(
            install_id="inst1",
            machine_id="gm1",
            grinder_context_id="df64",
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            style_prior=BrewStylePrior.soup(),
            basket_size_g=18.0,
        )
        self.assertEqual(plan_first_soup.warm_start.reason, "projected_from_local_grinder_conductance_curve")
        assert plan_first_soup.warm_start.suggested_grind_setting is not None
        self.assertGreater(plan_first_soup.warm_start.suggested_grind_setting, 20.0)

        # Also verify HIGHER_IS_FINER grinder projects in the OPPOSITE numeric direction (lower number = coarser)!
        hf_obs = [
            LocalGrinderObservation("eurekaspecial", 40.0, 18.0, observed_conductance=0.40, timestamp_ms=100),
            LocalGrinderObservation("eurekaspecial", 36.0, 18.0, observed_conductance=0.55, timestamp_ms=200),
        ]
        ws_hf = estimate_local_grinder_warm_start(
            hf_obs,
            grinder_context_id="eurekaspecial",
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_FINER,
            style_prior=BrewStylePrior.soup(),
            basket_size_g=18.0,
        )
        self.assertEqual(ws_hf.reason, "projected_from_local_grinder_conductance_curve")
        assert ws_hf.suggested_grind_setting is not None
        self.assertLess(ws_hf.suggested_grind_setting, 32.0)

    def test_cpbo_shot1_hydraulic_prior_guides_direction_safely_and_yields_to_local_taste(self) -> None:
        # Wide +/-25 grind space centered at dial 25 (0..50, HIGHER_IS_COARSER) + tight 18g basket [16, 20].
        space = RecipeSpace(
            grind=RecipeParameter("grind_size", 0.0, 50.0, 0.5, "step"),
            dose=RecipeParameter("dose_g", 16.0, 20.0, 0.1, "g"),
            target_output=RecipeParameter("target_output_g", 15.0, 95.0, 0.5, "g"),
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
        )
        cfg = CPBOConfig(
            model=PreferenceGPConfig(fit_steps=40, likelihood_samples=32),
            acquisition=MESConfig(sobol_candidate_count=64, local_candidate_count=16, posterior_max_function_samples=64, gumbel_maximum_samples=256),
            trust_region=TrustRegionConfig.safe_wide_search(max_grind_step_per_shot=4.0, max_dose_step_per_shot_g=1.0),
            hydraulic_prior=HydraulicPriorConfig(enabled=True, prior_weight=1.0),
            recipe_domain=RecipeDomain.for_basket(18.0),
        )
        opt = ConsecutivePreferentialBayesianOptimizer(cfg)

        # A. SOUP profile starting way too fine (G_1 = 0.43 at dial 25.0):
        #    Both GPyTorch CPBO and Pure-NumPy Embedded CPBO MUST step COARSER (> 25.0) AND within <= +4.0 steps!
        ctx_soup = OptimizationRunContext(
            install_id="inst1",
            machine_id="gm1",
            bean_context_id="bean_soup",
            grinder_context_id="df64",
            profile_id="big_sur_soup",
            controller_mode=ControllerMode.NEUBAY_RL,
            style_prior=BrewStylePrior.soup(),
        )
        # Roundtrip check on OptimizationRunContext with & without style_prior.
        self.assertEqual(OptimizationRunContext.from_dict(ctx_soup.to_dict()).style_prior, BrewStylePrior.soup())
        ctx_legacy = OptimizationRunContext("inst1", "gm1", "bean1", "df64", "classic")
        self.assertNotIn("style_prior", ctx_legacy.to_dict())

        run_soup = OptimizationRun(
            run_id="run_soup",
            context=ctx_soup,
            comparison_mode=ComparisonMode.BEST_INCUMBENT,
            recipe_space=space,
            created_at=100,
            configuration_version=cfg.effective_configuration_version,
        )
        r1 = RecipePoint.create("run_soup", space, 25.0, 18.0, 36.0, created_at=100)
        s1 = PreferenceShot(
            shot_id="s1",
            recipe_id=r1.recipe_id,
            optimization_run_id="run_soup",
            sequence_number=1,
            started_at=100,
            completed_at=130,
            status=PhysicalShotStatus.VALID,
            telemetry_available=True,
            trace_feature_names=TRACE_FEATURE_NAMES,
            trace_features=_trace_features_for(mean_p=9.0, mean_q=1.30),  # G = 0.43 << SOUP target!
        )
        st1 = OptimizerState(
            optimization_run_id="run_soup",
            configuration_version=cfg.effective_configuration_version,
            random_seed=17,
            iteration=0,
            incumbent_shot_id="s1",
            previous_valid_shot_id="s1",
            trust_region_state=TrustRegionState(center=r1.normalized_x, length=cfg.trust_region.initial_length),
            model_checkpoint=None,
            trace_model_checkpoint=None,
            updated_at=130,
        )
        out_soup = opt.suggest(run=run_soup, recipes=[r1], shots=[s1], comparisons=[], state=st1, now=140)
        sug_grind_soup = out_soup.suggestion.recipe.grind_size
        self.assertGreater(sug_grind_soup, 25.0)                     # Strictly coarser!
        self.assertLessEqual(abs(sug_grind_soup - 25.0), 4.0 + 1e-6) # Strictly obeys safe +/- 4 step cap!
        self.assertAlmostEqual(out_soup.suggestion.recipe.target_output_g, 36.0, places=5)  # 2D locked in NEUBAY_RL!

        # Same exact check on pure-NumPy embedded CPBO!
        emb_soup = suggest_embedded_cpbo(
            run_id="run_soup",
            recipe_space=space,
            evaluated_recipes=[r1],
            comparison_pairs=[],
            comparison_labels=[],
            anchor_index=0,
            trust_region_state=st1.trust_region_state,
            comparison_mode=ComparisonMode.BEST_INCUMBENT,
            controller_mode=ControllerMode.NEUBAY_RL,
            style_prior=BrewStylePrior.soup(),
            observed_conductances=[compute_shot_conductance(1.30, 9.0)],
            model_config=cfg.model,
            mes_config=cfg.acquisition,
            trust_config=cfg.trust_region,
            hydraulic_prior_config=cfg.hydraulic_prior,
            seed=17,
        )
        self.assertGreater(emb_soup.selected_recipe.grind_size, 25.0)
        self.assertLessEqual(abs(emb_soup.selected_recipe.grind_size - 25.0), 4.0 + 1e-6)

        # B. Classic 9-Bar profile starting way too coarse (G_1 = 2.1 at dial 25.0) -> MUST step FINER (< 25.0)!
        ctx_c9 = OptimizationRunContext(
            install_id="inst1",
            machine_id="gm1",
            bean_context_id="bean_c9",
            grinder_context_id="df64",
            profile_id="classic_9bar",
            controller_mode=ControllerMode.NEUBAY_RL,
            style_prior=BrewStylePrior.classic_9bar(),
        )
        run_c9 = OptimizationRun(
            run_id="run_c9",
            context=ctx_c9,
            comparison_mode=ComparisonMode.BEST_INCUMBENT,
            recipe_space=space,
            created_at=100,
            configuration_version=cfg.effective_configuration_version,
        )
        r1_c9 = RecipePoint.create("run_c9", space, 25.0, 18.0, 36.0, created_at=100)
        s1_c9 = PreferenceShot(
            shot_id="s1_c9",
            recipe_id=r1_c9.recipe_id,
            optimization_run_id="run_c9",
            sequence_number=1,
            started_at=100,
            completed_at=115,
            status=PhysicalShotStatus.VALID,
            telemetry_available=True,
            trace_feature_names=TRACE_FEATURE_NAMES,
            trace_features=_trace_features_for(mean_p=1.5, mean_q=2.60),  # G = 2.12 >> Classic target!
        )
        st1_c9 = OptimizerState(
            optimization_run_id="run_c9",
            configuration_version=cfg.effective_configuration_version,
            random_seed=17,
            iteration=0,
            incumbent_shot_id="s1_c9",
            previous_valid_shot_id="s1_c9",
            trust_region_state=TrustRegionState(center=r1_c9.normalized_x, length=cfg.trust_region.initial_length),
            model_checkpoint=None,
            trace_model_checkpoint=None,
            updated_at=115,
        )
        out_c9 = opt.suggest(run=run_c9, recipes=[r1_c9], shots=[s1_c9], comparisons=[], state=st1_c9, now=120)
        self.assertLess(out_c9.suggestion.recipe.grind_size, 25.0)  # Strictly finer!
        self.assertLessEqual(abs(out_c9.suggestion.recipe.grind_size - 25.0), 4.0 + 1e-6)

        # C. Local taste preferences override the physics prior!
        # User runs SOUP profile, tries coarser (29.0) and even coarser (33.0), but consistently prefers FINER (25.0 > 29.0, 22.0 > 25.0).
        r2 = RecipePoint.create("run_soup", space, 29.0, 18.0, 36.0, created_at=200)
        r3 = RecipePoint.create("run_soup", space, 22.0, 18.0, 36.0, created_at=300)
        r4 = RecipePoint.create("run_soup", space, 20.0, 18.0, 36.0, created_at=400)
        s2 = PreferenceShot("s2", r2.recipe_id, "run_soup", 2, 200, 225, PhysicalShotStatus.VALID, True, trace_feature_names=TRACE_FEATURE_NAMES, trace_features=_trace_features_for(2.0, 2.2))
        s3 = PreferenceShot("s3", r3.recipe_id, "run_soup", 3, 300, 330, PhysicalShotStatus.VALID, True, trace_feature_names=TRACE_FEATURE_NAMES, trace_features=_trace_features_for(3.0, 1.7))
        s4 = PreferenceShot("s4", r4.recipe_id, "run_soup", 4, 400, 435, PhysicalShotStatus.VALID, True, trace_feature_names=TRACE_FEATURE_NAMES, trace_features=_trace_features_for(3.4, 1.5))
        cmps = [
            PreferenceComparison("c1", "run_soup", "s2", "s1", PreferenceLabel.ANCHOR_BETTER, ComparisonMode.BEST_INCUMBENT, 230),
            PreferenceComparison("c2", "run_soup", "s3", "s1", PreferenceLabel.NEW_BETTER, ComparisonMode.BEST_INCUMBENT, 335),
            PreferenceComparison("c3", "run_soup", "s4", "s3", PreferenceLabel.NEW_BETTER, ComparisonMode.BEST_INCUMBENT, 440),
        ]
        st4 = OptimizerState(
            optimization_run_id="run_soup",
            configuration_version=cfg.effective_configuration_version,
            random_seed=17,
            iteration=3,
            incumbent_shot_id="s4",
            previous_valid_shot_id="s4",
            trust_region_state=TrustRegionState(center=r4.normalized_x, length=cfg.trust_region.initial_length),
            model_checkpoint=None,
            trace_model_checkpoint=None,
            updated_at=440,
        )
        # Direct incumbent recommendation strictly returns the user's winning finer shot s4 (dial 20.0), never overridden!
        rec_best = opt.recommend_evaluated(run=run_soup, recipes=[r1, r2, r3, r4], shots=[s1, s2, s3, s4], comparisons=cmps, state=st4)
        self.assertEqual(rec_best.recipe.grind_size, 20.0)
        # And the next CPBO suggestion stays anchored around the user's winning finer neighborhood (never leaps back to rejected 29.0!).
        out_after_taste = opt.suggest(run=run_soup, recipes=[r1, r2, r3, r4], shots=[s1, s2, s3, s4], comparisons=cmps, state=st4, now=450)
        self.assertLess(out_after_taste.suggestion.recipe.grind_size, 29.0)
        self.assertLessEqual(abs(out_after_taste.suggestion.recipe.grind_size - 20.0), 8.0 + 1e-6)

    def test_closed_loop_four_shot_soup_dial_in_steps_safely_into_target_regime(self) -> None:
        # True grinder physics: log(G) = -0.80 + 0.12 * (grind - 25.0) - 0.08 * (dose - 18.0)
        # Shot 1 starts at Classic dial 25.0 (G = 0.45); target SOUP window (G ~ 1.90) lives around dial ~37.
        def _sim_conductance(grind: float, dose: float) -> float:
            return math.exp(-0.80 + 0.12 * (grind - 25.0) - 0.08 * (dose - 18.0))

        def _sim_p_q(g: float) -> tuple[float, float]:
            # Under SOUP 2.5 bar max pressure / 5 mL/s cap: pressure relaxes naturally as puck opens.
            p = max(0.8, min(9.0, (2.4 / max(g, 0.2)) ** 2))
            p = min(p, 2.5) if g > 0.9 else min(9.0, p)
            q = g * math.sqrt(p)
            return p, q

        space = RecipeSpace(
            grind=RecipeParameter("grind_size", 0.0, 50.0, 0.5, "step"),
            dose=RecipeParameter("dose_g", 16.0, 20.0, 0.1, "g"),
            target_output=RecipeParameter("target_output_g", 15.0, 95.0, 0.5, "g"),
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
        )
        cfg = CPBOConfig(
            model=PreferenceGPConfig(fit_steps=35, likelihood_samples=24),
            acquisition=MESConfig(sobol_candidate_count=64, local_candidate_count=16, posterior_max_function_samples=64, gumbel_maximum_samples=256),
            trust_region=TrustRegionConfig.safe_wide_search(max_grind_step_per_shot=4.0, max_dose_step_per_shot_g=1.0),
            hydraulic_prior=HydraulicPriorConfig(enabled=True, prior_weight=1.0),
            recipe_domain=RecipeDomain.for_basket(18.0),
        )
        opt = ConsecutivePreferentialBayesianOptimizer(cfg)
        ctx = OptimizationRunContext(
            install_id="inst1",
            machine_id="gm1",
            bean_context_id="bean_closed_loop",
            grinder_context_id="df64",
            profile_id="big_sur_soup",
            controller_mode=ControllerMode.NEUBAY_RL,
            style_prior=BrewStylePrior.soup(),
        )
        run = OptimizationRun("run_cl", ctx, ComparisonMode.BEST_INCUMBENT, space, 100, cfg.effective_configuration_version)

        r1 = RecipePoint.create("run_cl", space, 25.0, 18.0, 36.0, created_at=100)
        g1 = _sim_conductance(25.0, 18.0)
        p1, q1 = _sim_p_q(g1)
        s1 = PreferenceShot("s1", r1.recipe_id, "run_cl", 1, 100, 130, PhysicalShotStatus.VALID, True, trace_feature_names=TRACE_FEATURE_NAMES, trace_features=_trace_features_for(p1, q1))

        recipes = [r1]
        shots = [s1]
        comparisons: list[PreferenceComparison] = []
        incumbent_id = "s1"
        incumbent_g = g1
        tr_state = TrustRegionState(center=r1.normalized_x, length=cfg.trust_region.initial_length)
        target_g = derive_profile_hydraulic_target(BrewStylePrior.soup(), dose_g=18.0).target_conductance

        suggested_grinds: list[float] = [25.0]
        for step_idx in range(1, 4):
            state = OptimizerState(
                optimization_run_id="run_cl",
                configuration_version=cfg.effective_configuration_version,
                random_seed=23,
                iteration=step_idx - 1,
                incumbent_shot_id=incumbent_id,
                previous_valid_shot_id=shots[-1].shot_id,
                trust_region_state=tr_state,
                model_checkpoint=None,
                trace_model_checkpoint=None,
                updated_at=100 + step_idx * 100,
            )
            out = opt.suggest(run=run, recipes=recipes, shots=shots, comparisons=comparisons, state=state, now=110 + step_idx * 100)
            nxt = out.suggestion.recipe
            prev_anchor = next(r for r in recipes if r.recipe_id == next(s for s in shots if s.shot_id == incumbent_id).recipe_id)
            max_allowed_step = 4.0 if step_idx == 1 else 8.0
            self.assertLessEqual(abs(nxt.grind_size - prev_anchor.grind_size), max_allowed_step + 1e-6)
            self.assertGreaterEqual(nxt.dose_g, 16.0)
            self.assertLessEqual(nxt.dose_g, 20.0)
            self.assertAlmostEqual(nxt.target_output_g, 36.0, places=5)

            g_new = _sim_conductance(nxt.grind_size, nxt.dose_g)
            p_new, q_new = _sim_p_q(g_new)
            sid = f"s{step_idx + 1}"
            shot_new = PreferenceShot(sid, nxt.recipe_id, "run_cl", step_idx + 1, 120 + step_idx * 100, 145 + step_idx * 100, PhysicalShotStatus.VALID, True, trace_feature_names=TRACE_FEATURE_NAMES, trace_features=_trace_features_for(p_new, q_new))
            # Oracle user prefers whichever shot is closer in log-conductance to SOUP target.
            err_new = abs(math.log(g_new) - math.log(target_g))
            err_inc = abs(math.log(incumbent_g) - math.log(target_g))
            label = PreferenceLabel.NEW_BETTER if err_new < err_inc else PreferenceLabel.ANCHOR_BETTER
            comparisons.append(PreferenceComparison(f"c{step_idx}", "run_cl", sid, incumbent_id, label, ComparisonMode.BEST_INCUMBENT, 150 + step_idx * 100))
            recipes.append(nxt)
            shots.append(shot_new)
            suggested_grinds.append(nxt.grind_size)
            if label == PreferenceLabel.NEW_BETTER:
                incumbent_id = sid
                incumbent_g = g_new
                tr_state = TrustRegionState(center=nxt.normalized_x, length=tr_state.length)

        # Shot 2 moved safely coarser (<= +4), and by Shot 4 we are squarely inside the SOUP hydraulic window!
        self.assertGreater(suggested_grinds[1], 25.0)
        self.assertLessEqual(suggested_grinds[1], 29.0 + 1e-6)
        self.assertGreater(suggested_grinds[-1], suggested_grinds[1])
        self.assertGreaterEqual(incumbent_g, 1.25)

    def test_invalid_inputs_are_rejected_at_domain_and_optimizer_boundaries(self) -> None:
        with self.assertRaises(ValueError):
            RecipeDomain.for_basket(basket_size_g=2.0)
        with self.assertRaises(ValueError):
            RecipeDomain.for_basket(basket_size_g=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RecipeDomain.for_basket(basket_size_g=18.0, dose_margin_g=0.0)
        with self.assertRaises(ValueError):
            MonotonicConductanceModel.fit([])
        with self.assertRaises(ValueError):
            ConductanceObservation(coarser_steps=float("nan"), dose_g=18.0, conductance=1.0)
        with self.assertRaises(ValueError):
            ConductanceObservation(coarser_steps=20.0, dose_g=18.0, conductance=-0.5)
        with self.assertRaises(ValueError):
            HydraulicPriorConfig(prior_weight=-0.1)
        with self.assertRaises(ValueError):
            TrustRegionConfig.safe_wide_search(max_grind_step_per_shot=0.0)
        self.assertIsNone(compute_shot_conductance(0.0, 9.0))
        self.assertIsNone(compute_shot_conductance(float("nan"), 9.0))


if __name__ == "__main__":
    unittest.main()
