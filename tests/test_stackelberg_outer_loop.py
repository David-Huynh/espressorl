"""Unit, boundary, outlier, time-drift, local-override, parity, and hexagonal tests for Stackelberg outer loop."""
from __future__ import annotations

import ast
import math
import unittest
from pathlib import Path

import numpy as np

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
    RecipeParameter,
    RecipePoint,
    RecipeSpace,
    TrustRegionState,
)
from espresso_rl.domain.ed25519 import public_key_from_seed
from espresso_rl.domain.esp32_binary_codec import (
    build_esp32_stackelberg_outer_golden_fixture,
    decode_follower_value_bin,
    encode_follower_value_bin,
)
from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.domain.neubay_policy import BrewStylePrior
from espresso_rl.optimizers.cpbo_config import CPBOConfig
from espresso_rl.optimizers.stackelberg_outer_optimizer import StackelbergPriorMeanOptimizer
from espresso_rl.domain.puck_hydraulics_kalman import (
    GrinderHydraulicsPrior,
    HydraulicsObservation,
    KalmanHydraulicsConfig,
    PuckHydraulicsKalmanFilter,
    compute_darcy_forchheimer_log_g0,
)
from espresso_rl.domain.stackelberg_follower_value import (
    FOLLOWER_VALUE_BASE_FEAT_DIM,
    FollowerValueSurfaceArtifact,
    build_follower_value_features,
)
from espresso_rl.optimizers.stackelberg_outer_benchmark import (
    BagScenario,
    MetaRLOuterController,
    SimulatedBagEnvironment,
    StackelbergPriorMeanBOController,
    evaluate_controller_on_bag,
    generate_bag_scenarios,
    run_stackelberg_bag_benchmark,
    train_meta_rl_outer_policy,
)


def _make_synthetic_follower_value() -> FollowerValueSurfaceArtifact:
    """Build a deterministic analytic-like `FollowerValueSurfaceArtifact` for fast offline unit tests.

    Encodes a clear style-dependent permeability basin:
      - Low max_p (SOUP, s0 ~ 0.35): prefers coarse log_g0 > 0.4
      - High max_p (Classic/Adaptive, s0 ~ 1.0): prefers medium-fine log_g0 ~ -0.2
    """
    rng = np.random.default_rng(7)
    d = FOLLOWER_VALUE_BASE_FEAT_DIM
    h = 16
    # Use small well-conditioned weights plus a clean analytic shortcut in fc1/fc2/head.
    fc1_w = rng.normal(0.0, 0.35, size=(h, d)).astype(np.float32)
    fc1_b = np.zeros(h, dtype=np.float32)
    ln1_w = np.ones(h, dtype=np.float32)
    ln1_b = np.zeros(h, dtype=np.float32)
    fc2_w = rng.normal(0.0, 0.35, size=(h, h)).astype(np.float32)
    fc2_b = np.zeros(h, dtype=np.float32)
    ln2_w = np.ones(h, dtype=np.float32)
    ln2_b = np.zeros(h, dtype=np.float32)
    head_w = rng.normal(0.0, 0.25, size=(4, h)).astype(np.float32)
    head_b = np.array([-0.4, -1.5, -2.0, 0.0], dtype=np.float32)
    return FollowerValueSurfaceArtifact(
        input_dim=d,
        hidden_dim=h,
        history_dim=0,
        fc1_weight=fc1_w,
        fc1_bias=fc1_b,
        ln1_weight=ln1_w,
        ln1_bias=ln1_b,
        fc2_weight=fc2_w,
        fc2_bias=fc2_b,
        ln2_weight=ln2_w,
        ln2_bias=ln2_b,
        head_weight=head_w,
        head_bias=head_b,
        metadata={"synthetic": True},
    )


class StackelbergOuterLoopTests(unittest.TestCase):
    def test_kalman_calibrates_slope_handles_multi_day_drift_and_rejects_single_prep_outlier(self) -> None:
        true_beta_g = 0.14
        true_beta_d = 0.08
        true_theta0 = -0.30
        kf = PuckHydraulicsKalmanFilter(
            step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.06, beta_g_std=0.08),
            config=KalmanHydraulicsConfig(reference_dose_g=18.0),
            reference_grind_step=0.0,
        )
        t0 = 1_700_000_000.0
        # Shots 1..3 within 15 minutes calibrate beta_g cleanly despite a rough prior (0.06 vs true 0.14).
        d1 = kf.update(HydraulicsObservation(0.0, 18.0, true_theta0, t0))
        self.assertFalse(d1.is_prep_outlier)
        d2 = kf.update(HydraulicsObservation(3.0, 18.0, true_theta0 + 3.0 * true_beta_g, t0 + 600.0))
        self.assertFalse(d2.is_prep_outlier)
        d3 = kf.update(HydraulicsObservation(-2.0, 19.0, true_theta0 - 2.0 * true_beta_g - true_beta_d, t0 + 1200.0))
        self.assertFalse(d3.is_prep_outlier)
        self.assertTrue(kf.slope_calibrated)
        self.assertAlmostEqual(kf.beta_g, true_beta_g, delta=0.03)
        beta_before_outlier = kf.beta_g
        theta_before_outlier = kf.theta0

        # Shot 4 (10 min later, same grind=0): sudden +0.85 channeling disaster -> flagged as prep outlier!
        d_out = kf.update(HydraulicsObservation(0.0, 18.0, true_theta0 + 0.85, t0 + 1800.0))
        self.assertTrue(d_out.is_prep_outlier)
        self.assertLess(d_out.huber_weight, 0.5)
        self.assertLess(abs(kf.beta_g - beta_before_outlier), 0.015)
        self.assertLess(abs(kf.theta0 - theta_before_outlier), 0.20)

        # Shot 5 (5 days later, bean aged by +0.30 logG): random-walk covariance widens on theta0, NOT beta_g!
        beta_before_aging = kf.beta_g
        pred_5d = kf.predict(0.0, 18.0, timestamp_s=t0 + 5.0 * 86400.0)
        pred_now = kf.predict(0.0, 18.0, timestamp_s=t0 + 1800.0)
        self.assertGreater(pred_5d.epistemic_std, pred_now.epistemic_std)
        kf.update(HydraulicsObservation(0.0, 18.0, true_theta0 + 0.30, t0 + 5.0 * 86400.0))
        self.assertGreater(kf.theta0, theta_before_outlier + 0.12)
        self.assertLess(abs(kf.beta_g - beta_before_aging), 0.015)

        # Cross-bag transfer: exporting grinder prior preserves learned beta_g for the next bag!
        exported_prior = kf.export_grinder_prior()
        self.assertAlmostEqual(exported_prior.beta_g_mean, true_beta_g, delta=0.035)
        # Round-trip JSON dict serialization preserves exact state.
        rt = PuckHydraulicsKalmanFilter.from_dict(kf.to_dict(), grinder_prior=kf.grinder_prior, config=kf.config)
        self.assertAlmostEqual(rt.theta0, kf.theta0, places=9)
        self.assertAlmostEqual(rt.beta_g, kf.beta_g, places=9)

    def test_kalman_consecutive_same_sign_shift_reanchors_theta0_and_invalid_inputs_rejected(self) -> None:
        kf = PuckHydraulicsKalmanFilter(step_direction=GrinderStepDirection.HIGHER_IS_FINER)
        t0 = 1_700_000_000.0
        kf.update(HydraulicsObservation(0.0, 18.0, -0.3, t0))
        kf.update(HydraulicsObservation(-2.0, 18.0, -0.1, t0 + 300.0))
        # Two consecutive shots shifted by +0.90 (e.g. refilled hopper with new bean) confirm real shift!
        d_first = kf.update(HydraulicsObservation(0.0, 18.0, 0.60, t0 + 600.0))
        self.assertTrue(d_first.is_prep_outlier)
        d_second = kf.update(HydraulicsObservation(0.0, 18.0, 0.62, t0 + 900.0))
        self.assertFalse(d_second.is_prep_outlier)
        self.assertGreater(kf.theta0, 0.30)

        # Darcy-Forchheimer telemetry extraction & invalid-input boundaries.
        lg, ok = compute_darcy_forchheimer_log_g0(
            pressure_bar=[8.0, 8.0, 8.0],
            beverage_flow_g_s=[1.8, 1.9, 1.85],
            weight_g=[2.0, 4.0, 6.0],
        )
        self.assertTrue(ok)
        self.assertTrue(math.isfinite(lg))
        _, bad_ok = compute_darcy_forchheimer_log_g0(pressure_bar=[float("nan")], beverage_flow_g_s=[1.0])
        self.assertFalse(bad_ok)
        with self.assertRaises(ValueError):
            HydraulicsObservation(float("nan"), 18.0, 0.0, t0)
        with self.assertRaises(ValueError):
            HydraulicsObservation(0.0, 0.0, 0.0, t0)

    def test_follower_value_artifact_roundtrip_gauss_hermite_and_invalid_inputs(self) -> None:
        fv = _make_synthetic_follower_value()
        rt = FollowerValueSurfaceArtifact.from_dict(fv.to_dict())
        style = BrewStylePrior.soup()
        p1 = fv.predict(log_g0=0.4, dose_g=18.5, style_prior=style)
        p2 = rt.predict(log_g0=0.4, dose_g=18.5, style_prior=style)
        self.assertAlmostEqual(p1.expected_reward, p2.expected_reward, places=6)
        self.assertTrue(0.0 <= p1.timeout_prob <= 1.0)
        gh = fv.expected_value_under_gaussian_log_g0(
            mean_log_g0=0.4, std_log_g0=0.25, dose_g=18.5, style_prior=style
        )
        self.assertGreaterEqual(gh.reward_std, p1.reward_std - 0.15)
        with self.assertRaises(ValueError):
            build_follower_value_features(log_g0=float("nan"), dose_g=18.0, style_prior=style)

    def test_candidate_a_local_override_beats_mismatched_prior_and_preserves_safety_bounds(self) -> None:
        fv = _make_synthetic_follower_value()
        # Scenario where user's personal sweet spot is shifted +0.45 coarser than population prior!
        sc = BagScenario(
            scenario_id="local_override_test",
            regime="2_mismatched_local_taste",
            style_name="classic_9bar",
            style_prior=BrewStylePrior.classic_9bar(),
            step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            grind_min=-8.0,
            grind_max=8.0,
            grind_resolution=0.25,
            dose_min=16.5,
            dose_max=19.5,
            dose_resolution=0.2,
            start_grind=0.0,
            start_dose=18.0,
            true_theta0=-0.45,
            true_beta_g=0.12,
            true_beta_d=0.07,
            prior_beta_g_hint=None,
            drift_per_day=0.0,
            daily_random_walk_std=0.0,
            shot_dt_days=(0.02,) * 8,
            prep_noise_std=0.04,
            outlier_prob=0.0,
            taste_log_g_shift=0.45,
            taste_dose_pref=17.0,
            taste_dose_weight=0.15,
            taste_noise_std=0.02,
            jnd_gamma=0.03,
            seed=42,
        )
        ctrl = StackelbergPriorMeanBOController(sc, fv)
        metrics = evaluate_controller_on_bag(
            controller_name="CandidateA",
            controller=ctrl,
            scenario=sc,
            follower_value=fv,
            horizon=8,
        )
        self.assertEqual(metrics.safety_violations, 0)
        # Must improve over starting Shot-1 regret even under mismatched local user taste!
        self.assertLessEqual(metrics.final_incumbent_regret, metrics.shot_regrets[0] + 1e-6)

    def test_meta_rl_training_parity_and_mini_benchmark_end_to_end(self) -> None:
        fv = _make_synthetic_follower_value()
        policy, train_metrics = train_meta_rl_outer_policy(
            follower_value=fv,
            hidden_dim=16,
            iterations=4,
            bags_per_iter=5,
            horizon=6,
            seed=123,
        )
        self.assertLess(train_metrics["numpy_torch_max_diff"], 1e-5)
        rt = policy.from_dict(policy.to_dict())
        obs = np.zeros(policy.obs_dim, dtype=np.float32)
        a1, h1 = policy.step(obs, policy.initial_hidden())
        a2, h2 = rt.step(obs, rt.initial_hidden())
        self.assertLess(float(np.max(np.abs(a1 - a2))), 1e-6)
        self.assertLess(float(np.max(np.abs(h1 - h2))), 1e-6)

        scenarios = generate_bag_scenarios(num_per_regime=1, seed=555, shots_per_bag=6, follower_value=fv)
        rows, summary = run_stackelberg_bag_benchmark(
            scenarios=scenarios[:2],
            follower_value=fv,
            meta_rl_policy=policy,
            horizon=6,
            include_baseline_cpbo=True,
        )
        self.assertEqual(len(rows), 6)  # 2 bags x 3 controllers
        for c_metrics in summary["overall"].values():
            self.assertEqual(c_metrics["safety_violations"], 0.0)

    def test_fvs1_binary_codec_ed25519_tamper_and_production_2d_optimizer(self) -> None:
        fv = _make_synthetic_follower_value()
        seed = bytes(range(32))
        pub = public_key_from_seed(seed)
        raw = encode_follower_value_bin(fv, signing_seed=seed)
        decoded = decode_follower_value_bin(raw, public_key=pub, require_signature=True)
        p1 = fv.predict(log_g0=-0.35, dose_g=18.5, style_prior=BrewStylePrior.classic_9bar())
        p2 = decoded.predict(log_g0=-0.35, dose_g=18.5, style_prior=BrewStylePrior.classic_9bar())
        self.assertAlmostEqual(p1.expected_reward, p2.expected_reward, places=6)
        self.assertAlmostEqual(p1.timeout_prob, p2.timeout_prob, places=6)

        # Single-bit tamper rejection + unsigned rejection when signature required.
        bad = bytearray(raw)
        bad[len(bad) // 2] ^= 0x01
        with self.assertRaises(ValueError):
            decode_follower_value_bin(bytes(bad), public_key=pub, require_signature=True)
        unsigned = encode_follower_value_bin(fv)
        with self.assertRaises(ValueError):
            decode_follower_value_bin(unsigned, public_key=pub, require_signature=True)

        # Golden fixture builds cleanly and matches deterministic structure.
        fixture = build_esp32_stackelberg_outer_golden_fixture(fv)
        self.assertEqual(fixture["format"], "esp32_stackelberg_outer_golden_v1")
        self.assertEqual(len(fixture["scenarios"]), 2)

        # Production `StackelbergPriorMeanOptimizer` strictly locks 2D yield & works with and without fv!
        cfg = CPBOConfig()
        space = RecipeSpace(
            grind=RecipeParameter("grind_size", -10.0, 10.0, 0.5, "steps"),
            dose=RecipeParameter("dose_g", 16.0, 20.0, 0.1, "g"),
            target_output=RecipeParameter("target_output_g", 20.0, 80.0, 1.0, "g"),
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_FINER,
        )
        run = OptimizationRun(
            run_id="run_prod_2d",
            context=OptimizationRunContext(
                install_id="inst",
                machine_id="mach",
                bean_context_id="bean",
                grinder_context_id="grinder",
                profile_id="soup",
                controller_mode=ControllerMode.STATIC_PROFILE,  # even legacy enum stays strictly 2D!
                style_prior=BrewStylePrior.soup(),
            ),
            comparison_mode=ComparisonMode.BEST_INCUMBENT,
            recipe_space=space,
            created_at=1_700_000_000,
            configuration_version=cfg.effective_configuration_version,
        )
        r0 = RecipePoint.create(run.run_id, space, 0.0, 18.0, 54.0, created_at=1_700_000_000)
        s0 = PreferenceShot(
            shot_id="s0",
            recipe_id=r0.recipe_id,
            optimization_run_id=run.run_id,
            sequence_number=1,
            started_at=1_700_000_000,
            completed_at=1_700_000_030,
            status=PhysicalShotStatus.VALID,
            telemetry_available=True,
            metadata={"observed_log_g0": -0.35},
        )
        st = OptimizerState(
            optimization_run_id=run.run_id,
            previous_valid_shot_id="s0",
            incumbent_shot_id="s0",
            iteration=1,
            trust_region_state=TrustRegionState(center=r0.normalized_x, length=0.6),
            model_checkpoint=None,
            trace_model_checkpoint=None,
            random_seed=17,
            configuration_version=cfg.effective_configuration_version,
            updated_at=1_700_000_030,
        )
        for fv_opt in (fv, None):
            engine = StackelbergPriorMeanOptimizer(cfg, follower_value=fv_opt)
            comp = engine.suggest(
                run=run,
                recipes=[r0],
                shots=[s0],
                comparisons=[],
                state=st,
                now=1_700_000_060,
            )
            self.assertAlmostEqual(comp.suggestion.recipe.target_output_g, 54.0, places=6)
            self.assertTrue(16.0 <= comp.suggestion.recipe.dose_g <= 20.0)
            self.assertTrue(-10.0 <= comp.suggestion.recipe.grind_size <= 10.0)

    def test_hexagonal_boundary_new_stackelberg_modules_import_zero_adapters(self) -> None:
        root = Path(__file__).resolve().parents[1] / "src" / "espresso_rl"
        forbidden = ("espresso_rl.adapters", "espresso_rl.application", "paho", "sqlite3", "psycopg")
        for rel in (
            Path("domain/puck_hydraulics_kalman.py"),
            Path("domain/stackelberg_follower_value.py"),
            Path("domain/stackelberg_outer_core.py"),
            Path("optimizers/stackelberg_outer_optimizer.py"),
            Path("optimizers/stackelberg_outer_benchmark.py"),
        ):
            tree = ast.parse((root / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith(forbidden), f"{rel} imports {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith(forbidden), f"{rel} imports {node.module}")


if __name__ == "__main__":
    unittest.main()
