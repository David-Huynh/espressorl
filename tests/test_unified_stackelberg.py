"""Unit, boundary, invalid-input, safety, follow-through, and architecture tests for UnifiedStackelbergController."""
from __future__ import annotations

import ast
import json
import math
import unittest
from pathlib import Path

from espresso_rl.domain.cpbo import PreferenceLabel
from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.domain.neubay_policy import (
    BrewStylePrior,
    STYLE_MODE_ADAPTIVE,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
)
from espresso_rl.domain.optimization import (
    CONTROL_MODE_FLOW_ONLY,
    CONTROL_MODE_PRESSURE_ONLY,
)
from espresso_rl.domain.puck_hydraulics_kalman import GrinderHydraulicsPrior
from espresso_rl.domain.stackelberg_follower_value import FollowerValueSurfaceArtifact
from espresso_rl.domain.stage2_personalization import Stage2IntentPoint
from espresso_rl.domain.unified_stackelberg import (
    UnifiedControlMode,
    UnifiedDecisionAxis,
    UnifiedShotObservation,
    UnifiedStackelbergConfig,
    UnifiedStackelbergController,
    unified_intent_to_style_prior,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAIN_FILE = REPO_ROOT / "src" / "espresso_rl" / "domain" / "unified_stackelberg.py"
BENCHMARK_FILE = REPO_ROOT / "src" / "espresso_rl" / "optimizers" / "unified_stackelberg_benchmark.py"
FV_ARTIFACT_CANDIDATES = (
    REPO_ROOT / "data" / "models" / "follower_value_v11.json",
    REPO_ROOT / "data" / "models" / "follower_value_v10.json",
)


def _load_real_fv_if_present() -> FollowerValueSurfaceArtifact | None:
    for path in FV_ARTIFACT_CANDIDATES:
        if path.exists():
            return FollowerValueSurfaceArtifact.from_dict(json.loads(path.read_text(encoding="utf-8")))
    return None


class UnifiedStackelbergTests(unittest.TestCase):
    def test_hexagonal_import_boundary_pure_domain(self) -> None:
        """Core domain module must never import torch, adapters, application, or optimizers."""
        tree = ast.parse(DOMAIN_FILE.read_text(encoding="utf-8"))
        forbidden_prefixes = (
            "torch",
            "espresso_rl.adapters",
            "espresso_rl.application",
            "espresso_rl.optimizers",
            "sqlite3",
            "paho",
            "requests",
        )
        found: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.append(node.module)
        for mod in found:
            for bad in forbidden_prefixes:
                self.assertFalse(
                    mod == bad or mod.startswith(bad + "."),
                    f"Forbidden import {mod!r} in pure domain file {DOMAIN_FILE}",
                )

    def test_hexagonal_import_boundary_optimizers_benchmark(self) -> None:
        """Optimizers benchmark must never import adapters or concrete infrastructure drivers."""
        tree = ast.parse(BENCHMARK_FILE.read_text(encoding="utf-8"))
        forbidden_prefixes = ("espresso_rl.adapters", "sqlite3", "paho", "requests")
        found: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.append(node.module)
        for mod in found:
            for bad in forbidden_prefixes:
                self.assertFalse(
                    mod == bad or mod.startswith(bad + "."),
                    f"Forbidden import {mod!r} in optimizers file {BENCHMARK_FILE}",
                )

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            UnifiedStackelbergConfig(grind_min=10.0, grind_max=5.0)
        with self.assertRaises(ValueError):
            UnifiedStackelbergConfig(dose_min_g=2.0, dose_max_g=20.0)
        with self.assertRaises(ValueError):
            UnifiedStackelbergConfig(ratio_min=1.0, ratio_max=3.5)
        with self.assertRaises(ValueError):
            UnifiedStackelbergConfig(switching_cost_hw=-0.1)
        with self.assertRaises(ValueError):
            UnifiedStackelbergConfig(gp_noise_sigma=math.nan)

        with self.assertRaises(ValueError):
            UnifiedShotObservation(
                shot_id="",
                timestamp_s=0.0,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.4,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
            )
        with self.assertRaises(ValueError):
            UnifiedShotObservation(
                shot_id="s1",
                timestamp_s=math.inf,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.4,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
            )
        with self.assertRaises(ValueError):
            UnifiedShotObservation(
                shot_id="s1",
                timestamp_s=0.0,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=math.nan,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
            )
        with self.assertRaises(ValueError):
            UnifiedShotObservation(
                shot_id="s1",
                timestamp_s=0.0,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.4,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
                realized_flow_mode_frac=1.5,
            )
        with self.assertRaises(ValueError):
            UnifiedShotObservation(
                shot_id="s1",
                timestamp_s=0.0,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.4,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
                applied_max_pressure_bar=math.nan,
            )
        with self.assertRaises(ValueError):
            UnifiedShotObservation(
                shot_id="s1",
                timestamp_s=0.0,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.4,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
                applied_max_pressure_bar=20.0,
            )
        with self.assertRaises(ValueError):
            UnifiedShotObservation(
                shot_id="s1",
                timestamp_s=0.0,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.4,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
                applied_target_ratio=0.1,
            )

        ctrl = UnifiedStackelbergController(initial_grind_step=0.0, initial_dose_g=18.0)
        ctrl.record_shot(
            UnifiedShotObservation(
                shot_id="s1",
                timestamp_s=100.0,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.45,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
            )
        )
        with self.assertRaises(ValueError):
            ctrl.record_shot(
                UnifiedShotObservation(
                    shot_id="s1",
                    timestamp_s=200.0,
                    actual_grind_step=0.0,
                    actual_dose_g=18.0,
                    observed_log_g0=-0.45,
                    realized_ratio=2.0,
                    realized_peak_pressure_bar=9.0,
                )
            )
        with self.assertRaises(ValueError):
            ctrl.record_comparison("s1", "s1", PreferenceLabel.NEW_BETTER)
        with self.assertRaises(ValueError):
            ctrl.record_comparison("s1", "missing", PreferenceLabel.NEW_BETTER)

    def test_aborted_and_ignored_shots_never_corrupt_state(self) -> None:
        ctrl = UnifiedStackelbergController(initial_grind_step=0.0, initial_dose_g=18.0)
        ctrl.record_shot(
            UnifiedShotObservation(
                shot_id="valid1",
                timestamp_s=100.0,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.45,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
            )
        )
        theta_before = ctrl.kalman.theta0
        obs_before = ctrl.kalman.observation_count

        diag = ctrl.record_shot(
            UnifiedShotObservation(
                shot_id="aborted1",
                timestamp_s=200.0,
                actual_grind_step=10.0,
                actual_dose_g=18.0,
                observed_log_g0=1.20,
                realized_ratio=0.1,
                realized_peak_pressure_bar=0.0,
                shot_time_s=0.5,
                aborted_or_ignored=True,
            )
        )
        self.assertIsNone(diag)
        self.assertEqual(ctrl.valid_shot_count, 1)
        self.assertEqual(ctrl.ignored_shot_count, 1)
        self.assertEqual(ctrl.kalman.observation_count, obs_before)
        self.assertAlmostEqual(ctrl.kalman.theta0, theta_before, places=9)
        self.assertEqual(ctrl.incumbent_shot_id, "valid1")
        with self.assertRaises(ValueError):
            ctrl.record_comparison("aborted1", "valid1", PreferenceLabel.NEW_BETTER)

    def test_realized_follow_through_overrides_requested_proposal(self) -> None:
        """If the user ignores a grind/intent recommendation, actual realized shot data governs state."""
        fv = _load_real_fv_if_present()
        ctrl = UnifiedStackelbergController(
            config=UnifiedStackelbergConfig(
                mode=UnifiedControlMode.FULL_ADAPTIVE,
                step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            ),
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            follower_value=fv,
        )
        prop1 = ctrl.suggest_next_shot(now_timestamp_s=0.0)
        self.assertEqual(prop1.grind_delta_steps, 0.0)
        self.assertEqual(prop1.dose_delta_g, 0.0)

        # User ignores initial grind=0.0 / dose=18.0 and actually pulls grind=3.5 / dose=19.0 / ratio=2.6 / P=6.2!
        ctrl.record_shot(
            UnifiedShotObservation(
                shot_id="s1",
                timestamp_s=100.0,
                actual_grind_step=3.5,
                actual_dose_g=19.0,
                observed_log_g0=-0.10,
                realized_ratio=2.6,
                realized_peak_pressure_bar=6.2,
            )
        )
        prop2 = ctrl.suggest_next_shot(now_timestamp_s=200.0)
        # If PROFILE_INTENT, must anchor strictly on ACTUAL grind=3.5, dose=19.0 (NOT initial 0.0/18.0)!
        if prop2.axis == UnifiedDecisionAxis.PROFILE_INTENT:
            self.assertAlmostEqual(prop2.grind_step, 3.5, places=6)
            self.assertAlmostEqual(prop2.dose_g, 19.0, places=6)
            self.assertEqual(prop2.grind_delta_steps, 0.0)
            self.assertEqual(prop2.dose_delta_g, 0.0)
        else:
            # Even if hardware moves, delta is computed from actual grind=3.5 / dose=19.0!
            self.assertAlmostEqual(prop2.grind_step - 3.5, prop2.grind_delta_steps, places=4)
            self.assertAlmostEqual(prop2.dose_g - 19.0, prop2.dose_delta_g, places=4)

    def test_hard_safety_bounds_and_step_caps_preserved(self) -> None:
        fv = _load_real_fv_if_present()
        cfg = UnifiedStackelbergConfig(
            mode=UnifiedControlMode.PROFILE_LOCKED,
            grind_min=-5.0,
            grind_max=5.0,
            grind_resolution=0.5,
            dose_min_g=17.0,
            dose_max_g=19.0,
            max_grind_step_uncalibrated=2.0,
            max_grind_step_calibrated=4.0,
            max_dose_step_g=0.5,
            step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
        )
        ctrl = UnifiedStackelbergController(
            config=cfg,
            initial_grind_step=4.0,
            initial_dose_g=18.0,
            equipped_style_prior=BrewStylePrior.soup(),
            follower_value=fv,
            grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.10, beta_g_std=0.04),
        )
        # Choked fine shot at grind=4.0 (close to grind_max=5.0) wanting huge coarsen for SOUP.
        ctrl.record_shot(
            UnifiedShotObservation(
                shot_id="s1",
                timestamp_s=100.0,
                actual_grind_step=4.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.85,
                realized_ratio=2.2,
                realized_peak_pressure_bar=3.5,
                realized_flow_mode_frac=1.0,
                shot_time_s=60.0,
                timed_out=True,
            )
        )
        prop = ctrl.suggest_next_shot(now_timestamp_s=200.0)
        self.assertLessEqual(prop.grind_step, 5.0)
        self.assertGreaterEqual(prop.grind_step, -5.0)
        self.assertLessEqual(abs(prop.grind_delta_steps), 2.0 + 1e-6)
        self.assertLessEqual(abs(prop.dose_delta_g), 0.5 + 1e-6)
        self.assertTrue(prop.safety_clamped)
        self.assertEqual(prop.style_prior.style_id, BrewStylePrior.soup().style_id)

    def test_profile_locked_soup_dials_in_and_holds(self) -> None:
        """PROFILE_LOCKED Big Sur SOUP starting at fine logG0=-0.45 must coarsen to ~+0.55 and hold."""
        fv = _load_real_fv_if_present()
        cfg = UnifiedStackelbergConfig(
            mode=UnifiedControlMode.PROFILE_LOCKED,
            grind_min=-20.0,
            grind_max=20.0,
            grind_resolution=0.5,
            allow_dose_optimization=False,
            step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            max_grind_step_uncalibrated=4.0,
            max_grind_step_calibrated=8.0,
        )
        ctrl = UnifiedStackelbergController(
            config=cfg,
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            equipped_style_prior=BrewStylePrior.soup(),
            follower_value=fv,
            grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.10, beta_g_std=0.03),
        )
        true_beta = 0.10
        g_cur = 0.0
        for s in range(8):
            prop = ctrl.suggest_next_shot(now_timestamp_s=float(s * 600))
            self.assertEqual(prop.axis, UnifiedDecisionAxis.HARDWARE_GRIND_DOSE)
            self.assertEqual(prop.style_prior.primary_pump_mode, STYLE_MODE_FLOW)
            self.assertAlmostEqual(prop.intent.max_pressure_bar, 3.5, places=2)
            g_cur = prop.grind_step
            lg = -0.45 + true_beta * g_cur
            sid = f"s{s}"
            ctrl.record_shot(
                UnifiedShotObservation(
                    shot_id=sid,
                    timestamp_s=float(s * 600),
                    actual_grind_step=g_cur,
                    actual_dose_g=18.0,
                    observed_log_g0=lg,
                    realized_ratio=3.2,
                    realized_peak_pressure_bar=3.2,
                    realized_flow_mode_frac=1.0,
                    shot_time_s=58.0 if lg < -0.2 else 22.0,
                    timed_out=lg < -0.2,
                )
            )
            if s > 0:
                anc_id = ctrl.incumbent_shot_id
                assert anc_id is not None and anc_id != sid
                anc_lg = ctrl.incumbent_observation.observed_log_g0  # type: ignore[union-attr]
                assert anc_lg is not None
                # True optimum at lg = +0.55
                new_better = abs(lg - 0.55) < abs(anc_lg - 0.55) - 0.05
                lbl = PreferenceLabel.NEW_BETTER if new_better else PreferenceLabel.ANCHOR_BETTER
                ctrl.record_comparison(sid, anc_id, lbl)

        final_lg = -0.45 + true_beta * g_cur
        self.assertGreater(final_lg, 0.25, f"PROFILE_LOCKED SOUP failed to coarsen from -0.45: got {final_lg}")
        last_prop = ctrl.suggest_next_shot(now_timestamp_s=5400.0)
        self.assertEqual(last_prop.grind_delta_steps, 0.0, "PROFILE_LOCKED should hold once converged")

    def test_full_adaptive_single_axis_and_g0_wall_unlock_to_soup(self) -> None:
        """Strict single-axis + G0-wall corridor unlock from Fine Classic (-0.45) to Flow-Mode SOUP."""
        fv = _load_real_fv_if_present()
        if fv is None:
            self.skipTest("follower_value_v10.json not present")
        cfg = UnifiedStackelbergConfig(
            mode=UnifiedControlMode.FULL_ADAPTIVE,
            allow_dose_optimization=False,
            step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            max_grind_step_uncalibrated=4.0,
            max_grind_step_calibrated=8.0,
        )
        ctrl = UnifiedStackelbergController(
            config=cfg,
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            follower_value=fv,
            grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.10, beta_g_std=0.03),
        )
        true_beta = 0.10

        def soup_score(lg: float, ratio: float, peak_p: float) -> float:
            # Ideal True SOUP: peak_p ~ 3.0 bar, ratio ~ 3.2x, lg ~ +0.50
            return -0.50 * abs(peak_p - 3.0) - 0.80 * abs(ratio - 3.2) - 0.40 * abs(lg - 0.50)

        unlock_seen = False
        flow_soup_seen = False
        prev_intent: Stage2IntentPoint | None = None
        for s in range(12):
            prop = ctrl.suggest_next_shot(now_timestamp_s=float(s * 600))
            if s > 0:
                if prop.axis == UnifiedDecisionAxis.PROFILE_INTENT:
                    self.assertEqual(prop.grind_delta_steps, 0.0)
                    self.assertEqual(prop.dose_delta_g, 0.0)
                else:
                    # Strict non-confounding: hardware move holds incumbent intent fixed!
                    inc_obs = ctrl.incumbent_observation
                    assert inc_obs is not None
                    self.assertAlmostEqual(prop.intent.target_ratio, inc_obs.realized_ratio, places=2)
                    self.assertAlmostEqual(prop.intent.max_pressure_bar, inc_obs.realized_peak_pressure_bar, places=2)
            if prop.triggered_corridor_unlock:
                unlock_seen = True
            if prop.style_prior.primary_pump_mode == STYLE_MODE_FLOW and prop.intent.max_pressure_bar <= 4.0:
                flow_soup_seen = True

            g_cur = prop.grind_step
            lg = -0.45 + true_beta * g_cur
            # Simulate realistic pressure & ratio realization
            r_real = 2.0 if s == 0 else prop.intent.target_ratio
            p_real = 9.5 if s == 0 else prop.intent.max_pressure_bar
            fm = 1.0 if prop.style_prior.primary_pump_mode == STYLE_MODE_FLOW else 0.0
            sid = f"s{s}"
            ctrl.record_shot(
                UnifiedShotObservation(
                    shot_id=sid,
                    timestamp_s=float(s * 600),
                    actual_grind_step=g_cur,
                    actual_dose_g=18.0,
                    observed_log_g0=lg,
                    realized_ratio=r_real,
                    realized_peak_pressure_bar=p_real,
                    realized_flow_mode_frac=fm,
                    shot_time_s=20.0 if lg > 0.1 else 36.0,
                    timed_out=False,
                )
            )
            if s > 0:
                anc_id = ctrl.incumbent_shot_id
                anc_obs = ctrl.incumbent_observation
                assert anc_id is not None and anc_obs is not None and anc_obs.observed_log_g0 is not None
                sc_new = soup_score(lg, r_real, p_real)
                sc_anc = soup_score(anc_obs.observed_log_g0, anc_obs.realized_ratio, anc_obs.realized_peak_pressure_bar)
                lbl = PreferenceLabel.NEW_BETTER if sc_new > sc_anc + 0.02 else PreferenceLabel.ANCHOR_BETTER
                ctrl.record_comparison(sid, anc_id, lbl)
            prev_intent = prop.intent

        self.assertIsNotNone(prev_intent)
        self.assertTrue(unlock_seen, "Expected G0-wall corridor unlock to fire for SOUP user starting at fine Classic")
        self.assertTrue(flow_soup_seen, "Expected controller to engage Flow-Mode SOUP (max_P <= 4.0) after unlock")
        final_prop = ctrl.suggest_next_shot(now_timestamp_s=7800.0)
        self.assertLessEqual(final_prop.intent.max_pressure_bar, 4.2)
        self.assertGreaterEqual(final_prop.intent.target_ratio, 2.7)
        self.assertGreater(final_prop.predicted_log_g0, 0.05)

    def test_bean_aging_drift_automatically_wakes_up_hardware_grind(self) -> None:
        """Without toggling any Stage 1/2 mode, aging logG0 drift must wake up HARDWARE_GRIND_DOSE to fine up."""
        fv = _load_real_fv_if_present()
        if fv is None:
            self.skipTest("follower_value_v10.json not present")
        cfg = UnifiedStackelbergConfig(
            mode=UnifiedControlMode.FULL_ADAPTIVE,
            allow_dose_optimization=False,
            step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
        )
        ctrl = UnifiedStackelbergController(
            config=cfg,
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            follower_value=fv,
            grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.10, beta_g_std=0.03),
        )
        # Shots 1-3 stable Classic 9-bar at logG0 = -0.45
        for s in range(3):
            ctrl.record_shot(
                UnifiedShotObservation(
                    shot_id=f"c{s}",
                    timestamp_s=float(s * 86400),
                    actual_grind_step=0.0,
                    actual_dose_g=18.0,
                    observed_log_g0=-0.45,
                    realized_ratio=2.0,
                    realized_peak_pressure_bar=9.2,
                )
            )
            if s > 0:
                ctrl.record_comparison(f"c{s}", "c0", PreferenceLabel.TIE)
        prop_stable = ctrl.suggest_next_shot(now_timestamp_s=float(3 * 86400))
        self.assertEqual(prop_stable.axis, UnifiedDecisionAxis.PROFILE_INTENT)
        self.assertEqual(prop_stable.grind_delta_steps, 0.0)

        # Days 5-10: bean ages steadily coarser (+0.55 log_g0 total drift!)
        woke_up_finer = False
        for k, aged_lg in enumerate([-0.25, -0.05, +0.15, +0.30], start=4):
            ctrl.record_shot(
                UnifiedShotObservation(
                    shot_id=f"a{k}",
                    timestamp_s=float(k * 2 * 86400),
                    actual_grind_step=0.0,
                    actual_dose_g=18.0,
                    observed_log_g0=aged_lg,
                    realized_ratio=2.0,
                    realized_peak_pressure_bar=9.0,
                    shot_time_s=15.0,
                )
            )
            ctrl.record_comparison(f"a{k}", "c0", PreferenceLabel.ANCHOR_BETTER)
            prop = ctrl.suggest_next_shot(now_timestamp_s=float((k * 2 + 1) * 86400))
            if prop.axis == UnifiedDecisionAxis.HARDWARE_GRIND_DOSE and prop.grind_delta_steps < 0.0:
                woke_up_finer = True
                # Aging recovery on an already-converged Classic 9-Bar profile must NOT falsely arm post_unlock_eubo!
                self.assertFalse(prop.triggered_corridor_unlock)
                break
        self.assertTrue(woke_up_finer, "Aging drift did not wake up HARDWARE_GRIND_DOSE to grind finer")

    def test_late_incumbent_lock_in_and_darcy_fallback(self) -> None:
        """Controller works deterministically with follower_value=None and locks in late without wandering."""
        cfg = UnifiedStackelbergConfig(
            mode=UnifiedControlMode.FULL_ADAPTIVE,
            allow_dose_optimization=False,
            eubo_explore_shots=4,
            exploit_lock_after_non_improve=2,
            switching_cost_hw=0.50,
        )
        ctrl = UnifiedStackelbergController(
            config=cfg,
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            follower_value=None,
        )
        # Shot 1 is champion; Shots 2..7 lose -> controller must converge and lock onto Shot 1!
        ctrl.record_shot(
            UnifiedShotObservation(
                shot_id="s0",
                timestamp_s=0.0,
                actual_grind_step=0.0,
                actual_dose_g=18.0,
                observed_log_g0=-0.35,
                realized_ratio=2.0,
                realized_peak_pressure_bar=9.0,
            )
        )
        locked_seen = False
        for s in range(1, 9):
            prop = ctrl.suggest_next_shot(now_timestamp_s=float(s * 600))
            if prop.acquisition_regime == "incumbent_lock_in":
                locked_seen = True
                self.assertAlmostEqual(prop.intent.target_ratio, 2.0, places=2)
                self.assertAlmostEqual(prop.intent.max_pressure_bar, 9.0, places=2)
            ctrl.record_shot(
                UnifiedShotObservation(
                    shot_id=f"s{s}",
                    timestamp_s=float(s * 600),
                    actual_grind_step=prop.grind_step,
                    actual_dose_g=prop.dose_g,
                    observed_log_g0=-0.35,
                    realized_ratio=prop.intent.target_ratio,
                    realized_peak_pressure_bar=prop.intent.max_pressure_bar,
                )
            )
            ctrl.record_comparison(f"s{s}", "s0", PreferenceLabel.ANCHOR_BETTER)
        self.assertTrue(locked_seen, "Expected late Trust-Region incumbent_lock_in after repeated non-improving probes")

    def test_intent_to_style_prior_auto_flow_and_control_mode_override(self) -> None:
        soup_intent = Stage2IntentPoint(target_ratio=3.2, max_pressure_bar=3.4, flow_mode_bias=0.45)
        sp_soup, y_soup = unified_intent_to_style_prior(soup_intent, dose_g=18.0)
        self.assertEqual(sp_soup.primary_pump_mode, STYLE_MODE_FLOW)
        self.assertAlmostEqual(y_soup, 57.6, places=2)
        self.assertLessEqual(sp_soup.default_temperature_c, 89.5)

        # Explicit user Pressure-Only override must be respected even at low pressure!
        sp_p_only, _ = unified_intent_to_style_prior(
            soup_intent, dose_g=18.0, control_mode_override=CONTROL_MODE_PRESSURE_ONLY
        )
        self.assertEqual(sp_p_only.primary_pump_mode, STYLE_MODE_PRESSURE)

        classic_intent = Stage2IntentPoint(target_ratio=2.0, max_pressure_bar=9.0, flow_mode_bias=0.45)
        sp_classic, _ = unified_intent_to_style_prior(classic_intent, dose_g=18.0)
        self.assertEqual(sp_classic.primary_pump_mode, STYLE_MODE_ADAPTIVE)

        sp_f_only, _ = unified_intent_to_style_prior(
            classic_intent, dose_g=18.0, control_mode_override=CONTROL_MODE_FLOW_ONLY
        )
        self.assertEqual(sp_f_only.primary_pump_mode, STYLE_MODE_FLOW)

    def test_eubo_does_not_repeat_unachievable_requested_intent(self) -> None:
        """If machine realizes 7.3 bar when asked for 4.4 bar, EUBO must not loop requesting 4.4 bar."""
        fv = _load_real_fv_if_present()
        ctrl = UnifiedStackelbergController(
            config=UnifiedStackelbergConfig(
                mode=UnifiedControlMode.FULL_ADAPTIVE,
                allow_dose_optimization=False,
                switching_cost_hw=1.0,  # Keep hardware fixed to isolate EUBO behavior
            ),
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            follower_value=fv,
        )
        ctrl.record_shot(
            UnifiedShotObservation("s0", 0.0, 0.0, 18.0, -0.45, 2.5, 10.0)
        )
        p1 = ctrl.suggest_next_shot(now_timestamp_s=600.0)
        ctrl.record_shot(
            UnifiedShotObservation("s1", 600.0, 0.0, 18.0, -0.45, p1.intent.target_ratio, 7.6)
        )
        ctrl.record_comparison("s1", "s0", PreferenceLabel.NEW_BETTER)

        p2 = ctrl.suggest_next_shot(now_timestamp_s=1200.0)
        # Machine fails to reach p2.intent.max_pressure_bar and realizes 7.3 bar instead!
        ctrl.record_shot(
            UnifiedShotObservation("s2", 1200.0, 0.0, 18.0, -0.45, p2.intent.target_ratio, 7.3)
        )
        ctrl.record_comparison("s2", "s1", PreferenceLabel.NEW_BETTER)

        p3 = ctrl.suggest_next_shot(now_timestamp_s=1800.0)
        dist = math.hypot(
            (p3.intent.target_ratio - p2.intent.target_ratio) / 2.25,
            (p3.intent.max_pressure_bar - p2.intent.max_pressure_bar) / 7.70,
        )
        self.assertGreaterEqual(dist, 0.075, f"EUBO looped on unachievable request: p2={p2.intent}, p3={p3.intent}")

    def test_bidirectional_coarse_soup_to_classic9_fine_up_unlock(self) -> None:
        """Starting from Coarse SOUP (+0.65, Flow Mode), FULL_ADAPTIVE must probe higher P and fine up to Classic 9-Bar."""
        fv = _load_real_fv_if_present()
        if fv is None:
            self.skipTest("follower_value_v10.json not present")
        ctrl = UnifiedStackelbergController(
            config=UnifiedStackelbergConfig(
                mode=UnifiedControlMode.FULL_ADAPTIVE,
                allow_dose_optimization=False,
                step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            ),
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            equipped_style_prior=BrewStylePrior.soup(),
            follower_value=fv,
            grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.10, beta_g_std=0.03),
        )

        def classic9_score(lg: float, r: float, p: float) -> float:
            return -0.50 * abs(p - 9.0) - 0.80 * abs(r - 2.0) - 0.40 * abs(lg + 0.35)

        obs_list: list[UnifiedShotObservation] = []
        inc_idx = 0
        saw_fine_up_unlock = False
        saw_classic_high_p = False
        saw_lock_in = False

        for s in range(12):
            prop = ctrl.suggest_next_shot(now_timestamp_s=float(s * 600))
            # Zero-trust safety bounds & strict single-axis non-confounding on every shot!
            self.assertGreaterEqual(prop.grind_step, -25.0)
            self.assertLessEqual(prop.grind_step, 25.0)
            if prop.axis == UnifiedDecisionAxis.PROFILE_INTENT:
                self.assertEqual(prop.grind_delta_steps, 0.0)
                self.assertEqual(prop.dose_delta_g, 0.0)
            if s == 1:
                # Shot 2 diagonal contrast probe must escape low-P Flow Mode (> 4.2 bar)!
                self.assertEqual(prop.acquisition_regime, "initial_contrast_probe")
                self.assertGreater(prop.intent.max_pressure_bar, 4.5)
                self.assertEqual(prop.style_prior.primary_pump_mode, STYLE_MODE_ADAPTIVE)
            if prop.axis == UnifiedDecisionAxis.HARDWARE_GRIND_DOSE and prop.triggered_corridor_unlock:
                self.assertLess(prop.grind_delta_steps, 0.0, "Coarse SOUP -> Classic unlock must grind finer")
                saw_fine_up_unlock = True
            if prop.intent.max_pressure_bar >= 8.0 and prop.style_prior.primary_pump_mode == STYLE_MODE_ADAPTIVE:
                saw_classic_high_p = True
            if prop.acquisition_regime == "incumbent_lock_in":
                saw_lock_in = True

            lg = 0.65 + 0.10 * prop.grind_step
            r_real = 3.0 if s == 0 else prop.intent.target_ratio
            p_real = 2.5 if s == 0 else prop.intent.max_pressure_bar
            fm = 1.0 if prop.style_prior.primary_pump_mode == STYLE_MODE_FLOW else 0.0
            o = UnifiedShotObservation(
                shot_id=f"r{s}",
                timestamp_s=float(s * 600),
                actual_grind_step=prop.grind_step,
                actual_dose_g=18.0,
                observed_log_g0=lg,
                realized_ratio=r_real,
                realized_peak_pressure_bar=p_real,
                realized_flow_mode_frac=fm,
                shot_time_s=20.0 if lg > 0.1 else 32.0,
                timed_out=False,
            )
            ctrl.record_shot(o)
            obs_list.append(o)
            if s > 0:
                sc_new = classic9_score(lg, r_real, p_real)
                sc_anc = classic9_score(
                    obs_list[inc_idx].observed_log_g0 or 0.0,
                    obs_list[inc_idx].realized_ratio,
                    obs_list[inc_idx].realized_peak_pressure_bar,
                )
                lbl = PreferenceLabel.NEW_BETTER if sc_new > sc_anc + 0.02 else PreferenceLabel.ANCHOR_BETTER
                ctrl.record_comparison(f"r{s}", f"r{inc_idx}", lbl)
                if lbl == PreferenceLabel.NEW_BETTER:
                    inc_idx = s

        self.assertTrue(saw_fine_up_unlock, "Expected fine-up G0-wall corridor unlock from Coarse SOUP to Classic 9-Bar")
        self.assertTrue(saw_classic_high_p, "Expected controller to reach >= 8.0 bar Adaptive Classic corridor")
        self.assertTrue(saw_lock_in, "Expected late incumbent lock-in on converged Classic 9-Bar target")
        self.assertLess(obs_list[-1].observed_log_g0 or 0.0, 0.0, "Final puck permeability must fine up into Classic range")

    def test_zero_trust_verified_intent_prevents_flow_mode_pressure_ratchet_and_catches_overrides(self) -> None:
        """Applied ceilings prevent Flow-Mode pressure ratcheting, while actual telemetry overrides violations."""
        fv = _load_real_fv_if_present()
        # 1. Flow-Mode headroom below ceiling: commanded 10.2b realizing 7.8b must NOT ratchet to 7.8b!
        ctrl_flow = UnifiedStackelbergController(
            config=UnifiedStackelbergConfig(
                mode=UnifiedControlMode.FULL_ADAPTIVE,
                allow_dose_optimization=False,
                control_mode_override=CONTROL_MODE_FLOW_ONLY,
                eubo_explore_shots=2,
                exploit_lock_after_non_improve=1,
            ),
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            follower_value=fv,
            grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.10, beta_g_std=0.03),
        )
        # Winning Flow-Mode shot commanded at (2.0x, 10.2b) that naturally peaked at (1.92x, 7.8b).
        obs_followed = UnifiedShotObservation(
            shot_id="f0",
            timestamp_s=0.0,
            actual_grind_step=0.0,
            actual_dose_g=18.0,
            observed_log_g0=-0.50,
            realized_ratio=1.92,
            realized_peak_pressure_bar=7.8,
            realized_flow_mode_frac=1.0,
            shot_time_s=28.0,
            applied_target_ratio=2.0,
            applied_max_pressure_bar=10.2,
        )
        it_followed = ctrl_flow.verified_intent_for_observation(obs_followed)
        self.assertAlmostEqual(it_followed.max_pressure_bar, 10.2, places=2)
        self.assertAlmostEqual(it_followed.target_ratio, 2.0, places=2)

        # 2. Zero-trust override detection: user ignored 3.5b cap (pulled 9.1b) and ignored 2.0x target (pulled 3.4x)!
        obs_override = UnifiedShotObservation(
            shot_id="f1",
            timestamp_s=600.0,
            actual_grind_step=0.0,
            actual_dose_g=18.0,
            observed_log_g0=-0.50,
            realized_ratio=3.4,
            realized_peak_pressure_bar=9.1,
            realized_flow_mode_frac=0.0,
            shot_time_s=31.0,
            applied_target_ratio=2.0,
            applied_max_pressure_bar=3.5,
        )
        it_override = ctrl_flow.verified_intent_for_observation(obs_override)
        self.assertAlmostEqual(it_override.max_pressure_bar, 9.1, places=2)
        self.assertAlmostEqual(it_override.target_ratio, 3.4, places=2)

        # 3. Zero-trust mode-override detection in Adaptive: requested 10.2b Adaptive but user ran 3.0b Flow SOUP!
        ctrl_adapt = UnifiedStackelbergController(
            config=UnifiedStackelbergConfig(mode=UnifiedControlMode.FULL_ADAPTIVE),
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            follower_value=fv,
        )
        obs_manual_soup = UnifiedShotObservation(
            shot_id="a0",
            timestamp_s=0.0,
            actual_grind_step=0.0,
            actual_dose_g=18.0,
            observed_log_g0=0.40,
            realized_ratio=3.2,
            realized_peak_pressure_bar=2.9,
            realized_flow_mode_frac=1.0,
            shot_time_s=24.0,
            applied_target_ratio=2.0,
            applied_max_pressure_bar=10.2,
        )
        it_manual_soup = ctrl_adapt.verified_intent_for_observation(obs_manual_soup)
        self.assertAlmostEqual(it_manual_soup.max_pressure_bar, 2.9, places=2)
        self.assertAlmostEqual(it_manual_soup.target_ratio, 3.2, places=2)

        # 4. Closed-loop Flow-Only coarse -> Classic 9-Bar with realistic 2.3 bar headroom below ceiling must
        #    fine up and hold 10.2b without ratcheting down or triggering a false late SOUP reverse-unlock!
        ctrl_coarse_flow = UnifiedStackelbergController(
            config=UnifiedStackelbergConfig(
                mode=UnifiedControlMode.FULL_ADAPTIVE,
                allow_dose_optimization=False,
                control_mode_override=CONTROL_MODE_FLOW_ONLY,
                step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
                max_grind_step_uncalibrated=4.0,
                max_grind_step_calibrated=8.0,
            ),
            initial_grind_step=0.0,
            initial_dose_g=18.0,
            follower_value=fv,
            grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.10, beta_g_std=0.03),
        )
        inc_id = "cf0"
        inc_score = -1e9
        for s in range(10):
            prop = ctrl_coarse_flow.suggest_next_shot(now_timestamp_s=float(s * 600))
            lg = 0.60 + 0.10 * prop.grind_step
            # Realistic Flow-Mode headroom: realized peak P is ~2.3 bar below cap (clamped by coarse puck).
            p_cap = prop.intent.max_pressure_bar
            p_real = max(2.0, min(p_cap - 2.3, 8.2 - max(0.0, lg) * 2.5))
            r_real = 3.8 if s == 0 else prop.intent.target_ratio * 0.96
            sid = f"cf{s}"
            ctrl_coarse_flow.record_shot(
                UnifiedShotObservation(
                    shot_id=sid,
                    timestamp_s=float(s * 600),
                    actual_grind_step=prop.grind_step,
                    actual_dose_g=18.0,
                    observed_log_g0=lg,
                    realized_ratio=r_real,
                    realized_peak_pressure_bar=p_real,
                    realized_flow_mode_frac=1.0,
                    shot_time_s=28.0 if lg < -0.2 else 20.0,
                    applied_target_ratio=prop.intent.target_ratio,
                    applied_max_pressure_bar=p_cap,
                )
            )
            sc = -0.60 * abs(p_real - 7.9) - 0.80 * abs(r_real - 2.0) - 0.50 * abs(lg + 0.50)
            if s == 0:
                inc_id, inc_score = sid, sc
            else:
                lbl = PreferenceLabel.NEW_BETTER if sc > inc_score + 0.02 else PreferenceLabel.ANCHOR_BETTER
                ctrl_coarse_flow.record_comparison(sid, inc_id, lbl)
                if lbl == PreferenceLabel.NEW_BETTER:
                    inc_id, inc_score = sid, sc

        final_p = ctrl_coarse_flow.suggest_next_shot(now_timestamp_s=6600.0)
        self.assertGreaterEqual(final_p.intent.max_pressure_bar, 9.0, "Flow-Only ceiling ratcheted down!")
        self.assertLess(final_p.predicted_log_g0, -0.10, "Flow-Only failed to fine up from coarse puck!")
        self.assertFalse(final_p.triggered_corridor_unlock, "Converged Classic 9-Bar falsely triggered reverse unlock!")


if __name__ == "__main__":
    unittest.main()
