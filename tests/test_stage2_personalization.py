"""Unit, boundary, invalid-input, safety, and hexagonal-boundary tests for Stage-2 Personalization."""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

import numpy as np

from espresso_rl.domain.stage2_personalization import (
    Stage2IntentBO,
    Stage2IntentBOConfig,
    Stage2IntentPoint,
    compute_g0_feasible_intent_bounds,
    detect_g0_wall_grind_handoff,
    shots_have_meaningful_contrast,
    stage2_intent_to_style_prior,
)


class Stage2PersonalizationTest(unittest.TestCase):
    def test_g0_feasibility_bounds_adapt_safely_to_fine_and_coarse_pucks(self) -> None:
        fine = compute_g0_feasible_intent_bounds(-0.95, dose_g=18.0)
        coarse = compute_g0_feasible_intent_bounds(+0.65, dose_g=18.0)
        self.assertGreaterEqual(fine.max_pressure_min_bar, 4.5)
        self.assertFalse(fine.allow_flow_mode)
        self.assertLess(fine.ratio_max, 3.4)
        self.assertLessEqual(coarse.max_pressure_min_bar, 3.0)
        self.assertTrue(coarse.allow_flow_mode)
        self.assertGreater(coarse.ratio_min, fine.ratio_min)

    def test_stage2_intent_point_rejects_out_of_bounds_and_non_finite(self) -> None:
        with self.assertRaises(ValueError):
            Stage2IntentPoint(target_ratio=0.5, max_pressure_bar=8.0)
        with self.assertRaises(ValueError):
            Stage2IntentPoint(target_ratio=2.2, max_pressure_bar=14.0)
        with self.assertRaises(ValueError):
            Stage2IntentPoint(target_ratio=float("nan"), max_pressure_bar=8.0)
        with self.assertRaises(ValueError):
            Stage2IntentPoint(target_ratio=2.2, max_pressure_bar=8.0, flow_mode_bias=1.5)

    def test_stage2_intent_bo_shot2_explores_and_converges_toward_true_preference(self) -> None:
        bo = Stage2IntentBO(
            log_g0=-0.1,
            dose_g=18.0,
            fv_surface=None,
            config=Stage2IntentBOConfig(use_fv_prior_mean=False, acquisition="eubo"),
            seed=42,
        )
        i1 = bo.suggest_next_intent()
        idx1 = bo.record_observation(i1)
        i2 = bo.suggest_next_intent()
        idx2 = bo.record_observation(i2)
        self.assertTrue(
            abs(i2.target_ratio - i1.target_ratio) > 0.25 or abs(i2.max_pressure_bar - i1.max_pressure_bar) > 1.0
        )

        def _u(pt: Stage2IntentPoint) -> float:
            return -((pt.target_ratio - 3.3) ** 2) - 0.15 * ((pt.max_pressure_bar - 5.5) ** 2)

        bo.record_comparison(idx2, idx1, new_better=(_u(i2) > _u(i1)))
        assert bo.incumbent_idx is not None
        best_u = _u(bo.observed_intents[bo.incumbent_idx])

        for _ in range(5):
            nxt = bo.suggest_next_intent()
            sp, y_hint = stage2_intent_to_style_prior(nxt, dose_g=18.0)
            self.assertLess(sp.min_pressure_bar, sp.max_pressure_bar)
            self.assertGreaterEqual(y_hint, 15.0)
            self.assertLessEqual(y_hint, 85.0)
            n_idx = bo.record_observation(nxt)
            better = _u(nxt) > best_u
            assert bo.incumbent_idx is not None
            bo.record_comparison(n_idx, bo.incumbent_idx, new_better=better)
            if better:
                best_u = _u(nxt)

        best_final = bo.best_intent()
        assert best_final is not None
        self.assertGreater(_u(best_final), _u(i1))

    def test_stage2_intent_bo_trust_region_explores_then_exploits(self) -> None:
        bo = Stage2IntentBO(
            log_g0=-0.1,
            dose_g=18.0,
            fv_surface=None,
            config=Stage2IntentBOConfig(
                use_fv_prior_mean=False,
                acquisition="tr_ucb",
                use_trust_region=True,
                exploit_lock_after_pairs=3,
            ),
            seed=7,
        )
        i1 = Stage2IntentPoint(target_ratio=2.3, max_pressure_bar=8.5, flow_mode_bias=0.45)
        idx1 = bo.record_observation(i1)
        i2 = bo.suggest_next_intent()
        idx2 = bo.record_observation(i2)
        # Shot 2 stays inside the moderate contrast band (not a wild corner).
        self.assertTrue(abs(i2.target_ratio - i1.target_ratio) > 0.15 or abs(i2.max_pressure_bar - i1.max_pressure_bar) > 0.8)
        # User prefers Shot 1 strongly -> subsequent probes shrink toward Shot 1 and lock in.
        bo.record_comparison(idx2, idx1, new_better=False)
        for _ in range(4):
            nxt = bo.suggest_next_intent()
            n_idx = bo.record_observation(nxt)
            assert bo.incumbent_idx is not None
            bo.record_comparison(n_idx, bo.incumbent_idx, new_better=False)
        locked = bo.suggest_next_intent()
        self.assertLess(abs(locked.target_ratio - i1.target_ratio), 0.45)

    def test_stage2_intent_bo_rejects_invalid_comparisons(self) -> None:
        bo = Stage2IntentBO(log_g0=0.0, dose_g=18.0, fv_surface=None)
        p1 = bo.suggest_next_intent()
        i1 = bo.record_observation(p1)
        with self.assertRaises(ValueError):
            bo.record_comparison(i1, i1, new_better=True)
        with self.assertRaises(ValueError):
            bo.record_comparison(5, i1, new_better=True)

    def test_detect_g0_wall_handoff_graceful_without_fv(self) -> None:
        sig = detect_g0_wall_grind_handoff(
            Stage2IntentPoint(target_ratio=3.0, max_pressure_bar=5.0),
            current_log_g0=-0.9,
            dose_g=18.0,
            fv_surface=None,
        )
        self.assertFalse(sig.should_suggest)
        self.assertEqual(sig.delta_log_g0, 0.0)

    def test_min_contrast_guard_rejects_identical_and_invalid_inputs(self) -> None:
        a = np.ones(32, dtype=np.float32)
        b = a + 0.01
        c = a + 0.50
        self.assertFalse(shots_have_meaningful_contrast(a, b, min_l2_dist=0.35))
        self.assertTrue(shots_have_meaningful_contrast(a, c, min_l2_dist=0.35))
        with self.assertRaises(ValueError):
            shots_have_meaningful_contrast(a, np.full(32, np.nan))

    def test_hexagonal_boundary_stage2_core_modules_do_not_import_adapters(self) -> None:
        root = Path(__file__).resolve().parents[1] / "src" / "espresso_rl"
        checked = [
            root / "domain" / "stage2_personalization.py",
        ]
        for path in checked:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith("espresso_rl.adapters"),
                        f"{path.name} imported {node.module}",
                    )
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith("espresso_rl.adapters"),
                            f"{path.name} imported {alias.name}",
                        )
            if path.parent.name == "domain":
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        self.assertFalse(node.module.startswith("torch"), f"domain file {path.name} imported torch")
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotEqual(alias.name, "torch", f"domain file {path.name} imported torch")


if __name__ == "__main__":
    unittest.main()
