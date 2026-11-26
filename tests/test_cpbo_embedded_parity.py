from __future__ import annotations

import ast
import json
import math
import unittest
from pathlib import Path

import numpy as np
import torch

from espresso_rl.domain.cpbo import (
    ComparisonMode,
    ControllerMode,
    OptimizationRunContext,
    PreferenceLabel,
    RecipeParameter,
    RecipePoint,
    RecipeSpace,
)
from espresso_rl.domain.cpbo_level1 import (
    Level1ControlSpace,
    Level1TrustRegionState,
    update_level1_trust_region,
)
from espresso_rl.domain.hydraulic_control import SplineTrajectoryBasis
from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.optimizers.cpbo_config import (
    MESConfig,
    PhysicsProxyConfig,
    PreferenceGPConfig,
    TraceSurrogateConfig,
    TrustRegionConfig,
)
from espresso_rl.optimizers.cpbo_embedded_ref import (
    EmbeddedKernelHyperparams,
    EmbeddedTraceSurrogate,
    _solve_inner_opper_archambeau,
    _stable_cholesky,
    conditional_jnd_probs_bivariate_truncated,
    evaluate_additive_kernel,
    evaluate_embedded_cpbo_mes,
    export_embedded_golden_fixture,
    fit_embedded_preference_gp,
    gauss_hermite_jnd_elbo_terms,
    phi0_numpy,
    suggest_level1_embedded_cpbo,
)
from espresso_rl.optimizers.cpbo_kernel import PhysicsInformedAdditiveKernel
from espresso_rl.optimizers.cpbo_mes import evaluate_cpbo_mes
from espresso_rl.optimizers.cpbo_model import fit_preference_gp, posterior_at
from espresso_rl.optimizers.cpbo_physics import phi0


def _recipe_space() -> RecipeSpace:
    return RecipeSpace(
        grind=RecipeParameter("grind_size", -10.0, 10.0, 0.5, "steps"),
        dose=RecipeParameter("dose_g", 14.0, 22.0, 0.2, "g"),
        target_output=RecipeParameter("target_output_g", 24.0, 60.0, 0.5, "g"),
        grinder_step_direction=GrinderStepDirection.HIGHER_IS_FINER,
    )


class EmbeddedCPBOParityAndLevel1Tests(unittest.TestCase):
    def test_embedded_module_has_zero_torch_or_adapter_imports(self) -> None:
        source = (
            Path(__file__).parents[1]
            / "src"
            / "espresso_rl"
            / "optimizers"
            / "cpbo_embedded_ref.py"
        )
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
        forbidden = ("torch", "gpytorch", "botorch", "psycopg", "paho", "espresso_rl.adapters")
        self.assertFalse(any(name.startswith(forbidden) for name in imports), f"forbidden imports: {imports}")

    def test_controller_mode_preserves_static_fingerprint_and_isolates_level1(self) -> None:
        static_ctx = OptimizationRunContext(
            install_id="inst_1",
            machine_id="mach_1",
            bean_context_id="bean_1",
            grinder_context_id="grinder_1",
            profile_id="nkI24hnCTB",
        )
        self.assertNotIn("controller_mode", static_ctx.to_dict())
        reloaded = OptimizationRunContext.from_dict(static_ctx.to_dict())
        self.assertEqual(reloaded.controller_mode, ControllerMode.STATIC_PROFILE)
        self.assertEqual(reloaded.fingerprint, static_ctx.fingerprint)

        assist_ctx = OptimizationRunContext(
            install_id="inst_1",
            machine_id="mach_1",
            bean_context_id="bean_1",
            grinder_context_id="grinder_1",
            profile_id="nkI24hnCTB",
            controller_mode=ControllerMode.LEVEL1_ASSIST,
        )
        spline_ctx = OptimizationRunContext(
            install_id="inst_1",
            machine_id="mach_1",
            bean_context_id="bean_1",
            grinder_context_id="grinder_1",
            profile_id="nkI24hnCTB",
            controller_mode=ControllerMode.LEVEL1_SPLINE_MPC,
        )
        self.assertNotEqual(static_ctx.fingerprint, assist_ctx.fingerprint)
        self.assertNotEqual(static_ctx.fingerprint, spline_ctx.fingerprint)
        self.assertNotEqual(assist_ctx.fingerprint, spline_ctx.fingerprint)
        self.assertEqual(
            OptimizationRunContext.from_dict(spline_ctx.to_dict()).controller_mode,
            ControllerMode.LEVEL1_SPLINE_MPC,
        )

    def test_phi0_and_additive_kernel_match_pytorch_and_analytic_grads_match_fd(self) -> None:
        space = _recipe_space()
        p_cfg = PhysicsProxyConfig()
        recipe = RecipePoint.create("run_1", space, 1.5, 18.4, 40.0, created_at=1)
        np.testing.assert_allclose(phi0_numpy(recipe, p_cfg), np.asarray(phi0(recipe, p_cfg).values), atol=1e-12)

        rng = np.random.default_rng(11)
        n, raw_d, phys_d, tr_d = 6, 3, 9, 4
        raw = rng.uniform(0.0, 1.0, size=(n, raw_d))
        phys = rng.normal(0.0, 1.0, size=(n, phys_d))
        tr_m = rng.normal(0.0, 1.0, size=(n, tr_d))
        tr_v = rng.uniform(0.01, 0.3, size=(n, tr_d))
        x = np.hstack((raw, phys, tr_m, tr_v))

        # Exact kernel value parity against PyTorch PhysicsInformedAdditiveKernel
        m_cfg = PreferenceGPConfig(
            initial_raw_kernel_weight=0.6,
            initial_physics_kernel_weight=0.25,
            initial_trace_kernel_weight=0.15,
        )
        pt_kernel = PhysicsInformedAdditiveKernel(
            physics_dimensions=phys_d, trace_dimensions=tr_d, model_config=m_cfg
        ).to(dtype=torch.float64)
        with torch.no_grad():
            pt_k = pt_kernel(torch.tensor(x), torch.tensor(x)).numpy()
            hp = EmbeddedKernelHyperparams(
                raw_log_lengthscales=np.log(pt_kernel.raw_kernel.lengthscale.reshape(-1).numpy()),
                physics_log_lengthscales=np.log(pt_kernel.physics_kernel.lengthscale.reshape(-1).numpy()),
                trace_log_lengthscales=np.log(pt_kernel.trace_lengthscales.reshape(-1).numpy()),
                weight_logits=pt_kernel.weight_logits.numpy().copy(),
            )
        np_k, grads = evaluate_additive_kernel(
            x, x, hp, raw_dim=raw_d, physics_dim=phys_d, trace_dim=tr_d, compute_grads=True
        )
        np.testing.assert_allclose(np_k, pt_k, atol=1e-11)

        # Finite-difference check for EVERY analytic kernel derivative
        eps = 1e-6
        probe = rng.normal(0.0, 1.0, size=(n, n))
        for field_name, grad_key in (
            ("raw_log_lengthscales", "raw_log_ls"),
            ("physics_log_lengthscales", "phys_log_ls"),
            ("trace_log_lengthscales", "trace_log_ls"),
            ("weight_logits", "weight_logits"),
        ):
            base_vec = getattr(hp, field_name)
            analytic = np.einsum("ij,ijk->k", probe, grads[grad_key])
            fd = np.zeros_like(analytic)
            for idx in range(len(base_vec)):
                plus = base_vec.copy()
                minus = base_vec.copy()
                plus[idx] += eps
                minus[idx] -= eps
                hp_p = EmbeddedKernelHyperparams(**{**hp.__dict__, field_name: plus})
                hp_m = EmbeddedKernelHyperparams(**{**hp.__dict__, field_name: minus})
                kp, _ = evaluate_additive_kernel(x, x, hp_p, raw_dim=raw_d, physics_dim=phys_d, trace_dim=tr_d)
                km, _ = evaluate_additive_kernel(x, x, hp_m, raw_dim=raw_d, physics_dim=phys_d, trace_dim=tr_d)
                fd[idx] = float(np.sum(probe * (kp - km))) / (2.0 * eps)
            np.testing.assert_allclose(analytic, fd, atol=1e-6, rtol=1e-5)

    def test_gauss_hermite_jnd_and_envelope_theorem_gradients_match_fd(self) -> None:
        mu_d = np.array([0.35, -0.10, -0.60, 0.05], dtype=np.float64)
        var_d = np.array([0.12, 0.25, 0.08, 0.30], dtype=np.float64)
        labels = np.array([0, 1, 2, 1], dtype=np.int64)
        gamma, sigma_pref = 0.25, 0.20

        ell, g_mu, g_var, g_gamma = gauss_hermite_jnd_elbo_terms(
            mu_d, var_d, labels, gamma=gamma, sigma_pref=sigma_pref
        )
        eps = 1e-6
        for i in range(len(mu_d)):
            mp, mm = mu_d.copy(), mu_d.copy()
            mp[i] += eps
            mm[i] -= eps
            fd_mu = (
                gauss_hermite_jnd_elbo_terms(mp, var_d, labels, gamma=gamma, sigma_pref=sigma_pref)[0]
                - gauss_hermite_jnd_elbo_terms(mm, var_d, labels, gamma=gamma, sigma_pref=sigma_pref)[0]
            ) / (2.0 * eps)
            self.assertAlmostEqual(float(g_mu[i]), fd_mu, places=6)

            vp, vm = var_d.copy(), var_d.copy()
            vp[i] += eps
            vm[i] -= eps
            fd_v = (
                gauss_hermite_jnd_elbo_terms(mu_d, vp, labels, gamma=gamma, sigma_pref=sigma_pref)[0]
                - gauss_hermite_jnd_elbo_terms(mu_d, vm, labels, gamma=gamma, sigma_pref=sigma_pref)[0]
            ) / (2.0 * eps)
            self.assertAlmostEqual(float(g_var[i]), fd_v, places=6)

        fd_g = (
            gauss_hermite_jnd_elbo_terms(mu_d, var_d, labels, gamma=gamma + eps, sigma_pref=sigma_pref)[0]
            - gauss_hermite_jnd_elbo_terms(mu_d, var_d, labels, gamma=gamma - eps, sigma_pref=sigma_pref)[0]
        ) / (2.0 * eps)
        self.assertAlmostEqual(g_gamma, fd_g, places=6)
        self.assertTrue(math.isfinite(ell))

        # Verify Envelope-Theorem gradient d(ELBO*)/d(raw_log_lengthscales)
        rng = np.random.default_rng(42)
        n = 6
        x = np.hstack((rng.uniform(0.0, 1.0, size=(n, 3)), rng.normal(0.0, 1.0, size=(n, 9))))
        e_mat = np.zeros((5, n), dtype=np.float64)
        for i, (a, b) in enumerate(((1, 0), (2, 1), (3, 1), (4, 3), (5, 3))):
            e_mat[i, a] = 1.0
            e_mat[i, b] = -1.0
        comp_labels = np.array([0, 2, 0, 1, 0], dtype=np.int64)
        hp = EmbeddedKernelHyperparams(
            raw_log_lengthscales=np.array([-0.3, -0.1, 0.2]),
            physics_log_lengthscales=np.zeros(9),
            trace_log_lengthscales=np.empty(0),
            weight_logits=np.log([0.8, 0.2]),
        )
        k_mat, dk = evaluate_additive_kernel(x, x, hp, raw_dim=3, physics_dim=9, trace_dim=0, compute_grads=True)
        chol_k, _ = _stable_cholesky(k_mat, 1e-6)
        _, _, chol_b, _, g_mu_opt, _ = _solve_inner_opper_archambeau(
            chol_k, e_mat, comp_labels, gamma=0.2, sigma_pref=0.2, max_iters=60, tol=1e-11
        )
        eye_n = np.eye(n)
        from scipy.linalg import solve_triangular

        alpha = e_mat.T @ g_mu_opt
        inv_lk = solve_triangular(chol_k, eye_n, lower=True)
        inv_lb_lk = solve_triangular(chol_b, inv_lk, lower=True)
        g_k = 0.5 * (np.outer(alpha, alpha) - inv_lk.T @ inv_lk + inv_lb_lk.T @ inv_lb_lk)
        analytic_raw = np.einsum("ij,ijk->k", g_k, dk["raw_log_ls"])

        for idx in range(3):
            p_ls, m_ls = hp.raw_log_lengthscales.copy(), hp.raw_log_lengthscales.copy()
            p_ls[idx] += 1e-5
            m_ls[idx] -= 1e-5
            kp, _ = evaluate_additive_kernel(
                x, x, EmbeddedKernelHyperparams(p_ls, hp.physics_log_lengthscales, hp.trace_log_lengthscales, hp.weight_logits),
                raw_dim=3, physics_dim=9, trace_dim=0,
            )
            km, _ = evaluate_additive_kernel(
                x, x, EmbeddedKernelHyperparams(m_ls, hp.physics_log_lengthscales, hp.trace_log_lengthscales, hp.weight_logits),
                raw_dim=3, physics_dim=9, trace_dim=0,
            )
            ep = _solve_inner_opper_archambeau(_stable_cholesky(kp, 1e-6)[0], e_mat, comp_labels, gamma=0.2, sigma_pref=0.2, max_iters=60, tol=1e-11)[3]
            em = _solve_inner_opper_archambeau(_stable_cholesky(km, 1e-6)[0], e_mat, comp_labels, gamma=0.2, sigma_pref=0.2, max_iters=60, tol=1e-11)[3]
            fd_val = (ep - em) / (2e-5)
            self.assertAlmostEqual(float(analytic_raw[idx]), fd_val, places=5)

    def test_embedded_gh_vi_and_quadrature_mes_match_pytorch_cpbo(self) -> None:
        rng = np.random.default_rng(23)
        n = 10
        raw = rng.uniform(0.0, 1.0, size=(n, 3))
        phys = rng.normal(0.0, 0.8, size=(n, 9))
        x = np.hstack((raw, phys))
        # True synthetic utility peaking near [0.7, 0.5, 0.6]
        true_u = -2.5 * np.sum((raw - np.array([0.7, 0.5, 0.6])) ** 2, axis=-1)
        pairs = np.array([[i, i - 1] for i in range(1, n)], dtype=np.int64)
        labels = []
        for a, b in pairs:
            diff = true_u[a] - true_u[b]
            if diff > 0.15:
                labels.append(0)
            elif diff < -0.15:
                labels.append(2)
            else:
                labels.append(1)
        labels_arr = np.asarray(labels, dtype=np.int64)

        m_cfg = PreferenceGPConfig(sigma_pref=0.20, initial_gamma=0.20, fit_steps=300, likelihood_samples=128)
        pt_fit = fit_preference_gp(
            train_inputs=torch.tensor(x, dtype=torch.float64),
            comparison_indices=torch.tensor(pairs, dtype=torch.long),
            labels=torch.tensor(labels_arr, dtype=torch.long),
            physics_dimensions=9,
            trace_dimensions=0,
            config=m_cfg,
            random_seed=17,
        )
        np_fit = fit_embedded_preference_gp(
            train_inputs=x,
            comparison_indices=pairs,
            labels=labels_arr,
            raw_dim=3,
            physics_dim=9,
            trace_dim=0,
            config=m_cfg,
        )

        query = np.vstack((x, np.hstack((rng.uniform(0.0, 1.0, size=(12, 3)), rng.normal(0.0, 0.8, size=(12, 9))))))
        pt_post = posterior_at(pt_fit.model, torch.tensor(query, dtype=torch.float64), jitter=m_cfg.covariance_jitter)
        pt_mean = pt_post.mean.numpy()
        pt_cov = pt_post.covariance_matrix.numpy()
        np_mean, np_cov = np_fit.predict(query)

        # Strong utility correlation between PyTorch MC-VI and Embedded GH-VI
        corr = float(np.corrcoef(pt_mean, np_mean)[0, 1])
        self.assertGreater(corr, 0.90)
        self.assertGreaterEqual(np_fit.gamma, 0.0)
        self.assertTrue(np.all(np.isfinite(np_mean)) and np.all(np.isfinite(np_cov)))

        # Direct MES parity on identical posterior moments (high-sample PyTorch MC vs. Conditional Quadrature)
        mes_cfg = MESConfig(
            posterior_max_function_samples=2_000,
            gumbel_maximum_samples=4_000,
            maximum_value_bins=10,
            truncated_samples_per_bin=1_024,
        )
        cand_indices = tuple(range(1, len(query)))
        pt_mes = evaluate_cpbo_mes(
            posterior_mean=torch.tensor(np_mean),
            posterior_covariance=torch.tensor(np_cov),
            candidate_indices=cand_indices,
            maximum_indices=tuple(range(len(query))),
            anchor_index=0,
            gamma=np_fit.gamma,
            sigma_pref=m_cfg.sigma_pref,
            config=mes_cfg,
            seed=99,
            covariance_jitter=1e-6,
        )
        np_mes = evaluate_embedded_cpbo_mes(
            posterior_mean=np_mean,
            posterior_covariance=np_cov,
            candidate_indices=cand_indices,
            maximum_indices=tuple(range(len(query))),
            anchor_index=0,
            gamma=np_fit.gamma,
            sigma_pref=m_cfg.sigma_pref,
            config=mes_cfg,
            seed=99,
            covariance_jitter=1e-6,
        )
        pt_vals = np.asarray(pt_mes.all_acquisition_values)
        np_vals = np.asarray(np_mes.all_acquisition_values)
        acq_corr = float(np.corrcoef(pt_vals, np_vals)[0, 1])
        self.assertGreater(acq_corr, 0.97)
        self.assertLess(float(np.max(np.abs(pt_vals - np_vals))), 0.03)
        self.assertGreater(np_mes.quadrature_evaluations, 0)

        # Far-tail truncation triggers Robert-Gibbs fallback cleanly without NaN.
        tail_probs, used_gibbs = conditional_jnd_probs_bivariate_truncated(
            mean=np.array([0.0, 0.0]),
            cov=np.array([[1.0, 0.5], [0.5, 1.0]]),
            upper=(-7.5, -7.5),
            gamma=0.2,
            sigma_pref=0.2,
            rng=np.random.default_rng(5),
        )
        self.assertTrue(used_gibbs)
        self.assertTrue(np.all(np.isfinite(tail_probs)))
        self.assertAlmostEqual(float(np.sum(tail_probs)), 1.0, places=6)

        # Golden C++ fixture export produces valid finite JSON.
        fixture = export_embedded_golden_fixture(
            train_inputs=x,
            comparison_indices=pairs,
            labels=labels_arr,
            query_inputs=query,
            anchor_index=0,
            model=np_fit,
            mes=np_mes,
        )
        encoded = json.dumps(fixture, allow_nan=False)
        self.assertIn("espressorl_embedded_cpbo_golden_v1", encoded)

    def test_embedded_trace_surrogate_gates_skill_and_collapses_repeats(self) -> None:
        rng = np.random.default_rng(13)
        base_x = rng.uniform(0.0, 1.0, size=(8, 3))
        # Repeat every recipe twice with slight measurement noise (16 shots, 8 unique recipes)
        x = np.vstack((base_x, base_x))
        signal = np.column_stack(
            [
                np.sin(2.0 * x[:, 0]) + 0.5 * x[:, 1],
                np.cos(1.5 * x[:, 2]) - 0.8 * x[:, 0],
                x[:, 0] - x[:, 1] + 0.7 * x[:, 2],
            ]
        )
        y = signal + rng.normal(0.0, 0.05, size=signal.shape)
        cfg = TraceSurrogateConfig(minimum_valid_telemetry_shots=8)
        surrogate = EmbeddedTraceSurrogate(cfg)
        self.assertTrue(surrogate.fit(x, y))
        means, vars_ = surrogate.predict(base_x)
        self.assertEqual(means.shape, (8, 3))
        self.assertTrue(np.all(np.isfinite(means)) and np.all(vars_ > 0.0))

        # Pure white noise must fail the held-out skill gate.
        noisy_surrogate = EmbeddedTraceSurrogate(cfg)
        self.assertFalse(noisy_surrogate.fit(x, rng.normal(0.0, 1.0, size=signal.shape)))

    def test_level1_spline_cpbo_converges_on_6d_and_spline_only_spaces(self) -> None:
        recipe_space = _recipe_space()
        # 6D co-optimized space: [grind, dose, yield, early, mid, late]
        l1_space = Level1ControlSpace(
            recipe_space=recipe_space,
            controller_mode=ControllerMode.LEVEL1_SPLINE_MPC,
            spline_basis=SplineTrajectoryBasis(knot_count=3, max_abs_delta=1.0),
            spline_resolution=0.05,
            tune_recipe=True,
        )
        self.assertEqual(l1_space.dimension, 6)
        baseline = l1_space.encode_point(
            "run_l1", grind_size=0.0, dose_g=18.0, target_output_g=36.0, spline_deltas=(0.0, 0.0, 0.0)
        )
        self.assertEqual(baseline.spline_deltas, (0.0, 0.0, 0.0))
        self.assertEqual(baseline.normalized_x[3:], (0.5, 0.5, 0.5))

        # Synthetic target preference optimum in 6D well separated from baseline
        target_norm = np.array([0.85, 0.20, 0.80, 0.90, 0.15, 0.85])

        def _oracle_u(pt) -> float:
            return -float(np.sum((np.asarray(pt.normalized_x) - target_norm) ** 2))

        points = [baseline]
        pairs: list[tuple[int, int]] = []
        labels: list[PreferenceLabel] = []
        incumbent_idx = 0
        tr_state = Level1TrustRegionState(center=baseline.normalized_x, length=0.70)
        mes_cfg = MESConfig(
            sobol_candidate_count=96,
            local_candidate_count=24,
            posterior_max_function_samples=256,
            gumbel_maximum_samples=500,
            maximum_value_bins=6,
            truncated_samples_per_bin=128,
        )

        baseline_u = _oracle_u(baseline)
        for step in range(12):
            suggestion = suggest_level1_embedded_cpbo(
                run_id="run_l1",
                control_space=l1_space,
                evaluated_points=points,
                comparison_pairs=pairs,
                comparison_labels=labels,
                anchor_index=incumbent_idx,
                trust_region_state=tr_state,
                comparison_mode=ComparisonMode.BEST_INCUMBENT,
                mes_config=mes_cfg,
                trust_config=TrustRegionConfig(initial_length=0.70),
                seed=17 + step * 7,
            )
            cand = suggestion.selected_point
            self.assertTrue(cand.inside_search_space)
            self.assertNotIn(cand.point_id, {p.point_id for p in points})
            new_idx = len(points)
            points.append(cand)
            diff = _oracle_u(cand) - _oracle_u(points[incumbent_idx])
            if diff > 0.04:
                lbl = PreferenceLabel.NEW_BETTER
            elif diff < -0.04:
                lbl = PreferenceLabel.ANCHOR_BETTER
            else:
                lbl = PreferenceLabel.TIE
            pairs.append((new_idx, incumbent_idx))
            labels.append(lbl)
            tr_state = update_level1_trust_region(tr_state, lbl, candidate_center=cand.normalized_x)
            if lbl == PreferenceLabel.NEW_BETTER:
                incumbent_idx = new_idx
            if tr_state.locally_converged:
                break

        self.assertGreater(_oracle_u(points[incumbent_idx]), baseline_u)

        # Also verify spline-only mode (tune_recipe=False, K=3 knots over fixed base recipe)
        spline_only_space = Level1ControlSpace(
            recipe_space=recipe_space,
            controller_mode=ControllerMode.LEVEL1_SPLINE_MPC,
            spline_basis=SplineTrajectoryBasis(knot_count=3, max_abs_delta=1.0),
            spline_resolution=0.05,
            tune_recipe=False,
        )
        self.assertEqual(spline_only_space.dimension, 3)
        p0 = spline_only_space.encode_point("run_s", grind_size=1.0, dose_g=18.0, target_output_g=38.0)
        sugg = suggest_level1_embedded_cpbo(
            run_id="run_s",
            control_space=spline_only_space,
            evaluated_points=[p0],
            comparison_pairs=[],
            comparison_labels=[],
            anchor_index=0,
            trust_region_state=Level1TrustRegionState(center=p0.normalized_x, length=0.4),
            comparison_mode=ComparisonMode.BEST_INCUMBENT,
            mes_config=mes_cfg,
            seed=31,
        )
        # Fixed recipe stays identical while spline deltas explore smoothly!
        self.assertEqual(sugg.selected_point.recipe.grind_size, 1.0)
        self.assertEqual(sugg.selected_point.recipe.dose_g, 18.0)
        self.assertEqual(sugg.selected_point.recipe.target_output_g, 38.0)
        self.assertNotEqual(sugg.selected_point.spline_deltas, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
