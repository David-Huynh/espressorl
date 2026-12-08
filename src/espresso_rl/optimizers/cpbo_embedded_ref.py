from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr, ndtri
from scipy.stats import qmc

from espresso_rl.domain.cpbo import ComparisonMode, ControllerMode, PreferenceLabel, RecipePoint, RecipeSpace, TrustRegionState
from espresso_rl.domain.cpbo_hydraulic_prior import (
    ConductanceObservation,
    MonotonicConductanceModel,
    compute_shot_conductance,
    derive_profile_hydraulic_target,
)
from espresso_rl.domain.neubay_policy import BrewStylePrior
from espresso_rl.optimizers.cpbo_config import (
    HydraulicPriorConfig,
    MESConfig,
    PhysicsProxyConfig,
    PreferenceGPConfig,
    TraceSurrogateConfig,
    TrustRegionConfig,
)
from espresso_rl.optimizers.cpbo_trust_region import apply_per_shot_step_cap

# Precomputed 1D 20-point Gauss-Hermite quadrature nodes & normalized weights (sum == 1).
_GH_NODES, _GH_RAW_WEIGHTS = np.polynomial.hermite.hermgauss(20)
_GH_WEIGHTS = _GH_RAW_WEIGHTS / math.sqrt(math.pi)

# Precomputed Gauss-Legendre nodes/weights on [-1, 1] for conditional truncated bivariate MES.
_GL_A_NODES, _GL_A_WEIGHTS = np.polynomial.legendre.leggauss(24)
_GL_X_NODES, _GL_X_WEIGHTS = np.polynomial.legendre.leggauss(20)

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)
_SQRT_3 = math.sqrt(3.0)
_SQRT_5 = math.sqrt(5.0)

_LABEL_TO_INDEX = {
    PreferenceLabel.NEW_BETTER: 0,
    PreferenceLabel.TIE: 1,
    PreferenceLabel.ANCHOR_BETTER: 2,
}


def _softplus(x: float | np.ndarray) -> float | np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    out = np.where(arr > 25.0, arr, np.log1p(np.exp(np.clip(arr, -50.0, 25.0))))
    return float(out) if np.ndim(x) == 0 else out


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    out = np.where(
        arr >= 0.0,
        1.0 / (1.0 + np.exp(-np.clip(arr, -50.0, 50.0))),
        np.exp(np.clip(arr, -50.0, 50.0)) / (1.0 + np.exp(np.clip(arr, -50.0, 50.0))),
    )
    return float(out) if np.ndim(x) == 0 else out


def _inverse_softplus(value: float) -> float:
    if value > 20.0:
        return float(value)
    return math.log(math.expm1(max(float(value), 1e-12)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _stable_cholesky(matrix: np.ndarray, jitter: float) -> tuple[np.ndarray, float]:
    n = matrix.shape[0]
    sym = 0.5 * (matrix + matrix.T)
    eye = np.eye(n, dtype=np.float64)
    current = max(float(jitter), 1e-12)
    for _ in range(8):
        try:
            chol = np.linalg.cholesky(sym + eye * current)
            return chol, current
        except np.linalg.LinAlgError:
            current *= 10.0
    raise FloatingPointError("matrix could not be Cholesky-factored in float64")


# ---------------------------------------------------------------------------
# Pure-NumPy Physics Proxy Features (zero PyTorch dependency)
# ---------------------------------------------------------------------------


def phi0_numpy(recipe: RecipePoint, config: PhysicsProxyConfig) -> np.ndarray:
    """Exact NumPy equivalent of cpbo_physics.phi0 (9 physics proxy coordinates)."""
    fineness = float(recipe.normalized_x[0])
    if config.basket_diameter_mm is None:
        basket_area_cm2 = 1.0
        bed_depth = float(recipe.dose_g)
    else:
        basket_diameter_cm = config.basket_diameter_mm / 10.0
        basket_area_cm2 = math.pi * (basket_diameter_cm / 2.0) ** 2
        bed_depth = float(recipe.dose_g) / (
            basket_area_cm2 * config.bulk_density_g_cm3 * config.packing_fraction
        )
    if config.calibrated_coarse_particle_size_um is not None:
        coarse = float(config.calibrated_coarse_particle_size_um)
        fine = float(config.calibrated_fine_particle_size_um)
        particle_size = math.exp((1.0 - fineness) * math.log(coarse) + fineness * math.log(fine))
    else:
        particle_size = math.exp(-config.particle_size_beta * fineness)
    permeability = particle_size**2
    resistance = bed_depth / (permeability + config.epsilon)
    flow = config.nominal_pressure_bar / (resistance + config.epsilon)
    expected_duration = float(recipe.target_output_g) / (
        flow * basket_area_cm2 * config.nominal_water_density_g_cm3 + config.epsilon
    )
    return np.array(
        [
            float(recipe.dose_g),
            float(recipe.target_output_g),
            float(recipe.brew_ratio),
            fineness,
            math.log(particle_size + config.epsilon),
            math.log(bed_depth + config.epsilon),
            math.log(resistance + config.epsilon),
            math.log(flow + config.epsilon),
            math.log(expected_duration + config.epsilon),
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class EmbeddedRobustScaler:
    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, rows: np.ndarray, *, scale_floor: float = 1e-6) -> "EmbeddedRobustScaler":
        values = np.asarray(rows, dtype=np.float64)
        median = np.quantile(values, 0.5, axis=0)
        q1 = np.quantile(values, 0.25, axis=0)
        q3 = np.quantile(values, 0.75, axis=0)
        iqr = q3 - q1
        mad = np.quantile(np.abs(values - median), 0.5, axis=0) * 1.4826
        scale = np.where(iqr > scale_floor, iqr, mad)
        scale = np.maximum(scale, scale_floor)
        return cls(median=median, scale=scale)

    def transform(self, rows: np.ndarray) -> np.ndarray:
        return (np.asarray(rows, dtype=np.float64) - self.median) / self.scale


# ---------------------------------------------------------------------------
# Pure-NumPy Additive ARD Kernel with Exact Analytic Hyperparameter Gradients
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddedKernelHyperparams:
    raw_log_lengthscales: np.ndarray
    physics_log_lengthscales: np.ndarray
    trace_log_lengthscales: np.ndarray
    weight_logits: np.ndarray

    @property
    def raw_lengthscales(self) -> np.ndarray:
        return np.exp(self.raw_log_lengthscales)

    @property
    def physics_lengthscales(self) -> np.ndarray:
        return np.exp(self.physics_log_lengthscales)

    @property
    def trace_lengthscales(self) -> np.ndarray:
        return np.exp(self.trace_log_lengthscales)

    @property
    def mixture_weights(self) -> np.ndarray:
        return _softmax(self.weight_logits)

    def weights_dict(self) -> dict[str, float]:
        w = self.mixture_weights
        return {
            "raw": float(w[0]),
            "physics": float(w[1]),
            "trace": float(w[2]) if len(w) > 2 else 0.0,
        }


def _matern52_and_grads(x1: np.ndarray, x2: np.ndarray, log_ls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ls = np.exp(log_ls)
    scaled_diff = (x1[:, None, :] - x2[None, :, :]) / ls[None, None, :]
    sq = scaled_diff * scaled_diff
    r2 = np.sum(sq, axis=-1)
    r = np.sqrt(np.maximum(r2, 0.0))
    u = _SQRT_5 * r
    exp_u = np.exp(-u)
    k = (1.0 + u + (u * u) / 3.0) * exp_u
    # Singularity-free exact derivative dK / d(log_ls_j) = (5/3)(1 + u) exp(-u) * sq_j
    factor = (5.0 / 3.0) * (1.0 + u) * exp_u
    dk_dlog_ls = factor[:, :, None] * sq
    return k, dk_dlog_ls


def _matern32_and_grads(x1: np.ndarray, x2: np.ndarray, log_ls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ls = np.exp(log_ls)
    scaled_diff = (x1[:, None, :] - x2[None, :, :]) / ls[None, None, :]
    sq = scaled_diff * scaled_diff
    r2 = np.sum(sq, axis=-1)
    r = np.sqrt(np.maximum(r2, 0.0))
    u = _SQRT_3 * r
    exp_u = np.exp(-u)
    k = (1.0 + u) * exp_u
    # Singularity-free exact derivative dK / d(log_ls_j) = 3 * exp(-u) * sq_j
    dk_dlog_ls = (3.0 * exp_u)[:, :, None] * sq
    return k, dk_dlog_ls


def _expected_uncertain_rbf_raw_and_dlog(
    m1: np.ndarray,
    v1: np.ndarray,
    m2: np.ndarray,
    v2: np.ndarray,
    log_ls: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ls2 = np.exp(2.0 * log_ls)
    v_sum = np.maximum(v1[:, None, :] + v2[None, :, :], 0.0)
    denom = ls2[None, None, :] + v_sum
    diff = m1[:, None, :] - m2[None, :, :]
    log_det = -0.5 * np.sum(np.log1p(v_sum / ls2[None, None, :]), axis=-1)
    quad = -0.5 * np.sum((diff * diff) / denom, axis=-1)
    k_raw = np.exp(log_det + quad)
    dlog_dlog_ls = (v_sum / denom) + (ls2[None, None, :] * (diff * diff)) / (denom * denom)
    return k_raw, dlog_dlog_ls


def _normalized_trace_kernel_and_grads(
    m1: np.ndarray,
    v1: np.ndarray,
    m2: np.ndarray,
    v2: np.ndarray,
    log_ls: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    k_raw, dlog_ij = _expected_uncertain_rbf_raw_and_dlog(m1, v1, m2, v2, log_ls)
    ls2 = np.exp(2.0 * log_ls)
    # Self-diagonal k_raw(i, i) depends only on 2*v_i since diff == 0.
    v1_self = 2.0 * np.maximum(v1, 0.0)
    v2_self = 2.0 * np.maximum(v2, 0.0)
    self_1 = np.exp(-0.5 * np.sum(np.log1p(v1_self / ls2[None, :]), axis=-1))
    self_2 = np.exp(-0.5 * np.sum(np.log1p(v2_self / ls2[None, :]), axis=-1))
    denom = np.maximum(np.sqrt(self_1[:, None] * self_2[None, :]), 1e-12)
    k_norm = k_raw / denom
    dlog_self_1 = v1_self / (ls2[None, :] + v1_self)
    dlog_self_2 = v2_self / (ls2[None, :] + v2_self)
    dlog_norm = dlog_ij - 0.5 * dlog_self_1[:, None, :] - 0.5 * dlog_self_2[None, :, :]
    return k_norm, k_norm[:, :, None] * dlog_norm


def split_encoded_features(
    x: np.ndarray,
    *,
    raw_dim: int,
    physics_dim: int,
    trace_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = x[:, :raw_dim]
    phys_end = raw_dim + physics_dim
    phys = x[:, raw_dim:phys_end]
    if trace_dim == 0:
        empty = np.empty((x.shape[0], 0), dtype=np.float64)
        return raw, phys, empty, empty
    tr_end = phys_end + trace_dim
    tr_mean = x[:, phys_end:tr_end]
    tr_var = np.maximum(x[:, tr_end : tr_end + trace_dim], 0.0)
    return raw, phys, tr_mean, tr_var


def evaluate_additive_kernel(
    x1: np.ndarray,
    x2: np.ndarray,
    params: EmbeddedKernelHyperparams,
    *,
    raw_dim: int,
    physics_dim: int,
    trace_dim: int,
    compute_grads: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    r1, p1, tm1, tv1 = split_encoded_features(x1, raw_dim=raw_dim, physics_dim=physics_dim, trace_dim=trace_dim)
    r2, p2, tm2, tv2 = split_encoded_features(x2, raw_dim=raw_dim, physics_dim=physics_dim, trace_dim=trace_dim)
    weights = params.mixture_weights

    k_raw, dk_raw = _matern52_and_grads(r1, r2, params.raw_log_lengthscales)
    k_phys, dk_phys = _matern32_and_grads(p1, p2, params.physics_log_lengthscales)
    components = [k_raw, k_phys]
    if trace_dim > 0:
        k_tr, dk_tr = _normalized_trace_kernel_and_grads(tm1, tv1, tm2, tv2, params.trace_log_lengthscales)
        components.append(k_tr)
    else:
        dk_tr = np.empty((x1.shape[0], x2.shape[0], 0), dtype=np.float64)

    k_total = sum(w * comp for w, comp in zip(weights, components))
    if not compute_grads:
        return k_total, {}

    # Softmax Jacobian: dK / d(logit_c) = w_c * (K_c - K_total)
    dk_dlogits = np.stack([w * (comp - k_total) for w, comp in zip(weights, components)], axis=-1)
    grads = {
        "raw_log_ls": weights[0] * dk_raw,
        "phys_log_ls": weights[1] * dk_phys,
        "trace_log_ls": (weights[2] * dk_tr) if trace_dim > 0 else dk_tr,
        "weight_logits": dk_dlogits,
    }
    return k_total, grads


# ---------------------------------------------------------------------------
# 1D 20-Point Gauss-Hermite JND Expected Log-Likelihood (Exact Gradients)
# ---------------------------------------------------------------------------


def jnd_probabilities_numpy(
    difference: np.ndarray,
    *,
    gamma: float,
    sigma_pref: float,
) -> np.ndarray:
    d = np.asarray(difference, dtype=np.float64)
    scale = _SQRT_2 * float(sigma_pref)
    p_new = ndtr((d - gamma) / scale)
    p_anchor = ndtr((-d - gamma) / scale)
    z_hi = (gamma - d) / scale
    z_lo = (-gamma - d) / scale
    # Use tail symmetry to avoid 1 - 1 cancellation when both arguments are positive.
    p_tie = np.where(z_lo > 0.0, ndtr(-z_lo) - ndtr(-z_hi), ndtr(z_hi) - ndtr(z_lo))
    p_tie = np.maximum(p_tie, 0.0)
    return np.stack((p_new, p_tie, p_anchor), axis=-1)


def _log_jnd_and_derivs(
    d: np.ndarray,
    labels: np.ndarray,
    *,
    gamma: float,
    sigma_pref: float,
    epsilon: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute log P(y | d, gamma), d/dd, and d/dgamma for array d of shape [C, Q]."""
    scale = _SQRT_2 * float(sigma_pref)
    inv_s = 1.0 / scale
    log_p = np.empty_like(d, dtype=np.float64)
    d_dd = np.empty_like(d, dtype=np.float64)
    d_dgamma = np.empty_like(d, dtype=np.float64)

    mask_new = labels == 0
    mask_tie = labels == 1
    mask_anc = labels == 2

    if np.any(mask_new):
        z = (d[mask_new] - gamma) * inv_s
        lp = log_ndtr(z)
        # Exact Mills ratio phi(z)/Phi(z) = exp(-0.5 z^2 - log(sqrt(2pi)) - log_ndtr(z))
        mills = np.exp(-0.5 * z * z - _LOG_SQRT_2PI - lp)
        log_p[mask_new] = lp
        d_dd[mask_new] = mills * inv_s
        d_dgamma[mask_new] = -mills * inv_s

    if np.any(mask_anc):
        z = (-d[mask_anc] - gamma) * inv_s
        lp = log_ndtr(z)
        mills = np.exp(-0.5 * z * z - _LOG_SQRT_2PI - lp)
        log_p[mask_anc] = lp
        d_dd[mask_anc] = -mills * inv_s
        d_dgamma[mask_anc] = -mills * inv_s

    if np.any(mask_tie):
        d_t = d[mask_tie]
        z_hi = (gamma - d_t) * inv_s
        z_lo = (-gamma - d_t) * inv_s
        p_raw = np.where(z_lo > 0.0, ndtr(-z_lo) - ndtr(-z_hi), ndtr(z_hi) - ndtr(z_lo))
        clamped = p_raw < epsilon
        p_safe = np.maximum(p_raw, epsilon)
        phi_hi = _INV_SQRT_2PI * np.exp(-0.5 * z_hi * z_hi)
        phi_lo = _INV_SQRT_2PI * np.exp(-0.5 * z_lo * z_lo)
        log_p[mask_tie] = np.log(p_safe)
        d_dd[mask_tie] = np.where(clamped, 0.0, (-phi_hi + phi_lo) * inv_s / p_safe)
        d_dgamma[mask_tie] = np.where(clamped, 0.0, (phi_hi + phi_lo) * inv_s / p_safe)

    return log_p, d_dd, d_dgamma


def gauss_hermite_jnd_elbo_terms(
    mu_d: np.ndarray,
    var_d: np.ndarray,
    labels: np.ndarray,
    *,
    gamma: float,
    sigma_pref: float,
    epsilon: float = 1e-12,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Deterministic 20-point 1D Gauss-Hermite expected log-likelihood + exact grads."""
    safe_var = np.maximum(np.asarray(var_d, dtype=np.float64), 1e-12)
    sqrt_2v = np.sqrt(2.0 * safe_var)
    # Shape [C, 20]
    d_grid = mu_d[:, None] + sqrt_2v[:, None] * _GH_NODES[None, :]
    log_p, d_dd, d_dgamma = _log_jnd_and_derivs(
        d_grid, labels, gamma=gamma, sigma_pref=sigma_pref, epsilon=epsilon
    )
    ell = float(np.sum(log_p @ _GH_WEIGHTS))
    g_mu = d_dd @ _GH_WEIGHTS
    # Exact derivative d/d(var_d) using chain rule through sqrt(2*var_d) * x_q:
    g_var = ((d_dd * _GH_NODES[None, :]) @ _GH_WEIGHTS) / sqrt_2v
    g_gamma = float(np.sum(d_dgamma @ _GH_WEIGHTS))
    return ell, g_mu, g_var, g_gamma


# ---------------------------------------------------------------------------
# Opper-Archambeau Exact O(C) Variational Inference + Envelope-Theorem L-BFGS
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddedPreferenceGPModel:
    train_inputs: np.ndarray
    raw_dim: int
    physics_dim: int
    trace_dim: int
    hyperparams: EmbeddedKernelHyperparams
    gamma: float
    sigma_pref: float
    jitter: float
    chol_k: np.ndarray  # L_K [N, N]
    chol_b: np.ndarray  # L_B [N, N]
    whitened_mean: np.ndarray  # m_bar [N]
    dual_lambda: np.ndarray  # lambda [C]
    elbo: float
    outer_iterations: int
    converged: bool

    def predict(self, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_star = np.asarray(inputs, dtype=np.float64)
        k_xxs, _ = evaluate_additive_kernel(
            self.train_inputs,
            x_star,
            self.hyperparams,
            raw_dim=self.raw_dim,
            physics_dim=self.physics_dim,
            trace_dim=self.trace_dim,
            compute_grads=False,
        )
        k_ss, _ = evaluate_additive_kernel(
            x_star,
            x_star,
            self.hyperparams,
            raw_dim=self.raw_dim,
            physics_dim=self.physics_dim,
            trace_dim=self.trace_dim,
            compute_grads=False,
        )
        # V_* = L_K^{-1} K_{X, X_*}, U_* = L_B^{-1} V_*
        v_star = solve_triangular(self.chol_k, k_xxs, lower=True, check_finite=False)
        u_star = solve_triangular(self.chol_b, v_star, lower=True, check_finite=False)
        mean = v_star.T @ self.whitened_mean
        cov = k_ss - (v_star.T @ v_star) + (u_star.T @ u_star)
        cov = 0.5 * (cov + cov.T)
        return mean, cov


def _solve_inner_opper_archambeau(
    chol_k: np.ndarray,
    incidence_e: np.ndarray,
    labels: np.ndarray,
    *,
    gamma: float,
    sigma_pref: float,
    epsilon: float = 1e-12,
    init_m_bar: np.ndarray | None = None,
    init_lam: np.ndarray | None = None,
    max_iters: int = 35,
    tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]:
    """Exact inner VI optimum (m_bar*, lambda*) for fixed K and gamma.

    Returns (m_bar, lam, chol_b, elbo, g_mu, g_gamma).
    """
    n = chol_k.shape[0]
    c = incidence_e.shape[0]
    if c == 0:
        eye = np.eye(n, dtype=np.float64)
        return np.zeros(n), np.zeros(0), eye, 0.0, np.zeros(0), 0.0

    w_mat = incidence_e @ chol_k  # [C, N]
    eye_n = np.eye(n, dtype=np.float64)
    m_bar = np.zeros(n, dtype=np.float64) if init_m_bar is None else init_m_bar.copy()
    lam = np.full(c, 0.25, dtype=np.float64) if init_lam is None else np.maximum(init_lam.copy(), 1e-8)

    def _eval_elbo(m_vec: np.ndarray, lam_vec: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
        b_mat = eye_n + (w_mat.T * lam_vec[None, :]) @ w_mat
        chol_b, _ = _stable_cholesky(b_mat, 1e-12)
        u_mat = solve_triangular(chol_b, w_mat.T, lower=True, check_finite=False)  # [N, C]
        mu_d = w_mat @ m_vec
        var_d = np.sum(u_mat * u_mat, axis=0)
        ell, g_mu, g_var, g_gamma = gauss_hermite_jnd_elbo_terms(
            mu_d, var_d, labels, gamma=gamma, sigma_pref=sigma_pref, epsilon=epsilon
        )
        inv_chol_b = solve_triangular(chol_b, eye_n, lower=True, check_finite=False)
        tr_b_inv = float(np.sum(inv_chol_b * inv_chol_b))
        logdet_b = 2.0 * float(np.sum(np.log(np.diag(chol_b))))
        kl = 0.5 * (float(np.dot(m_vec, m_vec)) + tr_b_inv - n + logdet_b)
        return ell - kl, chol_b, g_mu, g_var, g_gamma

    elbo, chol_b, g_mu, g_var, g_gamma = _eval_elbo(m_bar, lam)
    for _ in range(max_iters):
        # Exact Opper-Archambeau fixed point: lambda* = -2 * dE[log P]/d(var_d) > 0
        target_lam = np.clip(-2.0 * g_var, 1e-8, 1e4)
        # Exact Newton step for m_bar using B = I + W^T diag(lambda) W
        grad_m = w_mat.T @ g_mu - m_bar
        if float(np.max(np.abs(grad_m))) < tol and float(np.max(np.abs(target_lam - lam))) < tol * 10.0:
            break

        # Update lambda with damping if needed so ELBO strictly improves.
        step_l = 1.0
        for _ in range(8):
            cand_lam = (1.0 - step_l) * lam + step_l * target_lam
            cand_elbo, cand_cb, cand_gmu, cand_gv, cand_gg = _eval_elbo(m_bar, cand_lam)
            if cand_elbo >= elbo - 1e-12:
                lam, elbo, chol_b, g_mu, g_var, g_gamma = (
                    cand_lam,
                    cand_elbo,
                    cand_cb,
                    cand_gmu,
                    cand_gv,
                    cand_gg,
                )
                break
            step_l *= 0.5

        grad_m = w_mat.T @ g_mu - m_bar
        rhs = solve_triangular(chol_b, grad_m, lower=True, check_finite=False)
        delta_m = solve_triangular(chol_b.T, rhs, lower=False, check_finite=False)

        step_m = 1.0
        for _ in range(10):
            cand_m = m_bar + step_m * delta_m
            cand_elbo, cand_cb, cand_gmu, cand_gv, cand_gg = _eval_elbo(cand_m, lam)
            if cand_elbo >= elbo - 1e-12:
                m_bar, elbo, chol_b, g_mu, g_var, g_gamma = (
                    cand_m,
                    cand_elbo,
                    cand_cb,
                    cand_gmu,
                    cand_gv,
                    cand_gg,
                )
                break
            step_m *= 0.5

    return m_bar, lam, chol_b, elbo, g_mu, g_gamma


def fit_embedded_preference_gp(
    *,
    train_inputs: np.ndarray,
    comparison_indices: np.ndarray,
    labels: np.ndarray,
    raw_dim: int,
    physics_dim: int,
    trace_dim: int,
    config: PreferenceGPConfig,
    max_outer_iters: int = 45,
) -> EmbeddedPreferenceGPModel:
    """Fit full-fidelity Gauss-Hermite VI Preference GP in pure NumPy/SciPy float64."""
    x = np.asarray(train_inputs, dtype=np.float64)
    pairs = np.asarray(comparison_indices, dtype=np.int64).reshape((-1, 2))
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n = x.shape[0]
    c = pairs.shape[0]

    # Build sparse-like incidence matrix E [C, N]: +1 at new, -1 at anchor.
    e_mat = np.zeros((c, n), dtype=np.float64)
    for row_idx, (new_idx, anc_idx) in enumerate(pairs):
        e_mat[row_idx, new_idx] = 1.0
        e_mat[row_idx, anc_idx] = -1.0

    # Initialize kernel hyperparameters matching cpbo_kernel.py defaults (softplus(0) ~= 0.693).
    init_ls = math.log(math.log(2.0))
    init_weights = [config.initial_raw_kernel_weight, config.initial_physics_kernel_weight]
    if trace_dim > 0:
        init_weights.append(max(config.initial_trace_kernel_weight, 1e-6))
    w_arr = np.maximum(np.asarray(init_weights, dtype=np.float64), 1e-12)
    w_arr /= np.sum(w_arr)
    init_logits = np.log(w_arr)
    init_raw_gamma = _inverse_softplus(max(config.initial_gamma, 1e-12))

    # Pack outer optimization vector: [raw_log_ls, phys_log_ls, trace_log_ls, weight_logits, (raw_gamma)]
    def _pack(hp: EmbeddedKernelHyperparams, raw_gamma: float) -> np.ndarray:
        parts = [hp.raw_log_lengthscales, hp.physics_log_lengthscales, hp.trace_log_lengthscales, hp.weight_logits]
        if config.learn_gamma:
            parts.append(np.array([raw_gamma], dtype=np.float64))
        return np.concatenate(parts)

    def _unpack(vec: np.ndarray) -> tuple[EmbeddedKernelHyperparams, float]:
        pos = 0
        raw_ls = vec[pos : pos + raw_dim]
        pos += raw_dim
        phys_ls = vec[pos : pos + physics_dim]
        pos += physics_dim
        tr_ls = vec[pos : pos + trace_dim]
        pos += trace_dim
        n_w = 3 if trace_dim > 0 else 2
        logits = vec[pos : pos + n_w]
        pos += n_w
        raw_g = float(vec[pos]) if config.learn_gamma else init_raw_gamma
        return EmbeddedKernelHyperparams(raw_ls, phys_ls, tr_ls, logits), raw_g

    init_hp = EmbeddedKernelHyperparams(
        raw_log_lengthscales=np.full(raw_dim, init_ls, dtype=np.float64),
        physics_log_lengthscales=np.full(physics_dim, init_ls, dtype=np.float64),
        trace_log_lengthscales=np.full(trace_dim, init_ls, dtype=np.float64),
        weight_logits=init_logits,
    )

    if c == 0:
        k_mat, _ = evaluate_additive_kernel(
            x, x, init_hp, raw_dim=raw_dim, physics_dim=physics_dim, trace_dim=trace_dim
        )
        chol_k, jitter_used = _stable_cholesky(k_mat, config.covariance_jitter)
        return EmbeddedPreferenceGPModel(
            train_inputs=x,
            raw_dim=raw_dim,
            physics_dim=physics_dim,
            trace_dim=trace_dim,
            hyperparams=init_hp,
            gamma=float(config.initial_gamma),
            sigma_pref=float(config.sigma_pref),
            jitter=jitter_used,
            chol_k=chol_k,
            chol_b=np.eye(n, dtype=np.float64),
            whitened_mean=np.zeros(n, dtype=np.float64),
            dual_lambda=np.zeros(0, dtype=np.float64),
            elbo=0.0,
            outer_iterations=0,
            converged=True,
        )

    cache: dict[str, Any] = {"m_bar": None, "lam": None}
    eye_n = np.eye(n, dtype=np.float64)

    def _objective_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray]:
        hp, raw_g = _unpack(vec)
        gamma = float(_softplus(raw_g)) if config.learn_gamma else float(config.initial_gamma)
        k_mat, dk_dict = evaluate_additive_kernel(
            x, x, hp, raw_dim=raw_dim, physics_dim=physics_dim, trace_dim=trace_dim, compute_grads=True
        )
        chol_k, _ = _stable_cholesky(k_mat, config.covariance_jitter)
        m_bar, lam, chol_b, elbo, g_mu, g_gamma = _solve_inner_opper_archambeau(
            chol_k,
            e_mat,
            y,
            gamma=gamma,
            sigma_pref=config.sigma_pref,
            epsilon=config.probability_epsilon,
            init_m_bar=cache["m_bar"],
            init_lam=cache["lam"],
        )
        cache["m_bar"] = m_bar
        cache["lam"] = lam

        # Envelope Theorem exact gradient w.r.t. kernel matrix K:
        #   d(ELBO*)/dK = 0.5 * (alpha alpha^T - L_K^{-T} (I - B^{-1}) L_K^{-1})
        alpha = e_mat.T @ g_mu
        inv_lk = solve_triangular(chol_k, eye_n, lower=True, check_finite=False)
        inv_lb_inv_lk = solve_triangular(chol_b, inv_lk, lower=True, check_finite=False)
        g_k = 0.5 * (
            np.outer(alpha, alpha)
            - (inv_lk.T @ inv_lk)
            + (inv_lb_inv_lk.T @ inv_lb_inv_lk)
        )

        grad_raw = np.einsum("ij,ijk->k", g_k, dk_dict["raw_log_ls"])
        grad_phys = np.einsum("ij,ijk->k", g_k, dk_dict["phys_log_ls"])
        grad_tr = np.einsum("ij,ijk->k", g_k, dk_dict["trace_log_ls"]) if trace_dim > 0 else np.empty(0)
        grad_logits = np.einsum("ij,ijk->k", g_k, dk_dict["weight_logits"])

        grad_parts = [grad_raw, grad_phys, grad_tr, grad_logits]
        if config.learn_gamma:
            grad_parts.append(np.array([g_gamma * float(_sigmoid(raw_g))], dtype=np.float64))
        grad_vec = -np.concatenate(grad_parts)  # minimize negative ELBO
        return -elbo, grad_vec

    x0 = _pack(init_hp, init_raw_gamma)
    ls_bounds = [(math.log(0.05), math.log(20.0))] * (raw_dim + physics_dim + trace_dim)
    logit_bounds = [(-5.0, 5.0)] * (3 if trace_dim > 0 else 2)
    gamma_bounds = [(-8.0, 3.0)] if config.learn_gamma else []
    bounds = ls_bounds + logit_bounds + gamma_bounds

    result = minimize(
        _objective_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": max_outer_iters, "ftol": 1e-10, "gtol": 1e-7},
    )
    opt_hp, opt_raw_g = _unpack(result.x)
    opt_gamma = float(_softplus(opt_raw_g)) if config.learn_gamma else float(config.initial_gamma)
    k_opt, _ = evaluate_additive_kernel(
        x, x, opt_hp, raw_dim=raw_dim, physics_dim=physics_dim, trace_dim=trace_dim
    )
    chol_k, jitter_used = _stable_cholesky(k_opt, config.covariance_jitter)
    m_bar, lam, chol_b, elbo, _, _ = _solve_inner_opper_archambeau(
        chol_k,
        e_mat,
        y,
        gamma=opt_gamma,
        sigma_pref=config.sigma_pref,
        epsilon=config.probability_epsilon,
        init_m_bar=cache["m_bar"],
        init_lam=cache["lam"],
        max_iters=50,
    )
    return EmbeddedPreferenceGPModel(
        train_inputs=x,
        raw_dim=raw_dim,
        physics_dim=physics_dim,
        trace_dim=trace_dim,
        hyperparams=opt_hp,
        gamma=opt_gamma,
        sigma_pref=float(config.sigma_pref),
        jitter=jitter_used,
        chol_k=chol_k,
        chol_b=chol_b,
        whitened_mean=m_bar,
        dual_lambda=lam,
        elbo=elbo,
        outer_iterations=int(result.nit),
        converged=bool(result.success),
    )


# ---------------------------------------------------------------------------
# Pure-NumPy L-BFGS Trace Surrogates (with Repeated-Recipe Collapse)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ExactRbfGPModel:
    train_x: np.ndarray
    chol: np.ndarray
    alpha: np.ndarray
    log_ls: np.ndarray
    output_scale: float
    noise_var: float

    def predict(self, x_star: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ls = np.exp(self.log_ls)
        diff = (self.train_x[:, None, :] - x_star[None, :, :]) / ls[None, None, :]
        k_xs = self.output_scale * np.exp(-0.5 * np.sum(diff * diff, axis=-1))
        mean = k_xs.T @ self.alpha
        v = solve_triangular(self.chol, k_xs, lower=True, check_finite=False)
        var = np.maximum(self.output_scale - np.sum(v * v, axis=0), 0.0) + self.noise_var
        return mean, var


class EmbeddedTraceSurrogate:
    """Pure-NumPy float64 L-BFGS trace surrogate with repeated-recipe collapsing."""

    def __init__(self, config: TraceSurrogateConfig, *, max_unique_points: int = 64) -> None:
        self.config = config
        self.max_unique_points = int(max_unique_points)
        self.models: list[_ExactRbfGPModel] = []
        self.feature_median: np.ndarray | None = None
        self.feature_scale: np.ndarray | None = None
        self.enabled = False
        self.warnings: tuple[str, ...] = ()

    def fit(self, train_x: np.ndarray, trace_rows: np.ndarray) -> bool:
        x = np.asarray(train_x, dtype=np.float64)
        rows = np.asarray(trace_rows, dtype=np.float64)
        self.enabled = False
        self.models = []
        if len(x) < self.config.minimum_valid_telemetry_shots:
            self.warnings = ("trace_kernel_waiting_for_minimum_telemetry_shots",)
            return False
        unique, inverse = np.unique(x, axis=0, return_inverse=True)
        if len(unique) < 4:
            self.warnings = ("trace_kernel_waiting_for_distinct_validation_recipes",)
            return False
        held_out = (inverse % 4) == 3
        val = EmbeddedTraceSurrogate(self.config, max_unique_points=self.max_unique_points)
        if not val._fit_training(x[~held_out], rows[~held_out]):
            self.warnings = ("trace_kernel_validation_fit_failed",)
            return False
        pred_mean, _ = val.predict(x[held_out])
        target = (rows[held_out] - val.feature_median) / val.feature_scale
        errors = np.mean((pred_mean - target) ** 2, axis=0)
        baseline_mse = float(np.mean(target * target))
        mse = float(np.mean(errors))
        if (
            not np.all(np.isfinite(errors))
            or np.any(np.sqrt(errors) > self.config.validation_max_standardized_rmse)
            or baseline_mse <= self.config.feature_epsilon
            or mse > 0.9 * baseline_mse
        ):
            self.warnings = ("trace_kernel_held_out_validation_failed",)
            return False
        return self._fit_training(x, rows)

    def _fit_training(self, train_x: np.ndarray, trace_rows: np.ndarray) -> bool:
        x = np.asarray(train_x, dtype=np.float64)
        rows = np.asarray(trace_rows, dtype=np.float64)
        median = np.quantile(rows, 0.5, axis=0)
        scale = np.maximum(np.quantile(rows, 0.75, axis=0) - np.quantile(rows, 0.25, axis=0), self.config.feature_epsilon)
        std_rows = (rows - median) / scale
        self.feature_median = median
        self.feature_scale = scale

        # Collapse exact repeated recipes into sufficient statistics (mean + count).
        unique_x, inverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
        if len(unique_x) > self.max_unique_points:
            # Retain most-recent unique points up to MCU cap.
            keep = np.arange(len(unique_x) - self.max_unique_points, len(unique_x))
            keep_mask = np.isin(inverse, keep)
            x = x[keep_mask]
            std_rows = std_rows[keep_mask]
            unique_x, inverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)

        n_u = len(unique_x)
        dim = unique_x.shape[1]
        y_means = np.zeros((n_u, std_rows.shape[1]), dtype=np.float64)
        for idx in range(n_u):
            y_means[idx] = np.mean(std_rows[inverse == idx], axis=0)

        self.models = []
        inv_counts = 1.0 / counts.astype(np.float64)
        eye_u = np.eye(n_u, dtype=np.float64)
        bounds = [(math.log(0.05), math.log(20.0))] * dim + [(-4.0, 4.0), (math.log(self.config.observation_noise_floor), 2.0)]

        for feat_idx in range(std_rows.shape[1]):
            y_bar = y_means[:, feat_idx]
            y_all = std_rows[:, feat_idx]
            # Within-group sum of squares for exact collapsed MLL
            ss_within = float(np.sum((y_all - y_bar[inverse]) ** 2))
            n_total = len(y_all)

            def _neg_mll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
                log_ls = theta[:dim]
                log_sf2 = float(theta[dim])
                log_sn2 = float(theta[dim + 1])
                sf2 = math.exp(log_sf2)
                sn2 = max(math.exp(log_sn2), self.config.observation_noise_floor)
                ls = np.exp(log_ls)
                diff = (unique_x[:, None, :] - unique_x[None, :, :]) / ls[None, None, :]
                sq = diff * diff
                k_base = np.exp(-0.5 * np.sum(sq, axis=-1))
                k_mat = sf2 * k_base
                cov = k_mat + np.diag(sn2 * inv_counts) + eye_u * self.config.jitter
                chol, _ = _stable_cholesky(cov, 1e-12)
                alpha = solve_triangular(chol.T, solve_triangular(chol, y_bar, lower=True, check_finite=False), lower=False, check_finite=False)
                inv_c = solve_triangular(chol, eye_u, lower=True, check_finite=False)
                cov_inv = inv_c.T @ inv_c
                g_cov = 0.5 * (np.outer(alpha, alpha) - cov_inv)

                # Collapsed exact marginal log likelihood:
                logdet_collapsed = 2.0 * float(np.sum(np.log(np.diag(chol))))
                extra_logdet = (n_total - n_u) * math.log(sn2) + float(np.sum(np.log(counts)))
                mll = -0.5 * (float(np.dot(y_bar, alpha)) + ss_within / sn2 + logdet_collapsed + extra_logdet + n_total * math.log(2.0 * math.pi))

                dk_dlog_ls = k_mat[:, :, None] * sq
                g_ls = np.einsum("ij,ijk->k", g_cov, dk_dlog_ls)
                g_sf2 = float(np.sum(g_cov * k_mat))
                g_sn2 = float(np.sum(np.diag(g_cov) * (sn2 * inv_counts))) + 0.5 * (ss_within / sn2 - (n_total - n_u))
                return -mll, -np.concatenate((g_ls, [g_sf2, g_sn2]))

            x0 = np.concatenate((np.zeros(dim), [0.0, math.log(0.05)]))
            res = minimize(_neg_mll_and_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 30})
            log_ls = res.x[:dim]
            sf2 = math.exp(float(res.x[dim]))
            sn2 = max(math.exp(float(res.x[dim + 1])), self.config.observation_noise_floor)
            ls = np.exp(log_ls)
            diff = (unique_x[:, None, :] - unique_x[None, :, :]) / ls[None, None, :]
            cov = sf2 * np.exp(-0.5 * np.sum(diff * diff, axis=-1)) + np.diag(sn2 * inv_counts) + eye_u * self.config.jitter
            chol, _ = _stable_cholesky(cov, 1e-12)
            alpha = solve_triangular(chol.T, solve_triangular(chol, y_bar, lower=True, check_finite=False), lower=False, check_finite=False)
            self.models.append(_ExactRbfGPModel(unique_x, chol, alpha, log_ls, sf2, sn2))

        self.enabled = len(self.models) == std_rows.shape[1]
        return self.enabled

    def predict(self, x_star: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x_star, dtype=np.float64)
        if not self.enabled:
            empty = np.empty((x.shape[0], 0), dtype=np.float64)
            return empty, empty
        means, vars_ = [], []
        for model in self.models:
            m, v = model.predict(x)
            means.append(m)
            vars_.append(np.maximum(v, self.config.observation_noise_floor))
        return np.stack(means, axis=-1), np.stack(vars_, axis=-1)


# ---------------------------------------------------------------------------
# Conditional-Coordinate Gauss-Legendre MES + Robert-Gibbs Far-Tail Fallback
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddedMESResult:
    candidate_index: int
    acquisition_value: float
    outcome_probabilities: dict[str, float]
    all_acquisition_values: tuple[float, ...]
    quadrature_evaluations: int
    gibbs_fallback_count: int


def _categorical_entropy_np(probs: np.ndarray, *, epsilon: float = 1e-12) -> np.ndarray:
    return -np.sum(probs * np.log(np.maximum(probs, epsilon)), axis=-1)


def _sample_upper_truncated_normal_np(mean: float, std: float, upper: float, rng: np.random.Generator) -> float:
    if math.isinf(upper) and upper > 0:
        return float(mean + std * rng.standard_normal())
    alpha = (upper - mean) / std
    if alpha < -5.0:
        lower = -alpha
        rate = 0.5 * (lower + math.sqrt(lower * lower + 4.0))
        for _ in range(10_000):
            u1 = max(float(rng.random()), 1e-15)
            proposal = lower - math.log(u1) / rate
            u2 = max(float(rng.random()), 1e-15)
            if math.log(u2) <= -0.5 * (proposal - rate) ** 2:
                return float(mean - std * proposal)
        return float(upper)
    p_hi = max(float(ndtr(alpha)), 1e-15)
    rank = min(max(float(rng.random()) * p_hi, 1e-15), 1.0 - 1e-15)
    return float(min(mean + std * float(ndtri(rank)), upper))


def _conditional_probs_gibbs_fallback(
    mean: np.ndarray,
    cov: np.ndarray,
    upper: tuple[float, float],
    *,
    gamma: float,
    sigma_pref: float,
    sample_count: int,
    burn_in: int,
    thinning: int,
    rng: np.random.Generator,
) -> np.ndarray:
    v0 = max(float(cov[0, 0]), 1e-14)
    v1 = max(float(cov[1, 1]), 1e-14)
    c01 = float(cov[0, 1])
    s0_cond = math.sqrt(max(v0 - (c01 * c01) / v1, 1e-14))
    s1_cond = math.sqrt(max(v1 - (c01 * c01) / v0, 1e-14))
    x0 = min(float(mean[0]), upper[0] - 0.1 * math.sqrt(v0)) if math.isfinite(upper[0]) else float(mean[0])
    x1 = min(float(mean[1]), upper[1] - 0.1 * math.sqrt(v1)) if math.isfinite(upper[1]) else float(mean[1])
    diffs = np.empty(sample_count, dtype=np.float64)
    total = burn_in + sample_count * thinning
    out_i = 0
    for step in range(total):
        m0 = float(mean[0]) + (c01 / v1) * (x1 - float(mean[1]))
        x0 = _sample_upper_truncated_normal_np(m0, s0_cond, upper[0], rng)
        m1 = float(mean[1]) + (c01 / v0) * (x0 - float(mean[0]))
        x1 = _sample_upper_truncated_normal_np(m1, s1_cond, upper[1], rng)
        if step >= burn_in and (step - burn_in) % thinning == 0:
            diffs[out_i] = x0 - x1
            out_i += 1
    probs = np.mean(jnd_probabilities_numpy(diffs, gamma=gamma, sigma_pref=sigma_pref), axis=0)
    return probs / max(float(np.sum(probs)), 1e-12)


def conditional_jnd_probs_bivariate_truncated(
    mean: np.ndarray,
    cov: np.ndarray,
    upper: tuple[float, float],
    *,
    gamma: float,
    sigma_pref: float,
    rng: np.random.Generator,
    gibbs_samples: int = 256,
    gibbs_burn_in: int = 64,
    gibbs_thinning: int = 2,
) -> tuple[np.ndarray, bool]:
    """Compute E[P(R | f_x - f_a, gamma) | f_x <= u_x, f_a <= u_a] deterministically.

    Uses exact conditional-coordinate Gauss-Legendre quadrature (20 x 16 nodes)
    with log-sum-exp weight normalization, falling back to Robert-Gibbs only in
    extreme lower tails (alpha < -4.5) or near-singular correlation (|rho| > 0.9995).
    """
    m_x, m_a = float(mean[0]), float(mean[1])
    v_x = max(float(cov[0, 0]), 1e-12)
    v_a = max(float(cov[1, 1]), 1e-12)
    s_x, s_a = math.sqrt(v_x), math.sqrt(v_a)
    rho = float(np.clip(float(cov[0, 1]) / (s_x * s_a), -0.999999, 0.999999))
    u_x, u_a = float(upper[0]), float(upper[1])

    alpha_x = (u_x - m_x) / s_x if math.isfinite(u_x) else 8.0
    alpha_a = (u_a - m_a) / s_a if math.isfinite(u_a) else 8.0

    if alpha_x < -4.5 or alpha_a < -4.5 or abs(rho) > 0.9995:
        probs = _conditional_probs_gibbs_fallback(
            mean,
            cov,
            upper,
            gamma=gamma,
            sigma_pref=sigma_pref,
            sample_count=gibbs_samples,
            burn_in=gibbs_burn_in,
            thinning=gibbs_thinning,
            rng=rng,
        )
        return probs, True

    # Integrate z_a over tight active Gaussian support (captures > 1 - 1e-7 of mass).
    a_hi = min(alpha_a, 5.5)
    a_lo = -5.5 if alpha_a >= 0.0 else (a_hi - 5.0)
    half_a = 0.5 * (a_hi - a_lo)
    mid_a = 0.5 * (a_hi + a_lo)
    z_a = mid_a + half_a * _GL_A_NODES  # [24]
    f_a = m_a + s_a * z_a
    log_wa = np.log(half_a * _GL_A_WEIGHTS) - 0.5 * z_a * z_a

    # Condition f_x | f_a: exact Gaussian N(m_x + rho * s_x * z_a, s_x^2 * (1 - rho^2))
    s_x_cond = s_x * math.sqrt(max(1.0 - rho * rho, 1e-12))
    m_x_cond = m_x + rho * s_x * z_a  # [24]
    alpha_x_cond = (u_x - m_x_cond) / s_x_cond if math.isfinite(u_x) else np.full_like(m_x_cond, 5.5)

    if np.any(alpha_x_cond < -6.0):
        # If the active mass shifts into deep conditional tails, use Robert-Gibbs fallback.
        probs = _conditional_probs_gibbs_fallback(
            mean,
            cov,
            upper,
            gamma=gamma,
            sigma_pref=sigma_pref,
            sample_count=gibbs_samples,
            burn_in=gibbs_burn_in,
            thinning=gibbs_thinning,
            rng=rng,
        )
        return probs, True

    x_hi = np.minimum(alpha_x_cond, 5.5)  # [24]
    x_lo = np.where(alpha_x_cond >= 0.0, -5.5, x_hi - 5.0)  # [24]
    half_x = 0.5 * (x_hi - x_lo)  # [24]
    mid_x = 0.5 * (x_hi + x_lo)  # [24]
    # Grid shapes [24, 20]
    z_x = mid_x[:, None] + half_x[:, None] * _GL_X_NODES[None, :]
    f_x = m_x_cond[:, None] + s_x_cond * z_x
    log_wx = np.log(half_x[:, None] * _GL_X_WEIGHTS[None, :]) - 0.5 * z_x * z_x

    log_joint = log_wa[:, None] + log_wx
    max_log = float(np.max(log_joint))
    weights = np.exp(log_joint - max_log)
    weights /= np.sum(weights)

    diffs = f_x - f_a[:, None]
    probs_grid = jnd_probabilities_numpy(diffs, gamma=gamma, sigma_pref=sigma_pref)  # [20, 16, 3]
    probs = np.sum(weights[:, :, None] * probs_grid, axis=(0, 1))
    probs = np.maximum(probs, 0.0)
    probs /= max(float(np.sum(probs)), 1e-12)
    return probs, False


def evaluate_embedded_cpbo_mes(
    *,
    posterior_mean: np.ndarray,
    posterior_covariance: np.ndarray,
    candidate_indices: Sequence[int],
    maximum_indices: Sequence[int] | None,
    anchor_index: int,
    gamma: float,
    sigma_pref: float,
    config: MESConfig,
    seed: int,
    covariance_jitter: float = 1e-6,
    prior_log_weights: np.ndarray | None = None,
) -> EmbeddedMESResult:
    """Pure-NumPy float64 CPBO-MES using O(K^2) centering + conditional quadrature."""
    mean = np.asarray(posterior_mean, dtype=np.float64).reshape(-1)
    cov = np.asarray(posterior_covariance, dtype=np.float64)
    cand_idx = tuple(int(i) for i in candidate_indices)
    max_idx = tuple(range(len(mean))) if maximum_indices is None else tuple(int(i) for i in maximum_indices)
    anchor_is_feasible = anchor_index in max_idx

    # O(K^2) zero-centering without constructing dense KxK centering matrix.
    centered_mean = mean - float(np.mean(mean))
    row_mean = np.mean(cov, axis=1, keepdims=True)
    col_mean = np.mean(cov, axis=0, keepdims=True)
    grand_mean = float(np.mean(cov))
    centered_cov = cov - row_mean - col_mean + grand_mean
    centered_cov = 0.5 * (centered_cov + centered_cov.T)

    # Approximate max-value distribution over feasible candidates.
    rng = np.random.default_rng(seed + 17)
    sub_mean = centered_mean[list(max_idx)]
    sub_cov = centered_cov[np.ix_(max_idx, max_idx)]
    chol, _ = _stable_cholesky(sub_cov, covariance_jitter)
    noise = rng.standard_normal((config.posterior_max_function_samples, len(max_idx)))
    samples = sub_mean[None, :] + noise @ chol.T
    samples -= np.mean(samples, axis=-1, keepdims=True)
    direct_maxima = np.max(samples, axis=-1)

    if config.maximum_strategy == "direct_max_samples":
        max_samples = direct_maxima
    else:
        q_probs = np.array([0.25, 0.50, 0.75], dtype=np.float64)
        quantiles = np.quantile(direct_maxima, q_probs)
        g_coords = -np.log(-np.log(q_probs))
        design = np.column_stack((np.ones_like(g_coords), g_coords))
        sol, *_ = np.linalg.lstsq(design, quantiles, rcond=None)
        loc, scale = float(sol[0]), float(sol[1])
        if not math.isfinite(scale) or scale <= 1e-9:
            scale = max(float(np.std(direct_maxima)), 1e-6) * math.sqrt(6.0) / math.pi
            loc = float(np.median(direct_maxima)) + scale * math.log(math.log(2.0))
        rng_g = np.random.default_rng(seed + 29)
        ranks = config.rank_epsilon + rng_g.random(config.gumbel_maximum_samples) * (1.0 - 2.0 * config.rank_epsilon)
        max_samples = loc - scale * np.log(-np.log(ranks))

    # Weighted histogram bins matching cpbo_mes._weighted_bins.
    lo_m, hi_m = float(np.min(max_samples)), float(np.max(max_samples))
    if hi_m - lo_m <= 1e-12:
        rep_vals = np.array([lo_m], dtype=np.float64)
        rep_weights = np.array([1.0], dtype=np.float64)
    else:
        edges = np.linspace(lo_m, hi_m, config.maximum_value_bins + 1)
        bucket_ids = np.searchsorted(edges[1:-1], max_samples, side="right")
        vals, counts = [], []
        for b in range(config.maximum_value_bins):
            in_b = max_samples[bucket_ids == b]
            if len(in_b):
                vals.append(float(np.mean(in_b)))
                counts.append(len(in_b))
        rep_vals = np.asarray(vals, dtype=np.float64)
        rep_weights = np.asarray(counts, dtype=np.float64) / float(sum(counts))

    # Unconditional predictive probabilities and entropies.
    cand_arr = np.asarray(cand_idx, dtype=np.int64)
    mean_diff = mean[cand_arr] - mean[anchor_index]
    diff_var = np.maximum(
        cov[cand_arr, cand_arr] + cov[anchor_index, anchor_index] - 2.0 * cov[cand_arr, anchor_index],
        0.0,
    )
    total_sd = np.sqrt(diff_var + 2.0 * sigma_pref * sigma_pref)
    p_new = ndtr((mean_diff - gamma) / total_sd)
    p_anc = ndtr((-mean_diff - gamma) / total_sd)
    z_hi = (gamma - mean_diff) / total_sd
    z_lo = (-gamma - mean_diff) / total_sd
    p_tie = np.maximum(np.where(z_lo > 0.0, ndtr(-z_lo) - ndtr(-z_hi), ndtr(z_hi) - ndtr(z_lo)), 0.0)
    uncond_probs = np.stack((p_new, p_tie, p_anc), axis=-1)
    uncond_entropies = _categorical_entropy_np(uncond_probs, epsilon=config.entropy_epsilon)

    acq_values: list[float] = []
    quad_count = 0
    gibbs_count = 0

    for local_i, c_idx in enumerate(cand_idx):
        pair_mean = centered_mean[[c_idx, anchor_index]]
        pair_cov = centered_cov[np.ix_([c_idx, anchor_index], [c_idx, anchor_index])]
        cond_entropy = 0.0
        for m_i, (m_val, w_val) in enumerate(zip(rep_vals, rep_weights)):
            upper = (float(m_val), float(m_val) if anchor_is_feasible else float("inf"))
            pair_rng = np.random.default_rng(seed + c_idx * 100_003 + m_i * 997)
            cond_probs, used_gibbs = conditional_jnd_probs_bivariate_truncated(
                pair_mean,
                pair_cov,
                upper,
                gamma=gamma,
                sigma_pref=sigma_pref,
                rng=pair_rng,
                gibbs_samples=config.truncated_samples_per_bin,
                gibbs_burn_in=config.gibbs_burn_in,
                gibbs_thinning=config.gibbs_thinning,
            )
            if used_gibbs:
                gibbs_count += 1
            else:
                quad_count += 1
            cond_entropy += float(w_val) * float(_categorical_entropy_np(cond_probs, epsilon=config.entropy_epsilon))
        raw_ig = float(uncond_entropies[local_i]) - cond_entropy
        acq_values.append(0.0 if -1e-6 <= raw_ig < 0.0 else raw_ig)

    raw_best_pos = max(range(len(acq_values)), key=acq_values.__getitem__)
    if prior_log_weights is not None:
        log_w = np.asarray(prior_log_weights, dtype=np.float64).reshape(-1)
        if len(log_w) != len(cand_idx):
            raise ValueError("prior_log_weights length must match candidate_indices")
        if not np.all(np.isfinite(log_w)):
            raise ValueError("prior_log_weights must be finite")
        shifted_weights = np.exp(log_w - float(np.max(log_w)))
        if acq_values[raw_best_pos] > 0.0:
            final_acq = [max(0.0, float(a)) * float(w) for a, w in zip(acq_values, shifted_weights)]
        else:
            final_acq = [float(w) for w in shifted_weights]
        best_pos = max(range(len(final_acq)), key=final_acq.__getitem__)
    else:
        final_acq = acq_values
        best_pos = raw_best_pos
    best_probs = uncond_probs[best_pos]
    return EmbeddedMESResult(
        candidate_index=cand_idx[best_pos],
        acquisition_value=max(0.0, final_acq[best_pos]),
        outcome_probabilities={
            PreferenceLabel.NEW_BETTER.value: float(best_probs[0]),
            PreferenceLabel.TIE.value: float(best_probs[1]),
            PreferenceLabel.ANCHOR_BETTER.value: float(best_probs[2]),
        },
        all_acquisition_values=tuple(final_acq),
        quadrature_evaluations=quad_count,
        gibbs_fallback_count=gibbs_count,
    )


# ---------------------------------------------------------------------------
# End-to-End Embedded 2D [grind, dose] / 3D CPBO Suggester + Golden Fixture Exporter
# ---------------------------------------------------------------------------


def build_embedded_candidates_numpy(
    *,
    run_id: str,
    recipe_space: RecipeSpace,
    evaluated_recipes: Sequence[RecipePoint],
    anchor_recipe: RecipePoint,
    lower_bounds: tuple[float, float, float],
    upper_bounds: tuple[float, float, float],
    config: MESConfig,
    seed: int,
) -> tuple[tuple[RecipePoint, ...], tuple[int, ...], tuple[int, ...], int]:
    """Generate quantized non-duplicate embedded CPBO candidates (supports 3D fallback and 2D RL lock)."""
    lo = np.asarray(lower_bounds, dtype=np.float64)
    hi = np.asarray(upper_bounds, dtype=np.float64)
    if lo.shape != (3,) or hi.shape != (3,) or np.any(lo < 0.0) or np.any(hi > 1.0) or np.any(lo > hi):
        raise ValueError("bounds must satisfy 0 <= lower <= upper <= 1 in 3D")
    sobol = qmc.Sobol(d=3, scramble=True, seed=seed)
    n_pow2 = 1 << max(1, (config.sobol_candidate_count - 1).bit_length())
    sobol_pts = lo[None, :] + sobol.random(n_pow2)[: config.sobol_candidate_count] * (hi - lo)[None, :]

    rng = np.random.default_rng(seed + 1_000_003)
    center = np.asarray(anchor_recipe.normalized_x, dtype=np.float64)
    width = np.maximum(hi - lo, 1e-6)
    local_pts = np.clip(center[None, :] + 0.15 * width[None, :] * rng.standard_normal((config.local_candidate_count, 3)), lo, hi)

    mid = 0.5 * (lo + hi)
    boundary = [mid]
    for d in range(3):
        for bound_val in (lo[d], hi[d]):
            pt = mid.copy()
            pt[d] = bound_val
            boundary.append(pt)
    for corner in itertools.product(*zip(lo, hi)):
        boundary.append(np.asarray(corner, dtype=np.float64))

    raw_points = np.vstack((sobol_pts, local_pts, np.asarray(boundary, dtype=np.float64)))
    eval_norm = [np.asarray(r.normalized_x, dtype=np.float64) for r in evaluated_recipes]
    anc_norm = np.asarray(anchor_recipe.normalized_x, dtype=np.float64)

    candidates: list[RecipePoint] = []
    seen_ids: set[str] = set()
    for pt in raw_points:
        try:
            phys = recipe_space.inverse_recipe(pt.tolist(), quantize=True)
            cand = RecipePoint.create(run_id, recipe_space, *phys, created_at=0)
        except ValueError:
            continue
        if cand.recipe_id == anchor_recipe.recipe_id or cand.recipe_id in seen_ids:
            continue
        c_norm = np.asarray(cand.normalized_x, dtype=np.float64)
        if np.any(c_norm < lo - 1e-12) or np.any(c_norm > hi + 1e-12):
            continue
        if not config.allow_repeat_recipes and any(
            float(np.linalg.norm(c_norm - obs)) <= config.near_duplicate_tolerance for obs in eval_norm
        ):
            continue
        if float(np.linalg.norm(c_norm - anc_norm)) <= config.near_duplicate_tolerance:
            continue
        seen_ids.add(cand.recipe_id)
        candidates.append(cand)

    if not candidates:
        eval_ids = {r.recipe_id for r in evaluated_recipes}
        for offset in (0.02, 0.05, 0.10, 0.20, 0.35, 0.50):
            for dim in range(3):
                if hi[dim] - lo[dim] <= 1e-12:
                    continue
                for sign in (-1.0, 1.0):
                    pt = np.clip(anc_norm + np.eye(3)[dim] * (sign * offset), lo, hi)
                    try:
                        cand = RecipePoint.create(
                            run_id,
                            recipe_space,
                            *recipe_space.inverse_recipe(pt.tolist(), quantize=True),
                            created_at=0,
                        )
                    except ValueError:
                        continue
                    if cand.recipe_id == anchor_recipe.recipe_id or cand.recipe_id in seen_ids:
                        continue
                    if not config.allow_repeat_recipes and cand.recipe_id in eval_ids:
                        continue
                    seen_ids.add(cand.recipe_id)
                    candidates.append(cand)

    if not candidates:
        raise ValueError("no feasible nonduplicate embedded CPBO candidate exists")

    discretization: list[RecipePoint] = []
    idx_by_id: dict[str, int] = {}
    feasible_eval = [r for r in evaluated_recipes if r.inside_search_space]
    for rec in [*candidates, *feasible_eval, anchor_recipe]:
        if rec.recipe_id not in idx_by_id:
            idx_by_id[rec.recipe_id] = len(discretization)
            discretization.append(rec)
    proposal_idx = tuple(idx_by_id[r.recipe_id] for r in candidates)
    max_idx = tuple(dict.fromkeys(idx_by_id[r.recipe_id] for r in [*candidates, *feasible_eval]))
    return tuple(discretization), proposal_idx, max_idx, idx_by_id[anchor_recipe.recipe_id]


@dataclass(frozen=True)
class EmbeddedSuggestionResult:
    selected_recipe: RecipePoint
    model: EmbeddedPreferenceGPModel
    mes: EmbeddedMESResult
    lower_bounds: tuple[float, float, float]
    upper_bounds: tuple[float, float, float]
    scaler: EmbeddedRobustScaler


def suggest_embedded_cpbo(
    *,
    run_id: str,
    recipe_space: RecipeSpace,
    evaluated_recipes: Sequence[RecipePoint],
    comparison_pairs: Sequence[tuple[int, int]],
    comparison_labels: Sequence[PreferenceLabel],
    anchor_index: int,
    trust_region_state: TrustRegionState | None,
    comparison_mode: ComparisonMode,
    controller_mode: ControllerMode = ControllerMode.NEUBAY_RL,
    style_prior: BrewStylePrior | None = None,
    observed_conductances: Sequence[float | None] | None = None,
    model_config: PreferenceGPConfig | None = None,
    mes_config: MESConfig | None = None,
    trust_config: TrustRegionConfig | None = None,
    physics_config: PhysicsProxyConfig | None = None,
    hydraulic_prior_config: HydraulicPriorConfig | None = None,
    seed: int = 17,
) -> EmbeddedSuggestionResult:
    """Run one complete pure-NumPy float64 embedded CPBO step (2D [grind, dose] in NEUBAY_RL; 3D in STATIC_PROFILE)."""
    m_cfg = model_config or PreferenceGPConfig()
    a_cfg = mes_config or MESConfig()
    t_cfg = trust_config or TrustRegionConfig(initial_length=0.25)
    p_cfg = physics_config or PhysicsProxyConfig()
    h_cfg = hydraulic_prior_config or HydraulicPriorConfig()

    grid_recipes: list[RecipePoint] = list(evaluated_recipes)
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        for d in (0.0, 0.25, 0.5, 0.75, 1.0):
            for o in (0.0, 0.25, 0.5, 0.75, 1.0):
                try:
                    phys = recipe_space.inverse_recipe((f, d, o), quantize=True)
                    grid_recipes.append(RecipePoint.create(run_id, recipe_space, *phys, created_at=0))
                except ValueError:
                    continue
    scaler = EmbeddedRobustScaler.fit(np.stack([phi0_numpy(r, p_cfg) for r in grid_recipes]), scale_floor=p_cfg.robust_scale_floor)

    def _encode(recs: Sequence[RecipePoint]) -> np.ndarray:
        raw = np.asarray([r.normalized_x for r in recs], dtype=np.float64)
        phys = scaler.transform(np.stack([phi0_numpy(r, p_cfg) for r in recs]))
        return np.hstack((raw, phys))

    train_inputs = _encode(evaluated_recipes)
    pair_arr = np.asarray(comparison_pairs, dtype=np.int64).reshape((-1, 2))
    label_arr = np.asarray([_LABEL_TO_INDEX[PreferenceLabel(lbl)] for lbl in comparison_labels], dtype=np.int64)

    model = fit_embedded_preference_gp(
        train_inputs=train_inputs,
        comparison_indices=pair_arr,
        labels=label_arr,
        raw_dim=3,
        physics_dim=9,
        trace_dim=0,
        config=m_cfg,
    )

    if comparison_mode == ComparisonMode.GLOBAL_PREVIOUS or trust_region_state is None:
        lo: tuple[float, float, float] = (0.0, 0.0, 0.0)
        hi: tuple[float, float, float] = (1.0, 1.0, 1.0)
    else:
        ls = np.maximum(model.hyperparams.raw_lengthscales[:3], 1e-6)
        geom = float(np.exp(np.mean(np.log(ls))))
        factors = np.clip(ls / geom, t_cfg.shape_factor_min, t_cfg.shape_factor_max)
        half = 0.5 * trust_region_state.length * factors
        center = np.asarray(trust_region_state.center, dtype=np.float64)
        lo_arr = np.clip(center - half, 0.0, 1.0)
        hi_arr = np.clip(center + half, 0.0, 1.0)
        lo = (float(lo_arr[0]), float(lo_arr[1]), float(lo_arr[2]))
        hi = (float(hi_arr[0]), float(hi_arr[1]), float(hi_arr[2]))

    anchor_rec = evaluated_recipes[anchor_index]
    distinct_grinds = len({round(float(r.grind_size), 3) for r in evaluated_recipes})
    lo, hi = apply_per_shot_step_cap(
        lo,
        hi,
        anchor_normalized_x=anchor_rec.normalized_x,
        recipe_space=recipe_space,
        config=t_cfg,
        grinder_slope_calibrated=(distinct_grinds >= 2),
    )
    if controller_mode == ControllerMode.NEUBAY_RL:
        locked_y = float(min(1.0, max(0.0, anchor_rec.normalized_x[2])))
        lo = (lo[0], lo[1], locked_y)
        hi = (hi[0], hi[1], locked_y)

    discretization, prop_idx, max_idx, disc_anchor = build_embedded_candidates_numpy(
        run_id=run_id,
        recipe_space=recipe_space,
        evaluated_recipes=evaluated_recipes,
        anchor_recipe=anchor_rec,
        lower_bounds=lo,
        upper_bounds=hi,
        config=a_cfg,
        seed=seed + 31,
    )
    post_mean, post_cov = model.predict(_encode(discretization))
    prior_log_w: np.ndarray | None = None
    if style_prior is not None and h_cfg.enabled and observed_conductances is not None:
        target = derive_profile_hydraulic_target(style_prior, dose_g=anchor_rec.dose_g)
        if target.is_informative and h_cfg.prior_weight > 0.0:
            grind_span = max(recipe_space.grind.physical_max - recipe_space.grind.physical_min, 1e-6)
            obs_list: list[ConductanceObservation] = []
            for rec, raw_g in zip(evaluated_recipes, observed_conductances):
                if raw_g is not None and math.isfinite(float(raw_g)) and 0.02 < float(raw_g) <= 10.0:
                    obs_list.append(
                        ConductanceObservation(
                            coarser_steps=(1.0 - float(rec.normalized_x[0])) * grind_span,
                            dose_g=float(rec.dose_g),
                            conductance=float(raw_g),
                        )
                    )
            if obs_list:
                cond_model = MonotonicConductanceModel.fit(
                    obs_list,
                    prior_slope=h_cfg.default_grinder_slope,
                    prior_slope_std=h_cfg.prior_slope_std,
                    min_slope=h_cfg.min_grinder_slope,
                    max_slope=h_cfg.max_grinder_slope,
                    dose_slope_beta=h_cfg.dose_conductance_slope,
                    obs_noise_std=h_cfg.observation_noise_std,
                )
                prop_recipes = [discretization[idx] for idx in prop_idx]
                cand_coarser = np.asarray([(1.0 - float(r.normalized_x[0])) * grind_span for r in prop_recipes], dtype=np.float64)
                cand_doses = np.asarray([float(r.dose_g) for r in prop_recipes], dtype=np.float64)
                prior_log_w = cond_model.prior_utility_mean(
                    cand_coarser,
                    cand_doses,
                    target=target,
                    comparison_count=len(comparison_pairs),
                    base_prior_weight=h_cfg.prior_weight,
                    comparison_decay_scale=h_cfg.comparison_decay_scale,
                    max_abs_utility=h_cfg.max_abs_utility,
                )
    mes = evaluate_embedded_cpbo_mes(
        posterior_mean=post_mean,
        posterior_covariance=post_cov,
        candidate_indices=prop_idx,
        maximum_indices=max_idx,
        anchor_index=disc_anchor,
        gamma=model.gamma,
        sigma_pref=m_cfg.sigma_pref,
        config=a_cfg,
        seed=seed + 101,
        covariance_jitter=m_cfg.covariance_jitter,
        prior_log_weights=prior_log_w,
    )
    return EmbeddedSuggestionResult(
        selected_recipe=discretization[mes.candidate_index],
        model=model,
        mes=mes,
        lower_bounds=lo,
        upper_bounds=hi,
        scaler=scaler,
    )


def export_embedded_golden_fixture(
    *,
    train_inputs: np.ndarray,
    comparison_indices: np.ndarray,
    labels: np.ndarray,
    query_inputs: np.ndarray,
    anchor_index: int,
    model: EmbeddedPreferenceGPModel,
    mes: EmbeddedMESResult,
) -> dict[str, Any]:
    """Serialize a deterministic, data-only JSON golden fixture for Phase 3 C++ tests."""
    post_mean, post_cov = model.predict(query_inputs)
    payload = {
        "schema_version": 1,
        "format": "espressorl_embedded_cpbo_golden_v1",
        "dimensions": {
            "raw_dim": model.raw_dim,
            "physics_dim": model.physics_dim,
            "trace_dim": model.trace_dim,
        },
        "train_inputs": np.asarray(train_inputs, dtype=np.float64).tolist(),
        "comparison_indices": np.asarray(comparison_indices, dtype=np.int64).tolist(),
        "labels": np.asarray(labels, dtype=np.int64).tolist(),
        "query_inputs": np.asarray(query_inputs, dtype=np.float64).tolist(),
        "anchor_index": int(anchor_index),
        "model": {
            "raw_lengthscales": model.hyperparams.raw_lengthscales.tolist(),
            "physics_lengthscales": model.hyperparams.physics_lengthscales.tolist(),
            "trace_lengthscales": model.hyperparams.trace_lengthscales.tolist(),
            "kernel_weights": model.hyperparams.weights_dict(),
            "gamma": float(model.gamma),
            "sigma_pref": float(model.sigma_pref),
            "elbo": float(model.elbo),
            "whitened_mean": model.whitened_mean.tolist(),
            "dual_lambda": model.dual_lambda.tolist(),
        },
        "posterior": {
            "mean": post_mean.tolist(),
            "variance": np.diag(post_cov).tolist(),
        },
        "mes": {
            "candidate_index": int(mes.candidate_index),
            "acquisition_value": float(mes.acquisition_value),
            "outcome_probabilities": dict(mes.outcome_probabilities),
            "all_acquisition_values": list(mes.all_acquisition_values),
            "quadrature_evaluations": int(mes.quadrature_evaluations),
            "gibbs_fallback_count": int(mes.gibbs_fallback_count),
        },
    }
    # Validate strict finite JSON serialization (no NaN/Infinity).
    json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return payload
