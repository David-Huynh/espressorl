from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from espresso_rl.domain.hydraulic_control import HydraulicState
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.ports.hydraulic_replay import ResidualConductanceModel

F32 = np.float32
F64 = np.float64


@dataclass(frozen=True)
class HydraulicPhysicsConfig:
    """Nominal gray-box espresso hydraulic constants (machine-agnostic defaults)."""

    dt_s: float = 0.25
    substeps: int = 2
    base_log_conductance: float = -0.45
    grind_step_sensitivity: float = 0.035
    reference_dose_g: float = 18.0
    compliance_puck_ml_per_bar: float = 1.2
    compliance_init_ml_per_bar: float = 5.0
    compliance_vmin_ml: float = 6.0
    compliance_vfill_ml: float = 4.0
    pump_q0_ml_s: float = 11.5
    pump_slope_ml_s_per_bar: float = 0.55
    pressure_track_tau_s: float = 0.35
    flow_track_alpha: float = 0.75
    initial_bev_to_pump_ratio: float = 0.80
    log_conductance_min: float = -3.2
    log_conductance_max: float = 1.6
    obs_flow_noise_std_g_s: float = 0.38
    obs_pressure_noise_std_bar: float = 0.28
    # Per-tick cross-shot observation noise accounts for ~4 s within-shot
    # autocorrelation (~16 correlated 250 ms samples) plus puck-prep variance.
    obs_log_conductance_noise_std: float = 0.75

    def __post_init__(self) -> None:
        if self.dt_s <= 0 or self.substeps < 1:
            raise ValueError("dt_s and substeps must be positive")
        if self.compliance_puck_ml_per_bar <= 0 or self.compliance_init_ml_per_bar <= 0:
            raise ValueError("compliance values must be positive")
        if not 0.0 < self.flow_track_alpha <= 1.0:
            raise ValueError("flow_track_alpha must be in (0, 1]")


@dataclass(frozen=True)
class ResidualGPConfig:
    """Shared kernel and ESP32-S3 float32 RLS configuration for Nyström & ORF-RFF."""

    basis_size: int = 64
    scaffold_grid_v: int = 4
    scaffold_grid_p: int = 4
    signal_variance: float = 0.20
    lengthscales: tuple[float, float, float, float] = (0.60, 1.60, 0.90, 1.20)
    shot_forgetting_factor: float = 0.95
    nystrom_jitter: float = 1e-5
    pivoted_cholesky_min_diag: float = 1e-3
    random_seed: int = 17

    def __post_init__(self) -> None:
        if self.basis_size < 4:
            raise ValueError("basis_size must be at least 4")
        if self.signal_variance <= 0 or any(ls <= 0 for ls in self.lengthscales):
            raise ValueError("kernel hyperparameters must be positive")
        if not 0.5 <= self.shot_forgetting_factor <= 1.0:
            raise ValueError("shot_forgetting_factor must be in [0.5, 1.0]")


@dataclass(frozen=True)
class Matern32FilterConfig:
    """1D Matérn-3/2 State-Space GP hyperparameters for live in-shot tracking."""

    signal_std: float = 0.30
    lengthscale_s: float = 4.5
    measurement_std: float = 0.24

    def __post_init__(self) -> None:
        if self.signal_std <= 0 or self.lengthscale_s <= 0 or self.measurement_std <= 0:
            raise ValueError("Matérn-3/2 filter parameters must be positive")


def build_feature_vector(
    water_pumped_ml: float,
    pressure_bar: float,
    relative_grind_steps: float,
    dose_in_g: float,
) -> np.ndarray:
    """Standardized 4D float32 hydraulic feature vector."""
    return np.array(
        [
            F32(water_pumped_ml / 40.0),
            F32(pressure_bar / 9.0),
            F32(relative_grind_steps / 5.0),
            F32((dose_in_g - 18.0) / 3.0),
        ],
        dtype=F32,
    )


def build_feature_matrix(
    water_pumped_ml: np.ndarray,
    pressure_bar: np.ndarray,
    relative_grind_steps: float | np.ndarray,
    dose_in_g: float | np.ndarray,
) -> np.ndarray:
    v = np.asarray(water_pumped_ml, dtype=F32)
    p = np.asarray(pressure_bar, dtype=F32)
    g = np.broadcast_to(np.asarray(relative_grind_steps, dtype=F32), v.shape)
    d = np.broadcast_to(np.asarray(dose_in_g, dtype=F32), v.shape)
    return np.stack((v / F32(40.0), p / F32(9.0), g / F32(5.0), (d - F32(18.0)) / F32(3.0)), axis=-1).astype(F32)


def physics_prior_log_conductance(
    relative_grind_steps: float,
    dose_in_g: float,
    config: HydraulicPhysicsConfig,
) -> float:
    """Monotone Darcy-inspired prior log-conductance for shot #1 extrapolation."""
    dose_ratio = max(float(dose_in_g), 1.0) / config.reference_dose_g
    value = (
        config.base_log_conductance
        - config.grind_step_sensitivity * float(relative_grind_steps)
        - math.log(dose_ratio)
    )
    return float(np.clip(value, config.log_conductance_min, config.log_conductance_max))


def effective_compliance(water_pumped_ml: float, config: HydraulicPhysicsConfig) -> float:
    if water_pumped_ml <= config.compliance_vmin_ml:
        return config.compliance_init_ml_per_bar
    decay = math.exp(-(water_pumped_ml - config.compliance_vmin_ml) / config.compliance_vfill_ml)
    return config.compliance_puck_ml_per_bar + (
        config.compliance_init_ml_per_bar - config.compliance_puck_ml_per_bar
    ) * decay


def _rbf_kernel(
    x1: np.ndarray,
    x2: np.ndarray,
    lengthscales: np.ndarray,
    signal_variance: float,
    *,
    dtype: type[np.floating] = F32,
) -> np.ndarray:
    a = np.asarray(x1, dtype=dtype) / np.asarray(lengthscales, dtype=dtype)
    b = np.asarray(x2, dtype=dtype) / np.asarray(lengthscales, dtype=dtype)
    diff = a[:, None, :] - b[None, :, :]
    sq_dist = np.sum(diff * diff, axis=-1, dtype=dtype)
    return (dtype(signal_variance) * np.exp(dtype(-0.5) * sq_dist)).astype(dtype)


class _SquareRootBayesianLinearCore:
    """ESP32-S3-faithful float32 QR square-root Bayesian linear regression.

    Maintains upper-triangular R (M x M) and b (M,) in float32 such that:
        R^T R = I_M + sum_i (1 / sigma_n^2) phi_i phi_i^T
        mu_w = R^{-1} b
        phi^T Sigma_w phi = ||R^{-T} phi||_2^2 >= 0
    """

    def __init__(self, dim: int, forgetting_factor: float) -> None:
        self.dim = int(dim)
        self.forgetting = float(forgetting_factor)
        self.r_mat = np.eye(self.dim, dtype=F32)
        self.rhs = np.zeros(self.dim, dtype=F32)
        self.mu_w = np.zeros(self.dim, dtype=F32)

    def reset(self, dim: int | None = None) -> None:
        if dim is not None:
            self.dim = int(dim)
        self.r_mat = np.eye(self.dim, dtype=F32)
        self.rhs = np.zeros(self.dim, dtype=F32)
        self.mu_w = np.zeros(self.dim, dtype=F32)

    def update_batch(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        noise_var: float,
        *,
        apply_forgetting: bool = True,
    ) -> None:
        if len(targets) == 0 or self.dim == 0:
            return
        phi = np.asarray(features, dtype=F32)
        y = np.asarray(targets, dtype=F32).reshape(-1)
        inv_std = F32(1.0 / math.sqrt(max(float(noise_var), 1e-6)))
        scaled_phi = phi * inv_std
        scaled_y = y * inv_std

        if apply_forgetting and self.forgetting < 1.0:
            lam_sqrt = F32(math.sqrt(self.forgetting))
            prior_sqrt = F32(math.sqrt(max(1.0 - self.forgetting, 0.0)))
            aug_a = np.vstack(
                (
                    lam_sqrt * self.r_mat,
                    prior_sqrt * np.eye(self.dim, dtype=F32),
                    scaled_phi,
                )
            ).astype(F32)
            aug_b = np.concatenate(
                (
                    lam_sqrt * self.rhs,
                    np.zeros(self.dim, dtype=F32),
                    scaled_y,
                )
            ).astype(F32)
        else:
            aug_a = np.vstack((self.r_mat, scaled_phi)).astype(F32)
            aug_b = np.concatenate((self.rhs, scaled_y)).astype(F32)

        # Single float32 QR factorization mirrors Givens rotations on ESP32-S3.
        aug = np.column_stack((aug_a, aug_b)).astype(F32)
        _, r_full = np.linalg.qr(aug, mode="reduced")
        r_new = np.triu(r_full[: self.dim, : self.dim]).astype(F32)
        rhs_new = r_full[: self.dim, self.dim].astype(F32)

        # Enforce strictly positive diagonal in float32 for stable triangular solves.
        diag = np.diag(r_new)
        sign_flip = np.where(diag < F32(0.0), F32(-1.0), F32(1.0))
        r_new = (sign_flip[:, None] * r_new).astype(F32)
        rhs_new = (sign_flip * rhs_new).astype(F32)
        diag_idx = np.arange(self.dim)
        r_new[diag_idx, diag_idx] = np.maximum(r_new[diag_idx, diag_idx], F32(1e-3))

        if not (np.all(np.isfinite(r_new)) and np.all(np.isfinite(rhs_new))):
            return
        self.r_mat = r_new
        self.rhs = rhs_new
        mu = solve_triangular(self.r_mat, self.rhs, lower=False, check_finite=False).astype(F32)
        if np.all(np.isfinite(mu)):
            self.mu_w = mu

    def predict_from_features(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi = np.asarray(features, dtype=F32)
        if self.dim == 0:
            zeros = np.zeros(phi.shape[0], dtype=F32)
            return zeros, zeros
        mean = (phi @ self.mu_w).astype(F32)
        solved = solve_triangular(self.r_mat, phi.T, trans="T", lower=False, check_finite=False).astype(F32)
        var = np.sum(solved * solved, axis=0, dtype=F32)
        var = np.maximum(var, F32(0.0))
        return mean, var


class ZeroResidualModel:
    """Physics-only baseline (g_past == 0, variance == 0)."""

    def __init__(self) -> None:
        self._cholesky_fallbacks = 0

    @property
    def name(self) -> str:
        return "physics_only"

    @property
    def basis_size(self) -> int:
        return 0

    @property
    def cholesky_fallback_count(self) -> int:
        return self._cholesky_fallbacks

    def reset(self) -> None:
        pass

    def predict(self, z: np.ndarray) -> tuple[float, float]:
        return 0.0, 0.0

    def predict_batch(self, z_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = np.asarray(z_matrix).shape[0]
        return np.zeros(n, dtype=F32), np.zeros(n, dtype=F32)

    def update_from_shot(self, z_rows: np.ndarray, y_values: np.ndarray, noise_var: float) -> None:
        pass

    def refresh_from_history(self, z_rows: np.ndarray, y_values: np.ndarray, noise_var: float) -> None:
        pass


class FixedBasisVfeNystromGP:
    """Cross-shot Fixed-Basis VFE Nyström GP with scaffold + Pivoted Cholesky.

    Between shots: selects anchors via Pivoted Cholesky and computes L_MM^-1 in float64.
    During shots / online updates: runs strictly in float32 with VFE prior variance:
        sigma^2_VFE(z) = max(0, k(z, z) - ||psi(z)||^2) + ||R^{-T} psi(z)||^2
    """

    def __init__(self, config: ResidualGPConfig | None = None) -> None:
        self.config = config or ResidualGPConfig()
        self._lengthscales_f32 = np.asarray(self.config.lengthscales, dtype=F32)
        self._lengthscales_f64 = np.asarray(self.config.lengthscales, dtype=F64)
        self._cholesky_fallbacks = 0
        self._anchors = self._build_scaffold(grind_center=0.0, dose_center=18.0)
        self._l_mm_inv = np.eye(len(self._anchors), dtype=F32)
        self._core = _SquareRootBayesianLinearCore(len(self._anchors), self.config.shot_forgetting_factor)
        self._factor_anchors_float64()

    @property
    def name(self) -> str:
        return f"vfe_nystrom_m{self.config.basis_size}"

    @property
    def basis_size(self) -> int:
        return int(len(self._anchors))

    @property
    def cholesky_fallback_count(self) -> int:
        return self._cholesky_fallbacks

    def reset(self) -> None:
        self._cholesky_fallbacks = 0
        self._anchors = self._build_scaffold(grind_center=0.0, dose_center=18.0)
        self._factor_anchors_float64()
        self._core.reset(len(self._anchors))

    def _build_scaffold(self, *, grind_center: float, dose_center: float) -> np.ndarray:
        v_grid = np.linspace(6.0, 52.0, self.config.scaffold_grid_v, dtype=F32)
        p_grid = np.linspace(2.0, 9.5, self.config.scaffold_grid_p, dtype=F32)
        rows = [
            build_feature_vector(float(v), float(p), grind_center, dose_center)
            for v in v_grid
            for p in p_grid
        ]
        return np.asarray(rows, dtype=F32)

    def _factor_anchors_float64(self) -> None:
        m = len(self._anchors)
        k_mm = _rbf_kernel(
            self._anchors,
            self._anchors,
            self._lengthscales_f64,
            self.config.signal_variance,
            dtype=F64,
        )
        eye = np.eye(m, dtype=F64)
        jitter = self.config.nystrom_jitter
        l_mm = None
        for attempt in range(7):
            try:
                l_mm = np.linalg.cholesky(k_mm + eye * jitter)
                if attempt > 0:
                    self._cholesky_fallbacks += 1
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        if l_mm is None:
            self._cholesky_fallbacks += 1
            l_mm = np.eye(m, dtype=F64) * math.sqrt(self.config.signal_variance)
        l_inv = solve_triangular(l_mm, eye, lower=True, check_finite=False)
        self._l_mm_inv = l_inv.astype(F32)

    def _select_pivoted_anchors(self, z_rows: np.ndarray) -> np.ndarray:
        z_f32 = np.asarray(z_rows, dtype=F32)
        grind_med = float(np.median(z_f32[:, 2]) * 5.0)
        dose_med = float(np.median(z_f32[:, 3]) * 3.0 + 18.0)
        scaffold = self._build_scaffold(grind_center=grind_med, dose_center=dose_med)
        pool = np.vstack((scaffold, z_f32)).astype(F32)
        n_pool = len(pool)
        cap = min(self.config.basis_size, n_pool)

        # Start with scaffold points, then greedily add data points maximizing residual diag.
        selected: list[int] = list(range(min(len(scaffold), cap)))
        diag = np.full(n_pool, F32(self.config.signal_variance), dtype=F32)
        l_cols = np.zeros((n_pool, cap), dtype=F32)

        col_idx = 0
        # Incorporate scaffold points first (skip any nearly linearly dependent).
        clean_selected: list[int] = []
        for idx in selected:
            d_val = float(diag[idx])
            if d_val <= self.config.pivoted_cholesky_min_diag:
                continue
            k_col = _rbf_kernel(
                pool,
                pool[idx : idx + 1],
                self._lengthscales_f32,
                self.config.signal_variance,
                dtype=F32,
            )[:, 0]
            if col_idx > 0:
                k_col = (k_col - l_cols[:, :col_idx] @ l_cols[idx, :col_idx]).astype(F32)
            l_col = (k_col / F32(math.sqrt(d_val))).astype(F32)
            l_cols[:, col_idx] = l_col
            diag = np.maximum(diag - l_col * l_col, F32(0.0)).astype(F32)
            diag[idx] = F32(0.0)
            clean_selected.append(idx)
            col_idx += 1

        while col_idx < cap:
            best = int(np.argmax(diag))
            d_val = float(diag[best])
            if d_val < self.config.pivoted_cholesky_min_diag:
                break
            k_col = _rbf_kernel(
                pool,
                pool[best : best + 1],
                self._lengthscales_f32,
                self.config.signal_variance,
                dtype=F32,
            )[:, 0]
            if col_idx > 0:
                k_col = (k_col - l_cols[:, :col_idx] @ l_cols[best, :col_idx]).astype(F32)
            l_col = (k_col / F32(math.sqrt(d_val))).astype(F32)
            l_cols[:, col_idx] = l_col
            diag = np.maximum(diag - l_col * l_col, F32(0.0)).astype(F32)
            diag[best] = F32(0.0)
            clean_selected.append(best)
            col_idx += 1

        return pool[clean_selected].astype(F32)

    def _features(self, z_matrix: np.ndarray) -> np.ndarray:
        k_zm = _rbf_kernel(
            z_matrix,
            self._anchors,
            self._lengthscales_f32,
            self.config.signal_variance,
            dtype=F32,
        )
        # psi(z) = L_MM^{-1} k(Z, z) -> row-wise k_zm @ L_MM^{-T}
        return (k_zm @ self._l_mm_inv.T).astype(F32)

    def predict(self, z: np.ndarray) -> tuple[float, float]:
        means, variances = self.predict_batch(np.asarray(z, dtype=F32).reshape(1, -1))
        return float(means[0]), float(variances[0])

    def predict_batch(self, z_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        psi = self._features(np.asarray(z_matrix, dtype=F32))
        mean, post_var = self._core.predict_from_features(psi)
        # Exact VFE/DTC prior variance restoration outside visited anchors:
        psi_norm_sq = np.sum(psi * psi, axis=-1, dtype=F32)
        prior_residual = np.maximum(F32(self.config.signal_variance) - psi_norm_sq, F32(0.0))
        total_var = (prior_residual + post_var).astype(F32)
        return mean, total_var

    def max_novelty(self, z_rows: np.ndarray) -> float:
        if len(z_rows) == 0:
            return 0.0
        psi = self._features(np.asarray(z_rows, dtype=F32))
        psi_norm_sq = np.sum(psi * psi, axis=-1, dtype=F32)
        residual = np.maximum(F32(self.config.signal_variance) - psi_norm_sq, F32(0.0))
        return float(np.max(residual))

    def update_from_shot(self, z_rows: np.ndarray, y_values: np.ndarray, noise_var: float) -> None:
        if len(y_values) == 0:
            return
        psi = self._features(np.asarray(z_rows, dtype=F32))
        self._core.update_batch(psi, y_values, noise_var, apply_forgetting=True)

    def refresh_from_history(
        self,
        z_rows: np.ndarray,
        y_values: np.ndarray,
        noise_var: float,
    ) -> None:
        if len(y_values) == 0:
            self.reset()
            return
        self._anchors = self._select_pivoted_anchors(z_rows)
        self._factor_anchors_float64()
        self._core.reset(len(self._anchors))
        psi = self._features(np.asarray(z_rows, dtype=F32))
        self._core.update_batch(psi, y_values, noise_var, apply_forgetting=False)


class OrthogonalRffGP:
    """Cross-shot Orthogonal Random Fourier Features (ORF) GP in float32."""

    def __init__(self, config: ResidualGPConfig | None = None, *, input_dim: int = 4) -> None:
        self.config = config or ResidualGPConfig()
        self.input_dim = int(input_dim)
        self._cholesky_fallbacks = 0
        self._omega, self._phase = self._build_orthogonal_features()
        self._scale = F32(math.sqrt(2.0 * self.config.signal_variance / self.config.basis_size))
        self._core = _SquareRootBayesianLinearCore(self.config.basis_size, self.config.shot_forgetting_factor)

    @property
    def name(self) -> str:
        return f"orf_rff_m{self.config.basis_size}"

    @property
    def basis_size(self) -> int:
        return int(self.config.basis_size)

    @property
    def cholesky_fallback_count(self) -> int:
        return self._cholesky_fallbacks

    def reset(self) -> None:
        self._core.reset(self.config.basis_size)

    def _build_orthogonal_features(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.config.random_seed)
        m = self.config.basis_size
        d = self.input_dim
        blocks: list[np.ndarray] = []
        lengthscales = np.asarray(self.config.lengthscales, dtype=F64)
        while sum(len(b) for b in blocks) < m:
            g = rng.standard_normal((d, d))
            q, r = np.linalg.qr(g)
            # Ensure Haar-uniform sign convention + chi-distributed norms (Yu et al. 2016)
            signs = np.sign(np.diag(r))
            signs[signs == 0] = 1.0
            q = q * signs
            radii = np.sqrt(rng.chisquare(df=d, size=d))
            blocks.append((radii[:, None] * q) / lengthscales[None, :])
        omega = np.vstack(blocks)[:m, :].astype(F32)
        phase = rng.uniform(0.0, 2.0 * math.pi, size=m).astype(F32)
        return omega, phase

    def _features(self, z_matrix: np.ndarray) -> np.ndarray:
        z = np.asarray(z_matrix, dtype=F32)
        return (self._scale * np.cos(z @ self._omega.T + self._phase[None, :])).astype(F32)

    def predict(self, z: np.ndarray) -> tuple[float, float]:
        means, variances = self.predict_batch(np.asarray(z, dtype=F32).reshape(1, -1))
        return float(means[0]), float(variances[0])

    def predict_batch(self, z_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi = self._features(np.asarray(z_matrix, dtype=F32))
        return self._core.predict_from_features(phi)

    def update_from_shot(self, z_rows: np.ndarray, y_values: np.ndarray, noise_var: float) -> None:
        if len(y_values) == 0:
            return
        phi = self._features(np.asarray(z_rows, dtype=F32))
        self._core.update_batch(phi, y_values, noise_var, apply_forgetting=True)

    def refresh_from_history(self, z_rows: np.ndarray, y_values: np.ndarray, noise_var: float) -> None:
        self.reset()
        if len(y_values) == 0:
            return
        phi = self._features(np.asarray(z_rows, dtype=F32))
        self._core.update_batch(phi, y_values, noise_var, apply_forgetting=False)


class Matern32StateSpaceFilter:
    """Exact 2-state Matérn-3/2 GP Kalman filter in float32 (Joseph form)."""

    def __init__(self, config: Matern32FilterConfig | None = None) -> None:
        self.config = config or Matern32FilterConfig()
        self._lam = math.sqrt(3.0) / self.config.lengthscale_s
        self._p_inf = np.array(
            [
                [self.config.signal_std**2, 0.0],
                [0.0, (self._lam * self.config.signal_std) ** 2],
            ],
            dtype=F32,
        )
        self.mean = np.zeros(2, dtype=F32)
        self.cov = self._p_inf.copy()

    def reset(self) -> None:
        self.mean = np.zeros(2, dtype=F32)
        self.cov = self._p_inf.copy()

    def transition_matrices(self, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
        dt = float(dt_s)
        lam = self._lam
        decay = math.exp(-lam * dt)
        a_mat = (
            F32(decay)
            * np.array(
                [
                    [1.0 + lam * dt, dt],
                    [-(lam * lam) * dt, 1.0 - lam * dt],
                ],
                dtype=F32,
            )
        ).astype(F32)
        q_mat = (self._p_inf - a_mat @ self._p_inf @ a_mat.T).astype(F32)
        q_mat = (F32(0.5) * (q_mat + q_mat.T)).astype(F32)
        q_mat[0, 0] = max(q_mat[0, 0], F32(1e-7))
        q_mat[1, 1] = max(q_mat[1, 1], F32(1e-7))
        return a_mat, q_mat

    def predict(self, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
        a_mat, q_mat = self.transition_matrices(dt_s)
        self.mean = (a_mat @ self.mean).astype(F32)
        cov = (a_mat @ self.cov @ a_mat.T + q_mat).astype(F32)
        self.cov = self._stabilize_cov(cov)
        return self.mean.copy(), self.cov.copy()

    def update(self, observation: float, *, measurement_var: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        y = float(observation)
        if not math.isfinite(y):
            return self.mean.copy(), self.cov.copy()
        r_var = F32(self.config.measurement_std**2 if measurement_var is None else max(float(measurement_var), 1e-6))
        s_var = F32(self.cov[0, 0] + r_var)
        if s_var <= F32(1e-9):
            return self.mean.copy(), self.cov.copy()
        k_gain = np.array([self.cov[0, 0] / s_var, self.cov[1, 0] / s_var], dtype=F32)
        innov = F32(y) - self.mean[0]
        self.mean = (self.mean + k_gain * innov).astype(F32)
        # Joseph stabilized covariance update preserves PSD in float32.
        i_kh = np.array([[F32(1.0) - k_gain[0], F32(0.0)], [-k_gain[1], F32(1.0)]], dtype=F32)
        cov = (i_kh @ self.cov @ i_kh.T + np.outer(k_gain, k_gain) * r_var).astype(F32)
        self.cov = self._stabilize_cov(cov)
        return self.mean.copy(), self.cov.copy()

    def forecast(
        self,
        mean: np.ndarray,
        cov: np.ndarray,
        *,
        horizon_steps: int,
        dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        a_mat, q_mat = self.transition_matrices(dt_s)
        m = np.asarray(mean, dtype=F32).copy()
        p = np.asarray(cov, dtype=F32).copy()
        offsets = np.zeros(horizon_steps, dtype=F32)
        variances = np.zeros(horizon_steps, dtype=F32)
        for step in range(horizon_steps):
            m = (a_mat @ m).astype(F32)
            p = self._stabilize_cov((a_mat @ p @ a_mat.T + q_mat).astype(F32))
            offsets[step] = m[0]
            variances[step] = max(p[0, 0], F32(0.0))
        return offsets, variances

    @staticmethod
    def _stabilize_cov(cov: np.ndarray) -> np.ndarray:
        sym = (F32(0.5) * (cov + cov.T)).astype(F32)
        sym[0, 0] = max(sym[0, 0], F32(1e-7))
        sym[1, 1] = max(sym[1, 1], F32(1e-7))
        max_off = F32(math.sqrt(float(sym[0, 0] * sym[1, 1]))) * F32(0.999)
        sym[0, 1] = np.clip(sym[0, 1], -max_off, max_off)
        sym[1, 0] = sym[0, 1]
        return sym


@dataclass(frozen=True)
class RolloutPrediction:
    pressure_bar: np.ndarray
    pressure_std_bar: np.ndarray
    beverage_flow_g_s: np.ndarray
    beverage_flow_std_g_s: np.ndarray
    weight_g: np.ndarray
    weight_std_g: np.ndarray
    log_conductance: np.ndarray
    log_conductance_std: np.ndarray


class CombinedHydraulicPredictor:
    """Unified gray-box predictor combining f_phys + g_past + delta_live in float32."""

    def __init__(
        self,
        residual_model: ResidualConductanceModel,
        *,
        physics_config: HydraulicPhysicsConfig | None = None,
        live_filter_config: Matern32FilterConfig | None = None,
        enable_live_filter: bool = True,
    ) -> None:
        self.residual_model = residual_model
        self.physics = physics_config or HydraulicPhysicsConfig()
        self.live_filter = Matern32StateSpaceFilter(live_filter_config)
        self.enable_live_filter = bool(enable_live_filter)
        self.bev_to_pump_ratio = float(self.physics.initial_bev_to_pump_ratio)
        self._non_finite_count = 0

    @property
    def non_finite_count(self) -> int:
        return self._non_finite_count

    def reset_shot(self) -> None:
        self.live_filter.reset()

    def update_bev_to_pump_ratio(self, pump_flow_ml_s: np.ndarray, beverage_flow_g_s: np.ndarray, active_mask: np.ndarray) -> None:
        mask = np.asarray(active_mask, dtype=bool) & (pump_flow_ml_s > 0.35) & (beverage_flow_g_s > 0.15)
        if np.sum(mask) < 4:
            return
        shot_ratio = float(np.median(beverage_flow_g_s[mask] / pump_flow_ml_s[mask]))
        if math.isfinite(shot_ratio):
            shot_ratio = float(np.clip(shot_ratio, 0.50, 1.20))
            self.bev_to_pump_ratio = 0.65 * self.bev_to_pump_ratio + 0.35 * shot_ratio

    def observe_tick(
        self,
        *,
        pressure_bar: float,
        beverage_flow_g_s: float,
        water_pumped_ml: float,
        relative_grind_steps: float,
        dose_in_g: float,
        active_for_estimation: bool,
    ) -> tuple[float, float]:
        """Advance live State-Space GP by dt and fuse observed conductance residual."""
        if not self.enable_live_filter:
            return 0.0, 0.0
        self.live_filter.predict(self.physics.dt_s)
        if active_for_estimation and pressure_bar >= 1.2 and beverage_flow_g_s >= 0.15:
            obs_ell = math.log(max(beverage_flow_g_s, 0.05) / math.sqrt(max(pressure_bar, 0.1)))
            m_phys = physics_prior_log_conductance(relative_grind_steps, dose_in_g, self.physics)
            z = build_feature_vector(water_pumped_ml, pressure_bar, relative_grind_steps, dose_in_g)
            g_mean, g_var = self.residual_model.predict(z)
            residual = obs_ell - m_phys - g_mean
            # Account for cross-shot GP uncertainty when updating live deviation.
            meas_var = self.live_filter.config.measurement_std**2 + 0.25 * max(g_var, 0.0)
            self.live_filter.update(residual, measurement_var=meas_var)
        return float(self.live_filter.mean[0]), float(self.live_filter.cov[0, 0])

    def _rollout_single_path(
        self,
        state: HydraulicState,
        modes: np.ndarray,
        pressure_targets: np.ndarray,
        flow_targets: np.ndarray,
        *,
        relative_grind_steps: float,
        dose_in_g: float,
        live_offsets: np.ndarray,
        conductance_sigma_shift: float = 0.0,
        live_stds: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h = len(modes)
        p_out = np.zeros(h, dtype=F32)
        q_out = np.zeros(h, dtype=F32)
        w_out = np.zeros(h, dtype=F32)
        ell_out = np.zeros(h, dtype=F32)
        ell_std_out = np.zeros(h, dtype=F32)

        p = F32(max(state.pressure_bar, 0.05))
        q_in = F32(max(state.pump_flow_ml_s, 0.0))
        v_in = F32(max(state.water_pumped_ml, 0.0))
        w = F32(max(state.weight_g, 0.0))

        m_phys = F32(physics_prior_log_conductance(relative_grind_steps, dose_in_g, self.physics))
        dt_sub = F32(self.physics.dt_s / self.physics.substeps)
        eta = F32(self.bev_to_pump_ratio)
        alpha_q = F32(self.physics.flow_track_alpha)
        tau_p = F32(self.physics.pressure_track_tau_s)

        for step in range(h):
            mode = int(modes[step])
            p_tgt = F32(pressure_targets[step])
            q_tgt = F32(flow_targets[step])

            z = build_feature_vector(float(v_in), float(p), relative_grind_steps, dose_in_g)
            g_mean, g_var = self.residual_model.predict(z)
            live_var = F32(0.0) if live_stds is None else F32(live_stds[step] ** 2)
            ell_std = F32(math.sqrt(max(float(g_var) + float(live_var), 0.0)))
            ell = m_phys + F32(g_mean) + F32(live_offsets[step]) + F32(conductance_sigma_shift) * ell_std
            ell = F32(np.clip(ell, F32(self.physics.log_conductance_min), F32(self.physics.log_conductance_max)))
            k_bev = F32(math.exp(float(ell)))

            q_bev_step = F32(0.0)
            for _ in range(self.physics.substeps):
                c_eff = F32(effective_compliance(float(v_in), self.physics))
                q_bev = k_bev * F32(math.sqrt(max(float(p), 0.05)))
                q_puck_eq = q_bev / eta
                q_max = F32(max(0.5, self.physics.pump_q0_ml_s - self.physics.pump_slope_ml_s_per_bar * float(p)))

                if mode == PUMP_TARGET_MODE_FLOW:
                    q_in = q_in + (alpha_q / F32(self.physics.substeps)) * (q_tgt - q_in)
                    q_in = F32(np.clip(q_in, F32(0.0), q_max))
                elif mode == PUMP_TARGET_MODE_PRESSURE:
                    q_req = q_puck_eq + c_eff * (p_tgt - p) / tau_p
                    q_in = F32(np.clip(q_req, F32(0.0), q_max))
                else:
                    q_in = F32(np.clip(q_in, F32(0.0), q_max))

                dp = ((q_in - q_puck_eq) / c_eff) * dt_sub
                p = F32(np.clip(p + dp, F32(0.05), F32(15.0)))
                v_in = F32(max(float(v_in + q_in * dt_sub), 0.0))
                q_bev_post = k_bev * F32(math.sqrt(max(float(p), 0.05)))
                w = F32(max(float(w + q_bev_post * dt_sub), 0.0))
                q_bev_step = q_bev_post

            p_out[step] = p
            q_out[step] = q_bev_step
            w_out[step] = w
            ell_out[step] = ell
            ell_std_out[step] = ell_std

        return p_out, q_out, w_out, ell_out, ell_std_out

    def rollout(
        self,
        state: HydraulicState,
        modes: np.ndarray,
        pressure_targets: np.ndarray,
        flow_targets: np.ndarray,
        *,
        relative_grind_steps: float,
        dose_in_g: float,
        propagate_uncertainty: bool = True,
    ) -> RolloutPrediction:
        """Roll out H steps forward in float32 using 3-point nonlinear sigma paths."""
        h = len(modes)
        if self.enable_live_filter:
            mean_init = np.array([state.live_offset, state.live_rate], dtype=F32)
            cov_init = np.array(
                [[state.live_cov_00, state.live_cov_01], [state.live_cov_01, state.live_cov_11]],
                dtype=F32,
            )
            live_offsets, live_vars = self.live_filter.forecast(
                mean_init, cov_init, horizon_steps=h, dt_s=self.physics.dt_s
            )
            live_stds = np.sqrt(np.maximum(live_vars, F32(0.0))).astype(F32)
        else:
            live_offsets = np.zeros(h, dtype=F32)
            live_stds = np.zeros(h, dtype=F32)

        p_mid, q_mid, w_mid, ell_mid, ell_std = self._rollout_single_path(
            state,
            modes,
            pressure_targets,
            flow_targets,
            relative_grind_steps=relative_grind_steps,
            dose_in_g=dose_in_g,
            live_offsets=live_offsets,
            conductance_sigma_shift=0.0,
            live_stds=live_stds,
        )

        if propagate_uncertainty:
            p_hi, q_hi, w_hi, _, _ = self._rollout_single_path(
                state,
                modes,
                pressure_targets,
                flow_targets,
                relative_grind_steps=relative_grind_steps,
                dose_in_g=dose_in_g,
                live_offsets=live_offsets,
                conductance_sigma_shift=1.0,
                live_stds=live_stds,
            )
            p_lo, q_lo, w_lo, _, _ = self._rollout_single_path(
                state,
                modes,
                pressure_targets,
                flow_targets,
                relative_grind_steps=relative_grind_steps,
                dose_in_g=dose_in_g,
                live_offsets=live_offsets,
                conductance_sigma_shift=-1.0,
                live_stds=live_stds,
            )
            p_epist = F32(0.5) * np.abs(p_hi - p_lo)
            q_epist = F32(0.5) * np.abs(q_hi - q_lo)
            w_epist = F32(0.5) * np.abs(w_hi - w_lo)
            steps = np.arange(1, h + 1, dtype=F32)
            p_std = np.sqrt(p_epist * p_epist + F32(self.physics.obs_pressure_noise_std_bar**2)).astype(F32)
            q_std = np.sqrt(q_epist * q_epist + F32(self.physics.obs_flow_noise_std_g_s**2)).astype(F32)
            w_obs_var = steps * F32((self.physics.obs_flow_noise_std_g_s * self.physics.dt_s) ** 2)
            w_std = np.sqrt(w_epist * w_epist + w_obs_var).astype(F32)
        else:
            p_std = np.full(h, F32(self.physics.obs_pressure_noise_std_bar), dtype=F32)
            q_std = np.full(h, F32(self.physics.obs_flow_noise_std_g_s), dtype=F32)
            w_std = np.zeros(h, dtype=F32)

        for arr in (p_mid, p_std, q_mid, q_std, w_mid, w_std, ell_mid, ell_std):
            if not np.all(np.isfinite(arr)):
                self._non_finite_count += 1

        return RolloutPrediction(
            pressure_bar=p_mid,
            pressure_std_bar=p_std,
            beverage_flow_g_s=q_mid,
            beverage_flow_std_g_s=q_std,
            weight_g=w_mid,
            weight_std_g=w_std,
            log_conductance=ell_mid,
            log_conductance_std=ell_std,
        )
