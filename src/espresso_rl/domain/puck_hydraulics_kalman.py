"""Pure domain Time-Aware Robust Kalman Hydraulics Estimator.

Separates four physical sources of variation in espresso puck permeability `log(G_0)`:
  1. Grinder dial geometry (`beta_g`, strictly monotonic in the coarser direction; persists across bags).
  2. Dose bed-depth resistance (`beta_d >= 0`, more dose -> lower permeability).
  3. Bean aging / environmental drift (`theta_0(t)` evolving as a zero-mean random walk whose variance
     scales with elapsed wall-clock time `dt_days` — making ZERO assumptions about roast date,
     freezing, humidity, or whether a bag is newly opened).
  4. Single-shot puck-prep / channeling noise (`eps_prep`), handled via Huber / IRLS innovation
     downweighting so a single channeling disaster does not swing grind or corrupt `beta_g`, while
     two consecutive shifted shots cleanly re-anchor `theta_0`.

Zero external framework or infrastructure dependencies (deterministic NumPy/math only).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.domain.hydraulic_world_model import (
    WORLD_MODEL_PUCK_LOG_G0_DEFAULT,
    WORLD_MODEL_PUCK_LOG_G0_RANGE,
    WORLD_MODEL_PUMP_TO_BEV_LOG_OFFSET,
)
from espresso_rl.domain.models import GrinderStepDirection

DEFAULT_KALMAN_SLOPE_PER_UM = 0.014
DEFAULT_KALMAN_BETA_G_MEAN = 0.08
DEFAULT_KALMAN_BETA_G_STD = 0.08
DEFAULT_KALMAN_BETA_G_MIN = 0.003
DEFAULT_KALMAN_BETA_G_MAX = 4.00
DEFAULT_KALMAN_BETA_D_MEAN = 0.075
DEFAULT_KALMAN_BETA_D_STD = 0.035
DEFAULT_KALMAN_BETA_D_MIN = 0.005
DEFAULT_KALMAN_BETA_D_MAX = 0.25
DEFAULT_KALMAN_THETA0_MEAN = WORLD_MODEL_PUCK_LOG_G0_DEFAULT
DEFAULT_KALMAN_THETA0_STD = 0.90
DEFAULT_KALMAN_OBS_NOISE_STD = 0.14
DEFAULT_KALMAN_DRIFT_VAR_PER_DAY = 0.0064  # ~0.08 logG std per 1 day (~0.21 std per week)
DEFAULT_KALMAN_MAX_DT_DAYS = 60.0
DEFAULT_KALMAN_HUBER_Z = 2.25


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def compute_darcy_forchheimer_log_g0(
    *,
    pressure_bar: Sequence[float] | np.ndarray,
    beverage_flow_g_s: Sequence[float] | np.ndarray,
    weight_g: Sequence[float] | np.ndarray | None = None,
    pump_flow_ml_s: Sequence[float] | np.ndarray | None = None,
    water_pumped_ml: Sequence[float] | np.ndarray | None = None,
    valve_open: Sequence[bool] | Sequence[int] | np.ndarray | None = None,
) -> tuple[float, bool]:
    """Compute canonical Darcy-Forchheimer `log(G_0)` matching `hydraulic_world_model.py`.

    Uses `phi(P) = P / sqrt(P + 1.0)` so `G = Q / phi(P)`:
      - Primary: active scale telemetry (`P >= 0.20`, `Q_bev >= 0.15`, `W >= 1.0`).
      - Fallback: saturated pump telemetry (`wp >= 20`, `P >= 0.30`, `Q_pump >= 0.15`), shifted
        by `-WORLD_MODEL_PUMP_TO_BEV_LOG_OFFSET`.
      - Returns `(WORLD_MODEL_PUCK_LOG_G0_DEFAULT, False)` if telemetry is insufficient/invalid.
    """
    p = np.asarray(pressure_bar, dtype=np.float64).reshape(-1)
    qb = np.asarray(beverage_flow_g_s, dtype=np.float64).reshape(-1)
    if p.size == 0 or p.size != qb.size:
        return float(WORLD_MODEL_PUCK_LOG_G0_DEFAULT), False
    valid_pq = np.isfinite(p) & np.isfinite(qb)
    if valve_open is not None:
        v = np.asarray(valve_open, dtype=np.float64).reshape(-1)
        if v.size != p.size:
            return float(WORLD_MODEL_PUCK_LOG_G0_DEFAULT), False
        valve = v > 0.5
    else:
        valve = np.ones_like(p, dtype=bool)

    phi = np.where(valid_pq & (p > 0.0), p / np.sqrt(np.maximum(p, 0.0) + 1.0), 0.0)
    lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE

    if weight_g is not None:
        w = np.asarray(weight_g, dtype=np.float64).reshape(-1)
        if w.size != p.size:
            return float(WORLD_MODEL_PUCK_LOG_G0_DEFAULT), False
        w_ok = np.isfinite(w) & (w >= 1.0)
    else:
        w_ok = np.ones_like(p, dtype=bool)

    m_scale = valid_pq & valve & w_ok & (p >= 0.20) & (qb >= 0.15) & (phi > 1e-6)
    if int(np.sum(m_scale)) >= 2:
        g_med = float(np.median(qb[m_scale] / phi[m_scale]))
        if math.isfinite(g_med) and g_med > 1e-6:
            return float(np.clip(math.log(g_med), lo_g, hi_g)), True

    if pump_flow_ml_s is not None:
        qp = np.asarray(pump_flow_ml_s, dtype=np.float64).reshape(-1)
        if qp.size == p.size:
            qp_ok = np.isfinite(qp) & (qp >= 0.15)
            if water_pumped_ml is not None:
                wp = np.asarray(water_pumped_ml, dtype=np.float64).reshape(-1)
                wp_ok = (wp.size == p.size) and (np.isfinite(wp) & (wp >= 20.0))
            else:
                wp_ok = np.ones_like(p, dtype=bool)
            m_pump = valid_pq & valve & qp_ok & wp_ok & (p >= 0.30) & (phi > 1e-6)
            if int(np.sum(m_pump)) >= 2:
                g_med = float(np.median(qp[m_pump] / phi[m_pump]))
                if math.isfinite(g_med) and g_med > 1e-6:
                    log_g = math.log(g_med) - WORLD_MODEL_PUMP_TO_BEV_LOG_OFFSET
                    return float(np.clip(log_g, lo_g, hi_g)), True

    return float(WORLD_MODEL_PUCK_LOG_G0_DEFAULT), False


def coarseness_from_grind_step(
    grind_step: float,
    step_direction: GrinderStepDirection,
) -> float:
    """Convert raw grinder step into signed coarseness (positive = coarser = higher permeability)."""
    g = _require_finite(grind_step, "grind_step")
    return g if step_direction == GrinderStepDirection.HIGHER_IS_COARSER else -g


def grind_step_from_coarseness(
    coarseness: float,
    step_direction: GrinderStepDirection,
) -> float:
    c = _require_finite(coarseness, "coarseness")
    return c if step_direction == GrinderStepDirection.HIGHER_IS_COARSER else -c


@dataclass(frozen=True)
class GrinderHydraulicsPrior:
    """Persistent per-grinder physical slope prior (carries over cleanly when starting a new bag)."""

    beta_g_mean: float = DEFAULT_KALMAN_BETA_G_MEAN
    beta_g_std: float = DEFAULT_KALMAN_BETA_G_STD
    beta_d_mean: float = DEFAULT_KALMAN_BETA_D_MEAN
    beta_d_std: float = DEFAULT_KALMAN_BETA_D_STD
    beta_g_min: float = DEFAULT_KALMAN_BETA_G_MIN
    beta_g_max: float = DEFAULT_KALMAN_BETA_G_MAX
    beta_d_min: float = DEFAULT_KALMAN_BETA_D_MIN
    beta_d_max: float = DEFAULT_KALMAN_BETA_D_MAX

    def __post_init__(self) -> None:
        bg_min = _require_finite(self.beta_g_min, "beta_g_min")
        bg_max = _require_finite(self.beta_g_max, "beta_g_max")
        bd_min = _require_finite(self.beta_d_min, "beta_d_min")
        bd_max = _require_finite(self.beta_d_max, "beta_d_max")
        if bg_min <= 0.0 or bg_max <= bg_min:
            raise ValueError("invalid beta_g bounds")
        if bd_min < 0.0 or bd_max <= bd_min:
            raise ValueError("invalid beta_d bounds")
        bg_m = float(np.clip(_require_finite(self.beta_g_mean, "beta_g_mean"), bg_min, bg_max))
        bg_s = max(1e-3, _require_finite(self.beta_g_std, "beta_g_std"))
        bd_m = float(np.clip(_require_finite(self.beta_d_mean, "beta_d_mean"), bd_min, bd_max))
        bd_s = max(1e-3, _require_finite(self.beta_d_std, "beta_d_std"))
        object.__setattr__(self, "beta_g_mean", bg_m)
        object.__setattr__(self, "beta_g_std", bg_s)
        object.__setattr__(self, "beta_d_mean", bd_m)
        object.__setattr__(self, "beta_d_std", bd_s)

    @classmethod
    def from_microns_per_step(cls, microns_per_step: float | None) -> "GrinderHydraulicsPrior":
        if microns_per_step is None:
            return cls()
        try:
            mps = float(microns_per_step)
        except (TypeError, ValueError):
            return cls()
        if not math.isfinite(mps) or mps <= 0.0:
            return cls()
        mean = float(np.clip(DEFAULT_KALMAN_SLOPE_PER_UM * mps, DEFAULT_KALMAN_BETA_G_MIN, DEFAULT_KALMAN_BETA_G_MAX))
        std = float(np.clip(max(0.04, 0.50 * mean), 0.02, 1.0))
        return cls(beta_g_mean=mean, beta_g_std=std)


@dataclass(frozen=True)
class HydraulicsObservation:
    """Single canonical shot permeability observation for the Kalman hydraulics filter."""

    grind_step: float
    dose_g: float
    observed_log_g0: float
    timestamp_s: float
    obs_noise_std: float | None = None

    def __post_init__(self) -> None:
        g = _require_finite(self.grind_step, "grind_step")
        d = _require_finite(self.dose_g, "dose_g")
        lg = _require_finite(self.observed_log_g0, "observed_log_g0")
        ts = _require_finite(self.timestamp_s, "timestamp_s")
        if d <= 0.0 or d > 40.0:
            raise ValueError("dose_g must be in (0, 40]")
        lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
        if lg < lo_g - 0.5 or lg > hi_g + 0.5:
            raise ValueError(f"observed_log_g0 out of physical bounds: {lg}")
        if self.obs_noise_std is not None:
            s = _require_finite(self.obs_noise_std, "obs_noise_std")
            if s <= 0.0:
                raise ValueError("obs_noise_std must be positive")
        object.__setattr__(self, "grind_step", g)
        object.__setattr__(self, "dose_g", d)
        object.__setattr__(self, "observed_log_g0", lg)
        object.__setattr__(self, "timestamp_s", ts)


@dataclass(frozen=True)
class HydraulicsUpdateDiagnostics:
    """Diagnostics returned for each Kalman observation update."""

    predicted_log_g0: float
    observed_log_g0: float
    innovation: float
    innovation_std: float
    z_score: float
    huber_weight: float
    is_prep_outlier: bool
    dt_days: float
    posterior_theta0: float
    posterior_beta_g: float
    posterior_beta_d: float


@dataclass(frozen=True)
class HydraulicsPrediction:
    """Predictive distribution `log(G_0) ~ N(mean, std^2)` at a candidate `(grind_step, dose_g)`."""

    mean_log_g0: float
    epistemic_std: float
    total_std: float


@dataclass(frozen=True)
class KalmanHydraulicsConfig:
    """Hyperparameters for the Time-Aware Robust Kalman Hydraulics Filter."""

    obs_noise_std: float = DEFAULT_KALMAN_OBS_NOISE_STD
    drift_var_per_day: float = DEFAULT_KALMAN_DRIFT_VAR_PER_DAY
    max_dt_days: float = DEFAULT_KALMAN_MAX_DT_DAYS
    huber_z_threshold: float = DEFAULT_KALMAN_HUBER_Z
    consecutive_shift_confirm_z: float = 2.0
    theta0_prior_mean: float = DEFAULT_KALMAN_THETA0_MEAN
    theta0_prior_std: float = DEFAULT_KALMAN_THETA0_STD
    reference_dose_g: float = 18.0

    def __post_init__(self) -> None:
        if _require_finite(self.obs_noise_std, "obs_noise_std") <= 0.0:
            raise ValueError("obs_noise_std must be positive")
        if _require_finite(self.drift_var_per_day, "drift_var_per_day") < 0.0:
            raise ValueError("drift_var_per_day must be non-negative")
        if _require_finite(self.max_dt_days, "max_dt_days") <= 0.0:
            raise ValueError("max_dt_days must be positive")
        if _require_finite(self.huber_z_threshold, "huber_z_threshold") <= 0.5:
            raise ValueError("huber_z_threshold must be > 0.5")
        if _require_finite(self.theta0_prior_std, "theta0_prior_std") <= 0.05:
            raise ValueError("theta0_prior_std must be > 0.05")
        if _require_finite(self.reference_dose_g, "reference_dose_g") <= 0.0:
            raise ValueError("reference_dose_g must be positive")


class PuckHydraulicsKalmanFilter:
    """3-state Time-Aware Robust Kalman Filter for `log(G_0) = theta_0(t) + beta_g * c - beta_d * d_rel`.

    State vector: `x = [theta_0, beta_g, beta_d]`, covariance `P` (3x3 SPD).
    - `c = coarseness(grind_step) - c_ref` (anchored at first shot or provided reference).
    - `d_rel = dose_g - reference_dose_g`.
    - Random walk only on `theta_0`: `P[0, 0] += drift_var_per_day * dt_days`.
    - Huber weighting downweights single-shot channeling/prep outliers; two consecutive same-sign
      large innovations automatically confirm a genuine regime shift (e.g. new bean / bumped dial)
      and widen `P[0, 0]` to re-anchor `theta_0` without corrupting `beta_g`.
    """

    def __init__(
        self,
        *,
        step_direction: GrinderStepDirection = GrinderStepDirection.HIGHER_IS_COARSER,
        grinder_prior: GrinderHydraulicsPrior | None = None,
        config: KalmanHydraulicsConfig | None = None,
        reference_grind_step: float | None = None,
    ) -> None:
        self.step_direction = step_direction
        self.grinder_prior = grinder_prior or GrinderHydraulicsPrior()
        self.config = config or KalmanHydraulicsConfig()
        self._ref_coarseness: float | None = (
            coarseness_from_grind_step(reference_grind_step, step_direction)
            if reference_grind_step is not None
            else None
        )
        self._x = np.array(
            [
                self.config.theta0_prior_mean,
                self.grinder_prior.beta_g_mean,
                self.grinder_prior.beta_d_mean,
            ],
            dtype=np.float64,
        )
        self._P = np.diag(
            [
                self.config.theta0_prior_std ** 2,
                self.grinder_prior.beta_g_std ** 2,
                self.grinder_prior.beta_d_std ** 2,
            ]
        ).astype(np.float64)
        self._last_timestamp_s: float | None = None
        self._observation_count: int = 0
        self._distinct_grinds: set[float] = set()
        self._last_outlier_sign: int = 0

    @property
    def observation_count(self) -> int:
        return self._observation_count

    @property
    def slope_calibrated(self) -> bool:
        return len(self._distinct_grinds) >= 2

    @property
    def theta0(self) -> float:
        return float(self._x[0])

    @property
    def beta_g(self) -> float:
        return float(self._x[1])

    @property
    def beta_d(self) -> float:
        return float(self._x[2])

    @property
    def covariance(self) -> np.ndarray:
        return self._P.copy()

    def export_grinder_prior(self, *, min_std_floor: float = 0.015) -> GrinderHydraulicsPrior:
        """Extract learned grinder geometry prior for carrying over to the next bag on this grinder."""
        bg_std = max(min_std_floor, math.sqrt(max(1e-9, float(self._P[1, 1]))))
        bd_std = max(0.01, math.sqrt(max(1e-9, float(self._P[2, 2]))))
        return GrinderHydraulicsPrior(
            beta_g_mean=self.beta_g,
            beta_g_std=bg_std,
            beta_d_mean=self.beta_d,
            beta_d_std=bd_std,
            beta_g_min=self.grinder_prior.beta_g_min,
            beta_g_max=self.grinder_prior.beta_g_max,
            beta_d_min=self.grinder_prior.beta_d_min,
            beta_d_max=self.grinder_prior.beta_d_max,
        )

    def _design_vector(self, grind_step: float, dose_g: float) -> np.ndarray:
        c = coarseness_from_grind_step(grind_step, self.step_direction)
        c_ref = self._ref_coarseness if self._ref_coarseness is not None else c
        d_rel = _require_finite(dose_g, "dose_g") - self.config.reference_dose_g
        return np.array([1.0, c - c_ref, -d_rel], dtype=np.float64)

    def _propagate_cov(self, timestamp_s: float | None) -> tuple[np.ndarray, float]:
        P = self._P.copy()
        dt_days = 0.0
        if timestamp_s is not None and self._last_timestamp_s is not None:
            dt_s = float(timestamp_s) - self._last_timestamp_s
            if math.isfinite(dt_s) and dt_s > 0.0:
                dt_days = min(self.config.max_dt_days, dt_s / 86400.0)
                P[0, 0] += self.config.drift_var_per_day * dt_days
        return P, dt_days

    def predict(
        self,
        grind_step: float,
        dose_g: float,
        *,
        timestamp_s: float | None = None,
    ) -> HydraulicsPrediction:
        """Predict `log(G_0)` distribution at `(grind_step, dose_g)` and optional future timestamp."""
        h = self._design_vector(grind_step, dose_g)
        P, _ = self._propagate_cov(timestamp_s)
        mean = float(h @ self._x)
        lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
        mean = float(np.clip(mean, lo_g, hi_g))
        epistemic_var = max(1e-9, float(h @ P @ h))
        obs_var = self.config.obs_noise_std ** 2
        return HydraulicsPrediction(
            mean_log_g0=mean,
            epistemic_std=math.sqrt(epistemic_var),
            total_std=math.sqrt(epistemic_var + obs_var),
        )

    def update(self, obs: HydraulicsObservation) -> HydraulicsUpdateDiagnostics:
        """Assimilate one continuous shot permeability observation with time-drift + Huber outlier gate."""
        if self._ref_coarseness is None:
            self._ref_coarseness = coarseness_from_grind_step(obs.grind_step, self.step_direction)

        P_pred, dt_days = self._propagate_cov(obs.timestamp_s)
        h = self._design_vector(obs.grind_step, obs.dose_g)
        y_pred = float(h @ self._x)
        innovation = float(obs.observed_log_g0) - y_pred
        r_std = obs.obs_noise_std if obs.obs_noise_std is not None else self.config.obs_noise_std
        r_var = float(r_std) ** 2

        s_var = max(1e-9, float(h @ P_pred @ h) + r_var)
        s_std = math.sqrt(s_var)
        z_score = innovation / s_std
        abs_z = abs(z_score)

        # Robust Huber weight + consecutive shift detector:
        # - On Shot 1 (observation_count == 0), accept fully to anchor theta_0.
        # - On subsequent shots, single-shot |z| > huber_z_threshold is treated as a puck-prep
        #   outlier (Huber weight < 1 -> inflated observation variance).
        # - If TWO consecutive shots have the SAME-SIGN large innovation, treat as a confirmed
        #   baseline regime shift (new bag / bumped collar): inflate P_pred[0, 0] to snap theta_0
        #   without corrupting grinder slope beta_g!
        is_outlier = False
        huber_weight = 1.0
        if self._observation_count > 0 and abs_z > self.config.huber_z_threshold:
            sign = 1 if innovation > 0.0 else -1
            if self._last_outlier_sign == sign and abs_z >= self.config.consecutive_shift_confirm_z:
                # Confirmed baseline shift! Re-anchor theta_0 cleanly while preserving beta_g.
                P_pred[0, 0] += max(0.35, innovation ** 2)
                s_var = max(1e-9, float(h @ P_pred @ h) + r_var)
                s_std = math.sqrt(s_var)
                z_score = innovation / s_std
                huber_weight = 1.0
                is_outlier = False
                self._last_outlier_sign = 0
            else:
                is_outlier = True
                huber_weight = float(self.config.huber_z_threshold / abs_z)
                self._last_outlier_sign = sign
        else:
            self._last_outlier_sign = 0

        r_eff = r_var / max(1e-4, huber_weight ** 2)
        s_eff = max(1e-9, float(h @ P_pred @ h) + r_eff)
        k_gain = (P_pred @ h) / s_eff  # (3,)
        x_post = self._x + k_gain * innovation

        # Joseph-form covariance update for guaranteed numerical symmetry & SPD stability.
        eye3 = np.eye(3, dtype=np.float64)
        ikh = eye3 - np.outer(k_gain, h)
        P_post = ikh @ P_pred @ ikh.T + r_eff * np.outer(k_gain, k_gain)
        P_post = 0.5 * (P_post + P_post.T)

        # Enforce strict physical monotonicity on beta_g and beta_d (projected Kalman step).
        lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
        x_post[0] = float(np.clip(x_post[0], lo_g - 1.0, hi_g + 1.0))
        x_post[1] = float(np.clip(x_post[1], self.grinder_prior.beta_g_min, self.grinder_prior.beta_g_max))
        x_post[2] = float(np.clip(x_post[2], self.grinder_prior.beta_d_min, self.grinder_prior.beta_d_max))

        # Keep minimum covariance diagonal floor so the filter never locks up.
        P_post[0, 0] = max(P_post[0, 0], 1e-4)
        P_post[1, 1] = max(P_post[1, 1], 1e-6)
        P_post[2, 2] = max(P_post[2, 2], 1e-6)

        self._x = x_post
        self._P = P_post
        if self._last_timestamp_s is None or obs.timestamp_s > self._last_timestamp_s:
            self._last_timestamp_s = obs.timestamp_s
        self._observation_count += 1
        self._distinct_grinds.add(round(obs.grind_step, 3))

        return HydraulicsUpdateDiagnostics(
            predicted_log_g0=y_pred,
            observed_log_g0=obs.observed_log_g0,
            innovation=innovation,
            innovation_std=s_std,
            z_score=z_score,
            huber_weight=huber_weight,
            is_prep_outlier=is_outlier,
            dt_days=dt_days,
            posterior_theta0=self.theta0,
            posterior_beta_g=self.beta_g,
            posterior_beta_d=self.beta_d,
        )

    def solve_grind_for_target_log_g0(
        self,
        *,
        target_log_g0: float,
        dose_g: float,
        anchor_grind_step: float,
        min_grind_step: float,
        max_grind_step: float,
        max_step_change: float | None = None,
    ) -> float:
        """Analytically invert `log(G_0) = theta_0 + beta_g * (c - c_ref) - beta_d * d_rel` to grind clicks.

        Strictly clamps to `[min_grind_step, max_grind_step]` and optional per-shot `max_step_change`.
        """
        t_lg = _require_finite(target_log_g0, "target_log_g0")
        d_rel = _require_finite(dose_g, "dose_g") - self.config.reference_dose_g
        anchor_g = _require_finite(anchor_grind_step, "anchor_grind_step")
        lo_g = _require_finite(min_grind_step, "min_grind_step")
        hi_g = _require_finite(max_grind_step, "max_grind_step")
        if hi_g < lo_g:
            raise ValueError("max_grind_step must be >= min_grind_step")

        c_ref = (
            self._ref_coarseness
            if self._ref_coarseness is not None
            else coarseness_from_grind_step(anchor_g, self.step_direction)
        )
        slope = max(self.grinder_prior.beta_g_min, self.beta_g)
        c_target = c_ref + (t_lg - self.theta0 + self.beta_d * d_rel) / slope
        g_target = grind_step_from_coarseness(c_target, self.step_direction)
        if max_step_change is not None:
            cap = max(0.0, _require_finite(max_step_change, "max_step_change"))
            g_target = float(np.clip(g_target, anchor_g - cap, anchor_g + cap))
        return float(np.clip(g_target, lo_g, hi_g))

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_direction": self.step_direction.value,
            "ref_coarseness": self._ref_coarseness,
            "x": [float(v) for v in self._x],
            "P": [[float(v) for v in row] for row in self._P],
            "last_timestamp_s": self._last_timestamp_s,
            "observation_count": self._observation_count,
            "distinct_grinds": sorted(self._distinct_grinds),
            "last_outlier_sign": self._last_outlier_sign,
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        grinder_prior: GrinderHydraulicsPrior | None = None,
        config: KalmanHydraulicsConfig | None = None,
    ) -> "PuckHydraulicsKalmanFilter":
        direction = GrinderStepDirection(str(data["step_direction"]))
        filt = cls(step_direction=direction, grinder_prior=grinder_prior, config=config)
        ref_c = data.get("ref_coarseness")
        filt._ref_coarseness = None if ref_c is None else _require_finite(float(ref_c), "ref_coarseness")
        x = np.asarray(data["x"], dtype=np.float64)
        P = np.asarray(data["P"], dtype=np.float64)
        if x.shape != (3,) or P.shape != (3, 3) or not (np.all(np.isfinite(x)) and np.all(np.isfinite(P))):
            raise ValueError("invalid Kalman filter state")
        filt._x = x
        filt._P = 0.5 * (P + P.T)
        ts = data.get("last_timestamp_s")
        filt._last_timestamp_s = None if ts is None else _require_finite(float(ts), "last_timestamp_s")
        filt._observation_count = max(0, int(data.get("observation_count", 0)))
        filt._distinct_grinds = {float(v) for v in data.get("distinct_grinds", ())}
        filt._last_outlier_sign = int(data.get("last_outlier_sign", 0))
        return filt
