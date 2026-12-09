"""Pure domain Darcy-law hydraulic prior, monotonic conductance model, and local grinder warm-start.

Zero external framework or infrastructure dependencies (deterministic NumPy/math only).
Enforces:
  - Profile-conditioned target puck conductance `G_target = Q_target / sqrt(P_target)` derived
    directly from canonical `BrewStylePrior` (including parsed Gaggimate `.json` profiles).
  - Closed-form conjugate Bayesian linear conductance estimator `log(G) = b + a * coarseness - beta_d * dose`
    with strict physical monotonicity (`a >= a_min > 0` in the coarser direction), operational from Shot 1.
  - Smooth decay of the physics prior weight as real user taste comparisons arrive so local
    taste preferences ALWAYS override the physics prior.
  - Strictly-local per-grinder similarity warm-start (never shares raw grinder clicks across users).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.domain.neubay_policy import (
    STYLE_MODE_ADAPTIVE,
    STYLE_MODE_FLOW,
    BrewStylePrior,
)

UNIVERSAL_HYDRAULIC_SLOPE_PER_UM = 0.014   # empirical matched-pressure d(log G) / d(um coarser) across 10+ grinders
DEFAULT_MONOTONIC_GRINDER_SLOPE = 0.08     # conservative prior d(log G) / d(coarser_step)
DEFAULT_MIN_GRINDER_SLOPE = 0.003          # strict physical monotonicity floor (supports 1 um micron dials like Zerno/Ditting)
DEFAULT_MAX_GRINDER_SLOPE = 4.00           # sanity ceiling (supports 0-10 coarse dials like Lagom P64/P100/01 & EG-1)
DEFAULT_DOSE_CONDUCTANCE_SLOPE = 0.08      # d(log G) / d(-dose_g): higher dose -> slightly lower G
DEFAULT_OBS_NOISE_LOG_G = 0.18             # typical shot-to-shot log-conductance prep noise
DEFAULT_PRIOR_SLOPE_STD = 0.06
DEFAULT_PRIOR_WEIGHT = 0.85
DEFAULT_COMPARISON_DECAY_SCALE = 2.0


def prior_slope_from_microns(
    microns_per_step: float | None,
    *,
    default_slope: float = DEFAULT_MONOTONIC_GRINDER_SLOPE,
    min_slope: float = DEFAULT_MIN_GRINDER_SLOPE,
    max_slope: float = DEFAULT_MAX_GRINDER_SLOPE,
) -> float:
    """Convert optional mechanical `microns_per_step` to prior `d(log G) / d(coarser_step)`.

    Gracefully returns `default_slope` when `microns_per_step` is blank/None or invalid.
    """
    if microns_per_step is None:
        return float(np.clip(default_slope, min_slope, max_slope))
    try:
        mps = float(microns_per_step)
    except (TypeError, ValueError):
        return float(np.clip(default_slope, min_slope, max_slope))
    if not math.isfinite(mps) or mps <= 0.0:
        return float(np.clip(default_slope, min_slope, max_slope))
    return float(np.clip(UNIVERSAL_HYDRAULIC_SLOPE_PER_UM * mps, min_slope, max_slope))


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def compute_shot_conductance(
    mean_beverage_flow_g_s: float,
    mean_pressure_bar: float,
) -> float | None:
    """Compute canonical Darcy puck conductance `G = Q / sqrt(max(P, 0.25))` for a valid shot."""
    q = float(mean_beverage_flow_g_s)
    p = float(mean_pressure_bar)
    if not (math.isfinite(q) and math.isfinite(p)):
        return None
    if q <= 0.05 or p < 0.05:
        return None
    g = q / math.sqrt(max(p, 0.25))
    if not math.isfinite(g) or g <= 0.02 or g > 10.0:
        return None
    return float(g)


@dataclass(frozen=True)
class ProfileHydraulicTarget:
    """Darcy-law target puck conductance window derived from a canonical `BrewStylePrior`."""

    style_id: str
    target_conductance: float
    log_conductance_target: float
    log_conductance_sigma: float
    is_informative: bool
    reason: str

    def __post_init__(self) -> None:
        g = _require_finite(self.target_conductance, "target_conductance")
        lg = _require_finite(self.log_conductance_target, "log_conductance_target")
        sig = _require_finite(self.log_conductance_sigma, "log_conductance_sigma")
        if g <= 0.0:
            raise ValueError("target_conductance must be positive")
        if sig <= 0.05:
            raise ValueError("log_conductance_sigma must be > 0.05")
        object.__setattr__(self, "target_conductance", g)
        object.__setattr__(self, "log_conductance_target", lg)
        object.__setattr__(self, "log_conductance_sigma", sig)
        object.__setattr__(self, "is_informative", bool(self.is_informative))


def derive_profile_hydraulic_target(
    style_prior: BrewStylePrior | None,
    *,
    dose_g: float = 18.0,
) -> ProfileHydraulicTarget:
    """Derive universal Darcy target puck conductance `G = Q / sqrt(P)` from `BrewStylePrior`.

    - Sharp target when the profile pins down both pressure and flow (Classic 9-Bar, Modern Turbo,
      Ristretto, or low-pressure high-flow SOUP such as Big Sur Soup / Soup Pro Beta).
    - Wide / uninformative target when the profile is intentionally unconstrained (Open Adaptive
      or moderate Flow Mode with no pressure ceiling, where both 2-bar and 8-bar grinds are valid).
    """
    dose = float(np.clip(_require_finite(dose_g, "dose_g"), 6.0, 30.0))
    if style_prior is None:
        return ProfileHydraulicTarget(
            style_id="none",
            target_conductance=0.55,
            log_conductance_target=math.log(0.55),
            log_conductance_sigma=1.20,
            is_informative=False,
            reason="no_style_prior",
        )

    is_open = (
        style_prior.style_id == "open_adaptive"
        or (
            style_prior.primary_pump_mode == STYLE_MODE_ADAPTIVE
            and style_prior.min_pressure_bar <= 1.0
            and style_prior.max_pressure_bar >= 9.5
        )
    )
    if is_open:
        return ProfileHydraulicTarget(
            style_id=style_prior.style_id,
            target_conductance=0.60,
            log_conductance_target=math.log(0.60),
            log_conductance_sigma=1.20,
            is_informative=False,
            reason="open_adaptive_unconstrained",
        )

    max_p = float(style_prior.max_pressure_bar)
    max_q = float(style_prior.max_flow_ml_s)
    ratio = float(style_prior.default_brew_ratio)
    expected_yield = dose * ratio

    # Case 1: Low-pressure / SOUP regime (<= 3.8 bar ceiling, e.g. Big Sur Soup / Soup Pro Beta).
    if max_p <= 3.8:
        p_ref = max(0.8, min(2.0, 0.58 * max_p))
        q_ref = max(1.8, min(3.2, expected_yield / 22.0))
        g_target = float(np.clip(q_ref / math.sqrt(p_ref), 1.35, 2.60))
        return ProfileHydraulicTarget(
            style_id=style_prior.style_id,
            target_conductance=g_target,
            log_conductance_target=math.log(g_target),
            log_conductance_sigma=0.35,
            is_informative=True,
            reason="soup_low_pressure_high_flow",
        )

    # Case 2: Unconstrained-pressure Flow Mode:
    # High-flow (>= 4.8 mL/s) still requires coarse grind; moderate flow (<= 4.5 mL/s) is genuinely
    # multi-modal (valid at both 2 bar coarse and 8 bar fine), so stay wide & gentle!
    if style_prior.primary_pump_mode == STYLE_MODE_FLOW and max_p >= 7.5:
        if max_q >= 4.8:
            p_ref = 2.0
            q_ref = min(3.0, 0.50 * max_q)
            g_target = float(np.clip(q_ref / math.sqrt(p_ref), 1.25, 2.40))
            return ProfileHydraulicTarget(
                style_id=style_prior.style_id,
                target_conductance=g_target,
                log_conductance_target=math.log(g_target),
                log_conductance_sigma=0.45,
                is_informative=True,
                reason="high_flow_unconstrained_pressure",
            )
        return ProfileHydraulicTarget(
            style_id=style_prior.style_id,
            target_conductance=0.80,
            log_conductance_target=math.log(0.80),
            log_conductance_sigma=0.95,
            is_informative=False,
            reason="moderate_flow_unconstrained_pressure_ambiguous",
        )

    # Case 3: Modern Turbo / mid-pressure regime (3.8 < max_p <= 7.0 bar).
    if max_p <= 7.0:
        p_ref = max(3.5, 0.85 * max_p)
        q_ref = max(1.6, min(3.0, expected_yield / 20.0))
        g_target = float(np.clip(q_ref / math.sqrt(p_ref), 0.70, 1.40))
        return ProfileHydraulicTarget(
            style_id=style_prior.style_id,
            target_conductance=g_target,
            log_conductance_target=math.log(g_target),
            log_conductance_sigma=0.32,
            is_informative=True,
            reason="modern_turbo_mid_pressure",
        )

    # Case 4: Ristretto (high pressure, short ratio <= 1.65x).
    if ratio <= 1.65:
        p_ref = min(9.0, 0.88 * max_p)
        q_ref = max(0.55, min(1.2, expected_yield / 30.0))
        g_target = float(np.clip(q_ref / math.sqrt(p_ref), 0.22, 0.45))
        return ProfileHydraulicTarget(
            style_id=style_prior.style_id,
            target_conductance=g_target,
            log_conductance_target=math.log(g_target),
            log_conductance_sigma=0.30,
            is_informative=True,
            reason="ristretto_high_pressure_short_ratio",
        )

    # Case 5: Classic high-pressure espresso (7.0 < max_p <= 12.0 bar).
    p_ref = min(9.0, 0.90 * max_p)
    target_time_s = 28.0 if ratio <= 2.4 else 25.0
    q_ref = max(0.95, min(2.2, expected_yield / target_time_s))
    g_target = float(np.clip(q_ref / math.sqrt(p_ref), 0.35, 0.75))
    return ProfileHydraulicTarget(
        style_id=style_prior.style_id,
        target_conductance=g_target,
        log_conductance_target=math.log(g_target),
        log_conductance_sigma=0.32,
        is_informative=True,
        reason="classic_high_pressure",
    )


@dataclass(frozen=True)
class ConductanceObservation:
    """One valid shot's observed physical grind (in coarser direction), dose, and Darcy conductance."""

    coarser_steps: float
    dose_g: float
    conductance: float

    def __post_init__(self) -> None:
        s = _require_finite(self.coarser_steps, "coarser_steps")
        d = _require_finite(self.dose_g, "dose_g")
        g = _require_finite(self.conductance, "conductance")
        if d <= 0.0 or g <= 0.0:
            raise ValueError("dose_g and conductance must be positive")
        object.__setattr__(self, "coarser_steps", s)
        object.__setattr__(self, "dose_g", d)
        object.__setattr__(self, "conductance", g)


@dataclass(frozen=True)
class MonotonicConductanceModel:
    """Closed-form conjugate Bayesian linear model `log(G) = b + a * (s - s_ref) - beta_d * (d - d_ref)`.

    Strictly enforces `a >= min_slope > 0` so coarser grind ALWAYS increases predicted conductance,
    working reliably from Shot 1 (`n = 1`) before flexible multi-feature GPs activate.
    """

    slope_a: float
    intercept_b: float
    ref_coarser_steps: float
    ref_dose_g: float
    dose_slope_beta: float
    var_a: float
    var_b: float
    cov_ab: float
    obs_noise_var: float
    observation_count: int
    distinct_grind_count: int

    @classmethod
    def fit(
        cls,
        observations: Sequence[ConductanceObservation],
        *,
        prior_slope: float = DEFAULT_MONOTONIC_GRINDER_SLOPE,
        prior_slope_std: float = DEFAULT_PRIOR_SLOPE_STD,
        min_slope: float = DEFAULT_MIN_GRINDER_SLOPE,
        max_slope: float = DEFAULT_MAX_GRINDER_SLOPE,
        dose_slope_beta: float = DEFAULT_DOSE_CONDUCTANCE_SLOPE,
        obs_noise_std: float = DEFAULT_OBS_NOISE_LOG_G,
    ) -> "MonotonicConductanceModel":
        if not observations:
            raise ValueError("MonotonicConductanceModel requires at least one valid observation")
        a0 = float(np.clip(_require_finite(prior_slope, "prior_slope"), min_slope, max_slope))
        sig_a0 = max(1e-4, _require_finite(prior_slope_std, "prior_slope_std"), 0.50 * a0)
        sig_y = max(1e-3, _require_finite(obs_noise_std, "obs_noise_std"))
        beta_d = max(0.0, _require_finite(dose_slope_beta, "dose_slope_beta"))

        s_arr = np.asarray([o.coarser_steps for o in observations], dtype=np.float64)
        d_arr = np.asarray([o.dose_g for o in observations], dtype=np.float64)
        y_raw = np.log(np.asarray([o.conductance for o in observations], dtype=np.float64))

        s_ref = float(np.mean(s_arr))
        d_ref = float(np.mean(d_arr))
        s_c = s_arr - s_ref
        # Adjust out known gentle dose bed-depth effect before solving for (a, b).
        y_adj = y_raw + beta_d * (d_arr - d_ref)
        y_bar = float(np.mean(y_adj))

        distinct_grinds = int(len(np.unique(np.round(s_arr, 3))))
        noise_var = sig_y * sig_y

        if len(observations) == 1 or distinct_grinds < 2:
            # Shot 1 (or repeated same grind): exact anchor at observed log(G), conservative positive slope!
            var_b = noise_var / float(len(observations))
            return cls(
                slope_a=a0,
                intercept_b=y_bar,
                ref_coarser_steps=s_ref,
                ref_dose_g=d_ref,
                dose_slope_beta=beta_d,
                var_a=sig_a0 * sig_a0,
                var_b=var_b,
                cov_ab=0.0,
                obs_noise_var=noise_var,
                observation_count=len(observations),
                distinct_grind_count=distinct_grinds,
            )

        # Conjugate 2x2 Bayesian linear update over theta = [a, b]:
        # Prior: a ~ N(a0, sig_a0^2), b ~ N(y_bar, 2.0^2) (weakly informative on intercept).
        phi = np.column_stack([s_c, np.ones_like(s_c)])  # (N, 2)
        prec_prior = np.diag([1.0 / (sig_a0 * sig_a0), 1.0 / 4.0])
        mu_prior = np.asarray([a0, y_bar], dtype=np.float64)
        prec_post = prec_prior + (phi.T @ phi) / noise_var
        cov_post = np.linalg.inv(prec_post)
        rhs = prec_prior @ mu_prior + (phi.T @ y_adj) / noise_var
        mu_post = cov_post @ rhs

        # Enforce strict Darcy monotonicity: coarser grind MUST predict higher conductance.
        a_clamped = float(np.clip(float(mu_post[0]), min_slope, max_slope))
        # Re-center intercept b cleanly given clamped slope a so observed mean stays exact!
        b_post = float(np.mean(y_adj - a_clamped * s_c))
        return cls(
            slope_a=a_clamped,
            intercept_b=b_post,
            ref_coarser_steps=s_ref,
            ref_dose_g=d_ref,
            dose_slope_beta=beta_d,
            var_a=max(1e-6, float(cov_post[0, 0])),
            var_b=max(1e-6, float(cov_post[1, 1])),
            cov_ab=float(cov_post[0, 1]),
            obs_noise_var=noise_var,
            observation_count=len(observations),
            distinct_grind_count=distinct_grinds,
        )

    def predict_log_conductance(
        self,
        coarser_steps: float | np.ndarray,
        dose_g: float | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return predictive `(mean_log_G, var_log_G)` at candidate `(coarser_steps, dose_g)`."""
        s = np.asarray(coarser_steps, dtype=np.float64) - self.ref_coarser_steps
        d = np.asarray(dose_g, dtype=np.float64) - self.ref_dose_g
        mean = self.intercept_b + self.slope_a * s - self.dose_slope_beta * d
        var = (
            self.obs_noise_var
            + self.var_b
            + self.var_a * (s * s)
            + 2.0 * self.cov_ab * s
        )
        return mean, np.maximum(var, 1e-6)

    def prior_utility_mean(
        self,
        coarser_steps: np.ndarray,
        dose_g: np.ndarray,
        *,
        target: ProfileHydraulicTarget,
        comparison_count: int,
        base_prior_weight: float = DEFAULT_PRIOR_WEIGHT,
        comparison_decay_scale: float = DEFAULT_COMPARISON_DECAY_SCALE,
        max_abs_utility: float = 12.0,
    ) -> np.ndarray:
        """Evaluate smoothly decaying Pseudo-Huber hydraulic log-prior `log pi(z_hat(x) | style_prior)`.

        Used as the PiBO log-weight (`alpha_PiBO(x) = alpha_MES(x) * exp(m_0(x) - max(m_0))`):
        - Quadratic near the Darcy target (`|err| <= 1.5 sigma`), linear in the far tail so there
          are zero flat clipping plateaus even when Shot 1 starts far off-target.
        - Adds a conservative Gaussian log-determinant uncertainty penalty `0.25 * log1p(var / sigma^2)`
          so moving in the wrong direction strictly increases BOTH error and uncertainty.
        - Decays smoothly as `1 / (1 + (n_cmp / decay_scale)^2)` as real user taste comparisons
          arrive, guaranteeing local taste preferences ALWAYS override the physics prior.
        """
        s_arr = np.asarray(coarser_steps, dtype=np.float64)
        if not target.is_informative or base_prior_weight <= 0.0:
            return np.zeros_like(s_arr, dtype=np.float64)
        n_cmp = max(0, int(comparison_count))
        decay = max(1e-3, float(comparison_decay_scale))
        ratio = float(n_cmp) / decay
        w_eff = float(base_prior_weight) / (1.0 + ratio * ratio)
        mu_lg, var_lg = self.predict_log_conductance(s_arr, dose_g)
        sigma = max(float(target.log_conductance_sigma), 1e-3)
        z = (mu_lg - target.log_conductance_target) / sigma
        delta = 1.5
        huber_err = (delta * delta) * (np.sqrt(1.0 + (z / delta) ** 2) - 1.0)
        # Log-determinant uncertainty penalty: strictly monotonic in var_lg, never inverts sign!
        var_pen = 0.25 * np.log1p(var_lg / (sigma * sigma))
        raw_log_prior = -w_eff * (huber_err + var_pen)
        cap = abs(float(max_abs_utility))
        return np.maximum(raw_log_prior, -cap)


@dataclass(frozen=True)
class LocalGrinderObservation:
    """One strictly-local historical shot recorded on a user's own grinder."""

    grinder_context_id: str
    absolute_grind_setting: float
    dose_g: float
    observed_conductance: float | None = None
    style_id: str | None = None
    profile_id: str | None = None
    roast_level: str | None = None
    is_dialed_in_winner: bool = False
    timestamp_ms: int = 0
    excluded: bool = False


@dataclass(frozen=True)
class LocalGrinderWarmStart:
    """Strictly-local Shot-1 starting grind/dose suggestion & calibrated grinder sensitivity."""

    grinder_context_id: str
    suggested_grind_setting: float | None
    suggested_dose_g: float
    estimated_grinder_slope: float | None
    confidence: float
    matched_shot_count: int
    hydraulic_target: ProfileHydraulicTarget
    reason: str


def _roast_similarity(a: str | None, b: str | None) -> float:
    if not a or not b:
        return 1.0
    order = {
        "light": 1,
        "light_medium": 2,
        "medium_light": 2,
        "medium": 3,
        "medium_dark": 4,
        "dark": 5,
    }
    na = a.strip().lower().replace("-", "_").replace(" ", "_")
    nb = b.strip().lower().replace("-", "_").replace(" ", "_")
    if na == nb:
        return 1.35
    if na in order and nb in order:
        dist = abs(order[na] - order[nb])
        return max(0.55, 1.35 - 0.25 * dist)
    return 0.90


def estimate_local_grinder_warm_start(
    past_observations: Sequence[LocalGrinderObservation],
    *,
    grinder_context_id: str,
    grinder_step_direction: GrinderStepDirection,
    style_prior: BrewStylePrior | None = None,
    profile_id: str | None = None,
    roast_level: str | None = None,
    basket_size_g: float = 18.0,
    dose_margin_g: float = 2.0,
    prior_slope: float = DEFAULT_MONOTONIC_GRINDER_SLOPE,
    prior_slope_std: float = 0.50,
) -> LocalGrinderWarmStart:
    """Suggest a Shot-1 starting grind & dose strictly from this user's own local grinder history.

    - Never consumes observations from other `grinder_context_id`s or excluded/invalid shots.
    - Matches past shots primarily by universal Darcy conductance similarity to the chosen profile
      (`G_target`) plus optional profile/style/roast match and winner bonus.
    - Also estimates this specific grinder's sensitivity slope `d(log G) / d(coarser_step) > 0`
      across all valid local shots on this grinder to warm-start `MonotonicConductanceModel`.
    """
    if not grinder_context_id or not grinder_context_id.strip():
        raise ValueError("grinder_context_id must be non-empty")
    g_id = grinder_context_id.strip()
    step_dir = GrinderStepDirection(grinder_step_direction)
    basket = float(np.clip(_require_finite(basket_size_g, "basket_size_g"), 6.0, 30.0))
    margin = float(np.clip(_require_finite(dose_margin_g, "dose_margin_g"), 0.2, 5.0))
    dose_lo = max(0.5, basket - margin)
    dose_hi = min(35.0, basket + margin)

    target = derive_profile_hydraulic_target(style_prior, dose_g=basket)
    local_valid = [
        obs
        for obs in past_observations
        if (not obs.excluded)
        and obs.grinder_context_id.strip() == g_id
        and math.isfinite(float(obs.absolute_grind_setting))
        and math.isfinite(float(obs.dose_g))
        and obs.dose_g > 0.0
    ]
    if not local_valid:
        return LocalGrinderWarmStart(
            grinder_context_id=g_id,
            suggested_grind_setting=None,
            suggested_dose_g=basket,
            estimated_grinder_slope=None,
            confidence=0.0,
            matched_shot_count=0,
            hydraulic_target=target,
            reason="no_local_grinder_history",
        )

    # 1. Estimate this grinder's overall monotonic sensitivity slope across all valid local shots with conductance.
    sign_coarser = 1.0 if step_dir == GrinderStepDirection.HIGHER_IS_COARSER else -1.0
    cond_obs = [
        ConductanceObservation(
            coarser_steps=sign_coarser * float(obs.absolute_grind_setting),
            dose_g=float(obs.dose_g),
            conductance=float(obs.observed_conductance),
        )
        for obs in local_valid
        if obs.observed_conductance is not None
        and math.isfinite(float(obs.observed_conductance))
        and float(obs.observed_conductance) > 0.02
    ]
    est_slope: float | None = None
    fitted_all: MonotonicConductanceModel | None = None
    if len(cond_obs) >= 2 and len({round(o.coarser_steps, 3) for o in cond_obs}) >= 2:
        fitted_all = MonotonicConductanceModel.fit(
            cond_obs,
            prior_slope=prior_slope,
            prior_slope_std=prior_slope_std,
        )
        est_slope = fitted_all.slope_a

    # 2. Compute similarity weights for Shot-1 starting grind/dose suggestion.
    max_ts = max(int(obs.timestamp_ms) for obs in local_valid)
    weights = np.zeros(len(local_valid), dtype=np.float64)
    cond_sims = np.ones(len(local_valid), dtype=np.float64)
    grinds = np.asarray([float(obs.absolute_grind_setting) for obs in local_valid], dtype=np.float64)
    doses = np.asarray([float(obs.dose_g) for obs in local_valid], dtype=np.float64)

    for i, obs in enumerate(local_valid):
        w = 1.0
        if target.is_informative and obs.observed_conductance is not None and obs.observed_conductance > 0.02:
            lg = math.log(float(obs.observed_conductance))
            diff = lg - target.log_conductance_target
            sigma_match = max(0.45, target.log_conductance_sigma * 1.25)
            c_sim = math.exp(-0.5 * (diff / sigma_match) ** 2)
            cond_sims[i] = c_sim
            w *= c_sim
        if profile_id and obs.profile_id and obs.profile_id.strip() == profile_id.strip():
            w *= 1.60
        elif style_prior is not None and obs.style_id and obs.style_id.strip() == style_prior.style_id:
            w *= 1.45
        w *= _roast_similarity(roast_level, obs.roast_level)
        if obs.is_dialed_in_winner:
            w *= 2.0
        if max_ts > 0 and obs.timestamp_ms > 0:
            age_days = max(0.0, (max_ts - int(obs.timestamp_ms)) / 86_400_000.0)
            w *= math.exp(-age_days / 90.0)
        weights[i] = w

    has_cond_obs = any(obs.observed_conductance is not None and obs.observed_conductance > 0.02 for obs in local_valid)
    max_cond_sim = float(np.max(cond_sims)) if len(cond_sims) > 0 else 0.0
    w_sum = float(np.sum(weights))
    # If all past shots are far from this style's conductance island (e.g. first-ever SOUP bag on a
    # Classic-only grinder), do NOT blindly return a Classic dial — project along the local monotonic curve!
    if w_sum <= 1e-6 or (target.is_informative and has_cond_obs and max_cond_sim < 0.20):
        if fitted_all is not None and est_slope is not None and cond_obs and target.is_informative:
            delta_lg = target.log_conductance_target - fitted_all.intercept_b
            raw_shift = delta_lg / fitted_all.slope_a
            # Safe projection cap (+/- 25 steps from reference) so extrapolation never suggests absurd settings.
            clamped_shift = float(np.clip(raw_shift, -25.0, 25.0))
            projected_coarser = fitted_all.ref_coarser_steps + clamped_shift
            projected_grind = sign_coarser * projected_coarser
            return LocalGrinderWarmStart(
                grinder_context_id=g_id,
                suggested_grind_setting=float(projected_grind),
                suggested_dose_g=basket,
                estimated_grinder_slope=est_slope,
                confidence=0.35,
                matched_shot_count=len(cond_obs),
                hydraulic_target=target,
                reason="projected_from_local_grinder_conductance_curve",
            )
        return LocalGrinderWarmStart(
            grinder_context_id=g_id,
            suggested_grind_setting=None,
            suggested_dose_g=basket,
            estimated_grinder_slope=est_slope,
            confidence=0.0,
            matched_shot_count=0,
            hydraulic_target=target,
            reason="no_shots_in_target_conductance_regime",
        )

    w_norm = weights / w_sum
    n_eff = float((w_sum * w_sum) / max(float(np.sum(weights * weights)), 1e-12))
    sug_grind = float(np.sum(w_norm * grinds))
    sug_dose = float(np.clip(float(np.sum(w_norm * doses)), dose_lo, dose_hi))
    conf = float(np.clip(n_eff / (n_eff + 3.0), 0.05, 0.95))
    return LocalGrinderWarmStart(
        grinder_context_id=g_id,
        suggested_grind_setting=sug_grind,
        suggested_dose_g=sug_dose,
        estimated_grinder_slope=est_slope,
        confidence=conf,
        matched_shot_count=len(local_valid),
        hydraulic_target=target,
        reason="local_grinder_similarity_kernel",
    )
