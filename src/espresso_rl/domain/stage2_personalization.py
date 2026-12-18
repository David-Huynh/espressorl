"""Pure domain models & Bayesian active-preference math for live profile-intent BO.

Hexagonal Architecture (Domain Layer):
  - Deterministic, pure NumPy + standard library + domain imports only.
  - Zero PyTorch, zero adapter, zero machine-protocol, zero I/O dependencies.

Provides the canonical `Stage2IntentPoint`, puck-permeability feasibility bounds
(`compute_g0_feasible_intent_bounds`), `G0`-wall handoff detection, `Stage2IntentBO`,
and the shared zero-trust minimum-contrast guard (`shots_have_meaningful_contrast`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from espresso_rl.domain.neubay_policy import (
    BrewStylePrior,
    STYLE_MODE_ADAPTIVE,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
)
from espresso_rl.domain.stackelberg_follower_value import (
    FollowerValueSurfaceArtifact,
    build_follower_value_features,
)


def _require_finite(value: float, label: str) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return f


def _norm_cdf(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    t = 1.0 / (1.0 + 0.3275911 * np.abs(arr) / math.sqrt(2.0))
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf_abs = 1.0 - poly * np.exp(-0.5 * arr * arr)
    erf_val = np.where(arr >= 0.0, erf_abs, -erf_abs)
    return 0.5 * (1.0 + erf_val)


def _norm_pdf(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.exp(-0.5 * arr * arr) / math.sqrt(2.0 * math.pi)


def shots_have_meaningful_contrast(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    *,
    min_l2_dist: float = 0.35,
) -> bool:
    """Zero-trust minimum-contrast guard so near-identical deterministic repeats don't poison H_bean."""
    a = np.asarray(emb_a, dtype=np.float64).reshape(-1)
    b = np.asarray(emb_b, dtype=np.float64).reshape(-1)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("emb_a and emb_b must be non-empty arrays with matching shapes")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("embeddings must be finite")
    thresh = _require_finite(min_l2_dist, "min_l2_dist")
    if thresh < 0.0:
        raise ValueError("min_l2_dist must be >= 0")
    return float(np.linalg.norm(a - b)) >= thresh


# ---------------------------------------------------------------------------
# Option 1: Active Stage-2 Intent BO + G0 Feasibility Envelope + Grind Handoff
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage2IntentPoint:
    """Canonical live-profile intent proposed for one Stage-2 shot."""

    target_ratio: float
    max_pressure_bar: float
    flow_mode_bias: float = 0.0  # [0, 1]; >= 0.65 -> Flow-limited style, <= 0.35 -> Pressure/Adaptive
    temperature_c: float = 93.0

    def __post_init__(self) -> None:
        r = _require_finite(self.target_ratio, "target_ratio")
        p = _require_finite(self.max_pressure_bar, "max_pressure_bar")
        fb = _require_finite(self.flow_mode_bias, "flow_mode_bias")
        t = _require_finite(self.temperature_c, "temperature_c")
        if not (1.2 <= r <= 4.2):
            raise ValueError(f"target_ratio out of safe bounds [1.2, 4.2]: {r}")
        if not (1.5 <= p <= 10.5):
            raise ValueError(f"max_pressure_bar out of safe bounds [1.5, 10.5]: {p}")
        if not (0.0 <= fb <= 1.0):
            raise ValueError(f"flow_mode_bias must be in [0, 1]: {fb}")
        if not (80.0 <= t <= 100.0):
            raise ValueError(f"temperature_c out of safe bounds [80, 100]: {t}")


@dataclass(frozen=True)
class Stage2FeasibilityBounds:
    """Physically safe Stage-2 intent box conditioned on current puck permeability `log_g0`."""

    ratio_min: float = 1.45
    ratio_max: float = 3.70
    max_pressure_min_bar: float = 2.5
    max_pressure_max_bar: float = 10.2
    allow_flow_mode: bool = True

    def __post_init__(self) -> None:
        r_lo = _require_finite(self.ratio_min, "ratio_min")
        r_hi = _require_finite(self.ratio_max, "ratio_max")
        p_lo = _require_finite(self.max_pressure_min_bar, "max_pressure_min_bar")
        p_hi = _require_finite(self.max_pressure_max_bar, "max_pressure_max_bar")
        if r_lo >= r_hi or r_lo < 1.2 or r_hi > 4.2:
            raise ValueError("invalid ratio feasibility bounds")
        if p_lo >= p_hi or p_lo < 1.5 or p_hi > 10.5:
            raise ValueError("invalid pressure feasibility bounds")


def compute_g0_feasible_intent_bounds(
    log_g0: float,
    *,
    dose_g: float = 18.0,
    min_darcy_flow_gs: float = 0.75,
) -> Stage2FeasibilityBounds:
    """Compute physically safe `[ratio, max_P]` bounds for fixed puck permeability `log G0`.

    Enforces Darcy-Forchheimer flow floor `G0 * P / sqrt(P + 1) >= min_darcy_flow_gs` so Stage-2
    exploratory shots never stall/choke on a fine puck (e.g. refusing 2.5 bar SOUP at log_g0 = -0.9).
    """
    lg = _require_finite(log_g0, "log_g0")
    _require_finite(dose_g, "dose_g")
    q_floor = max(0.25, _require_finite(min_darcy_flow_gs, "min_darcy_flow_gs"))
    g0 = math.exp(float(np.clip(lg, -2.5, 2.0)))

    # Solve g0 * P / sqrt(P + 1) = q_floor => P = 0.5 * (y^2 + y * sqrt(y^2 + 4)), y = q_floor / g0
    y = min(q_floor / max(g0, 1e-4), 5.0)
    p_min_darcy = 0.5 * (y * y + y * math.sqrt(y * y + 4.0))
    p_lo = float(np.clip(p_min_darcy, 2.5, 8.2))
    p_hi = 10.2
    if p_lo >= p_hi - 0.8:
        p_lo = p_hi - 0.8

    # On very fine pucks (low G0), cap maximum ratio so shots don't time out at 60 s;
    # on very coarse pucks (high G0), raise minimum ratio so shots don't end in 7 s.
    r_lo = 1.45 if lg <= 0.25 else float(np.clip(1.45 + 0.75 * (lg - 0.25), 1.45, 2.35))
    r_hi = 3.70 if lg >= -0.35 else float(np.clip(3.70 + 1.10 * (lg + 0.35), 2.30, 3.70))
    if r_lo >= r_hi - 0.4:
        r_lo = max(1.35, r_hi - 0.4)

    allow_flow = bool(lg >= -0.45)
    return Stage2FeasibilityBounds(
        ratio_min=round(r_lo, 3),
        ratio_max=round(r_hi, 3),
        max_pressure_min_bar=round(p_lo, 3),
        max_pressure_max_bar=round(p_hi, 3),
        allow_flow_mode=allow_flow,
    )


def stage2_intent_to_style_prior(
    intent: Stage2IntentPoint,
    *,
    dose_g: float = 18.0,
) -> tuple[BrewStylePrior, float]:
    """Translate a canonical `Stage2IntentPoint` into `(BrewStylePrior, target_yield_hint_g)`."""
    dose = float(np.clip(_require_finite(dose_g, "dose_g"), 8.0, 28.0))
    y_hint = float(np.clip(intent.target_ratio * dose, 15.0, 85.0))
    if intent.flow_mode_bias >= 0.65:
        mode = STYLE_MODE_FLOW
        max_q = float(np.clip(2.0 + 4.5 * intent.flow_mode_bias, 2.0, 7.5))
        min_q = 0.6
        min_p = 0.5 if intent.max_pressure_bar <= 4.5 else 1.0
    elif intent.flow_mode_bias <= 0.25:
        mode = STYLE_MODE_PRESSURE
        max_q = 6.5
        min_q = 0.4
        min_p = 1.0
    else:
        mode = STYLE_MODE_ADAPTIVE
        max_q = 7.0
        min_q = 0.4
        min_p = 0.5 if intent.max_pressure_bar <= 4.5 else 1.0

    sp = BrewStylePrior(
        style_id="stage2_intent",
        min_pressure_bar=min(min_p, max(0.5, intent.max_pressure_bar - 1.0)),
        max_pressure_bar=float(intent.max_pressure_bar),
        min_flow_ml_s=min_q,
        max_flow_ml_s=max_q,
        default_brew_ratio=float(intent.target_ratio),
        primary_pump_mode=mode,
        default_temperature_c=float(intent.temperature_c),
    )
    return sp, y_hint


@dataclass(frozen=True)
class Stage2IntentBOConfig:
    """Configuration for exact 2D / 3D Stage-2 Laplace Preferential BO."""

    use_3d_flow_bias: bool = False
    use_fv_prior_mean: bool = True
    fv_prior_scale: float = 1.0
    timeout_penalty_weight: float = 0.45
    max_allowed_timeout_prob: float = 0.28
    lengthscale: float = 0.42
    signal_variance: float = 1.0
    preference_noise: float = 0.35
    jitter: float = 1e-4
    min_shot2_norm_dist: float = 0.32
    max_shot2_norm_dist: float = 0.55
    candidate_pool_size: int = 240
    acquisition: str = "eubo"  # "eubo", "thompson", or "tr_ucb"
    use_trust_region: bool = False
    tr_init_radius: float = 0.48
    tr_decay: float = 0.70
    tr_min_radius: float = 0.14
    exploit_lock_after_pairs: int = 3

    def __post_init__(self) -> None:
        if self.acquisition not in ("eubo", "thompson", "tr_ucb"):
            raise ValueError(f"unsupported acquisition {self.acquisition!r}")
        if self.lengthscale <= 0.0 or self.signal_variance <= 0.0 or self.preference_noise <= 0.0:
            raise ValueError("GP hyperparameters must be positive")


@dataclass(frozen=True)
class Stage2IntentPair:
    winner_idx: int
    loser_idx: int
    weight: float = 1.0


@dataclass(frozen=True)
class GrindHandoffRecommendation:
    """Signal emitted when Stage-2 preferred taste is clamped against the puck's `G0` feasibility wall."""

    should_suggest: bool
    current_log_g0: float
    recommended_log_g0: float
    delta_log_g0: float
    expected_reward_gain: float
    current_timeout_prob: float
    recommended_timeout_prob: float
    reason: str


def detect_g0_wall_grind_handoff(
    preferred_intent: Stage2IntentPoint,
    *,
    current_log_g0: float,
    dose_g: float,
    fv_surface: FollowerValueSurfaceArtifact | None,
    min_reward_gain: float = 0.12,
    max_step_log_g0: float = 0.55,
) -> GrindHandoffRecommendation:
    """Detect whether the user's Stage-2 preferred style hits the current puck's hydraulic wall.

    Uses the distilled `FollowerValueSurfaceArtifact` `V^{pi*}(log G0, dose, style)` to check whether
    a single targeted grind shift (`delta_log_g0`) materially unlocks taste reward or removes a timeout cliff.
    """
    lg_cur = _require_finite(current_log_g0, "current_log_g0")
    dose = _require_finite(dose_g, "dose_g")
    if fv_surface is None:
        return GrindHandoffRecommendation(
            should_suggest=False,
            current_log_g0=lg_cur,
            recommended_log_g0=lg_cur,
            delta_log_g0=0.0,
            expected_reward_gain=0.0,
            current_timeout_prob=0.0,
            recommended_timeout_prob=0.0,
            reason="follower_value_surface_unavailable",
        )

    sp, _ = stage2_intent_to_style_prior(preferred_intent, dose_g=dose)
    grid = np.linspace(
        max(-1.45, lg_cur - float(max_step_log_g0)),
        min(1.45, lg_cur + float(max_step_log_g0)),
        25,
        dtype=np.float64,
    )
    feats = np.stack(
        [
            build_follower_value_features(
                log_g0=float(g),
                dose_g=dose,
                style_prior=sp,
                history_dim=fv_surface.history_dim,
            )
            for g in grid
        ],
        axis=0,
    )
    cur_feat = build_follower_value_features(
        log_g0=lg_cur,
        dose_g=dose,
        style_prior=sp,
        history_dim=fv_surface.history_dim,
    )[None, :]
    cur_pred = fv_surface.predict_batch(cur_feat)[0]
    preds = fv_surface.predict_batch(feats)

    cur_util = float(cur_pred[0] - 0.45 * cur_pred[2])
    grid_util = preds[:, 0] - 0.45 * preds[:, 2]
    best_i = int(np.argmax(grid_util))
    best_lg = float(grid[best_i])
    gain = float(grid_util[best_i] - cur_util)
    delta = best_lg - lg_cur
    cur_to = float(np.clip(cur_pred[2], 0.0, 1.0))
    best_to = float(np.clip(preds[best_i, 2], 0.0, 1.0))

    should = bool((gain >= float(min_reward_gain) or (cur_to >= 0.30 and best_to <= 0.12)) and abs(delta) >= 0.12)
    direction = "coarser" if delta > 0.0 else "finer"
    reason = (
        f"preferred_style_hits_g0_wall_suggest_{direction}"
        if should
        else "current_grind_already_within_preferred_style_corridor"
    )
    return GrindHandoffRecommendation(
        should_suggest=should,
        current_log_g0=lg_cur,
        recommended_log_g0=best_lg if should else lg_cur,
        delta_log_g0=delta if should else 0.0,
        expected_reward_gain=max(0.0, gain),
        current_timeout_prob=cur_to,
        recommended_timeout_prob=best_to if should else cur_to,
        reason=reason,
    )


class Stage2IntentBO:
    """Compact pure-NumPy 2D/3D Stage-2 Laplace Preferential BO over `G0`-feasible live-profile intent."""

    def __init__(
        self,
        *,
        log_g0: float,
        dose_g: float,
        temperature_c: float = 93.0,
        fv_surface: FollowerValueSurfaceArtifact | None = None,
        config: Stage2IntentBOConfig | None = None,
        seed: int = 17,
    ) -> None:
        self.log_g0 = _require_finite(log_g0, "log_g0")
        self.dose_g = float(np.clip(_require_finite(dose_g, "dose_g"), 8.0, 28.0))
        self.temperature_c = float(np.clip(_require_finite(temperature_c, "temperature_c"), 80.0, 100.0))
        self.fv_surface = fv_surface
        self.cfg = config if config is not None else Stage2IntentBOConfig()
        self.bounds = compute_g0_feasible_intent_bounds(self.log_g0, dose_g=self.dose_g)
        self.dim = 3 if self.cfg.use_3d_flow_bias else 2
        self._rng = np.random.default_rng(seed)

        self.observed_u: list[np.ndarray] = []
        self.observed_intents: list[Stage2IntentPoint] = []
        self.pairs: list[Stage2IntentPair] = []
        self.incumbent_idx: int | None = None

    def update_puck_permeability(self, new_log_g0: float) -> None:
        """Update feasibility bounds after e.g. a `G0`-wall grind handoff."""
        self.log_g0 = _require_finite(new_log_g0, "new_log_g0")
        self.bounds = compute_g0_feasible_intent_bounds(self.log_g0, dose_g=self.dose_g)

    def _u_to_intent(self, u: np.ndarray) -> Stage2IntentPoint:
        u_c = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
        ratio = self.bounds.ratio_min + float(u_c[0]) * (self.bounds.ratio_max - self.bounds.ratio_min)
        max_p = self.bounds.max_pressure_min_bar + float(u_c[1]) * (
            self.bounds.max_pressure_max_bar - self.bounds.max_pressure_min_bar
        )
        if self.dim == 3 and self.bounds.allow_flow_mode:
            fb = float(u_c[2])
        else:
            # Neutral adaptive mode in 2D (keeps the actor free to blend P/Q within max_P).
            fb = 0.45
        return Stage2IntentPoint(
            target_ratio=round(ratio, 3),
            max_pressure_bar=round(max_p, 3),
            flow_mode_bias=round(fb, 3),
            temperature_c=self.temperature_c,
        )

    def _intent_to_u(self, intent: Stage2IntentPoint) -> np.ndarray:
        u0 = (intent.target_ratio - self.bounds.ratio_min) / max(self.bounds.ratio_max - self.bounds.ratio_min, 1e-6)
        u1 = (intent.max_pressure_bar - self.bounds.max_pressure_min_bar) / max(
            self.bounds.max_pressure_max_bar - self.bounds.max_pressure_min_bar, 1e-6
        )
        if self.dim == 3:
            return np.clip(np.asarray([u0, u1, intent.flow_mode_bias], dtype=np.float64), 0.0, 1.0)
        return np.clip(np.asarray([u0, u1], dtype=np.float64), 0.0, 1.0)

    def _prior_mean_and_timeout(self, u_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = u_batch.shape[0]
        if self.fv_surface is None or not self.cfg.use_fv_prior_mean:
            return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        feats = []
        for i in range(n):
            sp, _ = stage2_intent_to_style_prior(self._u_to_intent(u_batch[i]), dose_g=self.dose_g)
            feats.append(
                build_follower_value_features(
                    log_g0=self.log_g0,
                    dose_g=self.dose_g,
                    style_prior=sp,
                    history_dim=self.fv_surface.history_dim,
                )
            )
        preds = self.fv_surface.predict_batch(np.stack(feats, axis=0))
        rewards = preds[:, 0].astype(np.float64)
        timeouts = np.clip(preds[:, 2].astype(np.float64), 0.0, 1.0)
        mean_val = float(self.cfg.fv_prior_scale) * (rewards - float(self.cfg.timeout_penalty_weight) * timeouts)
        return mean_val, timeouts

    def _rbf_kernel(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        diff = x1[:, None, :] - x2[None, :, :]
        sq = np.sum(diff * diff, axis=-1) / max(self.cfg.lengthscale * self.cfg.lengthscale, 1e-6)
        return float(self.cfg.signal_variance) * np.exp(-0.5 * sq)

    def _fit_laplace(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact Newton-Raphson Laplace approximation to the pairwise probit preference GP."""
        x_obs = np.stack(self.observed_u, axis=0)
        n = x_obs.shape[0]
        m_obs, _ = self._prior_mean_and_timeout(x_obs)
        k_mat = self._rbf_kernel(x_obs, x_obs) + float(self.cfg.jitter) * np.eye(n, dtype=np.float64)
        k_inv = np.linalg.inv(k_mat)

        f = m_obs.copy()
        sigma = float(self.cfg.preference_noise)
        inv_s = 1.0 / (math.sqrt(2.0) * sigma)

        for _ in range(25):
            grad_ll = np.zeros(n, dtype=np.float64)
            w_hess = np.zeros((n, n), dtype=np.float64)
            for pr in self.pairs:
                i_w, i_l = pr.winner_idx, pr.loser_idx
                z = float(np.clip((f[i_w] - f[i_l]) * inv_s, -8.0, 8.0))
                cdf = max(float(_norm_cdf(z)), 1e-12)
                pdf = float(_norm_pdf(z))
                ratio = pdf / cdf
                g_pair = float(pr.weight) * inv_s * ratio
                h_pair = float(pr.weight) * (inv_s * inv_s) * max(ratio * (ratio + z), 1e-8)
                grad_ll[i_w] += g_pair
                grad_ll[i_l] -= g_pair
                w_hess[i_w, i_w] += h_pair
                w_hess[i_l, i_l] += h_pair
                w_hess[i_w, i_l] -= h_pair
                w_hess[i_l, i_w] -= h_pair

            grad = grad_ll - k_inv @ (f - m_obs)
            h_neg = k_inv + w_hess + 1e-6 * np.eye(n, dtype=np.float64)
            step = np.linalg.solve(h_neg, grad)
            f = f + np.clip(step, -1.5, 1.5)
            if float(np.linalg.norm(step)) < 1e-6:
                break

        # Final negative log-likelihood Hessian W at f_map
        w_hess = np.zeros((n, n), dtype=np.float64)
        for pr in self.pairs:
            i_w, i_l = pr.winner_idx, pr.loser_idx
            z = float(np.clip((f[i_w] - f[i_l]) * inv_s, -8.0, 8.0))
            cdf = max(float(_norm_cdf(z)), 1e-12)
            pdf = float(_norm_pdf(z))
            ratio = pdf / cdf
            h_pair = float(pr.weight) * (inv_s * inv_s) * max(ratio * (ratio + z), 1e-8)
            w_hess[i_w, i_w] += h_pair
            w_hess[i_l, i_l] += h_pair
            w_hess[i_w, i_l] -= h_pair
            w_hess[i_l, i_w] -= h_pair

        post_cov = np.linalg.inv(k_inv + w_hess + 1e-6 * np.eye(n, dtype=np.float64))
        return x_obs, m_obs, f, post_cov

    def _build_candidate_grid(self) -> np.ndarray:
        """Deterministic Sobol-like structured grid + randomized interior points in [0, 1]^d."""
        if self.dim == 2:
            g0 = np.linspace(0.05, 0.95, 13)
            g1 = np.linspace(0.05, 0.95, 13)
            xx, yy = np.meshgrid(g0, g1, indexing="ij")
            grid = np.stack([xx.ravel(), yy.ravel()], axis=-1)
        else:
            g0 = np.linspace(0.06, 0.94, 7)
            g1 = np.linspace(0.06, 0.94, 7)
            g2 = np.asarray([0.15, 0.45, 0.80], dtype=np.float64) if self.bounds.allow_flow_mode else np.asarray([0.45])
            xx, yy, zz = np.meshgrid(g0, g1, g2, indexing="ij")
            grid = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)
        extra_n = max(0, int(self.cfg.candidate_pool_size) - grid.shape[0])
        if extra_n > 0:
            extra = self._rng.uniform(0.03, 0.97, size=(extra_n, self.dim))
            if self.dim == 3 and not self.bounds.allow_flow_mode:
                extra[:, 2] = 0.45
            grid = np.concatenate([grid, extra], axis=0)
        return grid

    def suggest_next_intent(self) -> Stage2IntentPoint:
        """Propose the next safe, informative Stage-2 live-profile intent."""
        cands = self._build_candidate_grid()
        m_cand, to_cand = self._prior_mean_and_timeout(cands)
        safe_mask = to_cand <= float(self.cfg.max_allowed_timeout_prob)
        if not np.any(safe_mask):
            # Fallback to the lowest-timeout subset so we never choke.
            thresh = float(np.quantile(to_cand, 0.25)) + 1e-6
            safe_mask = to_cand <= thresh
        cands = cands[safe_mask]
        m_cand = m_cand[safe_mask]

        # Shot 1 (0 observations): pick the highest prior-mean safe anchor (or centered balanced point).
        if not self.observed_u:
            if self.fv_surface is not None and self.cfg.use_fv_prior_mean:
                best_i = int(np.argmax(m_cand))
                return self._u_to_intent(cands[best_i])
            mid = np.full(self.dim, 0.5, dtype=np.float64)
            return self._u_to_intent(mid)

        # Shot 2 (1 observation, 0 pairs yet): pick a genuinely contrasting, still high-prior safe probe!
        if not self.pairs:
            u0 = self.observed_u[0]
            dists = np.linalg.norm(cands - u0[None, :], axis=-1)
            if self.cfg.use_trust_region:
                band_mask = (dists >= float(self.cfg.min_shot2_norm_dist)) & (
                    dists <= float(self.cfg.max_shot2_norm_dist)
                )
            else:
                band_mask = dists >= float(self.cfg.min_shot2_norm_dist)
            if np.any(band_mask):
                cands_f = cands[band_mask]
                m_f = m_cand[band_mask]
                dists_f = dists[band_mask]
                # Balance high prior quality with informative separation (avoid extreme corners).
                score = m_f + 0.35 * np.minimum(dists_f, 0.70)
                return self._u_to_intent(cands_f[int(np.argmax(score))])
            return self._u_to_intent(cands[int(np.argmax(dists))])

        # Shot 3+: exact Laplace GP posterior + EUBO / Thompson / Trust-Region UCB against incumbent!
        x_obs, m_obs, f_map, post_cov = self._fit_laplace()
        k_obs = self._rbf_kernel(x_obs, x_obs) + float(self.cfg.jitter) * np.eye(x_obs.shape[0])
        k_inv = np.linalg.inv(k_obs)
        k_star = self._rbf_kernel(cands, x_obs)  # (C, N)
        alpha = k_inv @ (f_map - m_obs)
        mu_c = m_cand + k_star @ alpha

        # Posterior covariance between candidates & incumbent for dueling EUBO / Thompson.
        inc_i = self.incumbent_idx if (self.incumbent_idx is not None and self.incumbent_idx < x_obs.shape[0]) else int(np.argmax(f_map))
        u_inc = x_obs[inc_i]
        k_cross = k_star @ k_inv  # (C, N)
        var_c = np.maximum(
            float(self.cfg.signal_variance)
            - np.sum(k_cross * k_star, axis=-1)
            + np.sum((k_cross @ post_cov) * k_cross, axis=-1),
            1e-6,
        )
        cov_c_inc = k_cross @ post_cov[:, inc_i]
        var_inc = max(float(post_cov[inc_i, inc_i]), 1e-6)
        mu_inc = float(f_map[inc_i])

        n_pairs = len(self.pairs)
        if self.cfg.use_trust_region:
            tr_rad = max(
                float(self.cfg.tr_min_radius),
                float(self.cfg.tr_init_radius) * (float(self.cfg.tr_decay) ** max(0, n_pairs - 1)),
            )
            tr_mask = np.linalg.norm(cands - u_inc[None, :], axis=-1) <= tr_rad
            if np.any(tr_mask):
                cands = cands[tr_mask]
                mu_c = mu_c[tr_mask]
                var_c = var_c[tr_mask]
                cov_c_inc = cov_c_inc[tr_mask]

        # Exclude near-exact duplicates during early exploration; allow exploitation lock-in once converged.
        allow_exploit_lock = self.cfg.use_trust_region and n_pairs >= int(self.cfg.exploit_lock_after_pairs)
        if not allow_exploit_lock:
            d_obs = np.min(np.linalg.norm(cands[:, None, :] - x_obs[None, :, :], axis=-1), axis=-1)
            novel_mask = d_obs >= 0.08
            if np.any(novel_mask):
                cands = cands[novel_mask]
                mu_c = mu_c[novel_mask]
                var_c = var_c[novel_mask]
                cov_c_inc = cov_c_inc[novel_mask]

        if self.cfg.acquisition == "tr_ucb":
            beta_t = max(0.15, 0.95 * (0.60 ** max(0, n_pairs - 1)))
            ucb = mu_c + beta_t * np.sqrt(var_c)
            best_c = int(np.argmax(ucb))
            if allow_exploit_lock and float(mu_c[best_c]) <= mu_inc + 0.02:
                return self.observed_intents[inc_i]
            return self._u_to_intent(cands[best_c])

        if self.cfg.acquisition == "thompson":
            z = self._rng.standard_normal(size=cands.shape[0])
            samples = mu_c + np.sqrt(var_c) * z
            return self._u_to_intent(cands[int(np.argmax(samples))])

        # Expected Utility of Best Option (qEUBO for dueling against incumbent `inc_i`):
        # E[max(f(x), f(x_inc))] = mu_inc + (mu_c - mu_inc)*Phi(delta/s) + s*phi(delta/s)
        var_diff = np.maximum(var_c + var_inc - 2.0 * cov_c_inc, 1e-6)
        s_diff = np.sqrt(var_diff)
        delta = mu_c - mu_inc
        z = delta / s_diff
        eubo = mu_inc + delta * _norm_cdf(z) + s_diff * _norm_pdf(z)
        best_c = int(np.argmax(eubo))
        if allow_exploit_lock and float(mu_c[best_c]) <= mu_inc + 0.02:
            return self.observed_intents[inc_i]
        return self._u_to_intent(cands[best_c])

    def record_observation(self, intent: Stage2IntentPoint) -> int:
        u = self._intent_to_u(intent)
        idx = len(self.observed_u)
        self.observed_u.append(u)
        self.observed_intents.append(intent)
        if self.incumbent_idx is None:
            self.incumbent_idx = idx
        return idx

    def record_comparison(self, new_idx: int, anchor_idx: int, *, new_better: bool, weight: float = 1.0) -> None:
        if new_idx == anchor_idx or new_idx < 0 or anchor_idx < 0:
            raise ValueError("invalid comparison indices")
        if new_idx >= len(self.observed_u) or anchor_idx >= len(self.observed_u):
            raise ValueError("comparison index out of bounds")
        w_i = new_idx if new_better else anchor_idx
        l_i = anchor_idx if new_better else new_idx
        self.pairs.append(Stage2IntentPair(winner_idx=w_i, loser_idx=l_i, weight=float(weight)))
        if new_better:
            self.incumbent_idx = new_idx

    def best_intent(self) -> Stage2IntentPoint | None:
        if not self.observed_intents:
            return None
        if self.incumbent_idx is not None and self.incumbent_idx < len(self.observed_intents):
            return self.observed_intents[self.incumbent_idx]
        return self.observed_intents[-1]
