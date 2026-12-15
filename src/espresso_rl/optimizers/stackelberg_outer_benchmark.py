"""Stackelberg Outer-Loop Benchmark: Baseline 2D CPBO vs. Prior-Mean Stackelberg BO (A) vs. Meta-RL Outer Policy (B).

Architecture (Hexagonal — Optimizers Layer; imports domain & optimizers only, zero adapter imports):
  1. `distill_follower_value_surface(...)`:
     Rolls out the frozen 3-mode NEUBAY Actor (`neubay_actor_v10`) inside `hydraulic_world_model_k100_v3`
     scored by `sequence_reward_tcn_v10_k5` across `(log_g0, dose_g, BrewStylePrior, control_mode)`
     and distills a compact pure-NumPy `FollowerValueSurfaceArtifact` `V^{pi*}`.
  2. `StackelbergPriorMeanBOController` (Candidate A):
     Combines `PuckHydraulicsKalmanFilter` (time-aware random-walk `theta_0` + persistent `beta_g` +
     Huber channeling outlier gate) + Gauss-Hermite `V^{pi*}` prior mean + exact Laplace-approximated
     local residual preference GP so local user preferences ALWAYS override the population prior.
  3. `MetaRLOuterPolicyArtifact` + `train_meta_rl_outer_policy(...)` + `MetaRLOuterController` (Candidate B):
     Compact GRU outer policy trained via PPO/GAE over simulated 8-shot bags (unseen grinders, unknown
     random-walk bean aging, heavy-tailed puck-prep outliers, diverse equipped styles, and mismatched
     user tastes). Outputs physical `(target_log_g0, dose_g)` inverted via Kalman filter + safety bounds.
  4. `Baseline2DCPBOController`:
     Wraps production `ConsecutivePreferentialBayesianOptimizer` in `ControllerMode.NEUBAY_RL` (2D mode).
  5. `run_stackelberg_bag_benchmark(...)`:
     Head-to-head 8-shot bag evaluation across 5 realistic stress regimes + optional live GPU WM verification.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from espresso_rl.domain.cpbo import (
    CPBO_CONFIGURATION_VERSION,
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
from espresso_rl.domain.hydraulic_world_model import (
    DoseSource,
    HydraulicTrainingEpisode,
    WeightSource,
    WORLD_MODEL_PUCK_LOG_G0_RANGE,
)
from espresso_rl.domain.models import FixedCadenceShotSequence, GrinderStepDirection
from espresso_rl.domain.neubay_policy import (
    BeanPreferenceHistory,
    BrewStylePrior,
    NeubayActorArtifact,
    STYLE_MODE_ADAPTIVE,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
    apply_control_mode_override,
    extract_history_pair_tensors_sequence,
)
from espresso_rl.domain.optimization import (
    CONTROL_MODE_ADAPTIVE,
    CONTROL_MODE_FLOW_ONLY,
    CONTROL_MODE_PRESSURE_ONLY,
)
from espresso_rl.domain.preference_reward import PreferenceRewardArtifact
from espresso_rl.domain.puck_hydraulics_kalman import (
    GrinderHydraulicsPrior,
    HydraulicsObservation,
    HydraulicsUpdateDiagnostics,
    KalmanHydraulicsConfig,
    PuckHydraulicsKalmanFilter,
    coarseness_from_grind_step,
)
from espresso_rl.domain.sequence_preference_reward import (
    SequencePreferenceHistory,
    SequencePreferenceRewardEnsembleArtifact,
)
from espresso_rl.domain.stackelberg_follower_value import (
    FOLLOWER_VALUE_BASE_FEAT_DIM,
    FollowerValueSurfaceArtifact,
    build_follower_value_features,
)
from espresso_rl.optimizers.stackelberg_outer_optimizer import StackelbergPriorMeanOptimizer
from espresso_rl.optimizers.cpbo_config import CPBOConfig, MESConfig, PreferenceGPConfig, TrustRegionConfig
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    VectorizedHydraulicGRUEnsemble,
    load_world_model_checkpoint,
)
from espresso_rl.optimizers.model_auditor import actor_from_artifact
from espresso_rl.optimizers.neubay_actor_critic import (
    NeubayClosedLoopSimulator,
    PolicyShotContext,
    RecurrentTanhGaussianActor,
)
from espresso_rl.optimizers.sequence_preference_reward_trainer import GpuSequenceRewardEnsembleScorer

META_RL_OUTER_FORMAT = "espresso_rl_meta_rl_outer_policy_v1"
META_RL_OBS_DIM = 19


def _norm_cdf(x: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    # Abramowitz & Stegun 7.1.26 erf approximation (max err < 1.5e-7, pure NumPy).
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


def _canonical_style_library() -> tuple[tuple[str, BrewStylePrior], ...]:
    lever = BrewStylePrior(
        style_id="declining_lever",
        min_pressure_bar=1.0,
        max_pressure_bar=10.5,
        min_flow_ml_s=0.4,
        max_flow_ml_s=6.5,
        default_brew_ratio=2.3,
        primary_pump_mode=STYLE_MODE_ADAPTIVE,
        default_temperature_c=92.0,
    )
    return (
        ("open_adaptive", BrewStylePrior.open_adaptive()),
        ("forced_pressure_only", apply_control_mode_override(BrewStylePrior.open_adaptive(), CONTROL_MODE_PRESSURE_ONLY)),
        ("forced_flow_only", apply_control_mode_override(BrewStylePrior.open_adaptive(), CONTROL_MODE_FLOW_ONLY)),
        ("classic_9bar", BrewStylePrior.classic_9bar()),
        ("declining_lever", lever),
        ("modern_turbo", BrewStylePrior.modern_turbo()),
        ("soup", BrewStylePrior.soup()),
        ("ristretto", BrewStylePrior.ristretto()),
    )


def _make_stub_episode(
    *,
    dose_g: float,
    temperature_c: float,
    target_yield_g: float,
    log_g0: float,
) -> HydraulicTrainingEpisode:
    """Create a valid minimal episode carrying recipe & initial temperature for `NeubayClosedLoopSimulator`."""
    steps = 12
    p = np.full(steps, 2.0, dtype=np.float32)
    qb = np.full(steps, float(np.clip(math.exp(log_g0) * (2.0 / math.sqrt(3.0)), 0.15, 6.0)), dtype=np.float32)
    qp = qb.copy()
    w = np.cumsum(qb * 0.25).astype(np.float32)
    wp = np.cumsum(qp * 0.25).astype(np.float32) + 20.0
    t = np.full(steps, float(temperature_c), dtype=np.float32)
    valve = np.ones(steps, dtype=np.uint8)
    mode = np.ones(steps, dtype=np.uint8)
    seq = FixedCadenceShotSequence(
        sample_interval_ms=250,
        pressure_bar=p,
        pressure_target_bar=p,
        pump_flow_ml_s=qp,
        pump_flow_target_ml_s=qp,
        beverage_flow_g_s=qb,
        weight_g=w,
        temperature_c=t,
        temperature_target_c=t,
        pump_target_mode=mode,
        valve_open=valve,
    )
    return HydraulicTrainingEpisode(
        episode_id="distill_stub",
        source_adapter="stackelberg_distill",
        sequence=seq,
        water_pumped_ml=wp,
        scale_observed_mask=np.ones(steps, dtype=np.uint8),
        weight_source=WeightSource.SCALE,
        dose_in_g=float(dose_g),
        dose_observed=True,
        dose_source=DoseSource.STRUCTURED,
        terminal_yield_g=float(target_yield_g),
        terminal_yield_observed=True,
        trust_weight=1.0,
    )


# ---------------------------------------------------------------------------
# 1. Follower Value Surface Distillation (PyTorch -> Pure-NumPy Artifact)
# ---------------------------------------------------------------------------


class _FollowerValueMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.silu(self.ln1(self.fc1(x)))
        h2 = F.silu(self.ln2(self.fc2(h1)))
        return self.head(h2)


@dataclass(frozen=True)
class FollowerValueDistillationResult:
    artifact: FollowerValueSurfaceArtifact
    num_points: int
    rollouts_per_point: int
    val_reward_r2: float
    val_reward_mae: float
    val_timeout_brier: float
    val_duration_mae_s: float
    numpy_torch_max_diff: float
    style_optima: dict[str, dict[str, float]]


def _sample_random_style(rng: np.random.Generator) -> BrewStylePrior:
    mode = int(rng.choice([STYLE_MODE_ADAPTIVE, STYLE_MODE_PRESSURE, STYLE_MODE_FLOW]))
    if mode == STYLE_MODE_FLOW and rng.random() < 0.45:
        max_p = float(rng.uniform(2.5, 4.5))
        min_p = float(rng.uniform(0.5, min(1.5, max_p - 1.0)))
        max_q = float(rng.uniform(4.0, 8.0))
        min_q = float(rng.uniform(0.5, 1.8))
        ratio = float(rng.uniform(2.4, 3.8))
    else:
        max_p = float(rng.uniform(4.5, 10.5))
        min_p = float(rng.uniform(0.5, min(2.5, max_p - 1.5)))
        max_q = float(rng.uniform(3.0, 8.0))
        min_q = float(rng.uniform(0.4, 1.5))
        ratio = float(rng.uniform(1.4, 3.4))
    temp = float(rng.uniform(86.0, 96.0))
    return BrewStylePrior(
        style_id="random_corridor",
        min_pressure_bar=min_p,
        max_pressure_bar=max_p,
        min_flow_ml_s=min_q,
        max_flow_ml_s=max_q,
        default_brew_ratio=ratio,
        primary_pump_mode=mode,
        default_temperature_c=temp,
    )


def compute_style_optima_table(
    artifact: FollowerValueSurfaceArtifact,
    *,
    dose_bounds: tuple[float, float] = (16.0, 21.0),
) -> dict[str, dict[str, float]]:
    """Evaluate `V^{pi*}` on a dense `(log_g0, dose_g)` grid for each canonical equipped profile style."""
    lg_grid = np.linspace(-1.4, 1.4, 57, dtype=np.float32)
    dose_grid = np.linspace(dose_bounds[0], dose_bounds[1], 11, dtype=np.float32)
    table: dict[str, dict[str, float]] = {}
    for name, style in _canonical_style_library():
        feats = []
        pairs = []
        for lg in lg_grid:
            for d in dose_grid:
                feats.append(
                    build_follower_value_features(
                        log_g0=float(lg),
                        dose_g=float(d),
                        style_prior=style,
                        history_dim=artifact.history_dim,
                    )
                )
                pairs.append((float(lg), float(d)))
        preds = artifact.predict_batch(np.stack(feats, axis=0))
        # Soft timeout penalty so optimum never sits on a 65s choked cliff.
        utility = preds[:, 0] - 0.35 * preds[:, 2]
        best_idx = int(np.argmax(utility))
        best_lg, best_d = pairs[best_idx]
        table[name] = {
            "opt_log_g0": round(best_lg, 3),
            "opt_dose_g": round(best_d, 2),
            "expected_reward": round(float(preds[best_idx, 0]), 4),
            "reward_std": round(float(preds[best_idx, 1]), 4),
            "timeout_prob": round(float(preds[best_idx, 2]), 3),
            "expected_duration_s": round(float(preds[best_idx, 3]), 1),
        }
    return table


def distill_follower_value_surface(
    *,
    world_model_checkpoint: dict[str, Any],
    actor: NeubayActorArtifact,
    h3_reward: PreferenceRewardArtifact,
    seq_reward: SequencePreferenceRewardEnsembleArtifact,
    device: str = "cpu",
    num_points: int = 1800,
    rollouts_per_point: int = 4,
    batch_size: int = 256,
    hidden_dim: int = 64,
    epochs: int = 350,
    lr: float = 2.5e-3,
    seed: int = 17,
) -> FollowerValueDistillationResult:
    """Distill `V^{pi*}(log_g0, dose_g, style_meta)` from live GPU rollouts of the frozen inner actor."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)

    wm_loaded, _ = load_world_model_checkpoint(world_model_checkpoint, device=str(dev))
    if not isinstance(wm_loaded, VectorizedHydraulicGRUEnsemble):
        raise ValueError("distill_follower_value_surface requires a v2 VectorizedHydraulicGRUEnsemble checkpoint")
    wm_mod = wm_loaded.to(dev).eval()
    seq_scorer = GpuSequenceRewardEnsembleScorer(seq_reward, device=dev)
    actor_mod = actor_from_artifact(actor, device=dev).eval()
    sim = NeubayClosedLoopSimulator(
        wm_mod,
        h3_reward,
        actor.safety_config,
        device=dev,
        sequence_reward_scorer=seq_scorer,
        use_sequence_history_encoder=(actor.history_encoder_type == "sequence_rbrl_a3"),
    )

    canonical_styles = [style for _, style in _canonical_style_library()]
    empty_h3 = BeanPreferenceHistory.empty()
    empty_seq = SequencePreferenceHistory.empty()
    rep_seq_member = seq_reward.representative_member

    # Sample `(log_g0, dose_g, style_prior)` points covering canonical + randomized corridors.
    xs: list[np.ndarray] = []
    specs: list[tuple[float, float, BrewStylePrior]] = []
    for idx in range(num_points):
        if idx < num_points // 2:
            style = canonical_styles[idx % len(canonical_styles)]
        else:
            style = _sample_random_style(rng)
        # Focus density across realistic & extreme espresso permeabilities [-1.45, +1.45].
        lg = float(rng.uniform(-1.45, 1.45))
        dose = float(rng.uniform(14.5, 22.5))
        specs.append((lg, dose, style))
        xs.append(
            build_follower_value_features(
                log_g0=lg,
                dose_g=dose,
                style_prior=style,
                history_dim=0,
            )
        )

    # Expand by `rollouts_per_point` and run batched closed-loop rollouts in GPU chunks.
    total_rollouts = num_points * rollouts_per_point
    all_rewards = np.zeros(total_rollouts, dtype=np.float32)
    all_timeouts = np.zeros(total_rollouts, dtype=np.float32)
    all_durs = np.zeros(total_rollouts, dtype=np.float32)

    empty_pair_feats, empty_pair_lconf, empty_pair_mask = extract_history_pair_tensors_sequence(
        rep_seq_member,
        empty_seq,
        history_encoding_mode=actor.history_encoding_mode,
    )

    for start in range(0, total_rollouts, batch_size):
        end = min(total_rollouts, start + batch_size)
        ctxs: list[PolicyShotContext] = []
        lg_overrides: list[float] = []
        for r_idx in range(start, end):
            pt_idx = r_idx // rollouts_per_point
            lg, dose, style = specs[pt_idx]
            y_hint = style.suggested_yield_g(dose)
            ep = _make_stub_episode(
                dose_g=dose,
                temperature_c=style.default_temperature_c,
                target_yield_g=y_hint,
                log_g0=lg,
            )
            bean_ctx = actor.build_runtime_bean_context_sequence(
                rep_seq_member,
                empty_seq,
                dose_in_g=dose,
                target_yield_hint_g=y_hint,
                roast_level_code=0.0,
                style_prior=style,
            )
            ctxs.append(
                PolicyShotContext(
                    episode_id=f"distill_{r_idx}",
                    user_id="distill",
                    episode=ep,
                    history=empty_h3,
                    bean_context=bean_ctx,
                    roast_level_code=0.0,
                    human_h3_reward=0.0,
                    style_prior=style,
                    target_yield_hint_g=y_hint,
                    hist_pair_feats=empty_pair_feats,
                    hist_pair_log_conf=empty_pair_lconf,
                    hist_pair_mask=empty_pair_mask,
                )
            )
            lg_overrides.append(lg)

        batch = sim.rollout_batch(
            actor_mod,
            ctxs,
            rng=rng,
            deterministic=True,
            puck_log_g0_override=lg_overrides,
        )
        all_rewards[start:end] = batch.h3_rewards.astype(np.float32)
        all_durs[start:end] = batch.shot_times_s.astype(np.float32)
        all_timeouts[start:end] = (batch.shot_times_s >= (actor.safety_config.max_shot_steps * 0.25 - 0.5)).astype(
            np.float32
        )

    rew_mat = all_rewards.reshape(num_points, rollouts_per_point)
    to_mat = all_timeouts.reshape(num_points, rollouts_per_point)
    dur_mat = all_durs.reshape(num_points, rollouts_per_point)

    X = np.stack(xs, axis=0).astype(np.float32)
    y_mean = np.mean(rew_mat, axis=1).astype(np.float32)
    y_std = np.clip(np.std(rew_mat, axis=1) + 0.04, 0.04, 2.0).astype(np.float32)
    y_to = np.mean(to_mat, axis=1).astype(np.float32)
    y_dur = np.mean(dur_mat, axis=1).astype(np.float32)

    perm = rng.permutation(num_points)
    n_val = max(64, int(0.15 * num_points))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    X_tr = torch.from_numpy(X[tr_idx]).to(dev)
    ym_tr = torch.from_numpy(y_mean[tr_idx]).to(dev)
    ys_tr = torch.from_numpy(y_std[tr_idx]).to(dev)
    yto_tr = torch.from_numpy(y_to[tr_idx]).to(dev)
    ydur_tr = torch.from_numpy((y_dur[tr_idx] - 30.0) / 25.0).to(dev)

    X_val = torch.from_numpy(X[val_idx]).to(dev)

    mlp = _FollowerValueMLP(FOLLOWER_VALUE_BASE_FEAT_DIM, hidden_dim).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    for _ in range(epochs):
        opt.zero_grad()
        raw = mlp(X_tr)
        pred_m = raw[:, 0]
        pred_s = 0.02 + F.softplus(raw[:, 1])
        pred_to_logit = raw[:, 2]
        pred_dur_norm = raw[:, 3]
        loss_m = F.smooth_l1_loss(pred_m, ym_tr, beta=0.15)
        loss_s = F.smooth_l1_loss(pred_s, ys_tr, beta=0.10)
        loss_to = F.binary_cross_entropy_with_logits(pred_to_logit, yto_tr)
        loss_dur = F.smooth_l1_loss(pred_dur_norm, ydur_tr, beta=0.15)
        loss = loss_m + 0.35 * loss_s + 0.50 * loss_to + 0.35 * loss_dur
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mlp.parameters(), 2.0)
        opt.step()
        sched.step()

    mlp.eval()
    with torch.no_grad():
        raw_val = mlp(X_val).cpu().numpy()
        torch_val = np.stack(
            [
                raw_val[:, 0],
                0.02 + np.log1p(np.exp(-np.abs(raw_val[:, 1]))) + np.maximum(raw_val[:, 1], 0.0),
                1.0 / (1.0 + np.exp(-np.clip(raw_val[:, 2], -40.0, 40.0))),
                np.clip(30.0 + 25.0 * raw_val[:, 3], 6.0, 65.0),
            ],
            axis=-1,
        ).astype(np.float32)

    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in mlp.state_dict().items()}
    artifact = FollowerValueSurfaceArtifact(
        input_dim=FOLLOWER_VALUE_BASE_FEAT_DIM,
        hidden_dim=hidden_dim,
        history_dim=0,
        fc1_weight=sd["fc1.weight"],
        fc1_bias=sd["fc1.bias"],
        ln1_weight=sd["ln1.weight"],
        ln1_bias=sd["ln1.bias"],
        fc2_weight=sd["fc2.weight"],
        fc2_bias=sd["fc2.bias"],
        ln2_weight=sd["ln2.weight"],
        ln2_bias=sd["ln2.bias"],
        head_weight=sd["head.weight"],
        head_bias=sd["head.bias"],
        metadata={
            "num_points": num_points,
            "rollouts_per_point": rollouts_per_point,
            "seed": seed,
        },
    )
    np_val = artifact.predict_batch(X[val_idx])
    max_diff = float(np.max(np.abs(np_val - torch_val)))

    ym_v = y_mean[val_idx]
    ss_res = float(np.sum((np_val[:, 0] - ym_v) ** 2))
    ss_tot = float(np.sum((ym_v - np.mean(ym_v)) ** 2)) + 1e-9
    val_r2 = 1.0 - ss_res / ss_tot
    val_mae = float(np.mean(np.abs(np_val[:, 0] - ym_v)))
    val_brier = float(np.mean((np_val[:, 2] - y_to[val_idx]) ** 2))
    val_dur_mae = float(np.mean(np.abs(np_val[:, 3] - y_dur[val_idx])))
    style_optima = compute_style_optima_table(artifact)

    artifact = replace(
        artifact,
        metadata={
            **artifact.metadata,
            "val_reward_r2": round(val_r2, 4),
            "val_reward_mae": round(val_mae, 4),
            "val_timeout_brier": round(val_brier, 4),
            "val_duration_mae_s": round(val_dur_mae, 2),
            "style_optima": style_optima,
        },
    )
    return FollowerValueDistillationResult(
        artifact=artifact,
        num_points=num_points,
        rollouts_per_point=rollouts_per_point,
        val_reward_r2=val_r2,
        val_reward_mae=val_mae,
        val_timeout_brier=val_brier,
        val_duration_mae_s=val_dur_mae,
        numpy_torch_max_diff=max_diff,
        style_optima=style_optima,
    )


# ---------------------------------------------------------------------------
# 2. Simulated 8-Shot Coffee Bag Environment (With 5 Stress Regimes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BagScenario:
    """One complete multi-shot coffee bag dial-in problem."""

    scenario_id: str
    regime: str
    style_name: str
    style_prior: BrewStylePrior
    step_direction: GrinderStepDirection
    grind_min: float
    grind_max: float
    grind_resolution: float
    dose_min: float
    dose_max: float
    dose_resolution: float
    start_grind: float
    start_dose: float
    # Hidden ground-truth grinder / bean / user parameters (never visible to optimizers):
    true_theta0: float
    true_beta_g: float
    true_beta_d: float
    prior_beta_g_hint: float | None  # optional rough user micron hint (or None = uncalibrated!)
    drift_per_day: float
    daily_random_walk_std: float
    shot_dt_days: tuple[float, ...]
    prep_noise_std: float
    outlier_prob: float
    taste_log_g_shift: float  # local user personal shift away from population V^{pi*}!
    taste_dose_pref: float | None
    taste_dose_weight: float
    taste_noise_std: float
    jnd_gamma: float
    seed: int


@dataclass(frozen=True)
class BagShotOutcome:
    shot_index: int
    grind_step: float
    dose_g: float
    timestamp_s: float
    true_clean_log_g0: float
    realized_log_g0: float
    observed_log_g0: float
    is_true_outlier: bool
    true_clean_utility: float
    realized_utility: float
    timeout_prob: float
    expected_duration_s: float
    comparison_label: PreferenceLabel | None  # None on Shot 0


class SimulatedBagEnvironment:
    """Deterministic multi-shot bag simulator grounded in the distilled v10 Follower Value Surface."""

    def __init__(
        self,
        scenario: BagScenario,
        follower_value: FollowerValueSurfaceArtifact,
    ) -> None:
        self.scenario = scenario
        self.fv = follower_value
        self._rng = np.random.default_rng(scenario.seed)
        self._theta0_t = float(scenario.true_theta0)
        self._timestamp_s = 1_700_000_000.0
        self._start_coarseness = coarseness_from_grind_step(scenario.start_grind, scenario.step_direction)
        self._shot_idx = 0
        self._incumbent: BagShotOutcome | None = None
        self.oracle_utility, self.oracle_grind, self.oracle_dose = self._compute_oracle_at_theta(
            self._theta0_t
        )

    def _evaluate_user_utility(self, log_g0: float, dose_g: float) -> tuple[float, float, float]:
        sc = self.scenario
        # User's personal taste curve = V^{pi*}(log_g0 - taste_shift, dose) - optional dose pref.
        lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
        shifted_lg = float(np.clip(log_g0 - sc.taste_log_g_shift, lo_g, hi_g))
        pred = self.fv.predict(log_g0=shifted_lg, dose_g=dose_g, style_prior=sc.style_prior)
        util = pred.expected_reward - 0.35 * pred.timeout_prob
        if sc.taste_dose_pref is not None and sc.taste_dose_weight > 0.0:
            util -= sc.taste_dose_weight * ((dose_g - sc.taste_dose_pref) / 2.0) ** 2
        return float(util), float(pred.timeout_prob), float(pred.expected_duration_s)

    def _compute_oracle_at_theta(self, theta0: float) -> tuple[float, float, float]:
        sc = self.scenario
        g_vals = np.linspace(sc.grind_min, sc.grind_max, 41, dtype=np.float64)
        d_vals = np.linspace(sc.dose_min, sc.dose_max, 9, dtype=np.float64)
        gg, dd = np.meshgrid(g_vals, d_vals, indexing="ij")
        g_flat = gg.reshape(-1)
        d_flat = dd.reshape(-1)
        sign_c = 1.0 if sc.step_direction == GrinderStepDirection.HIGHER_IS_COARSER else -1.0
        c_flat = sign_c * g_flat - self._start_coarseness
        lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
        lg_flat = np.clip(theta0 + sc.true_beta_g * c_flat - sc.true_beta_d * (d_flat - 18.0), lo_g, hi_g)
        shifted_lg = np.clip(lg_flat - sc.taste_log_g_shift, lo_g, hi_g)

        s0, s1, s2, s3 = sc.style_prior.style_meta_features()
        yield_hints = np.clip(d_flat * float(sc.style_prior.default_brew_ratio), 15.0, 85.0)
        ratios = np.clip(yield_hints / np.maximum(d_flat, 1.0), 0.8, 6.0)
        temp_norm = (float(sc.style_prior.default_temperature_c) - 92.0) / 6.0
        n = g_flat.shape[0]
        feats = np.empty((n, FOLLOWER_VALUE_BASE_FEAT_DIM), dtype=np.float32)
        feats[:, 0] = (shifted_lg / 2.0).astype(np.float32)
        feats[:, 1] = ((d_flat - 18.0) / 4.0).astype(np.float32)
        feats[:, 2] = ((ratios - 2.2) / 1.0).astype(np.float32)
        feats[:, 3] = temp_norm
        feats[:, 4] = s0
        feats[:, 5] = s1
        feats[:, 6] = s2
        feats[:, 7] = s3
        preds = self.fv.predict_batch(feats).astype(np.float64)
        utils = preds[:, 0] - 0.35 * preds[:, 2]
        if sc.taste_dose_pref is not None and sc.taste_dose_weight > 0.0:
            utils = utils - sc.taste_dose_weight * ((d_flat - sc.taste_dose_pref) / 2.0) ** 2
        best_idx = int(np.argmax(utils))
        return float(utils[best_idx]), float(g_flat[best_idx]), float(d_flat[best_idx])

    def current_oracle_utility(self) -> float:
        u, _, _ = self._compute_oracle_at_theta(self._theta0_t)
        return u

    def step(self, grind_step: float, dose_g: float) -> BagShotOutcome:
        sc = self.scenario
        g = float(np.clip(grind_step, sc.grind_min, sc.grind_max))
        d = float(np.clip(dose_g, sc.dose_min, sc.dose_max))

        if self._shot_idx > 0:
            dt_days = float(sc.shot_dt_days[min(self._shot_idx - 1, len(sc.shot_dt_days) - 1)])
            self._timestamp_s += dt_days * 86400.0
            drift = sc.drift_per_day * dt_days + float(
                self._rng.normal(0.0, sc.daily_random_walk_std * math.sqrt(max(0.0, dt_days)))
            )
            self._theta0_t += drift

        c = coarseness_from_grind_step(g, sc.step_direction) - self._start_coarseness
        clean_lg = self._theta0_t + sc.true_beta_g * c - sc.true_beta_d * (d - 18.0)
        lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
        clean_lg = float(np.clip(clean_lg, lo_g, hi_g))

        # Shot-to-shot puck prep noise + heavy-tailed channeling outliers.
        prep_eps = float(self._rng.normal(0.0, sc.prep_noise_std))
        is_outlier = False
        if self._shot_idx > 0 and sc.outlier_prob > 0.0 and float(self._rng.random()) < sc.outlier_prob:
            is_outlier = True
            prep_eps += float(self._rng.uniform(0.55, 0.95))

        realized_lg = float(np.clip(clean_lg + prep_eps, lo_g, hi_g))
        obs_lg = float(np.clip(realized_lg + float(self._rng.normal(0.0, 0.04)), lo_g, hi_g))

        clean_u, _, _ = self._evaluate_user_utility(clean_lg, d)
        real_u, to_p, dur_s = self._evaluate_user_utility(realized_lg, d)

        comp_label: PreferenceLabel | None = None
        if self._incumbent is None:
            self._incumbent = None  # assigned below
        else:
            # 3-outcome JND noisy human taste comparison between realized shots.
            diff = (real_u - self._incumbent.realized_utility) + float(
                self._rng.normal(0.0, sc.taste_noise_std)
            )
            if diff > sc.jnd_gamma:
                comp_label = PreferenceLabel.NEW_BETTER
            elif diff < -sc.jnd_gamma:
                comp_label = PreferenceLabel.ANCHOR_BETTER
            else:
                comp_label = PreferenceLabel.TIE

        outcome = BagShotOutcome(
            shot_index=self._shot_idx,
            grind_step=g,
            dose_g=d,
            timestamp_s=self._timestamp_s,
            true_clean_log_g0=clean_lg,
            realized_log_g0=realized_lg,
            observed_log_g0=obs_lg,
            is_true_outlier=is_outlier,
            true_clean_utility=clean_u,
            realized_utility=real_u,
            timeout_prob=to_p,
            expected_duration_s=dur_s,
            comparison_label=comp_label,
        )
        if self._incumbent is None or comp_label == PreferenceLabel.NEW_BETTER:
            self._incumbent = outcome
        self._shot_idx += 1
        return outcome


def generate_bag_scenarios(
    *,
    num_per_regime: int = 16,
    seed: int = 2026,
    shots_per_bag: int = 8,
    follower_value: FollowerValueSurfaceArtifact | None = None,
    style_optima: Mapping[str, Mapping[str, float]] | None = None,
) -> list[BagScenario]:
    """Build deterministic multi-regime unseen coffee bag scenarios for fair head-to-head benchmarking."""
    rng = np.random.default_rng(seed)
    styles = _canonical_style_library()
    style_opts = (
        dict(style_optima)
        if style_optima is not None
        else (compute_style_optima_table(follower_value) if follower_value is not None else {})
    )

    regimes = (
        "1_standard_multi_style",
        "2_mismatched_local_taste",
        "3_bean_aging_drift",
        "4_puck_prep_outliers",
        "5_extreme_uncalibrated_grinders",
    )
    scenarios: list[BagScenario] = []
    for regime in regimes:
        for i in range(num_per_regime):
            style_name, style_prior = styles[(i + len(scenarios)) % len(styles)]
            direction = (
                GrinderStepDirection.HIGHER_IS_COARSER
                if (i % 2 == 0)
                else GrinderStepDirection.HIGHER_IS_FINER
            )
            dose_center = float(rng.choice([17.5, 18.0, 19.0, 20.0]))
            dose_min = max(14.0, dose_center - 2.0)
            dose_max = min(23.0, dose_center + 2.0)
            start_dose = float(np.clip(dose_center + rng.uniform(-1.0, 1.0), dose_min, dose_max))

            if regime == "5_extreme_uncalibrated_grinders":
                true_beta_g = float(np.exp(rng.uniform(math.log(0.025), math.log(0.32))))
                prior_hint = None  # completely uncalibrated!
                grind_radius = 12.0 if true_beta_g < 0.08 else 8.0
            else:
                true_beta_g = float(np.exp(rng.uniform(math.log(0.045), math.log(0.18))))
                prior_hint = None if (i % 2 == 0) else float(true_beta_g * rng.uniform(0.65, 1.45))
                grind_radius = 10.0

            true_beta_d = float(rng.uniform(0.05, 0.11))
            opt_lg = float(style_opts.get(style_name, {}).get("opt_log_g0", -0.15))
            # Start realistically off-target (either choked finer or gushing coarser by 0.45..0.95 logG!).
            sign = 1.0 if rng.random() < 0.5 else -1.0
            offset = sign * float(rng.uniform(0.45, 0.95))
            # Ensure target lies comfortably inside `[grind_min, grind_max]`.
            max_reachable = 0.72 * grind_radius * true_beta_g
            offset = float(np.clip(offset, -max_reachable, max_reachable))
            true_theta0 = float(np.clip(opt_lg + offset, -1.25, 1.25))

            taste_shift = 0.0
            taste_dose_pref: float | None = None
            taste_dose_w = 0.0
            if regime == "2_mismatched_local_taste":
                # Deliberately make user's personal sweet spot disagree with population V^{pi*}!
                t_sign = 1.0 if (i % 2 == 0) else -1.0
                taste_shift = t_sign * float(rng.uniform(0.28, 0.48))
                taste_dose_pref = float(dose_min + (0.2 if t_sign > 0 else 0.8) * (dose_max - dose_min))
                taste_dose_w = 0.14

            if regime == "3_bean_aging_drift":
                dt_days = tuple(float(rng.uniform(0.5, 3.0)) for _ in range(shots_per_bag))
                # Unknown mix: some bags degas fast (+0.055/day), some frozen (0.0), some humid (-0.02/day).
                drift_per_day = float(rng.choice([0.055, 0.035, 0.0, -0.02]))
                rw_std = 0.05
            else:
                dt_days = tuple(float(rng.uniform(0.01, 0.5)) for _ in range(shots_per_bag))
                drift_per_day = 0.008
                rw_std = 0.015

            outlier_prob = 0.28 if regime == "4_puck_prep_outliers" else 0.04
            prep_noise = 0.10 if regime == "4_puck_prep_outliers" else 0.075

            scenarios.append(
                BagScenario(
                    scenario_id=f"{regime}_{i:02d}_{style_name}",
                    regime=regime,
                    style_name=style_name,
                    style_prior=style_prior,
                    step_direction=direction,
                    grind_min=-grind_radius,
                    grind_max=grind_radius,
                    grind_resolution=0.25,
                    dose_min=dose_min,
                    dose_max=dose_max,
                    dose_resolution=0.2,
                    start_grind=0.0,
                    start_dose=round(start_dose, 1),
                    true_theta0=true_theta0,
                    true_beta_g=true_beta_g,
                    true_beta_d=true_beta_d,
                    prior_beta_g_hint=prior_hint,
                    drift_per_day=drift_per_day,
                    daily_random_walk_std=rw_std,
                    shot_dt_days=dt_days,
                    prep_noise_std=prep_noise,
                    outlier_prob=outlier_prob,
                    taste_log_g_shift=taste_shift,
                    taste_dose_pref=taste_dose_pref,
                    taste_dose_weight=taste_dose_w,
                    taste_noise_std=0.06,
                    jnd_gamma=0.045,
                    seed=int(rng.integers(1, 2**31 - 1)),
                )
            )
    return scenarios


# ---------------------------------------------------------------------------
# 3. Baseline Controller: Production 2D CPBO (`ZeroMean` + `MonotonicConductanceModel`)
# ---------------------------------------------------------------------------


class Baseline2DCPBOController:
    """Production 2D `ConsecutivePreferentialBayesianOptimizer` (`ControllerMode.NEUBAY_RL`)."""

    def __init__(self, scenario: BagScenario) -> None:
        self.sc = scenario
        self.run_id = f"bench_{scenario.scenario_id}"
        self.space = RecipeSpace(
            grind=RecipeParameter("grind_size", scenario.grind_min, scenario.grind_max, scenario.grind_resolution, "steps"),
            dose=RecipeParameter("dose_g", scenario.dose_min, scenario.dose_max, scenario.dose_resolution, "g"),
            target_output=RecipeParameter("target_output_g", 20.0, 80.0, 1.0, "g"),
            grinder_step_direction=scenario.step_direction,
        )
        self.locked_yield = float(
            np.clip(scenario.style_prior.suggested_yield_g(scenario.start_dose), 20.0, 80.0)
        )
        cfg = CPBOConfig(
            model=PreferenceGPConfig(fit_steps=60, likelihood_samples=256, early_stopping_patience=25),
            acquisition=MESConfig(
                sobol_candidate_count=128,
                local_candidate_count=32,
                posterior_max_function_samples=256,
                gumbel_maximum_samples=2048,
                maximum_value_bins=16,
                truncated_samples_per_bin=256,
            ),
            trust_region=TrustRegionConfig.safe_wide_search(
                max_grind_step_per_shot=max(3.0, 0.25 * (scenario.grind_max - scenario.grind_min)),
                max_dose_step_per_shot_g=1.0,
                initial_length=0.45,
            ),
        )
        self.config_version = cfg.effective_configuration_version
        self.run = OptimizationRun(
            run_id=self.run_id,
            context=OptimizationRunContext(
                install_id="bench",
                machine_id="bench_machine",
                bean_context_id=scenario.scenario_id,
                grinder_context_id="bench_grinder",
                profile_id=scenario.style_name,
                controller_mode=ControllerMode.NEUBAY_RL,
                style_prior=scenario.style_prior,
            ),
            comparison_mode=ComparisonMode.BEST_INCUMBENT,
            recipe_space=self.space,
            created_at=1_700_000_000,
            configuration_version=self.config_version,
        )
        self.cpbo = StackelbergPriorMeanOptimizer(cfg, follower_value=None)
        self.recipes: list[RecipePoint] = []
        self.shots: list[PreferenceShot] = []
        self.comparisons: list[PreferenceComparison] = []
        self.state: OptimizerState | None = None

    def observe(self, outcome: BagShotOutcome) -> None:
        now = int(outcome.timestamp_s)
        rec = RecipePoint.observe(
            self.run_id,
            self.space,
            outcome.grind_step,
            outcome.dose_g,
            self.locked_yield,
            created_at=now,
        )
        if not any(r.recipe_id == rec.recipe_id for r in self.recipes):
            self.recipes.append(rec)
        shot_id = f"shot_{outcome.shot_index}"
        # Map Darcy-Forchheimer logG0 -> effective conductance for CPBO's existing hydraulic prior.
        obs_g = float(np.clip(math.exp(outcome.observed_log_g0), 0.03, 9.5))
        shot = PreferenceShot(
            shot_id=shot_id,
            recipe_id=rec.recipe_id,
            optimization_run_id=self.run_id,
            sequence_number=outcome.shot_index + 1,
            started_at=now,
            completed_at=now + 30,
            status=PhysicalShotStatus.VALID,
            telemetry_available=True,
            metadata={"observed_conductance": obs_g},
        )
        self.shots.append(shot)

        if self.state is None:
            self.state = OptimizerState(
                optimization_run_id=self.run_id,
                previous_valid_shot_id=shot_id,
                incumbent_shot_id=shot_id,
                iteration=1,
                trust_region_state=TrustRegionState(center=rec.normalized_x, length=0.45),
                model_checkpoint=None,
                trace_model_checkpoint=None,
                random_seed=self.sc.seed % 100000,
                configuration_version=self.config_version,
                updated_at=now,
            )
            return

        anchor_id = self.state.incumbent_shot_id or self.shots[0].shot_id
        label = outcome.comparison_label or PreferenceLabel.TIE
        self.comparisons.append(
            PreferenceComparison(
                comparison_id=f"cmp_{outcome.shot_index}",
                optimization_run_id=self.run_id,
                new_shot_id=shot_id,
                anchor_shot_id=anchor_id,
                label=label,
                comparison_mode=ComparisonMode.BEST_INCUMBENT,
                created_at=now + 35,
            )
        )
        new_incumbent = shot_id if label == PreferenceLabel.NEW_BETTER else anchor_id
        new_center = rec.normalized_x if label == PreferenceLabel.NEW_BETTER else self.state.trust_region_state.center
        tr = self.cpbo.update_trust_region_state(
            self.state.trust_region_state,
            label,
            candidate_center=rec.normalized_x,
        )
        if tr.locally_converged:
            tr = self.cpbo.resume_trust_region_state(
                tr,
                center=tr.center,
                after_comparison_id=f"cmp_{outcome.shot_index}",
                incumbent_shot_id=new_incumbent,
                created_at=now + 35,
            )
        self.state = replace(
            self.state,
            previous_valid_shot_id=shot_id,
            incumbent_shot_id=new_incumbent,
            iteration=self.state.iteration + 1,
            trust_region_state=tr,
            pending_recipe_id=None,
            pending_anchor_shot_id=None,
            pending_shot_id=None,
            updated_at=now + 35,
        )

    def suggest_next(self) -> tuple[float, float]:
        assert self.state is not None
        # Shot 1 -> Shot 2 (0 comparisons): use CPBO's existing monotonic hydraulic prior if informative,
        # else take a standard safe exploration step inside the trust region.
        if not self.comparisons:
            last = self.shots[-1]
            last_rec = next(r for r in self.recipes if r.recipe_id == last.recipe_id)
            from espresso_rl.domain.cpbo_hydraulic_prior import (
                ConductanceObservation,
                MonotonicConductanceModel,
                derive_profile_hydraulic_target,
            )

            target = derive_profile_hydraulic_target(self.sc.style_prior, dose_g=last_rec.dose_g)
            if target.is_informative:
                g_span = max(self.space.grind.physical_max - self.space.grind.physical_min, 1e-6)
                coarser = (1.0 - last_rec.normalized_x[0]) * g_span
                obs_g = float(last.metadata.get("observed_conductance", 0.55))
                model = MonotonicConductanceModel.fit(
                    [ConductanceObservation(coarser_steps=coarser, dose_g=last_rec.dose_g, conductance=obs_g)],
                )
                cand_g = np.linspace(self.sc.grind_min, self.sc.grind_max, 41)
                cand_norm = np.array([self.space.grind.normalize(float(v)) for v in cand_g])
                cand_coarser = (1.0 - cand_norm) * g_span
                u = model.prior_utility_mean(
                    cand_coarser,
                    np.full_like(cand_coarser, last_rec.dose_g),
                    target=target,
                    comparison_count=0,
                )
                step_cap = 0.25 * g_span
                mask = np.abs(cand_g - last_rec.grind_size) <= step_cap + 1e-6
                best_g = float(cand_g[mask][int(np.argmax(u[mask]))])
                return best_g, float(last_rec.dose_g)
            # Uninformative (e.g. open_adaptive): standard small probe step.
            step = 1.5 if last_rec.grind_size <= 0.0 else -1.5
            return float(np.clip(last_rec.grind_size + step, self.sc.grind_min, self.sc.grind_max)), float(last_rec.dose_g)

        try:
            comp = self.cpbo.suggest(
                run=self.run,
                recipes=self.recipes,
                shots=self.shots,
                comparisons=self.comparisons,
                state=self.state,
                now=self.state.updated_at + 10,
            )
            self.state = replace(
                self.state,
                model_checkpoint=comp.model_checkpoint,
                trace_model_checkpoint=comp.trace_model_checkpoint,
            )
            return float(comp.suggestion.recipe.grind_size), float(comp.suggestion.recipe.dose_g)
        except FloatingPointError:
            # Rare MES Monte Carlo degeneracy: fall back to current incumbent safely.
            anc_id = self.state.incumbent_shot_id or self.shots[-1].shot_id
            anc_shot = next(s for s in self.shots if s.shot_id == anc_id)
            anc_rec = next(r for r in self.recipes if r.recipe_id == anc_shot.recipe_id)
            return float(anc_rec.grind_size), float(anc_rec.dose_g)


# ---------------------------------------------------------------------------
# 4. Candidate A: Kalman Hydraulics + V^{pi*} Prior-Mean Stackelberg Residual GP
# ---------------------------------------------------------------------------


def _fit_laplace_residual_preference_gp(
    *,
    obs_coords: np.ndarray,             # (N, 2) normalized [log_g0 / 0.45, (dose - 18) / 2.0]
    prior_means: np.ndarray,            # (N,) prior V^{pi*} at each observed shot
    pairs: Sequence[tuple[int, int, PreferenceLabel, float]],  # (new_idx, anchor_idx, label, weight)
    lengthscales: tuple[float, float] = (0.75, 1.35),
    signal_var: float = 0.45,
    noise_sigma: float = 0.16,
    jnd_gamma: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Newton-Laplace posterior for local taste residual `delta_f ~ GP(0, K)` under 3-outcome Probit+JND.

    Total utility `f(x) = m_prior(x) + delta_f(x)`.
    Returns `(K_inv_delta_f, K_plus_W_inv, L_chol)` for closed-form posterior mean & variance at any candidate.
    """
    n = obs_coords.shape[0]
    ls = np.asarray(lengthscales, dtype=np.float64).reshape(1, 1, 2)
    diff = (obs_coords[:, None, :] - obs_coords[None, :, :]) / ls
    K = signal_var * np.exp(-0.5 * np.sum(diff * diff, axis=-1)) + 1e-5 * np.eye(n, dtype=np.float64)
    K_inv = np.linalg.inv(K)

    if not pairs:
        return np.zeros(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64), K

    delta = np.zeros(n, dtype=np.float64)
    inv_sig = 1.0 / max(0.05, math.sqrt(2.0) * noise_sigma)

    for _ in range(18):
        grad = -K_inv @ delta
        H = K_inv.copy()
        for idx_new, idx_anc, label, weight in pairs:
            if weight <= 1e-4:
                continue
            d = (prior_means[idx_new] + delta[idx_new]) - (prior_means[idx_anc] + delta[idx_anc])
            if label == PreferenceLabel.NEW_BETTER:
                z = (d - jnd_gamma) * inv_sig
                cdf = float(np.clip(_norm_cdf(z), 1e-9, 1.0))
                pdf = float(_norm_pdf(z))
                ratio = pdf / cdf
                g_d = weight * inv_sig * ratio
                h_d = weight * (inv_sig ** 2) * ratio * (ratio + z)
            elif label == PreferenceLabel.ANCHOR_BETTER:
                z = (-d - jnd_gamma) * inv_sig
                cdf = float(np.clip(_norm_cdf(z), 1e-9, 1.0))
                pdf = float(_norm_pdf(z))
                ratio = pdf / cdf
                g_d = -weight * inv_sig * ratio
                h_d = weight * (inv_sig ** 2) * ratio * (ratio + z)
            else:
                # TIE: P(|d + eps| <= gamma) = Phi((gamma - d)/s) - Phi((-gamma - d)/s)
                z1 = (jnd_gamma - d) * inv_sig
                z2 = (-jnd_gamma - d) * inv_sig
                p1 = float(_norm_pdf(z1))
                p2 = float(_norm_pdf(z2))
                prob = max(1e-9, float(_norm_cdf(z1) - _norm_cdf(z2)))
                g_d = weight * inv_sig * (p2 - p1) / prob
                # Exact negative second derivative of log(Phi(z1) - Phi(z2)) wrt d (guaranteed >= 0).
                num2 = (z1 * p1 - z2 * p2) / prob
                h_d = weight * (inv_sig ** 2) * max(0.0, num2 + ((p2 - p1) / prob) ** 2)

            grad[idx_new] += g_d
            grad[idx_anc] -= g_d
            H[idx_new, idx_new] += h_d
            H[idx_anc, idx_anc] += h_d
            H[idx_new, idx_anc] -= h_d
            H[idx_anc, idx_new] -= h_d

        # Damped Newton step for guaranteed global convergence (log-concave objective!).
        H_reg = H + 1e-5 * np.eye(n, dtype=np.float64)
        step = np.linalg.solve(H_reg, grad)
        step_norm = float(np.linalg.norm(step))
        if step_norm > 1.5:
            step *= 1.5 / step_norm
        delta = delta + step
        if step_norm < 1e-5:
            break

    # Compute precision matrix W = H - K_inv and (K + W^{-1})^{-1} via Woodbury stably:
    # Posterior cov at query X*: K** - K* (K + W^{-1})^{-1} K*^T = K** - K* (K_inv - H^{-1}) K*^T ...
    # Actually even cleaner directly from H = K_inv + W:
    #   H^{-1} = (K_inv + W)^{-1}, and delta_post_cov(x*) = k** - k*^T (K_inv - K_inv H^{-1} K_inv) k*
    H_inv = np.linalg.inv(H + 1e-5 * np.eye(n, dtype=np.float64))
    M_cov = K_inv - K_inv @ H_inv @ K_inv
    M_cov = 0.5 * (M_cov + M_cov.T)
    alpha = K_inv @ delta
    return alpha, M_cov, K


class StackelbergPriorMeanBOController:
    """Candidate A: Time-Aware Robust Kalman Hydraulics + `V^{pi*}` Prior Mean + Local Residual Preference GP."""

    def __init__(
        self,
        scenario: BagScenario,
        follower_value: FollowerValueSurfaceArtifact,
        *,
        grinder_prior: GrinderHydraulicsPrior | None = None,
        explore_beta: float = 0.65,
    ) -> None:
        self.sc = scenario
        self.fv = follower_value
        self.explore_beta = float(explore_beta)
        if grinder_prior is None:
            if scenario.prior_beta_g_hint is not None:
                grinder_prior = GrinderHydraulicsPrior(
                    beta_g_mean=scenario.prior_beta_g_hint,
                    beta_g_std=max(0.04, 0.55 * scenario.prior_beta_g_hint),
                )
            else:
                grinder_prior = GrinderHydraulicsPrior(beta_g_mean=0.085, beta_g_std=0.09)
        self.kf = PuckHydraulicsKalmanFilter(
            step_direction=scenario.step_direction,
            grinder_prior=grinder_prior,
            config=KalmanHydraulicsConfig(reference_dose_g=18.0),
            reference_grind_step=scenario.start_grind,
        )
        self.outcomes: list[BagShotOutcome] = []
        self.diags: list[HydraulicsUpdateDiagnostics] = []
        self.pairs: list[tuple[int, int, PreferenceLabel, float]] = []
        self.incumbent_idx: int = 0

    def observe(self, outcome: BagShotOutcome) -> HydraulicsUpdateDiagnostics:
        diag = self.kf.update(
            HydraulicsObservation(
                grind_step=outcome.grind_step,
                dose_g=outcome.dose_g,
                observed_log_g0=outcome.observed_log_g0,
                timestamp_s=outcome.timestamp_s,
            )
        )
        idx = len(self.outcomes)
        self.outcomes.append(outcome)
        self.diags.append(diag)

        if idx > 0 and outcome.comparison_label is not None:
            # Downweight comparisons involving a flagged puck-prep outlier so channeling doesn't corrupt taste!
            anc_diag = self.diags[self.incumbent_idx]
            pair_w = min(diag.huber_weight, anc_diag.huber_weight)
            if diag.is_prep_outlier or anc_diag.is_prep_outlier:
                pair_w *= 0.25
            self.pairs.append((idx, self.incumbent_idx, outcome.comparison_label, float(pair_w)))
            if outcome.comparison_label == PreferenceLabel.NEW_BETTER and not diag.is_prep_outlier:
                self.incumbent_idx = idx
            elif outcome.comparison_label == PreferenceLabel.NEW_BETTER and diag.is_prep_outlier:
                # Even if an outlier somehow tasted good, only promote cautiously if Huber weight isn't extreme.
                if diag.huber_weight >= 0.55:
                    self.incumbent_idx = idx
        return diag

    def _prior_mean_and_risk(self, mean_lg: float, std_lg: float, dose_g: float) -> float:
        pred = self.fv.expected_value_under_gaussian_log_g0(
            mean_log_g0=mean_lg,
            std_log_g0=std_lg,
            dose_g=dose_g,
            style_prior=self.sc.style_prior,
        )
        return float(pred.expected_reward - 0.35 * pred.timeout_prob)

    def suggest_next(self) -> tuple[float, float]:
        sc = self.sc
        inc = self.outcomes[self.incumbent_idx]
        last = self.outcomes[-1]
        g_span = sc.grind_max - sc.grind_min
        max_step = (0.35 if self.kf.slope_calibrated else 0.25) * g_span

        # Candidate grid strictly inside basket + step bounds around incumbent (plus full safe reach on early shots).
        lo_g = max(sc.grind_min, inc.grind_step - max_step)
        hi_g = min(sc.grind_max, inc.grind_step + max_step)
        g_grid = np.linspace(lo_g, hi_g, 33)
        d_grid = np.linspace(sc.dose_min, sc.dose_max, 9)

        # Build observed coordinates & prior means for the local residual preference GP.
        obs_coords = np.array(
            [[o.observed_log_g0 / 0.45, (o.dose_g - 18.0) / 2.0] for o in self.outcomes],
            dtype=np.float64,
        )
        obs_priors = np.array(
            [self._prior_mean_and_risk(o.observed_log_g0, 0.0, o.dose_g) for o in self.outcomes],
            dtype=np.float64,
        )
        alpha, M_cov, _ = _fit_laplace_residual_preference_gp(
            obs_coords=obs_coords,
            prior_means=obs_priors,
            pairs=self.pairs,
        )

        # Evaluate candidate grid in batch.
        cand_pairs: list[tuple[float, float]] = []
        cand_lg: list[float] = []
        cand_lg_std: list[float] = []
        for g in g_grid:
            for d in d_grid:
                pred = self.kf.predict(float(g), float(d), timestamp_s=last.timestamp_s)
                cand_pairs.append((float(g), float(d)))
                cand_lg.append(pred.mean_log_g0)
                cand_lg_std.append(pred.epistemic_std)

        cand_lg_arr = np.asarray(cand_lg, dtype=np.float64)
        cand_std_arr = np.asarray(cand_lg_std, dtype=np.float64)
        cand_d_arr = np.asarray([p[1] for p in cand_pairs], dtype=np.float64)

        # Batch Gauss-Hermite prior mean for speed!
        gh_nodes = np.array([-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287], dtype=np.float64)
        gh_w = np.array([0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324], dtype=np.float64)
        gh_w /= np.sum(gh_w)
        n_c = len(cand_pairs)
        prior_m = np.zeros(n_c, dtype=np.float64)
        for z, w_gh in zip(gh_nodes, gh_w):
            feats = np.stack(
                [
                    build_follower_value_features(
                        log_g0=float(cand_lg_arr[j] + cand_std_arr[j] * z),
                        dose_g=float(cand_d_arr[j]),
                        style_prior=sc.style_prior,
                        history_dim=self.fv.history_dim,
                    )
                    for j in range(n_c)
                ],
                axis=0,
            )
            preds = self.fv.predict_batch(feats).astype(np.float64)
            prior_m += w_gh * (preds[:, 0] - 0.35 * preds[:, 2])

        # Local residual GP posterior mean & epistemic std at candidate physical coordinates.
        c_coords = np.stack([cand_lg_arr / 0.45, (cand_d_arr - 18.0) / 2.0], axis=-1)
        ls = np.array([0.75, 1.35], dtype=np.float64).reshape(1, 1, 2)
        diff = (c_coords[:, None, :] - obs_coords[None, :, :]) / ls
        K_star = 0.45 * np.exp(-0.5 * np.sum(diff * diff, axis=-1))  # (N_c, N_obs)
        res_mean = K_star @ alpha
        res_var = np.maximum(1e-6, 0.45 - np.einsum("ij,jk,ik->i", K_star, M_cov, K_star))
        res_std = np.sqrt(res_var)

        post_mean = prior_m + res_mean
        # Smooth exploration schedule: stronger in shots 2-5 to bracket personal taste, tightening by shots 6-8.
        step_k = len(self.outcomes)
        beta = self.explore_beta * max(0.25, 1.0 - 0.11 * max(0, step_k - 1))
        acq = post_mean + beta * res_std

        # On Shot 1->2 (0 comparisons), ensure we move away from start_grind enough to calibrate beta_g!
        if not self.kf.slope_calibrated:
            dist_from_start = np.abs(np.asarray([p[0] for p in cand_pairs]) - last.grind_step)
            acq = np.where(dist_from_start < max(0.5, sc.grind_resolution), acq - 0.50, acq)

        # Avoid repeating the exact same `(grind, dose)` as the incumbent when exploring in Shots 2..6.
        if step_k < 6:
            inc_g, inc_d = inc.grind_step, inc.dose_g
            same = (np.abs(np.asarray([p[0] for p in cand_pairs]) - inc_g) < sc.grind_resolution * 0.5) & (
                np.abs(cand_d_arr - inc_d) < sc.dose_resolution * 0.5
            )
            acq = np.where(same, acq - 0.18, acq)

        best_idx = int(np.argmax(acq))
        g_best, d_best = cand_pairs[best_idx]
        # Quantize to grinder & scale resolution.
        g_q = round(g_best / sc.grind_resolution) * sc.grind_resolution
        d_q = round(d_best / sc.dose_resolution) * sc.dose_resolution
        return (
            float(np.clip(g_q, sc.grind_min, sc.grind_max)),
            float(np.clip(d_q, sc.dose_min, sc.dose_max)),
        )


# ---------------------------------------------------------------------------
# 5. Candidate B: Frozen-Follower Meta-RL Outer Policy (Pure-NumPy Exportable GRU)
# ---------------------------------------------------------------------------


def _build_meta_rl_obs(
    *,
    kf: PuckHydraulicsKalmanFilter,
    last_outcome: BagShotOutcome,
    last_diag: HydraulicsUpdateDiagnostics,
    incumbent: BagShotOutcome,
    prior_opt_lg: float,
    prior_opt_dose: float,
    style_prior: BrewStylePrior,
    dose_min: float,
    dose_max: float,
    step_index: int,
    horizon: int,
) -> np.ndarray:
    """Build 19D grinder-agnostic physical observation vector for the Meta-RL Outer Policy."""
    pref_val = 0.0
    if last_outcome.comparison_label == PreferenceLabel.NEW_BETTER:
        pref_val = 1.0
    elif last_outcome.comparison_label == PreferenceLabel.ANCHOR_BETTER:
        pref_val = -1.0
    d_mid = 0.5 * (dose_min + dose_max)
    d_half = max(0.5, 0.5 * (dose_max - dose_min))
    s0, s1, s2, s3 = style_prior.style_meta_features()
    bg_std = math.sqrt(max(1e-6, float(kf.covariance[1, 1])))
    return np.array(
        [
            last_outcome.observed_log_g0 / 1.5,
            last_diag.predicted_log_g0 / 1.5,
            float(np.clip(last_diag.z_score / 3.0, -2.5, 2.5)),
            1.0 if last_diag.is_prep_outlier else 0.0,
            (last_outcome.dose_g - d_mid) / d_half,
            incumbent.observed_log_g0 / 1.5,
            (incumbent.dose_g - d_mid) / d_half,
            pref_val,
            kf.theta0 / 1.5,
            math.log(max(1e-3, kf.beta_g)) / 3.0,
            float(np.clip(bg_std / 0.25, 0.0, 2.0)),
            1.0 if kf.slope_calibrated else 0.0,
            prior_opt_lg / 1.5,
            (prior_opt_dose - d_mid) / d_half,
            s0,
            s1,
            s2,
            s3,
            float(step_index) / max(1.0, float(horizon - 1)),
        ],
        dtype=np.float32,
    )


def _quick_prior_optimum(
    fv: FollowerValueSurfaceArtifact,
    style_prior: BrewStylePrior,
    dose_min: float,
    dose_max: float,
) -> tuple[float, float]:
    lg_grid = np.linspace(-1.3, 1.3, 27, dtype=np.float32)
    d_grid = np.linspace(dose_min, dose_max, 5, dtype=np.float32)
    feats = []
    pairs = []
    for lg in lg_grid:
        for d in d_grid:
            feats.append(build_follower_value_features(log_g0=float(lg), dose_g=float(d), style_prior=style_prior))
            pairs.append((float(lg), float(d)))
    preds = fv.predict_batch(np.stack(feats, axis=0))
    u = preds[:, 0] - 0.35 * preds[:, 2]
    idx = int(np.argmax(u))
    return pairs[idx]


@dataclass(frozen=True)
class MetaRLOuterPolicyArtifact:
    """Compact pure-NumPy GRU outer dial-in policy (`obs_dim=19 -> hidden -> (d_logG, d_dose)`)."""

    obs_dim: int
    hidden_dim: int
    gru_w_ih: np.ndarray    # (3H, D)
    gru_b_ih: np.ndarray    # (3H,)
    gru_w_hh: np.ndarray    # (3H, H)
    gru_b_hh: np.ndarray    # (3H,)
    head_w1: np.ndarray     # (H, H)
    head_b1: np.ndarray     # (H,)
    head_w2: np.ndarray     # (2, H)  -> mean [target_lg_delta_from_prior, target_dose_norm]
    head_b2: np.ndarray     # (2,)
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        d, h = int(self.obs_dim), int(self.hidden_dim)
        if d != META_RL_OBS_DIM or h < 8:
            raise ValueError("invalid MetaRLOuterPolicyArtifact dims")
        for name, arr, shape in (
            ("gru_w_ih", self.gru_w_ih, (3 * h, d)),
            ("gru_b_ih", self.gru_b_ih, (3 * h,)),
            ("gru_w_hh", self.gru_w_hh, (3 * h, h)),
            ("gru_b_hh", self.gru_b_hh, (3 * h,)),
            ("head_w1", self.head_w1, (h, h)),
            ("head_b1", self.head_b1, (h,)),
            ("head_w2", self.head_w2, (2, h)),
            ("head_b2", self.head_b2, (2,)),
        ):
            a = np.asarray(arr, dtype=np.float32)
            if a.shape != shape or not np.all(np.isfinite(a)):
                raise ValueError(f"{name} must be finite shape {shape}, got {a.shape}")
            object.__setattr__(self, name, a)

    def initial_hidden(self) -> np.ndarray:
        return np.zeros(self.hidden_dim, dtype=np.float32)

    def step(self, obs: np.ndarray, hidden: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pure-NumPy deterministic GRU step returning `(tanh_action[2], next_hidden[H])`."""
        x = np.asarray(obs, dtype=np.float32).reshape(-1)
        h_prev = np.asarray(hidden, dtype=np.float32).reshape(-1)
        if x.shape != (self.obs_dim,) or h_prev.shape != (self.hidden_dim,):
            raise ValueError("invalid MetaRL obs/hidden shape")
        gi = self.gru_w_ih @ x + self.gru_b_ih
        gh = self.gru_w_hh @ h_prev + self.gru_b_hh
        h = self.hidden_dim
        r = 1.0 / (1.0 + np.exp(-np.clip(gi[:h] + gh[:h], -40.0, 40.0)))
        z = 1.0 / (1.0 + np.exp(-np.clip(gi[h : 2 * h] + gh[h : 2 * h], -40.0, 40.0)))
        n = np.tanh(gi[2 * h :] + r * gh[2 * h :])
        h_next = ((1.0 - z) * n + z * h_prev).astype(np.float32)
        u = np.tanh(self.head_w1 @ h_next + self.head_b1)
        act = np.tanh(self.head_w2 @ u + self.head_b2).astype(np.float32)
        return act, h_next

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": META_RL_OUTER_FORMAT,
            "obs_dim": self.obs_dim,
            "hidden_dim": self.hidden_dim,
            "gru_w_ih": self.gru_w_ih.tolist(),
            "gru_b_ih": self.gru_b_ih.tolist(),
            "gru_w_hh": self.gru_w_hh.tolist(),
            "gru_b_hh": self.gru_b_hh.tolist(),
            "head_w1": self.head_w1.tolist(),
            "head_b1": self.head_b1.tolist(),
            "head_w2": self.head_w2.tolist(),
            "head_b2": self.head_b2.tolist(),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MetaRLOuterPolicyArtifact":
        if str(data.get("format")) != META_RL_OUTER_FORMAT:
            raise ValueError(f"unsupported MetaRL outer format: {data.get('format')!r}")
        return cls(
            obs_dim=int(data["obs_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            gru_w_ih=np.asarray(data["gru_w_ih"], dtype=np.float32),
            gru_b_ih=np.asarray(data["gru_b_ih"], dtype=np.float32),
            gru_w_hh=np.asarray(data["gru_w_hh"], dtype=np.float32),
            gru_b_hh=np.asarray(data["gru_b_hh"], dtype=np.float32),
            head_w1=np.asarray(data["head_w1"], dtype=np.float32),
            head_b1=np.asarray(data["head_b1"], dtype=np.float32),
            head_w2=np.asarray(data["head_w2"], dtype=np.float32),
            head_b2=np.asarray(data["head_b2"], dtype=np.float32),
            metadata=dict(data.get("metadata") or {}),
        )


class _MetaRLActorCriticModule(nn.Module):
    def __init__(self, obs_dim: int = META_RL_OBS_DIM, hidden_dim: int = 48) -> None:
        super().__init__()
        self.gru = nn.GRUCell(obs_dim, hidden_dim)
        self.head_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.head_fc2 = nn.Linear(hidden_dim, 2)
        self.log_std = nn.Parameter(torch.tensor([-1.1, -1.1], dtype=torch.float32))
        self.val_fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.val_fc2 = nn.Linear(hidden_dim, 1)

    def forward_step(
        self, obs: torch.Tensor, hidden: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_next = self.gru(obs, hidden)
        mean = torch.tanh(self.head_fc2(torch.tanh(self.head_fc1(h_next))))
        value = self.val_fc2(F.silu(self.val_fc1(h_next))).squeeze(-1)
        return mean, value, h_next


def _decode_meta_rl_physical_action(
    *,
    act: np.ndarray,
    kf: PuckHydraulicsKalmanFilter,
    scenario: BagScenario,
    incumbent: BagShotOutcome,
    prior_opt_lg: float,
) -> tuple[float, float]:
    """Decode normalized `act = [delta_lg_norm, dose_norm]` into safe clamped `(grind_step, dose_g)`."""
    # `act[0] in [-1, 1]` -> target logG0 offset +/- 0.85 around the style's prior optimum.
    lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
    target_lg = float(np.clip(prior_opt_lg + 0.85 * float(act[0]), lo_g, hi_g))
    d_mid = 0.5 * (scenario.dose_min + scenario.dose_max)
    d_half = 0.5 * (scenario.dose_max - scenario.dose_min)
    target_dose = float(np.clip(d_mid + d_half * float(act[1]), scenario.dose_min, scenario.dose_max))

    g_span = scenario.grind_max - scenario.grind_min
    max_step = (0.35 if kf.slope_calibrated else 0.25) * g_span
    g_raw = kf.solve_grind_for_target_log_g0(
        target_log_g0=target_lg,
        dose_g=target_dose,
        anchor_grind_step=incumbent.grind_step,
        min_grind_step=scenario.grind_min,
        max_grind_step=scenario.grind_max,
        max_step_change=max_step,
    )
    g_q = round(g_raw / scenario.grind_resolution) * scenario.grind_resolution
    d_q = round(target_dose / scenario.dose_resolution) * scenario.dose_resolution
    return (
        float(np.clip(g_q, scenario.grind_min, scenario.grind_max)),
        float(np.clip(d_q, scenario.dose_min, scenario.dose_max)),
    )


class MetaRLOuterController:
    """Candidate B: Kalman Hydraulics + Trained Frozen-Follower Meta-RL Outer GRU Policy."""

    def __init__(
        self,
        scenario: BagScenario,
        follower_value: FollowerValueSurfaceArtifact,
        policy: MetaRLOuterPolicyArtifact,
        *,
        horizon: int = 8,
        grinder_prior: GrinderHydraulicsPrior | None = None,
    ) -> None:
        self.sc = scenario
        self.fv = follower_value
        self.policy = policy
        self.horizon = int(horizon)
        if grinder_prior is None:
            if scenario.prior_beta_g_hint is not None:
                grinder_prior = GrinderHydraulicsPrior(
                    beta_g_mean=scenario.prior_beta_g_hint,
                    beta_g_std=max(0.04, 0.55 * scenario.prior_beta_g_hint),
                )
            else:
                grinder_prior = GrinderHydraulicsPrior(beta_g_mean=0.085, beta_g_std=0.09)
        self.kf = PuckHydraulicsKalmanFilter(
            step_direction=scenario.step_direction,
            grinder_prior=grinder_prior,
            config=KalmanHydraulicsConfig(reference_dose_g=18.0),
            reference_grind_step=scenario.start_grind,
        )
        self.prior_opt_lg, self.prior_opt_dose = _quick_prior_optimum(
            follower_value, scenario.style_prior, scenario.dose_min, scenario.dose_max
        )
        self._hidden = policy.initial_hidden()
        self._last_act = np.zeros(2, dtype=np.float32)
        self.outcomes: list[BagShotOutcome] = []
        self.incumbent_idx: int = 0

    def observe(self, outcome: BagShotOutcome) -> HydraulicsUpdateDiagnostics:
        diag = self.kf.update(
            HydraulicsObservation(
                grind_step=outcome.grind_step,
                dose_g=outcome.dose_g,
                observed_log_g0=outcome.observed_log_g0,
                timestamp_s=outcome.timestamp_s,
            )
        )
        idx = len(self.outcomes)
        self.outcomes.append(outcome)
        if idx > 0 and outcome.comparison_label == PreferenceLabel.NEW_BETTER and (not diag.is_prep_outlier or diag.huber_weight >= 0.55):
            self.incumbent_idx = idx
        obs = _build_meta_rl_obs(
            kf=self.kf,
            last_outcome=outcome,
            last_diag=diag,
            incumbent=self.outcomes[self.incumbent_idx],
            prior_opt_lg=self.prior_opt_lg,
            prior_opt_dose=self.prior_opt_dose,
            style_prior=self.sc.style_prior,
            dose_min=self.sc.dose_min,
            dose_max=self.sc.dose_max,
            step_index=idx,
            horizon=self.horizon,
        )
        self._last_act, self._hidden = self.policy.step(obs, self._hidden)
        return diag

    def suggest_next(self) -> tuple[float, float]:
        return _decode_meta_rl_physical_action(
            act=self._last_act,
            kf=self.kf,
            scenario=self.sc,
            incumbent=self.outcomes[self.incumbent_idx],
            prior_opt_lg=self.prior_opt_lg,
        )


def train_meta_rl_outer_policy(
    *,
    follower_value: FollowerValueSurfaceArtifact,
    hidden_dim: int = 48,
    iterations: int = 220,
    bags_per_iter: int = 24,
    horizon: int = 8,
    lr: float = 2.0e-3,
    seed: int = 101,
) -> tuple[MetaRLOuterPolicyArtifact, dict[str, float]]:
    """Train Candidate B (Frozen-Follower Meta-RL Outer GRU) via PPO+GAE over randomized 8-shot bags."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = _MetaRLActorCriticModule(META_RL_OBS_DIM, hidden_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # Pre-cache style optima ONCE to keep simulated bag rollouts super fast!
    cached_style_opts = compute_style_optima_table(follower_value)
    prior_opt_cache: dict[tuple[str, float, float], tuple[float, float]] = {}

    def get_prior_opt(style_name: str, style: BrewStylePrior, d_min: float, d_max: float) -> tuple[float, float]:
        key = (style_name, round(d_min, 1), round(d_max, 1))
        if key not in prior_opt_cache:
            prior_opt_cache[key] = _quick_prior_optimum(follower_value, style, d_min, d_max)
        return prior_opt_cache[key]

    best_return = -1e9
    best_sd: dict[str, torch.Tensor] | None = None
    first_return = 0.0
    last_return = 0.0

    for it in range(iterations):
        # Generate a fresh randomized batch of training bags across all 5 stress regimes!
        train_scenarios = generate_bag_scenarios(
            num_per_regime=max(1, (bags_per_iter + 4) // 5),
            seed=int(rng.integers(1, 2**31 - 1)),
            shots_per_bag=horizon,
            style_optima=cached_style_opts,
        )[:bags_per_iter]

        # Collect on-policy trajectories across all bags.
        ep_obs_seq: list[list[np.ndarray]] = []
        ep_acts_seq: list[list[np.ndarray]] = []
        ep_logp_seq: list[list[float]] = []
        ep_vals_seq: list[list[float]] = []
        ep_rews_seq: list[list[float]] = []
        bag_mean_regrets: list[float] = []

        model.eval()
        with torch.no_grad():
            std = torch.exp(torch.clamp(model.log_std, -2.5, -0.25))
            for sc in train_scenarios:
                env = SimulatedBagEnvironment(sc, follower_value)
                grinder_prior = (
                    GrinderHydraulicsPrior(
                        beta_g_mean=sc.prior_beta_g_hint,
                        beta_g_std=max(0.04, 0.55 * sc.prior_beta_g_hint),
                    )
                    if sc.prior_beta_g_hint is not None
                    else GrinderHydraulicsPrior(beta_g_mean=0.085, beta_g_std=0.09)
                )
                kf = PuckHydraulicsKalmanFilter(
                    step_direction=sc.step_direction,
                    grinder_prior=grinder_prior,
                    config=KalmanHydraulicsConfig(reference_dose_g=18.0),
                    reference_grind_step=sc.start_grind,
                )
                p_lg, p_d = get_prior_opt(sc.style_name, sc.style_prior, sc.dose_min, sc.dose_max)
                h = torch.zeros(1, hidden_dim, dtype=torch.float32)

                # Shot 0 at starting recipe
                out0 = env.step(sc.start_grind, sc.start_dose)
                diag0 = kf.update(
                    HydraulicsObservation(out0.grind_step, out0.dose_g, out0.observed_log_g0, out0.timestamp_s)
                )
                incumbent = out0
                obs_list: list[np.ndarray] = []
                act_list: list[np.ndarray] = []
                logp_list: list[float] = []
                val_list: list[float] = []
                rew_list: list[float] = []
                regrets: list[float] = []

                last_out, last_diag = out0, diag0
                for step_k in range(horizon - 1):
                    obs_np = _build_meta_rl_obs(
                        kf=kf,
                        last_outcome=last_out,
                        last_diag=last_diag,
                        incumbent=incumbent,
                        prior_opt_lg=p_lg,
                        prior_opt_dose=p_d,
                        style_prior=sc.style_prior,
                        dose_min=sc.dose_min,
                        dose_max=sc.dose_max,
                        step_index=step_k,
                        horizon=horizon,
                    )
                    obs_t = torch.from_numpy(obs_np).unsqueeze(0)
                    mean, val, h = model.forward_step(obs_t, h)
                    dist = torch.distributions.Normal(mean, std)
                    raw_a = dist.sample()
                    a_clamped = torch.clamp(raw_a, -1.0, 1.0)
                    logp = float(dist.log_prob(a_clamped).sum(dim=-1).item())
                    act_np = a_clamped.squeeze(0).numpy().astype(np.float32)

                    next_g, next_d = _decode_meta_rl_physical_action(
                        act=act_np, kf=kf, scenario=sc, incumbent=incumbent, prior_opt_lg=p_lg
                    )
                    next_out = env.step(next_g, next_d)
                    next_diag = kf.update(
                        HydraulicsObservation(
                            next_out.grind_step, next_out.dose_g, next_out.observed_log_g0, next_out.timestamp_s
                        )
                    )
                    if next_out.comparison_label == PreferenceLabel.NEW_BETTER and (
                        not next_diag.is_prep_outlier or next_diag.huber_weight >= 0.55
                    ):
                        incumbent = next_out

                    # Dense negative regret reward wrt current true oracle (accounts for aging drift!)
                    # plus terminal bonus on final incumbent quality!
                    cur_oracle = env.current_oracle_utility()
                    shot_regret = max(0.0, cur_oracle - next_out.true_clean_utility)
                    inc_regret = max(0.0, cur_oracle - incumbent.true_clean_utility)
                    r_step = -shot_regret - (0.75 * inc_regret if step_k == horizon - 2 else 0.0)

                    obs_list.append(obs_np)
                    act_list.append(act_np)
                    logp_list.append(logp)
                    val_list.append(float(val.item()))
                    rew_list.append(float(r_step))
                    regrets.append(shot_regret)
                    last_out, last_diag = next_out, next_diag

                ep_obs_seq.append(obs_list)
                ep_acts_seq.append(act_list)
                ep_logp_seq.append(logp_list)
                ep_vals_seq.append(val_list)
                ep_rews_seq.append(rew_list)
                bag_mean_regrets.append(float(np.mean(regrets)))

        mean_ret = -float(np.mean(bag_mean_regrets))
        if it == 0:
            first_return = mean_ret
        last_return = mean_ret
        if mean_ret > best_return:
            best_return = mean_ret
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

        # Compute GAE returns & advantages across the batch.
        B = len(ep_obs_seq)
        T = horizon - 1
        obs_tensor = torch.from_numpy(np.asarray(ep_obs_seq, dtype=np.float32))    # (B, T, D)
        act_tensor = torch.from_numpy(np.asarray(ep_acts_seq, dtype=np.float32))   # (B, T, 2)
        old_logp_t = torch.tensor(ep_logp_seq, dtype=torch.float32)                # (B, T)
        rews_np = np.asarray(ep_rews_seq, dtype=np.float32)
        vals_np = np.asarray(ep_vals_seq, dtype=np.float32)
        adv_np = np.zeros_like(rews_np)
        ret_np = np.zeros_like(rews_np)
        gamma, lam = 0.96, 0.92
        for b_i in range(B):
            gae = 0.0
            for t in reversed(range(T)):
                next_v = vals_np[b_i, t + 1] if t + 1 < T else 0.0
                delta = rews_np[b_i, t] + gamma * next_v - vals_np[b_i, t]
                gae = delta + gamma * lam * gae
                adv_np[b_i, t] = gae
                ret_np[b_i, t] = gae + vals_np[b_i, t]
        adv_t = torch.from_numpy(adv_np)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)
        ret_t = torch.from_numpy(ret_np)

        # 4 PPO epochs over the full sequence batch (fast on CPU/GPU since B<=32, T=7).
        model.train()
        for _ in range(4):
            opt.zero_grad()
            h = torch.zeros(B, hidden_dim, dtype=torch.float32)
            means = []
            vals = []
            for t in range(T):
                m_t, v_t, h = model.forward_step(obs_tensor[:, t, :], h)
                means.append(m_t)
                vals.append(v_t)
            mean_seq = torch.stack(means, dim=1)  # (B, T, 2)
            val_seq = torch.stack(vals, dim=1)    # (B, T)
            std = torch.exp(torch.clamp(model.log_std, -2.5, -0.25))
            dist = torch.distributions.Normal(mean_seq, std)
            new_logp = dist.log_prob(act_tensor).sum(dim=-1)
            ratio = torch.exp(torch.clamp(new_logp - old_logp_t, -5.0, 5.0))
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.smooth_l1_loss(val_seq, ret_t)
            entropy = dist.entropy().sum(dim=-1).mean()
            loss = policy_loss + 0.5 * value_loss - 0.015 * entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    if best_sd is not None:
        model.load_state_dict(best_sd)
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    artifact = MetaRLOuterPolicyArtifact(
        obs_dim=META_RL_OBS_DIM,
        hidden_dim=hidden_dim,
        gru_w_ih=sd["gru.weight_ih"],
        gru_b_ih=sd["gru.bias_ih"],
        gru_w_hh=sd["gru.weight_hh"],
        gru_b_hh=sd["gru.bias_hh"],
        head_w1=sd["head_fc1.weight"],
        head_b1=sd["head_fc1.bias"],
        head_w2=sd["head_fc2.weight"],
        head_b2=sd["head_fc2.bias"],
        metadata={
            "iterations": iterations,
            "bags_per_iter": bags_per_iter,
            "horizon": horizon,
            "first_mean_neg_regret": round(first_return, 4),
            "best_mean_neg_regret": round(best_return, 4),
            "last_mean_neg_regret": round(last_return, 4),
        },
    )
    # Verify exact PyTorch vs NumPy step parity!
    test_obs = rng.normal(0.0, 0.5, size=(META_RL_OBS_DIM,)).astype(np.float32)
    h_np = artifact.initial_hidden()
    a_np, h_np_next = artifact.step(test_obs, h_np)
    model.eval()
    with torch.no_grad():
        a_th, _, h_th_next = model.forward_step(
            torch.from_numpy(test_obs).unsqueeze(0), torch.zeros(1, hidden_dim)
        )
    parity_diff = float(
        max(
            np.max(np.abs(a_np - a_th.squeeze(0).numpy())),
            np.max(np.abs(h_np_next - h_th_next.squeeze(0).numpy())),
        )
    )
    metrics = {
        "first_mean_neg_regret": first_return,
        "best_mean_neg_regret": best_return,
        "last_mean_neg_regret": last_return,
        "numpy_torch_max_diff": parity_diff,
    }
    return artifact, metrics


# ---------------------------------------------------------------------------
# 6. Head-to-Head 8-Shot Benchmark Runner & Report Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BagRunMetrics:
    controller: str
    scenario_id: str
    regime: str
    style_name: str
    shot_regrets: tuple[float, ...]     # per-shot regret (oracle - clean_utility) for shots 0..H-1
    incumbent_regrets: tuple[float, ...]  # best clean utility found up to shot k
    shots_to_within_010: int            # first shot index (1-based) reaching regret <= 0.10 (or H+1)
    cumulative_regret: float
    final_shot_regret: float
    final_incumbent_regret: float
    timeout_rate: float
    safety_violations: int


def evaluate_controller_on_bag(
    *,
    controller_name: str,
    controller: Any,
    scenario: BagScenario,
    follower_value: FollowerValueSurfaceArtifact,
    horizon: int = 8,
) -> BagRunMetrics:
    env = SimulatedBagEnvironment(scenario, follower_value)
    shot_regrets: list[float] = []
    inc_regrets: list[float] = []
    timeouts: list[float] = []
    violations = 0
    best_clean_u = -1e9

    next_g, next_d = scenario.start_grind, scenario.start_dose
    for k in range(horizon):
        if (
            next_g < scenario.grind_min - 1e-6
            or next_g > scenario.grind_max + 1e-6
            or next_d < scenario.dose_min - 1e-6
            or next_d > scenario.dose_max + 1e-6
        ):
            violations += 1
        outcome = env.step(next_g, next_d)
        controller.observe(outcome)

        oracle_u = env.current_oracle_utility()
        reg = max(0.0, oracle_u - outcome.true_clean_utility)
        best_clean_u = max(best_clean_u, outcome.true_clean_utility)
        inc_reg = max(0.0, oracle_u - best_clean_u)
        shot_regrets.append(reg)
        inc_regrets.append(inc_reg)
        timeouts.append(outcome.timeout_prob)

        if k + 1 < horizon:
            next_g, next_d = controller.suggest_next()

    first_hit = horizon + 1
    for idx, r in enumerate(shot_regrets[1:], start=2):
        if r <= 0.10:
            first_hit = idx
            break
    return BagRunMetrics(
        controller=controller_name,
        scenario_id=scenario.scenario_id,
        regime=scenario.regime,
        style_name=scenario.style_name,
        shot_regrets=tuple(shot_regrets),
        incumbent_regrets=tuple(inc_regrets),
        shots_to_within_010=first_hit,
        cumulative_regret=float(np.sum(shot_regrets[1:])),  # shots 2..H controlled by optimizer
        final_shot_regret=float(shot_regrets[-1]),
        final_incumbent_regret=float(inc_regrets[-1]),
        timeout_rate=float(np.mean(timeouts[1:])),
        safety_violations=violations,
    )


def summarize_benchmark(
    results: Sequence[BagRunMetrics],
    *,
    horizon: int = 8,
) -> dict[str, Any]:
    controllers = sorted({r.controller for r in results})
    regimes = sorted({r.regime for r in results})

    def _agg(rows: Sequence[BagRunMetrics]) -> dict[str, float]:
        if not rows:
            return {}
        mat = np.asarray([r.shot_regrets for r in rows], dtype=np.float64)
        return {
            "n_bags": float(len(rows)),
            "shot2_regret": float(np.mean(mat[:, 1])),
            "shot3_regret": float(np.mean(mat[:, 2])) if horizon >= 3 else float(np.mean(mat[:, -1])),
            "shot4_regret": float(np.mean(mat[:, 3])) if horizon >= 4 else float(np.mean(mat[:, -1])),
            "final_shot_regret": float(np.mean([r.final_shot_regret for r in rows])),
            "final_incumbent_regret": float(np.mean([r.final_incumbent_regret for r in rows])),
            "cum_regret_s2_s8": float(np.mean([r.cumulative_regret for r in rows])),
            "shots_to_010": float(np.mean([r.shots_to_within_010 for r in rows])),
            "hit_010_rate": float(np.mean([1.0 if r.shots_to_within_010 <= horizon else 0.0 for r in rows])),
            "mean_timeout_prob": float(np.mean([r.timeout_rate for r in rows])),
            "safety_violations": float(sum(r.safety_violations for r in rows)),
        }

    overall = {c: _agg([r for r in results if r.controller == c]) for c in controllers}
    by_regime = {
        reg: {c: _agg([r for r in results if r.regime == reg and r.controller == c]) for c in controllers}
        for reg in regimes
    }
    return {"overall": overall, "by_regime": by_regime}


def run_stackelberg_bag_benchmark(
    *,
    scenarios: Sequence[BagScenario],
    follower_value: FollowerValueSurfaceArtifact,
    meta_rl_policy: MetaRLOuterPolicyArtifact,
    horizon: int = 8,
    include_baseline_cpbo: bool = True,
) -> tuple[list[BagRunMetrics], dict[str, Any]]:
    """Run identical frozen test bags through Baseline 2D CPBO, Candidate A, and Candidate B."""
    all_metrics: list[BagRunMetrics] = []
    for sc in scenarios:
        if include_baseline_cpbo:
            all_metrics.append(
                evaluate_controller_on_bag(
                    controller_name="Baseline_2D_CPBO",
                    controller=Baseline2DCPBOController(sc),
                    scenario=sc,
                    follower_value=follower_value,
                    horizon=horizon,
                )
            )
        all_metrics.append(
            evaluate_controller_on_bag(
                controller_name="CandidateA_Stackelberg_PriorMean_BO",
                controller=StackelbergPriorMeanBOController(sc, follower_value),
                scenario=sc,
                follower_value=follower_value,
                horizon=horizon,
            )
        )
        all_metrics.append(
            evaluate_controller_on_bag(
                controller_name="CandidateB_MetaRL_Outer_GRU",
                controller=MetaRLOuterController(sc, follower_value, meta_rl_policy, horizon=horizon),
                scenario=sc,
                follower_value=follower_value,
                horizon=horizon,
            )
        )
    return all_metrics, summarize_benchmark(all_metrics, horizon=horizon)


def render_stackelberg_benchmark_markdown(
    *,
    distill: FollowerValueDistillationResult,
    meta_train_metrics: Mapping[str, float],
    summary: Mapping[str, Any],
) -> str:
    lines: list[str] = [
        "# Stackelberg Outer-Loop 8-Shot Bag Benchmark Report",
        "",
        "## 1. Distilled Follower Value Surface `V^{pi*}(log_g0, dose, style)`",
        "",
        f"- Rollouts: `{distill.num_points} points x {distill.rollouts_per_point} WM draws` (frozen 3-mode `neubay_actor_v10` + `hydraulic_world_model_k100_v3` + `sequence_reward_tcn_v10_k5`)",
        f"- Held-out Validation: `R^2 = {distill.val_reward_r2:.4f}` | `Reward MAE = {distill.val_reward_mae:.4f}` | `Timeout Brier = {distill.val_timeout_brier:.4f}` | `Duration MAE = {distill.val_duration_mae_s:.2f} s`",
        f"- Pure-NumPy vs. PyTorch Parity: `max_abs_diff = {distill.numpy_torch_max_diff:.2e}`",
        "",
        "### Automatic Style-Conditioned Optimal `(log_g0*, dose*)` Derived From Frozen v10 Actor",
        "",
        "| Equipped Profile / Control Mode | Optimal `log(G_0)*` | Optimal Dose (g) | Expected Taste | Std | Timeout % | Est. Time (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in distill.style_optima.items():
        lines.append(
            f"| `{name}` | `{row['opt_log_g0']:+.3f}` | `{row['opt_dose_g']:.1f} g` | `{row['expected_reward']:+.4f}` | `{row['reward_std']:.3f}` | `{100.0 * row['timeout_prob']:.1f}%` | `{row['expected_duration_s']:.1f} s` |"
        )

    lines.extend(
        [
            "",
            "## 2. Candidate B (Meta-RL Outer GRU) Training Summary",
            "",
            f"- Mean negative per-shot regret: `{meta_train_metrics.get('first_mean_neg_regret', 0.0):+.4f}` -> best **`{meta_train_metrics.get('best_mean_neg_regret', 0.0):+.4f}`** | Pure-NumPy vs. PyTorch parity: `{meta_train_metrics.get('numpy_torch_max_diff', 0.0):.2e}`",
            "",
            "## 3. Overall 8-Shot Bag Head-to-Head Comparison (Lower Regret & Fewer Shots = Better)",
            "",
            "| Controller | Shot-2 Regret | Shot-3 Regret | Shot-4 Regret | Final Shot-8 Regret | Best Incumbent Regret | Cum. Regret (S2..S8) | Shots to <=0.10 | Hit <=0.10 % | Timeout % | Safety Viol. |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cname, m in summary["overall"].items():
        lines.append(
            f"| `{cname}` | `{m['shot2_regret']:.4f}` | `{m['shot3_regret']:.4f}` | `{m['shot4_regret']:.4f}` | `{m['final_shot_regret']:.4f}` | `{m['final_incumbent_regret']:.4f}` | **`{m['cum_regret_s2_s8']:.3f}`** | `{m['shots_to_010']:.2f}` | `{100.0 * m['hit_010_rate']:.1f}%` | `{100.0 * m['mean_timeout_prob']:.1f}%` | `{int(m['safety_violations'])}` |"
        )

    lines.extend(["", "## 4. Breakdown Across the 5 Stress Regimes", ""])
    for regime, ctrls in summary["by_regime"].items():
        lines.extend(
            [
                f"### `{regime}`",
                "",
                "| Controller | Shot-2 Regret | Shot-4 Regret | Final Shot-8 Regret | Best Incumbent Regret | Cum. Regret (S2..S8) | Hit <=0.10 % |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cname, m in ctrls.items():
            lines.append(
                f"| `{cname}` | `{m['shot2_regret']:.4f}` | `{m['shot4_regret']:.4f}` | `{m['final_shot_regret']:.4f}` | `{m['final_incumbent_regret']:.4f}` | **`{m['cum_regret_s2_s8']:.3f}`** | `{100.0 * m['hit_010_rate']:.1f}%` |"
            )
        lines.append("")
    return "\n".join(lines)
