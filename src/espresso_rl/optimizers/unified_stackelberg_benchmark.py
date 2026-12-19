"""6-Journey 12-Shot Closed-Loop GPU Benchmark for `UnifiedStackelbergController`.

Hexagonal Architecture (Optimizers Layer):
  - Imports ONLY domain, optimizers, NumPy, and PyTorch.
  - Zero adapter imports.

Evaluates 3 controllers apples-to-apples inside the mass-conserving K=100 Hydraulic World Model
(`hydraulic_world_model_k100_v3`) using the real frozen inner RL actor (`neubay_actor_v10`), real
TCN sequence preference reward ensemble (`sequence_reward_tcn_v10_k5`), independent cross-family
judge (`preference_reward_h3_v2`), and distilled follower value surface (`follower_value_v10`):
  1. `cold_static`: Frozen `v10`, fixed initial grind/dose, equipped style prior, `H_0 = empty`.
  2. `current_system`: Production 2D Stackelberg Grind BO (`run_stackelberg_2d_bo_step`) + passive
     DeepSets `H_bean` once dial-in stabilizes (no explicit profile-intent BO).
  3. `unified_stackelberg`: `UnifiedStackelbergController` (`FULL_ADAPTIVE` on Journeys 1-4 & 6,
     `PROFILE_LOCKED` on Journey 5), single-axis switching-cost hysteresis, auto Flow-Mode SOUP
     translation, tight +/-12% yield corridor, EUBO -> Trust-Region / Incumbent Lock-In.

All 6 journeys start from ZERO prior history (`H_0 = empty`) with unseen WM ensemble pucks,
unknown grinder slope `beta_g ~ Uniform[0.075, 0.135]`, realistic puck-prep jitter (`sigma = 0.06`),
and noisy Bradley-Terry human comparisons (`tau = 0.30`):
  1. `fine_classic_to_soup` (`FULL_ADAPTIVE`): Fine Classic (-0.45) -> True SOUP Lover
  2. `fine_classic_to_ristretto` (`FULL_ADAPTIVE`): Fine Classic (-0.45) -> Ristretto Traditionalist
  3. `med_coarse_to_turbo` (`FULL_ADAPTIVE`): Medium-Coarse (+0.25) -> Bright Turbo Lover
  4. `too_coarse_to_classic9` (`FULL_ADAPTIVE`): Too-Coarse (+0.60) -> Classic 9-Bar Lover
  5. `profile_locked_soup` (`PROFILE_LOCKED`): Equipped SOUP starting from Fine (-0.45) -> True SOUP Lover
  6. `bean_aging_drift_classic` (`FULL_ADAPTIVE`): Fine Classic (-0.45) + 10-Day Aging Drift -> Classic 9-Bar Lover
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch

from espresso_rl.domain.cpbo import PreferenceLabel
from espresso_rl.domain.hydraulic_world_model import WORLD_MODEL_PUCK_LOG_G0_RANGE
from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.domain.neubay_policy import (
    BeanPreferenceHistory,
    BrewStylePrior,
    HistoricalPreferenceObservation,
    NeubayActorArtifact,
    PolicySafetyConfig,
    STYLE_MODE_FLOW,
    apply_control_mode_override,
    extract_shot_physical_summary_8d_from_sequence,
)
from espresso_rl.domain.preference_reward import PreferenceRewardArtifact
from espresso_rl.domain.puck_hydraulics_kalman import GrinderHydraulicsPrior, KalmanHydraulicsConfig
from espresso_rl.domain.sequence_preference_reward import SequencePreferenceRewardEnsembleArtifact
from espresso_rl.domain.stackelberg_follower_value import FollowerValueSurfaceArtifact
from espresso_rl.domain.stackelberg_outer_core import (
    StackelbergComparison,
    StackelbergShotPoint,
    StackelbergStepConfig,
    run_stackelberg_2d_bo_step,
)
from espresso_rl.domain.stage2_personalization import shots_have_meaningful_contrast
from espresso_rl.domain.unified_stackelberg import (
    UnifiedControlMode,
    UnifiedDecisionAxis,
    UnifiedShotObservation,
    UnifiedShotProposal,
    UnifiedStackelbergConfig,
    UnifiedStackelbergController,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import VectorizedHydraulicGRUEnsemble
from espresso_rl.optimizers.model_auditor import _extract_batch_features, actor_from_artifact
from espresso_rl.optimizers.neubay_actor_critic import (
    NeubayClosedLoopSimulator,
    PolicyShotContext,
    extract_context_real_features,
)
from espresso_rl.optimizers.sequence_preference_reward_trainer import (
    GpuSequenceRewardEnsembleScorer,
    PrecomputedSequenceHistory,
)
from espresso_rl.optimizers.stackelberg_outer_benchmark import _make_stub_episode


@dataclass(frozen=True)
class JourneySpec:
    journey_id: str
    title: str
    control_mode: UnifiedControlMode
    archetype: str  # "soup", "ristretto", "turbo", "classic9"
    start_log_g0: float
    equipped_style: BrewStylePrior
    aging_start_shot: int = 999  # 0-based shot index when bean aging starts
    aging_delta_log_g0_per_shot: float = 0.0
    dt_days_per_shot: float = 0.25


@dataclass(frozen=True)
class JourneyControllerMetrics:
    journey_id: str
    controller_id: str
    n_bags: int
    horizon: int
    shot1_utility: float
    shots_9_12_utility: float
    cum12_mean_utility: float
    cum12_gain_vs_cold: float
    cum12_gain_vs_current: float
    best12_utility: float
    h3_v2_shots_9_12: float
    h3_v2_gain_vs_cold: float
    pct_target_s12: float
    pct_target_shots_9_12: float
    pct_target_any: float
    mean_final_log_g0: float
    mean_final_peak_p: float
    mean_final_ratio: float
    mean_final_flow_frac: float
    mean_hw_moves_per_bag: float
    timeout_rate: float
    safety_violations: int
    confounded_multi_axis_moves: int


def _ratio_of_ctx(c: PolicyShotContext) -> float:
    d = max(float(c.episode.dose_in_g or 18.0), 1.0)
    y = float(c.episode.terminal_yield_g or c.episode.sequence.weight_g[-1] or 36.0)
    return y / d


def _peak_p_of_ctx(c: PolicyShotContext) -> float:
    return float(np.max(c.episode.sequence.pressure_bar))


def _time_of_ctx(c: PolicyShotContext) -> float:
    return float(len(c.episode.sequence.pressure_bar)) * 0.25


def _build_archetype_histories(
    eval_contexts: Sequence[PolicyShotContext],
    seq_scorer: GpuSequenceRewardEnsembleScorer,
) -> dict[str, tuple[PrecomputedSequenceHistory | None, BeanPreferenceHistory]]:
    """Build genuine held-out Visualizer archetype reference histories for A3 & H3-v2 evaluation."""

    def _build_one(
        win_pred: Callable[[PolicyShotContext], bool],
        lose_pred: Callable[[PolicyShotContext], bool],
        n_pairs: int = 8,
    ) -> tuple[PrecomputedSequenceHistory | None, BeanPreferenceHistory]:
        wins = [c for c in eval_contexts if c.seq_obs is not None and win_pred(c)][:n_pairs]
        loses = [c for c in eval_contexts if c.seq_obs is not None and lose_pred(c)][:n_pairs]
        m = min(len(wins), len(loses))
        if m == 0:
            return None, BeanPreferenceHistory.empty()
        obs_pool = [c.seq_obs for c in wins[:m]] + [c.seq_obs for c in loses[:m]]
        assert all(o is not None for o in obs_pool)
        embs = seq_scorer.encode_observations_base_embs(obs_pool)  # type: ignore[arg-type]
        phys = np.stack([extract_shot_physical_summary_8d_from_sequence(o) for o in obs_pool], axis=0)  # type: ignore[arg-type]
        sh = seq_scorer.build_history_from_emb_table(
            embs,
            winner_indices=list(range(m)),
            loser_indices=list(range(m, 2 * m)),
            confidences=[1.0] * m,
            prior_indices=list(range(2 * m)),
            phys_table=phys,
        )
        w_f = [extract_context_real_features(c) for c in wins[:m]]
        l_f = [extract_context_real_features(c) for c in loses[:m]]
        h3_h = BeanPreferenceHistory(
            comparisons=tuple(HistoricalPreferenceObservation(wf, lf, confidence=1.0) for wf, lf in zip(w_f, l_f)),
            prior_shot_features=tuple(w_f + l_f),
        )
        return sh, h3_h

    return {
        "soup": _build_one(
            win_pred=lambda c: _peak_p_of_ctx(c) <= 4.2 and _ratio_of_ctx(c) >= 2.4,
            lose_pred=lambda c: _peak_p_of_ctx(c) >= 8.2 and _ratio_of_ctx(c) <= 2.3,
        ),
        "ristretto": _build_one(
            win_pred=lambda c: _ratio_of_ctx(c) <= 1.75 and _peak_p_of_ctx(c) >= 7.0,
            lose_pred=lambda c: _ratio_of_ctx(c) >= 2.6,
        ),
        "turbo": _build_one(
            win_pred=lambda c: 4.5 <= _peak_p_of_ctx(c) <= 6.8 and 2.3 <= _ratio_of_ctx(c) <= 3.3 and _time_of_ctx(c) <= 26.0,
            lose_pred=lambda c: _peak_p_of_ctx(c) >= 8.5 and _time_of_ctx(c) >= 32.0,
        ),
        "classic9": _build_one(
            win_pred=lambda c: 8.2 <= _peak_p_of_ctx(c) <= 10.0 and 1.85 <= _ratio_of_ctx(c) <= 2.35 and 24.0 <= _time_of_ctx(c) <= 38.0,
            lose_pred=lambda c: _peak_p_of_ctx(c) <= 5.5 or _time_of_ctx(c) <= 16.0 or _time_of_ctx(c) >= 48.0,
        ),
    }


def _pseudo_huber(err: float) -> float:
    """Smooth quadratic-near-zero, linear-in-tails penalty (never saturates flat far from target)."""
    return math.sqrt(1.0 + err * err) - 1.0


def _archetype_utility_and_hit(
    archetype: str,
    *,
    r_a3: float,
    peak_p: float,
    mean_p: float,
    ratio: float,
    shot_time_s: float,
    flow_mode_frac: float,
    timed_out: bool,
) -> tuple[float, bool]:
    """Composite realistic espresso utility blending real A3 quality + smooth non-saturating taste target."""
    to_pen = -0.80 if timed_out else 0.0
    if archetype == "soup":
        # Smooth non-saturating SOUP utility (never clips flat at high P, so 6.5 bar > 9.5 bar cleanly!).
        p_err = max(0.0, peak_p - 2.8) / 1.8 + max(0.0, 1.0 - peak_p) / 0.8
        mp_err = max(0.0, mean_p - 2.3) / 1.8
        r_err = abs(ratio - 3.30) / 0.55
        t_err = max(0.0, shot_time_s - 38.0) / 10.0 + max(0.0, 14.0 - shot_time_s) / 5.0
        phys = (
            0.75
            - 0.70 * _pseudo_huber(p_err)
            - 0.35 * _pseudo_huber(mp_err)
            - 0.55 * _pseudo_huber(r_err)
            - 0.35 * _pseudo_huber(t_err)
            + (0.20 if (flow_mode_frac >= 0.50 and peak_p <= 3.8) else 0.0)
            + to_pen
        )
        u = 0.35 * float(r_a3) + 0.65 * float(phys)
        hit = bool((not timed_out) and peak_p <= 3.8 and 2.65 <= ratio <= 4.15 and 12.0 <= shot_time_s <= 48.0)
        return u, hit

    if archetype == "ristretto":
        p_err = abs(peak_p - 9.0) / 1.6
        r_err = abs(ratio - 1.62) / 0.28
        t_err = max(0.0, shot_time_s - 38.0) / 9.0 + max(0.0, 20.0 - shot_time_s) / 7.0
        phys = 0.70 - 0.55 * _pseudo_huber(p_err) - 0.75 * _pseudo_huber(r_err) - 0.45 * _pseudo_huber(t_err) + to_pen
        u = 0.45 * float(r_a3) + 0.55 * float(phys)
        hit = bool((not timed_out) and 7.5 <= peak_p <= 10.4 and 1.35 <= ratio <= 1.90 and 18.0 <= shot_time_s <= 42.0)
        return u, hit

    if archetype == "turbo":
        p_err = abs(peak_p - 5.8) / 1.3
        r_err = abs(ratio - 2.75) / 0.45
        t_err = abs(shot_time_s - 20.0) / 6.5
        phys = 0.70 - 0.60 * _pseudo_huber(p_err) - 0.60 * _pseudo_huber(r_err) - 0.50 * _pseudo_huber(t_err) + to_pen
        u = 0.40 * float(r_a3) + 0.60 * float(phys)
        hit = bool((not timed_out) and 4.4 <= peak_p <= 7.2 and 2.25 <= ratio <= 3.35 and 12.0 <= shot_time_s <= 28.0)
        return u, hit

    # classic9
    p_err = abs(peak_p - 9.0) / 1.5
    r_err = abs(ratio - 2.05) / 0.32
    t_err = abs(shot_time_s - 30.0) / 7.5
    phys = 0.70 - 0.55 * _pseudo_huber(p_err) - 0.65 * _pseudo_huber(r_err) - 0.55 * _pseudo_huber(t_err) + to_pen
    u = 0.50 * float(r_a3) + 0.50 * float(phys)
    hit = bool((not timed_out) and 7.6 <= peak_p <= 10.4 and 1.75 <= ratio <= 2.45 and 22.0 <= shot_time_s <= 40.0)
    return u, hit


def default_six_journeys() -> tuple[JourneySpec, ...]:
    """Canonical 6 end-to-end 12-shot journeys covering all Unified Stackelberg capabilities."""
    return (
        JourneySpec(
            journey_id="fine_classic_to_soup",
            title="1. Fine Classic (-0.45) -> True SOUP (FULL_ADAPTIVE)",
            control_mode=UnifiedControlMode.FULL_ADAPTIVE,
            archetype="soup",
            start_log_g0=-0.45,
            equipped_style=BrewStylePrior.open_adaptive(),
        ),
        JourneySpec(
            journey_id="fine_classic_to_ristretto",
            title="2. Fine Classic (-0.45) -> Ristretto (FULL_ADAPTIVE)",
            control_mode=UnifiedControlMode.FULL_ADAPTIVE,
            archetype="ristretto",
            start_log_g0=-0.45,
            equipped_style=BrewStylePrior.open_adaptive(),
        ),
        JourneySpec(
            journey_id="med_coarse_to_turbo",
            title="3. Med-Coarse (+0.25) -> Bright Turbo (FULL_ADAPTIVE)",
            control_mode=UnifiedControlMode.FULL_ADAPTIVE,
            archetype="turbo",
            start_log_g0=0.25,
            equipped_style=BrewStylePrior.open_adaptive(),
        ),
        JourneySpec(
            journey_id="too_coarse_to_classic9",
            title="4. Too-Coarse (+0.60) -> Classic 9-Bar (FULL_ADAPTIVE)",
            control_mode=UnifiedControlMode.FULL_ADAPTIVE,
            archetype="classic9",
            start_log_g0=0.60,
            equipped_style=BrewStylePrior.open_adaptive(),
        ),
        JourneySpec(
            journey_id="profile_locked_soup",
            title="5. Profile-Locked Big Sur SOUP from Fine (-0.45)",
            control_mode=UnifiedControlMode.PROFILE_LOCKED,
            archetype="soup",
            start_log_g0=-0.45,
            equipped_style=BrewStylePrior.soup(),
        ),
        JourneySpec(
            journey_id="bean_aging_drift_classic",
            title="6. 10-Day Bean Aging Drift (+0.065/shot) -> Classic 9-Bar",
            control_mode=UnifiedControlMode.FULL_ADAPTIVE,
            archetype="classic9",
            start_log_g0=-0.45,
            equipped_style=BrewStylePrior.open_adaptive(),
            aging_start_shot=4,
            aging_delta_log_g0_per_shot=0.065,
            dt_days_per_shot=1.5,
        ),
    )


def default_seven_journeys() -> tuple[JourneySpec, ...]:
    """Canonical 7 end-to-end 12-shot journeys adding reverse Coarse SOUP -> Classic 9-Bar."""
    six = default_six_journeys()
    return (
        six[0],
        JourneySpec(
            journey_id="coarse_soup_to_classic9",
            title="7. Coarse SOUP (+0.65) -> Classic 9-Bar (FULL_ADAPTIVE)",
            control_mode=UnifiedControlMode.FULL_ADAPTIVE,
            archetype="classic9",
            start_log_g0=0.65,
            equipped_style=BrewStylePrior.soup(),
        ),
        six[1],
        six[2],
        six[3],
        six[4],
        six[5],
    )


def run_unified_stackelberg_benchmark(
    *,
    world_model: VectorizedHydraulicGRUEnsemble,
    actor_artifact: NeubayActorArtifact,
    seq_reward: SequencePreferenceRewardEnsembleArtifact,
    h3_reward: PreferenceRewardArtifact,
    follower_value: FollowerValueSurfaceArtifact,
    eval_contexts: Sequence[PolicyShotContext],
    journeys: Sequence[JourneySpec] | None = None,
    n_bags_per_journey: int = 16,
    horizon: int = 12,
    prep_jitter_std: float = 0.06,
    bt_temperature: float = 0.30,
    control_mode_override: str | int | None = None,
    device: str = "cuda",
    seed: int = 23,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the complete end-to-end closed-loop GPU benchmark comparing 3 controllers."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    specs = tuple(journeys) if journeys is not None else default_seven_journeys()
    n_j = len(specs)
    n_bags = int(n_bags_per_journey)
    total_bags = n_j * n_bags
    dose_g = 18.0
    lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE

    actor = actor_from_artifact(actor_artifact, device=dev).eval()
    scorer = GpuSequenceRewardEnsembleScorer(seq_reward, device=dev)
    arch_histories = _build_archetype_histories(eval_contexts, scorer)

    sim_open = NeubayClosedLoopSimulator(
        world_model,
        h3_reward,
        actor_artifact.safety_config,
        device=dev,
        sequence_reward_scorer=scorer,
        use_sequence_history_encoder=True,
    )
    tight_safety = PolicySafetyConfig(
        min_pressure_bar=0.5,
        max_pressure_bar=10.5,
        max_pressure_slew_bar_s=3.0,
        default_flow_limit_ml_s=6.0,
        min_flow_ml_s=0.4,
        max_flow_ml_s=8.0,
        max_flow_slew_ml_s2=4.0,
        min_yield_stop_g=15.0,
        max_yield_stop_g=85.0,
        min_yield_ratio_mult=0.88,
        max_yield_ratio_mult=1.12,
        min_shot_steps=20,
        max_shot_steps=240,
    )
    sim_tight = NeubayClosedLoopSimulator(
        world_model,
        h3_reward,
        tight_safety,
        device=dev,
        sequence_reward_scorer=scorer,
        use_sequence_history_encoder=True,
    )

    # Pre-generate IDENTICAL random streams (WM pucks, unknown grinder slopes, prep jitter, BT noise)
    # so all 3 controllers are compared apples-to-apples on the exact same physical espresso setups!
    rng = np.random.default_rng(seed)
    wm_n = int(world_model.ensemble_size)
    bag_wm_members = [int(rng.integers(0, wm_n)) for _ in range(total_bags)]
    bag_true_beta_g = rng.uniform(0.075, 0.135, size=total_bags).astype(np.float64)
    bag_prep_jitter = rng.normal(0.0, float(prep_jitter_std), size=(horizon, total_bags)).astype(np.float64)
    bag_bt_u = rng.uniform(0.0, 1.0, size=(horizon, total_bags)).astype(np.float64)
    bag_journey_idx = [j for j in range(n_j) for _ in range(n_bags)]

    ep_stubs = [
        _make_stub_episode(
            dose_g=dose_g,
            temperature_c=specs[bag_journey_idx[b]].equipped_style.default_temperature_c,
            target_yield_g=specs[bag_journey_idx[b]].equipped_style.suggested_yield_g(dose_g),
            log_g0=specs[bag_journey_idx[b]].start_log_g0,
        )
        for b in range(total_bags)
    ]

    # Precompute oracle histories aligned with every bag index.
    bag_oracle_seq_h = [arch_histories[specs[bag_journey_idx[b]].archetype][0] for b in range(total_bags)]
    bag_oracle_h3_h = [arch_histories[specs[bag_journey_idx[b]].archetype][1] for b in range(total_bags)]

    controller_ids = ("cold_static", "current_system", "unified_stackelberg")
    raw_results: dict[str, dict[str, np.ndarray]] = {}

    for ctrl_id in controller_ids:
        if verbose:
            print(f"[unified-benchmark] Running controller={ctrl_id!r} ({n_j} journeys x {n_bags} bags x {horizon} shots)...")

        shot_u = np.zeros((horizon, total_bags), dtype=np.float64)
        shot_h3 = np.zeros((horizon, total_bags), dtype=np.float64)
        shot_hit = np.zeros((horizon, total_bags), dtype=bool)
        shot_to = np.zeros((horizon, total_bags), dtype=bool)
        shot_lg = np.zeros((horizon, total_bags), dtype=np.float64)
        shot_pk_p = np.zeros((horizon, total_bags), dtype=np.float64)
        shot_rat = np.zeros((horizon, total_bags), dtype=np.float64)
        shot_fm = np.zeros((horizon, total_bags), dtype=np.float64)
        hw_moves = np.zeros(total_bags, dtype=np.int64)
        safety_viols = np.zeros(total_bags, dtype=np.int64)
        confounded_moves = np.zeros(total_bags, dtype=np.int64)

        # Per-bag controller state
        cur_grind = np.zeros(total_bags, dtype=np.float64)
        cur_dose = np.full(total_bags, dose_g, dtype=np.float64)
        inc_util = np.full(total_bags, -1e9, dtype=np.float64)
        inc_idx = np.zeros(total_bags, dtype=np.int64)

        # `current_system` state (2D Stackelberg BO + passive DeepSets H_bean)
        cs_points: list[list[StackelbergShotPoint]] = [[] for _ in range(total_bags)]
        cs_cmps: list[list[StackelbergComparison]] = [[] for _ in range(total_bags)]
        cs_embs: list[list[np.ndarray]] = [[] for _ in range(total_bags)]
        cs_phys: list[list[np.ndarray]] = [[] for _ in range(total_bags)]
        cs_hbean_pairs: list[list[tuple[int, int]]] = [[] for _ in range(total_bags)]
        cs_cfg = StackelbergStepConfig(
            grind_min=-22.0,
            grind_max=22.0,
            grind_resolution=0.5,
            dose_min_g=16.0,
            dose_max_g=20.0,
            dose_resolution_g=0.5,
            step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            max_grind_step_uncalibrated=4.0,
            max_grind_step_calibrated=8.0,
            max_dose_step_g=0.0,  # Hold dose constant at 18g for apples-to-apples grind/profile study
            grid_dose_count=1,
        )

        # `unified_stackelberg` controllers
        uni_ctrls: list[UnifiedStackelbergController | None] = [None] * total_bags
        if ctrl_id == "unified_stackelberg":
            for b in range(total_bags):
                sp_j = specs[bag_journey_idx[b]]
                uni_ctrls[b] = UnifiedStackelbergController(
                    config=UnifiedStackelbergConfig(
                        mode=sp_j.control_mode,
                        grind_min=-22.0,
                        grind_max=22.0,
                        grind_resolution=0.5,
                        dose_min_g=16.0,
                        dose_max_g=20.0,
                        allow_dose_optimization=False,
                        step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
                        max_grind_step_uncalibrated=4.0,
                        max_grind_step_calibrated=8.0,
                        control_mode_override=control_mode_override,
                    ),
                    initial_grind_step=0.0,
                    initial_dose_g=dose_g,
                    equipped_style_prior=sp_j.equipped_style,
                    follower_value=follower_value,
                    grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.10, beta_g_std=0.04),
                    kalman_config=KalmanHydraulicsConfig(reference_dose_g=dose_g),
                )

        prev_uni_props: list[UnifiedShotProposal | None] = [None] * total_bags

        for s in range(horizon):
            open_indices: list[int] = []
            tight_indices: list[int] = []
            ctxs_by_bag: list[PolicyShotContext | None] = [None] * total_bags
            step_lg_by_bag = np.zeros(total_bags, dtype=np.float64)
            step_ts_by_bag = np.zeros(total_bags, dtype=np.float64)
            step_prop_by_bag: list[UnifiedShotProposal | None] = [None] * total_bags

            for b in range(total_bags):
                j_spec = specs[bag_journey_idx[b]]
                ts_s = float(s) * j_spec.dt_days_per_shot * 86400.0
                step_ts_by_bag[b] = ts_s

                prev_g = float(cur_grind[b])
                use_tight = False
                actor_sh: PrecomputedSequenceHistory | None = None

                if ctrl_id == "cold_static":
                    next_g = 0.0
                    next_d = dose_g
                    sp_b = j_spec.equipped_style
                    if control_mode_override is not None:
                        sp_b = apply_control_mode_override(sp_b, control_mode_override)
                    y_hint = float(sp_b.suggested_yield_g(next_d))

                elif ctrl_id == "current_system":
                    sp_b = j_spec.equipped_style
                    if control_mode_override is not None:
                        sp_b = apply_control_mode_override(sp_b, control_mode_override)
                    next_d = dose_g
                    y_hint = float(sp_b.suggested_yield_g(next_d))
                    if s == 0:
                        next_g = 0.0
                    else:
                        bo_res = run_stackelberg_2d_bo_step(
                            points=cs_points[b],
                            comparisons=cs_cmps[b],
                            anchor_index=int(inc_idx[b]),
                            config=cs_cfg,
                            style_prior=sp_b,
                            follower_value=follower_value,
                            grinder_prior=GrinderHydraulicsPrior(beta_g_mean=0.10, beta_g_std=0.04),
                            kalman_config=KalmanHydraulicsConfig(reference_dose_g=dose_g),
                            query_timestamp_s=ts_s,
                        )
                        next_g = float(bo_res.next_grind_step)
                        # Stage 2 passive H_bean turns on after initial dial-in (>= Shot 4) when pairs exist.
                        if s >= 3 and cs_hbean_pairs[b]:
                            emb_tbl = np.stack(cs_embs[b], axis=1)  # (K_R, N_shots, E)
                            phys_tbl = np.stack(cs_phys[b], axis=0)
                            actor_sh = scorer.build_history_from_emb_table(
                                emb_tbl,
                                winner_indices=[p[0] for p in cs_hbean_pairs[b]],
                                loser_indices=[p[1] for p in cs_hbean_pairs[b]],
                                confidences=[1.0] * len(cs_hbean_pairs[b]),
                                prior_indices=list(range(len(cs_embs[b]))),
                                phys_table=phys_tbl,
                            )

                else:  # unified_stackelberg
                    u_ctrl = uni_ctrls[b]
                    assert u_ctrl is not None
                    prop = u_ctrl.suggest_next_shot(now_timestamp_s=ts_s)
                    step_prop_by_bag[b] = prop
                    next_g = float(prop.grind_step)
                    next_d = float(prop.dose_g)
                    sp_b = prop.style_prior
                    y_hint = float(prop.target_yield_hint_g)
                    use_tight = bool(s > 0 or j_spec.control_mode == UnifiedControlMode.PROFILE_LOCKED)

                    # Zero-trust audit: check hard safety bounds & strict single-axis non-confounding!
                    if not (-22.0 <= next_g <= 22.0 and 16.0 <= next_d <= 20.0):
                        safety_viols[b] += 1
                    step_cap = 8.0 if u_ctrl.kalman.slope_calibrated else 4.0
                    if s > 0 and abs(next_g - prev_g) > step_cap + 1e-4:
                        safety_viols[b] += 1
                    if s > 0:
                        if prop.axis == UnifiedDecisionAxis.PROFILE_INTENT and (
                            abs(prop.grind_delta_steps) > 1e-6 or abs(prop.dose_delta_g) > 1e-6
                        ):
                            confounded_moves[b] += 1
                        if (
                            prop.axis == UnifiedDecisionAxis.HARDWARE_GRIND_DOSE
                            and j_spec.control_mode == UnifiedControlMode.FULL_ADAPTIVE
                            and u_ctrl.comparison_count >= 1
                            and u_ctrl.incumbent_observation is not None
                        ):
                            inc_o = u_ctrl.incumbent_observation
                            exp_it = u_ctrl.verified_intent_for_observation(inc_o)
                            if (
                                abs(prop.intent.target_ratio - exp_it.target_ratio) > 0.02
                                or abs(prop.intent.max_pressure_bar - exp_it.max_pressure_bar) > 0.02
                            ):
                                confounded_moves[b] += 1
                    prev_uni_props[b] = prop

                if s > 0 and abs(next_g - prev_g) >= 0.25:
                    hw_moves[b] += 1
                cur_grind[b] = next_g
                cur_dose[b] = next_d

                # Real physical puck permeability = start + true_beta_g * grind + aging_drift + prep_jitter!
                aging_shots = max(0, s - j_spec.aging_start_shot + 1) if j_spec.aging_delta_log_g0_per_shot != 0.0 else 0
                aging_shift = float(aging_shots) * float(j_spec.aging_delta_log_g0_per_shot)
                true_lg = j_spec.start_log_g0 + bag_true_beta_g[b] * next_g + aging_shift + bag_prep_jitter[s, b]
                step_lg_by_bag[b] = float(np.clip(true_lg, lo_g, hi_g))

                bc, hf, hlc, hm = scorer.build_actor_history_inputs(
                    actor_sh,
                    dose_in_g=next_d,
                    target_yield_hint_g=y_hint,
                    roast_level_code=0.0,
                    style_prior=sp_b,
                    history_encoding_mode=actor_artifact.history_encoding_mode,
                )
                ctxs_by_bag[b] = PolicyShotContext(
                    episode_id=f"{ctrl_id}_b{b}_s{s}",
                    user_id=f"user_{b}",
                    episode=ep_stubs[b],
                    history=BeanPreferenceHistory.empty(),
                    roast_level_code=0.0,
                    target_yield_hint_g=y_hint,
                    bean_context=bc,
                    human_h3_reward=0.0,
                    style_prior=sp_b,
                    hist_pair_feats=hf,
                    hist_pair_log_conf=hlc,
                    hist_pair_mask=hm,
                    seq_history_cache=actor_sh,
                )
                if use_tight:
                    tight_indices.append(b)
                else:
                    open_indices.append(b)

            # Execute batched GPU world-model rollouts (split only by open vs tight yield corridor).
            for sim_use, idxs in ((sim_open, open_indices), (sim_tight, tight_indices)):
                if not idxs:
                    continue
                sub_ctxs = [ctxs_by_bag[b] for b in idxs]
                assert all(c is not None for c in sub_ctxs)
                rb = sim_use.rollout_batch(
                    actor,
                    sub_ctxs,  # type: ignore[arg-type]
                    rng=np.random.default_rng(1000 + s),
                    deterministic=True,
                    fixed_member_indices=[bag_wm_members[b] for b in idxs],
                    puck_log_g0_override=[float(step_lg_by_bag[b]) for b in idxs],
                    score_seq_histories=[bag_oracle_seq_h[b] for b in idxs],
                    return_features=True,
                )
                # Independent cross-family judge H3-v2 scoring!
                if int(rb.safety_violations) > 0:
                    safety_viols[idxs[0]] += int(rb.safety_violations)
                h3_feats = _extract_batch_features(rb, sub_ctxs)  # type: ignore[arg-type]
                if ctrl_id == "current_system":
                    assert rb.extracted_seq_obs is not None
                    ep_embs = scorer.encode_observations_base_embs(rb.extracted_seq_obs)  # (K_R, B, E)
                else:
                    ep_embs = None

                for local_i, b in enumerate(idxs):
                    j_spec = specs[bag_journey_idx[b]]
                    ep_r = rb.episodes[local_i]
                    pk_p = float(rb.peak_pressures_bar[local_i])
                    mn_p = float(rb.mean_pressures_bar[local_i])
                    rat = float(rb.final_yields_g[local_i]) / max(float(cur_dose[b]), 1.0)
                    t_s = float(rb.shot_times_s[local_i])
                    fm = float(np.mean(ep_r.obs[:, 11] > 0.5)) if ep_r.obs.shape[1] >= 12 else 0.0
                    to_f = bool(int(ep_r.obs.shape[0]) >= 239)
                    r_a3 = float(rb.h3_rewards[local_i])
                    r_h3_cross = float(h3_reward.score(h3_feats[local_i], history=bag_oracle_h3_h[b]))

                    u_val, is_hit = _archetype_utility_and_hit(
                        j_spec.archetype,
                        r_a3=r_a3,
                        peak_p=pk_p,
                        mean_p=mn_p,
                        ratio=rat,
                        shot_time_s=t_s,
                        flow_mode_frac=fm,
                        timed_out=to_f,
                    )

                    shot_u[s, b] = u_val
                    shot_h3[s, b] = r_h3_cross
                    shot_hit[s, b] = is_hit
                    shot_to[s, b] = to_f
                    shot_lg[s, b] = float(step_lg_by_bag[b])
                    shot_pk_p[s, b] = pk_p
                    shot_rat[s, b] = rat
                    shot_fm[s, b] = fm

                    # Noisy Bradley-Terry comparison vs. current incumbent (shared noise stream across controllers!).
                    if s == 0:
                        won = True
                        inc_util[b] = u_val
                        inc_idx[b] = 0
                    else:
                        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (u_val - float(inc_util[b])) / float(bt_temperature)))))
                        won = bool(bag_bt_u[s, b] < prob)

                    if ctrl_id == "current_system":
                        assert ep_embs is not None and rb.extracted_seq_obs is not None
                        cs_points[b].append(
                            StackelbergShotPoint(
                                grind_step=float(cur_grind[b]),
                                dose_g=float(cur_dose[b]),
                                target_yield_g=float(j_spec.equipped_style.suggested_yield_g(float(cur_dose[b]))),
                                timestamp_s=float(step_ts_by_bag[b]),
                                has_observed_log_g0=True,
                                observed_log_g0=float(step_lg_by_bag[b]),
                            )
                        )
                        cs_embs[b].append(ep_embs[:, local_i, :].astype(np.float32).copy())
                        cs_phys[b].append(extract_shot_physical_summary_8d_from_sequence(rb.extracted_seq_obs[local_i]))
                        if s > 0:
                            anc_i = int(inc_idx[b])
                            lbl = PreferenceLabel.NEW_BETTER if won else PreferenceLabel.ANCHOR_BETTER
                            cs_cmps[b].append(StackelbergComparison(new_idx=s, anchor_idx=anc_i, label=lbl))
                            if shots_have_meaningful_contrast(cs_embs[b][s][0], cs_embs[b][anc_i][0], min_l2_dist=0.35):
                                cs_hbean_pairs[b].append((s, anc_i) if won else (anc_i, s))
                            if won:
                                inc_idx[b] = s
                                inc_util[b] = u_val

                    elif ctrl_id == "unified_stackelberg":
                        u_ctrl = uni_ctrls[b]
                        assert u_ctrl is not None
                        sid = f"s{s}"
                        # Use steady-state p85 extraction pressure (immune to 1-tick pump-start transient spikes)
                        # while oracle utility & %Hit above still judge true raw `peak_p = max(P)` honestly!
                        p_series = ep_r.obs[:, 0] * 10.0
                        reg_p = float(np.percentile(p_series, 85)) if p_series.size >= 4 else pk_p
                        # Zero-trust: record ACTUAL realized telemetry alongside the executed profile ceiling/target
                        # (the controller independently verifies follow-through against realized telemetry).
                        prop_b = step_prop_by_bag[b]
                        u_ctrl.record_shot(
                            UnifiedShotObservation(
                                shot_id=sid,
                                timestamp_s=float(step_ts_by_bag[b]),
                                actual_grind_step=float(cur_grind[b]),
                                actual_dose_g=float(cur_dose[b]),
                                observed_log_g0=float(step_lg_by_bag[b]),
                                realized_ratio=float(np.clip(rat, 0.5, 7.5)),
                                realized_peak_pressure_bar=float(np.clip(reg_p, 0.3, 12.5)),
                                realized_flow_mode_frac=float(np.clip(fm, 0.0, 1.0)),
                                shot_time_s=float(np.clip(t_s, 1.5, 120.0)),
                                timed_out=to_f,
                                aborted_or_ignored=False,
                                temperature_c=float(
                                    prop_b.style_prior.default_temperature_c
                                    if prop_b is not None
                                    else j_spec.equipped_style.default_temperature_c
                                ),
                                applied_target_ratio=float(prop_b.intent.target_ratio) if prop_b is not None else None,
                                applied_max_pressure_bar=(
                                    float(prop_b.intent.max_pressure_bar) if prop_b is not None else None
                                ),
                            )
                        )
                        if s > 0:
                            anc_sid = u_ctrl.incumbent_shot_id
                            assert anc_sid is not None and anc_sid != sid
                            lbl = PreferenceLabel.NEW_BETTER if won else PreferenceLabel.ANCHOR_BETTER
                            u_ctrl.record_comparison(sid, anc_sid, lbl)
                            if won:
                                inc_idx[b] = s
                                inc_util[b] = u_val

        raw_results[ctrl_id] = {
            "shot_u": shot_u,
            "shot_h3": shot_h3,
            "shot_hit": shot_hit,
            "shot_to": shot_to,
            "shot_lg": shot_lg,
            "shot_pk_p": shot_pk_p,
            "shot_rat": shot_rat,
            "shot_fm": shot_fm,
            "hw_moves": hw_moves,
            "safety_viols": safety_viols,
            "confounded_moves": confounded_moves,
        }

    # Aggregate per-journey metrics & cross-controller deltas.
    summaries: list[JourneyControllerMetrics] = []
    for j, j_spec in enumerate(specs):
        sl = slice(j * n_bags, (j + 1) * n_bags)
        cold_cum12 = float(np.mean(raw_results["cold_static"]["shot_u"][:, sl]))
        curr_cum12 = float(np.mean(raw_results["current_system"]["shot_u"][:, sl]))
        cold_h3_912 = float(np.mean(raw_results["cold_static"]["shot_h3"][8:, sl]))

        for ctrl_id in controller_ids:
            r = raw_results[ctrl_id]
            u_j = r["shot_u"][:, sl]
            h3_j = r["shot_h3"][:, sl]
            hit_j = r["shot_hit"][:, sl]
            to_j = r["shot_to"][:, sl]
            cum12 = float(np.mean(u_j))
            h3_912 = float(np.mean(h3_j[8:]))
            summaries.append(
                JourneyControllerMetrics(
                    journey_id=j_spec.journey_id,
                    controller_id=ctrl_id,
                    n_bags=n_bags,
                    horizon=horizon,
                    shot1_utility=float(np.mean(u_j[0])),
                    shots_9_12_utility=float(np.mean(u_j[8:])),
                    cum12_mean_utility=cum12,
                    cum12_gain_vs_cold=cum12 - cold_cum12,
                    cum12_gain_vs_current=cum12 - curr_cum12,
                    best12_utility=float(np.mean(np.max(u_j, axis=0))),
                    h3_v2_shots_9_12=h3_912,
                    h3_v2_gain_vs_cold=h3_912 - cold_h3_912,
                    pct_target_s12=100.0 * float(np.mean(hit_j[-1])),
                    pct_target_shots_9_12=100.0 * float(np.mean(hit_j[8:])),
                    pct_target_any=100.0 * float(np.mean(np.any(hit_j, axis=0))),
                    mean_final_log_g0=float(np.mean(r["shot_lg"][-1, sl])),
                    mean_final_peak_p=float(np.mean(r["shot_pk_p"][-1, sl])),
                    mean_final_ratio=float(np.mean(r["shot_rat"][-1, sl])),
                    mean_final_flow_frac=float(np.mean(r["shot_fm"][-1, sl])),
                    mean_hw_moves_per_bag=float(np.mean(r["hw_moves"][sl])),
                    timeout_rate=100.0 * float(np.mean(to_j)),
                    safety_violations=int(np.sum(r["safety_viols"][sl])),
                    confounded_multi_axis_moves=int(np.sum(r["confounded_moves"][sl])),
                )
            )

    # Aggregate overall summary across all 6 journeys.
    overall: dict[str, dict[str, float | int]] = {}
    for ctrl_id in controller_ids:
        rows = [m for m in summaries if m.controller_id == ctrl_id]
        overall[ctrl_id] = {
            "mean_cum12_utility": float(np.mean([m.cum12_mean_utility for m in rows])),
            "mean_cum12_gain_vs_cold": float(np.mean([m.cum12_gain_vs_cold for m in rows])),
            "mean_cum12_gain_vs_current": float(np.mean([m.cum12_gain_vs_current for m in rows])),
            "mean_shots_9_12_utility": float(np.mean([m.shots_9_12_utility for m in rows])),
            "mean_best12_utility": float(np.mean([m.best12_utility for m in rows])),
            "mean_h3_v2_gain_vs_cold": float(np.mean([m.h3_v2_gain_vs_cold for m in rows])),
            "mean_pct_target_shots_9_12": float(np.mean([m.pct_target_shots_9_12 for m in rows])),
            "mean_hw_moves_per_bag": float(np.mean([m.mean_hw_moves_per_bag for m in rows])),
            "mean_timeout_rate": float(np.mean([m.timeout_rate for m in rows])),
            "total_safety_violations": int(sum(m.safety_violations for m in rows)),
            "total_confounded_moves": int(sum(m.confounded_multi_axis_moves for m in rows)),
        }

    return {
        "n_bags_per_journey": n_bags,
        "horizon": horizon,
        "prep_jitter_std": prep_jitter_std,
        "bt_temperature": bt_temperature,
        "control_mode_override": control_mode_override,
        "seed": seed,
        "journeys": [j.journey_id for j in specs],
        "journey_titles": {j.journey_id: j.title for j in specs},
        "metrics": [asdict(m) for m in summaries],
        "overall": overall,
    }


def render_unified_benchmark_markdown(report: dict[str, Any]) -> str:
    """Format benchmark results into a readable Markdown report."""
    n_j = len(report["journeys"])
    mode_lbl = report.get("control_mode_override") or "adaptive"
    lines = [
        f"# Unified Switching-Cost Block-Coordinate Stackelberg Benchmark ({n_j} Journeys x {report['horizon']} Shots)",
        "",
        f"- **Bags per journey**: {report['n_bags_per_journey']} | **Horizon**: {report['horizon']} shots | **Initial History**: `H_0 = empty` | **Pump Mode**: `{mode_lbl}`",
        f"- **Prep Jitter**: `sigma = {report['prep_jitter_std']:.2f}` | **BT Comparison Temp**: `tau = {report['bt_temperature']:.2f}` | **Seed**: `{report['seed']}`",
        "",
        f"## Overall Average Across All {n_j} Journeys",
        "",
        "| Controller | Cum-12 Mean | vs Cold | vs Current | Shots 9-12 | Best-12 | H3-v2 vs Cold | % Target (S9-12) | HW Moves/Bag | Timeout % | Safety Viols | Confounded |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cid in ("cold_static", "current_system", "unified_stackelberg"):
        o = report["overall"][cid]
        lines.append(
            f"| `{cid}` | {o['mean_cum12_utility']:+.4f} | {o['mean_cum12_gain_vs_cold']:+.4f} | "
            f"{o['mean_cum12_gain_vs_current']:+.4f} | {o['mean_shots_9_12_utility']:+.4f} | "
            f"{o['mean_best12_utility']:+.4f} | {o['mean_h3_v2_gain_vs_cold']:+.4f} | "
            f"{o['mean_pct_target_shots_9_12']:5.1f}% | {o['mean_hw_moves_per_bag']:4.2f} | "
            f"{o['mean_timeout_rate']:4.1f}% | {o['total_safety_violations']} | {o['total_confounded_moves']} |"
        )

    lines.append("")
    lines.append("## Per-Journey Breakdown")
    for jid in report["journeys"]:
        title = report["journey_titles"][jid]
        lines.append("")
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Controller | S1 | S9-12 | Cum-12 | vs Cold | vs Current | Best-12 | H3-v2 Δ | %Hit S9-12 (Any) | Final lg / P / R / FM | HW Moves | TO % |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |")
        for m in report["metrics"]:
            if m["journey_id"] != jid:
                continue
            final_str = f"{m['mean_final_log_g0']:+.2f} / {m['mean_final_peak_p']:.1f}b / {m['mean_final_ratio']:.2f}x / {100.0*m['mean_final_flow_frac']:.0f}%"
            lines.append(
                f"| `{m['controller_id']}` | {m['shot1_utility']:+.3f} | {m['shots_9_12_utility']:+.3f} | "
                f"{m['cum12_mean_utility']:+.3f} | {m['cum12_gain_vs_cold']:+.3f} | {m['cum12_gain_vs_current']:+.3f} | "
                f"{m['best12_utility']:+.3f} | {m['h3_v2_gain_vs_cold']:+.3f} | "
                f"{m['pct_target_shots_9_12']:4.1f}% ({m['pct_target_any']:4.1f}%) | {final_str} | "
                f"{m['mean_hw_moves_per_bag']:4.2f} | {m['timeout_rate']:4.1f}% |"
            )
    return "\n".join(lines) + "\n"
