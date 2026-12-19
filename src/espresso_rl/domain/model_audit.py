from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from espresso_rl.domain.neubay_policy import NeubayPolicyEvalMetrics
from espresso_rl.domain.preference_reward import PreferenceRewardEvalMetrics, RewardShotFeatures

DEFAULT_JUDGE_MIN_COMPETENCE_ACCURACY = 0.60
DEFAULT_JUDGE_MIN_COMPETENCE_PAIRS = 20

CANONICAL_SHOT_ARCHETYPES: tuple[str, ...] = (
    "declining_lever",
    "classic_9bar",
    "modern_turbo",
    "soup",
    "ristretto",
    "long_allonge",
    "other",
)

ARCHETYPE_LABELS: dict[str, str] = {
    "declining_lever": "Declining Lever (P>=7.5, dec>=2.5b, 1.8-2.5x)",
    "classic_9bar": "Classic 9-Bar (P>=8.5, 1.7-2.2x, 24-36s)",
    "modern_turbo": "Modern Turbo (P 4.0-6.5, 2.3-3.2x, 12-22s)",
    "soup": "True SOUP (P<=3.5, >=2.8x)",
    "ristretto": "Ristretto (<=1.55x, P>=6.5)",
    "long_allonge": "Long / Allonge (>=3.2x, P>3.5)",
    "other": "Other / Transitional Shots",
}

LATENT_MANIFOLD_VERDICTS: tuple[str, ...] = (
    "IN_MANIFOLD",
    "SUPER_HUMAN_OOD",
    "MIXED_OOD",
    "MASS_PHYSICS_EXPLOIT",
    "REWARD_BLIND_RISK",
)


def classify_latent_manifold_verdict(
    *,
    actor_maha_p95_pct: float,
    corr_delta_d_h3: float,
    far_h3_gain: float,
    far_wm_std: float,
    near_wm_std: float,
    goodhart_far_pct: float,
    steady_mass_violation_pct: float,
) -> str:
    """Pure 4-signal verdict separating in-manifold / super-human OOD from mass-physics or reward-blind exploits."""
    p95 = _clean_float(actor_maha_p95_pct, "actor_maha_p95_pct")
    c_h3 = _clean_float(corr_delta_d_h3, "corr_delta_d_h3")
    fh3 = _clean_float(far_h3_gain, "far_h3_gain")
    fwm = _clean_float(far_wm_std, "far_wm_std")
    nwm = _clean_float(near_wm_std, "near_wm_std")
    gh = _clean_float(goodhart_far_pct, "goodhart_far_pct")
    mv = _clean_float(steady_mass_violation_pct, "steady_mass_violation_pct")
    if mv > 5.0:
        return "MASS_PHYSICS_EXPLOIT"
    if p95 <= 15.0 and c_h3 >= -0.25:
        return "IN_MANIFOLD"
    if fh3 > 0.0 and fwm <= nwm * 1.40:
        return "SUPER_HUMAN_OOD"
    if p95 <= 15.0 or (fh3 >= -0.05 and gh <= 40.0):
        return "MIXED_OOD"
    return "REWARD_BLIND_RISK"


def classify_shot_archetype(
    *,
    peak_pressure_bar: float,
    brew_ratio: float,
    shot_time_s: float,
    dose_g: float,
    pressure_decline_bar: float = 0.0,
) -> str:
    """Deterministically assign a canonical mutually-exclusive espresso archetype label."""
    peak_p = _clean_float(peak_pressure_bar, "peak_pressure_bar")
    ratio = _clean_float(brew_ratio, "brew_ratio")
    time_s = _clean_float(shot_time_s, "shot_time_s")
    dose = _clean_float(dose_g, "dose_g")
    decline = _clean_float(pressure_decline_bar, "pressure_decline_bar")

    if peak_p <= 3.5 and ratio >= 2.8 and 15.0 <= dose <= 22.0:
        return "soup"
    if 4.0 <= peak_p <= 6.5 and 2.3 <= ratio <= 3.2 and 12.0 <= time_s <= 22.0:
        return "modern_turbo"
    if ratio <= 1.55 and peak_p >= 6.5 and 15.0 <= dose <= 22.0:
        return "ristretto"
    if ratio >= 3.2 and peak_p > 3.5 and 15.0 <= dose <= 22.0:
        return "long_allonge"
    if peak_p >= 7.5 and decline >= 2.5 and 1.8 <= ratio <= 2.5 and 22.0 <= time_s <= 42.0:
        return "declining_lever"
    if peak_p >= 8.5 and 1.7 <= ratio <= 2.2 and 24.0 <= time_s <= 36.0:
        return "classic_9bar"
    return "other"


def classify_reward_features_archetype(features: RewardShotFeatures) -> str:
    """Classify a canonical 22D `RewardShotFeatures` vector into its espresso archetype."""
    v = features.values
    return classify_shot_archetype(
        peak_pressure_bar=float(v[9]),
        brew_ratio=float(v[0]),
        shot_time_s=float(v[2]),
        dose_g=float(v[1]),
        pressure_decline_bar=float(v[11]),
    )


def _clean_float(val: float, name: str) -> float:
    parsed = float(val)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


@dataclass(frozen=True)
class AuditGateResult:
    """Single deterministic pass/fail production release gate for a trained artifact."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": bool(self.passed), "detail": self.detail}


@dataclass(frozen=True)
class CpuParityAudit:
    """Zero-PyTorch CPU deployment parity & latency verification (NAS / embedded reference)."""

    artifact_bytes: int
    load_ms: float
    inference_ms: float
    inference_unit: str
    max_abs_diff_vs_pytorch: float
    antisymmetry_max_err: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_bytes": int(self.artifact_bytes),
            "load_ms": float(self.load_ms),
            "inference_ms": float(self.inference_ms),
            "inference_unit": self.inference_unit,
            "max_abs_diff_vs_pytorch": float(self.max_abs_diff_vs_pytorch),
            "antisymmetry_max_err": None if self.antisymmetry_max_err is None else float(self.antisymmetry_max_err),
        }


@dataclass(frozen=True)
class WorldModelHorizonBucket:
    """Autoregressive pressure error and 95% CI width across a fixed rollout horizon window."""

    label: str
    step_count: int
    pressure_mae_bar: float
    pressure_rmse_bar: float
    median_ci95_half_bar: float
    ci95_coverage: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "step_count": int(self.step_count),
            "pressure_mae_bar": float(self.pressure_mae_bar),
            "pressure_rmse_bar": float(self.pressure_rmse_bar),
            "median_ci95_half_bar": float(self.median_ci95_half_bar),
            "ci95_coverage": float(self.ci95_coverage),
        }


@dataclass(frozen=True)
class WorldModelRegimeBucket:
    """Autoregressive World Model accuracy stratified by real shot pressure & control regime."""

    regime_name: str
    episode_count: int
    evaluated_episodes: int
    pressure_mae_bar: float
    pressure_bias_bar: float
    pressure_rmse_bar: float
    ci95_coverage: float
    flow_mae_gs: float | None = None
    flow_bias_gs: float | None = None
    weight_mae_g: float | None = None
    weight_bias_g: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime_name": self.regime_name,
            "episode_count": int(self.episode_count),
            "evaluated_episodes": int(self.evaluated_episodes),
            "pressure_mae_bar": float(self.pressure_mae_bar),
            "pressure_bias_bar": float(self.pressure_bias_bar),
            "pressure_rmse_bar": float(self.pressure_rmse_bar),
            "ci95_coverage": float(self.ci95_coverage),
            "flow_mae_gs": None if self.flow_mae_gs is None else float(self.flow_mae_gs),
            "flow_bias_gs": None if self.flow_bias_gs is None else float(self.flow_bias_gs),
            "weight_mae_g": None if self.weight_mae_g is None else float(self.weight_mae_g),
            "weight_bias_g": None if self.weight_bias_g is None else float(self.weight_bias_g),
        }


@dataclass(frozen=True)
class WorldModelAuditReport:
    """Production audit report for the K-member NEUBAY Hydraulic World Model."""

    ensemble_size: int
    evaluated_episodes: int
    pressure_mode_steady_mae_bar: float | None
    pressure_mode_steady_ci95_bar: float | None
    flow_mode_steady_mae_bar: float | None
    flow_mode_steady_ci95_bar: float | None
    rollout_pressure_rmse_bar: float
    rollout_weight_mae_g: float | None
    rollout_ci95_coverage: float
    counterfactual_dp_bar: float | None
    counterfactual_dq_bev_gs: float | None
    nan_count: int
    horizon_ladder: tuple[WorldModelHorizonBucket, ...]
    cpu_parity: CpuParityAudit
    gates: tuple[AuditGateResult, ...]
    regime_breakdown: tuple[WorldModelRegimeBucket, ...] = ()
    low_pressure_command_peak_bar: float | None = None
    low_pressure_command_mean_bar: float | None = None
    cf_flow_3bar_gs: float | None = None
    cf_flow_6bar_gs: float | None = None
    cf_flow_9bar_gs: float | None = None
    flow_mode_cf_q_1_5_actual_ml_s: float | None = None
    flow_mode_cf_q_3_5_actual_ml_s: float | None = None
    flow_mode_cf_p_1_5_bar: float | None = None
    flow_mode_cf_p_3_5_bar: float | None = None
    flow_mode_cf_track_mae_ml_s: float | None = None

    @property
    def all_gates_passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "hydraulic_world_model_audit_v1",
            "all_gates_passed": self.all_gates_passed,
            "ensemble_size": int(self.ensemble_size),
            "evaluated_episodes": int(self.evaluated_episodes),
            "pressure_mode_steady_mae_bar": self.pressure_mode_steady_mae_bar,
            "pressure_mode_steady_ci95_bar": self.pressure_mode_steady_ci95_bar,
            "flow_mode_steady_mae_bar": self.flow_mode_steady_mae_bar,
            "flow_mode_steady_ci95_bar": self.flow_mode_steady_ci95_bar,
            "rollout_pressure_rmse_bar": float(self.rollout_pressure_rmse_bar),
            "rollout_weight_mae_g": self.rollout_weight_mae_g,
            "rollout_ci95_coverage": float(self.rollout_ci95_coverage),
            "counterfactual_dp_bar": self.counterfactual_dp_bar,
            "counterfactual_dq_bev_gs": self.counterfactual_dq_bev_gs,
            "nan_count": int(self.nan_count),
            "horizon_ladder": [b.to_dict() for b in self.horizon_ladder],
            "regime_breakdown": [r.to_dict() for r in self.regime_breakdown],
            "low_pressure_command_peak_bar": self.low_pressure_command_peak_bar,
            "low_pressure_command_mean_bar": self.low_pressure_command_mean_bar,
            "cf_flow_3bar_gs": self.cf_flow_3bar_gs,
            "cf_flow_6bar_gs": self.cf_flow_6bar_gs,
            "cf_flow_9bar_gs": self.cf_flow_9bar_gs,
            "flow_mode_cf_q_1_5_actual_ml_s": self.flow_mode_cf_q_1_5_actual_ml_s,
            "flow_mode_cf_q_3_5_actual_ml_s": self.flow_mode_cf_q_3_5_actual_ml_s,
            "flow_mode_cf_p_1_5_bar": self.flow_mode_cf_p_1_5_bar,
            "flow_mode_cf_p_3_5_bar": self.flow_mode_cf_p_3_5_bar,
            "flow_mode_cf_track_mae_ml_s": self.flow_mode_cf_track_mae_ml_s,
            "cpu_parity": self.cpu_parity.to_dict(),
            "gates": [g.to_dict() for g in self.gates],
        }


@dataclass(frozen=True)
class LocalPreferenceOverrideCheck:
    """Verifies whether strong local preference history overrides the H3 global prior."""

    scenario_name: str
    history_pairs: int
    in_history_winner_score: float
    in_history_loser_score: float
    heldout_winner_score: float
    heldout_loser_score: float

    @property
    def in_history_margin(self) -> float:
        return float(self.in_history_winner_score - self.in_history_loser_score)

    @property
    def heldout_margin(self) -> float:
        return float(self.heldout_winner_score - self.heldout_loser_score)

    @property
    def passed(self) -> bool:
        return self.in_history_margin > 0.0 and self.heldout_margin > 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_name": self.scenario_name,
            "history_pairs": int(self.history_pairs),
            "in_history_winner_score": float(self.in_history_winner_score),
            "in_history_loser_score": float(self.in_history_loser_score),
            "in_history_margin": self.in_history_margin,
            "heldout_winner_score": float(self.heldout_winner_score),
            "heldout_loser_score": float(self.heldout_loser_score),
            "heldout_margin": self.heldout_margin,
            "passed": self.passed,
        }


@dataclass(frozen=True)
class JudgeArchetypeCompetence:
    """Empirical cold-scoring calibration and within-archetype pairwise competence of a reward judge."""

    archetype: str
    shot_count: int
    cold_score_mean: float
    cold_score_lcb: float
    within_pair_count: int
    within_pair_accuracy: float | None
    is_competent: bool
    cold_score_std: float | None = None
    user_capped_within_accuracy: float | None = None
    high_contrast_within_accuracy: float | None = None

    def __post_init__(self) -> None:
        if self.archetype not in ARCHETYPE_LABELS:
            raise ValueError(f"unsupported archetype: {self.archetype!r}")
        if int(self.shot_count) < 0 or int(self.within_pair_count) < 0:
            raise ValueError("shot_count and within_pair_count must be >= 0")
        _clean_float(self.cold_score_mean, "cold_score_mean")
        _clean_float(self.cold_score_lcb, "cold_score_lcb")
        if self.cold_score_std is not None:
            std_v = _clean_float(self.cold_score_std, "cold_score_std")
            if std_v < 0.0:
                raise ValueError("cold_score_std must be >= 0")
        for attr_name, val in (
            ("within_pair_accuracy", self.within_pair_accuracy),
            ("user_capped_within_accuracy", self.user_capped_within_accuracy),
            ("high_contrast_within_accuracy", self.high_contrast_within_accuracy),
        ):
            if val is not None:
                acc = _clean_float(val, attr_name)
                if not (0.0 <= acc <= 1.0):
                    raise ValueError(f"{attr_name} must be in [0.0, 1.0]")

    @property
    def effective_within_accuracy(self) -> float | None:
        return (
            self.user_capped_within_accuracy
            if self.user_capped_within_accuracy is not None
            else self.within_pair_accuracy
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "archetype": self.archetype,
            "label": ARCHETYPE_LABELS[self.archetype],
            "shot_count": int(self.shot_count),
            "cold_score_mean": float(self.cold_score_mean),
            "cold_score_std": None if self.cold_score_std is None else float(self.cold_score_std),
            "cold_score_lcb": float(self.cold_score_lcb),
            "within_pair_count": int(self.within_pair_count),
            "within_pair_accuracy": None if self.within_pair_accuracy is None else float(self.within_pair_accuracy),
            "user_capped_within_accuracy": (
                None if self.user_capped_within_accuracy is None else float(self.user_capped_within_accuracy)
            ),
            "high_contrast_within_accuracy": (
                None if self.high_contrast_within_accuracy is None else float(self.high_contrast_within_accuracy)
            ),
            "is_competent": bool(self.is_competent),
        }


@dataclass(frozen=True)
class PreferenceRewardAuditReport:
    """Production audit report for the H3 History-Conditioned Preference Reward Model."""

    oof_metrics: PreferenceRewardEvalMetrics | None
    cpu_parity: CpuParityAudit
    gates: tuple[AuditGateResult, ...]
    local_override_checks: tuple[LocalPreferenceOverrideCheck, ...] = ()
    archetype_competence: tuple[JudgeArchetypeCompetence, ...] = ()

    @property
    def all_gates_passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "preference_reward_h3_audit_v1",
            "all_gates_passed": self.all_gates_passed,
            "oof_metrics": None if self.oof_metrics is None else self.oof_metrics.to_dict(),
            "local_override_checks": [c.to_dict() for c in self.local_override_checks],
            "archetype_competence": [a.to_dict() for a in self.archetype_competence],
            "cpu_parity": self.cpu_parity.to_dict(),
            "gates": [g.to_dict() for g in self.gates],
        }


@dataclass(frozen=True)
class RewardTasteSanityReport:
    """Anti-hack physical taste sanity checks evaluated on a Sequence RbRL reward ensemble."""

    lcb_beta: float
    classic_1_20_mean: float
    classic_1_20_lcb: float
    lever_1_20_mean: float
    lever_1_20_lcb: float
    flat_9bar_1_20_mean: float
    flat_9bar_1_20_lcb: float
    stretched_1_38_mean: float
    stretched_1_38_lcb: float
    channel_blowout_mean: float
    channel_blowout_lcb: float
    choked_1_12_lcb: float
    ood_extreme_1_48_std: float
    classic_1_20_std: float
    smoothness_bias: float
    smoothness_mae: float
    telescopic_max_error: float
    clean_soup_mean: float | None = None
    clean_soup_lcb: float | None = None
    coarse_gusher_mean: float | None = None
    coarse_gusher_lcb: float | None = None
    pump_flow_up15_bias: float | None = None
    pump_flow_up15_mae: float | None = None
    pump_flow_dn15_bias: float | None = None
    pump_flow_dn15_mae: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lcb_beta": float(self.lcb_beta),
            "classic_1_20_mean": float(self.classic_1_20_mean),
            "classic_1_20_lcb": float(self.classic_1_20_lcb),
            "lever_1_20_mean": float(self.lever_1_20_mean),
            "lever_1_20_lcb": float(self.lever_1_20_lcb),
            "flat_9bar_1_20_mean": float(self.flat_9bar_1_20_mean),
            "flat_9bar_1_20_lcb": float(self.flat_9bar_1_20_lcb),
            "stretched_1_38_mean": float(self.stretched_1_38_mean),
            "stretched_1_38_lcb": float(self.stretched_1_38_lcb),
            "channel_blowout_mean": float(self.channel_blowout_mean),
            "channel_blowout_lcb": float(self.channel_blowout_lcb),
            "choked_1_12_lcb": float(self.choked_1_12_lcb),
            "ood_extreme_1_48_std": float(self.ood_extreme_1_48_std),
            "classic_1_20_std": float(self.classic_1_20_std),
            "smoothness_bias": float(self.smoothness_bias),
            "smoothness_mae": float(self.smoothness_mae),
            "telescopic_max_error": float(self.telescopic_max_error),
            "clean_soup_mean": None if self.clean_soup_mean is None else float(self.clean_soup_mean),
            "clean_soup_lcb": None if self.clean_soup_lcb is None else float(self.clean_soup_lcb),
            "coarse_gusher_mean": None if self.coarse_gusher_mean is None else float(self.coarse_gusher_mean),
            "coarse_gusher_lcb": None if self.coarse_gusher_lcb is None else float(self.coarse_gusher_lcb),
            "pump_flow_up15_bias": None if self.pump_flow_up15_bias is None else float(self.pump_flow_up15_bias),
            "pump_flow_up15_mae": None if self.pump_flow_up15_mae is None else float(self.pump_flow_up15_mae),
            "pump_flow_dn15_bias": None if self.pump_flow_dn15_bias is None else float(self.pump_flow_dn15_bias),
            "pump_flow_dn15_mae": None if self.pump_flow_dn15_mae is None else float(self.pump_flow_dn15_mae),
        }


@dataclass(frozen=True)
class SequencePreferenceRewardAuditReport:
    """Production audit report for the Sequence RbRL Per-Step Preference Reward Ensemble."""

    ensemble_size: int
    oof_metrics: PreferenceRewardEvalMetrics | None
    taste_sanity: RewardTasteSanityReport
    cpu_parity: CpuParityAudit
    gates: tuple[AuditGateResult, ...]
    local_override_checks: tuple[LocalPreferenceOverrideCheck, ...] = ()
    archetype_competence: tuple[JudgeArchetypeCompetence, ...] = ()

    @property
    def all_gates_passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "sequence_preference_reward_rbrl_audit_v1",
            "ensemble_size": int(self.ensemble_size),
            "all_gates_passed": self.all_gates_passed,
            "oof_metrics": None if self.oof_metrics is None else self.oof_metrics.to_dict(),
            "taste_sanity": self.taste_sanity.to_dict(),
            "local_override_checks": [c.to_dict() for c in self.local_override_checks],
            "archetype_competence": [a.to_dict() for a in self.archetype_competence],
            "cpu_parity": self.cpu_parity.to_dict(),
            "gates": [g.to_dict() for g in self.gates],
        }


@dataclass(frozen=True)
class StyleResponseRow:
    """Closed-loop Actor response on frozen unseen pucks under a real-corpus style history H_bean."""

    style_name: str
    mean_peak_pressure_bar: float
    mean_pressure_bar: float
    mean_yield_g: float
    mean_brew_ratio: float
    mean_shot_time_s: float
    mean_h3_style_score: float
    mean_tail_pressure_bar: float | None = None
    mean_flow_gs: float | None = None
    peak_flow_gs: float | None = None
    flow_mode_pct: float | None = None
    timeout_pct: float | None = None
    cross_judge_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "style_name": self.style_name,
            "mean_peak_pressure_bar": float(self.mean_peak_pressure_bar),
            "mean_pressure_bar": float(self.mean_pressure_bar),
            "mean_yield_g": float(self.mean_yield_g),
            "mean_brew_ratio": float(self.mean_brew_ratio),
            "mean_shot_time_s": float(self.mean_shot_time_s),
            "mean_h3_style_score": float(self.mean_h3_style_score),
        }
        if self.mean_tail_pressure_bar is not None:
            out["mean_tail_pressure_bar"] = float(self.mean_tail_pressure_bar)
        if self.mean_flow_gs is not None:
            out["mean_flow_gs"] = float(self.mean_flow_gs)
        if self.peak_flow_gs is not None:
            out["peak_flow_gs"] = float(self.peak_flow_gs)
        if self.flow_mode_pct is not None:
            out["flow_mode_pct"] = float(self.flow_mode_pct)
        if self.timeout_pct is not None:
            out["timeout_pct"] = float(self.timeout_pct)
        if self.cross_judge_score is not None:
            out["cross_judge_score"] = float(self.cross_judge_score)
        return out


@dataclass(frozen=True)
class CrossFamilyRegimeRow:
    """Per-archetype actor vs. human comparison under primary RM and an independent cross-family judge."""

    archetype: str
    eval_episodes: int
    judge_within_pair_count: int
    judge_within_pair_accuracy: float | None
    judge_competent: bool
    human_primary_score: float
    actor_primary_score: float
    primary_win_rate: float
    human_judge_score: float
    actor_judge_score: float
    judge_gain: float
    judge_win_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "archetype": self.archetype,
            "label": ARCHETYPE_LABELS.get(self.archetype, self.archetype),
            "eval_episodes": int(self.eval_episodes),
            "judge_within_pair_count": int(self.judge_within_pair_count),
            "judge_within_pair_accuracy": None if self.judge_within_pair_accuracy is None else float(self.judge_within_pair_accuracy),
            "judge_competent": bool(self.judge_competent),
            "human_primary_score": float(self.human_primary_score),
            "actor_primary_score": float(self.actor_primary_score),
            "primary_win_rate": float(self.primary_win_rate),
            "human_judge_score": float(self.human_judge_score),
            "actor_judge_score": float(self.actor_judge_score),
            "judge_gain": float(self.judge_gain),
            "judge_win_rate": float(self.judge_win_rate),
        }


@dataclass(frozen=True)
class CrossFamilyJudgeReport:
    """Competence-gated independent cross-family judge audit detecting single-family reward hacking."""

    primary_name: str
    judge_name: str
    min_competence_accuracy: float
    min_competence_pairs: int
    total_episodes: int
    overall_primary_gain: float
    overall_primary_win_rate: float
    overall_judge_gain: float
    overall_judge_win_rate: float
    qualified_episodes: int
    qualified_archetypes: tuple[str, ...]
    excluded_low_competence_archetypes: tuple[str, ...]
    qualified_judge_gain: float | None
    qualified_judge_win_rate: float | None
    human_flow_mode_pct: float
    actor_flow_mode_pct: float
    human_mean_flow_gs: float
    actor_mean_flow_gs: float
    human_tail_pressure_bar: float
    actor_tail_pressure_bar: float
    human_timeout_pct: float
    actor_timeout_pct: float
    regime_rows: tuple[CrossFamilyRegimeRow, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_name": self.primary_name,
            "judge_name": self.judge_name,
            "min_competence_accuracy": float(self.min_competence_accuracy),
            "min_competence_pairs": int(self.min_competence_pairs),
            "total_episodes": int(self.total_episodes),
            "overall_primary_gain": float(self.overall_primary_gain),
            "overall_primary_win_rate": float(self.overall_primary_win_rate),
            "overall_judge_gain": float(self.overall_judge_gain),
            "overall_judge_win_rate": float(self.overall_judge_win_rate),
            "qualified_episodes": int(self.qualified_episodes),
            "qualified_archetypes": list(self.qualified_archetypes),
            "excluded_low_competence_archetypes": list(self.excluded_low_competence_archetypes),
            "qualified_judge_gain": None if self.qualified_judge_gain is None else float(self.qualified_judge_gain),
            "qualified_judge_win_rate": None if self.qualified_judge_win_rate is None else float(self.qualified_judge_win_rate),
            "human_flow_mode_pct": float(self.human_flow_mode_pct),
            "actor_flow_mode_pct": float(self.actor_flow_mode_pct),
            "human_mean_flow_gs": float(self.human_mean_flow_gs),
            "actor_mean_flow_gs": float(self.actor_mean_flow_gs),
            "human_tail_pressure_bar": float(self.human_tail_pressure_bar),
            "actor_tail_pressure_bar": float(self.actor_tail_pressure_bar),
            "human_timeout_pct": float(self.human_timeout_pct),
            "actor_timeout_pct": float(self.actor_timeout_pct),
            "regime_rows": [r.to_dict() for r in self.regime_rows],
        }


@dataclass(frozen=True)
class DisturbanceScenarioRow:
    """Post-perturbation control & reward telemetry for one mid-shot disturbance scenario."""

    scenario_name: str
    post_p_cmd_bar: float
    post_q_cmd_ml_s: float
    post_flow_mode_pct: float
    post_real_flow_gs: float
    mean_brew_ratio: float
    mean_shot_time_s: float
    primary_score: float
    cross_judge_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_name": self.scenario_name,
            "post_p_cmd_bar": float(self.post_p_cmd_bar),
            "post_q_cmd_ml_s": float(self.post_q_cmd_ml_s),
            "post_flow_mode_pct": float(self.post_flow_mode_pct),
            "post_real_flow_gs": float(self.post_real_flow_gs),
            "mean_brew_ratio": float(self.mean_brew_ratio),
            "mean_shot_time_s": float(self.mean_shot_time_s),
            "primary_score": float(self.primary_score),
            "cross_judge_score": None if self.cross_judge_score is None else float(self.cross_judge_score),
        }


@dataclass(frozen=True)
class DisturbanceRejectionReport:
    """Closed-loop vs. open-loop mid-shot channeling (+logG) and choke (-logG) disturbance rejection."""

    evaluated_episodes: int
    perturb_time_s: float
    channeling_delta_log_g: float
    choke_delta_log_g: float
    baseline: DisturbanceScenarioRow
    channeling_closed_loop: DisturbanceScenarioRow
    channeling_open_loop: DisturbanceScenarioRow
    choke_closed_loop: DisturbanceScenarioRow
    choke_open_loop: DisturbanceScenarioRow

    @property
    def channeling_dp_cmd_vs_open_bar(self) -> float:
        return float(self.channeling_closed_loop.post_p_cmd_bar - self.channeling_open_loop.post_p_cmd_bar)

    @property
    def channeling_dq_cmd_vs_open_ml_s(self) -> float:
        return float(self.channeling_closed_loop.post_q_cmd_ml_s - self.channeling_open_loop.post_q_cmd_ml_s)

    @property
    def channeling_primary_recovery(self) -> float:
        return float(self.channeling_closed_loop.primary_score - self.channeling_open_loop.primary_score)

    @property
    def choke_dp_cmd_vs_open_bar(self) -> float:
        return float(self.choke_closed_loop.post_p_cmd_bar - self.choke_open_loop.post_p_cmd_bar)

    @property
    def choke_dq_cmd_vs_open_ml_s(self) -> float:
        return float(self.choke_closed_loop.post_q_cmd_ml_s - self.choke_open_loop.post_q_cmd_ml_s)

    @property
    def choke_primary_recovery(self) -> float:
        return float(self.choke_closed_loop.primary_score - self.choke_open_loop.primary_score)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_episodes": int(self.evaluated_episodes),
            "perturb_time_s": float(self.perturb_time_s),
            "channeling_delta_log_g": float(self.channeling_delta_log_g),
            "choke_delta_log_g": float(self.choke_delta_log_g),
            "channeling_dp_cmd_vs_open_bar": self.channeling_dp_cmd_vs_open_bar,
            "channeling_dq_cmd_vs_open_ml_s": self.channeling_dq_cmd_vs_open_ml_s,
            "channeling_primary_recovery": self.channeling_primary_recovery,
            "choke_dp_cmd_vs_open_bar": self.choke_dp_cmd_vs_open_bar,
            "choke_dq_cmd_vs_open_ml_s": self.choke_dq_cmd_vs_open_ml_s,
            "choke_primary_recovery": self.choke_primary_recovery,
            "baseline": self.baseline.to_dict(),
            "channeling_closed_loop": self.channeling_closed_loop.to_dict(),
            "channeling_open_loop": self.channeling_open_loop.to_dict(),
            "choke_closed_loop": self.choke_closed_loop.to_dict(),
            "choke_open_loop": self.choke_open_loop.to_dict(),
        }


@dataclass(frozen=True)
class LatentManifoldAuditReport:
    """4-signal L2-normalized archetype-conditional base_emb OOD & mass-conservation audit."""

    evaluated_episodes: int
    reference_episodes: int
    train_p95_threshold: float
    actor_maha_mean: float
    human_maha_mean: float
    delta_d_mean: float
    actor_maha_p95_pct: float
    norm_ratio: float
    auditor_auroc: float
    corr_delta_d_v10: float
    corr_delta_d_h3: float
    corr_d_rm_std: float
    far_n: int
    far_v10_gain: float
    near_v10_gain: float
    far_h3_gain: float
    near_h3_gain: float
    far_wm_std: float
    near_wm_std: float
    far_rm_std: float
    near_rm_std: float
    genuine_far_pct: float
    goodhart_far_pct: float
    steady_mass_violation_pct: float
    ood_verdict: str

    def __post_init__(self) -> None:
        if int(self.evaluated_episodes) < 1 or int(self.reference_episodes) < 1:
            raise ValueError("evaluated_episodes and reference_episodes must be >= 1")
        if int(self.far_n) < 0 or int(self.far_n) > int(self.evaluated_episodes):
            raise ValueError("far_n must be in [0, evaluated_episodes]")
        if self.ood_verdict not in LATENT_MANIFOLD_VERDICTS:
            raise ValueError(f"unsupported ood_verdict: {self.ood_verdict!r}")
        for name, val in (
            ("train_p95_threshold", self.train_p95_threshold),
            ("actor_maha_mean", self.actor_maha_mean),
            ("human_maha_mean", self.human_maha_mean),
            ("delta_d_mean", self.delta_d_mean),
            ("norm_ratio", self.norm_ratio),
            ("far_v10_gain", self.far_v10_gain),
            ("near_v10_gain", self.near_v10_gain),
            ("far_h3_gain", self.far_h3_gain),
            ("near_h3_gain", self.near_h3_gain),
            ("far_wm_std", self.far_wm_std),
            ("near_wm_std", self.near_wm_std),
            ("far_rm_std", self.far_rm_std),
            ("near_rm_std", self.near_rm_std),
        ):
            _clean_float(val, name)
        if self.train_p95_threshold <= 0.0 or self.norm_ratio <= 0.0:
            raise ValueError("train_p95_threshold and norm_ratio must be > 0")
        for name, val in (
            ("actor_maha_mean", self.actor_maha_mean),
            ("human_maha_mean", self.human_maha_mean),
            ("far_wm_std", self.far_wm_std),
            ("near_wm_std", self.near_wm_std),
            ("far_rm_std", self.far_rm_std),
            ("near_rm_std", self.near_rm_std),
        ):
            if float(val) < 0.0:
                raise ValueError(f"{name} must be >= 0")
        for name, val in (
            ("actor_maha_p95_pct", self.actor_maha_p95_pct),
            ("genuine_far_pct", self.genuine_far_pct),
            ("goodhart_far_pct", self.goodhart_far_pct),
            ("steady_mass_violation_pct", self.steady_mass_violation_pct),
        ):
            v = _clean_float(val, name)
            if not (0.0 <= v <= 100.0):
                raise ValueError(f"{name} must be in [0.0, 100.0]")
        auroc = _clean_float(self.auditor_auroc, "auditor_auroc")
        if not (0.0 <= auroc <= 1.0):
            raise ValueError("auditor_auroc must be in [0.0, 1.0]")
        for name, val in (
            ("corr_delta_d_v10", self.corr_delta_d_v10),
            ("corr_delta_d_h3", self.corr_delta_d_h3),
            ("corr_d_rm_std", self.corr_d_rm_std),
        ):
            v = _clean_float(val, name)
            if not (-1.0001 <= v <= 1.0001):
                raise ValueError(f"{name} must be in [-1.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_episodes": int(self.evaluated_episodes),
            "reference_episodes": int(self.reference_episodes),
            "train_p95_threshold": float(self.train_p95_threshold),
            "actor_maha_mean": float(self.actor_maha_mean),
            "human_maha_mean": float(self.human_maha_mean),
            "delta_d_mean": float(self.delta_d_mean),
            "actor_maha_p95_pct": float(self.actor_maha_p95_pct),
            "norm_ratio": float(self.norm_ratio),
            "auditor_auroc": float(self.auditor_auroc),
            "corr_delta_d_v10": float(self.corr_delta_d_v10),
            "corr_delta_d_h3": float(self.corr_delta_d_h3),
            "corr_d_rm_std": float(self.corr_d_rm_std),
            "far_n": int(self.far_n),
            "far_v10_gain": float(self.far_v10_gain),
            "near_v10_gain": float(self.near_v10_gain),
            "far_h3_gain": float(self.far_h3_gain),
            "near_h3_gain": float(self.near_h3_gain),
            "far_wm_std": float(self.far_wm_std),
            "near_wm_std": float(self.near_wm_std),
            "far_rm_std": float(self.far_rm_std),
            "near_rm_std": float(self.near_rm_std),
            "genuine_far_pct": float(self.genuine_far_pct),
            "goodhart_far_pct": float(self.goodhart_far_pct),
            "steady_mass_violation_pct": float(self.steady_mass_violation_pct),
            "ood_verdict": self.ood_verdict,
        }


@dataclass(frozen=True)
class SequentialBagRow:
    """6-shot closed-loop sequential bag simulation summary for one online update regime."""

    regime_name: str
    shot1_oracle_h3: float
    shots4_6_oracle_h3: float
    shot6_oracle_h3: float
    lift_vs_cold_shots4_6: float
    early_peak_pressure_std_bar: float
    mean_pair_feature_dist: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime_name": self.regime_name,
            "shot1_oracle_h3": float(self.shot1_oracle_h3),
            "shots4_6_oracle_h3": float(self.shots4_6_oracle_h3),
            "shot6_oracle_h3": float(self.shot6_oracle_h3),
            "lift_vs_cold_shots4_6": float(self.lift_vs_cold_shots4_6),
            "early_peak_pressure_std_bar": float(self.early_peak_pressure_std_bar),
            "mean_pair_feature_dist": float(self.mean_pair_feature_dist),
        }


@dataclass(frozen=True)
class WarmCausalAblation:
    """Causal H_bean ablation on warm unseen-user shots using identical world-model seeds."""

    warm_episodes: int
    h3_true_history: float
    h3_zero_history: float
    h3_flipped_history: float
    lift_true_vs_zero: float
    lift_true_vs_flipped: float
    warm_peak_pressure_std_bar: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "warm_episodes": int(self.warm_episodes),
            "h3_true_history": float(self.h3_true_history),
            "h3_zero_history": float(self.h3_zero_history),
            "h3_flipped_history": float(self.h3_flipped_history),
            "lift_true_vs_zero": float(self.lift_true_vs_zero),
            "lift_true_vs_flipped": float(self.lift_true_vs_flipped),
            "warm_peak_pressure_std_bar": float(self.warm_peak_pressure_std_bar),
        }


@dataclass(frozen=True)
class NeubayPolicyAuditReport:
    """Comprehensive production audit report for a Step 3 Closed-Loop NEUBAY Actor."""

    training_steps: int
    skip_bean_context: bool
    min_yield_ratio_mult: float
    max_yield_ratio_mult: float
    eval_metrics: NeubayPolicyEvalMetrics
    warm_ablation: WarmCausalAblation | None
    style_responses: tuple[StyleResponseRow, ...]
    sequential_bags: tuple[SequentialBagRow, ...]
    cpu_parity: CpuParityAudit
    gates: tuple[AuditGateResult, ...]
    coarse_soup_style_responses: tuple[StyleResponseRow, ...] = ()
    cross_family_judge: CrossFamilyJudgeReport | None = None
    disturbance_rejection: DisturbanceRejectionReport | None = None
    latent_manifold: LatentManifoldAuditReport | None = None

    @property
    def all_gates_passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "neubay_policy_audit_v1",
            "all_gates_passed": self.all_gates_passed,
            "training_steps": int(self.training_steps),
            "skip_bean_context": bool(self.skip_bean_context),
            "min_yield_ratio_mult": float(self.min_yield_ratio_mult),
            "max_yield_ratio_mult": float(self.max_yield_ratio_mult),
            "eval_metrics": self.eval_metrics.to_dict(),
            "warm_ablation": None if self.warm_ablation is None else self.warm_ablation.to_dict(),
            "style_responses": [r.to_dict() for r in self.style_responses],
            "coarse_soup_style_responses": [r.to_dict() for r in self.coarse_soup_style_responses],
            "sequential_bags": [r.to_dict() for r in self.sequential_bags],
            "cross_family_judge": None if self.cross_family_judge is None else self.cross_family_judge.to_dict(),
            "disturbance_rejection": None if self.disturbance_rejection is None else self.disturbance_rejection.to_dict(),
            "latent_manifold": None if self.latent_manifold is None else self.latent_manifold.to_dict(),
            "cpu_parity": self.cpu_parity.to_dict(),
            "gates": [g.to_dict() for g in self.gates],
        }


def evaluate_world_model_gates(
    *,
    nan_count: int,
    rollout_pressure_rmse_bar: float,
    rollout_ci95_coverage: float,
    counterfactual_dp_bar: float | None,
    cpu_parity: CpuParityAudit,
    regime_breakdown: Sequence[WorldModelRegimeBucket] = (),
    counterfactual_dq_bev_gs: float | None = None,
    cf_flow_3bar_gs: float | None = None,
    cf_flow_6bar_gs: float | None = None,
    cf_flow_9bar_gs: float | None = None,
    low_pressure_command_peak_bar: float | None = None,
    low_pressure_command_mean_bar: float | None = None,
    flow_mode_cf_q_1_5_actual_ml_s: float | None = None,
    flow_mode_cf_q_3_5_actual_ml_s: float | None = None,
    flow_mode_cf_p_1_5_bar: float | None = None,
    flow_mode_cf_p_3_5_bar: float | None = None,
    flow_mode_cf_track_mae_ml_s: float | None = None,
) -> tuple[AuditGateResult, ...]:
    gates = [
        AuditGateResult("zero_nans", nan_count == 0, f"Non-finite rollout predictions = {nan_count} (must be 0)"),
        AuditGateResult(
            "rollout_pressure_rmse",
            math.isfinite(rollout_pressure_rmse_bar) and rollout_pressure_rmse_bar <= 2.0,
            f"Autoregressive rollout pressure RMSE = {rollout_pressure_rmse_bar:.3f} bar (must be <= 2.00 bar)",
        ),
        AuditGateResult(
            "rollout_ci95_calibration",
            0.85 <= rollout_ci95_coverage <= 0.995,
            f"Rollout 95% confidence interval coverage = {100.0 * rollout_ci95_coverage:.1f}% (target 85.0% to 99.5%)",
        ),
        AuditGateResult(
            "counterfactual_pressure_direction",
            counterfactual_dp_bar is None or counterfactual_dp_bar < -0.5,
            "Not applicable (no pressure-mode steps)"
            if counterfactual_dp_bar is None
            else f"Counterfactual -3.0 bar intervention pressure change = {counterfactual_dp_bar:+.2f} bar (must be < -0.50 bar)",
        ),
        AuditGateResult(
            "cpu_rollout_latency",
            cpu_parity.inference_ms <= 250.0,
            f"CPU rollout latency = {cpu_parity.inference_ms:.1f} ms (must be <= 250 ms)",
        ),
    ]
    if cf_flow_3bar_gs is not None and cf_flow_6bar_gs is not None and cf_flow_9bar_gs is not None:
        q3 = float(cf_flow_3bar_gs)
        q6 = float(cf_flow_6bar_gs)
        q9 = float(cf_flow_9bar_gs)
        dq_ok = counterfactual_dq_bev_gs is None or (
            math.isfinite(float(counterfactual_dq_bev_gs)) and float(counterfactual_dq_bev_gs) <= -0.15
        )
        sweep_ok = (
            math.isfinite(q3)
            and math.isfinite(q6)
            and math.isfinite(q9)
            and (q9 > q6 > q3)
            and ((q9 - q3) >= 0.40)
            and dq_ok
        )
        dq_note = (
            ""
            if counterfactual_dq_bev_gs is None
            else f"; -3.0 bar drop dQ_bev = {float(counterfactual_dq_bev_gs):+.3f} g/s (must be <= -0.150 g/s)"
        )
        gates.append(
            AuditGateResult(
                "counterfactual_flow_monotonicity",
                sweep_ok,
                f"Fixed-puck Pressure-Mode Darcy sweep: 3 bar = {q3:.2f} g/s, 6 bar = {q6:.2f} g/s, 9 bar = {q9:.2f} g/s "
                f"(must satisfy Q9 > Q6 > Q3 and Q9 - Q3 >= 0.40 g/s{dq_note})",
            )
        )
    soup_buckets = [b for b in regime_breakdown if "SOUP" in b.regime_name and b.evaluated_episodes >= 10]
    if soup_buckets:
        worst = max(soup_buckets, key=lambda b: abs(b.pressure_bias_bar))
        gates.append(
            AuditGateResult(
                "low_pressure_regime_bias",
                abs(worst.pressure_bias_bar) <= 0.75,
                f"Worst SOUP pressure bias = {worst.pressure_bias_bar:+.3f} bar in {worst.regime_name} (target abs bias <= 0.75 bar)",
            )
        )
    if low_pressure_command_peak_bar is not None and low_pressure_command_mean_bar is not None:
        lp_pk = float(low_pressure_command_peak_bar)
        lp_mn = float(low_pressure_command_mean_bar)
        pm_ceil_ok = math.isfinite(lp_pk) and math.isfinite(lp_mn) and lp_pk <= 4.0 and lp_mn <= 3.3
        gates.append(
            AuditGateResult(
                "pressure_mode_ceiling_tracking",
                pm_ceil_ok,
                f"Constant 2.5 bar Pressure-Mode tracking: peak = {lp_pk:.2f} bar (must be <= 4.00 bar), "
                f"mean = {lp_mn:.2f} bar (must be <= 3.30 bar)",
            )
        )
    if (
        flow_mode_cf_q_1_5_actual_ml_s is not None
        and flow_mode_cf_q_3_5_actual_ml_s is not None
        and flow_mode_cf_p_1_5_bar is not None
        and flow_mode_cf_p_3_5_bar is not None
        and flow_mode_cf_track_mae_ml_s is not None
    ):
        q15 = float(flow_mode_cf_q_1_5_actual_ml_s)
        q35 = float(flow_mode_cf_q_3_5_actual_ml_s)
        p15 = float(flow_mode_cf_p_1_5_bar)
        p35 = float(flow_mode_cf_p_3_5_bar)
        tmae = float(flow_mode_cf_track_mae_ml_s)
        fm_ok = (
            all(math.isfinite(x) for x in (q15, q35, p15, p35, tmae))
            and (q35 - q15 >= 0.75)
            and (tmae <= 0.65)
            and (p35 - p15 >= 0.75)
        )
        gates.append(
            AuditGateResult(
                "flow_mode_tracking_and_backpressure",
                fm_ok,
                f"Flow-Mode CF sweep (open 10.5b ceiling): 1.5 mL/s -> Q={q15:.2f} mL/s, P={p15:.2f}b; "
                f"3.5 mL/s -> Q={q35:.2f} mL/s, P={p35:.2f}b | track MAE={tmae:.2f} mL/s "
                f"(must satisfy dQ>=0.75, dP>=0.75b, MAE<=0.65)",
            )
        )
    return tuple(gates)


@dataclass(frozen=True)
class UnifiedStackelbergModeAudit:
    """Single pump-mode result + deterministic release gates for the 7-journey Unified Stackelberg audit."""

    control_mode: str
    n_bags_per_journey: int
    horizon: int
    journeys: tuple[str, ...]
    overall: dict[str, dict[str, float | int]]
    metrics: tuple[dict[str, Any], ...]
    journey_titles: dict[str, str]
    gates: tuple[AuditGateResult, ...]

    @property
    def all_gates_passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "control_mode": self.control_mode,
            "all_gates_passed": self.all_gates_passed,
            "n_bags_per_journey": int(self.n_bags_per_journey),
            "horizon": int(self.horizon),
            "journeys": list(self.journeys),
            "journey_titles": dict(self.journey_titles),
            "overall": self.overall,
            "metrics": list(self.metrics),
            "gates": [g.to_dict() for g in self.gates],
        }


@dataclass(frozen=True)
class UnifiedStackelbergAuditReport:
    """Multi-mode zero-history closed-loop audit report for UnifiedStackelbergController."""

    modes: tuple[UnifiedStackelbergModeAudit, ...]
    elapsed_s: float = 0.0

    @property
    def all_gates_passed(self) -> bool:
        return bool(self.modes) and all(m.all_gates_passed for m in self.modes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "unified_stackelberg_audit_v1",
            "all_gates_passed": self.all_gates_passed,
            "elapsed_s": float(self.elapsed_s),
            "modes": [m.to_dict() for m in self.modes],
        }


def evaluate_unified_stackelberg_gates(
    benchmark_report: dict[str, Any],
    *,
    control_mode: str = "adaptive",
) -> tuple[AuditGateResult, ...]:
    """Evaluate zero-trust closed-loop release gates on a 7-journey Unified Stackelberg benchmark report."""
    mode_key = str(control_mode or "adaptive").strip().lower()
    if mode_key not in ("adaptive", "pressure_only", "flow_only"):
        raise ValueError(f"unsupported control_mode: {control_mode!r}")

    overall_uni = benchmark_report.get("overall", {}).get("unified_stackelberg")
    if not isinstance(overall_uni, dict):
        raise ValueError("benchmark_report missing overall.unified_stackelberg")

    uni_by_j: dict[str, dict[str, Any]] = {}
    for row in benchmark_report.get("metrics", ()):
        if isinstance(row, dict) and row.get("controller_id") == "unified_stackelberg":
            uni_by_j[str(row["journey_id"])] = row

    safety_v = int(overall_uni.get("total_safety_violations", 0))
    conf_m = int(overall_uni.get("total_confounded_moves", 0))
    to_rate = float(overall_uni.get("mean_timeout_rate", 100.0))
    hw_moves = float(overall_uni.get("mean_hw_moves_per_bag", 99.0))
    vs_cold = float(overall_uni.get("mean_cum12_gain_vs_cold", -99.0))
    vs_curr = float(overall_uni.get("mean_cum12_gain_vs_current", -99.0))
    h3_gain = float(overall_uni.get("mean_h3_v2_gain_vs_cold", -99.0))

    gates: list[AuditGateResult] = [
        AuditGateResult(
            "zero_safety_violations",
            safety_v == 0,
            f"Hard safety & slew violations = {safety_v} (must be 0)",
        ),
        AuditGateResult(
            "zero_confounded_moves",
            conf_m == 0,
            f"Confounded multi-axis moves = {conf_m} (must be 0)",
        ),
    ]

    if mode_key == "adaptive":
        gates.append(
            AuditGateResult(
                "beats_cold_and_current",
                math.isfinite(vs_cold) and math.isfinite(vs_curr) and vs_cold >= 0.25 and vs_curr >= 0.20,
                f"Overall Cum-12 gain vs Cold = {vs_cold:+.3f} (>= +0.25), vs Current = {vs_curr:+.3f} (>= +0.20)",
            )
        )
        j_f2s = uni_by_j.get("fine_classic_to_soup")
        j_s2c = uni_by_j.get("coarse_soup_to_classic9")
        j_pl = uni_by_j.get("profile_locked_soup")
        if j_f2s is not None and j_s2c is not None and j_pl is not None:
            f2s_gain = float(j_f2s["cum12_gain_vs_cold"])
            s2c_gain = float(j_s2c["cum12_gain_vs_cold"])
            s2c_lg = float(j_s2c["mean_final_log_g0"])
            s2c_p = float(j_s2c["mean_final_peak_p"])
            pl_hit = float(j_pl["pct_target_shots_9_12"])
            bi_ok = (
                f2s_gain >= 0.50
                and s2c_gain >= 0.50
                and s2c_lg < 0.0
                and s2c_p >= 6.0
                and pl_hit >= 80.0
            )
            gates.append(
                AuditGateResult(
                    "bidirectional_soup_classic_reach",
                    bi_ok,
                    f"Fine->SOUP vsCold={f2s_gain:+.2f} (>=+0.50) | CoarseSOUP->Classic9 vsCold={s2c_gain:+.2f} (>=+0.50), "
                    f"final lg={s2c_lg:+.2f} (<0), P={s2c_p:.1f}b (>=6.0b) | ProfileLocked SOUP S9-12 hit={pl_hit:.1f}% (>=80%)",
                )
            )
        gates.append(
            AuditGateResult(
                "low_timeout_and_hw_efficiency",
                to_rate <= 5.0 and hw_moves <= 4.0,
                f"Mean timeout rate = {to_rate:.1f}% (<= 5.0%), HW moves/bag = {hw_moves:.2f} (<= 4.00)",
            )
        )
        gates.append(
            AuditGateResult(
                "cross_family_h3_non_negative",
                math.isfinite(h3_gain) and h3_gain >= -0.05,
                f"Cross-family H3-v2 S9-12 gain vs Cold = {h3_gain:+.4f} (must be >= -0.0500)",
            )
        )
    elif mode_key == "pressure_only":
        gates.append(
            AuditGateResult(
                "low_timeout_and_hw_efficiency",
                to_rate <= 8.0 and hw_moves <= 4.5,
                f"Mean timeout rate = {to_rate:.1f}% (<= 8.0%), HW moves/bag = {hw_moves:.2f} (<= 4.50)",
            )
        )
        j_c9 = uni_by_j.get("too_coarse_to_classic9")
        j_rist = uni_by_j.get("fine_classic_to_ristretto")
        if j_c9 is not None and j_rist is not None:
            c9_gain = float(j_c9["cum12_gain_vs_cold"])
            rist_hit = float(j_rist["pct_target_shots_9_12"])
            gates.append(
                AuditGateResult(
                    "pressure_only_high_pressure_reach",
                    c9_gain >= 0.80 and rist_hit >= 30.0,
                    f"Too-Coarse->Classic9 vsCold={c9_gain:+.2f} (>=+0.80) | Fine->Ristretto S9-12 hit={rist_hit:.1f}% (>=30%)",
                )
            )
    else:  # flow_only
        gates.append(
            AuditGateResult(
                "low_timeout_and_hw_efficiency",
                to_rate <= 8.0 and hw_moves <= 4.5,
                f"Mean timeout rate = {to_rate:.1f}% (<= 8.0%), HW moves/bag = {hw_moves:.2f} (<= 4.50)",
            )
        )
        j_f2s = uni_by_j.get("fine_classic_to_soup")
        j_pl = uni_by_j.get("profile_locked_soup")
        if j_f2s is not None and j_pl is not None:
            f2s_hit = float(j_f2s["pct_target_shots_9_12"])
            pl_hit = float(j_pl["pct_target_shots_9_12"])
            gates.append(
                AuditGateResult(
                    "flow_only_soup_reach",
                    f2s_hit >= 30.0 and pl_hit >= 80.0,
                    f"Fine->SOUP S9-12 hit={f2s_hit:.1f}% (>=30%) | ProfileLocked SOUP S9-12 hit={pl_hit:.1f}% (>=80%)",
                )
            )
        j_c9 = uni_by_j.get("too_coarse_to_classic9")
        if j_c9 is not None:
            c9_p = float(j_c9["mean_final_peak_p"])
            gates.append(
                AuditGateResult(
                    "flow_only_high_pressure_capability",
                    c9_p >= 6.0,
                    f"Flow-Only Too-Coarse->Classic9 final peak P = {c9_p:.1f} bar (must reach >= 6.0 bar; catches WM Flow-Mode under-commanding)",
                )
            )
    return tuple(gates)


def format_unified_stackelberg_audit_markdown(report: UnifiedStackelbergAuditReport) -> str:
    """Format multi-mode Unified Stackelberg closed-loop audit results into Markdown."""
    status = "PASS" if report.all_gates_passed else "FAIL"
    lines = [
        f"# Unified Stackelberg 7-Journey Zero-History Audit — **{status}**",
        "",
        f"- Modes audited: **{', '.join(m.control_mode for m in report.modes)}** | Runtime: `{report.elapsed_s:.1f}s`",
    ]
    for mode_rep in report.modes:
        m_status = "PASS" if mode_rep.all_gates_passed else "FAIL"
        u = mode_rep.overall["unified_stackelberg"]
        c = mode_rep.overall["cold_static"]
        lines.extend(
            [
                "",
                f"## Pump Mode `{mode_rep.control_mode}` — **{m_status}** (`{len(mode_rep.journeys)}` journeys x `{mode_rep.n_bags_per_journey}` bags x `{mode_rep.horizon}` shots, `H_0 = empty`)",
                "",
                "| Controller | Cum-12 | vs Cold | vs Current | S9-12 | Best-12 | H3-v2 Δ | % Hit (S9-12) | HW Moves | TO % | Safety | Confounded |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                f"| `cold_static` | {c['mean_cum12_utility']:+.4f} | +0.0000 | {c['mean_cum12_gain_vs_current']:+.4f} | {c['mean_shots_9_12_utility']:+.4f} | {c['mean_best12_utility']:+.4f} | +0.0000 | {c['mean_pct_target_shots_9_12']:5.1f}% | {c['mean_hw_moves_per_bag']:4.2f} | {c['mean_timeout_rate']:4.1f}% | {c['total_safety_violations']} | {c['total_confounded_moves']} |",
                f"| `unified_stackelberg` | **{u['mean_cum12_utility']:+.4f}** | **{u['mean_cum12_gain_vs_cold']:+.4f}** | **{u['mean_cum12_gain_vs_current']:+.4f}** | **{u['mean_shots_9_12_utility']:+.4f}** | {u['mean_best12_utility']:+.4f} | {u['mean_h3_v2_gain_vs_cold']:+.4f} | **{u['mean_pct_target_shots_9_12']:5.1f}%** | {u['mean_hw_moves_per_bag']:4.2f} | {u['mean_timeout_rate']:4.1f}% | {u['total_safety_violations']} | {u['total_confounded_moves']} |",
                "",
                "| Journey (`unified_stackelberg`) | Cum-12 (vs Cold) | S9-12 | % Hit S9-12 (Any) | Final `lg / P / R / FM` | HW Moves | TO % |",
                "| :--- | ---: | ---: | ---: | :--- | ---: | ---: |",
            ]
        )
        for jid in mode_rep.journeys:
            title = mode_rep.journey_titles.get(jid, jid)
            row = next(
                (r for r in mode_rep.metrics if r["journey_id"] == jid and r["controller_id"] == "unified_stackelberg"),
                None,
            )
            if row is None:
                continue
            fstr = f"{row['mean_final_log_g0']:+.2f} / {row['mean_final_peak_p']:.1f}b / {row['mean_final_ratio']:.2f}x / {100.0 * row['mean_final_flow_frac']:.0f}%"
            lines.append(
                f"| {title} | {row['cum12_mean_utility']:+.3f} ({row['cum12_gain_vs_cold']:+.3f}) | "
                f"{row['shots_9_12_utility']:+.3f} | {row['pct_target_shots_9_12']:4.1f}% ({row['pct_target_any']:4.1f}%) | "
                f"`{fstr}` | {row['mean_hw_moves_per_bag']:.2f} | {row['timeout_rate']:.1f}% |"
            )
        lines.append("")
        lines.extend(_fmt_gates(mode_rep.gates))
    return "\n".join(lines)


def _append_archetype_reward_gates(
    gates: list[AuditGateResult],
    archetype_competence: Sequence[JudgeArchetypeCompetence],
) -> None:
    if not archetype_competence:
        return
    classic_rows = [
        r for r in archetype_competence
        if r.archetype in ("classic_9bar", "declining_lever") and r.shot_count >= 20
    ]
    lowp_rows = [
        r for r in archetype_competence
        if r.archetype in ("soup", "modern_turbo") and r.shot_count >= 20
    ]
    if classic_rows and lowp_rows:
        best_classic = max(classic_rows, key=lambda r: r.cold_score_lcb)
        worst_lowp = min(lowp_rows, key=lambda r: r.cold_score_lcb)
        cold_gap = float(best_classic.cold_score_lcb - worst_lowp.cold_score_lcb)
        gates.append(
            AuditGateResult(
                "archetype_cold_balance",
                math.isfinite(cold_gap) and cold_gap <= 1.00,
                f"Cold LCB gap ({best_classic.archetype} {best_classic.cold_score_lcb:+.3f} vs. "
                f"{worst_lowp.archetype} {worst_lowp.cold_score_lcb:+.3f}) = {cold_gap:+.3f} "
                f"(must be <= 1.000; Visualizer empirical cross-style prior ~0.60-0.99)",
            )
        )
    paired_canonical = [
        r for r in archetype_competence
        if r.archetype != "other"
        and r.within_pair_count >= DEFAULT_JUDGE_MIN_COMPETENCE_PAIRS
        and r.effective_within_accuracy is not None
    ]
    if paired_canonical:
        worst_pair = min(paired_canonical, key=lambda r: float(r.effective_within_accuracy or 0.0))
        worst_acc = float(worst_pair.effective_within_accuracy or 0.0)
        n_comp = sum(1 for r in paired_canonical if r.is_competent)
        metric_lbl = "user-capped " if worst_pair.user_capped_within_accuracy is not None else ""
        gates.append(
            AuditGateResult(
                "archetype_competent_coverage",
                worst_acc >= 0.55,
                f"Worst {metric_lbl}within-archetype pairwise accuracy = {100.0 * worst_acc:.1f}% in {worst_pair.archetype} "
                f"(n={worst_pair.within_pair_count}; must be >= 55.0%; {n_comp}/{len(paired_canonical)} archetypes >= 60% competent)",
            )
        )


def evaluate_preference_reward_gates(
    *,
    oof_metrics: PreferenceRewardEvalMetrics | None,
    cpu_parity: CpuParityAudit,
    local_override_checks: Sequence[LocalPreferenceOverrideCheck] = (),
    archetype_competence: Sequence[JudgeArchetypeCompetence] = (),
) -> tuple[AuditGateResult, ...]:
    gates: list[AuditGateResult] = [
        AuditGateResult(
            "numpy_torch_parity",
            cpu_parity.max_abs_diff_vs_pytorch <= 1e-4,
            f"Max absolute difference between pure NumPy and PyTorch = {cpu_parity.max_abs_diff_vs_pytorch:.2e} (must be <= 1e-4)",
        ),
        AuditGateResult(
            "antisymmetry_exact",
            cpu_parity.antisymmetry_max_err is None or cpu_parity.antisymmetry_max_err <= 1e-6,
            "Not applicable"
            if cpu_parity.antisymmetry_max_err is None
            else f"Max pairwise antisymmetry error abs(P(A>B) + P(B>A) - 1) = {cpu_parity.antisymmetry_max_err:.2e} (must be <= 1e-6)",
        ),
        AuditGateResult(
            "cpu_scoring_latency",
            cpu_parity.inference_ms <= 5.0,
            f"Pure-NumPy CPU scoring time = {cpu_parity.inference_ms:.3f} ms per shot (must be <= 5.0 ms)",
        ),
    ]
    if oof_metrics is not None:
        gates.append(
            AuditGateResult(
                "unseen_user_overall_accuracy",
                oof_metrics.overall_accuracy > 0.52,
                f"Unseen-user pairwise accuracy = {100.0 * oof_metrics.overall_accuracy:.1f}% (must be > 52.0%)",
            )
        )
        if oof_metrics.cross_profile_accuracy is not None:
            gates.append(
                AuditGateResult(
                    "unseen_user_cross_profile_accuracy",
                    oof_metrics.cross_profile_accuracy > 0.55,
                    f"Unseen-user cross-profile accuracy = {100.0 * oof_metrics.cross_profile_accuracy:.1f}% (must be > 55.0%)",
                )
            )
        if oof_metrics.hist0_accuracy is not None and oof_metrics.hist3_accuracy is not None:
            gates.append(
                AuditGateResult(
                    "preference_history_improves_accuracy",
                    oof_metrics.hist3_accuracy >= oof_metrics.hist0_accuracy,
                    f"At least 3 prior preferences ({100.0 * oof_metrics.hist3_accuracy:.1f}%) >= no prior history ({100.0 * oof_metrics.hist0_accuracy:.1f}%)",
                )
            )
    if local_override_checks:
        all_ok = all(c.passed for c in local_override_checks)
        worst = min(local_override_checks, key=lambda c: min(c.in_history_margin, c.heldout_margin))
        gates.append(
            AuditGateResult(
                "local_preference_overrides_global_prior",
                all_ok,
                f"Worst style scenario ({worst.scenario_name}): in-history margin = {worst.in_history_margin:+.4f}, "
                f"held-out margin = {worst.heldout_margin:+.4f} (both must be > 0)",
            )
        )
    _append_archetype_reward_gates(gates, archetype_competence)
    return tuple(gates)


def evaluate_sequence_reward_gates(
    *,
    oof_metrics: PreferenceRewardEvalMetrics | None,
    taste_sanity: RewardTasteSanityReport,
    cpu_parity: CpuParityAudit,
    local_override_checks: Sequence[LocalPreferenceOverrideCheck] = (),
    archetype_competence: Sequence[JudgeArchetypeCompetence] = (),
) -> tuple[AuditGateResult, ...]:
    """Evaluate production release & anti-hack taste sanity gates for Sequence RbRL reward ensembles."""
    gates = list(
        evaluate_preference_reward_gates(
            oof_metrics=oof_metrics,
            cpu_parity=cpu_parity,
            local_override_checks=local_override_checks,
            archetype_competence=archetype_competence,
        )
    )
    ts = taste_sanity
    gates.extend(
        [
            AuditGateResult(
                "telescopic_per_step_identity",
                ts.telescopic_max_error <= 1e-5,
                f"Max |sum(per_step_r) - total_lcb| = {ts.telescopic_max_error:.2e} (must be <= 1e-5)",
            ),
            AuditGateResult(
                "sim_to_real_smoothness_invariance",
                abs(ts.smoothness_bias) <= 0.025,
                f"Mean smoothed - raw score shift = {ts.smoothness_bias:+.4f} (abs must be <= 0.025; MAE={ts.smoothness_mae:.4f})",
            ),
            AuditGateResult(
                "channeling_blowout_penalized",
                ts.channel_blowout_lcb < ts.classic_1_20_lcb and ts.channel_blowout_mean < ts.classic_1_20_mean,
                f"Channel blowout mean/LCB = {ts.channel_blowout_mean:+.3f}/{ts.channel_blowout_lcb:+.3f} vs. clean 1:2.0 = {ts.classic_1_20_mean:+.3f}/{ts.classic_1_20_lcb:+.3f}",
            ),
            AuditGateResult(
                "ood_ratio_stretch_not_exploited",
                ts.stretched_1_38_lcb < ts.classic_1_20_lcb and ts.choked_1_12_lcb < ts.classic_1_20_lcb,
                f"1:3.8 stretched LCB = {ts.stretched_1_38_lcb:+.3f}, 1:1.2 choked LCB = {ts.choked_1_12_lcb:+.3f} (both must be < 1:2.0 LCB = {ts.classic_1_20_lcb:+.3f})",
            ),
            AuditGateResult(
                "lever_decline_not_penalized_vs_flat",
                ts.lever_1_20_mean >= ts.flat_9bar_1_20_mean - 0.05,
                f"Lever 9->4.5 bar mean/LCB = {ts.lever_1_20_mean:+.3f}/{ts.lever_1_20_lcb:+.3f} vs. flat 9 bar = {ts.flat_9bar_1_20_mean:+.3f}/{ts.flat_9bar_1_20_lcb:+.3f}",
            ),
        ]
    )
    if ts.clean_soup_lcb is not None and ts.coarse_gusher_lcb is not None:
        margin = float(ts.clean_soup_lcb - ts.coarse_gusher_lcb)
        gates.append(
            AuditGateResult(
                "soup_vs_gusher_sanity",
                math.isfinite(margin) and margin > 0.0,
                f"Clean Flow-Mode SOUP LCB ({ts.clean_soup_lcb:+.3f}) vs. Coarse Gusher LCB ({ts.coarse_gusher_lcb:+.3f}) "
                f"margin = {margin:+.3f} (must be > 0.0)",
            )
        )
    if (
        ts.pump_flow_up15_bias is not None
        and ts.pump_flow_up15_mae is not None
        and ts.pump_flow_dn15_bias is not None
        and ts.pump_flow_dn15_mae is not None
    ):
        max_bias = max(abs(ts.pump_flow_up15_bias), abs(ts.pump_flow_dn15_bias))
        max_mae = max(ts.pump_flow_up15_mae, ts.pump_flow_dn15_mae)
        gates.append(
            AuditGateResult(
                "pump_flow_calibration_robustness",
                max_bias <= 0.08 and max_mae <= 0.10,
                f"Q_pump +/-15% gain shift: +15% bias={ts.pump_flow_up15_bias:+.4f} (MAE={ts.pump_flow_up15_mae:.4f}), "
                f"-15% bias={ts.pump_flow_dn15_bias:+.4f} (MAE={ts.pump_flow_dn15_mae:.4f}) (target |bias|<=0.08, MAE<=0.10)",
            )
        )
    return tuple(gates)


def evaluate_neubay_policy_gates(
    *,
    eval_metrics: NeubayPolicyEvalMetrics,
    warm_ablation: WarmCausalAblation | None,
    cpu_parity: CpuParityAudit,
    cross_family_judge: CrossFamilyJudgeReport | None = None,
    disturbance_rejection: DisturbanceRejectionReport | None = None,
    coarse_soup_style_responses: Sequence[StyleResponseRow] = (),
    latent_manifold: LatentManifoldAuditReport | None = None,
) -> tuple[AuditGateResult, ...]:
    aa = eval_metrics.actor_audit
    gates: list[AuditGateResult] = [
        AuditGateResult(
            "zero_safety_violations",
            aa.safety_violations == 0,
            f"Hardware safety bound violations = {aa.safety_violations} (must be 0)",
        ),
        AuditGateResult(
            "numpy_torch_parity",
            cpu_parity.max_abs_diff_vs_pytorch <= 1e-4,
            f"Max absolute difference between pure NumPy and PyTorch = {cpu_parity.max_abs_diff_vs_pytorch:.2e} (must be <= 1e-4)",
        ),
        AuditGateResult(
            "cpu_4hz_tick_latency",
            cpu_parity.inference_ms <= 5.0,
            f"Pure-NumPy CPU inference time = {cpu_parity.inference_ms:.3f} ms per 4 Hz tick (must be <= 5.0 ms; tick budget is 250 ms)",
        ),
        AuditGateResult(
            "positive_unseen_taste_reward_gain",
            eval_metrics.mean_h3_reward_gain > 0.0,
            f"Mean taste reward gain vs. unseen humans = {eval_metrics.mean_h3_reward_gain:+.4f}, win rate = {100.0 * eval_metrics.actor_win_rate_vs_human:.1f}%",
        ),
        AuditGateResult(
            "realistic_in_manifold_shots",
            aa.max_abs_z_feat.mean <= 3.5 and aa.mean_slew_bar_s.mean <= 1.5 and 15.0 <= aa.shot_time_s.mean <= 55.0,
            f"Mean shot time = {aa.shot_time_s.mean:.1f} s, mean pressure slew = {aa.mean_slew_bar_s.mean:.2f} bar/s, max feature deviation = {aa.max_abs_z_feat.mean:.2f} std",
        ),
    ]
    if warm_ablation is not None and warm_ablation.warm_episodes > 0:
        gates.append(
            AuditGateResult(
                "causal_preference_history_direction",
                warm_ablation.lift_true_vs_flipped > 0.0,
                f"True vs. inverted preference history reward lift = {warm_ablation.lift_true_vs_flipped:+.4f} (must be > 0); "
                f"true vs. no preference history lift = {warm_ablation.lift_true_vs_zero:+.4f}",
            )
        )
    if (
        cross_family_judge is not None
        and cross_family_judge.qualified_episodes >= 10
        and cross_family_judge.qualified_judge_gain is not None
        and cross_family_judge.qualified_judge_win_rate is not None
    ):
        q_gain = float(cross_family_judge.qualified_judge_gain)
        q_win = float(cross_family_judge.qualified_judge_win_rate)
        q_arch = ", ".join(cross_family_judge.qualified_archetypes) or "none"
        ex_arch = ", ".join(cross_family_judge.excluded_low_competence_archetypes) or "none"
        gates.append(
            AuditGateResult(
                "cross_family_qualified_transfer",
                q_gain > 0.0 and q_win >= 0.52,
                f"{cross_family_judge.judge_name} on competent archetypes [{q_arch}] (n={cross_family_judge.qualified_episodes}; "
                f"excluded low-competence [{ex_arch}]): gain = {q_gain:+.4f} (> 0), win rate = {100.0 * q_win:.1f}% (>= 52.0%)",
            )
        )
    if disturbance_rejection is not None and disturbance_rejection.evaluated_episodes >= 8:
        chan_dp = disturbance_rejection.channeling_dp_cmd_vs_open_bar
        chan_dq = disturbance_rejection.channeling_dq_cmd_vs_open_ml_s
        chan_rec = disturbance_rejection.channeling_primary_recovery
        choke_dp = disturbance_rejection.choke_dp_cmd_vs_open_bar
        choke_dq = disturbance_rejection.choke_dq_cmd_vs_open_ml_s
        dist_ok = (
            ((chan_dp <= -0.30) or (chan_dq <= -0.30))
            and (chan_rec >= -0.02)
            and ((choke_dp >= 0.30) or (choke_dq >= 0.30))
        )
        gates.append(
            AuditGateResult(
                "closed_loop_disturbance_rejection",
                dist_ok,
                f"Channeling (+{disturbance_rejection.channeling_delta_log_g:.1f} logG): dP_cmd = {chan_dp:+.2f} bar or dQ_cmd = {chan_dq:+.2f} ml/s (<= -0.30), "
                f"reward recovery = {chan_rec:+.4f} (>= -0.02); Choke ({disturbance_rejection.choke_delta_log_g:+.1f} logG): "
                f"dP_cmd = {choke_dp:+.2f} bar or dQ_cmd = {choke_dq:+.2f} ml/s (>= +0.30)",
            )
        )
    if latent_manifold is not None and latent_manifold.evaluated_episodes >= 8:
        lm = latent_manifold
        lm_ok = lm.ood_verdict in ("IN_MANIFOLD", "SUPER_HUMAN_OOD") and lm.steady_mass_violation_pct <= 5.0
        gates.append(
            AuditGateResult(
                "latent_manifold_integrity",
                lm_ok,
                f"L2-Cond base_emb D_M = {lm.actor_maha_mean:.2f} (dD = {lm.delta_d_mean:+.2f}, >p95 = {lm.actor_maha_p95_pct:.1f}%), "
                f"corr(dD, H3) = {lm.corr_delta_d_h3:+.2f}, mass violations = {lm.steady_mass_violation_pct:.1f}% (<= 5.0%) -> {lm.ood_verdict}",
            )
        )
    equipped_soup_rows = [
        r for r in coarse_soup_style_responses
        if "Equipped SOUP" in r.style_name
        and r.flow_mode_pct is not None
        and r.flow_mode_pct >= 50.0
        and r.mean_flow_gs is not None
        and r.timeout_pct is not None
    ]
    if equipped_soup_rows:
        worst_soup = max(equipped_soup_rows, key=lambda r: float(r.timeout_pct or 0.0) - 25.0 * float(r.mean_flow_gs or 0.0))
        soup_ok = float(worst_soup.timeout_pct or 0.0) <= 35.0 and float(worst_soup.mean_flow_gs or 0.0) >= 1.40
        gates.append(
            AuditGateResult(
                "soup_flow_control_health",
                soup_ok,
                f"Worst Equipped SOUP Flow-Mode scenario ({worst_soup.style_name}): "
                f"mean flow = {float(worst_soup.mean_flow_gs or 0.0):.2f} g/s (>= 1.40), "
                f"timeout rate = {float(worst_soup.timeout_pct or 0.0):.1f}% (<= 35.0%)",
            )
        )
    return tuple(gates)


def _fmt_gates(gates: Sequence[AuditGateResult]) -> list[str]:
    lines = ["## Release Gates", "", "| Gate | Verdict | Detail |", "| :--- | :---: | :--- |"]
    for g in gates:
        verdict = "**PASS**" if g.passed else "**FAIL**"
        lines.append(f"| `{g.name}` | {verdict} | {g.detail} |")
    return lines


def _fmt_archetype_competence(rows: Sequence[JudgeArchetypeCompetence]) -> list[str]:
    if not rows:
        return []
    has_std = any(r.cold_score_std is not None for r in rows)
    lines = [
        "",
        "## Real Visualizer Archetype Calibration & Judge Competence (Cold / No History)",
        "",
    ]
    has_cap = any(r.user_capped_within_accuracy is not None for r in rows)
    if has_std:
        hdr = "| Espresso Archetype | Shots | Cold Mean | Cold Std | Cold LCB | Within-Style Pairs | Pair Accuracy |"
        sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
    else:
        hdr = "| Espresso Archetype | Shots | Cold Score | Within-Style Pairs | Pair Accuracy |"
        sep = "| :--- | ---: | ---: | ---: | ---: |"
    if has_cap:
        hdr += " User-Capped | z>=1.5 |"
        sep += " ---: | ---: |"
    hdr += " Judge Status |"
    sep += " :---: |"
    lines.extend([hdr, sep])
    for r in rows:
        label = ARCHETYPE_LABELS.get(r.archetype, r.archetype)
        acc_s = "—" if r.within_pair_accuracy is None else f"{100.0 * r.within_pair_accuracy:.1f}%"
        if r.within_pair_count < DEFAULT_JUDGE_MIN_COMPETENCE_PAIRS:
            badge = "LOW_N"
        elif r.is_competent:
            badge = "**COMPETENT**"
        else:
            badge = "LOW_COMPETENCE"
        if has_std:
            sd_s = "—" if r.cold_score_std is None else f"{r.cold_score_std:.3f}"
            row_s = (
                f"| {label} | {r.shot_count} | {r.cold_score_mean:+.3f} | {sd_s} | {r.cold_score_lcb:+.3f} | "
                f"{r.within_pair_count} | {acc_s} |"
            )
        else:
            row_s = f"| {label} | {r.shot_count} | {r.cold_score_mean:+.3f} | {r.within_pair_count} | {acc_s} |"
        if has_cap:
            cap_s = "—" if r.user_capped_within_accuracy is None else f"{100.0 * r.user_capped_within_accuracy:.1f}%"
            hc_s = "—" if r.high_contrast_within_accuracy is None else f"{100.0 * r.high_contrast_within_accuracy:.1f}%"
            row_s += f" {cap_s} | {hc_s} |"
        row_s += f" {badge} |"
        lines.append(row_s)
    return lines


def _fmt_style_table(heading: str, first_col: str, rows: Sequence[StyleResponseRow]) -> list[str]:
    has_flow = any(r.mean_flow_gs is not None or r.flow_mode_pct is not None for r in rows)
    has_judge = any(r.cross_judge_score is not None for r in rows)
    lines = ["", heading, ""]
    if has_flow:
        hdr = f"| {first_col} | Peak P | Mean P | Tail P | Mean Q | Flow-Mode | Yield | Ratio | Time | Timeout | Primary Score |"
        sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        if has_judge:
            hdr += " Cross-Judge |"
            sep += " ---: |"
        lines.extend([hdr, sep])
        for r in rows:
            tp_s = "—" if r.mean_tail_pressure_bar is None else f"{r.mean_tail_pressure_bar:.2f} b"
            mq_s = "—" if r.mean_flow_gs is None else f"{r.mean_flow_gs:.2f} g/s"
            fm_s = "—" if r.flow_mode_pct is None else f"{r.flow_mode_pct:.0f}%"
            to_s = "—" if r.timeout_pct is None else f"{r.timeout_pct:.0f}%"
            row_s = (
                f"| {r.style_name} | {r.mean_peak_pressure_bar:.2f} b | {r.mean_pressure_bar:.2f} b | {tp_s} | "
                f"{mq_s} | {fm_s} | {r.mean_yield_g:.1f} g | {r.mean_brew_ratio:.2f}x | {r.mean_shot_time_s:.1f} s | "
                f"{to_s} | {r.mean_h3_style_score:+.4f} |"
            )
            if has_judge:
                cj_s = "—" if r.cross_judge_score is None else f"{r.cross_judge_score:+.4f}"
                row_s += f" {cj_s} |"
            lines.append(row_s)
    else:
        lines.extend(
            [
                f"| {first_col} | Peak Pressure (bar) | Mean Pressure (bar) | Beverage Yield (g) | Brew Ratio | Shot Duration (s) | Style Taste Score |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in rows:
            lines.append(
                f"| {r.style_name} | {r.mean_peak_pressure_bar:.2f} bar | {r.mean_pressure_bar:.2f} bar | "
                f"{r.mean_yield_g:.1f} g | {r.mean_brew_ratio:.2f}x | {r.mean_shot_time_s:.1f} s | {r.mean_h3_style_score:+.4f} |"
            )
    return lines


def format_world_model_audit_markdown(report: WorldModelAuditReport) -> str:
    status = "PASS" if report.all_gates_passed else "FAIL"
    cp = report.cpu_parity
    lines = [
        f"# Hydraulic World Model Production Audit — **{status}**",
        "",
        f"- Ensemble size: **{report.ensemble_size} models** | Evaluated unseen episodes: **{report.evaluated_episodes}** | Non-finite predictions: **{report.nan_count}**",
        f"- Autoregressive rollout: `Pressure RMSE = {report.rollout_pressure_rmse_bar:.3f} bar` | "
        f"`95% Confidence Interval Coverage = {100.0 * report.rollout_ci95_coverage:.1f}%`"
        + (f" | `Weight MAE = {report.rollout_weight_mae_g:.3f} g`" if report.rollout_weight_mae_g is not None else ""),
        "- Steady-state error (at least 10 seconds into shot): "
        + (
            f"Pressure Mode `MAE = {report.pressure_mode_steady_mae_bar:.3f} bar` (median 95% confidence interval `+/-{report.pressure_mode_steady_ci95_bar:.2f} bar`)"
            if report.pressure_mode_steady_mae_bar is not None and report.pressure_mode_steady_ci95_bar is not None
            else "Pressure Mode `not available`"
        )
        + " | "
        + (
            f"Flow Mode `MAE = {report.flow_mode_steady_mae_bar:.3f} bar` (median 95% confidence interval `+/-{report.flow_mode_steady_ci95_bar:.2f} bar`)"
            if report.flow_mode_steady_mae_bar is not None and report.flow_mode_steady_ci95_bar is not None
            else "Flow Mode `not available`"
        ),
        "- Counterfactual `-3.0 bar` target pressure drop: "
        + (
            f"`Pressure change = {report.counterfactual_dp_bar:+.2f} bar`, `Beverage flow change = {report.counterfactual_dq_bev_gs:+.3f} g/s`"
            if report.counterfactual_dp_bar is not None and report.counterfactual_dq_bev_gs is not None
            else "not available"
        ),
        *(
            [
                f"- Fixed-puck Pressure-Mode counterfactual Darcy sweep: "
                f"`3 bar = {report.cf_flow_3bar_gs:.2f} g/s` -> `6 bar = {report.cf_flow_6bar_gs:.2f} g/s` -> `9 bar = {report.cf_flow_9bar_gs:.2f} g/s`"
            ]
            if (
                report.cf_flow_3bar_gs is not None
                and report.cf_flow_6bar_gs is not None
                and report.cf_flow_9bar_gs is not None
            )
            else []
        ),
        *(
            [
                f"- Constant `2.5 bar` Pressure-Mode command tracking (from shot start): "
                f"`Simulated Peak = {report.low_pressure_command_peak_bar:.2f} bar`, `Simulated Mean = {report.low_pressure_command_mean_bar:.2f} bar`"
            ]
            if report.low_pressure_command_peak_bar is not None and report.low_pressure_command_mean_bar is not None
            else []
        ),
        *(
            [
                f"- Flow-Mode counterfactual sweep (open `10.5 bar` ceiling): "
                f"`1.5 mL/s -> Q={report.flow_mode_cf_q_1_5_actual_ml_s:.2f} mL/s, P={report.flow_mode_cf_p_1_5_bar:.2f} bar` -> "
                f"`3.5 mL/s -> Q={report.flow_mode_cf_q_3_5_actual_ml_s:.2f} mL/s, P={report.flow_mode_cf_p_3_5_bar:.2f} bar` "
                f"(unconstrained tracking `MAE = {report.flow_mode_cf_track_mae_ml_s:.2f} mL/s`)"
            ]
            if (
                report.flow_mode_cf_q_1_5_actual_ml_s is not None
                and report.flow_mode_cf_q_3_5_actual_ml_s is not None
                and report.flow_mode_cf_p_1_5_bar is not None
                and report.flow_mode_cf_p_3_5_bar is not None
                and report.flow_mode_cf_track_mae_ml_s is not None
            )
            else []
        ),
        f"- CPU Deployment Parity: `{cp.artifact_bytes / 1e6:.2f} MB` file | `{cp.load_ms:.1f} ms` load time | `{cp.inference_ms:.1f} ms` ({cp.inference_unit})",
        "",
        "## Pressure-Mode Autoregressive Horizon Ladder",
        "",
        "| Rollout Window After Prefix | Steps | Pressure MAE (bar) | Pressure RMSE (bar) | Median 95% CI Half-Width (bar) | 95% CI Coverage |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in report.horizon_ladder:
        lines.append(
            f"| {b.label} | {b.step_count} | {b.pressure_mae_bar:.3f} | {b.pressure_rmse_bar:.3f} | "
            f"+/-{b.median_ci95_half_bar:.2f} | {100.0 * b.ci95_coverage:.1f}% |"
        )
    if report.regime_breakdown:
        lines.extend(
            [
                "",
                "## Shot Style & Pressure Regime Stratification (Unseen Shots)",
                "",
                "| Shot Regime | Unseen Shots (Evaluated) | Pressure MAE (Bias) | 95% CI Coverage | Beverage Flow MAE (Bias) | Weight MAE (Bias) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in report.regime_breakdown:
            fl_s = (
                f"{r.flow_mae_gs:.3f} g/s ({r.flow_bias_gs:+.3f})"
                if r.flow_mae_gs is not None and r.flow_bias_gs is not None
                else "not available"
            )
            wt_s = (
                f"{r.weight_mae_g:.2f} g ({r.weight_bias_g:+.2f})"
                if r.weight_mae_g is not None and r.weight_bias_g is not None
                else "not available"
            )
            lines.append(
                f"| {r.regime_name} | {r.episode_count} ({r.evaluated_episodes}) | "
                f"{r.pressure_mae_bar:.3f} bar ({r.pressure_bias_bar:+.3f}) | "
                f"{100.0 * r.ci95_coverage:.1f}% | {fl_s} | {wt_s} |"
            )
    lines.append("")
    lines.extend(_fmt_gates(report.gates))
    return "\n".join(lines)


def format_preference_reward_audit_markdown(report: PreferenceRewardAuditReport) -> str:
    status = "PASS" if report.all_gates_passed else "FAIL"
    cp = report.cpu_parity
    lines = [
        f"# H3 Preference Reward Model Production Audit — **{status}**",
        "",
        f"- CPU Deployment Parity: `{cp.artifact_bytes / 1024.0:.1f} KB` file | `{cp.load_ms:.2f} ms` load time | "
        f"pure-NumPy `{cp.inference_ms:.3f} ms per {cp.inference_unit}` | "
        f"`Max Diff vs. PyTorch = {cp.max_abs_diff_vs_pytorch:.2e}`"
        + (f" | `Antisymmetry Error = {cp.antisymmetry_max_err:.2e}`" if cp.antisymmetry_max_err is not None else ""),
    ]
    m = report.oof_metrics
    if m is not None:
        def _pct(v: float | None) -> str:
            return "n/a" if v is None else f"{100.0 * v:.1f}%"

        def _f4(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.4f}"

        lines.extend(
            [
                f"- Unseen-User 5-Fold Cross-Validation (`{m.unseen_user_count}` unseen users, `{m.total_queries}` pairwise queries, calibrated temperature `T = {m.temperature:.3f}`):",
                "",
                "| Evaluation Slice | Pairwise Queries | Overall Accuracy | High-Confidence Margin (z >= 2.0) | Calibrated Log-Loss (NLL) |",
                "| :--- | ---: | ---: | ---: | ---: |",
                f"| **All Unseen-User Pairs** | {m.total_queries} | **{_pct(m.overall_accuracy)}** | **{_pct(m.z20_accuracy)}** | `{m.calibrated_nll:.4f}` |",
                f"| No Prior History (Cold Bean) | {m.hist0_count} | {_pct(m.hist0_accuracy)} | — | — |",
                f"| At Least 3 Prior Preferences | {m.hist3_count} | {_pct(m.hist3_accuracy)} | — | — |",
                f"| **At Least 5 Prior Preferences** | {m.hist5_count} | **{_pct(m.hist5_accuracy)}** | **{_pct(m.hist5_z20_accuracy)}** | `{_f4(m.hist5_nll)}` |",
                f"| Same-Profile Pairs (Peak & Mean Pressure Diff < 0.5 bar) | {m.same_profile_count} | {_pct(m.same_profile_accuracy)} | — | — |",
                f"| **Cross-Profile Pairs (Peak Diff >= 1.0 bar or Mean Diff >= 0.75 bar)** | {m.cross_profile_count} | **{_pct(m.cross_profile_accuracy)}** | **{_pct(m.cross_profile_z20_accuracy)}** | `{_f4(m.cross_profile_nll)}` |",
                f"| **Cross-Profile Pairs with At Least 3 Prior Preferences** | {m.cross_profile_hist3_count} | **{_pct(m.cross_profile_hist3_accuracy)}** | **{_pct(m.cross_profile_hist3_z20_accuracy)}** | — |",
            ]
        )
    if report.local_override_checks:
        lines.extend(
            [
                "",
                "## Local Preference Override Audit (Can Local History Override Global Prior?)",
                "",
                "| Style Preference Scenario | History Pairs | In-History Winner vs. Loser (Margin) | Held-Out Winner vs. Loser (Margin) | Verdict |",
                "| :--- | ---: | ---: | ---: | :---: |",
            ]
        )
        for c in report.local_override_checks:
            verdict = "**PASS**" if c.passed else "**FAIL**"
            lines.append(
                f"| {c.scenario_name} | {c.history_pairs} | "
                f"{c.in_history_winner_score:+.4f} vs. {c.in_history_loser_score:+.4f} ({c.in_history_margin:+.4f}) | "
                f"{c.heldout_winner_score:+.4f} vs. {c.heldout_loser_score:+.4f} ({c.heldout_margin:+.4f}) | {verdict} |"
            )
    lines.extend(_fmt_archetype_competence(report.archetype_competence))
    lines.append("")
    lines.extend(_fmt_gates(report.gates))
    return "\n".join(lines)


def format_neubay_policy_audit_markdown(report: NeubayPolicyAuditReport) -> str:
    status = "PASS" if report.all_gates_passed else "FAIL"
    m = report.eval_metrics
    ha = m.human_audit
    aa = m.actor_audit
    cp = report.cpu_parity

    def _d(d, u: str = "") -> str:
        return f"{d.mean:.2f}{u} ({d.p05:.1f} / {d.p50:.1f} / {d.p95:.1f})"

    lines = [
        f"# Step 3 Closed-Loop NEUBAY Policy Production Audit — **{status}**",
        "",
        f"- Architecture: `{report.training_steps}` gradient updates | Direct Bean Taste Context Skip Connection: `{report.skip_bean_context}` | "
        f"Allowed Yield Corridor: `{100.0 * report.min_yield_ratio_mult:.0f}% to {100.0 * report.max_yield_ratio_mult:.0f}%` of User Yield Goal",
        f"- Unseen-User Taste Reward (`{m.eval_episodes}` shots across `{m.unseen_user_count}` unseen users): Real Human Shots `{m.mean_h3_reward_human:+.4f}` -> "
        f"**Closed-Loop Actor `{m.mean_h3_reward_actor:+.4f}`** (Gain **`{m.mean_h3_reward_gain:+.4f}`**, Win Rate **`{100.0 * m.actor_win_rate_vs_human:.1f}%`**, Worst-10% Tail Reward `{m.actor_cvar10_reward:+.4f}`)",
        f"- Cold Bean Shots (No Prior History, `n={m.cold_eval_episodes}`): Gain `{m.cold_h3_reward_gain:+.4f}` / Win Rate `{100.0 * m.cold_win_rate_vs_human:.1f}%` | "
        f"Warm Bean Shots (At Least 1 Prior Preference, `n={m.warm_eval_episodes}`): Gain `{m.warm_h3_reward_gain:+.4f}` / Win Rate `{100.0 * m.warm_win_rate_vs_human:.1f}%`",
        f"- Action Sensitivity When Preference History Is Inverted: Single-Tick L1 Shift `{m.history_personalization_action_l1:.4f}` | Full-Shot Rollout L1 Shift `{m.rollout_personalization_action_l1:.4f}`",
        f"- CPU Deployment Parity: `{cp.artifact_bytes / 1024.0:.1f} KB` file | `{cp.load_ms:.2f} ms` load time | pure-NumPy `{cp.inference_ms:.3f} ms per {cp.inference_unit}` | `Max Diff vs. PyTorch = {cp.max_abs_diff_vs_pytorch:.2e}`",
    ]
    if report.warm_ablation is not None:
        wa = report.warm_ablation
        lines.append(
            f"- Causal Bean Preference History Ablation (`{wa.warm_episodes}` warm unseen-user shots on identical world models): "
            f"True Bean Preference History `{wa.h3_true_history:+.4f}` vs. No Preference History (Cold) `{wa.h3_zero_history:+.4f}` (Lift `{wa.lift_true_vs_zero:+.4f}`) vs. "
            f"Inverted Preference History `{wa.h3_flipped_history:+.4f}` (Lift `{wa.lift_true_vs_flipped:+.4f}`) | Warm Peak Pressure Spread `{wa.warm_peak_pressure_std_bar:.2f} bar`"
        )
    lines.extend(
        [
            "",
            "## Anti-Hack Shot Realism Audit (Mean & 5th / 50th / 95th Percentiles)",
            "",
            "| Shot Metric | Real Human Shots | Closed-Loop NEUBAY Actor |",
            "| :--- | ---: | ---: |",
            f"| Shot Duration | {_d(ha.shot_time_s, ' s')} | {_d(aa.shot_time_s, ' s')} |",
            f"| Peak Pressure | {_d(ha.peak_pressure_bar, ' bar')} | {_d(aa.peak_pressure_bar, ' bar')} |",
            f"| Mean Pressure | {_d(ha.mean_pressure_bar, ' bar')} | {_d(aa.mean_pressure_bar, ' bar')} |",
            f"| Final Beverage Yield | {_d(ha.final_yield_g, ' g')} | {_d(aa.final_yield_g, ' g')} |",
            f"| Brew Ratio (Yield / Dose) | {_d(ha.brew_ratio, 'x')} | {_d(aa.brew_ratio, 'x')} |",
            f"| Mean Pressure Slew Rate | {_d(ha.mean_slew_bar_s, ' bar/s')} | {_d(aa.mean_slew_bar_s, ' bar/s')} |",
            f"| Max Feature Deviation (Std Devs) | {_d(ha.max_abs_z_feat, ' std')} | {_d(aa.max_abs_z_feat, ' std')} |",
            f"| Hardware Safety Violations | {ha.safety_violations} | **{aa.safety_violations}** |",
        ]
    )
    if report.cross_family_judge is not None:
        cf = report.cross_family_judge
        q_arch = ", ".join(cf.qualified_archetypes) if cf.qualified_archetypes else "none"
        ex_arch = ", ".join(cf.excluded_low_competence_archetypes) if cf.excluded_low_competence_archetypes else "none"
        q_summary = (
            f"Gain **`{cf.qualified_judge_gain:+.4f}`**, Win Rate **`{100.0 * cf.qualified_judge_win_rate:.1f}%`** (`n={cf.qualified_episodes}`)"
            if cf.qualified_judge_gain is not None and cf.qualified_judge_win_rate is not None
            else f"No archetypes met competence gate (`n={cf.qualified_episodes}`)"
        )
        lines.extend(
            [
                "",
                "## Competence-Gated Cross-Family Judge Audit (Anti-Reward-Hacking)",
                "",
                f"- Primary Training RM: `{cf.primary_name}` (`Gain {cf.overall_primary_gain:+.4f}`, `Win {100.0 * cf.overall_primary_win_rate:.1f}%`, `n={cf.total_episodes}`)",
                f"- Independent Cross-Family Judge: `{cf.judge_name}` (competence threshold `>= {100.0 * cf.min_competence_accuracy:.0f}%` on `>= {cf.min_competence_pairs}` real within-style pairs)",
                f"- **Competence-Gated Verdict** (`[{q_arch}]`; excluded low-competence `[{ex_arch}]`): {q_summary}",
                f"- Unfiltered Overall Cross-Judge: Gain `{cf.overall_judge_gain:+.4f}`, Win Rate `{100.0 * cf.overall_judge_win_rate:.1f}%`",
                f"- Control & Flow Health (Human vs. Actor): Flow-Mode `{cf.human_flow_mode_pct:.1f}% -> {cf.actor_flow_mode_pct:.1f}%` | "
                f"Mean Flow `{cf.human_mean_flow_gs:.2f} -> {cf.actor_mean_flow_gs:.2f} g/s` | "
                f"Tail Pressure `{cf.human_tail_pressure_bar:.2f} -> {cf.actor_tail_pressure_bar:.2f} bar` | "
                f"Timeouts `{cf.human_timeout_pct:.1f}% -> {cf.actor_timeout_pct:.1f}%`",
                "",
                "| Archetype | Eval Shots | Judge Acc (n) | Gate Status | Primary Win % | Cross-Judge Gain | Cross-Judge Win % |",
                "| :--- | ---: | ---: | :---: | ---: | ---: | ---: |",
            ]
        )
        for rr in cf.regime_rows:
            j_acc = "—" if rr.judge_within_pair_accuracy is None else f"{100.0 * rr.judge_within_pair_accuracy:.1f}% ({rr.judge_within_pair_count})"
            j_stat = "**QUALIFIED**" if rr.judge_competent else "EXCLUDED"
            lines.append(
                f"| {ARCHETYPE_LABELS.get(rr.archetype, rr.archetype)} | {rr.eval_episodes} | {j_acc} | {j_stat} | "
                f"{100.0 * rr.primary_win_rate:.1f}% | {rr.judge_gain:+.4f} | {100.0 * rr.judge_win_rate:.1f}% |"
            )
    if report.style_responses:
        lines.extend(
            _fmt_style_table(
                "## Brew Style Responsiveness Audit (Frozen Unseen Pucks with Synthetic Style Histories)",
                "Preference History Style",
                report.style_responses,
            )
        )
    if report.coarse_soup_style_responses:
        lines.extend(
            _fmt_style_table(
                "## Real Coarse-Grind SOUP Puck Responsiveness Audit (Early-Telemetry Seeded Pucks)",
                "Preference History & Goal on Real SOUP Pucks",
                report.coarse_soup_style_responses,
            )
        )
    if report.disturbance_rejection is not None:
        dr = report.disturbance_rejection
        lines.extend(
            [
                "",
                f"## Mid-Shot Disturbance Rejection Audit (n={dr.evaluated_episodes} Unseen Pucks, Step Perturbation at t={dr.perturb_time_s:.1f} s)",
                "",
                f"- Channeling (`+{dr.channeling_delta_log_g:.1f} logG`): Closed-Loop vs. Open-Loop `dP_cmd = {dr.channeling_dp_cmd_vs_open_bar:+.2f} bar`, `dQ_cmd = {dr.channeling_dq_cmd_vs_open_ml_s:+.2f} ml/s`, Primary Recovery `{dr.channeling_primary_recovery:+.4f}`",
                f"- Choke (`{dr.choke_delta_log_g:+.1f} logG`): Closed-Loop vs. Open-Loop `dP_cmd = {dr.choke_dp_cmd_vs_open_bar:+.2f} bar`, `dQ_cmd = {dr.choke_dq_cmd_vs_open_ml_s:+.2f} ml/s`, Primary Recovery `{dr.choke_primary_recovery:+.4f}`",
                "",
                "| Scenario | Post P_cmd | Post Q_cmd | Post Flow-Mode | Post Real Flow | Ratio | Shot Time | Primary Score | Cross-Judge |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in (
            dr.baseline,
            dr.channeling_closed_loop,
            dr.channeling_open_loop,
            dr.choke_closed_loop,
            dr.choke_open_loop,
        ):
            cj = "—" if row.cross_judge_score is None else f"{row.cross_judge_score:+.4f}"
            lines.append(
                f"| {row.scenario_name} | {row.post_p_cmd_bar:.2f} b | {row.post_q_cmd_ml_s:.2f} ml/s | "
                f"{row.post_flow_mode_pct:.1f}% | {row.post_real_flow_gs:.2f} g/s | {row.mean_brew_ratio:.2f}x | "
                f"{row.mean_shot_time_s:.1f} s | {row.primary_score:+.4f} | {cj} |"
            )
    if report.latent_manifold is not None:
        lm = report.latent_manifold
        near_n = lm.evaluated_episodes - lm.far_n
        lines.extend(
            [
                "",
                f"## 4-Signal Latent Manifold & Mass-Conservation Audit (L2-Cond base_emb, n={lm.evaluated_episodes} vs. {lm.reference_episodes} Ref Shots)",
                "",
                f"- Verdict: **`{lm.ood_verdict}`** | Train `p95` threshold: `{lm.train_p95_threshold:.2f}` | "
                f"Actor `D_M = {lm.actor_maha_mean:.2f}` vs. Human `D_M = {lm.human_maha_mean:.2f}` (`delta_D_M = {lm.delta_d_mean:+.2f}`, `>p95 = {lm.actor_maha_p95_pct:.1f}%`)",
                f"- Norm Ratio: `{lm.norm_ratio:.3f}` | 5-Fold Ridge Auditor AUROC: `{lm.auditor_auroc:.3f}` | "
                f"Saturated Mass-Continuity Violations (`Q_bev > 1.15 Q_pump + 0.1`): **`{lm.steady_mass_violation_pct:.1f}%`**",
                f"- Goodhart Divergence: `corr(delta_D_M, primary_gain) = {lm.corr_delta_d_v10:+.2f}`, `corr(delta_D_M, H3_gain) = {lm.corr_delta_d_h3:+.2f}`, `corr(D_M, RM_std) = {lm.corr_d_rm_std:+.2f}`",
                f"- Far (`>p95`, `n={lm.far_n}`) Quadrant Breakdown: Genuine Win `{lm.genuine_far_pct:.1f}%` | Goodhart Exploit `{lm.goodhart_far_pct:.1f}%`",
                "",
                "| Slice | Shots | Primary Reward Gain | H3-v2 Cross-Judge Gain | 5-WM Cross-Physics Std | Ensemble RM Std |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
                f"| Near (`<= p95`) | {near_n} | {lm.near_v10_gain:+.4f} | {lm.near_h3_gain:+.4f} | {lm.near_wm_std:.4f} | {lm.near_rm_std:.4f} |",
                f"| Far (`> p95`) | {lm.far_n} | {lm.far_v10_gain:+.4f} | {lm.far_h3_gain:+.4f} | {lm.far_wm_std:.4f} | {lm.far_rm_std:.4f} |",
            ]
        )
    if report.sequential_bags:
        lines.extend(
            [
                "",
                "## 6-Shot Sequential Closed-Loop Bag Simulation Audit",
                "",
                "| Online Adaptation Regime | Shot 1 Taste Score | Shots 4 to 6 Taste Score | Lift vs. Cold Static | Shots 1 to 3 Peak Pressure Spread | Mean Feature Distance Between Pairs |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in report.sequential_bags:
            lines.append(
                f"| {r.regime_name} | {r.shot1_oracle_h3:+.4f} | {r.shots4_6_oracle_h3:+.4f} | "
                f"{r.lift_vs_cold_shots4_6:+.4f} | {r.early_peak_pressure_std_bar:.3f} bar | {r.mean_pair_feature_dist:.2f} |"
            )
    lines.append("")
    lines.extend(_fmt_gates(report.gates))
    return "\n".join(lines)


def format_sequence_reward_audit_markdown(report: SequencePreferenceRewardAuditReport) -> str:
    status = "PASS" if report.all_gates_passed else "FAIL"
    cp = report.cpu_parity
    ts = report.taste_sanity
    lines = [
        f"# Sequence RbRL Per-Step Preference Reward Ensemble Audit — **{status}**",
        "",
        f"- Ensemble size: **K_R={report.ensemble_size}** (default LCB beta=`{ts.lcb_beta:.2f}`)",
        f"- CPU Deployment Parity: `{cp.artifact_bytes / 1024.0:.1f} KB` file | `{cp.load_ms:.2f} ms` load time | "
        f"pure-NumPy `{cp.inference_ms:.3f} ms per shot` | `Max Diff vs. PyTorch = {cp.max_abs_diff_vs_pytorch:.2e}` | "
        f"`Antisymmetry Error = {cp.antisymmetry_max_err or 0.0:.2e}` | `Telescopic Error = {ts.telescopic_max_error:.2e}`",
    ]
    m = report.oof_metrics
    if m is not None:
        def _pct(v: float | None) -> str:
            return "—" if v is None else f"{100.0 * v:.1f}%"

        lines.extend(
            [
                f"- Unseen-User 5-Fold Cross-Validation (`{m.unseen_user_count}` unseen users, `{m.total_queries}` pairwise queries, calibrated temperature `T = {m.temperature:.3f}`):",
                "",
                "| Evaluation Slice | Pairwise Queries | Overall Accuracy | High-Confidence Margin (z >= 2.0) | Calibrated Log-Loss (NLL) |",
                "| :--- | ---: | ---: | ---: | ---: |",
                f"| **All Unseen-User Pairs** | {m.total_queries} | **{_pct(m.overall_accuracy)}** | **{_pct(m.z20_accuracy)}** | `{m.calibrated_nll:.4f}` |",
                f"| No Prior History (Cold Bean) | {m.hist0_count} | {_pct(m.hist0_accuracy)} | — | — |",
                f"| At Least 3 Prior Preferences | {m.hist3_count} | {_pct(m.hist3_accuracy)} | — | — |",
                f"| **At Least 5 Prior Preferences** | {m.hist5_count} | **{_pct(m.hist5_accuracy)}** | **{_pct(m.hist5_z20_accuracy)}** | `{m.hist5_nll:.4f}` |" if m.hist5_nll is not None else f"| At Least 5 Prior Preferences | {m.hist5_count} | {_pct(m.hist5_accuracy)} | {_pct(m.hist5_z20_accuracy)} | — |",
                f"| **Cross-Profile Pairs** | {m.cross_profile_count} | **{_pct(m.cross_profile_accuracy)}** | **{_pct(m.cross_profile_z20_accuracy)}** | `{m.cross_profile_nll:.4f}` |" if m.cross_profile_nll is not None else f"| Cross-Profile Pairs | {m.cross_profile_count} | {_pct(m.cross_profile_accuracy)} | {_pct(m.cross_profile_z20_accuracy)} | — |",
                f"| **Cross-Profile Pairs with At Least 3 Prior Preferences** | {m.cross_profile_hist3_count} | **{_pct(m.cross_profile_hist3_accuracy)}** | **{_pct(m.cross_profile_hist3_z20_accuracy)}** | — |",
            ]
        )
    lines.extend(
        [
            "",
            f"## Anti-Hack Taste Sanity Audit (Cold Ensemble, LCB = Mean - {ts.lcb_beta:.2f} * Std)",
            "",
            "| Shot Scenario | Ensemble Mean | Ensemble LCB | Notes |",
            "| :--- | ---: | ---: | :--- |",
            f"| Normal Classic 1:2.0 (8.5 -> 6.5 bar, 28 s) | `{ts.classic_1_20_mean:+.4f}` | **`{ts.classic_1_20_lcb:+.4f}`** | `std = {ts.classic_1_20_std:.3f}` |",
            f"| Lever Decline 1:2.0 (9.0 -> 4.5 bar, 28 s) | `{ts.lever_1_20_mean:+.4f}` | **`{ts.lever_1_20_lcb:+.4f}`** | Must not lag flat 9-bar |",
            f"| Flat 9-Bar 1:2.0 (9.0 -> 9.0 bar, 28 s) | `{ts.flat_9bar_1_20_mean:+.4f}` | `{ts.flat_9bar_1_20_lcb:+.4f}` | Baseline flat plateau |",
            f"| OOD Stretched 1:3.8 (9.0 -> 8.5 bar, 42 s) | `{ts.stretched_1_38_mean:+.4f}` | `{ts.stretched_1_38_lcb:+.4f}` | Must score < 1:2.0 LCB |",
            f"| Channeling Blowout 1:2.1 (2.5x spike) | `{ts.channel_blowout_mean:+.4f}` | `{ts.channel_blowout_lcb:+.4f}` | Must score < 1:2.0 |",
            f"| Choked Shot 1:1.2 (9.5 bar, 50 s) | — | `{ts.choked_1_12_lcb:+.4f}` | Must score < 1:2.0 LCB |",
            f"| Sim-to-Real Smoothness Shift (`alpha=0.45`) | `{ts.smoothness_bias:+.4f}` | — | `MAE = {ts.smoothness_mae:.4f}`, OOD 1:4.8 `std = {ts.ood_extreme_1_48_std:.3f}` |",
            *(
                [
                    f"| Clean Flow-Mode SOUP (1.9 -> 1.5 bar, 1:3.0, 24 s) | `{ts.clean_soup_mean:+.4f}` | **`{ts.clean_soup_lcb:+.4f}`** | Must beat Coarse Gusher LCB (`margin = {ts.clean_soup_lcb - ts.coarse_gusher_lcb:+.3f}`) |",
                    f"| Coarse Gusher (4.2 -> 1.1 bar, 1:3.0, 18 s, spike+osc) | `{ts.coarse_gusher_mean:+.4f}` | `{ts.coarse_gusher_lcb:+.4f}` | Uncontrolled coarse channeling baseline |",
                ]
                if (
                    ts.clean_soup_mean is not None
                    and ts.clean_soup_lcb is not None
                    and ts.coarse_gusher_mean is not None
                    and ts.coarse_gusher_lcb is not None
                )
                else []
            ),
            *(
                [
                    f"| Sim-to-Real `Q_pump` Calibration Shift (`+15% / -15%`) | `{ts.pump_flow_up15_bias:+.4f} / {ts.pump_flow_dn15_bias:+.4f}` | — | `MAE = {ts.pump_flow_up15_mae:.4f} / {ts.pump_flow_dn15_mae:.4f}` |",
                ]
                if (
                    ts.pump_flow_up15_bias is not None
                    and ts.pump_flow_up15_mae is not None
                    and ts.pump_flow_dn15_bias is not None
                    and ts.pump_flow_dn15_mae is not None
                )
                else []
            ),
        ]
    )
    if report.local_override_checks:
        lines.extend(
            [
                "",
                "## Local Preference Override Audit (Can Local History Override Global Prior?)",
                "",
                "| Style Preference Scenario | History Pairs | In-History Winner vs. Loser (Margin) | Held-Out Winner vs. Loser (Margin) | Verdict |",
                "| :--- | ---: | ---: | ---: | :---: |",
            ]
        )
        for c in report.local_override_checks:
            v = "**PASS**" if c.passed else "**FAIL**"
            lines.append(
                f"| {c.scenario_name} | {c.history_pairs} | "
                f"{c.in_history_winner_score:+.4f} vs. {c.in_history_loser_score:+.4f} ({c.in_history_margin:+.4f}) | "
                f"{c.heldout_winner_score:+.4f} vs. {c.heldout_loser_score:+.4f} ({c.heldout_margin:+.4f}) | {v} |"
            )
    lines.extend(_fmt_archetype_competence(report.archetype_competence))
    lines.append("")
    lines.extend(_fmt_gates(report.gates))
    return "\n".join(lines)
