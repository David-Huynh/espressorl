from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from espresso_rl.domain.neubay_policy import NeubayPolicyEvalMetrics
from espresso_rl.domain.preference_reward import PreferenceRewardEvalMetrics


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
class PreferenceRewardAuditReport:
    """Production audit report for the H3 History-Conditioned Preference Reward Model."""

    oof_metrics: PreferenceRewardEvalMetrics | None
    cpu_parity: CpuParityAudit
    gates: tuple[AuditGateResult, ...]
    local_override_checks: tuple[LocalPreferenceOverrideCheck, ...] = ()

    @property
    def all_gates_passed(self) -> bool:
        return all(g.passed for g in self.gates)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "preference_reward_h3_audit_v1",
            "all_gates_passed": self.all_gates_passed,
            "oof_metrics": None if self.oof_metrics is None else self.oof_metrics.to_dict(),
            "local_override_checks": [c.to_dict() for c in self.local_override_checks],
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "style_name": self.style_name,
            "mean_peak_pressure_bar": float(self.mean_peak_pressure_bar),
            "mean_pressure_bar": float(self.mean_pressure_bar),
            "mean_yield_g": float(self.mean_yield_g),
            "mean_brew_ratio": float(self.mean_brew_ratio),
            "mean_shot_time_s": float(self.mean_shot_time_s),
            "mean_h3_style_score": float(self.mean_h3_style_score),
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
    return tuple(gates)


def evaluate_preference_reward_gates(
    *,
    oof_metrics: PreferenceRewardEvalMetrics | None,
    cpu_parity: CpuParityAudit,
    local_override_checks: Sequence[LocalPreferenceOverrideCheck] = (),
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
    return tuple(gates)


def evaluate_sequence_reward_gates(
    *,
    oof_metrics: PreferenceRewardEvalMetrics | None,
    taste_sanity: RewardTasteSanityReport,
    cpu_parity: CpuParityAudit,
    local_override_checks: Sequence[LocalPreferenceOverrideCheck] = (),
) -> tuple[AuditGateResult, ...]:
    """Evaluate production release & anti-hack taste sanity gates for Sequence RbRL reward ensembles."""
    gates = list(
        evaluate_preference_reward_gates(
            oof_metrics=oof_metrics,
            cpu_parity=cpu_parity,
            local_override_checks=local_override_checks,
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
    return tuple(gates)


def evaluate_neubay_policy_gates(
    *,
    eval_metrics: NeubayPolicyEvalMetrics,
    warm_ablation: WarmCausalAblation | None,
    cpu_parity: CpuParityAudit,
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
    return tuple(gates)


def _fmt_gates(gates: Sequence[AuditGateResult]) -> list[str]:
    lines = ["## Release Gates", "", "| Gate | Verdict | Detail |", "| :--- | :---: | :--- |"]
    for g in gates:
        verdict = "**PASS**" if g.passed else "**FAIL**"
        lines.append(f"| `{g.name}` | {verdict} | {g.detail} |")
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
    if report.style_responses:
        lines.extend(
            [
                "",
                "## Brew Style Responsiveness Audit (Frozen Unseen Pucks with Synthetic Style Histories)",
                "",
                "| Preference History Style | Peak Pressure (bar) | Mean Pressure (bar) | Beverage Yield (g) | Brew Ratio | Shot Duration (s) | Style Taste Score |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in report.style_responses:
            lines.append(
                f"| {r.style_name} | {r.mean_peak_pressure_bar:.2f} bar | {r.mean_pressure_bar:.2f} bar | "
                f"{r.mean_yield_g:.1f} g | {r.mean_brew_ratio:.2f}x | {r.mean_shot_time_s:.1f} s | {r.mean_h3_style_score:+.4f} |"
            )
    if report.coarse_soup_style_responses:
        lines.extend(
            [
                "",
                "## Real Coarse-Grind SOUP Puck Responsiveness Audit (Early-Telemetry Seeded Pucks)",
                "",
                "| Preference History & Goal on Real SOUP Pucks | Peak Pressure (bar) | Mean Pressure (bar) | Beverage Yield (g) | Brew Ratio | Shot Duration (s) | Style Taste Score |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in report.coarse_soup_style_responses:
            lines.append(
                f"| {r.style_name} | {r.mean_peak_pressure_bar:.2f} bar | {r.mean_pressure_bar:.2f} bar | "
                f"{r.mean_yield_g:.1f} g | {r.mean_brew_ratio:.2f}x | {r.mean_shot_time_s:.1f} s | {r.mean_h3_style_score:+.4f} |"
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
    lines.append("")
    lines.extend(_fmt_gates(report.gates))
    return "\n".join(lines)
