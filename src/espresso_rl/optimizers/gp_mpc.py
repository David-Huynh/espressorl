from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from espresso_rl.domain.hydraulic_control import (
    ControlCommand,
    HydraulicControlEnvelope,
    HydraulicState,
    SplineTrajectoryBasis,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.optimizers.hydraulic_dynamics import CombinedHydraulicPredictor, F32


@dataclass(frozen=True)
class CemGpMpcConfig:
    """ESP32-S3-sized Cross-Entropy Method GP-MPC configuration."""

    horizon_steps: int = 16
    control_knots: int = 4
    cem_iterations: int = 3
    candidate_count: int = 32
    elite_count: int = 6
    initial_pressure_std_bar: float = 1.2
    initial_flow_std_ml_s: float = 0.5
    min_std: float = 0.08
    tracking_weight: float = 4.0
    smoothness_weight: float = 0.35
    base_deviation_weight: float = 0.08
    uncertainty_weight: float = 0.50
    safety_ucb_beta: float = 2.0
    safety_barrier_weight: float = 250.0
    random_seed: int = 17

    def __post_init__(self) -> None:
        if self.horizon_steps < 2 or self.control_knots < 2:
            raise ValueError("horizon_steps and control_knots must be at least 2")
        if self.candidate_count < 4 or not 1 <= self.elite_count < self.candidate_count:
            raise ValueError("invalid CEM candidate_count / elite_count")


class CemGpMpcController:
    """Cautious Level 1 GP-MPC compatible with arbitrary pressure or flow phases."""

    def __init__(
        self,
        predictor: CombinedHydraulicPredictor,
        *,
        envelope: HydraulicControlEnvelope | None = None,
        spline_basis: SplineTrajectoryBasis | None = None,
        config: CemGpMpcConfig | None = None,
    ) -> None:
        self.predictor = predictor
        self.envelope = envelope or HydraulicControlEnvelope()
        self.spline_basis = spline_basis or SplineTrajectoryBasis(knot_count=3, max_abs_delta=1.5)
        self.config = config or CemGpMpcConfig()
        self._rng = np.random.default_rng(self.config.random_seed)
        self._last_pressure_knots: np.ndarray | None = None
        self._last_flow_knots: np.ndarray | None = None
        self._last_commanded_pressure: float | None = None
        self._last_commanded_flow: float | None = None
        self._knot_positions = np.linspace(0.0, self.config.horizon_steps - 1, self.config.control_knots, dtype=F32)
        self._step_positions = np.arange(self.config.horizon_steps, dtype=F32)

    def reset_shot(self) -> None:
        self._last_pressure_knots = None
        self._last_flow_knots = None
        self._last_commanded_pressure = None
        self._last_commanded_flow = None
        self._rng = np.random.default_rng(self.config.random_seed)

    def _expand_knots(self, knots: np.ndarray) -> np.ndarray:
        return np.interp(self._step_positions, self._knot_positions, knots).astype(F32)

    def _apply_corridor_and_slew(
        self,
        plan: np.ndarray,
        base_plan: np.ndarray,
        *,
        previous_value: float,
        min_val: float,
        max_val: float,
        max_base_delta: float,
        max_step_slew: float,
    ) -> np.ndarray:
        out = np.empty_like(plan, dtype=F32)
        prev = F32(previous_value)
        for idx in range(len(plan)):
            base = base_plan[idx]
            lo = max(F32(min_val), base - F32(max_base_delta))
            hi = min(F32(max_val), base + F32(max_base_delta))
            val = F32(np.clip(plan[idx], lo, hi))
            val = F32(np.clip(val, prev - F32(max_step_slew), prev + F32(max_step_slew)))
            val = F32(np.clip(val, F32(min_val), F32(max_val)))
            out[idx] = val
            prev = val
        return out

    def compute_command(
        self,
        *,
        state: HydraulicState,
        base_modes: np.ndarray,
        base_pressure_targets: np.ndarray,
        base_flow_targets: np.ndarray,
        reference_beverage_flow: np.ndarray,
        delta_theta: tuple[float, ...] | np.ndarray,
        relative_grind_steps: float,
        dose_in_g: float,
        target_yield_g: float,
        in_brew_phase: bool = True,
    ) -> ControlCommand:
        """Compute one safe, bounded Level 1 control command in float32."""
        h = self.config.horizon_steps
        dt_s = self.predictor.physics.dt_s
        yield_stop = float(np.clip(target_yield_g, self.envelope.min_yield_stop_g, self.envelope.max_yield_stop_g))

        # Validate horizon inputs; zero-trust fallback to unmodified base target.
        modes = np.asarray(base_modes[:h], dtype=np.uint8)
        base_p = np.asarray(base_pressure_targets[:h], dtype=F32)
        base_q = np.asarray(base_flow_targets[:h], dtype=F32)
        ref_q = np.asarray(reference_beverage_flow[:h], dtype=F32)
        if (
            len(modes) != h
            or len(base_p) != h
            or len(base_q) != h
            or len(ref_q) != h
            or not (np.all(np.isfinite(base_p)) and np.all(np.isfinite(base_q)) and np.all(np.isfinite(ref_q)))
        ):
            return self._base_fallback(state, base_p, base_q, yield_stop, reason="invalid_horizon_inputs")

        active_mode = int(modes[0])
        if active_mode not in {PUMP_TARGET_MODE_PRESSURE, PUMP_TARGET_MODE_FLOW}:
            return self._base_fallback(state, base_p, base_q, yield_stop, reason="unsupported_mode_fallback")

        # Do not actuate during dry pre-infusion / unpressurized headspace fill.
        if (
            not in_brew_phase
            or state.pressure_bar < self.envelope.min_activation_pressure_bar
            or state.weight_g < self.envelope.min_activation_weight_g
        ):
            self._last_commanded_pressure = float(base_p[0])
            self._last_commanded_flow = float(base_q[0])
            return ControlCommand(
                pump_target_mode=active_mode,
                pressure_target_bar=float(np.clip(base_p[0], self.envelope.min_pressure_bar, self.envelope.max_pressure_bar)),
                flow_target_ml_s=float(np.clip(base_q[0], self.envelope.min_flow_ml_s, self.envelope.max_flow_ml_s)),
                yield_stop_g=yield_stop,
                fallback_used=True,
                reason="waiting_for_brew_activation",
            )

        try:
            delta_arr = self.spline_basis.validate_delta(delta_theta)
        except ValueError:
            return self._base_fallback(state, base_p, base_q, yield_stop, reason="invalid_spline_delta")

        # Build Level 1 spline-warped beverage-flow reference over shot progress s in [0, 1].
        est_weights = np.clip(
            state.weight_g + np.cumsum(np.maximum(ref_q, F32(0.0)) * F32(dt_s)),
            F32(0.0),
            F32(yield_stop),
        )
        progress = est_weights / F32(max(yield_stop, 1.0))
        target_q_curve = self.spline_basis.warp_target(
            ref_q,
            progress,
            delta_arr,
            minimum=0.2,
            maximum=self.envelope.max_predicted_flow_g_s,
        )

        # Optimize in whichever control channel the current phase uses (no mode chatter).
        is_pressure_mode = active_mode == PUMP_TARGET_MODE_PRESSURE
        if is_pressure_mode:
            prev_val = (
                float(state.pressure_bar)
                if self._last_commanded_pressure is None
                else self._last_commanded_pressure
            )
            base_knots = np.interp(self._knot_positions, self._step_positions, base_p).astype(F32)
            mean_knots = (
                base_knots.copy()
                if self._last_pressure_knots is None
                else np.clip(
                    self._last_pressure_knots,
                    base_knots - F32(self.envelope.max_base_pressure_delta_bar),
                    base_knots + F32(self.envelope.max_base_pressure_delta_bar),
                ).astype(F32)
            )
            std_knots = np.full(self.config.control_knots, F32(self.config.initial_pressure_std_bar), dtype=F32)
            max_step_slew = self.envelope.max_pressure_slew_bar_s * dt_s
            min_val, max_val = self.envelope.min_pressure_bar, self.envelope.max_pressure_bar
            max_base_delta = self.envelope.max_base_pressure_delta_bar
            active_base_plan = base_p
        else:
            prev_val = (
                float(state.pump_flow_ml_s)
                if self._last_commanded_flow is None
                else self._last_commanded_flow
            )
            base_knots = np.interp(self._knot_positions, self._step_positions, base_q).astype(F32)
            mean_knots = (
                base_knots.copy()
                if self._last_flow_knots is None
                else np.clip(
                    self._last_flow_knots,
                    base_knots - F32(self.envelope.max_base_flow_delta_ml_s),
                    base_knots + F32(self.envelope.max_base_flow_delta_ml_s),
                ).astype(F32)
            )
            std_knots = np.full(self.config.control_knots, F32(self.config.initial_flow_std_ml_s), dtype=F32)
            max_step_slew = self.envelope.max_flow_slew_ml_s2 * dt_s
            min_val, max_val = self.envelope.min_flow_ml_s, self.envelope.max_flow_ml_s
            max_base_delta = self.envelope.max_base_flow_delta_ml_s
            active_base_plan = base_q

        best_cost = math.inf
        best_plan = active_base_plan.copy()
        best_knots = base_knots.copy()

        for _ in range(self.config.cem_iterations):
            knots_batch = np.empty((self.config.candidate_count, self.config.control_knots), dtype=F32)
            # Candidate #0 is always the unmodified base profile schedule.
            knots_batch[0] = base_knots
            noise = self._rng.standard_normal(
                (self.config.candidate_count - 1, self.config.control_knots)
            ).astype(F32)
            knots_batch[1:] = mean_knots[None, :] + noise * std_knots[None, :]

            costs = np.full(self.config.candidate_count, math.inf, dtype=np.float64)
            clamped_plans = np.empty((self.config.candidate_count, h), dtype=F32)

            for idx in range(self.config.candidate_count):
                raw_plan = self._expand_knots(knots_batch[idx])
                plan = self._apply_corridor_and_slew(
                    raw_plan,
                    active_base_plan,
                    previous_value=prev_val,
                    min_val=min_val,
                    max_val=max_val,
                    max_base_delta=max_base_delta,
                    max_step_slew=max_step_slew,
                )
                clamped_plans[idx] = plan
                p_plan = plan if is_pressure_mode else base_p
                q_plan = base_q if is_pressure_mode else plan

                pred = self.predictor.rollout(
                    state,
                    modes,
                    p_plan,
                    q_plan,
                    relative_grind_steps=relative_grind_steps,
                    dose_in_g=dose_in_g,
                    propagate_uncertainty=True,
                )
                if not (
                    np.all(np.isfinite(pred.pressure_bar))
                    and np.all(np.isfinite(pred.beverage_flow_g_s))
                    and np.all(np.isfinite(pred.beverage_flow_std_g_s))
                ):
                    continue

                flow_err = pred.beverage_flow_g_s - target_q_curve
                tracking_cost = float(np.mean(flow_err * flow_err)) * self.config.tracking_weight
                du = np.diff(np.concatenate(([F32(prev_val)], plan)))
                smooth_cost = float(np.mean(du * du)) * self.config.smoothness_weight
                dev = plan - active_base_plan
                base_cost = float(np.mean(dev * dev)) * self.config.base_deviation_weight
                uncert_cost = (
                    float(np.mean(pred.beverage_flow_std_g_s * pred.beverage_flow_std_g_s))
                    * self.config.uncertainty_weight
                )
                p_ucb = pred.pressure_bar + F32(self.config.safety_ucb_beta) * pred.pressure_std_bar
                q_ucb = pred.beverage_flow_g_s + F32(self.config.safety_ucb_beta) * pred.beverage_flow_std_g_s
                p_viol = np.maximum(p_ucb - F32(self.envelope.max_predicted_pressure_bar), F32(0.0))
                q_viol = np.maximum(q_ucb - F32(self.envelope.max_predicted_flow_g_s), F32(0.0))
                barrier_cost = (
                    float(np.mean(p_viol * p_viol + q_viol * q_viol)) * self.config.safety_barrier_weight
                )
                cost = tracking_cost + smooth_cost + base_cost + uncert_cost + barrier_cost
                costs[idx] = cost
                if cost < best_cost:
                    best_cost = cost
                    best_plan = plan.copy()
                    best_knots = np.interp(self._knot_positions, self._step_positions, plan).astype(F32)

            if not np.any(np.isfinite(costs)):
                return self._base_fallback(state, base_p, base_q, yield_stop, reason="non_finite_cem_rollout")

            elite_indices = np.argsort(costs)[: self.config.elite_count]
            elite_knots = np.asarray(
                [np.interp(self._knot_positions, self._step_positions, clamped_plans[i]) for i in elite_indices],
                dtype=F32,
            )
            mean_knots = np.mean(elite_knots, axis=0).astype(F32)
            std_knots = np.maximum(np.std(elite_knots, axis=0), F32(self.config.min_std)).astype(F32)

        if is_pressure_mode:
            self._last_pressure_knots = best_knots
            p_cmd = self.envelope.clamp_pressure_target(
                float(best_plan[0]),
                base_bar=float(base_p[0]),
                previous_bar=prev_val,
                dt_s=dt_s,
            )
            self._last_commanded_pressure = p_cmd
            q_cmd = float(np.clip(base_q[0], self.envelope.min_flow_ml_s, self.envelope.max_flow_ml_s))
        else:
            self._last_flow_knots = best_knots
            q_cmd = self.envelope.clamp_flow_target(
                float(best_plan[0]),
                base_ml_s=float(base_q[0]),
                previous_ml_s=prev_val,
                dt_s=dt_s,
            )
            self._last_commanded_flow = q_cmd
            p_cmd = float(np.clip(base_p[0], self.envelope.min_pressure_bar, self.envelope.max_pressure_bar))

        return ControlCommand(
            pump_target_mode=active_mode,
            pressure_target_bar=p_cmd,
            flow_target_ml_s=q_cmd,
            yield_stop_g=yield_stop,
            fallback_used=False,
            reason="mpc_optimal",
        )

    def _base_fallback(
        self,
        state: HydraulicState,
        base_p: np.ndarray,
        base_q: np.ndarray,
        yield_stop: float,
        *,
        reason: str,
    ) -> ControlCommand:
        p_val = float(base_p[0]) if len(base_p) and math.isfinite(float(base_p[0])) else state.pressure_bar
        q_val = float(base_q[0]) if len(base_q) and math.isfinite(float(base_q[0])) else state.pump_flow_ml_s
        return ControlCommand(
            pump_target_mode=state.pump_target_mode,
            pressure_target_bar=float(np.clip(p_val, self.envelope.min_pressure_bar, self.envelope.max_pressure_bar)),
            flow_target_ml_s=float(np.clip(q_val, self.envelope.min_flow_ml_s, self.envelope.max_flow_ml_s)),
            yield_stop_g=yield_stop,
            fallback_used=True,
            reason=reason,
        )
