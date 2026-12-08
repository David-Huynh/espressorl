"""Machine-agnostic 4 Hz Closed-Loop Live Brew Controller (Hexagonal Application Layer).

Implements `LiveShotConsumer` so it plugs directly into `LiveShotTelemetryService`.
Enforces:
  - Pre-shot-only fallback to static profile + CPBO when RL is disabled, missing, or invalid
    (never performs brittle mid-shot controller switching).
  - Exact GRU hidden-state reset (`h_0 = 0`) on `valve_open: False -> True`.
  - Pure-NumPy zero-PyTorch inference (`< 0.15 ms` per 4 Hz tick) via `NeubayActorArtifact`.
  - Zero-trust safety & `BrewStylePrior` verification before emitting any `ControlCommand`.
  - First-class Shadow Mode (`shadow_only=True`) for safe logging before live actuation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from espresso_rl.domain.hydraulic_control import ControlCommand
from espresso_rl.domain.live_telemetry import (
    LiveShotEndedEvent,
    LiveShotSampleEvent,
    LiveShotStartedEvent,
)
from espresso_rl.domain.neubay_policy import (
    BeanTasteContext,
    BrewStylePrior,
    NeubayActorArtifact,
    build_bean_taste_context,
    build_live_policy_obs,
    nominal_yield_for_dose,
)
from espresso_rl.domain.preference_reward import BeanPreferenceHistory, PreferenceRewardArtifact
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.ports.neubay_policy import LiveBrewCommandSink


@dataclass(frozen=True)
class LiveBrewSessionConfig:
    """Immutable pre-shot context configured before brew start for one shot."""

    dose_in_g: float = 18.0
    target_yield_hint_g: float | None = None
    roast_level_code: float = 0.0
    style_prior: BrewStylePrior = field(default_factory=BrewStylePrior.open_adaptive)
    history: BeanPreferenceHistory = field(default_factory=BeanPreferenceHistory.empty)
    rl_enabled: bool = True
    shadow_mode: bool = False

    def __post_init__(self) -> None:
        dose = float(self.dose_in_g)
        if not math.isfinite(dose) or not (5.0 <= dose <= 40.0):
            raise ValueError("dose_in_g must be finite and in [5.0, 40.0]")
        if self.target_yield_hint_g is not None:
            y = float(self.target_yield_hint_g)
            if not math.isfinite(y) or not (10.0 <= y <= 95.0):
                raise ValueError("target_yield_hint_g must be finite and in [10.0, 95.0]")
        roast = float(self.roast_level_code)
        if not math.isfinite(roast):
            raise ValueError("roast_level_code must be finite")


@dataclass
class _ActiveShotRuntime:
    shot_id: str
    config: LiveBrewSessionConfig
    fallback_static: bool
    fallback_reason: str | None = None
    bean_context: BeanTasteContext | None = None
    target_yield_hint_g: float = 36.0
    hidden: np.ndarray | None = None
    brew_started: bool = False
    brew_finished: bool = False
    brew_start_elapsed_ms: int = 0
    last_elapsed_ms: int | None = None
    water_pumped_ml: float = 0.0
    prev_pressure_target_bar: float = 1.0
    prev_flow_target_ml_s: float = 4.0
    prev_yield_stop_g: float = 36.0
    prev_pump_mode: int = PUMP_TARGET_MODE_PRESSURE
    emitted_ticks: int = 0


class LiveBrewController:
    """Hexagonal application service running the closed-loop NEUBAY Actor at 4 Hz."""

    def __init__(
        self,
        *,
        actor: NeubayActorArtifact | None,
        reward_artifact: PreferenceRewardArtifact | None,
        command_sink: LiveBrewCommandSink | None = None,
        default_session_config: LiveBrewSessionConfig | None = None,
    ) -> None:
        self._actor = actor
        self._reward = reward_artifact
        self._sink = command_sink
        self._default_config = default_session_config or LiveBrewSessionConfig()
        self._armed_config: LiveBrewSessionConfig | None = None
        self._sessions: dict[str, _ActiveShotRuntime] = {}

    def arm_next_shot(self, config: LiveBrewSessionConfig) -> None:
        """Configure bean history, dose, yield goal, and Starting Profile for the upcoming shot."""
        self._armed_config = config

    def active_session_ids(self) -> tuple[str, ...]:
        return tuple(self._sessions.keys())

    def shot_started(self, event: LiveShotStartedEvent) -> None:
        cfg = self._armed_config if self._armed_config is not None else self._default_config
        self._armed_config = None

        if not cfg.rl_enabled:
            rt = _ActiveShotRuntime(event.shot_id, cfg, fallback_static=True, fallback_reason="rl_disabled")
            self._sessions[event.shot_id] = rt
            if self._sink is not None:
                self._sink.notify_fallback(event.shot_id, "rl_disabled")
            return

        if self._actor is None or self._reward is None:
            rt = _ActiveShotRuntime(event.shot_id, cfg, fallback_static=True, fallback_reason="model_artifacts_missing")
            self._sessions[event.shot_id] = rt
            if self._sink is not None:
                self._sink.notify_fallback(event.shot_id, "model_artifacts_missing")
            return

        if self._actor.h3_emb_dim != self._reward.emb_dim:
            rt = _ActiveShotRuntime(event.shot_id, cfg, fallback_static=True, fallback_reason="artifact_embedding_mismatch")
            self._sessions[event.shot_id] = rt
            if self._sink is not None:
                self._sink.notify_fallback(event.shot_id, "artifact_embedding_mismatch")
            return

        safety = self._actor.safety_config
        if cfg.target_yield_hint_g is not None:
            y_hint = float(np.clip(cfg.target_yield_hint_g, safety.min_yield_stop_g, safety.max_yield_stop_g))
        elif self._actor.dual_limit:
            y_hint = cfg.style_prior.suggested_yield_g(
                cfg.dose_in_g,
                min_yield_g=safety.min_yield_stop_g,
                max_yield_g=safety.max_yield_stop_g,
            )
        else:
            y_hint = nominal_yield_for_dose(
                cfg.dose_in_g,
                min_yield_g=safety.min_yield_stop_g,
                max_yield_g=safety.max_yield_stop_g,
            )

        bean_ctx = self._actor.build_runtime_bean_context(
            self._reward,
            cfg.history,
            dose_in_g=cfg.dose_in_g,
            target_yield_hint_g=y_hint,
            roast_level_code=cfg.roast_level_code,
            style_prior=cfg.style_prior if self._actor.dual_limit else None,
        )
        p_lo, p_hi = safety.effective_pressure_corridor(cfg.style_prior if self._actor.dual_limit else None)
        q_lo, q_hi = safety.effective_flow_corridor(cfg.style_prior if self._actor.dual_limit else None)
        init_mode = (
            PUMP_TARGET_MODE_FLOW
            if cfg.style_prior.primary_pump_mode == PUMP_TARGET_MODE_FLOW
            else PUMP_TARGET_MODE_PRESSURE
        )
        self._sessions[event.shot_id] = _ActiveShotRuntime(
            shot_id=event.shot_id,
            config=cfg,
            fallback_static=False,
            bean_context=bean_ctx,
            target_yield_hint_g=y_hint,
            hidden=self._actor.initial_hidden(),
            prev_pressure_target_bar=float(np.clip(1.0, p_lo, p_hi)),
            prev_flow_target_ml_s=float(0.5 * (q_lo + q_hi)),
            prev_yield_stop_g=y_hint,
            prev_pump_mode=init_mode,
        )

    def shot_sample(self, event: LiveShotSampleEvent) -> None:
        self.step_sample(event)

    def step_sample(self, event: LiveShotSampleEvent) -> ControlCommand | None:
        """Process one 4 Hz live telemetry sample and return the validated `ControlCommand` (or None)."""
        rt = self._sessions.get(event.shot_id)
        if rt is None or rt.fallback_static or rt.brew_finished:
            return None
        assert self._actor is not None and rt.bean_context is not None

        # Wait strictly for brew valve open (t_0 = brew_start); reset GRU hidden state to 0 at rising edge.
        if not event.valve_open:
            if rt.brew_started:
                rt.brew_finished = True
            rt.last_elapsed_ms = event.elapsed_ms
            return None

        if not rt.brew_started:
            rt.brew_started = True
            rt.brew_start_elapsed_ms = event.elapsed_ms
            rt.hidden = self._actor.initial_hidden()
            rt.water_pumped_ml = 0.0
            rt.emitted_ticks = 0
            dt_s = 0.25
        else:
            dt_ms = (
                event.elapsed_ms - rt.last_elapsed_ms
                if rt.last_elapsed_ms is not None and event.elapsed_ms > rt.last_elapsed_ms
                else 250
            )
            dt_s = float(np.clip(dt_ms / 1000.0, 0.05, 1.0))

        rt.last_elapsed_ms = event.elapsed_ms
        safety = self._actor.safety_config
        if rt.emitted_ticks >= safety.max_shot_steps:
            rt.brew_finished = True
            return None

        rt.water_pumped_ml = min(510.0, rt.water_pumped_ml + max(0.0, float(event.pump_flow_ml_s)) * dt_s)
        brew_elapsed_s = max(0.0, (event.elapsed_ms - rt.brew_start_elapsed_ms) / 1000.0)

        obs = build_live_policy_obs(
            pressure_bar=event.pressure_bar,
            pump_flow_ml_s=event.pump_flow_ml_s,
            beverage_flow_g_s=event.beverage_flow_g_s,
            weight_g=max(0.0, event.weight_g),
            water_pumped_ml=rt.water_pumped_ml,
            temperature_c=event.temperature_c,
            elapsed_s=brew_elapsed_s,
            prev_pressure_target_bar=rt.prev_pressure_target_bar,
            prev_yield_stop_g=rt.prev_yield_stop_g,
            target_yield_hint_g=rt.target_yield_hint_g,
            bean_context=rt.bean_context,
            prev_flow_target_ml_s=rt.prev_flow_target_ml_s if self._actor.dual_limit else None,
            prev_pump_mode=rt.prev_pump_mode,
        )

        sp = rt.config.style_prior if self._actor.dual_limit else None
        cmd, next_h = self._actor.act_safe(
            obs,
            rt.hidden,
            previous_pressure_bar=rt.prev_pressure_target_bar,
            previous_flow_ml_s=rt.prev_flow_target_ml_s,
            target_yield_hint_g=rt.target_yield_hint_g,
            style_prior=sp,
            dt_s=dt_s,
        )
        # Zero-trust independent verification of hard hardware & style invariants before emission.
        p_lo, p_hi = safety.effective_pressure_corridor(sp)
        q_lo, q_hi = safety.effective_flow_corridor(sp)
        if (
            not (p_lo - 1e-5 <= cmd.pressure_target_bar <= p_hi + 1e-5)
            or not (safety.min_pressure_bar - 1e-5 <= cmd.pressure_target_bar <= safety.max_pressure_bar + 1e-5)
            or not (safety.min_yield_stop_g - 1e-5 <= cmd.yield_stop_g <= safety.max_yield_stop_g + 1e-5)
            or (self._actor.dual_limit and not (q_lo - 1e-5 <= cmd.flow_target_ml_s <= q_hi + 1e-5))
        ):
            raise RuntimeError("zero-trust safety verification rejected NEUBAY control command")

        rt.hidden = next_h
        rt.prev_pressure_target_bar = cmd.pressure_target_bar
        rt.prev_flow_target_ml_s = cmd.flow_target_ml_s
        rt.prev_yield_stop_g = cmd.yield_stop_g
        rt.prev_pump_mode = cmd.pump_target_mode
        rt.emitted_ticks += 1

        if self._sink is not None:
            self._sink.emit_command(
                event.shot_id,
                event.sequence,
                cmd,
                shadow_only=rt.config.shadow_mode,
            )
        return cmd

    def shot_ended(self, event: LiveShotEndedEvent) -> None:
        self._sessions.pop(event.shot_id, None)
