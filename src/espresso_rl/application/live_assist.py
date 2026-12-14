"""Machine-agnostic 4 Hz closed-loop Live Assist policy service (Application Layer).

Consumes canonical `LiveShotStartedEvent` / `LiveShotSampleEvent` / `LiveShotEndedEvent`
stream events via the `LiveShotConsumer` port, evaluates the verified Recurrent NEUBAY
Actor (`v6_deepsets`) conditioned on Stage-2-only H3 per-bean preference history, and
emits safety-clamped `LiveControlCommandEvent` leases via `LiveControlCommandPublisher`.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from threading import RLock
from typing import Callable

import numpy as np

from espresso_rl.domain.cpbo import (
    ComparisonMode,
    PendingPreferenceRequest,
    PreferenceAnchorSummary,
    PreferenceLabel,
)
from espresso_rl.domain.events import PreferenceFeedbackEvent
from espresso_rl.domain.live_telemetry import (
    ActorTasteComparison,
    LiveControlCommandEvent,
    LiveShotEndedEvent,
    LiveShotSampleEvent,
    LiveShotStartedEvent,
)
from espresso_rl.domain.models import ShotRecord, ShotType
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODER_H3_V2,
    HISTORY_ENCODER_SEQUENCE_A3,
    BeanTasteContext,
    BrewStylePrior,
    NeubayActorArtifact,
    apply_control_mode_override,
    build_live_policy_obs,
    resolve_initial_live_targets,
    resolve_target_yield_hint_g,
    should_use_actor_preference_history,
)
from espresso_rl.domain.preference_reward import (
    BeanPreferenceHistory,
    HistoricalPreferenceObservation,
    PreferenceRewardArtifact,
    RewardShotFeatures,
    extract_reward_features_22d,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_PRESSURE
from espresso_rl.domain.sequence_preference_reward import (
    SequenceHistoricalPreferenceObservation,
    SequencePreferenceHistory,
    SequencePreferenceRewardArtifact,
    SequenceShotObservation,
    extract_sequence_reward_observation,
)
from espresso_rl.ports.live_telemetry import (
    ActorTasteHistoryRepository,
    LiveControlCommandPublisher,
)
from espresso_rl.ports.repositories import ShotRepository

logger = logging.getLogger(__name__)

DEFAULT_OFFBOARD_LEASE_DURATION_MS = 750
MAX_ACTIVE_LIVE_SESSIONS = 16
STAGE2_TASTE_RUN_PREFIX = "stage2_taste:"


def is_stage2_taste_run_id(optimization_run_id: str | None) -> bool:
    return isinstance(optimization_run_id, str) and optimization_run_id.startswith(STAGE2_TASTE_RUN_PREFIX)


@dataclass
class _ActiveShotPolicyState:
    shot_id: str
    install_id: str
    machine_id: str
    bean_context_id: str | None
    style_prior: BrewStylePrior
    bean_context: BeanTasteContext
    hidden: np.ndarray
    dose_g: float
    target_yield_hint_g: float
    is_adaptive_profile: bool
    live_assist_enabled: bool
    prev_pressure_target_bar: float = 1.0
    prev_flow_target_ml_s: float = 4.0
    prev_yield_stop_g: float = 36.0
    prev_pump_mode: int = PUMP_TARGET_MODE_PRESSURE
    valve_latched: bool = False
    max_weight_g: float = 0.0
    last_elapsed_ms: int = 0
    integrated_water_ml: float = 0.0


def extract_shot_record_reward_features(shot: ShotRecord) -> RewardShotFeatures | None:
    """Extract canonical 22D H3 features from a stored `ShotRecord` if telemetry is complete."""
    seq = shot.fixed_cadence_sequence
    if seq is None or seq.step_count < 2:
        return None
    dose_g = float(shot.dose_in_g if shot.dose_observed else (shot.dose_target_g or shot.dose_in_g))
    if not math.isfinite(dose_g) or dose_g <= 1.0 or dose_g > 50.0:
        return None
    dt_s = float(seq.sample_interval_ms) / 1000.0
    elapsed_s = np.arange(seq.step_count, dtype=np.float64) * dt_s
    try:
        return extract_reward_features_22d(
            elapsed_s=elapsed_s,
            pressure_bar=seq.pressure_bar,
            pressure_target_bar=seq.pressure_target_bar,
            beverage_flow_gs=seq.beverage_flow_g_s,
            weight_g=seq.weight_g,
            temperature_c=seq.temperature_c,
            valve_open=seq.valve_open.astype(bool),
            dose_g=dose_g,
            beverage_out_g=shot.beverage_out_g,
            shot_time_s=shot.shot_time_s,
        )
    except ValueError:
        return None


def extract_shot_record_sequence_observation(
    shot: ShotRecord,
    *,
    feature_version: int = 1,
) -> SequenceShotObservation | None:
    """Extract a canonical 2 Hz `SequenceShotObservation` from a stored `ShotRecord` for A3 encoding."""
    seq = shot.fixed_cadence_sequence
    if seq is None or seq.step_count < 4:
        return None
    dose_g = float(shot.dose_in_g if shot.dose_observed else (shot.dose_target_g or shot.dose_in_g))
    if not math.isfinite(dose_g) or dose_g < 4.0 or dose_g > 40.0:
        return None
    dt_s = float(seq.sample_interval_ms) / 1000.0
    elapsed_s = np.arange(seq.step_count, dtype=np.float64) * dt_s
    fv = int(feature_version)
    try:
        return extract_sequence_reward_observation(
            elapsed_s=elapsed_s,
            pressure_bar=seq.pressure_bar,
            beverage_flow_gs=seq.beverage_flow_g_s,
            weight_g=seq.weight_g,
            temperature_c=seq.temperature_c,
            valve_open=seq.valve_open.astype(bool),
            dose_g=dose_g,
            roast_level_code=0.0,
            pump_flow_ml_s=seq.pump_flow_ml_s if fv == 2 else None,
            feature_version=fv,
        )
    except ValueError:
        return None


# Signature: (install_id, machine_id, bean_context_id) -> (cpbo_dial_in_active, cpbo_locally_converged)
CpboStageLookup = Callable[[str, str, str | None], tuple[bool, bool]]


class LiveAssistPolicyService:
    """Application service implementing `LiveShotConsumer` for 4 Hz off-board Live Assist."""

    def __init__(
        self,
        *,
        actor: NeubayActorArtifact | None,
        h3: PreferenceRewardArtifact | None = None,
        seq_encoder: SequencePreferenceRewardArtifact | None = None,
        shots: ShotRepository,
        taste_history: ActorTasteHistoryRepository,
        publisher: LiveControlCommandPublisher,
        cpbo_stage_lookup: CpboStageLookup | None = None,
        lease_duration_ms: int = DEFAULT_OFFBOARD_LEASE_DURATION_MS,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        if not 250 <= int(lease_duration_ms) <= 1000:
            raise ValueError("lease_duration_ms must be in [250, 1000]")
        self._actor: NeubayActorArtifact | None = None
        self._h3: PreferenceRewardArtifact | None = None
        self._seq_encoder: SequencePreferenceRewardArtifact | None = None
        if actor is not None and actor.dual_limit:
            if (
                actor.history_encoder_type == HISTORY_ENCODER_SEQUENCE_A3
                and seq_encoder is not None
                and actor.h3_emb_dim == seq_encoder.emb_dim
            ):
                self._actor = actor
                self._seq_encoder = seq_encoder
            elif (
                actor.history_encoder_type == HISTORY_ENCODER_H3_V2
                and h3 is not None
                and actor.h3_emb_dim == h3.emb_dim
            ):
                self._actor = actor
                self._h3 = h3
        self._shots = shots
        self._taste_history = taste_history
        self._publisher = publisher
        self._cpbo_stage_lookup = cpbo_stage_lookup
        self._lease_duration_ms = int(lease_duration_ms)
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._lock = RLock()
        self._sessions: dict[str, _ActiveShotPolicyState] = {}
        self._last_inference_us: int = 0

    @property
    def ready(self) -> bool:
        return self._actor is not None and (self._h3 is not None or self._seq_encoder is not None)

    @property
    def last_inference_us(self) -> int:
        with self._lock:
            return self._last_inference_us

    def active_session_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._sessions.keys())

    def record_stage2_comparison(
        self,
        *,
        comparison_id: str,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None,
        winner_shot_id: str,
        loser_shot_id: str,
        cpbo_dial_in_active: bool,
        cpbo_locally_converged: bool,
        created_at: int,
        confidence: float = 1.0,
    ) -> bool:
        """Persist a pairwise comparison for Actor H_bean ONLY in Stage 2 (never during active Stage 1 Dial-In)."""
        if not bean_context_id:
            return False
        if cpbo_dial_in_active and not cpbo_locally_converged:
            return False
        comparison = ActorTasteComparison(
            comparison_id=comparison_id,
            install_id=install_id,
            machine_id=machine_id,
            bean_context_id=bean_context_id,
            winner_shot_id=winner_shot_id,
            loser_shot_id=loser_shot_id,
            confidence=confidence,
            created_at=created_at,
        )
        self._taste_history.record_comparison(comparison)
        return True

    def count_bean_taste_comparisons(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None,
    ) -> int:
        if not bean_context_id:
            return 0
        return self._taste_history.count_comparisons(install_id, machine_id, bean_context_id)

    def clear_bean_taste_history(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None,
    ) -> int:
        if not bean_context_id:
            return 0
        return self._taste_history.clear_bean_history(install_id, machine_id, bean_context_id)

    def clear_owner_taste_history(self, install_id: str, machine_id: str) -> int:
        with self._lock:
            self._sessions.clear()
        return self._taste_history.clear_owner_history(install_id, machine_id)

    def _shot_has_usable_telemetry(self, shot: ShotRecord) -> bool:
        if self._seq_encoder is not None:
            return extract_shot_record_sequence_observation(shot, feature_version=self._seq_encoder.feature_version) is not None
        return extract_shot_record_reward_features(shot) is not None

    def build_stage2_preference_request(
        self,
        shot: ShotRecord,
        *,
        comparison_mode: ComparisonMode = ComparisonMode.BEST_INCUMBENT,
    ) -> PendingPreferenceRequest | None:
        """Build a lightweight Stage-2 pairwise comparison prompt without mutating CPBO state."""
        if (
            shot.shot_type != ShotType.ESPRESSO
            or shot.exclude_from_local_optimization
            or not shot.bean_context_id
        ):
            return None
        if not self._shot_has_usable_telemetry(shot):
            return None

        anchor_shot: ShotRecord | None = None
        existing_pairs = self._taste_history.list_comparisons(
            shot.install_id,
            shot.machine_id,
            shot.bean_context_id,
            limit=16,
        )
        for comp in reversed(existing_pairs):
            if comp.winner_shot_id == shot.shot_id:
                continue
            candidate = self._shots.get(comp.winner_shot_id)
            if (
                candidate is not None
                and candidate.bean_context_id == shot.bean_context_id
                and not candidate.exclude_from_local_optimization
                and self._shot_has_usable_telemetry(candidate)
            ):
                anchor_shot = candidate
                break

        if anchor_shot is None:
            recent = self._shots.list_recent(
                install_id=shot.install_id,
                machine_id=shot.machine_id,
                bean_context_id=shot.bean_context_id,
                limit=50,
            )
            for candidate in reversed(recent):
                if (
                    candidate.shot_id != shot.shot_id
                    and candidate.shot_type == ShotType.ESPRESSO
                    and not candidate.exclude_from_local_optimization
                    and self._shot_has_usable_telemetry(candidate)
                ):
                    anchor_shot = candidate
                    break

        if anchor_shot is None:
            return None

        anchor_dose = anchor_shot.dose_in_g if anchor_shot.dose_observed else anchor_shot.dose_target_g
        anchor_summary: PreferenceAnchorSummary | None = None
        if (
            anchor_shot.relative_grind_steps_from_reference is not None
            and math.isfinite(anchor_shot.relative_grind_steps_from_reference)
            and anchor_dose is not None
            and math.isfinite(anchor_dose)
            and anchor_dose > 0.0
            and math.isfinite(anchor_shot.target_yield_g)
            and anchor_shot.target_yield_g > 0.0
        ):
            anchor_summary = PreferenceAnchorSummary(
                timestamp=anchor_shot.timestamp,
                relative_grind_steps_from_reference=anchor_shot.relative_grind_steps_from_reference,
                dose_g=anchor_dose,
                target_yield_g=anchor_shot.target_yield_g,
                beverage_out_g=anchor_shot.beverage_out_g,
                current_absolute_step=anchor_shot.current_absolute_step,
                profile_label=anchor_shot.profile_label,
            )
        return PendingPreferenceRequest(
            install_id=shot.install_id,
            machine_id=shot.machine_id,
            optimization_run_id=f"{STAGE2_TASTE_RUN_PREFIX}{shot.bean_context_id}",
            new_shot_id=shot.shot_id,
            anchor_shot_id=anchor_shot.shot_id,
            comparison_mode=comparison_mode,
            taste_goal=shot.taste_goal,
            recommendation_id=None,
            anchor=anchor_summary,
        )

    def handle_stage2_preference(self, event: PreferenceFeedbackEvent) -> bool:
        """Record a Stage-2-only taste comparison directly into H_bean history without touching CPBO."""
        if not is_stage2_taste_run_id(event.optimization_run_id):
            raise ValueError("not a Stage-2 taste preference run")
        bean_context_id = event.optimization_run_id.removeprefix(STAGE2_TASTE_RUN_PREFIX).strip()
        if not bean_context_id:
            raise ValueError("Stage-2 taste run is missing bean_context_id")
        if event.abstained or event.label == PreferenceLabel.TIE:
            return False
        if event.new_shot_id == event.anchor_shot_id:
            raise ValueError("comparison shots must differ")
        new_shot = self._shots.get(event.new_shot_id)
        anchor_shot = self._shots.get(event.anchor_shot_id)
        if new_shot is None or anchor_shot is None:
            raise ValueError("Stage-2 preference references unknown shot(s)")
        if new_shot.install_id != event.install_id or anchor_shot.install_id != event.install_id:
            raise ValueError("Stage-2 preference shot owner mismatch")
        if new_shot.bean_context_id != bean_context_id or anchor_shot.bean_context_id != bean_context_id:
            raise ValueError("Stage-2 preference shots do not belong to the target bean context")

        winner_id = event.new_shot_id if event.label == PreferenceLabel.NEW_BETTER else event.anchor_shot_id
        loser_id = event.anchor_shot_id if event.label == PreferenceLabel.NEW_BETTER else event.new_shot_id
        comparison_id = f"stage2:{event.new_shot_id}:{event.anchor_shot_id}"
        return self.record_stage2_comparison(
            comparison_id=comparison_id,
            install_id=event.install_id,
            machine_id=event.machine_id,
            bean_context_id=bean_context_id,
            winner_shot_id=winner_id,
            loser_shot_id=loser_id,
            cpbo_dial_in_active=False,
            cpbo_locally_converged=True,
            created_at=int(event.timestamp),
            confidence=1.0,
        )

    def _build_stage2_bean_history(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str,
    ) -> BeanPreferenceHistory:
        assert self._h3 is not None
        comparisons = self._taste_history.list_comparisons(
            install_id,
            machine_id,
            bean_context_id,
            limit=max(1, int(self._h3.max_history_pairs)),
        )
        if not comparisons:
            return BeanPreferenceHistory.empty()

        features_by_shot: dict[str, RewardShotFeatures] = {}
        observations: list[HistoricalPreferenceObservation] = []
        participating_features: list[RewardShotFeatures] = []
        seen_shots: set[str] = set()

        for comp in comparisons:
            for sid in (comp.winner_shot_id, comp.loser_shot_id):
                if sid not in features_by_shot:
                    record = self._shots.get(sid)
                    feat = extract_shot_record_reward_features(record) if record is not None else None
                    if feat is not None:
                        features_by_shot[sid] = feat
            w_feat = features_by_shot.get(comp.winner_shot_id)
            l_feat = features_by_shot.get(comp.loser_shot_id)
            if w_feat is None or l_feat is None:
                continue
            observations.append(
                HistoricalPreferenceObservation(
                    winner_features=w_feat,
                    loser_features=l_feat,
                    confidence=comp.confidence,
                )
            )
            for sid, feat in ((comp.winner_shot_id, w_feat), (comp.loser_shot_id, l_feat)):
                if sid not in seen_shots:
                    seen_shots.add(sid)
                    participating_features.append(feat)

        if not observations:
            return BeanPreferenceHistory.empty()
        return BeanPreferenceHistory(
            comparisons=tuple(observations),
            prior_shot_features=tuple(participating_features),
        )

    def _build_stage2_sequence_history(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str,
    ) -> SequencePreferenceHistory:
        assert self._seq_encoder is not None
        comparisons = self._taste_history.list_comparisons(
            install_id,
            machine_id,
            bean_context_id,
            limit=max(1, int(self._seq_encoder.max_history_pairs)),
        )
        if not comparisons:
            return SequencePreferenceHistory.empty()

        obs_by_shot: dict[str, SequenceShotObservation] = {}
        observations: list[SequenceHistoricalPreferenceObservation] = []
        participating_obs: list[SequenceShotObservation] = []
        seen_shots: set[str] = set()

        for comp in comparisons:
            for sid in (comp.winner_shot_id, comp.loser_shot_id):
                if sid not in obs_by_shot:
                    record = self._shots.get(sid)
                    obs = (
                        extract_shot_record_sequence_observation(record, feature_version=self._seq_encoder.feature_version)
                        if record is not None
                        else None
                    )
                    if obs is not None:
                        obs_by_shot[sid] = obs
            w_obs = obs_by_shot.get(comp.winner_shot_id)
            l_obs = obs_by_shot.get(comp.loser_shot_id)
            if w_obs is None or l_obs is None:
                continue
            observations.append(
                SequenceHistoricalPreferenceObservation(
                    winner_obs=w_obs,
                    loser_obs=l_obs,
                    confidence=comp.confidence,
                )
            )
            for sid, obs in ((comp.winner_shot_id, w_obs), (comp.loser_shot_id, l_obs)):
                if sid not in seen_shots:
                    seen_shots.add(sid)
                    participating_obs.append(obs)

        if not observations:
            return SequencePreferenceHistory.empty()
        return SequencePreferenceHistory(
            comparisons=tuple(observations),
            prior_shot_observations=tuple(participating_obs),
        )

    def shot_started(self, event: LiveShotStartedEvent) -> None:
        if not self.ready:
            return
        assert self._actor is not None

        base_style_prior = event.style_prior or BrewStylePrior.open_adaptive()
        style_prior = apply_control_mode_override(base_style_prior, event.live_assist_pump_mode)
        dose_g = float(event.dose_g) if event.dose_g is not None else 18.0
        target_yield_hint_g = resolve_target_yield_hint_g(
            is_adaptive_profile=event.is_adaptive_profile,
            dose_g=dose_g,
            profile_target_yield_g=event.target_yield_g,
            style_prior=style_prior,
        )

        cpbo_dial_in_active = event.dial_in_active
        cpbo_locally_converged = False
        if self._cpbo_stage_lookup is not None:
            lookup_dial_in, lookup_converged = self._cpbo_stage_lookup(
                event.install_id,
                event.machine_id,
                event.bean_context_id,
            )
            cpbo_dial_in_active = cpbo_dial_in_active or lookup_dial_in
            cpbo_locally_converged = lookup_converged

        use_history = should_use_actor_preference_history(
            has_matching_bean_context=bool(event.bean_context_id),
            cpbo_dial_in_active=cpbo_dial_in_active,
            cpbo_locally_converged=cpbo_locally_converged,
            taste_learning_enabled=event.taste_learning_enabled,
        )
        if self._seq_encoder is not None:
            seq_history = (
                self._build_stage2_sequence_history(event.install_id, event.machine_id, event.bean_context_id)
                if (use_history and event.bean_context_id)
                else SequencePreferenceHistory.empty()
            )
            bean_context = self._actor.build_runtime_bean_context_sequence(
                self._seq_encoder,
                seq_history,
                dose_in_g=dose_g,
                target_yield_hint_g=target_yield_hint_g,
                roast_level_code=0.0,
                style_prior=style_prior,
            )
        else:
            assert self._h3 is not None
            history = (
                self._build_stage2_bean_history(event.install_id, event.machine_id, event.bean_context_id)
                if (use_history and event.bean_context_id)
                else BeanPreferenceHistory.empty()
            )
            bean_context = self._actor.build_runtime_bean_context(
                self._h3,
                history,
                dose_in_g=dose_g,
                target_yield_hint_g=target_yield_hint_g,
                roast_level_code=0.0,
                style_prior=style_prior,
            )

        init_p, init_q, init_mode = resolve_initial_live_targets(
            is_adaptive_profile=True,
            style_prior=style_prior,
            safety_config=self._actor.safety_config,
            base_pump_mode=PUMP_TARGET_MODE_PRESSURE,
            base_pressure_target_bar=0.0,
            base_flow_target_ml_s=0.0,
        )
        state = _ActiveShotPolicyState(
            shot_id=event.shot_id,
            install_id=event.install_id,
            machine_id=event.machine_id,
            bean_context_id=event.bean_context_id,
            style_prior=style_prior,
            bean_context=bean_context,
            hidden=self._actor.initial_hidden(),
            dose_g=dose_g,
            target_yield_hint_g=target_yield_hint_g,
            is_adaptive_profile=event.is_adaptive_profile,
            live_assist_enabled=event.live_assist_enabled,
            prev_pressure_target_bar=init_p,
            prev_flow_target_ml_s=init_q,
            prev_yield_stop_g=target_yield_hint_g,
            prev_pump_mode=init_mode,
        )
        with self._lock:
            if len(self._sessions) >= MAX_ACTIVE_LIVE_SESSIONS:
                oldest_key = next(iter(self._sessions))
                self._sessions.pop(oldest_key, None)
            self._sessions[event.shot_id] = state

    def shot_sample(self, event: LiveShotSampleEvent) -> None:
        if not self.ready:
            return
        assert self._actor is not None

        with self._lock:
            state = self._sessions.get(event.shot_id)
            if state is None:
                return
            if state.install_id != event.install_id or state.machine_id != event.machine_id:
                return

            # Mirror zero-trust cup-removal weight dip filter from on-board runtime.
            if event.weight_g + 1.0 < state.max_weight_g:
                return
            if event.weight_g > state.max_weight_g:
                state.max_weight_g = event.weight_g

            # Step only once brew valve opens (`valve_open: False -> True`).
            if not state.valve_latched:
                if not event.valve_open:
                    state.last_elapsed_ms = event.elapsed_ms
                    return
                state.valve_latched = True
                init_p, init_q, init_mode = resolve_initial_live_targets(
                    is_adaptive_profile=state.is_adaptive_profile,
                    style_prior=state.style_prior,
                    safety_config=self._actor.safety_config,
                    base_pump_mode=int(event.pump_target_mode),
                    base_pressure_target_bar=float(event.pressure_target_bar),
                    base_flow_target_ml_s=float(event.pump_flow_target_ml_s),
                )
                state.prev_pressure_target_bar = init_p
                state.prev_flow_target_ml_s = init_q
                state.prev_pump_mode = init_mode

            dt_s = max(0.05, min(1.0, (event.elapsed_ms - state.last_elapsed_ms) / 1000.0))
            if event.elapsed_ms <= state.last_elapsed_ms:
                dt_s = 0.25
            state.last_elapsed_ms = event.elapsed_ms

            if event.water_pumped_ml is not None:
                water_ml = max(0.0, float(event.water_pumped_ml))
                state.integrated_water_ml = water_ml
            else:
                state.integrated_water_ml += max(0.0, float(event.pump_flow_ml_s)) * dt_s
                water_ml = state.integrated_water_ml

            temp_c = (
                float(event.temperature_c)
                if 60.0 <= event.temperature_c <= 115.0
                else state.style_prior.default_temperature_c
            )
            obs = build_live_policy_obs(
                pressure_bar=max(0.0, float(event.pressure_bar)),
                pump_flow_ml_s=max(0.0, float(event.pump_flow_ml_s)),
                beverage_flow_g_s=max(0.0, float(event.beverage_flow_g_s)),
                weight_g=max(0.0, float(event.weight_g)),
                water_pumped_ml=water_ml,
                temperature_c=temp_c,
                elapsed_s=float(event.elapsed_ms) / 1000.0,
                prev_pressure_target_bar=state.prev_pressure_target_bar,
                prev_yield_stop_g=state.prev_yield_stop_g,
                target_yield_hint_g=state.target_yield_hint_g,
                bean_context=state.bean_context,
                prev_flow_target_ml_s=state.prev_flow_target_ml_s,
                prev_pump_mode=state.prev_pump_mode,
            )

            t0 = time.perf_counter_ns()
            cmd, next_h = self._actor.act_safe(
                obs,
                state.hidden,
                previous_pressure_bar=state.prev_pressure_target_bar,
                previous_flow_ml_s=state.prev_flow_target_ml_s,
                target_yield_hint_g=state.target_yield_hint_g,
                style_prior=state.style_prior,
                dt_s=dt_s,
            )
            elapsed_us = max(0, (time.perf_counter_ns() - t0) // 1000)
            self._last_inference_us = int(elapsed_us)

            if cmd.fallback_used:
                return

            state.hidden = next_h
            state.prev_pressure_target_bar = float(cmd.pressure_target_bar)
            state.prev_flow_target_ml_s = float(cmd.flow_target_ml_s)
            state.prev_yield_stop_g = float(cmd.yield_stop_g)
            state.prev_pump_mode = int(cmd.pump_target_mode)

            out_event = LiveControlCommandEvent(
                shot_id=event.shot_id,
                install_id=event.install_id,
                machine_id=event.machine_id,
                sequence=event.sequence,
                timestamp_ms=int(self._clock_ms()),
                pump_mode=int(cmd.pump_target_mode),
                pressure_target_bar=float(cmd.pressure_target_bar),
                flow_target_ml_s=float(cmd.flow_target_ml_s),
                yield_stop_g=float(cmd.yield_stop_g),
                full_envelope_mode=state.is_adaptive_profile,
                shadow_mode=not state.live_assist_enabled,
                lease_duration_ms=self._lease_duration_ms,
                actor_inference_us=int(elapsed_us),
            )

        self._publisher.publish_live_control_command(out_event)

    def shot_ended(self, event: LiveShotEndedEvent) -> None:
        with self._lock:
            self._sessions.pop(event.shot_id, None)
