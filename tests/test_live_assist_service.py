from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from espresso_rl.adapters.gaggimate_mqtt import GaggimateMQTTClient
from espresso_rl.adapters.neubay_model_loader import (
    BUNDLED_ACTOR_PATH,
    BUNDLED_H3_PATH,
    load_verified_neubay_models,
)
from espresso_rl.adapters.sqlite_repositories import SQLiteActorTasteHistoryRepository, SQLiteStore
from espresso_rl.application.live_assist import (
    STAGE2_TASTE_RUN_PREFIX,
    LiveAssistPolicyService,
    is_stage2_taste_run_id,
)
from espresso_rl.application.live_telemetry import LiveShotTelemetryService
from espresso_rl.config import Config
from espresso_rl.domain.cpbo import (
    ComparisonMode,
    ControllerMode,
    OptimizerControlAction,
    PreferenceLabel,
    derive_cpbo_controller_mode,
)
from espresso_rl.domain.events import PreferenceFeedbackEvent
from espresso_rl.domain.live_telemetry import (
    ActorTasteComparison,
    LiveControlCommandEvent,
    LiveShotEndedEvent,
    LiveShotSampleEvent,
    LiveShotStartedEvent,
)
from espresso_rl.domain.models import (
    FixedCadenceShotSequence,
    ShotRecord,
    ShotType,
)
from espresso_rl.domain.neubay_policy import (
    BrewStylePrior,
    PolicySafetyConfig,
    STYLE_MODE_ADAPTIVE,
    resolve_initial_live_targets,
    resolve_target_yield_hint_g,
    should_use_actor_preference_history,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE, PUMP_TARGET_MODE_SIMPLE
from espresso_rl.domain.taste_goal import TasteGoal


class _InMemoryShotRepo:
    def __init__(self, shots: list[ShotRecord] | None = None) -> None:
        self._shots: dict[str, ShotRecord] = {s.shot_id: s for s in (shots or [])}

    def add(self, shot: ShotRecord) -> None:
        self._shots[shot.shot_id] = shot

    def get(self, shot_id: str) -> ShotRecord | None:
        return self._shots.get(shot_id)

    def list_recent(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str | None = None,
        grinder_context_id: str | None = None,
        limit: int = 50,
    ) -> list[ShotRecord]:
        out = [
            s
            for s in self._shots.values()
            if s.install_id == install_id
            and s.machine_id == machine_id
            and (bean_context_id is None or s.bean_context_id == bean_context_id)
            and (grinder_context_id is None or s.grinder_context_id == grinder_context_id)
        ]
        out.sort(key=lambda s: s.timestamp)
        return out[-limit:]


class _InMemoryTasteHistoryRepo:
    def __init__(self) -> None:
        self._items: dict[str, ActorTasteComparison] = {}

    def record_comparison(self, comparison: ActorTasteComparison) -> None:
        self._items[comparison.comparison_id] = comparison

    def list_comparisons(
        self,
        install_id: str,
        machine_id: str,
        bean_context_id: str,
        *,
        limit: int = 16,
    ) -> list[ActorTasteComparison]:
        out = [
            c
            for c in self._items.values()
            if c.install_id == install_id
            and c.machine_id.lower() == machine_id.lower()
            and c.bean_context_id == bean_context_id
        ]
        out.sort(key=lambda c: (c.created_at, c.comparison_id))
        return out[-limit:]

    def count_comparisons(self, install_id: str, machine_id: str, bean_context_id: str) -> int:
        return len(self.list_comparisons(install_id, machine_id, bean_context_id, limit=1000))

    def clear_bean_history(self, install_id: str, machine_id: str, bean_context_id: str) -> int:
        keys = [
            k
            for k, c in self._items.items()
            if c.install_id == install_id
            and c.machine_id.lower() == machine_id.lower()
            and c.bean_context_id == bean_context_id
        ]
        for k in keys:
            del self._items[k]
        return len(keys)

    def clear_owner_history(self, install_id: str, machine_id: str) -> int:
        keys = [
            k
            for k, c in self._items.items()
            if c.install_id == install_id and c.machine_id.lower() == machine_id.lower()
        ]
        for k in keys:
            del self._items[k]
        return len(keys)


class _RecordingCommandPublisher:
    def __init__(self) -> None:
        self.commands: list[LiveControlCommandEvent] = []

    def publish_live_control_command(self, command: LiveControlCommandEvent) -> None:
        self.commands.append(command)


def _make_shot_record(
    shot_id: str,
    *,
    timestamp: int,
    bean_context_id: str = "bean-1",
    pressure: float = 9.0,
    flow: float = 1.5,
    yield_g: float = 36.0,
    steps: int = 100,
) -> ShotRecord:
    p = np.full(steps, pressure, dtype=np.float32)
    q = np.full(steps, flow, dtype=np.float32)
    w = np.linspace(0.0, yield_g, steps, dtype=np.float32)
    t = np.full(steps, 93.0, dtype=np.float32)
    mode = np.full(steps, PUMP_TARGET_MODE_PRESSURE, dtype=np.uint8)
    valve = np.ones(steps, dtype=np.uint8)
    seq = FixedCadenceShotSequence(
        sample_interval_ms=250,
        pressure_bar=p,
        pressure_target_bar=p,
        pump_flow_ml_s=q,
        pump_flow_target_ml_s=q,
        beverage_flow_g_s=q,
        weight_g=w,
        temperature_c=t,
        temperature_target_c=t,
        pump_target_mode=mode,
        valve_open=valve,
    )
    return ShotRecord(
        shot_id=shot_id,
        timestamp=timestamp,
        install_id="inst-1",
        machine_id="gaggimate:AABBCC112233",
        machine_adapter="gaggimate_mqtt",
        profile=np.zeros((5, 100), dtype=np.float32),
        microns_per_step=10.0,
        dose_in_g=18.0,
        target_yield_g=yield_g,
        beverage_out_g=yield_g,
        shot_time_s=steps * 0.25,
        bean_context_id=bean_context_id,
        grinder_context_id="grinder-1",
        profile_id="espressorl_adaptive",
        profile_label="[RL] Adaptive Espresso",
        shot_type=ShotType.ESPRESSO,
        fixed_cadence_sequence=seq,
    )


def test_domain_stage_gating_adaptive_yield_hint_and_mode_derivation() -> None:
    # Stage 1 (Dial-In active, not converged) -> always hold H_bean empty.
    assert not should_use_actor_preference_history(
        has_matching_bean_context=True,
        cpbo_dial_in_active=True,
        cpbo_locally_converged=False,
        taste_learning_enabled=True,
    )
    # Stage 2 (Dial-In converged or off) -> unlocks only with matching bean + opt-in toggle.
    assert should_use_actor_preference_history(
        has_matching_bean_context=True,
        cpbo_dial_in_active=True,
        cpbo_locally_converged=True,
        taste_learning_enabled=True,
    )
    assert should_use_actor_preference_history(
        has_matching_bean_context=True,
        cpbo_dial_in_active=False,
        cpbo_locally_converged=False,
        taste_learning_enabled=True,
    )
    assert not should_use_actor_preference_history(
        has_matching_bean_context=True,
        cpbo_dial_in_active=False,
        cpbo_locally_converged=False,
        taste_learning_enabled=False,
    )
    assert not should_use_actor_preference_history(
        has_matching_bean_context=False,
        cpbo_dial_in_active=False,
        cpbo_locally_converged=True,
        taste_learning_enabled=True,
    )

    # Adaptive profile ignores fallback volumetric target and uses neutral 2x dose.
    adaptive_prior = BrewStylePrior.open_adaptive()
    assert resolve_target_yield_hint_g(
        is_adaptive_profile=True,
        dose_g=18.0,
        profile_target_yield_g=52.0,
        style_prior=adaptive_prior,
    ) == pytest.approx(36.0)
    # Standard profile preserves explicit volumetric target hint.
    assert resolve_target_yield_hint_g(
        is_adaptive_profile=False,
        dose_g=18.0,
        profile_target_yield_g=54.0,
        style_prior=BrewStylePrior.soup(),
    ) == pytest.approx(54.0)

    # Outer-loop BO always stays 2D [grind, dose] (3D yield search removed).
    assert derive_cpbo_controller_mode(models_loaded=True, live_assist_enabled=True) == ControllerMode.NEUBAY_RL
    assert derive_cpbo_controller_mode(models_loaded=True, live_assist_enabled=False) == ControllerMode.NEUBAY_RL
    assert derive_cpbo_controller_mode(models_loaded=False, live_assist_enabled=True) == ControllerMode.NEUBAY_RL
    assert derive_cpbo_controller_mode(models_loaded=False, live_assist_enabled=False) == ControllerMode.NEUBAY_RL


def test_live_control_command_and_taste_comparison_validation() -> None:
    cmd = LiveControlCommandEvent(
        shot_id="shot-1",
        install_id="inst-1",
        machine_id="gaggimate:AABBCC112233",
        sequence=0,
        timestamp_ms=1_700_000_000_000,
        pump_mode=PUMP_TARGET_MODE_PRESSURE,
        pressure_target_bar=6.5,
        flow_target_ml_s=2.4,
        yield_stop_g=38.0,
        full_envelope_mode=True,
        shadow_mode=False,
        lease_duration_ms=750,
    )
    assert cmd.lease_duration_ms == 750

    with pytest.raises(ValueError):
        LiveControlCommandEvent(
            shot_id="shot-1",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            sequence=0,
            timestamp_ms=1_700_000_000_000,
            pump_mode=PUMP_TARGET_MODE_PRESSURE,
            pressure_target_bar=15.0,  # exceeds hardware bound
            flow_target_ml_s=2.4,
            yield_stop_g=38.0,
        )
    with pytest.raises(ValueError):
        LiveControlCommandEvent(
            shot_id="shot-1",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            sequence=0,
            timestamp_ms=1_700_000_000_000,
            pump_mode=PUMP_TARGET_MODE_FLOW,
            pressure_target_bar=6.5,
            flow_target_ml_s=2.4,
            yield_stop_g=38.0,
            lease_duration_ms=2000,  # exceeds 1000 ms deadman cap
        )
    with pytest.raises(ValueError):
        ActorTasteComparison(
            comparison_id="c1",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            bean_context_id="bean-1",
            winner_shot_id="shot-1",
            loser_shot_id="shot-1",
        )


def test_bundled_model_loader_and_corrupt_override_fallback(tmp_path: Path) -> None:
    loaded = load_verified_neubay_models()
    assert loaded is not None
    assert loaded.actor.dual_limit is True
    assert loaded.actor.history_encoder_type == "sequence_rbrl_a3"
    assert loaded.seq_encoder is not None
    assert loaded.h3 is None
    assert loaded.actor_bytes == BUNDLED_ACTOR_PATH.stat().st_size
    assert loaded.h3_bytes == BUNDLED_H3_PATH.stat().st_size

    bad_actor = tmp_path / "bad_actor.bin"
    bad_actor.write_bytes(b"NOT_A_VALID_ACT1_BINARY")
    fallback = load_verified_neubay_models(actor_override_path=bad_actor)
    assert fallback is not None
    assert fallback.actor_source.startswith("bundled:")
    assert fallback.seq_encoder is not None

    none_loaded = load_verified_neubay_models(
        actor_override_path=bad_actor,
        bundled_actor_path=tmp_path / "missing_actor.bin",
        bundled_h3_path=tmp_path / "missing_h3.bin",
    )
    assert none_loaded is None


def test_live_assist_policy_service_4hz_stage1_vs_stage2_and_clear() -> None:
    loaded = load_verified_neubay_models()
    assert loaded is not None

    shot_soup = _make_shot_record("shot-soup", timestamp=1_700_000_100, pressure=2.2, flow=3.2, yield_g=54.0, steps=60)
    shot_classic = _make_shot_record("shot-classic", timestamp=1_700_000_200, pressure=9.0, flow=1.3, yield_g=34.0, steps=110)
    shots = _InMemoryShotRepo([shot_soup, shot_classic])
    taste_repo = _InMemoryTasteHistoryRepo()
    publisher = _RecordingCommandPublisher()

    svc = LiveAssistPolicyService(
        actor=loaded.actor,
        h3=loaded.h3,
        seq_encoder=loaded.seq_encoder,
        shots=shots,
        taste_history=taste_repo,
        publisher=publisher,
        lease_duration_ms=750,
        clock_ms=lambda: 1_700_000_500_000,
    )
    assert svc.ready is True

    # Stage 1 comparison must be refused from Actor H_bean history.
    assert (
        svc.record_stage2_comparison(
            comparison_id="stage1-ignored",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            bean_context_id="bean-1",
            winner_shot_id="shot-soup",
            loser_shot_id="shot-classic",
            cpbo_dial_in_active=True,
            cpbo_locally_converged=False,
            created_at=1_700_000_250,
        )
        is False
    )
    assert svc.count_bean_taste_comparisons("inst-1", "gaggimate:AABBCC112233", "bean-1") == 0

    # Stage 2 preference request + recording works cleanly without touching CPBO.
    pref_req = svc.build_stage2_preference_request(shot_classic)
    assert pref_req is not None
    assert is_stage2_taste_run_id(pref_req.optimization_run_id)
    assert pref_req.optimization_run_id == f"{STAGE2_TASTE_RUN_PREFIX}bean-1"
    assert pref_req.anchor_shot_id == "shot-soup"

    recorded = svc.handle_stage2_preference(
        PreferenceFeedbackEvent(
            optimization_run_id=pref_req.optimization_run_id,
            new_shot_id="shot-classic",
            anchor_shot_id="shot-soup",
            label=PreferenceLabel.ANCHOR_BETTER,
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            timestamp=1_700_000_300,
            comparison_mode=ComparisonMode.BEST_INCUMBENT,
            taste_goal=TasteGoal.balanced(),
        )
    )
    assert recorded is True
    assert svc.count_bean_taste_comparisons("inst-1", "gaggimate:AABBCC112233", "bean-1") == 1

    def _run_short_shot(shot_id: str, *, dial_in_active: bool, taste_learning_enabled: bool, live_assist_enabled: bool) -> list[LiveControlCommandEvent]:
        publisher.commands.clear()
        t0 = 1_700_000_400_000
        svc.shot_started(
            LiveShotStartedEvent(
                shot_id=shot_id,
                install_id="inst-1",
                machine_id="gaggimate:AABBCC112233",
                timestamp_ms=t0,
                sample_interval_ms=250,
                weight_source="bluetooth_scale",
                flow_source="scale_derivative",
                bean_context_id="bean-1",
                profile_id="espressorl_adaptive",
                dose_g=18.0,
                target_yield_g=52.0,
                is_adaptive_profile=True,
                live_assist_enabled=live_assist_enabled,
                dial_in_active=dial_in_active,
                taste_learning_enabled=taste_learning_enabled,
            )
        )
        # Pre-valve sample must not emit a command.
        svc.shot_sample(
            LiveShotSampleEvent(
                shot_id=shot_id,
                install_id="inst-1",
                machine_id="gaggimate:AABBCC112233",
                timestamp_ms=t0 + 250,
                sequence=0,
                elapsed_ms=250,
                pressure_bar=0.0,
                pressure_target_bar=2.5,
                pump_flow_ml_s=0.0,
                pump_flow_target_ml_s=4.0,
                beverage_flow_g_s=0.0,
                weight_g=0.0,
                temperature_c=93.0,
                temperature_target_c=93.0,
                pump_target_mode=PUMP_TARGET_MODE_PRESSURE,
                valve_open=False,
            )
        )
        assert len(publisher.commands) == 0

        for seq_idx in range(1, 9):
            svc.shot_sample(
                LiveShotSampleEvent(
                    shot_id=shot_id,
                    install_id="inst-1",
                    machine_id="gaggimate:AABBCC112233",
                    timestamp_ms=t0 + seq_idx * 250,
                    sequence=seq_idx,
                    elapsed_ms=seq_idx * 250,
                    pressure_bar=2.5 + 0.5 * seq_idx,
                    pressure_target_bar=5.0,
                    pump_flow_ml_s=2.2,
                    pump_flow_target_ml_s=4.0,
                    beverage_flow_g_s=1.4,
                    weight_g=1.2 * seq_idx,
                    temperature_c=93.0,
                    temperature_target_c=93.0,
                    pump_target_mode=PUMP_TARGET_MODE_PRESSURE,
                    valve_open=True,
                    water_pumped_ml=2.5 * seq_idx,
                )
            )
        # Cup-removal dip must be ignored.
        before_dip = len(publisher.commands)
        svc.shot_sample(
            LiveShotSampleEvent(
                shot_id=shot_id,
                install_id="inst-1",
                machine_id="gaggimate:AABBCC112233",
                timestamp_ms=t0 + 9 * 250,
                sequence=9,
                elapsed_ms=9 * 250,
                pressure_bar=5.0,
                pressure_target_bar=5.0,
                pump_flow_ml_s=2.0,
                pump_flow_target_ml_s=4.0,
                beverage_flow_g_s=0.0,
                weight_g=0.0,  # > 1 g drop below max weight
                temperature_c=93.0,
                temperature_target_c=93.0,
                pump_target_mode=PUMP_TARGET_MODE_PRESSURE,
                valve_open=True,
            )
        )
        assert len(publisher.commands) == before_dip
        svc.shot_ended(
            LiveShotEndedEvent(
                shot_id=shot_id,
                install_id="inst-1",
                machine_id="gaggimate:AABBCC112233",
                timestamp_ms=t0 + 10 * 250,
                final_sequence=9,
                elapsed_ms=10 * 250,
                end_state="finished",
            )
        )
        return list(publisher.commands)

    # Stage 1 holds H_bean empty even though Stage 2 history exists in repo.
    stage1_cmds = _run_short_shot("live-s1", dial_in_active=True, taste_learning_enabled=True, live_assist_enabled=True)
    # Stage 2 with Learn Taste OFF also holds H_bean empty (bit-identical to Stage 1).
    no_learn_cmds = _run_short_shot("live-nolearn", dial_in_active=False, taste_learning_enabled=False, live_assist_enabled=False)
    # Stage 2 with Learn Taste ON activates H_bean personalization!
    stage2_cmds = _run_short_shot("live-s2", dial_in_active=False, taste_learning_enabled=True, live_assist_enabled=True)

    assert len(stage1_cmds) == 8
    assert stage1_cmds[0].shadow_mode is False
    assert stage1_cmds[0].full_envelope_mode is True
    assert no_learn_cmds[0].shadow_mode is True
    for c1, c_nl in zip(stage1_cmds, no_learn_cmds):
        assert c1.pressure_target_bar == pytest.approx(c_nl.pressure_target_bar, abs=1e-5)
        assert c1.yield_stop_g == pytest.approx(c_nl.yield_stop_g, abs=1e-5)

    # Personalized Stage 2 outputs diverge from cold Stage 1 outputs.
    max_diff = max(
        abs(c1.pressure_target_bar - c2.pressure_target_bar) + abs(c1.yield_stop_g - c2.yield_stop_g)
        for c1, c2 in zip(stage1_cmds, stage2_cmds)
    )
    assert max_diff > 1e-3

    # Clear taste history removes only this bean's Stage 2 pairs.
    assert svc.clear_bean_taste_history("inst-1", "gaggimate:AABBCC112233", "bean-1") == 1
    assert svc.count_bean_taste_comparisons("inst-1", "gaggimate:AABBCC112233", "bean-1") == 0


def test_sqlite_actor_taste_history_repository_roundtrip(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "test.db")
    repo = SQLiteActorTasteHistoryRepository(store)
    repo.record_comparison(
        ActorTasteComparison(
            comparison_id="c-1",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            bean_context_id="bean-a",
            winner_shot_id="s2",
            loser_shot_id="s1",
            confidence=1.0,
            created_at=100,
        )
    )
    repo.record_comparison(
        ActorTasteComparison(
            comparison_id="c-2",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            bean_context_id="bean-b",
            winner_shot_id="s4",
            loser_shot_id="s3",
            confidence=0.8,
            created_at=200,
        )
    )
    assert repo.count_comparisons("inst-1", "gaggimate:aabbcc112233", "bean-a") == 1
    listed = repo.list_comparisons("inst-1", "gaggimate:aabbcc112233", "bean-a")
    assert len(listed) == 1 and listed[0].winner_shot_id == "s2"
    assert repo.clear_bean_history("inst-1", "gaggimate:AABBCC112233", "bean-a") == 1
    assert repo.count_comparisons("inst-1", "gaggimate:AABBCC112233", "bean-a") == 0
    assert repo.count_comparisons("inst-1", "gaggimate:AABBCC112233", "bean-b") == 1


def test_gaggimate_mqtt_adapter_live_assist_translations_and_publish() -> None:
    cfg = Config(mqtt_host="localhost")
    noop = lambda _e: None
    client = GaggimateMQTTClient(
        config=cfg,
        on_shot=noop,
        on_correction=noop,
        on_decision=noop,
        on_apply=noop,
        on_machine_state=noop,
    )
    client._client = MagicMock()

    started = client.translate_live_shot_payload(
        {
            "event_type": "live_shot_started",
            "schema_version": 1,
            "shot_id": "shot-99",
            "machine_id": "gaggimate:AABBCC112233",
            "timestamp_ms": 1_700_000_000_000,
            "sample_interval_ms": 250,
            "weight_source": "bluetooth_scale",
            "flow_source": "scale_derivative",
            "bean_context_id": "bean-1",
            "profile_id": "espressorl_adaptive",
            "dose_g": 18.5,
            "target_yield_g": 37.0,
            "is_adaptive_profile": True,
            "style_min_pressure_bar": 0.5,
            "style_max_pressure_bar": 9.0,
            "style_max_flow_ml_s": 6.0,
            "style_primary_mode": 0,
            "live_assist_enabled": True,
            "dial_in_active": False,
            "taste_learning_enabled": True,
        },
        "AABBCC112233",
    )
    assert isinstance(started, LiveShotStartedEvent)
    assert started.is_adaptive_profile is True
    assert started.live_assist_enabled is True
    assert started.taste_learning_enabled is True
    assert started.style_prior is not None and started.style_prior.max_pressure_bar == pytest.approx(9.0)

    settings_ev = client.translate_optimizer_settings_payload(
        {
            "event_type": "optimizer_settings",
            "schema_version": 1,
            "machine_id": "gaggimate:AABBCC112233",
            "timestamp": 1_700_000_000,
            "live_assist_enabled": True,
            "taste_learning_enabled": True,
            "local_optimization_enabled": False,
        },
        "AABBCC112233",
    )
    assert settings_ev.live_assist_enabled is True
    assert settings_ev.taste_learning_enabled is True
    assert settings_ev.local_optimization_enabled is False

    ctrl_ev = client.translate_optimizer_control_payload(
        {
            "event_type": "optimizer_control",
            "schema_version": 1,
            "request_id": "req-clear-1",
            "optimization_run_id": "stage2_taste:bean-1",
            "action": "clear_taste_history",
            "bean_context_id": "bean-1",
            "machine_id": "gaggimate:AABBCC112233",
            "timestamp": 1_700_000_000,
            "source": "gaggimate_mqtt",
        },
        "AABBCC112233",
    )
    assert ctrl_ev.action == OptimizerControlAction.CLEAR_TASTE_HISTORY
    assert ctrl_ev.bean_context_id == "bean-1"

    cmd = LiveControlCommandEvent(
        shot_id="shot-99",
        install_id="local_install",
        machine_id="gaggimate:AABBCC112233",
        sequence=4,
        timestamp_ms=1_700_000_001_000,
        pump_mode=PUMP_TARGET_MODE_FLOW,
        pressure_target_bar=6.2,
        flow_target_ml_s=2.8,
        yield_stop_g=39.5,
        full_envelope_mode=True,
        shadow_mode=False,
        lease_duration_ms=750,
        actor_inference_us=420,
    )
    client.publish_live_control_command(cmd)
    client._client.publish.assert_called_once()
    topic, body = client._client.publish.call_args.args[:2]
    kwargs = client._client.publish.call_args.kwargs
    assert topic == "gaggimate/AABBCC112233/rl/live/command"
    assert kwargs["qos"] == 0 and kwargs["retain"] is False
    parsed = json.loads(body)
    assert parsed["event_type"] == "live_control_command"
    assert parsed["sequence"] == 4
    assert parsed["lease_duration_ms"] == 750


def test_resolve_initial_live_targets_and_phase0_no_slew_dip() -> None:
    safety = PolicySafetyConfig()

    # 1. Adaptive profile preserves neutral training initialization even if fallback target is 10 bar.
    adaptive = BrewStylePrior.open_adaptive()
    p, q, m = resolve_initial_live_targets(
        is_adaptive_profile=True,
        style_prior=adaptive,
        safety_config=safety,
        base_pump_mode=PUMP_TARGET_MODE_PRESSURE,
        base_pressure_target_bar=10.0,
        base_flow_target_ml_s=1.8,
    )
    assert p == pytest.approx(1.0)
    assert q == pytest.approx(4.8)
    assert m == PUMP_TARGET_MODE_PRESSURE

    # 2. Standard high-pressure Phase-0 profile (Sir Lancelot's Lever: 10 bar, unconstrained flow=0).
    lancelot = BrewStylePrior(
        style_id="sir_lancelot",
        min_pressure_bar=1.0,
        max_pressure_bar=10.5,
        min_flow_ml_s=0.4,
        max_flow_ml_s=6.5,
        default_brew_ratio=51.0 / 20.5,
        primary_pump_mode=STYLE_MODE_ADAPTIVE,
        default_temperature_c=82.0,
    )
    p, q, m = resolve_initial_live_targets(
        is_adaptive_profile=False,
        style_prior=lancelot,
        safety_config=safety,
        base_pump_mode=PUMP_TARGET_MODE_PRESSURE,
        base_pressure_target_bar=10.0,
        base_flow_target_ml_s=0.0,
    )
    assert p == pytest.approx(10.0)
    assert q == pytest.approx(3.9)
    assert m == PUMP_TARGET_MODE_PRESSURE

    # 3. Standard Flow-mode Phase-0 profile (SOUP: 6.0 mL/s, unconstrained pressure=0).
    # Single-mode Flow prior holds the inactive pressure ceiling open at p_hi (3.5 bar, never zeroed/pinched).
    soup = BrewStylePrior.soup()
    p, q, m = resolve_initial_live_targets(
        is_adaptive_profile=False,
        style_prior=soup,
        safety_config=safety,
        base_pump_mode=PUMP_TARGET_MODE_FLOW,
        base_pressure_target_bar=0.0,
        base_flow_target_ml_s=6.0,
    )
    assert p == pytest.approx(3.5)
    assert q == pytest.approx(6.0)
    assert m == PUMP_TARGET_MODE_FLOW

    # 4. SIMPLE pump phase, NaN/Inf, negative, and out-of-bounds clamping.
    p, q, m = resolve_initial_live_targets(
        is_adaptive_profile=False,
        style_prior=lancelot,
        safety_config=safety,
        base_pump_mode=PUMP_TARGET_MODE_SIMPLE,
        base_pressure_target_bar=float("nan"),
        base_flow_target_ml_s=-1.0,
    )
    assert p == pytest.approx(1.5)
    assert q == pytest.approx(3.9)
    assert m == PUMP_TARGET_MODE_PRESSURE

    # Out-of-bounds clamping on Flow-mode prior still locks Flow mode + open pressure ceiling p_hi (3.5 bar).
    p, q, m = resolve_initial_live_targets(
        is_adaptive_profile=False,
        style_prior=soup,
        safety_config=safety,
        base_pump_mode=PUMP_TARGET_MODE_PRESSURE,
        base_pressure_target_bar=99.0,
        base_flow_target_ml_s=0.1,
    )
    assert p == pytest.approx(3.5)
    assert q == pytest.approx(1.5)
    assert m == PUMP_TARGET_MODE_FLOW

    # Pressure-only prior holds the inactive flow ceiling open at q_hi (never zeroed).
    press_only = BrewStylePrior.classic_9bar()
    p, q, m = resolve_initial_live_targets(
        is_adaptive_profile=False,
        style_prior=press_only,
        safety_config=safety,
        base_pump_mode=PUMP_TARGET_MODE_FLOW,
        base_pressure_target_bar=9.0,
        base_flow_target_ml_s=1.0,
    )
    assert p == pytest.approx(9.0)
    assert q == pytest.approx(press_only.max_flow_ml_s)
    assert m == PUMP_TARGET_MODE_PRESSURE

    # 5. End-to-end LiveAssistPolicyService tick-0 check on bundled v6_deepsets actor:
    #    Standard 10 bar Phase-0 profile must NOT slew-dip down from 1.5 bar; Adaptive profile keeps neutral init.
    loaded = load_verified_neubay_models()
    assert loaded is not None
    publisher = _RecordingCommandPublisher()
    svc = LiveAssistPolicyService(
        actor=loaded.actor,
        h3=loaded.h3,
        seq_encoder=loaded.seq_encoder,
        shots=_InMemoryShotRepo(),
        taste_history=_InMemoryTasteHistoryRepo(),
        publisher=publisher,
        lease_duration_ms=750,
        clock_ms=lambda: 1_700_000_000_000,
    )

    svc.shot_started(
        LiveShotStartedEvent(
            shot_id="shot-lancelot",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            timestamp_ms=1_700_000_000_000,
            sample_interval_ms=250,
            weight_source="hardware_scale",
            flow_source="hardware_scale",
            dose_g=20.5,
            target_yield_g=51.0,
            profile_id="nkI24hnCTB",
            is_adaptive_profile=False,
            style_prior=lancelot,
            live_assist_enabled=True,
        )
    )
    # Closed-valve sample before shot starts must not latch or emit a command.
    svc.shot_sample(
        LiveShotSampleEvent(
            shot_id="shot-lancelot",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            timestamp_ms=1_700_000_000_050,
            sequence=0,
            elapsed_ms=50,
            pressure_bar=0.0,
            pressure_target_bar=0.0,
            pump_flow_ml_s=0.0,
            pump_flow_target_ml_s=0.0,
            beverage_flow_g_s=0.0,
            weight_g=0.0,
            temperature_c=84.3,
            temperature_target_c=82.0,
            pump_target_mode=PUMP_TARGET_MODE_SIMPLE,
            valve_open=False,
        )
    )
    assert len(publisher.commands) == 0

    # First valve-open tick with Phase-0 target = 10.0 bar -> actor stays right near ~9.8 bar (no dip!).
    svc.shot_sample(
        LiveShotSampleEvent(
            shot_id="shot-lancelot",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            timestamp_ms=1_700_000_000_276,
            sequence=1,
            elapsed_ms=276,
            pressure_bar=4.1,
            pressure_target_bar=10.0,
            pump_flow_ml_s=0.78,
            pump_flow_target_ml_s=0.0,
            beverage_flow_g_s=0.0,
            weight_g=0.0,
            temperature_c=84.3,
            temperature_target_c=82.0,
            pump_target_mode=PUMP_TARGET_MODE_PRESSURE,
            valve_open=True,
            water_pumped_ml=0.0,
        )
    )
    assert len(publisher.commands) == 1
    assert publisher.commands[0].pressure_target_bar >= 9.0
    assert publisher.commands[0].pressure_target_bar <= 10.5

    # Adaptive profile ignores 10.0 bar fallback and preserves neutral 1.0 bar starting slew anchor.
    svc.shot_started(
        LiveShotStartedEvent(
            shot_id="shot-adaptive",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            timestamp_ms=1_700_000_010_000,
            sample_interval_ms=250,
            weight_source="hardware_scale",
            flow_source="hardware_scale",
            dose_g=18.0,
            target_yield_g=36.0,
            profile_id="espressorl_adaptive",
            is_adaptive_profile=True,
            style_prior=adaptive,
            live_assist_enabled=True,
        )
    )
    svc.shot_sample(
        LiveShotSampleEvent(
            shot_id="shot-adaptive",
            install_id="inst-1",
            machine_id="gaggimate:AABBCC112233",
            timestamp_ms=1_700_000_010_250,
            sequence=0,
            elapsed_ms=250,
            pressure_bar=1.0,
            pressure_target_bar=10.0,
            pump_flow_ml_s=2.0,
            pump_flow_target_ml_s=0.0,
            beverage_flow_g_s=0.0,
            weight_g=0.0,
            temperature_c=93.0,
            temperature_target_c=93.0,
            pump_target_mode=PUMP_TARGET_MODE_PRESSURE,
            valve_open=True,
            water_pumped_ml=0.5,
        )
    )
    assert len(publisher.commands) == 2
    assert publisher.commands[1].pressure_target_bar <= 1.76

    # 6. Contextual 3-mode override: pressure_only holds flow ceiling open at q_hi; flow_only holds p_hi.
    for shot_id, mode_key, exp_pump_mode in (
        ("shot-forced-press", "pressure_only", PUMP_TARGET_MODE_PRESSURE),
        ("shot-forced-flow", "flow_only", PUMP_TARGET_MODE_FLOW),
    ):
        svc.shot_started(
            LiveShotStartedEvent(
                shot_id=shot_id,
                install_id="inst-1",
                machine_id="gaggimate:AABBCC112233",
                timestamp_ms=1_700_000_020_000,
                sample_interval_ms=250,
                weight_source="hardware_scale",
                flow_source="hardware_scale",
                dose_g=18.0,
                target_yield_g=36.0,
                profile_id="espressorl_adaptive",
                is_adaptive_profile=True,
                style_prior=adaptive,
                live_assist_enabled=True,
                live_assist_pump_mode=mode_key,
            )
        )
        before_count = len(publisher.commands)
        svc.shot_sample(
            LiveShotSampleEvent(
                shot_id=shot_id,
                install_id="inst-1",
                machine_id="gaggimate:AABBCC112233",
                timestamp_ms=1_700_000_020_250,
                sequence=1,
                elapsed_ms=250,
                pressure_bar=2.0,
                pressure_target_bar=9.0,
                pump_flow_ml_s=2.0,
                pump_flow_target_ml_s=2.0,
                beverage_flow_g_s=0.0,
                weight_g=0.0,
                temperature_c=93.0,
                temperature_target_c=93.0,
                pump_target_mode=PUMP_TARGET_MODE_PRESSURE,
                valve_open=True,
                water_pumped_ml=0.5,
            )
        )
        assert len(publisher.commands) == before_count + 1
        cmd = publisher.commands[-1]
        assert cmd.pump_mode == exp_pump_mode
        p_lo, p_hi = loaded.actor.safety_config.effective_pressure_corridor(adaptive)
        q_lo, q_hi = loaded.actor.safety_config.effective_flow_corridor(adaptive)
        if mode_key == "pressure_only":
            assert cmd.flow_target_ml_s == pytest.approx(q_hi)
            assert p_lo <= cmd.pressure_target_bar <= p_hi
        else:
            assert cmd.pressure_target_bar == pytest.approx(p_hi)
            assert q_lo <= cmd.flow_target_ml_s <= q_hi


def test_hexagonal_boundary_live_assist_has_zero_adapter_imports() -> None:
    root = Path(__file__).resolve().parent.parent / "src" / "espresso_rl"
    forbidden = ("espresso_rl.adapters", "paho", "sqlite3", "psycopg")
    for rel in (
        Path("domain/live_telemetry.py"),
        Path("domain/neubay_policy.py"),
        Path("application/live_assist.py"),
        Path("ports/live_telemetry.py"),
    ):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), f"{rel} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), f"{rel} imports forbidden {node.module}"
