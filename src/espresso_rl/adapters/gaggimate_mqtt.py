from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import asdict, dataclass
from collections.abc import Callable
from typing import Any

import paho.mqtt.client as mqtt

from espresso_rl.ports.delivery_receipts import DeliveryReceiptRepository
from espresso_rl.config import Config
from espresso_rl.domain.events import (
    LocalResetEvent,
    MachineStateEvent,
    OptimizerControlEvent,
    OptimizerSettingsEvent,
    PreferenceFeedbackEvent,
    RecommendationApplyEvent,
    RecommendationDecisionEvent,
    ShotCorrectionEvent,
    ShotProfileEvent,
    UploadQueueMaintenanceEvent,
)
from espresso_rl.domain.live_telemetry import (
    LiveControlCommandEvent,
    LiveShotEndedEvent,
    LiveShotEvent,
    LiveShotSampleEvent,
    LiveShotStartedEvent,
)
from espresso_rl.domain.neubay_policy import BrewStylePrior
from espresso_rl.domain.cpbo import PendingPreferenceRequest, RecipeDomain
from espresso_rl.domain.models import Recommendation
from espresso_rl.domain.models import new_id
from espresso_rl.domain.taste_goal import TasteGoal

logger = logging.getLogger(__name__)

SHOT_TOPIC = "gaggimate/+/shot/profile"
PREFERENCE_TOPIC = "gaggimate/+/rl/preference"
CORRECTION_TOPIC = "gaggimate/+/rl/shot/correction"
UPLOAD_REQUEUE_TOPIC = "gaggimate/+/rl/upload/requeue"
DECISION_TOPIC = "gaggimate/+/rl/recommendation/decision"
APPLY_TOPIC = "gaggimate/+/rl/recommendation/apply"
MACHINE_STATE_TOPIC = "gaggimate/+/machine/state"
OPTIMIZER_SETTINGS_TOPIC = "gaggimate/+/rl/settings"
OPTIMIZER_CONTROL_TOPIC = "gaggimate/+/rl/control"
LOCAL_RESET_TOPIC = "gaggimate/+/rl/local/reset"
LIVE_SHOT_TOPIC = "gaggimate/+/rl/shot/live"
LIVE_CONTROL_TOPIC_SUFFIX = "rl/live/command"
SHOT_ACK_EVENT_TYPE = "shot_delivery_ack"
SHOT_ACK_TOPIC_SUFFIX = "rl/shot/ack"


@dataclass(frozen=True)
class _ShotDeliveryContext:
    record_revision: int
    reprocess: bool


# Older Gaggimate firmware has an 8 KiB MQTT packet buffer. Leave room for
# MQTT framing/topic bytes, and keep the UI's recent-shot JSON below its 4 KiB cap.
STATUS_PAYLOAD_MAX_BYTES = 7_168
STATUS_RECENT_SHOTS_MAX_BYTES = 4_096
_MACHINE_TOPIC_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_SHOT_FINISH_SETTLE_SAMPLES = 2
_SHOT_FINISH_SETTLE_MAX_DELTA_G = 1.0
_PREFERENCE_FIELDS = frozenset(
    {
        "event_type",
        "schema_version",
        "optimization_run_id",
        "new_shot_id",
        "anchor_shot_id",
        "label",
        "comparison_mode",
        "install_id",
        "machine_id",
        "timestamp",
        "source",
        "taste_goal",
    }
)
_CORRECTION_REQUIRED_FIELDS = frozenset(
    {
        "event_type",
        "schema_version",
        "shot_id",
        "machine_id",
        "timestamp",
        "source",
        "correction_tags",
    }
)
_CORRECTION_FIELDS = _CORRECTION_REQUIRED_FIELDS | {
    "install_id",
    "exclude_from_local_optimization",
    "shot_type",
    "grind_followed",
    "dose_followed",
    "yield_followed",
    "relative_grind_steps_from_reference",
    "current_absolute_step",
    "dose_in_g",
    "target_yield_g",
    "beverage_out_g",
}
_OPTIMIZER_CONTROL_FIELDS = frozenset(
    {
        "event_type",
        "schema_version",
        "request_id",
        "optimization_run_id",
        "action",
        "install_id",
        "machine_id",
        "timestamp",
        "source",
        "bean_context_id",
    }
)


def _encode_status_payload(machine_id: str, status: dict[str, Any]) -> tuple[str, int, bool]:
    payload = dict(status)
    recent_value = payload.get("recent_shots")
    recent_shots = list(recent_value) if isinstance(recent_value, list) else []
    original_recent_count = len(recent_shots)
    payload["recent_shots"] = recent_shots
    payload.update(
        {
            "event_type": "espresso_rl_status",
            "schema_version": 1,
            "machine_id": machine_id,
        }
    )

    while recent_shots and _json_size(recent_shots) > STATUS_RECENT_SHOTS_MAX_BYTES:
        recent_shots.pop()
    try:
        encoded = _compact_json(payload)
        while recent_shots and len(encoded.encode("utf-8")) > STATUS_PAYLOAD_MAX_BYTES:
            recent_shots.pop()
            encoded = _compact_json(payload)
        if len(encoded.encode("utf-8")) <= STATUS_PAYLOAD_MAX_BYTES:
            return encoded, original_recent_count - len(recent_shots), False
    except (TypeError, ValueError):
        pass

    fallback = {
        "event_type": "espresso_rl_status",
        "schema_version": 1,
        "machine_id": str(machine_id)[:160],
        "addon_online": bool(status.get("addon_online", True)),
        "timestamp": status.get("timestamp") if _plain_integer(status.get("timestamp")) else None,
        "runtime_health_status": "attention",
        "runtime_health_summary": "Status details exceeded the MQTT transport budget",
        "recent_shots": [],
    }
    return _compact_json(fallback), original_recent_count, True


def _compact_json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _json_size(value: Any) -> int:
    try:
        return len(_compact_json(value).encode("utf-8"))
    except (TypeError, ValueError):
        return STATUS_RECENT_SHOTS_MAX_BYTES + 1


def _plain_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class GaggimateMQTTClient:
    """Gaggimate MQTT adapter. Machine-specific topics stay out of core."""

    def __init__(
        self,
        config: Config,
        on_shot: Callable[[ShotProfileEvent], object | None],
        on_correction: Callable[[ShotCorrectionEvent], None],
        on_upload_maintenance: Callable[[UploadQueueMaintenanceEvent], None],
        on_decision: Callable[[RecommendationDecisionEvent], None],
        on_apply: Callable[[RecommendationApplyEvent], None],
        on_machine_state: Callable[[MachineStateEvent], None],
        on_preference: Callable[[PreferenceFeedbackEvent], None] | None = None,
        on_optimizer_settings: Callable[[OptimizerSettingsEvent], None] | None = None,
        on_local_reset: Callable[[LocalResetEvent], None] | None = None,
        on_live_shot: Callable[[LiveShotEvent], None] | None = None,
        on_optimizer_control: Callable[[OptimizerControlEvent], None] | None = None,
        delivery_receipts: DeliveryReceiptRepository | None = None,
    ) -> None:
        self._delivery_receipts = delivery_receipts
        self._config = config
        self._on_shot = on_shot
        self._on_correction = on_correction
        self._on_upload_maintenance = on_upload_maintenance
        self._on_decision = on_decision
        self._on_apply = on_apply
        self._on_machine_state = on_machine_state
        self._on_preference = on_preference or (lambda event: None)
        self._on_optimizer_settings = on_optimizer_settings or (lambda event: None)
        self._on_local_reset = on_local_reset or (lambda event: None)
        self._on_live_shot = on_live_shot or (lambda event: None)
        self._on_optimizer_control = on_optimizer_control or (lambda event: None)
        self._status_omitted_recent_counts: dict[str, int] = {}
        self._client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id="espressorl-" + hashlib.sha256(config.install_id.encode()).hexdigest()[:24],
            clean_session=False,
        )
        if config.mqtt_user:
            self._client.username_pw_set(config.mqtt_user, config.mqtt_password)
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message

    def start(self) -> None:
        self._client.connect(self._config.mqtt_host, self._config.mqtt_port, keepalive=60)
        self._client.loop_start()

    def stop(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()

    def publish_recommendation(self, recommendation: Recommendation) -> None:
        machine_topic_id = _machine_topic_id(recommendation.machine_id)
        topic = f"gaggimate/{machine_topic_id}/rl/recommendation"
        payload = {
            "event_type": "recommendation",
            "schema_version": 1,
            "shot_id": recommendation.source_shot_id,
            "recommendation_id": recommendation.recommendation_id,
            "optimization_run_id": recommendation.optimization_run_id,
            "comparison_anchor_shot_id": recommendation.comparison_anchor_shot_id,
            "comparison_mode": recommendation.comparison_mode,
            "preference_feedback_required": recommendation.preference_feedback_required,
            "taste_goal": recommendation.taste_goal.to_dict(),
            "taste_goal_summary": recommendation.taste_goal.summary,
            "install_id": recommendation.install_id,
            "machine_id": recommendation.machine_id,
            "bean_context_id": recommendation.bean_context_id,
            "grinder_context_id": recommendation.grinder_context_id,
            "grind_delta_steps_from_current": recommendation.grind_delta_steps_from_current,
            "grind_delta_um_from_current": recommendation.grind_delta_um_from_current,
            "projected_relative_step_from_reference": recommendation.projected_relative_step_from_reference,
            "projected_relative_grind_um_from_reference": recommendation.projected_relative_grind_um_from_reference,
            "next_dose_g": recommendation.next_dose_g,
            "target_yield_g": recommendation.target_yield_g,
            "target_ratio": recommendation.target_ratio,
            "mode": recommendation.mode.value,
            "confidence": recommendation.confidence,
            "reason": recommendation.reason,
            "status": recommendation.status.value,
            "grinder_calibration_mode": recommendation.grinder_calibration_mode.value,
            "step_direction": recommendation.grinder_step_direction.value,
            "grinder_adjustment_mode": recommendation.grinder_adjustment_mode.value,
            "reference_label": recommendation.grinder_reference_label,
            "current_absolute_step": recommendation.current_absolute_step,
            "absolute_reference_step": recommendation.absolute_reference_step,
            "projected_absolute_step": recommendation.projected_absolute_step,
            "profile_id": recommendation.profile_id,
            "raw_profile_hash": recommendation.raw_profile_hash,
            "expires_at": recommendation.expires_at,
        }
        self._client.publish(topic, json.dumps(payload), qos=1, retain=True)
        logger.info("Published recommendation %s to %s", recommendation.recommendation_id, topic)

    def publish_live_control_command(self, command: LiveControlCommandEvent) -> None:
        machine_topic_id = _machine_topic_id(command.machine_id)
        topic = f"gaggimate/{machine_topic_id}/{LIVE_CONTROL_TOPIC_SUFFIX}"
        payload = {
            "event_type": "live_control_command",
            "schema_version": 1,
            "shot_id": command.shot_id,
            "machine_id": command.machine_id,
            "sequence": command.sequence,
            "timestamp_ms": command.timestamp_ms,
            "pump_mode": command.pump_mode,
            "pressure_target_bar": round(command.pressure_target_bar, 3),
            "flow_target_ml_s": round(command.flow_target_ml_s, 3),
            "yield_stop_g": round(command.yield_stop_g, 2),
            "full_envelope_mode": command.full_envelope_mode,
            "shadow_mode": command.shadow_mode,
            "lease_duration_ms": command.lease_duration_ms,
            "actor_inference_us": command.actor_inference_us,
        }
        self._client.publish(topic, json.dumps(payload, separators=(",", ":")), qos=0, retain=False)

    def clear_recommendation(self, machine_id: str) -> None:
        for machine_topic_id in _machine_topic_id_variants(machine_id):
            topic = f"gaggimate/{machine_topic_id}/rl/recommendation"
            self._client.publish(topic, "", qos=1, retain=True)
            logger.info("Cleared retained recommendation on %s", topic)

    def publish_status(self, machine_id: str, status: dict[str, Any]) -> None:
        machine_topic_id = _machine_topic_id(machine_id)
        topic = f"gaggimate/{machine_topic_id}/rl/status"
        encoded, omitted_recent_shots, used_fallback = _encode_status_payload(machine_id, status)
        self._client.publish(topic, encoded, qos=1, retain=True)
        previous_omitted = self._status_omitted_recent_counts.get(machine_id)
        self._status_omitted_recent_counts[machine_id] = omitted_recent_shots
        if omitted_recent_shots and omitted_recent_shots != previous_omitted:
            logger.warning(
                "Omitted %d older shot summaries to keep %s within %d bytes",
                omitted_recent_shots,
                topic,
                STATUS_PAYLOAD_MAX_BYTES,
            )
        if used_fallback:
            logger.error("Published minimal status because the full %s payload exceeded its transport budget", topic)
        logger.info("Published EspressoRL status to %s", topic)

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: object,
        flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        properties: mqtt.Properties | None,
    ) -> None:
        if reason_code == 0:
            client.subscribe(SHOT_TOPIC, qos=1)
            client.subscribe(PREFERENCE_TOPIC, qos=1)
            client.subscribe(CORRECTION_TOPIC, qos=1)
            client.subscribe(UPLOAD_REQUEUE_TOPIC, qos=1)
            client.subscribe(DECISION_TOPIC, qos=1)
            client.subscribe(APPLY_TOPIC, qos=1)
            client.subscribe(MACHINE_STATE_TOPIC, qos=1)
            client.subscribe(OPTIMIZER_SETTINGS_TOPIC, qos=1)
            client.subscribe(OPTIMIZER_CONTROL_TOPIC, qos=1)
            client.subscribe(LOCAL_RESET_TOPIC, qos=1)
            client.subscribe(LIVE_SHOT_TOPIC, qos=0)
            logger.info(
                "Subscribed to %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s",
                SHOT_TOPIC,
                PREFERENCE_TOPIC,
                CORRECTION_TOPIC,
                UPLOAD_REQUEUE_TOPIC,
                DECISION_TOPIC,
                APPLY_TOPIC,
                MACHINE_STATE_TOPIC,
                OPTIMIZER_SETTINGS_TOPIC,
                OPTIMIZER_CONTROL_TOPIC,
                LOCAL_RESET_TOPIC,
                LIVE_SHOT_TOPIC,
            )
        else:
            logger.error("MQTT connection refused: %s", reason_code)

    def _on_message(
        self,
        client: mqtt.Client,
        userdata: object,
        msg: mqtt.MQTTMessage,
    ) -> None:
        try:
            parts = msg.topic.split("/")
            mac = parts[1] if len(parts) > 1 else "unknown"
            payload_text = msg.payload.decode()
            if not payload_text.strip():
                logger.debug("Ignoring empty MQTT payload on %s", msg.topic)
                return
            if msg.topic.endswith("/rl/shot/live") and len(msg.payload) > 4096:
                raise ValueError("live-shot payload exceeds 4096 bytes")
            if len(msg.payload) > 262144:
                raise ValueError("MQTT payload exceeds intake budget")
            payload = json.loads(payload_text)
            if msg.topic.endswith("/shot/profile"):
                self._handle_shot_message(payload, mac)
            elif msg.topic.endswith("/rl/shot/live"):
                self._on_live_shot(self.translate_live_shot_payload(payload, mac))
            else:
                routes = {
                    "rl/preference": (self.translate_preference_payload, self._on_preference),
                    "rl/shot/correction": (self.translate_correction_payload, self._on_correction),
                    "rl/upload/requeue": (self.translate_upload_maintenance_payload, self._on_upload_maintenance),
                    "rl/recommendation/decision": (self.translate_decision_payload, self._on_decision),
                    "rl/recommendation/apply": (self.translate_apply_payload, self._on_apply),
                    "machine/state": (self.translate_machine_state_payload, self._on_machine_state),
                    "rl/settings": (self.translate_optimizer_settings_payload, self._on_optimizer_settings),
                    "rl/control": (self.translate_optimizer_control_payload, self._on_optimizer_control),
                    "rl/local/reset": (self.translate_local_reset_payload, self._on_local_reset),
                }
                suffix = "/".join(parts[2:])
                if suffix in routes and _MACHINE_TOPIC_ID.fullmatch(mac):
                    translate, handle = routes[suffix]
                    if suffix in {"machine/state", "rl/settings"}:
                        handle(translate(payload, mac))
                    else:
                        self._handle_lifecycle(msg.topic, payload_text, payload, mac, translate, handle)
        except Exception:
            logger.exception("Error handling message on %s", msg.topic)

    def _handle_lifecycle(self, topic, text, payload, mac, translate, handle):
        delivery_id = hashlib.sha256((topic + "\n" + text).encode()).hexdigest()
        outcome = self._delivery_receipts.get(delivery_id) if self._delivery_receipts else None
        if outcome is None:
            try:
                event = translate(payload, mac)
            except (ValueError, TypeError, KeyError):
                outcome = "permanent_rejection"
            else:
                if handle is None:
                    raise RuntimeError("delivery handler unavailable")
                # All application failures remain retryable, including model-fit
                # failures after feedback was committed. Do not journal success.
                handle(event)
                outcome = "accepted"
            if self._delivery_receipts is not None:
                self._delivery_receipts.record(delivery_id, outcome)
        self._client.publish(f"gaggimate/{mac}/rl/lifecycle/ack", json.dumps({
            "event_type": "lifecycle_ack", "schema_version": 1,
            "machine_id": f"gaggimate:{mac}", "delivery_id": delivery_id, "outcome": outcome,
        }), qos=1, retain=False)

    def _handle_shot_message(self, payload: Any, mac: str) -> None:
        shot_id = _acknowledgeable_shot_id(payload)
        delivery: _ShotDeliveryContext | None = None
        try:
            if not isinstance(payload, dict):
                raise ValueError("shot profile must be an object")
            delivery = _shot_delivery_context(payload)
            event = self.translate_shot_payload(payload, mac)
            shot_id = event.shot_id
        except (TypeError, ValueError):
            if shot_id is not None and delivery is not None:
                self._publish_shot_ack(
                    mac,
                    shot_id,
                    f"gaggimate:{mac}",
                    delivery,
                    outcome="permanent_rejection",
                    reason="invalid_shot",
                )
            logger.warning("Permanently rejected invalid shot delivery %s", shot_id or "without_id")
            return

        try:
            result = self._on_shot(event)
            outcome, reason = _shot_delivery_outcome(result)
            preference_request = _shot_delivery_preference_request(result, event)
        except ValueError:
            self._publish_shot_ack(
                mac,
                shot_id,
                event.machine_id,
                delivery,
                outcome="permanent_rejection",
                reason="invalid_shot",
            )
            logger.warning("Permanently rejected shot delivery %s", shot_id)
            return
        except Exception:
            self._publish_shot_ack(
                mac,
                shot_id,
                event.machine_id,
                delivery,
                outcome="transient_failure",
                reason="ingest_unavailable",
            )
            logger.exception("Transient failure while ingesting shot %s", shot_id)
            return

        self._publish_shot_ack(
            mac,
            shot_id,
            event.machine_id,
            delivery,
            outcome=outcome,
            reason=reason,
            preference_request=preference_request,
        )

    def _publish_shot_ack(
        self,
        mac: str,
        shot_id: str,
        machine_id: str,
        delivery: _ShotDeliveryContext,
        *,
        outcome: str,
        reason: str,
        preference_request: PendingPreferenceRequest | None = None,
    ) -> None:
        if not _MACHINE_TOPIC_ID.fullmatch(mac):
            logger.warning("Refusing to publish shot acknowledgement for invalid machine topic")
            return
        retryable = outcome == "transient_failure"
        payload = {
            "event_type": SHOT_ACK_EVENT_TYPE,
            "schema_version": 3,
            "shot_id": shot_id,
            "machine_id": machine_id,
            "record_revision": delivery.record_revision,
            "outcome": outcome,
            "retryable": retryable,
            "reason": reason,
            "timestamp": int(self._config.now()),
        }
        if preference_request is not None:
            payload["preference_request"] = {
                "install_id": preference_request.install_id,
                "optimization_run_id": preference_request.optimization_run_id,
                "new_shot_id": preference_request.new_shot_id,
                "anchor_shot_id": preference_request.anchor_shot_id,
                "comparison_mode": preference_request.comparison_mode.value,
                "taste_goal": preference_request.taste_goal.to_dict(),
                "recommendation_id": preference_request.recommendation_id,
            }
            if preference_request.anchor is not None:
                payload["preference_request"]["anchor"] = asdict(preference_request.anchor)
        topic = f"gaggimate/{mac}/{SHOT_ACK_TOPIC_SUFFIX}"
        self._client.publish(topic, json.dumps(payload), qos=1, retain=False)
        logger.info("Acknowledged shot %s outcome=%s on %s", shot_id, outcome, topic)

    def translate_shot_payload(self, payload: dict[str, Any], mac: str) -> ShotProfileEvent:
        install_id = str(payload.get("install_id") or self._config.install_id)
        topic_machine_id = f"gaggimate:{mac}"
        machine_id = str(payload.get("machine_id") or topic_machine_id)
        if not _same_gaggimate_machine_id(topic_machine_id, machine_id):
            raise ValueError("shot profile machine_id does not match topic")
        payload = dict(payload)
        payload.pop("delivery", None)
        shot_time_s = payload.get("shot_time_s")
        time_ms, trimmed_to_shot_time = _trim_profile_payload_to_shot_time(
            payload,
            payload.get("time_ms") or payload.get("time") or [],
            shot_time_s,
        )
        weight = payload.get("weight") or payload.get("weight_g") or []
        n = len(time_ms)
        pressure = _channel(payload, "pressure", n)
        target_pressure = _channel(payload, "target_pressure", n)
        beverage_flow = _channel(payload, "flow", n)
        pump_flow = _channel(payload, "pump_flow", n)
        target_flow = _channel(payload, "target_flow", n)
        temperature = _optional_channel(payload, "temperature", n)
        target_temperature = _optional_channel(payload, "target_temperature", n)
        pump_target_mode = _optional_int_channel(payload, "pump_target_mode", n)
        valve_open = _optional_bool_channel(payload, "valve_open", n)
        weight = _channel({"weight": weight}, "weight", n)
        payload_target_yield_g = _positive_control_float(
            payload.get("target_yield_g"),
            "target_yield_g",
        )
        target_yield_observed = payload_target_yield_g is not None
        target_yield_g = payload_target_yield_g or self._config.initial_target_yield_g
        payload_dose_in_g = _positive_control_float(payload.get("dose_in_g"), "dose_in_g")
        payload_dose_target_g = _positive_control_float(payload.get("dose_target_g"), "dose_target_g")
        declared_dose_observed = _optional_bool(payload.get("dose_observed"))
        dose_observed = payload_dose_in_g is not None and declared_dose_observed is not False
        dose_target_confirmed = _optional_bool(payload.get("dose_target_confirmed")) is True
        dose_in_g = payload_dose_in_g or payload_dose_target_g or self._config.initial_dose_g
        relative_grind_steps = _relative_grind_steps_from_payload(
            payload,
            self._config.initial_relative_grind_steps_from_reference,
        )
        inferred_grind_observed = (
            _optional_float(payload.get("relative_grind_steps_from_reference")) is not None
            or (
                _optional_float(payload.get("current_absolute_step")) is not None
                and _optional_float(payload.get("absolute_reference_step")) is not None
            )
        )
        declared_grind_observed = _optional_bool(payload.get("grind_observed"))
        grind_observed = inferred_grind_observed and declared_grind_observed is not False
        beverage_out_g = payload.get("beverage_out_g")
        if (beverage_out_g is None or trimmed_to_shot_time) and weight:
            beverage_out_g = float(weight[-1])
        beverage_out_g = _positive_optional_float(beverage_out_g)
        if time_ms and (shot_time_s is None or trimmed_to_shot_time):
            shot_time_s = float(time_ms[-1]) / 1000.0
        raw_microns = payload.get("microns_per_step")
        if raw_microns is None or (isinstance(raw_microns, str) and not raw_microns.strip()):
            microns_per_step = float(self._config.microns_per_step)
        else:
            parsed_microns = _positive_control_float(raw_microns, "microns_per_step")
            if parsed_microns is None:
                raise ValueError("microns_per_step must be finite and positive when present")
            microns_per_step = parsed_microns
        return ShotProfileEvent(
            shot_id=str(payload.get("shot_id") or payload.get("id") or new_id("shot")),
            install_id=install_id,
            machine_id=machine_id,
            machine_adapter="gaggimate",
            timestamp=int(payload.get("timestamp", self._config.now())),
            time_ms=list(time_ms),
            pressure=pressure,
            target_pressure=target_pressure,
            pump_flow=pump_flow,
            target_flow=target_flow,
            beverage_flow=beverage_flow,
            temperature=temperature,
            target_temperature=target_temperature,
            pump_target_mode=pump_target_mode,
            valve_open=valve_open,
            weight=weight,
            microns_per_step=microns_per_step,
            relative_grind_steps_from_reference=relative_grind_steps,
            grind_observed=grind_observed,
            dose_in_g=dose_in_g,
            dose_observed=dose_observed,
            dose_target_g=payload_dose_target_g or payload_dose_in_g,
            dose_target_confirmed=dose_target_confirmed,
            target_yield_g=target_yield_g,
            target_yield_observed=target_yield_observed,
            beverage_out_g=beverage_out_g,
            beverage_out_observation=_optional_string(payload.get("beverage_out_observation")),
            predicted_final_beverage_out_g=_positive_optional_float(
                payload.get("predicted_final_beverage_out_g")
            ),
            predictive_stop_applied=_optional_bool(payload.get("predictive_stop_applied")) is True,
            predictive_stop_delay_ms=_nonnegative_control_float(
                payload.get("predictive_stop_delay_ms"), "predictive_stop_delay_ms"
            ),
            predictive_stop_rate_g_per_s=_nonnegative_control_float(
                payload.get("predictive_stop_rate_g_per_s"), "predictive_stop_rate_g_per_s"
            ),
            predictive_stop_lead_g=_nonnegative_control_float(
                payload.get("predictive_stop_lead_g"), "predictive_stop_lead_g"
            ),
            shot_time_s=_optional_float(shot_time_s),
            bean_context_id=payload.get("bean_context_id", self._config.bean_context_id),
            bean_context_name=_optional_string(payload.get("bean_context_name")),
            grinder_context_id=payload.get("grinder_context_id", self._config.grinder_context_id),
            taste_goal=TasteGoal.from_dict(payload.get("taste_goal")),
            grinder_calibration_mode=payload.get("grinder_calibration_mode", "relative_calibrated"),
            grinder_step_direction=payload.get("step_direction", "higher_is_finer"),
            grinder_adjustment_mode=payload.get("grinder_adjustment_mode", "stepped"),
            grinder_reference_label=payload.get("reference_label", "reference"),
            current_absolute_step=_optional_float(payload.get("current_absolute_step")),
            absolute_reference_step=_optional_float(payload.get("absolute_reference_step")),
            recommendation_id=payload.get("recommendation_id"),
            shot_type=payload.get("shot_type", "espresso"),
            utility=bool(payload.get("utility", False)),
            exclude_from_local_optimization=bool(payload.get("exclude_from_local_optimization", False)),
            local_optimization_enabled=bool(payload.get("local_optimization_enabled", True)),
            community_upload_enabled=_optional_bool(payload.get("community_upload_enabled")),
            optimization_weight=_optional_float(payload.get("optimization_weight")),
            weight_source=_optional_string(payload.get("weight_source")),
            flow_source=_optional_string(payload.get("flow_source")),
            flow_units=_optional_string(payload.get("flow_units")),
            pump_flow_source=_optional_string(payload.get("pump_flow_source")),
            pump_flow_units=_optional_string(payload.get("pump_flow_units")),
            pump_flow_calibration_required=bool(payload.get("pump_flow_calibration_required", False)),
            profile_id=_optional_string(payload.get("profile_id")),
            profile_label=_optional_string(payload.get("profile_label")),
            raw_profile_hash=_optional_string(payload.get("raw_profile_hash")),
            profile_type=_optional_string(payload.get("profile_type")),
            profile_phase_count=_optional_int(payload.get("profile_phase_count")),
            final_phase_index=_optional_int(payload.get("final_phase_index")),
            final_phase_name=_optional_string(payload.get("final_phase_name")),
            final_phase_type=_optional_string(payload.get("final_phase_type")),
            final_phase_elapsed_s=_optional_float(payload.get("final_phase_elapsed_s")),
            final_pump_target=_optional_string(payload.get("final_pump_target")),
            final_target_pressure=_optional_float(payload.get("final_target_pressure")),
            final_target_flow=_optional_float(payload.get("final_target_flow")),
            final_valve_open=_optional_bool(payload.get("final_valve_open")),
            profile_temperature_c=_optional_float(payload.get("profile_temperature_c")),
            final_phase_temperature_c=_optional_float(payload.get("final_phase_temperature_c")),
            shot_end_state=_optional_string(payload.get("shot_end_state")),
        )

    def translate_live_shot_payload(self, payload: Any, mac: str) -> LiveShotEvent:
        if not isinstance(payload, dict):
            raise ValueError("live-shot payload must be an object")
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported live-shot schema_version")
        topic_machine_id = f"gaggimate:{mac}"
        machine_id = _required_field(payload, "machine_id")
        if not isinstance(machine_id, str):
            raise ValueError("live-shot machine_id must be a string")
        if not _same_gaggimate_machine_id(topic_machine_id, machine_id):
            raise ValueError("live-shot machine_id does not match topic")
        common = {
            "shot_id": _required_field(payload, "shot_id"),
            "install_id": self._config.install_id,
            "machine_id": machine_id,
            "timestamp_ms": _required_field(payload, "timestamp_ms"),
            "schema_version": 1,
        }
        event_type = payload.get("event_type")
        if event_type == "live_shot_started":
            style_prior = _optional_style_prior(payload)
            return LiveShotStartedEvent(
                **common,
                sample_interval_ms=_required_field(payload, "sample_interval_ms"),
                weight_source=_required_field(payload, "weight_source"),
                flow_source=_required_field(payload, "flow_source"),
                bean_context_id=_optional_string(payload.get("bean_context_id")),
                profile_id=_optional_string(payload.get("profile_id")),
                dose_g=_optional_float(payload.get("dose_g")),
                target_yield_g=_optional_float(payload.get("target_yield_g")),
                is_adaptive_profile=_optional_bool(payload.get("is_adaptive_profile")) or False,
                style_prior=style_prior,
                live_assist_enabled=_optional_bool(payload.get("live_assist_enabled")) or False,
                dial_in_active=_optional_bool(payload.get("dial_in_active")) or False,
                taste_learning_enabled=_optional_bool(payload.get("taste_learning_enabled")) or False,
            )
        if event_type == "live_shot_sample":
            sample = _required_field(payload, "sample")
            if not isinstance(sample, dict):
                raise ValueError("live-shot sample must be an object")
            return LiveShotSampleEvent(
                **common,
                sequence=_required_field(payload, "sequence"),
                elapsed_ms=_required_field(payload, "elapsed_ms"),
                pressure_bar=_required_field(sample, "pressure_bar"),
                pressure_target_bar=_required_field(sample, "pressure_target_bar"),
                pump_flow_ml_s=_required_field(sample, "pump_flow_ml_s"),
                pump_flow_target_ml_s=_required_field(sample, "pump_flow_target_ml_s"),
                beverage_flow_g_s=_required_field(sample, "beverage_flow_g_s"),
                weight_g=_required_field(sample, "weight_g"),
                temperature_c=_required_field(sample, "temperature_c"),
                temperature_target_c=_required_field(sample, "temperature_target_c"),
                pump_target_mode=_required_field(sample, "pump_target_mode"),
                valve_open=_required_field(sample, "valve_open"),
                water_pumped_ml=_optional_float(sample.get("water_pumped_ml")),
            )
        if event_type == "live_shot_ended":
            return LiveShotEndedEvent(
                **common,
                final_sequence=_required_field(payload, "final_sequence"),
                elapsed_ms=_required_field(payload, "elapsed_ms"),
                end_state=_required_field(payload, "end_state"),
            )
        raise ValueError("unsupported live-shot event_type")

    def translate_preference_payload(
        self,
        payload: dict[str, Any],
        mac: str,
    ) -> PreferenceFeedbackEvent:
        _require_exact_object_fields(payload, _PREFERENCE_FIELDS, "preference feedback")
        if payload.get("event_type") != "preference_feedback":
            raise ValueError("preference feedback event_type is invalid")
        schema_version = _strict_non_negative_int(payload.get("schema_version"), "schema_version")
        if schema_version != 1:
            raise ValueError("preference feedback schema_version is unsupported")
        topic_machine_id = f"gaggimate:{mac}"
        machine_id = _required_bounded_string(payload.get("machine_id"), "machine_id", maximum=160)
        if not _same_gaggimate_machine_id(topic_machine_id, machine_id):
            raise ValueError("preference feedback machine_id does not match topic")
        return PreferenceFeedbackEvent(
            optimization_run_id=_required_bounded_string(
                payload.get("optimization_run_id"),
                "optimization_run_id",
                maximum=256,
            ),
            new_shot_id=_required_bounded_string(payload.get("new_shot_id"), "new_shot_id", maximum=256),
            anchor_shot_id=_required_bounded_string(
                payload.get("anchor_shot_id"),
                "anchor_shot_id",
                maximum=256,
            ),
            label=None if payload.get("label") == "abstain" else _required_bounded_string(payload.get("label"), "label", maximum=32),
            abstained=payload.get("label") == "abstain",
            comparison_mode=_required_bounded_string(
                payload.get("comparison_mode"),
                "comparison_mode",
                maximum=32,
            ),
            install_id=_required_bounded_string(payload.get("install_id"), "install_id", maximum=160),
            machine_id=machine_id,
            timestamp=_strict_non_negative_int(payload.get("timestamp"), "timestamp"),
            source=_required_bounded_string(payload.get("source"), "source", maximum=80),
            taste_goal=TasteGoal.from_dict(payload.get("taste_goal")),
            schema_version=schema_version,
        )

    def translate_correction_payload(self, payload: dict[str, Any], mac: str) -> ShotCorrectionEvent:
        if not isinstance(payload, dict):
            raise ValueError("shot correction must be an object")
        unknown = set(payload) - _CORRECTION_FIELDS
        missing = _CORRECTION_REQUIRED_FIELDS - set(payload)
        if unknown or missing:
            raise ValueError("shot correction fields are invalid")
        if payload.get("event_type") != "shot_correction":
            raise ValueError("shot correction event_type is invalid")
        schema_version = _strict_non_negative_int(payload.get("schema_version"), "schema_version")
        if schema_version != 1:
            raise ValueError("shot correction schema_version is unsupported")
        topic_machine_id = f"gaggimate:{mac}"
        machine_id = _required_bounded_string(payload.get("machine_id"), "machine_id", maximum=160)
        if not _same_gaggimate_machine_id(topic_machine_id, machine_id):
            raise ValueError("shot correction machine_id does not match topic")
        return ShotCorrectionEvent(
            shot_id=_required_bounded_string(payload.get("shot_id"), "shot_id", maximum=256),
            install_id=_required_bounded_string(
                payload.get("install_id", self._config.install_id),
                "install_id",
                maximum=160,
            ),
            machine_id=machine_id,
            timestamp=_strict_non_negative_int(payload.get("timestamp"), "timestamp"),
            exclude_from_local_optimization=_optional_bool(payload.get("exclude_from_local_optimization")),
            shot_type=payload.get("shot_type"),
            grind_followed=_optional_bool(payload.get("grind_followed")),
            dose_followed=_optional_bool(payload.get("dose_followed")),
            yield_followed=_optional_bool(payload.get("yield_followed")),
            relative_grind_steps_from_reference=_optional_float(
                payload.get("relative_grind_steps_from_reference")
            ),
            current_absolute_step=_optional_float(payload.get("current_absolute_step")),
            dose_in_g=_optional_float(payload.get("dose_in_g")),
            target_yield_g=_optional_float(payload.get("target_yield_g")),
            beverage_out_g=_optional_float(payload.get("beverage_out_g")),
            correction_tags=list(payload.get("correction_tags", [])),
            source=_required_bounded_string(payload.get("source"), "source", maximum=80),
            schema_version=schema_version,
        )

    def translate_upload_maintenance_payload(
        self,
        payload: dict[str, Any],
        mac: str,
    ) -> UploadQueueMaintenanceEvent:
        return UploadQueueMaintenanceEvent(
            install_id=str(payload.get("install_id") or self._config.install_id),
            machine_id=str(payload.get("machine_id") or f"gaggimate:{mac}"),
            timestamp=int(payload.get("timestamp", self._config.now())),
            action=payload.get("action", "requeue_valid_rejected"),
            limit=int(payload.get("limit", 25)),
            bean_context_id=payload.get("bean_context_id", self._config.bean_context_id),
            grinder_context_id=payload.get("grinder_context_id", self._config.grinder_context_id),
            taste_goal=TasteGoal.from_dict(payload.get("taste_goal")),
            local_record_id=_optional_string(payload.get("local_record_id")),
            source=payload.get("source", "gaggimate_mqtt"),
        )

    def translate_decision_payload(self, payload: dict[str, Any], mac: str) -> RecommendationDecisionEvent:
        return RecommendationDecisionEvent(
            recommendation_id=str(payload.get("recommendation_id") or ""),
            decision=payload.get("decision", "unknown"),
            timestamp=int(payload.get("timestamp", self._config.now())),
            install_id=payload.get("install_id", self._config.install_id),
            machine_id=payload.get("machine_id", f"gaggimate:{mac}"),
            edited_fields=dict(payload.get("edited_fields", {})),
            source=payload.get("source", "gaggimate_mqtt"),
        )

    def translate_apply_payload(self, payload: dict[str, Any], mac: str) -> RecommendationApplyEvent:
        return RecommendationApplyEvent(
            recommendation_id=str(payload.get("recommendation_id") or ""),
            status=payload.get("status", "unknown"),
            timestamp=int(payload.get("timestamp", self._config.now())),
            install_id=payload.get("install_id", self._config.install_id),
            machine_id=payload.get("machine_id", f"gaggimate:{mac}"),
            applied_fields=dict(payload.get("applied_fields") or {}),
            manual_fields=list(payload.get("manual_fields") or []),
            failed_fields=dict(payload.get("failed_fields") or {}),
            message=payload.get("message"),
            source=payload.get("source", "gaggimate_mqtt"),
        )

    def translate_machine_state_payload(self, payload: dict[str, Any], mac: str) -> MachineStateEvent:
        return MachineStateEvent(
            install_id=str(payload.get("install_id") or self._config.install_id),
            machine_id=str(payload.get("machine_id") or f"gaggimate:{mac}"),
            machine_adapter="gaggimate",
            timestamp=int(payload.get("timestamp", self._config.now())),
            state=payload.get("state", "unknown"),
            bean_context_id=payload.get("bean_context_id", self._config.bean_context_id),
            bean_context_name=_optional_string(payload.get("bean_context_name")),
            grinder_context_id=payload.get("grinder_context_id", self._config.grinder_context_id),
            taste_goal=TasteGoal.from_dict(payload.get("taste_goal")),
            grinder_calibration_mode=payload.get("grinder_calibration_mode", "relative_calibrated"),
            grinder_step_direction=payload.get("step_direction", "higher_is_finer"),
            grinder_adjustment_mode=payload.get("grinder_adjustment_mode", "stepped"),
            grinder_reference_label=payload.get("reference_label", "reference"),
            relative_grind_steps_from_reference=_relative_grind_steps_from_payload(
                payload,
                None,
            ),
            microns_per_step=_optional_float(payload.get("microns_per_step")),
            current_absolute_step=_optional_float(payload.get("current_absolute_step")),
            absolute_reference_step=_optional_float(payload.get("absolute_reference_step")),
            dose_in_g=_optional_float(payload.get("dose_in_g")),
            target_yield_g=_optional_float(payload.get("target_yield_g")),
            profile_id=_optional_string(payload.get("profile_id")),
            profile_label=_optional_string(payload.get("profile_label")),
            raw_profile_hash=_optional_string(payload.get("raw_profile_hash")),
            community_upload_enabled=_optional_bool(payload.get("community_upload_enabled")),
            source=payload.get("source", "gaggimate_mqtt"),
        )

    def translate_optimizer_settings_payload(self, payload: dict[str, Any], mac: str) -> OptimizerSettingsEvent:
        recipe_domain = payload.get("recipe_domain")
        return OptimizerSettingsEvent(
            install_id=str(payload.get("install_id") or self._config.install_id),
            machine_id=str(payload.get("machine_id") or f"gaggimate:{mac}"),
            timestamp=int(payload.get("timestamp") or self._config.now()),
            schema_version=int(payload.get("schema_version", 1)),
            optimizer_mode=str(payload.get("optimizer_mode") or payload.get("mode") or self._config.optimizer_mode),
            cpbo_profile_name=str(payload.get("cpbo_profile_name") or self._config.cpbo.profile_name),
            cpbo_comparison_mode=str(
                payload.get("cpbo_comparison_mode") or self._config.cpbo.comparison_mode.value
            ),
            bean_context_id=_optional_string(payload.get("bean_context_id")),
            grinder_context_id=_optional_string(payload.get("grinder_context_id")),
            profile_id=_optional_string(payload.get("profile_id")),
            profile_label=_optional_string(payload.get("profile_label")),
            taste_goal=TasteGoal.from_dict(payload.get("taste_goal")),
            recipe_domain=(RecipeDomain.from_dict(recipe_domain) if recipe_domain is not None else None),
            live_assist_enabled=_optional_bool(payload.get("live_assist_enabled")),
            taste_learning_enabled=_optional_bool(payload.get("taste_learning_enabled")),
            local_optimization_enabled=_optional_bool(payload.get("local_optimization_enabled")),
            source=payload.get("source", "gaggimate_mqtt"),
        )

    def translate_optimizer_control_payload(
        self,
        payload: dict[str, Any],
        mac: str,
    ) -> OptimizerControlEvent:
        unknown = set(payload) - _OPTIMIZER_CONTROL_FIELDS
        required = {
            "event_type",
            "schema_version",
            "request_id",
            "optimization_run_id",
            "action",
            "machine_id",
            "timestamp",
            "source",
        }
        missing = required - set(payload)
        if unknown or missing:
            raise ValueError(
                "optimizer control fields are invalid "
                f"(missing={sorted(missing)}, unknown={sorted(unknown)})"
            )
        if payload["event_type"] != "optimizer_control":
            raise ValueError("optimizer control event_type is invalid")
        topic_machine_id = f"gaggimate:{mac}"
        machine_id = str(payload.get("machine_id") or topic_machine_id)
        if not _same_gaggimate_machine_id(topic_machine_id, machine_id):
            raise ValueError("optimizer control machine_id does not match topic")
        return OptimizerControlEvent(
            request_id=str(payload["request_id"]),
            optimization_run_id=str(payload["optimization_run_id"]),
            action=str(payload["action"]),
            install_id=str(payload.get("install_id") or self._config.install_id),
            machine_id=machine_id,
            timestamp=int(payload["timestamp"]),
            bean_context_id=_optional_string(payload.get("bean_context_id")),
            schema_version=int(payload["schema_version"]),
            source=str(payload["source"]),
        )

    def translate_local_reset_payload(self, payload: dict[str, Any], mac: str) -> LocalResetEvent:
        return LocalResetEvent(
            install_id=str(payload.get("install_id") or self._config.install_id),
            machine_id=str(payload.get("machine_id") or f"gaggimate:{mac}"),
            timestamp=int(payload.get("timestamp") or self._config.now()),
            scope=str(payload.get("scope") or payload.get("reset_scope") or "all"),
            dry_run=bool(payload.get("dry_run", False)),
            source=payload.get("source", "gaggimate_mqtt"),
        )


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("optional numeric fields cannot be boolean")
    return float(value)


def _optional_style_prior(payload: dict[str, Any]) -> BrewStylePrior | None:
    raw_prior = payload.get("style_prior")
    if isinstance(raw_prior, dict):
        return BrewStylePrior.from_dict(raw_prior)
    max_p = _optional_float(payload.get("style_max_pressure_bar"))
    min_p = _optional_float(payload.get("style_min_pressure_bar"))
    max_q = _optional_float(payload.get("style_max_flow_ml_s"))
    if max_p is None and min_p is None and max_q is None:
        return None
    default = BrewStylePrior.open_adaptive()
    mode_raw = payload.get("style_primary_mode")
    if isinstance(mode_raw, bool):
        raise ValueError("style_primary_mode cannot be boolean")
    primary_mode = int(mode_raw) if mode_raw is not None else default.primary_pump_mode
    min_q = _optional_float(payload.get("style_min_flow_ml_s"))
    ratio = _optional_float(payload.get("style_default_brew_ratio"))
    temp_c = _optional_float(payload.get("style_default_temperature_c"))
    return BrewStylePrior(
        style_id=_optional_string(payload.get("profile_id")) or "machine_profile",
        min_pressure_bar=min_p if min_p is not None else default.min_pressure_bar,
        max_pressure_bar=max_p if max_p is not None else default.max_pressure_bar,
        min_flow_ml_s=min_q if min_q is not None else default.min_flow_ml_s,
        max_flow_ml_s=max_q if max_q is not None else default.max_flow_ml_s,
        default_brew_ratio=ratio if ratio is not None else default.default_brew_ratio,
        primary_pump_mode=primary_mode,
        default_temperature_c=temp_c if temp_c is not None else default.default_temperature_c,
    )


def _trim_profile_payload_to_shot_time(
    payload: dict[str, Any],
    time_values: Any,
    shot_time_s: Any,
) -> tuple[list[Any], bool]:
    time_ms = list(time_values or [])
    shot_time = _optional_float(shot_time_s)
    trimmed = False
    if shot_time is None or shot_time <= 0 or len(time_ms) < 2:
        return _trim_profile_payload_to_inactive_control_tail(payload, time_ms, trimmed)

    cutoff_ms = shot_time * 1000.0
    if float(time_ms[-1]) > cutoff_ms:
        keep_count = sum(1 for value in time_ms if float(value) <= cutoff_ms)
        keep_count = max(2, min(keep_count, len(time_ms)))
        if keep_count < len(time_ms):
            time_ms = _trim_profile_payload_samples(payload, time_ms, keep_count)
            trimmed = True

    return _trim_profile_payload_to_inactive_control_tail(payload, time_ms, trimmed)


def _trim_profile_payload_to_inactive_control_tail(
    payload: dict[str, Any],
    time_ms: list[Any],
    already_trimmed: bool,
) -> tuple[list[Any], bool]:
    keep_count = _inactive_control_tail_keep_count(payload, len(time_ms))
    if keep_count is None or keep_count >= len(time_ms):
        return time_ms, already_trimmed
    return _trim_profile_payload_samples(payload, time_ms, keep_count), True


def _trim_profile_payload_samples(payload: dict[str, Any], time_ms: list[Any], keep_count: int) -> list[Any]:
    for key in (
        "time_ms",
        "time",
        "pressure",
        "target_pressure",
        "flow",
        "pump_flow",
        "target_flow",
        "temperature",
        "target_temperature",
        "pump_target_mode",
        "valve_open",
        "weight",
        "weight_g",
    ):
        values = payload.get(key)
        if isinstance(values, (list, tuple)) and len(values) == len(time_ms):
            payload[key] = list(values)[:keep_count]
    return time_ms[:keep_count]


def _inactive_control_tail_keep_count(payload: dict[str, Any], n: int) -> int | None:
    if n < 3:
        return None
    target_pressure = payload.get("target_pressure")
    target_flow = payload.get("target_flow")
    if not isinstance(target_pressure, (list, tuple)) or not isinstance(target_flow, (list, tuple)):
        return None
    if len(target_pressure) != n or len(target_flow) != n:
        return None

    pump_target_mode = payload.get("pump_target_mode")
    valve_open = payload.get("valve_open")
    mode_available = isinstance(pump_target_mode, (list, tuple)) and len(pump_target_mode) == n
    valve_available = isinstance(valve_open, (list, tuple)) and len(valve_open) == n
    if not mode_available and not valve_available:
        return None

    saw_active_target = False
    for index in range(n):
        target_active = _profile_target_active(target_pressure[index]) or _profile_target_active(target_flow[index])
        if target_active:
            saw_active_target = True
            continue
        if not saw_active_target:
            continue
        mode_inactive = True
        if mode_available:
            mode_inactive = _optional_int(pump_target_mode[index]) == 0
        valve_inactive = True
        if valve_available:
            valve_inactive = _optional_bool(valve_open[index]) is False
        if mode_inactive and valve_inactive:
            return _settled_inactive_tail_keep_count(payload, index, n)
    return None


def _settled_inactive_tail_keep_count(payload: dict[str, Any], index: int, n: int) -> int:
    keep = max(2, index)
    weights = payload.get("weight")
    if not isinstance(weights, (list, tuple)) or len(weights) != n:
        weights = payload.get("weight_g")
    if not isinstance(weights, (list, tuple)) or len(weights) != n or index <= 0:
        return keep

    previous_weight = _optional_float(weights[index - 1])
    if previous_weight is None:
        return keep

    settled_keep = keep
    settle_end = min(n, index + _SHOT_FINISH_SETTLE_SAMPLES)
    for cursor in range(index, settle_end):
        current_weight = _optional_float(weights[cursor])
        if current_weight is None:
            break
        if not math.isfinite(previous_weight) or not math.isfinite(current_weight):
            break
        if abs(current_weight - previous_weight) > _SHOT_FINISH_SETTLE_MAX_DELTA_G:
            break
        settled_keep = cursor + 1
        previous_weight = current_weight
    return max(keep, settled_keep)


def _profile_target_active(value: Any) -> bool:
    parsed = _optional_float(value)
    return parsed is not None and abs(parsed) > 1e-6


def _relative_grind_steps_from_payload(payload: dict[str, Any], fallback: float | None) -> float | None:
    current_absolute_step = _optional_float(payload.get("current_absolute_step"))
    absolute_reference_step = _optional_float(payload.get("absolute_reference_step"))
    if current_absolute_step is not None and absolute_reference_step is not None:
        return current_absolute_step - absolute_reference_step
    return _optional_float(payload.get("relative_grind_steps_from_reference", fallback))


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("optional integer fields cannot be boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    raise ValueError("optional integer field is invalid")


def _optional_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    raise ValueError("optional boolean field is invalid")


def _optional_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value or None


def _required_bounded_string(value: Any, field_name: str, *, maximum: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    normalized = value.strip()
    if not normalized or len(normalized) > maximum:
        raise ValueError(f"{field_name} is invalid")
    return normalized


def _strict_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _require_exact_object_fields(
    value: Any,
    expected: frozenset[str],
    label: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    actual = set(value)
    unknown = sorted(str(key) for key in actual - expected)
    missing = sorted(expected - actual)
    if unknown or missing:
        details = []
        if unknown:
            details.append(f"unsupported fields: {', '.join(unknown[:5])}")
        if missing:
            details.append(f"missing fields: {', '.join(missing[:5])}")
        raise ValueError(f"{label} fields are invalid ({'; '.join(details)})")
    return value


def _same_gaggimate_machine_id(left: str, right: str) -> bool:
    return _machine_topic_id(left).casefold() == _machine_topic_id(right).casefold()


def _acknowledgeable_shot_id(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    value = payload.get("shot_id") or payload.get("id")
    if not isinstance(value, str):
        return None
    value = value.strip()
    return value if 0 < len(value) <= 256 else None


def _shot_delivery_context(payload: dict[str, Any]) -> _ShotDeliveryContext:
    delivery = _require_exact_object_fields(
        payload.get("delivery"),
        frozenset({"record_revision", "reprocess"}),
        "shot delivery",
    )
    revision = delivery["record_revision"]
    reprocess = delivery["reprocess"]
    if (
        isinstance(revision, bool)
        or not isinstance(revision, int)
        or not 1 <= revision <= 0xFFFFFFFF
        or not isinstance(reprocess, bool)
    ):
        raise ValueError("shot delivery context is invalid")
    return _ShotDeliveryContext(
        record_revision=revision,
        reprocess=reprocess,
    )


def _shot_delivery_outcome(result: object | None) -> tuple[str, str]:
    if result is None:
        return "accepted", "stored"
    if getattr(result, "replayed", False) is True:
        return "already_processed", "already_processed"
    if getattr(result, "shot", object()) is None:
        dropped_reason = str(getattr(result, "dropped_reason", "") or "")
        reason = (
            "local_optimization_disabled"
            if dropped_reason == "local_optimization_disabled"
            else "not_optimizable"
        )
        return "permanent_rejection", reason
    return "accepted", "stored"


def _shot_delivery_preference_request(
    result: object | None,
    event: ShotProfileEvent,
) -> PendingPreferenceRequest | None:
    request = getattr(result, "preference_request", None)
    if request is None:
        return None
    if not isinstance(request, PendingPreferenceRequest):
        raise TypeError("shot result preference_request is not canonical")
    if (
        request.new_shot_id != event.shot_id
        or request.install_id != event.install_id
        or not _same_gaggimate_machine_id(request.machine_id, event.machine_id)
    ):
        raise RuntimeError("shot result preference_request owner does not match delivery")
    return request


def _machine_topic_id(machine_id: str) -> str:
    return machine_id.removeprefix("gaggimate:")


def _machine_topic_id_variants(machine_id: str) -> tuple[str, ...]:
    topic_id = _machine_topic_id(machine_id)
    variants: list[str] = []
    for candidate in (topic_id, topic_id.upper(), topic_id.lower()):
        if candidate and candidate not in variants:
            variants.append(candidate)
    return tuple(variants)


def _positive_optional_float(value: Any) -> float | None:
    parsed = _optional_float(value)
    if parsed is None or parsed <= 0:
        return None
    return parsed


def _required_field(payload: dict[str, Any], field_name: str) -> Any:
    if field_name not in payload or payload[field_name] is None:
        raise ValueError(f"{field_name} is required")
    return payload[field_name]


def _nonnegative_control_float(value: Any, field_name: str) -> float | None:
    parsed = _optional_float(value)
    if parsed is None:
        return None
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{field_name} must be finite and nonnegative when present")
    return parsed


def _positive_control_float(value: Any, field_name: str) -> float | None:
    parsed = _optional_float(value)
    if parsed is None:
        return None
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{field_name} must be finite and positive when present")
    return parsed


def _channel(payload: dict[str, Any], key: str, n: int) -> list[float]:
    values = payload.get(key)
    if values is None:
        return [0.0] * n
    result = list(values)
    if len(result) != n:
        return [0.0] * n
    return result


def _optional_channel(payload: dict[str, Any], key: str, n: int) -> list[float] | None:
    values = payload.get(key)
    if values is None:
        return None
    result = list(values)
    if len(result) != n:
        return None
    return result


def _optional_int_channel(payload: dict[str, Any], key: str, n: int) -> list[int] | None:
    values = payload.get(key)
    if values is None:
        return None
    result = list(values)
    if len(result) != n:
        return None
    return [_optional_int(value) or 0 for value in result]


def _optional_bool_channel(payload: dict[str, Any], key: str, n: int) -> list[bool] | None:
    values = payload.get(key)
    if values is None:
        return None
    result = list(values)
    if len(result) != n:
        return None
    parsed = [_optional_bool(value) for value in result]
    if any(value is None for value in parsed):
        return None
    return [bool(value) for value in parsed]
