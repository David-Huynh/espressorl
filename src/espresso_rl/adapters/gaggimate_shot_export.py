from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.domain.hydraulic_world_model import (
    WORLD_MODEL_DOSE_MAX_G,
    WORLD_MODEL_DOSE_MIN_G,
    WORLD_MODEL_SCALE_MIN_ACTIVE_WEIGHT_G,
    WORLD_MODEL_WATER_PUMPED_MAX_ML,
    WORLD_MODEL_YIELD_MAX_G,
    WORLD_MODEL_YIELD_MIN_G,
    DoseSource,
    HydraulicTrainingEpisode,
    HydraulicWorldModelEvalMetrics,
    WeightSource,
)
from espresso_rl.domain.models import (
    FIXED_CADENCE_MAX_STEPS,
    FIXED_CADENCE_SAMPLE_INTERVAL_MS,
    PROFILE_DTYPE,
    FixedCadenceShotSequence,
)
from espresso_rl.domain.profile import (
    FLOW_RANGE,
    PRESSURE_RANGE,
    PUMP_TARGET_MODE_FLOW,
    PUMP_TARGET_MODE_PRESSURE,
    PUMP_TARGET_MODE_SIMPLE,
    TEMPERATURE_RANGE,
)
from espresso_rl.ports.hydraulic_replay import HydraulicReplayShotSource

logger = logging.getLogger(__name__)

# GaggiMate shot_log_format.h SYSTEM_INFO_* bitmask constants.
_GM_SYSINFO_CURRENTLY_VOLUMETRIC = 0x0002
_GM_SYSINFO_BT_SCALE_CONNECTED = 0x0004
_GM_SYSINFO_EXTENDED_RECORDING = 0x0010
_GM_SYSINFO_PROCESS_IS_BREW = 0x0020
_GM_SYSINFO_ACTIVE_SCALE_CONNECTED = 0x0100

_MIN_SHOT_DURATION_MS = 2_000.0
_MIN_RAW_SAMPLES = 8
_CUP_REMOVED_DROP_G = 1.5


def _safe_float(value: Any, default: float | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            parsed = float(text)
            return parsed if math.isfinite(parsed) else default
        except ValueError:
            return default
    return default


def _parse_system_info(raw_info: Any) -> tuple[bool, bool, bool]:
    """Extract (valve_open, scale_connected, extended_recording) from GaggiMate systemInfo."""
    if isinstance(raw_info, Mapping):
        raw_bits = int(_safe_float(raw_info.get("raw"), 0.0) or 0)
        extended = bool(
            raw_info.get("extendedRecording", bool(raw_bits & _GM_SYSINFO_EXTENDED_RECORDING))
        )
        process_is_brew = bool(
            raw_info.get("processIsBrew", bool(raw_bits & _GM_SYSINFO_PROCESS_IS_BREW) or True)
        )
        scale_connected = bool(
            raw_info.get("activeScaleConnected", bool(raw_bits & _GM_SYSINFO_ACTIVE_SCALE_CONNECTED))
            or raw_info.get(
                "bluetoothScaleConnected", bool(raw_bits & _GM_SYSINFO_BT_SCALE_CONNECTED)
            )
            or raw_info.get(
                "currentlyVolumetric", bool(raw_bits & _GM_SYSINFO_CURRENTLY_VOLUMETRIC)
            )
        )
        valve_open = process_is_brew and not extended
        return valve_open, scale_connected, extended

    if isinstance(raw_info, (int, float)) and not isinstance(raw_info, bool):
        bits = int(raw_info)
        extended = bool(bits & _GM_SYSINFO_EXTENDED_RECORDING)
        process_is_brew = bool(bits & _GM_SYSINFO_PROCESS_IS_BREW) or bits == 0
        scale_connected = bool(
            bits
            & (
                _GM_SYSINFO_ACTIVE_SCALE_CONNECTED
                | _GM_SYSINFO_BT_SCALE_CONNECTED
                | _GM_SYSINFO_CURRENTLY_VOLUMETRIC
            )
        )
        return (process_is_brew and not extended), scale_connected, extended

    return True, False, False


def _infer_pump_mode(tp: float, tf: float, cp: float, fl: float) -> int:
    if tp <= 1e-4 and tf <= 1e-4:
        return PUMP_TARGET_MODE_SIMPLE
    if tp > 1e-4 and tf <= 1e-4:
        return PUMP_TARGET_MODE_PRESSURE
    if tf > 1e-4 and tp <= 1e-4:
        return PUMP_TARGET_MODE_FLOW
    # Both pressure and flow targets present (typical GaggiMate profile with limiters):
    # treat as flow-controlled while pressure is well below tp and flow tracks tf.
    if cp < tp * 0.85 and fl >= min(tf * 0.75, max(tf - 0.5, 0.2)):
        return PUMP_TARGET_MODE_FLOW
    return PUMP_TARGET_MODE_PRESSURE


def _sample_previous(
    source_time_ms: np.ndarray,
    values: np.ndarray,
    target_time_ms: np.ndarray,
) -> np.ndarray:
    indexes = np.searchsorted(source_time_ms, target_time_ms, side="right") - 1
    indexes = np.clip(indexes, 0, len(values) - 1)
    return values[indexes]


def _normalize_exit_state(payload: Mapping[str, Any]) -> str:
    label = str(payload.get("finalExitReasonLabel") or "").strip().lower()
    if label in {"aborted", "manual", "stopped"}:
        return "manual_stop"
    if label:
        return label.replace(" ", "_")
    return "incomplete" if bool(payload.get("incomplete", False)) else "finished"


def parse_gaggimate_export_payload(
    payload: Mapping[str, Any],
    *,
    trust_weight: float = 0.25,
    source_adapter: str = "gaggimate_export_v8",
    context_group_key: str = "",
) -> HydraulicTrainingEpisode:
    """Zero-trust translation of a GaggiMate v8 shot export JSON into a canonical episode.

    Strictly separates measured scale weight/flow (`v`, `vf`) from firmware puck-flow
    estimates (`pf`) and completely ignores taste ratings/tags.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("GaggiMate shot export must be a JSON object")

    raw_samples = payload.get("samples")
    if not isinstance(raw_samples, list) or len(raw_samples) < _MIN_RAW_SAMPLES:
        raise ValueError(f"GaggiMate export requires at least {_MIN_RAW_SAMPLES} samples")

    t_list: list[float] = []
    cp_list: list[float] = []
    tp_list: list[float] = []
    fl_list: list[float] = []
    tf_list: list[float] = []
    pf_list: list[float] = []
    vf_list: list[float] = []
    v_list: list[float] = []
    wp_list: list[float] = []
    ct_list: list[float] = []
    tt_list: list[float] = []
    valve_list: list[int] = []
    mode_list: list[int] = []
    scale_conn_list: list[int] = []
    has_any_pf = False
    has_any_wp = False

    prev_t: float | None = None
    for idx, sample in enumerate(raw_samples):
        if not isinstance(sample, Mapping):
            raise ValueError(f"sample[{idx}] must be an object")
        t_val = _safe_float(sample.get("t"))
        if t_val is None or t_val < 0.0:
            raise ValueError(f"sample[{idx}] has invalid timestamp")
        if prev_t is not None and t_val <= prev_t:
            raise ValueError(f"sample[{idx}] timestamp is not strictly increasing")
        prev_t = t_val

        cp = _safe_float(sample.get("cp"))
        tp = _safe_float(sample.get("tp"), 0.0)
        fl = _safe_float(sample.get("fl"), 0.0)
        tf = _safe_float(sample.get("tf"), 0.0)
        pf = _safe_float(sample.get("pf"), 0.0)
        vf = _safe_float(sample.get("vf"), 0.0)
        v = _safe_float(sample.get("v"), 0.0)
        wp = _safe_float(sample.get("wp"), 0.0)
        ct = _safe_float(sample.get("ct"), 93.0)
        tt = _safe_float(sample.get("tt"), ct if ct is not None else 93.0)

        if cp is None or tp is None or fl is None or tf is None or ct is None or tt is None:
            raise ValueError(f"sample[{idx}] has non-finite core telemetry")
        if pf is None or vf is None or v is None or wp is None:
            raise ValueError(f"sample[{idx}] has non-finite auxiliary telemetry")

        # Validate core sensor physical bounds (reject corrupted captures rather than clipping garbage).
        if not (PRESSURE_RANGE[0] - 0.2 <= cp <= PRESSURE_RANGE[1]):
            raise ValueError(f"sample[{idx}] cp out of range: {cp}")
        if not (PRESSURE_RANGE[0] <= tp <= PRESSURE_RANGE[1]):
            raise ValueError(f"sample[{idx}] tp out of range: {tp}")
        if not (FLOW_RANGE[0] - 0.2 <= fl <= FLOW_RANGE[1]):
            raise ValueError(f"sample[{idx}] fl out of range: {fl}")
        if not (FLOW_RANGE[0] <= tf <= FLOW_RANGE[1]):
            raise ValueError(f"sample[{idx}] tf out of range: {tf}")
        if not (TEMPERATURE_RANGE[0] <= ct <= TEMPERATURE_RANGE[1]):
            raise ValueError(f"sample[{idx}] ct out of range: {ct}")
        if not (TEMPERATURE_RANGE[0] <= tt <= TEMPERATURE_RANGE[1]):
            raise ValueError(f"sample[{idx}] tt out of range: {tt}")
        if wp < -0.1 or wp > WORLD_MODEL_WATER_PUMPED_MAX_ML:
            raise ValueError(f"sample[{idx}] wp out of range: {wp}")

        valve_open, scale_conn, _extended = _parse_system_info(sample.get("systemInfo"))
        if pf > 1e-4:
            has_any_pf = True
        if wp > 1e-4:
            has_any_wp = True

        t_list.append(t_val)
        cp_list.append(max(0.0, cp))
        tp_list.append(max(0.0, tp))
        fl_list.append(max(0.0, fl))
        tf_list.append(max(0.0, tf))
        pf_list.append(min(max(0.0, pf), FLOW_RANGE[1]))
        vf_list.append(min(max(0.0, vf), FLOW_RANGE[1]))
        v_list.append(max(-1.0, v))
        wp_list.append(max(0.0, wp))
        ct_list.append(ct)
        tt_list.append(tt)
        valve_list.append(1 if valve_open else 0)
        mode_list.append(_infer_pump_mode(tp, tf, cp, fl))
        scale_conn_list.append(1 if scale_conn else 0)

    time_ms = np.asarray(t_list, dtype=np.float64)
    duration_ms = float(time_ms[-1] - time_ms[0])
    if duration_ms < _MIN_SHOT_DURATION_MS:
        raise ValueError(f"shot duration too short ({duration_ms:.0f} ms)")

    last_step = int(math.floor(duration_ms / FIXED_CADENCE_SAMPLE_INTERVAL_MS))
    if last_step + 1 > FIXED_CADENCE_MAX_STEPS:
        last_step = FIXED_CADENCE_MAX_STEPS - 1
    if last_step < 1:
        raise ValueError("shot has too few fixed-cadence steps")

    fixed_t = time_ms[0] + np.arange(last_step + 1, dtype=np.float64) * FIXED_CADENCE_SAMPLE_INTERVAL_MS
    dt_s = FIXED_CADENCE_SAMPLE_INTERVAL_MS / 1000.0

    def _interp(values: list[float]) -> np.ndarray:
        return np.interp(fixed_t, time_ms, np.asarray(values, dtype=np.float64)).astype(PROFILE_DTYPE)

    pressure_bar = _interp(cp_list)
    pressure_target_bar = _interp(tp_list)
    pump_flow_ml_s = _interp(fl_list)
    pump_flow_target_ml_s = _interp(tf_list)
    temperature_c = _interp(ct_list)
    temperature_target_c = _interp(tt_list)
    est_puck_flow = _interp(pf_list) if has_any_pf else None

    if has_any_wp:
        water_pumped_ml = np.maximum.accumulate(_interp(wp_list)).astype(PROFILE_DTYPE)
    else:
        water_pumped_ml = np.cumsum(pump_flow_ml_s * np.float32(dt_s), dtype=np.float64).astype(PROFILE_DTYPE)

    valve_open_arr = _sample_previous(time_ms, np.asarray(valve_list, dtype=np.uint8), fixed_t)
    pump_mode_arr = _sample_previous(time_ms, np.asarray(mode_list, dtype=np.uint8), fixed_t)
    scale_conn_arr = _sample_previous(time_ms, np.asarray(scale_conn_list, dtype=np.uint8), fixed_t)

    raw_weight = _interp(v_list)
    raw_bev_flow = _interp(vf_list)

    # Zero-trust scale observability check:
    # require explicit scale-connected indicator AND actual cup weight progression.
    scale_active_ticks = scale_conn_arr == 1
    max_scale_weight = float(np.max(raw_weight[scale_active_ticks])) if np.any(scale_active_ticks) else 0.0
    has_real_scale = bool(np.any(scale_active_ticks) and max_scale_weight >= WORLD_MODEL_SCALE_MIN_ACTIVE_WEIGHT_G)

    if has_real_scale:
        scale_mask = scale_conn_arr.copy()
        # Mask out post-shot cup-removal ticks where weight plunges below prior peak.
        peak_w = 0.0
        for idx in range(len(scale_mask)):
            if scale_mask[idx] == 1:
                w = float(raw_weight[idx])
                if w + _CUP_REMOVED_DROP_G < peak_w:
                    scale_mask[idx] = 0
                elif w > peak_w:
                    peak_w = w
        # If vf wasn't populated by the scale driver, derive causal non-negative flow from scale weight.
        if float(np.max(raw_bev_flow[scale_mask == 1])) < 0.05:
            diff_flow = np.zeros_like(raw_weight)
            diff_flow[1:] = np.clip(np.diff(raw_weight) / dt_s, 0.0, FLOW_RANGE[1])
            raw_bev_flow = diff_flow.astype(PROFILE_DTYPE)

        weight_g = np.where(scale_mask == 1, raw_weight, np.float32(0.0)).astype(PROFILE_DTYPE)
        bev_flow_g_s = np.where(scale_mask == 1, raw_bev_flow, np.float32(0.0)).astype(PROFILE_DTYPE)
        weight_source = WeightSource.SCALE
    else:
        scale_mask = np.zeros(len(fixed_t), dtype=np.uint8)
        weight_g = np.zeros(len(fixed_t), dtype=PROFILE_DTYPE)
        bev_flow_g_s = np.zeros(len(fixed_t), dtype=PROFILE_DTYPE)
        weight_source = WeightSource.NONE

    # Parse structured dose & terminal yield from notes / top-level volume (ignore taste ratings/tags!).
    notes = payload.get("notes") if isinstance(payload.get("notes"), Mapping) else {}
    dose_in_g: float | None = None
    dose_observed = False
    dose_source = DoseSource.UNKNOWN
    parsed_dose = _safe_float(notes.get("doseIn"))
    if parsed_dose is not None and WORLD_MODEL_DOSE_MIN_G <= parsed_dose <= WORLD_MODEL_DOSE_MAX_G:
        dose_in_g = parsed_dose
        dose_observed = True
        dose_source = DoseSource.STRUCTURED

    terminal_yield_g: float | None = None
    terminal_yield_observed = False
    if has_real_scale:
        terminal_yield_g = float(np.max(weight_g[scale_mask == 1]))
        terminal_yield_observed = WORLD_MODEL_YIELD_MIN_G <= terminal_yield_g <= WORLD_MODEL_YIELD_MAX_G
    else:
        cand_yield = _safe_float(notes.get("doseOut"))
        if cand_yield is None or cand_yield <= 0.0:
            cand_yield = _safe_float(payload.get("volume"))
        if cand_yield is not None and WORLD_MODEL_YIELD_MIN_G <= cand_yield <= WORLD_MODEL_YIELD_MAX_G:
            # Physics plausibility check: yield cannot wildly exceed pumped water when wp is logged.
            max_wp = float(water_pumped_ml[-1])
            if max_wp <= 1.0 or cand_yield <= max_wp * 1.35 + 5.0:
                terminal_yield_g = cand_yield
                terminal_yield_observed = True
                weight_source = WeightSource.TERMINAL_ONLY

    sequence = FixedCadenceShotSequence(
        sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
        pressure_bar=pressure_bar,
        pressure_target_bar=pressure_target_bar,
        pump_flow_ml_s=pump_flow_ml_s,
        pump_flow_target_ml_s=pump_flow_target_ml_s,
        beverage_flow_g_s=bev_flow_g_s,
        weight_g=weight_g,
        temperature_c=temperature_c,
        temperature_target_c=temperature_target_c,
        pump_target_mode=pump_mode_arr,
        valve_open=valve_open_arr,
    )

    # Build stable deterministic episode ID from content when export IDs collide across contributors.
    raw_id = str(payload.get("id") or "").strip()
    ts = int(_safe_float(payload.get("timestamp"), 0.0) or 0)
    profile_id = str(payload.get("profileId") or payload.get("profile") or "unknown").strip()
    fingerprint = hashlib.sha256(
        f"{raw_id}:{ts}:{profile_id}:{len(raw_samples)}:{float(pressure_bar[-1]):.3f}:{float(water_pumped_ml[-1]):.3f}".encode(
            "utf-8"
        )
    ).hexdigest()[:12]
    episode_id = f"gm_{raw_id or 'shot'}_{fingerprint}"

    group_key = context_group_key.strip()
    if not group_key:
        bean_label = str(notes.get("beanType") or "").strip().lower()
        group_key = f"{profile_id}:{bean_label}" if bean_label else episode_id

    return HydraulicTrainingEpisode(
        episode_id=episode_id,
        source_adapter=source_adapter,
        sequence=sequence,
        water_pumped_ml=water_pumped_ml,
        scale_observed_mask=scale_mask,
        weight_source=weight_source,
        estimated_beverage_flow_g_s=est_puck_flow,
        dose_in_g=dose_in_g,
        dose_observed=dose_observed,
        dose_source=dose_source,
        terminal_yield_g=terminal_yield_g,
        terminal_yield_observed=terminal_yield_observed,
        shot_end_state=_normalize_exit_state(payload),
        relative_grind_steps=None,
        grind_observed=False,
        trust_weight=trust_weight,
        context_group_key=group_key,
    )


class GaggiMateExportEpisodeSource:
    """Adapter loading consented/local GaggiMate v8 JSON files or JSONL archives."""

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        trust_weight: float = 0.25,
        source_adapter: str = "gaggimate_export_v8",
    ) -> None:
        self._paths = [Path(p) for p in paths]
        self._trust_weight = trust_weight
        self._source_adapter = source_adapter
        self.rejected_count: int = 0

    def list_episodes(self) -> list[HydraulicTrainingEpisode]:
        episodes: list[HydraulicTrainingEpisode] = []
        self.rejected_count = 0

        file_entries: list[tuple[Path, str]] = []
        for path in self._paths:
            if path.is_dir():
                for pattern in ("*.json", "*.jsonl"):
                    for file_path in sorted(path.rglob(pattern)):
                        # Preserve contributor/bean grouping only when nested in subdirectories.
                        rel_parent = file_path.parent.relative_to(path)
                        group_hint = "" if str(rel_parent) == "." else rel_parent.as_posix()
                        file_entries.append((file_path, group_hint))
            elif path.is_file():
                file_entries.append((path, ""))

        for file_path, group_hint in file_entries:
            if file_path.suffix.lower() == ".jsonl":
                for line_no, line in enumerate(
                    file_path.read_text(encoding="utf-8").splitlines(), start=1
                ):
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        obj = json.loads(text)
                        episodes.append(
                            parse_gaggimate_export_payload(
                                obj,
                                trust_weight=self._trust_weight,
                                source_adapter=self._source_adapter,
                                context_group_key=group_hint,
                            )
                        )
                    except (ValueError, json.JSONDecodeError) as exc:
                        self.rejected_count += 1
                        logger.debug("Skipping %s:%d: %s", file_path, line_no, exc)
            else:
                try:
                    raw = json.loads(file_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    self.rejected_count += 1
                    logger.debug("Skipping unreadable JSON %s: %s", file_path, exc)
                    continue
                items = raw if isinstance(raw, list) else [raw]
                for item in items:
                    try:
                        episodes.append(
                            parse_gaggimate_export_payload(
                                item,
                                trust_weight=self._trust_weight,
                                source_adapter=self._source_adapter,
                                context_group_key=group_hint,
                            )
                        )
                    except ValueError as exc:
                        self.rejected_count += 1
                        logger.debug("Skipping invalid GaggiMate shot in %s: %s", file_path, exc)

        return episodes


class ReplayShotEpisodeAdapter:
    """Adapter bridging an existing `HydraulicReplayShotSource` into `HydraulicEpisodeSource`."""

    def __init__(
        self,
        replay_source: HydraulicReplayShotSource,
        *,
        trust_weight: float = 1.0,
        source_adapter: str = "espresso_rl_replay",
    ) -> None:
        self._replay_source = replay_source
        self._trust_weight = trust_weight
        self._source_adapter = source_adapter

    def list_episodes(self) -> list[HydraulicTrainingEpisode]:
        episodes: list[HydraulicTrainingEpisode] = []
        for shot in self._replay_source.list_replay_shots():
            seq = shot.sequence
            dt_s = seq.sample_interval_ms / 1000.0
            wp = np.cumsum(seq.pump_flow_ml_s * np.float32(dt_s), dtype=np.float64).astype(PROFILE_DTYPE)
            max_w = float(np.max(seq.weight_g))
            has_scale = max_w >= WORLD_MODEL_SCALE_MIN_ACTIVE_WEIGHT_G
            if has_scale:
                mask = np.ones(seq.step_count, dtype=np.uint8)
                weight_source = WeightSource.SCALE
                out_seq = seq
                terminal_yield = max_w
                terminal_obs = WORLD_MODEL_YIELD_MIN_G <= terminal_yield <= WORLD_MODEL_YIELD_MAX_G
            else:
                mask = np.zeros(seq.step_count, dtype=np.uint8)
                out_seq = FixedCadenceShotSequence(
                    sample_interval_ms=seq.sample_interval_ms,
                    pressure_bar=seq.pressure_bar,
                    pressure_target_bar=seq.pressure_target_bar,
                    pump_flow_ml_s=seq.pump_flow_ml_s,
                    pump_flow_target_ml_s=seq.pump_flow_target_ml_s,
                    beverage_flow_g_s=np.zeros(seq.step_count, dtype=PROFILE_DTYPE),
                    weight_g=np.zeros(seq.step_count, dtype=PROFILE_DTYPE),
                    temperature_c=seq.temperature_c,
                    temperature_target_c=seq.temperature_target_c,
                    pump_target_mode=seq.pump_target_mode,
                    valve_open=seq.valve_open,
                )
                terminal_yield = (
                    shot.beverage_out_g
                    if WORLD_MODEL_YIELD_MIN_G <= shot.beverage_out_g <= WORLD_MODEL_YIELD_MAX_G
                    else None
                )
                terminal_obs = terminal_yield is not None
                weight_source = WeightSource.TERMINAL_ONLY if terminal_obs else WeightSource.NONE

            dose_valid = WORLD_MODEL_DOSE_MIN_G <= shot.dose_in_g <= WORLD_MODEL_DOSE_MAX_G
            episodes.append(
                HydraulicTrainingEpisode(
                    episode_id=f"replay_{shot.shot_id}",
                    source_adapter=self._source_adapter,
                    sequence=out_seq,
                    water_pumped_ml=wp,
                    scale_observed_mask=mask,
                    weight_source=weight_source,
                    dose_in_g=shot.dose_in_g if dose_valid else None,
                    dose_observed=dose_valid,
                    dose_source=DoseSource.STRUCTURED if dose_valid else DoseSource.UNKNOWN,
                    terminal_yield_g=terminal_yield,
                    terminal_yield_observed=terminal_obs,
                    shot_end_state=shot.shot_end_state,
                    relative_grind_steps=shot.relative_grind_steps,
                    grind_observed=True,
                    trust_weight=self._trust_weight,
                    context_group_key=f"{shot.bean_context_id}:{shot.grinder_context_id}",
                )
            )
        return episodes


class FileHydraulicWorldModelStore:
    """Atomic JSON checkpoint + evaluation metrics store (pickle-free, zero-trust)."""

    def __init__(self, checkpoint_path: Path, metrics_path: Path | None = None) -> None:
        self._checkpoint_path = Path(checkpoint_path)
        self._metrics_path = (
            Path(metrics_path)
            if metrics_path is not None
            else self._checkpoint_path.with_suffix(".metrics.json")
        )

    def save_checkpoint(
        self,
        checkpoint: dict[str, Any],
        metrics: HydraulicWorldModelEvalMetrics,
    ) -> None:
        self._atomic_write_json(self._checkpoint_path, checkpoint)
        self._atomic_write_json(self._metrics_path, metrics.to_dict())

    def load_checkpoint(self) -> dict[str, Any] | None:
        if not self._checkpoint_path.exists():
            return None
        return json.loads(self._checkpoint_path.read_text(encoding="utf-8"))

    @staticmethod
    def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
