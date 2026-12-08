from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.adapters.espresso_shot_filter import is_non_espresso_profile, is_open_air_drip
from espresso_rl.domain.hydraulic_world_model import (
    WORLD_MODEL_DOSE_MAX_G,
    WORLD_MODEL_DOSE_MIN_G,
    WORLD_MODEL_SCALE_MIN_ACTIVE_WEIGHT_G,
    WORLD_MODEL_WATER_PUMPED_MAX_ML,
    WORLD_MODEL_YIELD_MAX_G,
    WORLD_MODEL_YIELD_MIN_G,
    DoseSource,
    HydraulicTrainingEpisode,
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

logger = logging.getLogger(__name__)

_MIN_SHOT_DURATION_S = 2.0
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


def _parse_series(raw: Any, *, expected_len: int | None = None) -> np.ndarray | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ValueError("Visualizer telemetry series must be a list")
    out = np.empty(len(raw), dtype=np.float64)
    for idx, item in enumerate(raw):
        val = _safe_float(item)
        if val is None:
            raise ValueError(f"non-finite Visualizer sample at index {idx}")
        out[idx] = val
    if expected_len is not None and len(out) != expected_len:
        raise ValueError(f"Visualizer series length mismatch: expected {expected_len}, got {len(out)}")
    return out


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _infer_pump_modes(
    tp: np.ndarray,
    tf: np.ndarray,
    cp: np.ndarray,
    fl: np.ndarray,
    *,
    tp_inactive: np.ndarray | None = None,
    tf_inactive: np.ndarray | None = None,
) -> np.ndarray:
    modes = np.empty(len(cp), dtype=np.uint8)
    for i in range(len(cp)):
        p_off = bool(tp_inactive[i]) if tp_inactive is not None else (float(tp[i]) <= 1e-4)
        f_off = bool(tf_inactive[i]) if tf_inactive is not None else (float(tf[i]) <= 1e-4)
        tp_i, tf_i, cp_i, fl_i = float(tp[i]), float(tf[i]), float(cp[i]), float(fl[i])
        if p_off and f_off:
            modes[i] = PUMP_TARGET_MODE_SIMPLE
        elif not p_off and f_off:
            modes[i] = PUMP_TARGET_MODE_PRESSURE
        elif not f_off and p_off:
            modes[i] = PUMP_TARGET_MODE_FLOW
        elif cp_i < tp_i * 0.85 and fl_i >= min(tf_i * 0.75, max(tf_i - 0.5, 0.2)):
            modes[i] = PUMP_TARGET_MODE_FLOW
        else:
            modes[i] = PUMP_TARGET_MODE_PRESSURE
    return modes


def parse_visualizer_export_payload(
    payload: Mapping[str, Any],
    *,
    trust_weight: float = 0.25,
    source_adapter: str = "visualizer_export",
    context_group_key: str = "",
    espresso_only: bool = True,
) -> HydraulicTrainingEpisode:
    """Zero-trust translation of a Visualizer.coffee / Decent shot JSON download.

    Handles both `GET /api/shots/{id}/download` payloads (`data: {timeframe, espresso_pressure, ...}`)
    and top-level flat exports, string- or float-encoded arrays, and strictly masks
    weight/beverage-flow channels when no scale data is present. Ignores `espresso_enjoyment`.
    When `espresso_only=True` (default), excludes utility flushes, tea/tisane, and open-air
    filter/pour-over brews while preserving low-pressure espresso soup and turbo shots.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Visualizer shot export must be a JSON object")

    profile_title = str(payload.get("profile_title") or "unknown").strip()
    if espresso_only and is_non_espresso_profile(profile_title):
        raise ValueError(f"Visualizer non-espresso profile excluded: {profile_title!r}")

    data_block = payload.get("data") if isinstance(payload.get("data"), Mapping) else payload
    timeframe_raw = _parse_series(
        _first_present(data_block, "timeframe", "elapsed")
        or _first_present(payload, "timeframe", "elapsed")
    )
    if timeframe_raw is None or len(timeframe_raw) < _MIN_RAW_SAMPLES:
        raise ValueError(f"Visualizer export requires timeframe/elapsed with >= {_MIN_RAW_SAMPLES} samples")

    n_tf = len(timeframe_raw)
    if np.any(timeframe_raw < 0.0):
        raise ValueError("Visualizer timeframe must be non-negative")

    # Decent/Visualizer exports occasionally have timeframe off by 1..2 samples from data.* arrays.
    # Determine the aligned common length while still rejecting larger mismatches (> 2 samples).
    raw_pressure = _parse_series(_first_present(data_block, "espresso_pressure"))
    if raw_pressure is None:
        raise ValueError("Visualizer export missing required series espresso_pressure")
    if abs(len(raw_pressure) - n_tf) > 2:
        raise ValueError(
            f"Visualizer series length mismatch: expected {n_tf}, got {len(raw_pressure)}"
        )
    common_n = min(n_tf, len(raw_pressure))
    if common_n < _MIN_RAW_SAMPLES:
        raise ValueError(f"Visualizer export requires >= {_MIN_RAW_SAMPLES} aligned samples")

    timeframe_aligned = timeframe_raw[:common_n]

    # Drop duplicate adjacent timestamps defensively (some Decent/SEP loggers repeat a timestamp).
    keep_mask = np.ones(common_n, dtype=bool)
    keep_mask[1:] = np.diff(timeframe_aligned) > 1e-6
    if int(np.sum(keep_mask)) < _MIN_RAW_SAMPLES:
        raise ValueError("Visualizer timeframe does not have enough strictly increasing samples")
    if np.any(np.diff(timeframe_aligned[keep_mask]) <= 0.0):
        raise ValueError("Visualizer timeframe must be monotonically increasing")

    def _align_series(raw: Any, name: str) -> np.ndarray:
        arr = _parse_series(raw)
        if arr is None:
            raise ValueError(f"Visualizer export missing required series {name}")
        if abs(len(arr) - common_n) > 2 or len(arr) < common_n:
            raise ValueError(f"Visualizer series length mismatch for {name}: expected {common_n}, got {len(arr)}")
        return arr[:common_n][keep_mask]

    def _series_optional(*keys: str, default: float = 0.0) -> tuple[np.ndarray, bool]:
        raw = _first_present(data_block, *keys)
        if raw is None:
            return np.full(int(np.sum(keep_mask)), default, dtype=np.float64), False
        return _align_series(raw, keys[0]), True

    time_s = timeframe_aligned[keep_mask]
    # Handle rare millisecond timeframes vs standard seconds.
    if float(time_s[-1] - time_s[0]) > 1_000.0 and float(np.median(np.diff(time_s))) >= 15.0:
        time_s = time_s / 1000.0

    duration_s = float(time_s[-1] - time_s[0])
    if duration_s < _MIN_SHOT_DURATION_S:
        raise ValueError(f"Visualizer shot duration too short ({duration_s:.2f} s)")

    pressure_raw = raw_pressure[:common_n][keep_mask]
    peak_pressure_bar = float(np.max(pressure_raw))
    if espresso_only and is_open_air_drip(peak_pressure_bar, duration_s):
        raise ValueError(
            f"Visualizer open-air drip profile excluded (maxP={peak_pressure_bar:.2f} bar, dur={duration_s:.1f} s)"
        )
    tp_raw, has_tp = _series_optional("espresso_pressure_goal", default=-1.0)
    fl_raw, _ = _series_optional("espresso_flow", default=0.0)
    tf_raw, has_tf = _series_optional("espresso_flow_goal", default=-1.0)
    weight_raw, has_weight_series = _series_optional("espresso_weight", default=0.0)
    wflow_raw, has_wflow_series = _series_optional(
        "espresso_flow_weight", "espresso_flow_weight_raw", default=0.0
    )
    temp_raw, has_temp = _series_optional(
        "espresso_temperature_basket", "espresso_temperature_mix", default=93.0
    )
    tt_raw, has_tt = _series_optional("espresso_temperature_goal", default=93.0)
    if not has_tt and has_temp:
        tt_raw = temp_raw.copy()
    wp_raw, has_wp = _series_optional("espresso_water_dispensed", default=0.0)

    # US Decent / Visualizer users sometimes export basket/goal temperatures in Fahrenheit (140..215 F).
    # Detect unambiguous Fahrenheit telemetry and convert cleanly into canonical Celsius.
    max_temp_seen = max(
        float(np.max(temp_raw)) if has_temp else 0.0,
        float(np.max(tt_raw)) if has_tt else 0.0,
    )
    if max_temp_seen > 130.0:
        if has_temp and np.all((temp_raw >= 100.0) & (temp_raw <= 235.0)):
            temp_raw = (temp_raw - 32.0) * (5.0 / 9.0)
        if has_tt and np.all((tt_raw >= 100.0) & (tt_raw <= 235.0)):
            tt_raw = (tt_raw - 32.0) * (5.0 / 9.0)
        elif not has_tt and has_temp:
            tt_raw = temp_raw.copy()

    # Zero-trust physical range checks.
    # Decent DE1 / Visualizer uses sentinel -1.0 for an inactive pressure/flow goal.
    if np.any(pressure_raw < PRESSURE_RANGE[0] - 0.2) or np.any(pressure_raw > PRESSURE_RANGE[1]):
        raise ValueError("Visualizer espresso_pressure out of range")
    if np.any(tp_raw < -1.05) or np.any(tp_raw > PRESSURE_RANGE[1]):
        raise ValueError("Visualizer espresso_pressure_goal out of range")
    if np.any(fl_raw < FLOW_RANGE[0] - 0.2) or np.any(fl_raw > FLOW_RANGE[1]):
        raise ValueError("Visualizer espresso_flow out of range")
    if np.any(tf_raw < -1.05) or np.any(tf_raw > FLOW_RANGE[1]):
        raise ValueError("Visualizer espresso_flow_goal out of range")
    if np.any(temp_raw < TEMPERATURE_RANGE[0]) or np.any(temp_raw > TEMPERATURE_RANGE[1]):
        raise ValueError("Visualizer temperature out of range")
    if np.any(tt_raw < TEMPERATURE_RANGE[0]) or np.any(tt_raw > TEMPERATURE_RANGE[1]):
        raise ValueError("Visualizer temperature_goal out of range")

    tp_inactive_raw = (tp_raw < -0.5) if has_tp else (tp_raw <= 1e-4)
    tf_inactive_raw = (tf_raw < -0.5) if has_tf else (tf_raw <= 1e-4)

    pressure_raw = np.clip(pressure_raw, 0.0, PRESSURE_RANGE[1])
    tp_raw = np.where(tp_inactive_raw, 0.0, np.clip(tp_raw, 0.0, PRESSURE_RANGE[1]))
    fl_raw = np.clip(fl_raw, 0.0, FLOW_RANGE[1])
    tf_raw = np.where(tf_inactive_raw, 0.0, np.clip(tf_raw, 0.0, FLOW_RANGE[1]))
    weight_raw = np.clip(weight_raw, -1.0, WORLD_MODEL_YIELD_MAX_G)
    wflow_raw = np.clip(wflow_raw, 0.0, FLOW_RANGE[1])

    time_ms = time_s * 1000.0
    last_step = int(math.floor((time_ms[-1] - time_ms[0]) / FIXED_CADENCE_SAMPLE_INTERVAL_MS))
    if last_step + 1 > FIXED_CADENCE_MAX_STEPS:
        last_step = FIXED_CADENCE_MAX_STEPS - 1
    if last_step < 1:
        raise ValueError("Visualizer shot has too few fixed-cadence steps")

    fixed_t = time_ms[0] + np.arange(last_step + 1, dtype=np.float64) * FIXED_CADENCE_SAMPLE_INTERVAL_MS
    dt_s = FIXED_CADENCE_SAMPLE_INTERVAL_MS / 1000.0

    def _interp(arr: np.ndarray) -> np.ndarray:
        return np.interp(fixed_t, time_ms, arr).astype(PROFILE_DTYPE)

    pressure_bar = _interp(pressure_raw)
    pressure_target_bar = _interp(tp_raw)
    pump_flow_ml_s = _interp(fl_raw)
    pump_flow_target_ml_s = _interp(tf_raw)
    temperature_c = _interp(temp_raw)
    temperature_target_c = _interp(tt_raw)

    integrated_wp = np.cumsum(pump_flow_ml_s * np.float32(dt_s), dtype=np.float64).astype(PROFILE_DTYPE)
    if has_wp and float(np.max(wp_raw)) > 1e-3:
        wp_candidate = np.maximum.accumulate(np.clip(_interp(wp_raw), 0.0, WORLD_MODEL_WATER_PUMPED_MAX_ML))
        # Decent DE1 stores espresso_water_dispensed in 10 mL (centiliter) units so it fits on a 0..10 chart.
        # Auto-detect 10 mL scaling by comparing against integrated pump flow when pump flow is present.
        end_integ = float(integrated_wp[-1])
        end_wp = float(wp_candidate[-1])
        if end_integ > 5.0 and abs(end_wp * 10.0 - end_integ) < abs(end_wp - end_integ):
            wp_candidate = np.clip(wp_candidate * 10.0, 0.0, WORLD_MODEL_WATER_PUMPED_MAX_ML)
        if float(wp_candidate[-1]) <= WORLD_MODEL_WATER_PUMPED_MAX_ML:
            water_pumped_ml = wp_candidate.astype(PROFILE_DTYPE)
        else:
            water_pumped_ml = integrated_wp
    else:
        water_pumped_ml = integrated_wp

    active_brew = (pressure_bar > 0.15) | (pump_flow_ml_s > 0.05) | (pressure_target_bar > 0.1) | (pump_flow_target_ml_s > 0.05)
    valve_open = np.ones(len(fixed_t), dtype=np.uint8)
    if np.any(active_brew):
        last_active = int(np.flatnonzero(active_brew)[-1])
        if last_active + 1 < len(valve_open):
            valve_open[last_active + 1 :] = 0

    prev_idx = np.clip(np.searchsorted(time_ms, fixed_t, side="right") - 1, 0, len(time_ms) - 1)
    pump_mode_arr = _infer_pump_modes(
        pressure_target_bar,
        pump_flow_target_ml_s,
        pressure_bar,
        pump_flow_ml_s,
        tp_inactive=tp_inactive_raw[prev_idx],
        tf_inactive=tf_inactive_raw[prev_idx],
    )

    interp_weight = _interp(weight_raw)
    interp_wflow = _interp(wflow_raw)
    has_real_scale = bool(has_weight_series and float(np.max(interp_weight)) >= WORLD_MODEL_SCALE_MIN_ACTIVE_WEIGHT_G)

    if has_real_scale:
        scale_mask = np.ones(len(fixed_t), dtype=np.uint8)
        peak_w = 0.0
        for idx in range(len(scale_mask)):
            w = float(interp_weight[idx])
            if w + _CUP_REMOVED_DROP_G < peak_w:
                scale_mask[idx] = 0
            elif w > peak_w:
                peak_w = w
        if not has_wflow_series or float(np.max(interp_wflow[scale_mask == 1])) < 0.05:
            diff_flow = np.zeros_like(interp_weight)
            diff_flow[1:] = np.clip(np.diff(interp_weight) / dt_s, 0.0, FLOW_RANGE[1])
            interp_wflow = diff_flow.astype(PROFILE_DTYPE)

        weight_g = np.where(scale_mask == 1, interp_weight, np.float32(0.0)).astype(PROFILE_DTYPE)
        bev_flow_g_s = np.where(scale_mask == 1, interp_wflow, np.float32(0.0)).astype(PROFILE_DTYPE)
        weight_source = WeightSource.SCALE
    else:
        scale_mask = np.zeros(len(fixed_t), dtype=np.uint8)
        weight_g = np.zeros(len(fixed_t), dtype=PROFILE_DTYPE)
        bev_flow_g_s = np.zeros(len(fixed_t), dtype=PROFILE_DTYPE)
        weight_source = WeightSource.NONE

    dose_in_g: float | None = None
    dose_observed = False
    dose_source = DoseSource.UNKNOWN
    parsed_dose = _safe_float(_first_present(payload, "bean_weight", "dose_in_g"))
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
        parsed_yield = _safe_float(_first_present(payload, "drink_weight", "beverage_out_g"))
        if parsed_yield is not None and WORLD_MODEL_YIELD_MIN_G <= parsed_yield <= WORLD_MODEL_YIELD_MAX_G:
            max_wp = float(water_pumped_ml[-1])
            if max_wp <= 1.0 or parsed_yield <= max_wp * 1.35 + 5.0:
                terminal_yield_g = parsed_yield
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
        valve_open=valve_open,
    )

    raw_id = str(_first_present(payload, "id", "shot_id") or "").strip()
    start_time = str(_first_present(payload, "start_time", "clock") or "")
    fingerprint = hashlib.sha256(
        f"{raw_id}:{start_time}:{profile_title}:{common_n}:{float(pressure_bar[-1]):.3f}:{float(water_pumped_ml[-1]):.3f}".encode(
            "utf-8"
        )
    ).hexdigest()[:12]
    episode_id = f"vis_{raw_id or 'shot'}_{fingerprint}"

    group_key = context_group_key.strip()
    if not group_key:
        user_guid = str(payload.get("user_guid") or payload.get("user_id") or "").strip()
        bean_brand = str(payload.get("bean_brand") or "").strip().lower()
        bean_type = str(payload.get("bean_type") or "").strip().lower()
        if user_guid:
            group_key = f"user_{user_guid}"
        elif bean_brand or bean_type:
            group_key = f"{profile_title}:{bean_brand}:{bean_type}"
        else:
            group_key = episode_id

    return HydraulicTrainingEpisode(
        episode_id=episode_id,
        source_adapter=source_adapter,
        sequence=sequence,
        water_pumped_ml=water_pumped_ml,
        scale_observed_mask=scale_mask,
        weight_source=weight_source,
        estimated_beverage_flow_g_s=None,
        dose_in_g=dose_in_g,
        dose_observed=dose_observed,
        dose_source=dose_source,
        terminal_yield_g=terminal_yield_g,
        terminal_yield_observed=terminal_yield_observed,
        shot_end_state="finished",
        relative_grind_steps=None,
        grind_observed=False,
        trust_weight=trust_weight,
        context_group_key=group_key,
    )


class VisualizerExportEpisodeSource:
    """Adapter loading Visualizer.coffee / Decent downloaded shot JSON/JSONL files."""

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        trust_weight: float = 0.25,
        source_adapter: str = "visualizer_export",
        espresso_only: bool = True,
    ) -> None:
        self._paths = [Path(p) for p in paths]
        self._trust_weight = trust_weight
        self._source_adapter = source_adapter
        self._espresso_only = espresso_only
        self.rejected_count: int = 0

    def list_episodes(self) -> list[HydraulicTrainingEpisode]:
        episodes: list[HydraulicTrainingEpisode] = []
        self.rejected_count = 0

        file_entries: list[tuple[Path, str]] = []
        for path in self._paths:
            if path.is_dir():
                for pattern in ("*.json", "*.jsonl"):
                    for file_path in sorted(path.rglob(pattern)):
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
                            parse_visualizer_export_payload(
                                obj,
                                trust_weight=self._trust_weight,
                                source_adapter=self._source_adapter,
                                context_group_key=group_hint,
                                espresso_only=self._espresso_only,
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
                            parse_visualizer_export_payload(
                                item,
                                trust_weight=self._trust_weight,
                                source_adapter=self._source_adapter,
                                context_group_key=group_hint,
                                espresso_only=self._espresso_only,
                            )
                        )
                    except ValueError as exc:
                        self.rejected_count += 1
                        logger.debug("Skipping invalid Visualizer shot in %s: %s", file_path, exc)

        return episodes
