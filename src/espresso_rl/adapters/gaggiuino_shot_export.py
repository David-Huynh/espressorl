from __future__ import annotations

import hashlib
import json
import logging
import math
import re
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


def _parse_numeric_array(
    raw: Any,
    *,
    length: int | None = None,
    default: float = 0.0,
) -> np.ndarray | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ValueError("telemetry channel must be a list")
    out = np.empty(len(raw), dtype=np.float64)
    for idx, item in enumerate(raw):
        val = _safe_float(item)
        if val is None:
            raise ValueError(f"non-finite value at index {idx}")
        out[idx] = val
    if length is not None and len(out) != length:
        raise ValueError(f"channel length mismatch: expected {length}, got {len(out)}")
    return out


def _first_present(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _extract_datapoint_columns(payload: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Normalize both parallel-array and row-oriented Gaggiuino `datapoints` layouts."""
    raw_dp = _first_present(payload, "datapoints", "data")
    if raw_dp is None:
        raise ValueError("Gaggiuino payload missing datapoints")

    aliases: dict[str, tuple[str, ...]] = {
        "time": ("timeInShot", "time_in_shot", "time", "elapsed", "t"),
        "pressure": ("pressure", "currentPressure", "cp"),
        "target_pressure": ("targetPressure", "target_pressure", "tp"),
        "pump_flow": ("pumpFlow", "pump_flow", "flow", "fl"),
        "target_pump_flow": ("targetPumpFlow", "target_pump_flow", "targetFlow", "tf"),
        "shot_weight": ("shotWeight", "shot_weight", "weight", "v"),
        "weight_flow": ("weightFlow", "weight_flow", "espresso_flow_weight", "vf"),
        "water_pumped": ("waterPumped", "water_pumped", "wp"),
        "temperature": ("temperature", "temp", "ct"),
        "target_temperature": ("targetTemperature", "target_temperature", "tt"),
    }

    # Also inspect top-level SproFiler-style weight channels when absent from datapoints.
    top_weight_aliases = {
        "reported_weight": ("reported_weight_g",),
        "reported_weight_flow": ("reported_weight_flow_g_s",),
    }

    cols: dict[str, np.ndarray] = {}
    if isinstance(raw_dp, Mapping):
        base_len: int | None = None
        for canon, keys in aliases.items():
            raw_val = _first_present(raw_dp, *keys)
            if raw_val is None:
                continue
            arr = _parse_numeric_array(raw_val, length=base_len)
            if arr is not None:
                if base_len is None:
                    base_len = len(arr)
                cols[canon] = arr
        if "pressure" not in cols:
            raise ValueError("Gaggiuino datapoints missing pressure array")
        if base_len is None or base_len < _MIN_RAW_SAMPLES:
            raise ValueError(f"Gaggiuino export requires at least {_MIN_RAW_SAMPLES} datapoints")
        for canon, keys in top_weight_aliases.items():
            raw_val = _first_present(payload, *keys)
            if raw_val is not None:
                arr = _parse_numeric_array(raw_val, length=base_len)
                if arr is not None:
                    cols[canon] = arr
        return cols

    if isinstance(raw_dp, list):
        if len(raw_dp) < _MIN_RAW_SAMPLES:
            raise ValueError(f"Gaggiuino export requires at least {_MIN_RAW_SAMPLES} datapoints")
        n = len(raw_dp)
        present_keys = {
            canon
            for canon, keys in aliases.items()
            if any(isinstance(row, Mapping) and _first_present(row, *keys) is not None for row in raw_dp)
        }
        if "pressure" not in present_keys:
            raise ValueError("Gaggiuino row datapoints missing pressure")
        for canon in present_keys:
            keys = aliases[canon]
            arr = np.empty(n, dtype=np.float64)
            for idx, row in enumerate(raw_dp):
                if not isinstance(row, Mapping):
                    raise ValueError(f"datapoint[{idx}] must be an object")
                val = _safe_float(_first_present(row, *keys))
                if val is None:
                    raise ValueError(f"datapoint[{idx}].{canon} is missing or non-finite")
                arr[idx] = val
            cols[canon] = arr
        return cols

    raise ValueError("Gaggiuino datapoints must be an object of arrays or list of objects")


def _detect_scaled_by_10(
    cols: Mapping[str, np.ndarray],
    *,
    scaled_by_10: bool | None,
) -> bool:
    if scaled_by_10 is not None:
        return scaled_by_10
    # Gaggiuino raw firmware /api/shots/{id} stores tenths as integers:
    # temperature ~930 (93.0 C), pressure ~90 (9.0 bar), shotWeight ~360 (36.0 g).
    temp = cols.get("temperature")
    if temp is not None and float(np.max(temp)) > 200.0:
        return True
    target_temp = cols.get("target_temperature")
    if target_temp is not None and float(np.max(target_temp)) > 200.0:
        return True
    pressure = cols["pressure"]
    if float(np.max(pressure)) > 20.0:
        return True
    return False


def _resolve_time_ms(
    cols: Mapping[str, np.ndarray],
    payload: Mapping[str, Any],
    *,
    is_scaled_10: bool,
) -> np.ndarray:
    n = len(cols["pressure"])
    raw_t = cols.get("time")
    raw_duration = _safe_float(payload.get("duration"))

    if raw_t is None:
        # Infer fixed sampling interval from top-level duration (ms or s), else default 100 ms.
        if raw_duration is not None and raw_duration > 0.0:
            dur_ms = raw_duration * 1000.0 if raw_duration < 600.0 else raw_duration
            step_ms = dur_ms / max(n - 1, 1)
        else:
            step_ms = 100.0
        return np.arange(n, dtype=np.float64) * step_ms

    if np.any(raw_t < 0.0) or np.any(np.diff(raw_t) <= 0.0):
        raise ValueError("timeInShot must be non-negative and strictly increasing")

    span = float(raw_t[-1] - raw_t[0])
    median_dt = float(np.median(np.diff(raw_t)))

    # Distinguish ms (dt ~ 100..500), deciseconds (dt ~ 1, span ~ 300), and seconds (dt ~ 0.1..0.5, span ~ 30).
    if median_dt >= 15.0 or span >= 1_500.0:
        return raw_t.copy()
    if is_scaled_10 and median_dt >= 0.8 and span > 150.0:
        return raw_t * 100.0
    if raw_duration is not None and raw_duration > 1_000.0 and span > 120.0 and abs(span * 100.0 - raw_duration) < abs(span * 1000.0 - raw_duration):
        return raw_t * 100.0
    return raw_t * 1000.0


def _infer_pump_modes(
    tp: np.ndarray,
    tf: np.ndarray,
    cp: np.ndarray,
    fl: np.ndarray,
) -> np.ndarray:
    modes = np.empty(len(cp), dtype=np.uint8)
    for i in range(len(cp)):
        tp_i, tf_i, cp_i, fl_i = float(tp[i]), float(tf[i]), float(cp[i]), float(fl[i])
        if tp_i <= 1e-4 and tf_i <= 1e-4:
            modes[i] = PUMP_TARGET_MODE_SIMPLE
        elif tp_i > 1e-4 and tf_i <= 1e-4:
            modes[i] = PUMP_TARGET_MODE_PRESSURE
        elif tf_i > 1e-4 and tp_i <= 1e-4:
            modes[i] = PUMP_TARGET_MODE_FLOW
        elif cp_i < tp_i * 0.85 and fl_i >= min(tf_i * 0.75, max(tf_i - 0.5, 0.2)):
            modes[i] = PUMP_TARGET_MODE_FLOW
        else:
            modes[i] = PUMP_TARGET_MODE_PRESSURE
    return modes


def parse_gaggiuino_export_payload(
    payload: Mapping[str, Any],
    *,
    trust_weight: float = 0.25,
    source_adapter: str = "gaggiuino_export",
    context_group_key: str = "",
    scaled_by_10: bool | None = None,
) -> HydraulicTrainingEpisode:
    """Zero-trust translation of a Gaggiuino shot export JSON into a canonical episode.

    Supports raw firmware `/api/shots/{id}` (tenths-scaled integers), `gaggiuino_api` /
    SproFiler normalized float parallel arrays, and row-list `datapoints`.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Gaggiuino shot export must be a JSON object")

    profile_obj = payload.get("profile") if isinstance(payload.get("profile"), Mapping) else {}
    profile_name = str(
        _first_present(payload, "profileName", "profile_title", "profileId")
        or (profile_obj.get("name") if profile_obj else "")
        or "unknown"
    ).strip()
    sprofiler_export = payload.get("source") == "sprofiler_public"
    if sprofiler_export and is_non_espresso_profile(profile_name):
        raise ValueError(f"SProfiler non-espresso profile excluded ({profile_name!r})")

    cols = _extract_datapoint_columns(payload)
    is_scaled_10 = _detect_scaled_by_10(cols, scaled_by_10=scaled_by_10)
    scale_div = 10.0 if is_scaled_10 else 1.0

    time_ms = _resolve_time_ms(cols, payload, is_scaled_10=is_scaled_10)
    duration_ms = float(time_ms[-1] - time_ms[0])
    if duration_ms < _MIN_SHOT_DURATION_MS:
        raise ValueError(f"Gaggiuino shot duration too short ({duration_ms:.0f} ms)")

    n = len(cols["pressure"])
    pressure_raw = cols["pressure"] / scale_div
    tp_raw = cols["target_pressure"] / scale_div if "target_pressure" in cols else np.zeros(n, dtype=np.float64)
    fl_raw = cols["pump_flow"] / scale_div if "pump_flow" in cols else np.zeros(n, dtype=np.float64)
    tf_raw = cols["target_pump_flow"] / scale_div if "target_pump_flow" in cols else np.zeros(n, dtype=np.float64)
    temp_raw = cols["temperature"] / scale_div if "temperature" in cols else np.full(n, 93.0, dtype=np.float64)
    tt_raw = cols["target_temperature"] / scale_div if "target_temperature" in cols else temp_raw.copy()
    has_dp_scale_weight = "shot_weight" in cols
    has_reported_weight = "reported_weight" in cols
    if has_dp_scale_weight:
        weight_raw = cols["shot_weight"] / scale_div
        wflow_raw = cols["weight_flow"] / scale_div if "weight_flow" in cols else np.zeros(n, dtype=np.float64)
        has_wflow_col = "weight_flow" in cols
    elif has_reported_weight:
        # SproFiler top-level reported_weight_g / reported_weight_flow_g_s are already in grams & g/s.
        weight_raw = cols["reported_weight"]
        wflow_raw = cols["reported_weight_flow"] if "reported_weight_flow" in cols else np.zeros(n, dtype=np.float64)
        has_wflow_col = "reported_weight_flow" in cols
    else:
        weight_raw = np.zeros(n, dtype=np.float64)
        wflow_raw = np.zeros(n, dtype=np.float64)
        has_wflow_col = False
    wp_raw = cols["water_pumped"] / scale_div if "water_pumped" in cols else None

    # Zero-trust physical range checks before resampling.
    if np.any(pressure_raw < PRESSURE_RANGE[0] - 0.2) or np.any(pressure_raw > PRESSURE_RANGE[1]):
        raise ValueError("Gaggiuino pressure out of physical range")
    if sprofiler_export and is_open_air_drip(float(np.max(pressure_raw)), duration_ms / 1000.0):
        raise ValueError("SProfiler open-air drip profile excluded")
    if np.any(tp_raw < PRESSURE_RANGE[0]) or np.any(tp_raw > PRESSURE_RANGE[1]):
        raise ValueError("Gaggiuino targetPressure out of physical range")
    if np.any(fl_raw < FLOW_RANGE[0] - 0.2) or np.any(fl_raw > FLOW_RANGE[1]):
        raise ValueError("Gaggiuino pumpFlow out of physical range")
    if np.any(tf_raw < FLOW_RANGE[0]) or np.any(tf_raw > FLOW_RANGE[1]):
        raise ValueError("Gaggiuino targetPumpFlow out of physical range")
    if np.any(temp_raw < TEMPERATURE_RANGE[0]) or np.any(temp_raw > TEMPERATURE_RANGE[1]):
        raise ValueError("Gaggiuino temperature out of physical range")
    if np.any(tt_raw < TEMPERATURE_RANGE[0]) or np.any(tt_raw > TEMPERATURE_RANGE[1]):
        raise ValueError("Gaggiuino targetTemperature out of physical range")
    if wp_raw is not None and (np.any(wp_raw < -0.2) or np.any(wp_raw > WORLD_MODEL_WATER_PUMPED_MAX_ML)):
        raise ValueError("Gaggiuino waterPumped out of physical range")

    pressure_raw = np.clip(pressure_raw, 0.0, PRESSURE_RANGE[1])
    fl_raw = np.clip(fl_raw, 0.0, FLOW_RANGE[1])
    weight_raw = np.clip(weight_raw, -1.0, WORLD_MODEL_YIELD_MAX_G)
    wflow_raw = np.clip(wflow_raw, 0.0, FLOW_RANGE[1])

    last_step = int(math.floor(duration_ms / FIXED_CADENCE_SAMPLE_INTERVAL_MS))
    if last_step + 1 > FIXED_CADENCE_MAX_STEPS:
        last_step = FIXED_CADENCE_MAX_STEPS - 1
    if last_step < 1:
        raise ValueError("Gaggiuino shot has too few fixed-cadence steps")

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

    if wp_raw is not None and float(np.max(wp_raw)) > 1e-3:
        water_pumped_ml = np.maximum.accumulate(np.clip(_interp(wp_raw), 0.0, WORLD_MODEL_WATER_PUMPED_MAX_ML)).astype(
            PROFILE_DTYPE
        )
    else:
        water_pumped_ml = np.cumsum(pump_flow_ml_s * np.float32(dt_s), dtype=np.float64).astype(PROFILE_DTYPE)

    # Detect trailing zero-pressure/zero-flow post-shot window as valve closed.
    active_brew = (pressure_bar > 0.15) | (pump_flow_ml_s > 0.05) | (pressure_target_bar > 0.1) | (pump_flow_target_ml_s > 0.05)
    valve_open = np.ones(len(fixed_t), dtype=np.uint8)
    if np.any(active_brew):
        last_active = int(np.flatnonzero(active_brew)[-1])
        if last_active + 1 < len(valve_open):
            valve_open[last_active + 1 :] = 0

    pump_mode_arr = _infer_pump_modes(pressure_target_bar, pump_flow_target_ml_s, pressure_bar, pump_flow_ml_s)

    interp_weight = _interp(weight_raw)
    interp_wflow = _interp(wflow_raw)
    weight_present = has_dp_scale_weight or has_reported_weight
    max_interp_weight = float(np.max(interp_weight)) if weight_present else 0.0
    max_interp_wflow = float(np.max(interp_wflow)) if has_wflow_col else 0.0

    # Zero-trust predictive-scale guard for SproFiler top-level `reported_weight_g`:
    # Gaggiuino's no-scale predictive weight exports reported_weight_g > 0 with
    # reported_weight_flow_g_s == 0 everywhere; do NOT treat that as real scale ground truth.
    is_suspected_predictive_only = bool(
        not has_dp_scale_weight
        and has_reported_weight
        and max_interp_weight >= WORLD_MODEL_SCALE_MIN_ACTIVE_WEIGHT_G
        and max_interp_wflow < 0.05
    )
    has_real_scale = bool(
        weight_present
        and not is_suspected_predictive_only
        and max_interp_weight >= WORLD_MODEL_SCALE_MIN_ACTIVE_WEIGHT_G
    )

    if has_real_scale:
        scale_mask = np.ones(len(fixed_t), dtype=np.uint8)
        peak_w = 0.0
        for idx in range(len(scale_mask)):
            w = float(interp_weight[idx])
            if w + _CUP_REMOVED_DROP_G < peak_w:
                scale_mask[idx] = 0
            elif w > peak_w:
                peak_w = w
        if not has_wflow_col or float(np.max(interp_wflow[scale_mask == 1])) < 0.05:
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
        weight_source = WeightSource.ESTIMATED if is_suspected_predictive_only else WeightSource.NONE

    # Extract optional dose & terminal yield metadata (taste ratings/notes ignored).
    dose_in_g: float | None = None
    dose_observed = False
    dose_source = DoseSource.UNKNOWN
    raw_dose = _first_present(payload, "dose", "doseIn", "dose_in_g", "bean_weight")
    if raw_dose is None and profile_obj:
        raw_dose = _first_present(profile_obj, "dose", "bean_weight")
    parsed_dose = _safe_float(raw_dose)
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
        raw_yield = _first_present(payload, "yield", "doseOut", "drink_weight", "targetWeight", "volume")
        parsed_yield = _safe_float(raw_yield)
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

    raw_id = str(_first_present(payload, "id", "shotId", "shot_id") or "").strip()
    raw_ts = str(payload.get("timestamp") or "")
    fingerprint = hashlib.sha256(
        f"{raw_id}:{raw_ts}:{profile_name}:{n}:{float(pressure_bar[-1]):.3f}:{float(water_pumped_ml[-1]):.3f}".encode(
            "utf-8"
        )
    ).hexdigest()[:12]
    episode_id = f"gg_{raw_id or 'shot'}_{fingerprint}"

    group_key = context_group_key.strip()
    recorded_group = payload.get("context_group_key")
    if not group_key and isinstance(recorded_group, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", recorded_group):
        group_key = recorded_group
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
        context_group_key=group_key or episode_id,
    )


class GaggiuinoExportEpisodeSource:
    """Adapter loading local or consented Gaggiuino shot JSON/JSONL files."""

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        trust_weight: float = 0.25,
        source_adapter: str = "gaggiuino_export",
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
                            parse_gaggiuino_export_payload(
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
                            parse_gaggiuino_export_payload(
                                item,
                                trust_weight=self._trust_weight,
                                source_adapter=self._source_adapter,
                                context_group_key=group_hint,
                            )
                        )
                    except ValueError as exc:
                        self.rejected_count += 1
                        logger.debug("Skipping invalid Gaggiuino shot in %s: %s", file_path, exc)

        return episodes
