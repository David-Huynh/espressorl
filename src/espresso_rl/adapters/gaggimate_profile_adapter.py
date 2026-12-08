"""Gaggimate JSON Profile Adapter (Hexagonal Adapter Layer).

Translates machine-specific Gaggimate `.json` profiles into canonical `BrewStylePrior`
corridors (including Flow-Mode profiles where `"pressure": 0` means no pressure limit,
such as Big Sur Soup and Soup Pro Beta) and renders canonical `ImaginedBrewPreview` curves
into Gaggimate `[RL] Adaptive Espresso` system profiles with immutable `id`.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping

from espresso_rl.domain.neubay_policy import (
    ADAPTIVE_SYSTEM_PROFILE_ID,
    ADAPTIVE_SYSTEM_PROFILE_LABEL,
    STYLE_MODE_ADAPTIVE,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
    BrewStylePrior,
    ImaginedBrewPreview,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(label: str) -> str:
    slug = _SLUG_RE.sub("_", label.strip().lower()).strip("_")
    return slug or "custom"


def _finite_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    parsed = float(value)
    return parsed if math.isfinite(parsed) else default


def _extract_dose_hint_from_description(description: str, fallback_dose_g: float) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*g\b", description.lower())
    if m:
        val = float(m.group(1))
        if 8.0 <= val <= 30.0:
            return val
    return fallback_dose_g


def _extract_ratio_hint_from_description(description: str) -> float | None:
    m = re.search(r"1\s*:\s*(\d+(?:\.\d+)?)", description)
    if m:
        val = float(m.group(1))
        if 1.0 <= val <= 5.0:
            return val
    return None


def _extract_low_pressure_hint(label: str, description: str) -> float | None:
    text = f"{label} {description}".lower()
    m = re.search(r"pressure\s*(?:less\s+than|<|<=|under|below)\s*(\d+(?:\.\d+)?)\s*bar", text)
    if m:
        val = float(m.group(1))
        if 0.5 <= val <= 10.5:
            return max(1.5, val + 1.0)
    if "soup" in text:
        return 3.5
    return None


def parse_gaggimate_profile_to_style_prior(
    payload: Mapping[str, Any],
    *,
    nominal_dose_g: float = 18.0,
) -> BrewStylePrior:
    """Translate a Gaggimate profile JSON mapping into a canonical, safety-validated `BrewStylePrior`.

    Critical Gaggimate semantics respected here:
      - In `"target": "flow"` phases, `"pressure": 0` means **unconstrained pressure cap**
        (NOT a 0-bar limit!). We derive a safe corridor ceiling from any positive pressure caps,
        description hints (e.g. SOUP / `< 1 bar`), or `10.5 bar` when truly unconstrained.
      - In `"target": "pressure"` phases, `"flow": 0` means **unconstrained flow cap** (`8.0 mL/s`).
      - Brew temperature (`"temperature"`) is extracted as `default_temperature_c`.
      - Volumetric `"targets"` (`type == "volumetric"`) inform `default_brew_ratio`.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("Gaggimate profile payload must be a mapping")
    if bool(payload.get("utility", False)):
        raise ValueError("utility profiles (backflush/descale) cannot be used as BrewStylePrior")

    label = str(payload.get("label") or payload.get("id") or "custom").strip()
    description = str(payload.get("description") or "").strip()
    phases = payload.get("phases")
    if not isinstance(phases, list) or not phases:
        raise ValueError("Gaggimate profile must contain at least one phase")

    top_temp = _finite_float(payload.get("temperature"), 93.0)
    phase_temps: list[float] = []
    if 70.0 <= top_temp <= 105.0:
        phase_temps.append(top_temp)

    brew_modes: list[int] = []
    all_modes: list[int] = []
    explicit_pressures: list[float] = []
    explicit_flows: list[float] = []
    volumetric_targets: list[float] = []
    has_unconstrained_flow_pressure = False
    has_unconstrained_press_flow = False

    for phase in phases:
        if not isinstance(phase, Mapping):
            continue
        p_kind = str(phase.get("phase") or "brew").strip().lower()
        pt = _finite_float(phase.get("temperature"), 0.0)
        if 70.0 <= pt <= 105.0:
            phase_temps.append(pt)

        pump = phase.get("pump")
        if isinstance(pump, Mapping):
            target_kind = str(pump.get("target") or "pressure").strip().lower()
            p_val = _finite_float(pump.get("pressure"), 0.0)
            q_val = _finite_float(pump.get("flow"), 0.0)
            if target_kind == "flow":
                all_modes.append(STYLE_MODE_FLOW)
                if p_kind == "brew":
                    brew_modes.append(STYLE_MODE_FLOW)
                if q_val > 0.1:
                    explicit_flows.append(q_val)
                if p_val > 0.1:
                    explicit_pressures.append(p_val)
                else:
                    has_unconstrained_flow_pressure = True
            elif target_kind == "pressure":
                all_modes.append(STYLE_MODE_PRESSURE)
                if p_kind == "brew":
                    brew_modes.append(STYLE_MODE_PRESSURE)
                if p_val > 0.1:
                    explicit_pressures.append(p_val)
                if q_val > 0.1:
                    explicit_flows.append(q_val)
                else:
                    has_unconstrained_press_flow = True

        targets = phase.get("targets")
        if isinstance(targets, list):
            for tgt in targets:
                if not isinstance(tgt, Mapping):
                    continue
                if str(tgt.get("type") or "").strip().lower() in {"volumetric", "weight"}:
                    v = _finite_float(tgt.get("value"), 0.0)
                    if v >= 5.0:
                        volumetric_targets.append(v)

    modes_ref = brew_modes if brew_modes else all_modes
    unique_modes = set(modes_ref)
    if unique_modes == {STYLE_MODE_FLOW}:
        primary_mode = STYLE_MODE_FLOW
    elif unique_modes == {STYLE_MODE_PRESSURE}:
        primary_mode = STYLE_MODE_PRESSURE
    else:
        primary_mode = STYLE_MODE_ADAPTIVE

    low_p_hint = _extract_low_pressure_hint(label, description)
    if primary_mode == STYLE_MODE_FLOW:
        if low_p_hint is not None:
            max_p = max([low_p_hint, *explicit_pressures])
        elif explicit_pressures and not has_unconstrained_flow_pressure:
            max_p = max(explicit_pressures) + 1.0
        elif explicit_pressures and max(explicit_pressures) <= 3.5:
            max_p = max(3.5, max(explicit_pressures) + 1.0)
        else:
            max_p = 10.5
        min_p = 0.5
    else:
        if explicit_pressures:
            pk_p = max(explicit_pressures)
            lo_p = min(explicit_pressures)
            min_p = max(0.5, min(1.5, lo_p - 1.0))
            max_p = min(10.5, max(min_p + 1.0, pk_p + 1.0))
        else:
            min_p, max_p = 0.5, 10.5

    if explicit_flows:
        min_q = max(0.4, min(explicit_flows) - 1.0)
        max_q = min(8.0, max(min_q + 0.8, max(explicit_flows) + 1.0))
        if has_unconstrained_press_flow:
            max_q = max(max_q, 6.0)
    else:
        min_q, max_q = 0.4, 8.0

    dose_ref = _extract_dose_hint_from_description(description, nominal_dose_g)
    ratio_hint = _extract_ratio_hint_from_description(description)
    if volumetric_targets:
        ratio = max(volumetric_targets) / max(dose_ref, 1.0)
    elif ratio_hint is not None:
        ratio = ratio_hint
    else:
        ratio = 3.2 if (primary_mode == STYLE_MODE_FLOW and max_p <= 3.5) else 2.0

    default_temp = phase_temps[0] if phase_temps else 93.0
    return BrewStylePrior(
        style_id=f"gaggimate:{_slugify(label)}",
        min_pressure_bar=float(min(max(min_p, 0.5), 10.0)),
        max_pressure_bar=float(min(max(max_p, min_p + 1.0), 10.5)),
        min_flow_ml_s=float(min(max(min_q, 0.4), 7.0)),
        max_flow_ml_s=float(min(max(max_q, min_q + 0.8), 8.0)),
        default_brew_ratio=float(min(max(ratio, 1.0), 5.0)),
        primary_pump_mode=primary_mode,
        default_temperature_c=float(min(max(default_temp, 70.0), 105.0)),
    )


def render_gaggimate_adaptive_profile(
    preview: ImaginedBrewPreview,
    *,
    profile_id: str = ADAPTIVE_SYSTEM_PROFILE_ID,
    label: str = ADAPTIVE_SYSTEM_PROFILE_LABEL,
) -> dict[str, Any]:
    """Render a canonical `ImaginedBrewPreview` into Gaggimate's `[RL] Adaptive Espresso` JSON.

    Always preserves the permanent fixed `profile_id` (`espressorl_adaptive`) so updating the
    preview / deadman-fallback curve between shots never splits CPBO or H3 bean history.
    """
    if not profile_id.strip():
        raise ValueError("profile_id must be non-empty")

    json_phases: list[dict[str, Any]] = []
    for idx, ph in enumerate(preview.phases):
        is_flow = ph.pump_target_mode == PUMP_TARGET_MODE_FLOW
        phase_obj: dict[str, Any] = {
            "name": ph.name,
            "phase": ph.phase_kind,
            "valve": 1,
            "duration": round(float(ph.duration_s), 2),
            "temperature": round(float(ph.temperature_c), 1),
            "transition": {
                "type": "linear" if idx > 0 else "ease-out",
                "duration": round(min(2.0, float(ph.duration_s) * 0.5), 2),
                "adaptive": True,
            },
            "pump": {
                "target": "flow" if is_flow else "pressure",
                "pressure": round(float(ph.pressure_target_bar), 2),
                "flow": round(float(ph.flow_target_ml_s), 2),
            },
            "targets": [],
        }
        if ph.stop_weight_g is not None:
            phase_obj["targets"].append(
                {
                    "type": "volumetric",
                    "operator": "gte",
                    "value": round(float(ph.stop_weight_g), 1),
                }
            )
        json_phases.append(phase_obj)

    return {
        "id": profile_id.strip(),
        "label": label.strip() or ADAPTIVE_SYSTEM_PROFILE_LABEL,
        "type": "pro",
        "description": (
            f"Predicted / Fallback Curve — Live RL adapts in real time. "
            f"Style: {preview.style_prior.style_id}, expected {preview.expected_yield_g:.1f}g in {preview.expected_duration_s:.1f}s."
        ),
        "temperature": round(float(preview.temperature_c), 1),
        "utility": False,
        "phases": json_phases,
        "espressorl_preview": {
            "style_id": preview.style_prior.style_id,
            "expected_yield_g": round(float(preview.expected_yield_g), 2),
            "expected_duration_s": round(float(preview.expected_duration_s), 2),
            "ensemble_size_used": int(preview.ensemble_size_used),
            "pressure_p10_bar": [round(float(v), 3) for v in preview.pressure_p10_bar],
            "pressure_p50_bar": [round(float(v), 3) for v in preview.pressure_p50_bar],
            "pressure_p90_bar": [round(float(v), 3) for v in preview.pressure_p90_bar],
        },
    }
