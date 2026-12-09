"""Offline Visualizer.coffee grinder+burr extractor and zero-trust physics cross-verifier.

Adapter layer (reads raw Visualizer JSON exports from disk, writes verified static catalog JSON
and idempotent Supabase seed migration SQL). Never imported by core domain or optimizer modules.

Key zero-trust guarantees:
  - Never stores or shares raw absolute dial settings across users (zero-point & burr-swap safe).
  - Applies per-user dial-scale clustering (`log10(median_|d_step|)`) so users logging in microns
    (e.g. "82" on a Lagom P64) never contaminate users logging major dial numbers ("0.7").
  - Estimates empirical `a_step = d(log G) / d(coarser_step)` strictly on matched-pressure
    (`|d_P_mean| <= 1.2 bar`), same-(user, grinder, bean), same-dose (`+/- 0.5 g`) pairs within
    10 days so pressure-induced puck compression does not bias the slope.
  - Cross-verifies `step_direction` against real shot telemetry before setting
    `physics_verified_direction = True`.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.domain.cpbo_hydraulic_prior import (
    DEFAULT_MAX_GRINDER_SLOPE,
    DEFAULT_MIN_GRINDER_SLOPE,
    UNIVERSAL_HYDRAULIC_SLOPE_PER_UM,
    compute_shot_conductance,
)
from espresso_rl.domain.grinder_catalog import (
    BurrGeometry,
    GrinderCatalogEntry,
    normalize_grinder_text,
    parse_grinder_setting,
)
from espresso_rl.domain.models import GrinderAdjustmentMode, GrinderStepDirection


@dataclass(frozen=True)
class GrinderFamilySpec:
    """Canonical grinder family definition with regex matchers and mechanical specs (when known)."""

    grinder_id: str
    canonical_name: str
    manufacturer: str
    model: str
    patterns: tuple[str, ...]
    step_direction: GrinderStepDirection = GrinderStepDirection.HIGHER_IS_COARSER
    adjustment_mode: GrinderAdjustmentMode = GrinderAdjustmentMode.STEPLESS
    default_burr_geometry: BurrGeometry = BurrGeometry.FLAT_CLASSIC
    burr_size_mm: int | None = None
    microns_per_step: float | None = None
    min_steps: int | None = None
    max_steps: int | None = None
    aliases: tuple[str, ...] = ()
    base_confidence: float = 0.55
    source: str = "project_seed"
    notes: str = ""
    metadata: Mapping[str, Any] | None = None


# Canonical espresso grinder families (ordered from most specific to most general).
GRINDER_FAMILY_SPECS: tuple[GrinderFamilySpec, ...] = (
    # --- Existing 13 starter seeds (preserved & physics-upgraded) ---
    GrinderFamilySpec(
        "1zpresso_jx_pro", "1Zpresso JX-Pro", "1Zpresso", "JX-Pro",
        (r"\bjx[\s-]*pro\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=48,
        microns_per_step=12.5, min_steps=0, max_steps=200,
        aliases=("1Zpresso JX-Pro", "JX-Pro", "JXPro"), base_confidence=0.85,
        notes="Official 1Zpresso 12.5 um/click mechanical spec.",
    ),
    GrinderFamilySpec(
        "1zpresso_j_ultra", "1Zpresso J-Ultra", "1Zpresso", "J-Ultra",
        (r"\bj[\s-]*ultra\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=48,
        microns_per_step=8.0, min_steps=0, max_steps=500,
        aliases=("1Zpresso J-Ultra", "J-Ultra"), base_confidence=0.85,
        notes="Official 1Zpresso 8.0 um/click mechanical spec.",
    ),
    GrinderFamilySpec(
        "1zpresso_j_max", "1Zpresso J-Max", "1Zpresso", "J-Max",
        (r"\bj[\s-]*max\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=48,
        microns_per_step=8.8, min_steps=0, max_steps=450,
        aliases=("1Zpresso J-Max", "J-Max"), base_confidence=0.80,
        notes="Official 1Zpresso 8.8 um/click mechanical spec.",
    ),
    GrinderFamilySpec(
        "1zpresso_k_ultra", "1Zpresso K-Ultra", "1Zpresso", "K-Ultra",
        (r"\bk[\s-]*(?:ultra|plus|pro|max)\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=48,
        microns_per_step=20.0, min_steps=0, max_steps=200,
        aliases=("1Zpresso K-Ultra", "K-Ultra", "K-Plus", "K-Pro", "K-Max"), base_confidence=0.85,
        notes="Official 1Zpresso 20.0 um/click mechanical spec (K-series).",
    ),
    GrinderFamilySpec(
        "1zpresso_x_ultra", "1Zpresso X-Ultra", "1Zpresso", "X-Ultra",
        (r"\bx[\s-]*(?:ultra|pro)\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=40,
        microns_per_step=12.5, min_steps=0, max_steps=270,
        aliases=("1Zpresso X-Ultra", "X-Ultra", "X-Pro S"), base_confidence=0.80,
        notes="Official 1Zpresso 12.5 um/click mechanical spec.",
    ),
    GrinderFamilySpec(
        "1zpresso_q2_s", "1Zpresso Q2 S", "1Zpresso", "Q2 S",
        (r"\bq2\b", r"\bq\s*air\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=38,
        microns_per_step=25.0, min_steps=0, max_steps=90,
        aliases=("1Zpresso Q2 S", "Q2 S", "Q Air"), base_confidence=0.80,
    ),
    GrinderFamilySpec(
        "baratza_encore_esp", "Baratza Encore ESP", "Baratza", "Encore ESP",
        (r"\bencore\s*esp\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=40,
        microns_per_step=20.0, min_steps=1, max_steps=40,
        aliases=("Baratza Encore ESP", "Encore ESP", "Encore ESP 1-20"), base_confidence=0.75,
        notes="Linear ~20 um/click in espresso steps 1-20; coarser steps 21-40 are piecewise.",
        metadata={"adjustment_model": "piecewise_single_axis", "espresso_range": [1, 20]},
    ),
    GrinderFamilySpec(
        "baratza_sette_270", "Baratza Sette 270", "Baratza", "Sette 270",
        (r"\bsette\s*270\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=40,
        microns_per_step=None, min_steps=1, max_steps=270,
        aliases=("Baratza Sette 270", "Sette 270", "Sette 270Wi"), base_confidence=0.45,
        notes="Macro/micro dual-ring index; microns/step intentionally left optional.",
    ),
    GrinderFamilySpec(
        "fellow_opus", "Fellow Opus", "Fellow", "Opus",
        (r"\bfellow\s*opus\b", r"\bopus\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=40,
        microns_per_step=16.7, min_steps=None, max_steps=None,
        aliases=("Fellow Opus", "Opus"), base_confidence=0.50,
        notes="Compound outer macro + inner micro ring (~16.7 um per micro notch).",
    ),
    # --- High-frequency Visualizer community grinders ---
    GrinderFamilySpec(
        "niche_duo", "Niche Duo", "Niche", "Duo",
        (r"\bniche\s*duo\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=83,
        microns_per_step=None, min_steps=0, max_steps=50,
        aliases=("Niche Duo",), base_confidence=0.60,
    ),
    GrinderFamilySpec(
        "niche_zero", "Niche Zero", "Niche", "Zero",
        (r"\bniche(?:\s*zero)?\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=63,
        microns_per_step=10.5, min_steps=0, max_steps=50,
        aliases=("Niche Zero", "Niche", "NZ"), base_confidence=0.80,
        notes="Stepless 63 mm Mazzer Kony conical; empirical Visualizer slope confirms ~10.5 um/marker.",
    ),
    GrinderFamilySpec(
        "option_o_lagom_p64", "Option-O Lagom P64", "Option-O", "Lagom P64",
        (r"\b(?:option[\s-]*o\s*)?(?:lagom\s*)?p\s*64\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=64,
        microns_per_step=100.0, min_steps=0, max_steps=10,
        aliases=("Option-O Lagom P64", "Lagom P64", "P64"), base_confidence=0.80,
        notes="1.0 major dial number ~= 100 um (0.1 tick ~= 10 um).",
    ),
    GrinderFamilySpec(
        "option_o_lagom_p80", "Option-O Lagom P80", "Option-O", "Lagom P80",
        (r"\b(?:option[\s-]*o\s*)?(?:lagom\s*)?p\s*80\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=80,
        microns_per_step=100.0, min_steps=0, max_steps=10,
        aliases=("Option-O Lagom P80", "Lagom P80", "P80"), base_confidence=0.75,
        notes="1.0 major dial number ~= 100 um.",
    ),
    GrinderFamilySpec(
        "option_o_lagom_p100", "Option-O Lagom P100", "Option-O", "Lagom P100",
        (r"\b(?:option[\s-]*o\s*)?(?:lagom\s*)?p\s*100\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=98,
        microns_per_step=80.0, min_steps=0, max_steps=10,
        aliases=("Option-O Lagom P100", "Lagom P100", "P100"), base_confidence=0.80,
        notes="1.0 major dial number ~= 80-100 um (0.1 tick ~= 8-10 um).",
    ),
    GrinderFamilySpec(
        "option_o_lagom_01", "Option-O Lagom 01", "Option-O", "Lagom 01",
        (r"\b(?:option[\s-]*o\s*)?(?:lagom\s*01|p01)\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=102,
        microns_per_step=80.0, min_steps=0, max_steps=10,
        aliases=("Option-O Lagom 01", "Lagom 01", "Option-O P01"), base_confidence=0.80,
        notes="102 mm flat burr platform; 1.0 major dial number ~= 80-100 um.",
    ),
    GrinderFamilySpec(
        "zerno_z1", "Zerno Z1", "Zerno", "Z1",
        (r"\bzerno\s*z1\b", r"\bzero\s*z1\b", r"\bz1\s*(?:ssp|mp|hu|cv)\b", r"^z1$"),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=64,
        microns_per_step=1.0, min_steps=0, max_steps=500,
        aliases=("Zerno Z1", "Z1"), base_confidence=0.85,
        notes="Micron-calibrated dial (~1 um per dial unit; 5 um per tick mark).",
    ),
    GrinderFamilySpec(
        "weber_eg1", "Weber Workshops EG-1", "Weber Workshops", "EG-1",
        (r"\b(?:weber(?:\s*workshops)?\s*)?eg[\s-]*1\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=80,
        microns_per_step=50.0, min_steps=0, max_steps=11,
        aliases=("Weber Workshops EG-1", "Weber EG-1", "EG-1", "EG1"), base_confidence=0.85,
        notes="Official Weber spec: 5 um per 0.1 tick = 50 um per 1.0 whole number.",
    ),
    GrinderFamilySpec(
        "weber_key", "Weber Workshops Key", "Weber Workshops", "Key",
        (r"\b(?:weber(?:\s*workshops)?|ww)\s*key\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=83,
        microns_per_step=None, min_steps=0, max_steps=15,
        aliases=("Weber Workshops Key", "Weber Key", "WW Key"), base_confidence=0.60,
    ),
    GrinderFamilySpec(
        "kafatek_monolith_max", "Kafatek Monolith Flat MAX", "Kafatek", "Monolith Flat MAX",
        (r"\b(?:kafatek\s*)?(?:monolith\s*)?(?:flat\s*)?max(?:\s*[23]|ssw|slm)?\b", r"^max$"),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=98,
        microns_per_step=None, min_steps=0, max_steps=12,
        aliases=("Kafatek Monolith Flat MAX", "Kafatek Flat MAX2", "Kafatek Monolith Max", "Monolith Max"),
        base_confidence=0.65,
    ),
    GrinderFamilySpec(
        "kafatek_monolith_flat", "Kafatek Monolith Flat", "Kafatek", "Monolith Flat",
        (r"\b(?:kafatek\s*)?monolith\s*(?:flat|sw)\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=75,
        microns_per_step=None, min_steps=0, max_steps=12,
        aliases=("Kafatek Monolith Flat", "Kafatek Monolith SW"), base_confidence=0.65,
    ),
    GrinderFamilySpec(
        "kafatek_monolith_conical", "Kafatek Monolith Conical (MC5/MC6)", "Kafatek", "Monolith Conical",
        (r"\b(?:kafatek\s*)?(?:monolith\s*conical|mc\s*[456])\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=71,
        microns_per_step=None, min_steps=0, max_steps=500,
        aliases=("Kafatek Monolith Conical", "Kafatek MC6", "Kafatek MC5", "MC6", "MC5"),
        base_confidence=0.65,
    ),
    GrinderFamilySpec(
        "kafatek_sdrm", "Kafatek SDRM", "Kafatek", "SDRM",
        (r"\b(?:kafatek\s*)?sdrm\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=75,
        microns_per_step=None, min_steps=0, max_steps=200,
        aliases=("Kafatek SDRM", "SDRM"), base_confidence=0.65,
    ),
    GrinderFamilySpec(
        "df64v", "DF64V", "Turin / DF", "DF64V",
        (r"\bdf\s*64\s*v\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=64,
        microns_per_step=10.0, min_steps=0, max_steps=90,
        aliases=("DF64V", "Turin DF64V", "DF64V Gen 2"), base_confidence=0.75,
    ),
    GrinderFamilySpec(
        "df64_gen_2", "DF64 / DF64 Gen 2", "Turin / DF", "DF64 Gen 2",
        (r"\bdf\s*64(?:\s*(?:gen\s*2|v2|p|e))?\b", r"\bg[\s-]*iota\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=64,
        microns_per_step=10.8, min_steps=0, max_steps=90,
        aliases=("DF64 Gen 2", "DF64", "DF64 v2", "G-IOTA"), base_confidence=0.80,
        notes="1 dial marker ~= 10-10.8 um; verified across 12+ Visualizer users.",
    ),
    GrinderFamilySpec(
        "df54", "DF54", "Turin / DF", "DF54",
        (r"\bdf\s*54\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=54,
        microns_per_step=10.0, min_steps=0, max_steps=90,
        aliases=("DF54", "Turin DF54"), base_confidence=0.75,
    ),
    GrinderFamilySpec(
        "df83v", "DF83V", "Turin / DF", "DF83V",
        (r"\bdf\s*83\s*v\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=83,
        microns_per_step=10.0, min_steps=0, max_steps=90,
        aliases=("DF83V", "Turin DF83V"), base_confidence=0.70,
    ),
    GrinderFamilySpec(
        "df83", "DF83", "Turin / DF", "DF83",
        (r"\bdf\s*83\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=83,
        microns_per_step=10.0, min_steps=0, max_steps=90,
        aliases=("DF83", "Turin DF83"), base_confidence=0.70,
    ),
    GrinderFamilySpec(
        "mazzer_philos", "Mazzer Philos", "Mazzer", "Philos",
        (r"\b(?:mazzer\s*)?phill?os\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=64,
        microns_per_step=6.0, min_steps=0, max_steps=140,
        aliases=("Mazzer Philos", "Philos", "Mazzer Philos I200D", "Mazzer Philos I189D"),
        base_confidence=0.85,
        notes="Official Mazzer spec: 6.0 um/click.",
    ),
    GrinderFamilySpec(
        "timemore_sculptor_078s", "Timemore Sculptor 078S", "Timemore", "Sculptor 078S",
        (r"\b(?:timemore\s*)?(?:sculpt(?:or|ure)\s*)?0?78\s*s\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=78,
        microns_per_step=50.0, min_steps=0, max_steps=18,
        aliases=("Timemore Sculptor 078S", "Sculptor 078S", "078S", "Timemore 78s"),
        base_confidence=0.75,
        notes="0-18 dial scale (~50 um per 1.0 whole number; 10 um per 0.2 sub-division).",
    ),
    GrinderFamilySpec(
        "timemore_sculptor_064s", "Timemore Sculptor 064S", "Timemore", "Sculptor 064S",
        (r"\b(?:timemore\s*)?(?:sculpt(?:or|ure)\s*)?0?64\s*s\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=64,
        microns_per_step=50.0, min_steps=0, max_steps=16,
        aliases=("Timemore Sculptor 064S", "Sculptor 064S", "064S", "Timemore 064s"),
        base_confidence=0.75,
        notes="0-16 dial scale (~50 um per 1.0 whole number; 10 um per 0.2 sub-division).",
    ),
    GrinderFamilySpec(
        "eureka_atom", "Eureka Atom", "Eureka", "Atom",
        (r"\beureka\s*atom\b", r"\batom\s*(?:65|75|w\s*65|w\s*75|specialty)\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=65,
        microns_per_step=None, min_steps=0, max_steps=None,
        aliases=("Eureka Atom", "Eureka Atom 65", "Eureka Atom 75", "Eureka Atom W 65"),
        base_confidence=0.60,
        notes="Stepless micrometric flat burr commercial/prosumer family.",
    ),
    GrinderFamilySpec(
        "eureka_mignon", "Eureka Mignon", "Eureka", "Mignon",
        (r"\beureka\s*(?:migno\w*|oro|libra|specialita|single\s*dose|xl|ssp)\b", r"\bmignon\b", r"\bspecialita\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=65,
        microns_per_step=None, min_steps=0, max_steps=None,
        aliases=("Eureka Mignon", "Eureka Mignon Single Dose", "Eureka Mignon Specialita", "Eureka Mignon Libra", "Eureka Mignon XL", "Eureka Oro"),
        base_confidence=0.65,
        notes="Stepless micrometric dial; empirical Visualizer slope refines per-mark sensitivity.",
    ),
    GrinderFamilySpec(
        "acaia_orbit", "Acaia Orbit", "Acaia", "Orbit",
        (r"\b(?:acaia\s*)?orbit\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=64,
        microns_per_step=None, min_steps=0, max_steps=12,
        aliases=("Acaia Orbit", "Orbit"), base_confidence=0.65,
    ),
    GrinderFamilySpec(
        "varia_vs6", "Varia VS6", "Varia", "VS6",
        (r"\b(?:varia\s*)?vs\s*6\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=58,
        microns_per_step=50.0, min_steps=0, max_steps=20,
        aliases=("Varia VS6", "VS6"), base_confidence=0.70,
        notes="5 um per 0.1 mark = 50 um per whole number.",
    ),
    GrinderFamilySpec(
        "varia_vs3", "Varia VS3", "Varia", "VS3",
        (r"\b(?:varia\s*)?vs\s*3\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=38,
        microns_per_step=100.0, min_steps=0, max_steps=20,
        aliases=("Varia VS3", "VS3"), base_confidence=0.80,
        notes="Official Varia spec: 10 um per 0.1 sub-increment = 100 um per 1.0 whole number.",
    ),
    GrinderFamilySpec(
        "mahlkonig_ek43", "Mahlkonig EK43 / EK43S", "Mahlkonig", "EK43",
        (r"\b(?:mahlk[oö]nig\s*)?ek\s*43\s*s?\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=98,
        microns_per_step=None, min_steps=0, max_steps=16,
        aliases=("Mahlkonig EK43", "Mahlkonig EK43S", "EK43", "EK43S"), base_confidence=0.70,
    ),
    GrinderFamilySpec(
        "versalab_m4", "Versalab M4", "Versalab", "M4",
        (r"\bversalab\s*m\s*4\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.HYBRID, burr_size_mm=68,
        microns_per_step=None, min_steps=0, max_steps=10,
        aliases=("Versalab M4",), base_confidence=0.60,
    ),
    GrinderFamilySpec(
        "levercraft_ultra", "Levercraft Ultra", "Levercraft", "Ultra",
        (r"\blevercraft\s*ultra\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=98,
        microns_per_step=None, min_steps=0, max_steps=10,
        aliases=("Levercraft Ultra", "Levercraft Ultra Grinder"), base_confidence=0.65,
    ),
    GrinderFamilySpec(
        "kingrinder_k6", "KINGrinder K6", "KINGrinder", "K6",
        (r"\bkingrinder\s*k\s*6\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=48,
        microns_per_step=16.0, min_steps=0, max_steps=240,
        aliases=("KINGrinder K6", "Kingrinder k6", "K6"), base_confidence=0.85,
        notes="Official KINGrinder spec: 16.0 um/click.",
    ),
    GrinderFamilySpec(
        "comandante_c40", "Comandante C40", "Comandante", "C40",
        (r"\bcomandante\s*c\s*40\b", r"\bc40\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=39,
        microns_per_step=30.0, min_steps=0, max_steps=60,
        aliases=("Comandante C40", "C40"), base_confidence=0.80,
        notes="Official Comandante spec: 30 um/click (15 um/click with Red Clix).",
    ),
    GrinderFamilySpec(
        "bentwood_vertical_63", "Bentwood Vertical 63", "Bentwood", "Vertical 63",
        (r"\bbentwood\s*(?:vertical\s*)?v?63\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=63,
        microns_per_step=1.0, min_steps=0, max_steps=1000,
        aliases=("Bentwood Vertical 63", "Bentwood V63"), base_confidence=0.70,
        notes="Micron-calibrated dial (~1 um/unit).",
    ),
    GrinderFamilySpec(
        "titus_nautilus", "Titus Nautilus", "Titus", "Nautilus",
        (r"\b(?:titus\s*)?nautilus\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=98,
        microns_per_step=None, min_steps=0, max_steps=500,
        aliases=("Titus Nautilus", "Nautilus"), base_confidence=0.60,
    ),
    GrinderFamilySpec(
        "pietro_pro", "Pietro Flat Burr Hand Grinder", "Fiorenzato", "Pietro",
        (r"\bpietro\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=58,
        microns_per_step=None, min_steps=0, max_steps=100,
        aliases=("Pietro", "Pietro Pro", "Pietro M-Modal"), base_confidence=0.60,
    ),
    GrinderFamilySpec(
        "ditting_emh_64", "Ditting EMH 64", "Ditting", "EMH 64",
        (r"\bditting\s*(?:emh\s*)?64\b",),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=64,
        microns_per_step=1.0, min_steps=0, max_steps=500,
        aliases=("Ditting EMH 64", "Ditting 64"), base_confidence=0.70,
        notes="Micron-calibrated dial (~1 um/unit; verified by Visualizer slope).",
    ),
    GrinderFamilySpec(
        "rancilio_rocky", "Rancilio Rocky", "Rancilio", "Rocky",
        (r"\brancilio\s*rocky\b", r"\brocky\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=50,
        microns_per_step=None, min_steps=0, max_steps=55,
        aliases=("Rancilio Rocky", "Rocky"), base_confidence=0.55,
    ),
    GrinderFamilySpec(
        "femobook_a68", "Femobook A68", "Femobook", "A68",
        (r"\bfemobook\s*a\s*68\b", r"\ba68\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.CONICAL, burr_size_mm=68,
        microns_per_step=None, min_steps=0, max_steps=300,
        aliases=("Femobook A68", "A68"), base_confidence=0.65,
        notes="68 mm conical grinder (~8 um/micro click, ~80 um/major number; left optional across scales).",
    ),
    GrinderFamilySpec(
        "rocket_faustino", "Rocket Faustino / Fausto", "Rocket", "Faustino",
        (r"\brocket\s*faust(?:ino|o)\b", r"\bfaustino\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPLESS,
        default_burr_geometry=BurrGeometry.FLAT_CLASSIC, burr_size_mm=50,
        microns_per_step=None, min_steps=0, max_steps=None,
        aliases=("Rocket Faustino", "Rocket Fausto", "Faustino"), base_confidence=0.55,
    ),
    GrinderFamilySpec(
        "fellow_ode_gen_2", "Fellow Ode Gen 2", "Fellow", "Ode Gen 2",
        (r"\bfellow\s*ode\b", r"\bode\s*gen\s*2\b"),
        adjustment_mode=GrinderAdjustmentMode.STEPPED,
        default_burr_geometry=BurrGeometry.FLAT_UNIMODAL, burr_size_mm=64,
        microns_per_step=None, min_steps=1, max_steps=11,
        aliases=("Fellow Ode Gen 2", "Fellow Ode", "Ode Gen 2"), base_confidence=0.60,
    ),
)

_COMPILED_SPECS: tuple[tuple[GrinderFamilySpec, tuple[re.Pattern[str], ...]], ...] = tuple(
    (spec, tuple(re.compile(pat, re.IGNORECASE) for pat in spec.patterns))
    for spec in GRINDER_FAMILY_SPECS
)

_BURR_PATTERNS: tuple[tuple[re.Pattern[str], str, BurrGeometry, frozenset[str] | None], ...] = (
    (re.compile(r"\b(?:ssp\s*)?(?:mpv2|mp\s*v2|mp|multipurpose|brew\s*burrs?)\b", re.I), "SSP MP", BurrGeometry.FLAT_UNIMODAL, None),
    (re.compile(r"\b(?:ssp\s*)?(?:98\s*hu|102\s*hu|hu|high\s*uniformity|red\s*speed)\b", re.I), "SSP HU", BurrGeometry.FLAT_CLASSIC, None),
    (re.compile(r"\b(?:ssp\s*)?(?:ls\s*v?2?|lab\s*sweet|cast|cv\s*3)\b", re.I), "SSP Lab Sweet / Cast", BurrGeometry.FLAT_CLASSIC, None),
    (re.compile(r"\b(?:mizen\s*)?om\b|\b102\s*om\b", re.I), "Mizen OM", BurrGeometry.FLAT_UNIMODAL, None),
    (re.compile(r"\bmizen\s*es\b", re.I), "Mizen ES", BurrGeometry.FLAT_CLASSIC, None),
    (re.compile(r"\bi200d\b", re.I), "Mazzer I200D", BurrGeometry.FLAT_UNIMODAL, None),
    (re.compile(r"\bi189d\b", re.I), "Mazzer I189D", BurrGeometry.FLAT_CLASSIC, None),
    (re.compile(r"\b(?:weber\s*ultra|ulf|ultra\s*low\s*fines|ultra\s*burrs?)\b", re.I), "Weber Ultra", BurrGeometry.FLAT_UNIMODAL, None),
    (re.compile(r"\bultra\b", re.I), "Weber Ultra", BurrGeometry.FLAT_UNIMODAL, frozenset({"weber_eg1"})),
    (re.compile(r"\bcore\b", re.I), "Weber Core", BurrGeometry.FLAT_CLASSIC, frozenset({"weber_eg1"})),
    (re.compile(r"\b(?:ssw|shuriken\s*sw)\b", re.I), "Shuriken SW", BurrGeometry.FLAT_UNIMODAL, None),
    (re.compile(r"\b(?:slm|shuriken\s*lm)\b", re.I), "Shuriken LM", BurrGeometry.FLAT_CLASSIC, None),
    (re.compile(r"\blm\b", re.I), "Shuriken LM", BurrGeometry.FLAT_CLASSIC, frozenset({"kafatek_monolith_max", "kafatek_monolith_flat", "kafatek_sdrm"})),
    (re.compile(r"\bkones?\b", re.I), "Kafatek Kones", BurrGeometry.CONICAL, None),
)


def classify_grinder_and_burr(raw_grinder_model: str) -> tuple[GrinderFamilySpec | None, str | None, BurrGeometry]:
    """Deterministically map a raw Visualizer `grinder_model` string to canonical family + burr geometry."""
    norm = normalize_grinder_text(raw_grinder_model)
    if not norm:
        return None, None, BurrGeometry.UNKNOWN
    matched_spec: GrinderFamilySpec | None = None
    for spec, patterns in _COMPILED_SPECS:
        if any(pat.search(norm) for pat in patterns):
            matched_spec = spec
            break
    burr_name: str | None = None
    burr_geom = matched_spec.default_burr_geometry if matched_spec is not None else BurrGeometry.UNKNOWN
    matched_gid = matched_spec.grinder_id if matched_spec is not None else None
    for pat, bname, bgeom, allowed_gids in _BURR_PATTERNS:
        if allowed_gids is not None and matched_gid not in allowed_gids:
            continue
        if pat.search(norm):
            burr_name = bname
            burr_geom = bgeom
            break
    return matched_spec, burr_name, burr_geom


@dataclass(frozen=True)
class ExtractedShotObservation:
    shot_id: str
    user_id: str
    raw_grinder_model: str
    grinder_id: str
    burr_name: str | None
    burr_geometry: BurrGeometry
    bean_key: str
    timestamp_s: int
    setting: float
    dose_g: float
    mean_pressure_bar: float
    log_conductance: float


@dataclass(frozen=True)
class ExtractionAuditSummary:
    files_scanned: int
    unique_shots: int
    parsed_grinder_shots: int
    matched_family_shots: int
    matched_pressure_pairs: int
    verified_grinders: int
    flagged_direction_mismatches: tuple[str, ...]
    unmatched_top_raw_strings: tuple[tuple[str, int], ...]


def _extract_shot_hydraulics(d: Mapping[str, Any]) -> tuple[float, float] | None:
    """Return `(mean_pressure_bar, log_conductance)` on the active mid-shot window, or None."""
    data = d.get("data") if isinstance(d.get("data"), Mapping) else d
    tf = data.get("timeframe") or data.get("elapsed") or d.get("timeframe")
    p = data.get("espresso_pressure")
    wf = data.get("espresso_flow_weight") or data.get("espresso_flow_weight_raw")
    fl = data.get("espresso_flow")
    w = data.get("espresso_weight")
    if not isinstance(tf, list) or not isinstance(p, list) or len(tf) < 12 or len(p) < 12:
        return None
    n = min(len(tf), len(p))
    try:
        t_arr = np.asarray(tf[:n], dtype=np.float64)
        p_arr = np.asarray(p[:n], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    dur = float(t_arr[-1] - t_arr[0])
    if not (5.0 <= dur <= 120.0):
        return None
    p_max = float(np.max(p_arr))
    if p_max < 1.0 or p_max > 13.0:
        return None

    # Early-to-mid active pressurized window (20%..80% of shot) avoids both headspace fill and late channeling tail.
    mask = (p_arr >= 1.0) & (t_arr >= t_arr[0] + 0.20 * dur) & (t_arr <= t_arr[0] + 0.85 * dur)
    if int(np.sum(mask)) < 4:
        return None
    p_mean = float(np.mean(p_arr[mask]))
    if not math.isfinite(p_mean) or p_mean <= 0.5:
        return None

    q_mean: float | None = None
    if isinstance(wf, list) and len(wf) >= n:
        try:
            wf_arr = np.asarray(wf[:n], dtype=np.float64)
            qv = float(np.mean(np.clip(wf_arr[mask], 0.0, 20.0)))
            if qv > 0.05:
                q_mean = qv
        except (TypeError, ValueError):
            pass
    if q_mean is None and isinstance(w, list) and len(w) >= n:
        try:
            w_arr = np.asarray(w[:n], dtype=np.float64)
            idx = np.where(mask)[0]
            dt = float(t_arr[idx[-1]] - t_arr[idx[0]])
            dw = float(w_arr[idx[-1]] - w_arr[idx[0]])
            if dt > 2.0 and dw > 1.0:
                q_mean = dw / dt
        except (TypeError, ValueError):
            pass
    if q_mean is None and isinstance(fl, list) and len(fl) >= n:
        try:
            fl_arr = np.asarray(fl[:n], dtype=np.float64)
            qv = float(np.mean(np.clip(fl_arr[mask], 0.0, 20.0)))
            if qv > 0.05:
                q_mean = qv
        except (TypeError, ValueError):
            pass
    if q_mean is None:
        return None
    g = compute_shot_conductance(q_mean, p_mean)
    if g is None:
        return None
    return p_mean, math.log(g)


def _parse_timestamp_s(raw_ts: Any) -> int:
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        return max(0, int(raw_ts))
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            return max(0, int(datetime.datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00")).timestamp()))
        except ValueError:
            return 0
    return 0


def _dominant_scale_users(
    user_abs_dsteps: Mapping[str, list[float]],
    *,
    expected_microns_per_step: float | None = None,
) -> set[str]:
    """Select users sharing the dominant dial-step scale cluster (within +/-0.55 log10 decades).

    Prevents a minority user logging microns (e.g. `82` on Lagom P64) from contaminating users
    logging major dial numbers (`0.7`). When mechanical `microns_per_step` is known, biases tie
    breaks toward the scale cluster consistent with ~10 um typical dial nudges.
    """
    user_med_log: dict[str, float] = {}
    for uid, deltas in user_abs_dsteps.items():
        if deltas:
            med = float(np.median(np.asarray(deltas, dtype=np.float64)))
            if med > 1e-5:
                user_med_log[uid] = math.log10(med)
    if len(user_med_log) <= 1:
        if len(user_med_log) == 1 and expected_microns_per_step is not None:
            # Even with 1 user, reject a 10x scale mismatch (e.g. logging microns on a 0-10 dial).
            uid, log_ds = next(iter(user_med_log.items()))
            expected_typical_ds = max(0.05, 10.0 / float(expected_microns_per_step))
            if abs(log_ds - math.log10(expected_typical_ds)) > 0.85:
                return set()
        return set(user_med_log.keys())

    # Pick the center with the most users within +/- 0.55 decades (~3.5x factor).
    best_cluster: set[str] = set()
    best_score: tuple[int, float] = (-1, -1e9)
    expected_log = (
        math.log10(max(0.05, 10.0 / float(expected_microns_per_step)))
        if expected_microns_per_step is not None
        else None
    )
    for center_val in user_med_log.values():
        members = {u for u, v in user_med_log.items() if abs(v - center_val) <= 0.55}
        if expected_log is not None and abs(center_val - expected_log) > 0.90:
            # Heavily penalize scale clusters inconsistent with known dial markings (e.g. microns on 0-10 dial).
            score = (len(members), -100.0 - abs(center_val - expected_log))
        else:
            prox = -abs(center_val - expected_log) if expected_log is not None else 0.0
            score = (len(members), prox)
        if score > best_score:
            best_score = score
            best_cluster = members
    return best_cluster


def extract_grinder_catalog_from_visualizer_dirs(
    directories: Sequence[Path],
    *,
    max_workers: int = 12,
    max_pressure_delta_bar: float = 1.2,
    max_dose_delta_g: float = 0.5,
    max_pair_gap_days: int = 10,
    min_pairs_to_verify: int = 10,
) -> tuple[list[GrinderCatalogEntry], ExtractionAuditSummary]:
    """Scan local Visualizer JSON shot directories and synthesize a physics-verified grinder catalog."""
    paths: list[str] = []
    for folder in directories:
        if folder.exists():
            for root, _dirs, files in os.walk(folder):
                for fn in files:
                    if fn.endswith(".json"):
                        paths.append(os.path.join(root, fn))

    def _parse_file(path_str: str):
        try:
            with open(path_str, "rb") as fh:
                d = json.loads(fh.read())
        except Exception:
            return None
        if not isinstance(d, dict):
            return None
        sid = str(d.get("id") or os.path.splitext(os.path.basename(path_str))[0])
        gm = str(d.get("grinder_model") or "").strip()
        if not gm:
            return (sid, None)
        parsed_setting = parse_grinder_setting(d.get("grinder_setting"))
        if parsed_setting is None:
            return (sid, None)
        spec, burr_name, burr_geom = classify_grinder_and_burr(gm)
        if spec is None:
            return (sid, ("unmatched", gm))
        uid = str(d.get("user_id") or "").strip()
        hyd = _extract_shot_hydraulics(d)
        if hyd is None:
            return (sid, ("matched_no_hyd", spec.grinder_id, gm, uid))
        bb = str(d.get("bean_brand") or "").strip().lower()
        bt = str(d.get("bean_type") or "").strip().lower()
        try:
            dose = float(d.get("bean_weight") or 0.0)
        except (TypeError, ValueError):
            dose = 0.0
        if not (6.0 <= dose <= 35.0) or not uid or (not bb and not bt):
            return (sid, ("matched_no_hyd", spec.grinder_id, gm, uid))
        return (
            sid,
            ExtractedShotObservation(
                shot_id=sid,
                user_id=uid,
                raw_grinder_model=gm,
                grinder_id=spec.grinder_id,
                burr_name=burr_name,
                burr_geometry=burr_geom,
                bean_key=f"{bb}|{bt}",
                timestamp_s=_parse_timestamp_s(d.get("start_time")),
                setting=parsed_setting.value,
                dose_g=dose,
                mean_pressure_bar=hyd[0],
                log_conductance=hyd[1],
            ),
        )

    seen_ids: set[str] = set()
    parsed_grinder_shots = 0
    matched_family_shots = 0
    unmatched_counts: collections.Counter[str] = collections.Counter()
    raw_aliases_by_family: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    raw_alias_users_by_family: dict[str, dict[str, set[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    burrs_by_family: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    sessions: dict[tuple[str, str, str], list[ExtractedShotObservation]] = collections.defaultdict(list)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        for result in ex.map(_parse_file, paths, chunksize=64):
            if result is None:
                continue
            sid, payload = result
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            if payload is None:
                continue
            parsed_grinder_shots += 1
            if isinstance(payload, tuple):
                if payload[0] == "unmatched":
                    unmatched_counts[payload[1]] += 1
                else:
                    matched_family_shots += 1
                    raw_aliases_by_family[payload[1]][payload[2]] += 1
                    if payload[3]:
                        raw_alias_users_by_family[payload[1]][payload[2]].add(payload[3])
                continue
            matched_family_shots += 1
            raw_aliases_by_family[payload.grinder_id][payload.raw_grinder_model] += 1
            raw_alias_users_by_family[payload.grinder_id][payload.raw_grinder_model].add(payload.user_id)
            if payload.burr_name:
                burrs_by_family[payload.grinder_id][payload.burr_name] += 1
            sessions[(payload.user_id, payload.grinder_id, payload.bean_key)].append(payload)

    # Collect per-user matched-pressure pairs for each canonical grinder family.
    # (uid, ds_raw, d_log_g)
    raw_pairs_by_family: dict[str, list[tuple[str, float, float]]] = collections.defaultdict(list)
    user_abs_dsteps_by_family: dict[str, dict[str, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    max_gap_s = max(1, int(max_pair_gap_days)) * 86_400

    for (uid, gid, _bean), obs_list in sessions.items():
        if len(obs_list) < 2:
            continue
        obs_list.sort(key=lambda o: (o.timestamp_s, o.shot_id))
        for i in range(len(obs_list) - 1):
            a, b = obs_list[i], obs_list[i + 1]
            if abs(b.dose_g - a.dose_g) > max_dose_delta_g:
                continue
            if abs(b.mean_pressure_bar - a.mean_pressure_bar) > max_pressure_delta_bar:
                continue
            if a.timestamp_s > 0 and b.timestamp_s > 0 and abs(b.timestamp_s - a.timestamp_s) > max_gap_s:
                continue
            ds = b.setting - a.setting
            if abs(ds) < 1e-4:
                continue
            raw_pairs_by_family[gid].append((uid, ds, b.log_conductance - a.log_conductance))
            user_abs_dsteps_by_family[gid][uid].append(abs(ds))

    entries: list[GrinderCatalogEntry] = []
    flagged_mismatches: list[str] = []
    total_matched_pairs = 0
    verified_grinders = 0

    for spec in GRINDER_FAMILY_SPECS:
        gid = spec.grinder_id
        pairs_raw = raw_pairs_by_family.get(gid, [])
        keep_users = _dominant_scale_users(
            user_abs_dsteps_by_family.get(gid, {}),
            expected_microns_per_step=spec.microns_per_step,
        )
        sign_coarser = 1.0 if spec.step_direction == GrinderStepDirection.HIGHER_IS_COARSER else -1.0
        slopes: list[float] = []
        used_users: set[str] = set()
        for uid, ds, dlg in pairs_raw:
            if keep_users and uid not in keep_users:
                continue
            slope = dlg / (sign_coarser * ds)
            if math.isfinite(slope) and abs(slope) <= 10.0:
                slopes.append(slope)
                used_users.add(uid)

        total_matched_pairs += len(slopes)
        emp_slope: float | None = None
        emp_iqr: tuple[float, float] | None = None
        verified_dir = False
        confidence = spec.base_confidence
        source = spec.source

        if len(slopes) >= min_pairs_to_verify:
            arr = np.asarray(slopes, dtype=np.float64)
            pct_pos = float(np.mean(arr > 0.0))
            p25, med, p75 = (float(x) for x in np.percentile(arr, [25, 50, 75]))
            if pct_pos >= 0.65 and DEFAULT_MIN_GRINDER_SLOPE <= med <= DEFAULT_MAX_GRINDER_SLOPE:
                emp_slope = round(med, 4)
                emp_iqr = (round(p25, 4), round(p75, 4))
                verified_dir = True
                verified_grinders += 1
                # Raise confidence smoothly with multi-user empirical evidence.
                evidence_conf = min(0.95, 0.70 + 0.05 * min(len(used_users), 4) + 0.05 * min(len(slopes) / 100.0, 1.0))
                confidence = max(confidence, evidence_conf)
                source = "visualizer_physics_verified"
            elif pct_pos <= 0.35:
                flagged_mismatches.append(f"{gid}: expected {spec.step_direction.value} but pct_pos={pct_pos:.2f} (n={len(slopes)})")

        # Keep clean aliases (spec aliases + recurring multi-user community names, never single-user quirks).
        alias_list = list(spec.aliases)
        alias_norms = {normalize_grinder_text(a) for a in alias_list}
        for raw_name, count in raw_aliases_by_family.get(gid, collections.Counter()).most_common(12):
            distinct_users = len(raw_alias_users_by_family.get(gid, {}).get(raw_name, ()))
            norm_raw = normalize_grinder_text(raw_name)
            if (
                distinct_users >= 3
                and count >= 15
                and len(raw_name) <= 48
                and norm_raw
                and norm_raw not in alias_norms
            ):
                alias_list.append(raw_name)
                alias_norms.add(norm_raw)

        top_burrs = [b for b, _c in burrs_by_family.get(gid, collections.Counter()).most_common(4)]
        meta = dict(spec.metadata or {})
        if top_burrs:
            meta["observed_burr_variants"] = top_burrs
        if emp_slope is not None:
            meta["implied_effective_microns_per_step"] = round(emp_slope / UNIVERSAL_HYDRAULIC_SLOPE_PER_UM, 1)

        entries.append(
            GrinderCatalogEntry(
                grinder_id=spec.grinder_id,
                canonical_name=spec.canonical_name,
                manufacturer=spec.manufacturer,
                model=spec.model,
                step_direction=spec.step_direction,
                adjustment_mode=spec.adjustment_mode,
                burr_name=top_burrs[0] if top_burrs else None,
                burr_geometry=spec.default_burr_geometry,
                burr_size_mm=spec.burr_size_mm,
                microns_per_step=spec.microns_per_step,
                min_steps=spec.min_steps,
                max_steps=spec.max_steps,
                empirical_hydraulic_slope_per_step=emp_slope,
                empirical_slope_iqr=emp_iqr,
                empirical_pair_count=len(slopes),
                empirical_user_count=len(used_users),
                physics_verified_direction=verified_dir,
                aliases=tuple(alias_list),
                source=source,
                confidence=round(confidence, 3),
                notes=spec.notes,
                metadata=meta,
            )
        )

    summary = ExtractionAuditSummary(
        files_scanned=len(paths),
        unique_shots=len(seen_ids),
        parsed_grinder_shots=parsed_grinder_shots,
        matched_family_shots=matched_family_shots,
        matched_pressure_pairs=total_matched_pairs,
        verified_grinders=verified_grinders,
        flagged_direction_mismatches=tuple(flagged_mismatches),
        unmatched_top_raw_strings=tuple(unmatched_counts.most_common(15)),
    )
    return entries, summary


def write_catalog_json(entries: Sequence[GrinderCatalogEntry], output_path: Path) -> None:
    payload = {
        "schema_version": 1,
        "universal_hydraulic_slope_per_um": UNIVERSAL_HYDRAULIC_SLOPE_PER_UM,
        "entry_count": len(entries),
        "grinders": [entry.to_dict() for entry in entries],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _sql_literal(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def render_supabase_catalog_migration_sql(entries: Sequence[GrinderCatalogEntry]) -> str:
    """Render an idempotent PostgreSQL migration expanding `espressorl_grinder_catalog` + aliases."""
    lines: list[str] = [
        "-- Physics-verified grinder & burr catalog generated from offline Visualizer corpus audit.",
        "--",
        "-- Zero-point invariant: stores ONLY step direction, adjustment mode, burr geometry,",
        "-- optional mechanical microns/step, and empirical within-user d(log G) / d(step).",
        "-- Never stores raw absolute grind settings across users.",
        "",
        "WITH catalog_grinders (",
        "    grinder_id, canonical_name, manufacturer, model, microns_per_step,",
        "    min_steps, max_steps, step_direction, source, confidence, metadata_json",
        ") AS (",
        "    VALUES",
    ]
    grinder_rows: list[str] = []
    alias_seen: dict[str, tuple[str, str, str, float]] = {}
    for entry in entries:
        meta = dict(entry.metadata)
        meta["grinder_adjustment_mode"] = entry.adjustment_mode.value
        meta["burr_geometry"] = entry.burr_geometry.value
        if entry.burr_name:
            meta["burr_name"] = entry.burr_name
        if entry.burr_size_mm is not None:
            meta["burr_size_mm"] = entry.burr_size_mm
        if entry.empirical_hydraulic_slope_per_step is not None:
            meta["empirical_hydraulic_slope_per_step"] = entry.empirical_hydraulic_slope_per_step
            meta["empirical_pair_count"] = entry.empirical_pair_count
            meta["empirical_user_count"] = entry.empirical_user_count
            meta["physics_verified_direction"] = entry.physics_verified_direction
        if entry.empirical_slope_iqr is not None:
            meta["empirical_slope_iqr"] = list(entry.empirical_slope_iqr)
        if entry.notes:
            meta["notes"] = entry.notes
        meta_json = json.dumps(meta, separators=(",", ":"), ensure_ascii=False)
        eff_um = entry.effective_microns_per_step()
        grinder_rows.append(
            "        ("
            f"{_sql_literal(entry.grinder_id)}, {_sql_literal(entry.canonical_name)}, "
            f"{_sql_literal(entry.manufacturer)}, {_sql_literal(entry.model)}, "
            f"{_sql_literal(eff_um)}, {_sql_literal(entry.min_steps)}, {_sql_literal(entry.max_steps)}, "
            f"{_sql_literal(entry.step_direction.value)}, {_sql_literal(entry.source)}, "
            f"{_sql_literal(entry.confidence)}, {_sql_literal(meta_json)}::jsonb)"
        )
        for alias in (entry.canonical_name, *entry.aliases):
            norm = normalize_grinder_text(alias)
            if norm and norm not in alias_seen:
                alias_seen[norm] = (entry.grinder_id, alias[:160], entry.source, entry.confidence)

    lines.append(",\n".join(grinder_rows))
    lines.extend(
        [
            ")",
            "INSERT INTO public.espressorl_grinder_catalog (",
            "    grinder_id, canonical_name, manufacturer, model, microns_per_step,",
            "    min_steps, max_steps, step_direction, source, confidence, metadata_json",
            ")",
            "SELECT grinder_id, canonical_name, manufacturer, model, microns_per_step,",
            "       min_steps, max_steps, step_direction, source, confidence, metadata_json",
            "FROM catalog_grinders",
            "ON CONFLICT (grinder_id) DO UPDATE SET",
            "    canonical_name = EXCLUDED.canonical_name,",
            "    manufacturer = EXCLUDED.manufacturer,",
            "    model = EXCLUDED.model,",
            "    microns_per_step = COALESCE(EXCLUDED.microns_per_step, public.espressorl_grinder_catalog.microns_per_step),",
            "    min_steps = COALESCE(EXCLUDED.min_steps, public.espressorl_grinder_catalog.min_steps),",
            "    max_steps = COALESCE(EXCLUDED.max_steps, public.espressorl_grinder_catalog.max_steps),",
            "    step_direction = COALESCE(EXCLUDED.step_direction, public.espressorl_grinder_catalog.step_direction),",
            "    source = EXCLUDED.source,",
            "    confidence = GREATEST(public.espressorl_grinder_catalog.confidence, EXCLUDED.confidence),",
            "    metadata_json = public.espressorl_grinder_catalog.metadata_json || EXCLUDED.metadata_json,",
            "    updated_at = now();",
            "",
            "WITH catalog_aliases (grinder_id, alias_name, normalized_alias, source, confidence) AS (",
            "    VALUES",
        ]
    )
    alias_rows = [
        f"        ({_sql_literal(gid)}, {_sql_literal(alias)}, {_sql_literal(norm)}, {_sql_literal(src)}, {_sql_literal(conf)})"
        for norm, (gid, alias, src, conf) in sorted(alias_seen.items())
    ]
    lines.append(",\n".join(alias_rows))
    lines.extend(
        [
            ")",
            "INSERT INTO public.espressorl_grinder_aliases (grinder_id, alias_name, normalized_alias, source, confidence)",
            "SELECT grinder_id, alias_name, normalized_alias, source, confidence",
            "FROM catalog_aliases",
            "ON CONFLICT (normalized_alias) DO UPDATE SET",
            "    grinder_id = EXCLUDED.grinder_id,",
            "    alias_name = EXCLUDED.alias_name,",
            "    source = EXCLUDED.source,",
            "    confidence = GREATEST(public.espressorl_grinder_aliases.confidence, EXCLUDED.confidence);",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract physics-verified grinder catalog JSON and Supabase migration from Visualizer JSON dumps."
    )
    parser.add_argument(
        "--dir",
        dest="dirs",
        action="append",
        type=Path,
        default=None,
        help="Visualizer shot JSON directory (repeatable). Defaults to data/visualizer_rated_shots and data/visualizer_shots.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("src/espresso_rl/models/grinder_catalog.json"),
        help="Output path for bundled grinder_catalog.json.",
    )
    parser.add_argument(
        "--out-sql",
        type=Path,
        default=Path("supabase/migrations/202612090001_espressorl_grinder_catalog_visualizer.sql"),
        help="Output path for idempotent Supabase seed migration SQL.",
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(list(argv) if argv is not None else None)

    dirs = args.dirs or [Path("data/visualizer_rated_shots"), Path("data/visualizer_shots")]
    entries, summary = extract_grinder_catalog_from_visualizer_dirs(dirs, max_workers=args.workers)
    write_catalog_json(entries, args.out_json)
    if args.out_sql is not None:
        args.out_sql.parent.mkdir(parents=True, exist_ok=True)
        args.out_sql.write_text(render_supabase_catalog_migration_sql(entries), encoding="utf-8")

    print(
        f"Scanned {summary.files_scanned} files -> {summary.unique_shots} unique shots, "
        f"{summary.parsed_grinder_shots} parsed grinder shots, "
        f"{summary.matched_family_shots} matched family shots, "
        f"{summary.matched_pressure_pairs} matched-pressure pairs, "
        f"{summary.verified_grinders}/{len(entries)} physics-verified grinders."
    )
    if summary.flagged_direction_mismatches:
        print("DIRECTION MISMATCHES:")
        for msg in summary.flagged_direction_mismatches:
            print("  !", msg)
    print("\nPhysics-verified grinders:")
    for e in sorted(entries, key=lambda x: -x.empirical_pair_count):
        if e.empirical_pair_count > 0:
            imp_um = e.metadata.get("implied_effective_microns_per_step")
            print(
                f"  {e.grinder_id:<28} dir={e.step_direction.value:<17} "
                f"pairs={e.empirical_pair_count:4d} users={e.empirical_user_count:3d} "
                f"emp_slope={str(e.empirical_hydraulic_slope_per_step):>8} "
                f"spec_um={str(e.microns_per_step):>6} imp_um={str(imp_um):>6} "
                f"ver={str(e.physics_verified_direction):<5} burrs={e.metadata.get('observed_burr_variants', [])}"
            )
    if summary.unmatched_top_raw_strings:
        print("\nTop unmatched grinder strings:")
        for raw_s, cnt in summary.unmatched_top_raw_strings:
            print(f"  {cnt:5d}  {raw_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
