from __future__ import annotations

import ast
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from espresso_rl.adapters.gaggimate_mqtt import GaggimateMQTTClient
from espresso_rl.adapters.json_grinder_catalog import BUNDLED_GRINDER_CATALOG_PATH, JsonGrinderCatalog
from espresso_rl.adapters.visualizer_grinder_extractor import (
    classify_grinder_and_burr,
    extract_grinder_catalog_from_visualizer_dirs,
    render_supabase_catalog_migration_sql,
    write_catalog_json,
)
from espresso_rl.application.grinder_warm_start import LocalGrinderWarmStartService
from espresso_rl.config import Config
from espresso_rl.domain.cpbo_hydraulic_prior import (
    DEFAULT_MAX_GRINDER_SLOPE,
    DEFAULT_MIN_GRINDER_SLOPE,
    DEFAULT_MONOTONIC_GRINDER_SLOPE,
    UNIVERSAL_HYDRAULIC_SLOPE_PER_UM,
    ConductanceObservation,
    MonotonicConductanceModel,
    prior_slope_from_microns,
)
from espresso_rl.domain.events import MachineStateEvent
from espresso_rl.domain.grinder_catalog import (
    BurrGeometry,
    GrinderCatalogEntry,
    normalize_grinder_text,
    parse_grinder_setting,
    resolve_grinder_hydraulic_slope,
)
from espresso_rl.domain.models import (
    FIXED_CADENCE_SAMPLE_INTERVAL_MS,
    PROFILE_SHAPE,
    FixedCadenceShotSequence,
    GrinderAdjustmentMode,
    GrinderCalibrationMode,
    GrinderStepDirection,
    MachineState,
    ShotRecord,
    ShotType,
)
from espresso_rl.main import grinder_catalog_search_url


class _InMemoryShotRepo:
    def __init__(self, records: list[ShotRecord]) -> None:
        self._records = list(records)

    def upsert(self, shot: ShotRecord) -> None:
        self._records.append(shot)

    def get(self, shot_id: str) -> ShotRecord | None:
        for rec in self._records:
            if rec.shot_id == shot_id:
                return rec
        return None

    def list_recent(self, install_id, machine_id, bean_context_id=None, limit=200, grinder_context_id=None):
        return self._records[-limit:]

    def list_machine_shots(self, install_id: str, machine_id: str, limit: int = 500) -> list[ShotRecord]:
        return [r for r in self._records if r.install_id == install_id and r.machine_id == machine_id][-limit:]


def _make_shot(
    shot_id: str,
    *,
    grinder_id: str,
    abs_step: float,
    mean_p: float,
    mean_q: float,
    microns_per_step: float = 10.0,
    calibration_mode: GrinderCalibrationMode = GrinderCalibrationMode.UNCALIBRATED,
    step_dir: GrinderStepDirection = GrinderStepDirection.HIGHER_IS_COARSER,
    dose_g: float = 18.0,
    timestamp: int = 1_700_000_000,
) -> ShotRecord:
    n = 24
    seq = FixedCadenceShotSequence(
        sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
        pressure_bar=np.full(n, mean_p, dtype=np.float32),
        pressure_target_bar=np.full(n, mean_p, dtype=np.float32),
        pump_flow_ml_s=np.full(n, mean_q, dtype=np.float32),
        pump_flow_target_ml_s=np.full(n, mean_q, dtype=np.float32),
        beverage_flow_g_s=np.full(n, mean_q, dtype=np.float32),
        weight_g=np.cumsum(np.full(n, mean_q * 0.25, dtype=np.float32)),
        temperature_c=np.full(n, 93.0, dtype=np.float32),
        temperature_target_c=np.full(n, 93.0, dtype=np.float32),
        pump_target_mode=np.ones(n, dtype=np.uint8),
        valve_open=np.ones(n, dtype=np.uint8),
    )
    prof = np.zeros(PROFILE_SHAPE, dtype=np.float32)
    prof[0] = mean_p
    prof[1] = mean_q
    return ShotRecord(
        shot_id=shot_id,
        timestamp=timestamp,
        install_id="inst_1",
        machine_id="gaggimate:aa11bb",
        machine_adapter="gaggimate",
        profile=prof,
        microns_per_step=microns_per_step,
        dose_in_g=dose_g,
        dose_target_g=dose_g,
        target_yield_g=36.0,
        relative_grind_steps_from_reference=0.0,
        current_absolute_step=abs_step,
        absolute_reference_step=abs_step,
        grinder_context_id=grinder_id,
        grinder_calibration_mode=calibration_mode,
        grinder_step_direction=step_dir,
        profile_id="classic_9bar",
        beverage_out_g=36.0,
        shot_time_s=28.0,
        fixed_cadence_sequence=seq,
        grind_observed=True,
        dose_observed=True,
        target_yield_observed=True,
        shot_type=ShotType.ESPRESSO,
    )


def _write_visualizer_shot(
    folder: Path,
    shot_id: str,
    *,
    user_id: str,
    grinder_model: str,
    grinder_setting: str,
    bean_brand: str = "TestRoaster",
    bean_type: str = "Ethiopia Washed",
    dose_g: float = 18.0,
    start_time: str = "2026-12-01T10:00:00.000Z",
    pressure_bar: float = 8.5,
    flow_g_s: float = 1.6,
) -> None:
    tf = [round(i * 0.5, 2) for i in range(60)]
    p = [pressure_bar] * 60
    wf = [flow_g_s] * 60
    payload = {
        "id": shot_id,
        "user_id": user_id,
        "grinder_model": grinder_model,
        "grinder_setting": grinder_setting,
        "bean_brand": bean_brand,
        "bean_type": bean_type,
        "bean_weight": str(dose_g),
        "start_time": start_time,
        "data": {
            "timeframe": tf,
            "espresso_pressure": p,
            "espresso_flow_weight": wf,
        },
    }
    (folder / f"{shot_id}.json").write_text(json.dumps(payload), encoding="utf-8")


class GrinderCatalogDomainTests(unittest.TestCase):
    def test_parse_grinder_setting_accepts_clean_and_annotated_formats(self) -> None:
        self.assertAlmostEqual(parse_grinder_setting("10.0").value, 10.0)  # type: ignore[union-attr]
        self.assertAlmostEqual(parse_grinder_setting(18.5).value, 18.5)  # type: ignore[union-attr]
        self.assertAlmostEqual(parse_grinder_setting("3,5").value, 3.5)  # type: ignore[union-attr]
        self.assertAlmostEqual(parse_grinder_setting(".5").value, 0.5)  # type: ignore[union-attr]
        self.assertAlmostEqual(parse_grinder_setting("-.1").value, -0.1)  # type: ignore[union-attr]

        nudge_plus = parse_grinder_setting("16+")
        self.assertIsNotNone(nudge_plus)
        self.assertAlmostEqual(nudge_plus.value, 16.0)  # type: ignore[union-attr]
        self.assertEqual(nudge_plus.nudge, "+")  # type: ignore[union-attr]

        rpm_space = parse_grinder_setting("290 400rpm")
        self.assertIsNotNone(rpm_space)
        self.assertAlmostEqual(rpm_space.value, 290.0)  # type: ignore[union-attr]
        self.assertEqual(rpm_space.rpm, 400)  # type: ignore[union-attr]

        rpm_slash = parse_grinder_setting("0.2/250rpm")
        self.assertIsNotNone(rpm_slash)
        self.assertAlmostEqual(rpm_slash.value, 0.2)  # type: ignore[union-attr]
        self.assertEqual(rpm_slash.rpm, 250)  # type: ignore[union-attr]

        rpm_at = parse_grinder_setting("4.4@800/ff")
        self.assertIsNotNone(rpm_at)
        self.assertAlmostEqual(rpm_at.value, 4.4)  # type: ignore[union-attr]
        self.assertEqual(rpm_at.rpm, 800)  # type: ignore[union-attr]

        sf = parse_grinder_setting("10.0 slowfeed")
        self.assertIsNotNone(sf)
        self.assertTrue(sf.slow_feed)  # type: ignore[union-attr]

    def test_parse_grinder_setting_rejects_ambiguous_and_invalid_inputs(self) -> None:
        for bad in (
            None,
            True,
            False,
            "",
            "   ",
            "0.8 / 3",
            "2-3",
            "1.4.2",
            "fine",
            "click 4",
            float("nan"),
            float("inf"),
            -float("inf"),
            100_000.0,
            "1" * 90,
        ):
            self.assertIsNone(parse_grinder_setting(bad), f"expected None for {bad!r}")

    def test_catalog_entry_zero_trust_bounds_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            GrinderCatalogEntry(grinder_id="", canonical_name="Bad", manufacturer="X", model="Y")
        with self.assertRaises(ValueError):
            GrinderCatalogEntry(
                grinder_id="bad_mps",
                canonical_name="Bad",
                manufacturer="X",
                model="Y",
                microns_per_step=0.01,
            )
        with self.assertRaises(ValueError):
            GrinderCatalogEntry(
                grinder_id="bad_slope",
                canonical_name="Bad",
                manufacturer="X",
                model="Y",
                empirical_hydraulic_slope_per_step=10.0,
            )
        with self.assertRaises(ValueError):
            GrinderCatalogEntry(
                grinder_id="bad_steps",
                canonical_name="Bad",
                manufacturer="X",
                model="Y",
                min_steps=50,
                max_steps=10,
            )

    def test_resolve_grinder_hydraulic_slope_priority_and_blank_microns(self) -> None:
        p64 = GrinderCatalogEntry(
            grinder_id="option_o_lagom_p64",
            canonical_name="Option-O Lagom P64",
            manufacturer="Option-O",
            model="Lagom P64",
            microns_per_step=100.0,
            empirical_hydraulic_slope_per_step=1.3053,
            empirical_pair_count=233,
            empirical_user_count=20,
            physics_verified_direction=True,
        )

        # 1. Local fitted slope ALWAYS overrides catalog and user microns.
        res_local = resolve_grinder_hydraulic_slope(
            local_fitted_slope=1.85,
            user_microns_per_step=100.0,
            catalog_entry=p64,
        )
        self.assertEqual(res_local.source, "local_fitted")
        self.assertAlmostEqual(res_local.slope, 1.85)

        # 2. Blank microns_per_step + catalog match -> uses empirical catalog slope cleanly!
        res_cat = resolve_grinder_hydraulic_slope(
            local_fitted_slope=None,
            user_microns_per_step=None,
            catalog_entry=p64,
        )
        self.assertEqual(res_cat.source, "catalog_empirical")
        self.assertAlmostEqual(res_cat.slope, 1.3053)

        # 3. User dials a completely different unit scale (e.g. 1 um microns on a 100 um P64) -> trust user's unit scale!
        res_scale_override = resolve_grinder_hydraulic_slope(
            local_fitted_slope=None,
            user_microns_per_step=1.0,
            catalog_entry=p64,
        )
        self.assertEqual(res_scale_override.source, "user_microns_per_step")
        self.assertAlmostEqual(res_scale_override.slope, UNIVERSAL_HYDRAULIC_SLOPE_PER_UM * 1.0, places=5)

        # 4. Completely unknown grinder + blank microns_per_step -> conservative default with wide std.
        res_blank = resolve_grinder_hydraulic_slope(
            local_fitted_slope=None,
            user_microns_per_step=None,
            catalog_entry=None,
        )
        self.assertEqual(res_blank.source, "uncalibrated_default")
        self.assertAlmostEqual(res_blank.slope, DEFAULT_MONOTONIC_GRINDER_SLOPE)
        self.assertGreaterEqual(res_blank.prior_slope_std, 0.25)

    def test_widened_monotonic_conductance_model_covers_zerno_to_lagom_p80(self) -> None:
        # 1 um/step dial (Zerno Z1 ~ 0.014) stays above DEFAULT_MIN_GRINDER_SLOPE (0.003).
        self.assertAlmostEqual(prior_slope_from_microns(1.0), 0.014, places=5)
        self.assertAlmostEqual(prior_slope_from_microns(None), DEFAULT_MONOTONIC_GRINDER_SLOPE)
        self.assertAlmostEqual(prior_slope_from_microns(float("nan")), DEFAULT_MONOTONIC_GRINDER_SLOPE)
        self.assertAlmostEqual(prior_slope_from_microns(-5.0), DEFAULT_MONOTONIC_GRINDER_SLOPE)

        # 100 um/step coarse dial (Lagom P64 ~ 1.40, P80 ~ 2.34) stays well below DEFAULT_MAX_GRINDER_SLOPE (4.0).
        obs_coarse = [
            ConductanceObservation(coarser_steps=0.0, dose_g=18.0, conductance=0.25),
            ConductanceObservation(coarser_steps=0.5, dose_g=18.0, conductance=0.25 * math.exp(0.5 * 2.2)),
            ConductanceObservation(coarser_steps=1.0, dose_g=18.0, conductance=0.25 * math.exp(1.0 * 2.2)),
        ]
        model = MonotonicConductanceModel.fit(obs_coarse, prior_slope=1.40, prior_slope_std=0.06)
        self.assertGreater(model.slope_a, 1.8)
        self.assertLessEqual(model.slope_a, DEFAULT_MAX_GRINDER_SLOPE)
        self.assertGreaterEqual(model.slope_a, DEFAULT_MIN_GRINDER_SLOPE)


class VisualizerExtractorAndCatalogAdapterTests(unittest.TestCase):
    def test_extractor_scale_clustering_zero_point_invariance_and_pressure_matching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Two Lagom P64 users with shifted dial zero points (user_a at 0.6..1.0, user_b at 3.2..3.6)
            # and true slope d(log G) / d(step) = 1.35 on matched-pressure shots.
            for idx, (step_a, step_b) in enumerate([(0.6, 3.2), (0.8, 3.4), (1.0, 3.6), (0.7, 3.3), (0.9, 3.5), (1.1, 3.7)]):
                ts = f"2026-12-0{idx + 1}T10:00:00.000Z"
                q_a = 0.8 * math.exp(1.35 * (step_a - 0.6))
                q_b = 0.7 * math.exp(1.35 * (step_b - 3.2))
                _write_visualizer_shot(
                    root, f"p64_a_{idx}", user_id="u_a", grinder_model="Lagom P64 Mizen ES",
                    grinder_setting=f"{step_a:.2f}", start_time=ts, pressure_bar=8.5, flow_g_s=q_a,
                )
                _write_visualizer_shot(
                    root, f"p64_b_{idx}", user_id="u_b", grinder_model="Option-O Lagom P64",
                    grinder_setting=f"{step_b:.2f}", start_time=ts, pressure_bar=8.5, flow_g_s=q_b,
                )

            # Contaminating minority user logging in microns (80 -> 100 -> 120) should be excluded by scale clustering!
            for idx, step_um in enumerate([80.0, 100.0, 120.0, 90.0]):
                _write_visualizer_shot(
                    root, f"p64_um_{idx}", user_id="u_microns", grinder_model="Lagom P64",
                    grinder_setting=f"{step_um:.1f}", start_time=f"2026-12-0{idx + 1}T11:00:00.000Z",
                    pressure_bar=8.5, flow_g_s=0.8 * math.exp(0.014 * (step_um - 80.0)),
                )

            # Pressure-mismatched pair (9 bar vs 2 bar) must be excluded.
            _write_visualizer_shot(
                root, "p64_pmis_0", user_id="u_pmis", grinder_model="Lagom P64",
                grinder_setting="0.8", start_time="2026-12-01T12:00:00.000Z", pressure_bar=9.0, flow_g_s=1.2,
            )
            _write_visualizer_shot(
                root, "p64_pmis_1", user_id="u_pmis", grinder_model="Lagom P64",
                grinder_setting="1.0", start_time="2026-12-02T12:00:00.000Z", pressure_bar=2.0, flow_g_s=0.2,
            )

            entries, summary = extract_grinder_catalog_from_visualizer_dirs([root], min_pairs_to_verify=8)
            by_id = {e.grinder_id: e for e in entries}
            p64 = by_id["option_o_lagom_p64"]

            self.assertTrue(p64.physics_verified_direction)
            self.assertIsNotNone(p64.empirical_hydraulic_slope_per_step)
            self.assertAlmostEqual(p64.empirical_hydraulic_slope_per_step, 1.35, delta=0.10)  # type: ignore[arg-type]
            self.assertEqual(p64.empirical_user_count, 2)
            self.assertEqual(summary.flagged_direction_mismatches, ())

            # Round-trip JSON + SQL must contain zero raw dial settings (like 3.7 or 120.0).
            out_json = root / "catalog.json"
            write_catalog_json(entries, out_json)
            loaded = JsonGrinderCatalog.load(out_json)
            self.assertEqual(len(loaded.list_entries()), len(entries))
            resolved = loaded.resolve_by_name("Lagom P64")
            self.assertIsNotNone(resolved)
            self.assertAlmostEqual(resolved.empirical_hydraulic_slope_per_step, 1.35, delta=0.10)  # type: ignore[union-attr]

            sql = render_supabase_catalog_migration_sql(entries)
            self.assertIn("INSERT INTO public.espressorl_grinder_catalog", sql)
            self.assertIn("ON CONFLICT (grinder_id) DO UPDATE", sql)
            self.assertIn("option_o_lagom_p64", sql)
            self.assertNotIn("3.7", sql)

    def test_extractor_flags_inverted_direction_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Feed inverted physics (higher setting -> MUCH LOWER flow) on a higher_is_coarser grinder.
            for idx, setting in enumerate([10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0]):
                _write_visualizer_shot(
                    root, f"inv_{idx}", user_id="u_inv", grinder_model="Niche Zero",
                    grinder_setting=f"{setting:.1f}", start_time=f"2026-12-{idx + 1:02d}T10:00:00.000Z",
                    pressure_bar=8.5, flow_g_s=max(0.15, 4.0 * math.exp(-0.14 * (setting - 10.0))),
                )
            entries, summary = extract_grinder_catalog_from_visualizer_dirs([root], min_pairs_to_verify=8)
            nz = next(e for e in entries if e.grinder_id == "niche_zero")
            self.assertFalse(nz.physics_verified_direction)
            self.assertIsNone(nz.empirical_hydraulic_slope_per_step)
            self.assertTrue(any("niche_zero" in msg for msg in summary.flagged_direction_mismatches))

    def test_burr_classifier_does_not_misclassify_levercraft_ultra_or_ditting_lm(self) -> None:
        spec_u, burr_u, geom_u = classify_grinder_and_burr("Levercraft Ultra")
        self.assertIsNotNone(spec_u)
        self.assertEqual(spec_u.grinder_id, "levercraft_ultra")  # type: ignore[union-attr]
        self.assertIsNone(burr_u)
        self.assertEqual(geom_u, BurrGeometry.FLAT_UNIMODAL)

        spec_eg, burr_eg, _ = classify_grinder_and_burr("Weber EG-1 Ultra")
        self.assertEqual(spec_eg.grinder_id, "weber_eg1")  # type: ignore[union-attr]
        self.assertEqual(burr_eg, "Weber Ultra")

        spec_dit, burr_dit, _ = classify_grinder_and_burr("Ditting 64 LM")
        self.assertEqual(spec_dit.grinder_id, "ditting_emh_64")  # type: ignore[union-attr]
        self.assertIsNone(burr_dit)

    def test_bundled_grinder_catalog_loads_and_matches_known_grinders(self) -> None:
        self.assertTrue(BUNDLED_GRINDER_CATALOG_PATH.exists())
        catalog = JsonGrinderCatalog.load()
        entries = catalog.list_entries()
        self.assertGreaterEqual(len(entries), 40)
        verified = [e for e in entries if e.physics_verified_direction]
        self.assertGreaterEqual(len(verified), 25)

        z1 = catalog.resolve_by_name("Zerno Z1")
        p64 = catalog.resolve_by_name("Lagom P64")
        nz = catalog.resolve_by_name("Niche Zero")
        self.assertIsNotNone(z1)
        self.assertIsNotNone(p64)
        self.assertIsNotNone(nz)
        self.assertLess(z1.effective_hydraulic_slope(), 0.05)  # type: ignore[union-attr]
        self.assertGreater(p64.effective_hydraulic_slope(), 0.8)  # type: ignore[union-attr]
        self.assertGreater(nz.effective_hydraulic_slope(), 0.08)  # type: ignore[union-attr]

        suggestions = catalog.search("lagom", limit=5)
        self.assertGreaterEqual(len(suggestions), 3)
        self.assertIn("microns_per_step", suggestions[0])
        self.assertIn("step_direction", suggestions[0])

    def test_json_catalog_adapter_rejects_missing_or_corrupt_files_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(len(JsonGrinderCatalog.load(root / "missing.json").list_entries()), 0)

            bad_json = root / "bad.json"
            bad_json.write_text("{not json", encoding="utf-8")
            self.assertEqual(len(JsonGrinderCatalog.load(bad_json).list_entries()), 0)

            bad_schema = root / "bad_schema.json"
            bad_schema.write_text(json.dumps({"schema_version": 99, "grinders": []}), encoding="utf-8")
            self.assertEqual(len(JsonGrinderCatalog.load(bad_schema).list_entries()), 0)

            partial = root / "partial.json"
            partial.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "grinders": [
                            {"grinder_id": "", "canonical_name": "Invalid"},
                            {
                                "grinder_id": "niche_zero",
                                "canonical_name": "Niche Zero",
                                "manufacturer": "Niche",
                                "model": "Zero",
                                "microns_per_step": 10.5,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loaded = JsonGrinderCatalog.load(partial)
            self.assertEqual(len(loaded.list_entries()), 1)
            self.assertEqual(loaded.list_entries()[0].grinder_id, "niche_zero")


class BlankMicronsAndWarmStartIntegrationTests(unittest.TestCase):
    def test_warm_start_service_uses_catalog_when_uncalibrated_and_local_overrides_catalog(self) -> None:
        catalog = JsonGrinderCatalog.load()
        shot1 = _make_shot(
            "s1",
            grinder_id="Option-O Lagom P64",
            abs_step=0.8,
            mean_p=8.5,
            mean_q=1.1,
            microns_per_step=10.0,  # nominal fallback placeholder
            calibration_mode=GrinderCalibrationMode.UNCALIBRATED,
        )
        repo = _InMemoryShotRepo([shot1])
        svc = LocalGrinderWarmStartService(repo, grinder_catalog=catalog)

        # On Shot 1 (only 1 local shot -> no local slope yet), UNCALIBRATED must NOT treat 10.0 placeholder
        # as calibrated; it should use the physics-verified Lagom P64 empirical slope (~1.305)!
        prior_shot1 = svc.resolve_hydraulic_prior_for_shot(shot1)
        self.assertGreater(prior_shot1.default_grinder_slope, 1.0)

        # Once >= 2 local shots establish this user's own grinder slope (~2.1), local MUST override catalog!
        shot2 = _make_shot(
            "s2",
            grinder_id="Option-O Lagom P64",
            abs_step=1.1,
            mean_p=8.5,
            mean_q=1.1 * math.exp(2.1 * 0.3),
            microns_per_step=10.0,
            calibration_mode=GrinderCalibrationMode.UNCALIBRATED,
            timestamp=1_700_000_500,
        )
        shot3 = _make_shot(
            "s3",
            grinder_id="Option-O Lagom P64",
            abs_step=1.3,
            mean_p=8.5,
            mean_q=1.1 * math.exp(2.1 * 0.5),
            microns_per_step=10.0,
            calibration_mode=GrinderCalibrationMode.UNCALIBRATED,
            timestamp=1_700_001_000,
        )
        repo.upsert(shot2)
        repo.upsert(shot3)
        plan = svc.prepare_new_bag(
            install_id="inst_1",
            machine_id="gaggimate:aa11bb",
            grinder_context_id="Option-O Lagom P64",
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
            microns_per_step=None,
        )
        self.assertIsNotNone(plan.resolved_slope)
        self.assertEqual(plan.resolved_slope.source, "local_fitted")  # type: ignore[union-attr]
        self.assertGreater(plan.hydraulic_prior_config.default_grinder_slope, 1.5)

    def test_mqtt_adapter_and_machine_state_handle_blank_microns_per_step(self) -> None:
        cfg = Config(mqtt_host="localhost", microns_per_step=10.0)
        noop = lambda _e: None
        client = GaggimateMQTTClient(
            config=cfg,
            on_shot=noop,
            on_correction=noop,
            on_upload_maintenance=noop,
            on_decision=noop,
            on_apply=noop,
            on_machine_state=noop,
        )

        base_payload = {
            "shot_id": "shot_blank_um",
            "machine_id": "gaggimate:aa11bb",
            "timestamp": 1_700_000_000,
            "time_ms": [0, 500, 1000, 1500],
            "pressure": [2.0, 6.0, 8.5, 8.5],
            "target_pressure": [2.0, 6.0, 8.5, 8.5],
            "flow": [0.2, 1.0, 1.5, 1.5],
            "weight": [0.0, 0.5, 1.2, 2.0],
            "dose_in_g": 18.0,
            "target_yield_g": 36.0,
            "relative_grind_steps_from_reference": 0.0,
            "grinder_calibration_mode": "uncalibrated",
        }

        ev_null = client.translate_shot_payload({**base_payload, "microns_per_step": None}, "aa11bb")
        self.assertAlmostEqual(ev_null.microns_per_step, 10.0)
        self.assertEqual(ev_null.grinder_calibration_mode, GrinderCalibrationMode.UNCALIBRATED)

        ev_empty = client.translate_shot_payload({**base_payload, "microns_per_step": ""}, "aa11bb")
        self.assertAlmostEqual(ev_empty.microns_per_step, 10.0)

        with self.assertRaises(ValueError):
            client.translate_shot_payload({**base_payload, "microns_per_step": -5.0}, "aa11bb")
        with self.assertRaises(ValueError):
            client.translate_shot_payload({**base_payload, "microns_per_step": "not_a_number"}, "aa11bb")

        state = MachineStateEvent(
            install_id="inst_1",
            machine_id="gaggimate:aa11bb",
            machine_adapter="gaggimate",
            timestamp=1_700_000_000,
            state=MachineState.IDLE,
            relative_grind_steps_from_reference=1.5,
            microns_per_step=None,
            dose_in_g=18.0,
            target_yield_g=36.0,
            grinder_calibration_mode=GrinderCalibrationMode.UNCALIBRATED,
        )
        self.assertIsNone(state.current_recipe())
        recipe = state.current_recipe(fallback_microns_per_step=10.0)
        self.assertIsNotNone(recipe)
        self.assertAlmostEqual(recipe.relative_grind_steps_from_reference, 1.5)  # type: ignore[union-attr]

    def test_grinder_catalog_search_url_prefers_supabase_and_falls_back_to_lan_dashboard(self) -> None:
        cfg_supa = Config(
            mqtt_host="localhost",
            supabase_ingest_url="https://demo.supabase.co/functions/v1/espresso-rl-ingest",
            local_dashboard_enabled=True,
            local_dashboard_host="192.168.1.50",
            local_dashboard_port=8123,
        )
        self.assertEqual(
            grinder_catalog_search_url(cfg_supa),
            "https://demo.supabase.co/functions/v1/espresso-rl-grinder-search",
        )

        cfg_lan = Config(
            mqtt_host="localhost",
            local_dashboard_enabled=True,
            local_dashboard_host="192.168.1.50",
            local_dashboard_port=8123,
        )
        self.assertEqual(grinder_catalog_search_url(cfg_lan), "http://192.168.1.50:8123/api/grinders/search")

        cfg_loopback = Config(
            mqtt_host="localhost",
            local_dashboard_enabled=True,
            local_dashboard_host="127.0.0.1",
            local_dashboard_port=8123,
        )
        self.assertEqual(grinder_catalog_search_url(cfg_loopback), "")

    @unittest.skipUnless(
        importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"),
        "FastAPI TestClient dependencies are not installed",
    )
    def test_local_dashboard_grinder_search_endpoint_and_cors(self) -> None:
        from fastapi.testclient import TestClient

        from espresso_rl.adapters.local_dashboard import create_local_dashboard_app
        from espresso_rl.application.local_data import LocalDataStatus

        class _FakeLocal:
            def status(self, limit: int = 500) -> LocalDataStatus:
                return LocalDataStatus("i", "m", [], [])

        class _FakeUpload:
            pass

        catalog = JsonGrinderCatalog.load()
        client = TestClient(
            create_local_dashboard_app(_FakeLocal(), _FakeUpload(), "a" * 32, grinder_catalog=catalog)
        )
        # Too short -> empty suggestions
        r_short = client.get("/api/grinders/search?q=z")
        self.assertEqual(r_short.status_code, 200)
        self.assertEqual(r_short.json()["suggestions"], [])
        self.assertEqual(r_short.headers.get("access-control-allow-origin"), "*")

        # Valid query -> verified suggestion payload
        r_ok = client.get("/api/grinders/search?q=zerno&limit=3")
        self.assertEqual(r_ok.status_code, 200)
        suggestions = r_ok.json()["suggestions"]
        self.assertGreaterEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0]["grinder_id"], "zerno_z1")
        self.assertEqual(suggestions[0]["microns_per_step"], 1.0)

        # Authenticated /api/status must NOT leak wildcard CORS or bypass auth.
        r_status = client.get("/api/status")
        self.assertEqual(r_status.status_code, 401)
        self.assertNotIn("access-control-allow-origin", r_status.headers)

    def test_hexagonal_boundary_preserved_for_new_catalog_modules(self) -> None:
        pkg = Path(__file__).parents[1] / "src" / "espresso_rl"
        for rel in (
            "domain/grinder_catalog.py",
            "domain/cpbo_hydraulic_prior.py",
            "ports/grinder_catalog.py",
            "application/grinder_warm_start.py",
            "application/cpbo_runtime.py",
            "optimizers/cpbo.py",
        ):
            src = pkg / rel
            tree = ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
            imports = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
            self.assertFalse(
                any(name.startswith("espresso_rl.adapters") for name in imports),
                f"{rel} must not import adapters: {imports}",
            )
            if rel.startswith("ports/"):
                self.assertFalse(
                    any(name.startswith(("espresso_rl.application", "espresso_rl.optimizers")) for name in imports),
                    f"{rel} must not import application/optimizers: {imports}",
                )


if __name__ == "__main__":
    unittest.main()
