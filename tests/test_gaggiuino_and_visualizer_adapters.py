from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from espresso_rl.adapters.gaggimate_shot_export import GaggiMateExportEpisodeSource
from espresso_rl.adapters.gaggiuino_shot_export import (
    GaggiuinoExportEpisodeSource,
    parse_gaggiuino_export_payload,
)
from espresso_rl.adapters.visualizer_shot_export import (
    VisualizerExportEpisodeSource,
    parse_visualizer_export_payload,
)
from espresso_rl.application.hydraulic_world_model_training import (
    HydraulicWorldModelTrainingService,
)
from espresso_rl.domain.hydraulic_world_model import DoseSource, WeightSource
from espresso_rl.optimizers.hydraulic_world_model_trainer import HydraulicWorldModelConfig
from test_hydraulic_world_model_training import _make_gaggimate_v8_export


def _make_gaggiuino_parallel_export(
    *,
    shot_id: int = 188,
    scaled_by_10: bool = False,
    with_scale: bool = True,
    puck_conductance: float = 0.62,
    cup_removed_at_end: bool = False,
    dose_g: float | None = 18.0,
) -> dict[str, Any]:
    """Synthetic Gaggiuino `/api/shots/{id}` parallel-array export (100 ms cadence)."""
    n = 260  # 26 s at 100 ms
    dt_s = 0.1
    scale = 10.0 if scaled_by_10 else 1.0

    time_in_shot: list[float | int] = []
    pressure: list[float | int] = []
    target_pressure: list[float | int] = []
    pump_flow: list[float | int] = []
    target_pump_flow: list[float | int] = []
    shot_weight: list[float | int] = []
    weight_flow: list[float | int] = []
    water_pumped: list[float | int] = []
    temperature: list[float | int] = []
    target_temperature: list[float | int] = []

    wp = 0.0
    w = 0.0
    for i in range(n):
        t_s = i * dt_s
        if i < 40:
            tp, tf = 2.0, 5.0
            cp = 0.5 + 0.04 * i
            fl = 4.5 if i >= 5 else 0.0
            bf = 0.0
        elif i < 245:
            tp, tf = 9.0, 2.5
            cp = min(9.0, 2.1 + 0.35 * (i - 40))
            bf = puck_conductance * np.sqrt(cp) if wp > 28.0 else 0.0
            fl = max(0.8, bf * 1.12 if bf > 0 else 2.4)
        else:
            tp, tf = 0.0, 0.0
            cp = 0.0
            fl = 0.0
            bf = 0.0

        wp += fl * dt_s
        w += bf * dt_s
        logged_w = w if with_scale else 0.0
        logged_bf = bf if with_scale else 0.0
        if with_scale and cup_removed_at_end and i >= 252:
            logged_w = 0.0
            logged_bf = 0.0

        if scaled_by_10:
            time_in_shot.append(i)  # deciseconds (0.1 s ticks)
            pressure.append(int(round(cp * scale)))
            target_pressure.append(int(round(tp * scale)))
            pump_flow.append(int(round(fl * scale)))
            target_pump_flow.append(int(round(tf * scale)))
            shot_weight.append(int(round(logged_w * scale)))
            weight_flow.append(int(round(logged_bf * scale)))
            water_pumped.append(int(round(wp * scale)))
            temperature.append(int(round((93.0 - 0.005 * i) * scale)))
            target_temperature.append(int(round(93.0 * scale)))
        else:
            time_in_shot.append(round(t_s, 2))
            pressure.append(round(cp, 2))
            target_pressure.append(round(tp, 2))
            pump_flow.append(round(fl, 2))
            target_pump_flow.append(round(tf, 2))
            shot_weight.append(round(logged_w, 2))
            weight_flow.append(round(logged_bf, 2))
            water_pumped.append(round(wp, 2))
            temperature.append(round(93.0 - 0.005 * i, 2))
            target_temperature.append(93.0)

    payload: dict[str, Any] = {
        "id": shot_id,
        "timestamp": "2026-06-06T08:30:00Z",
        "duration": int(round(n * dt_s * 1000)),
        "profileName": "Londinium",
        "datapoints": {
            "timeInShot": time_in_shot,
            "pressure": pressure,
            "targetPressure": target_pressure,
            "pumpFlow": pump_flow,
            "targetPumpFlow": target_pump_flow,
            "shotWeight": shot_weight,
            "weightFlow": weight_flow,
            "waterPumped": water_pumped,
            "temperature": temperature,
            "targetTemperature": target_temperature,
        },
    }
    if dose_g is not None:
        payload["dose"] = dose_g
    if not with_scale:
        payload["yield"] = 36.5
    return payload


def _make_gaggiuino_row_export(*, shot_id: int = 205, with_scale: bool = True) -> dict[str, Any]:
    """Row-oriented Gaggiuino export (`datapoints: [{timeInShot, pressure, ...}]`)."""
    parallel = _make_gaggiuino_parallel_export(shot_id=shot_id, scaled_by_10=False, with_scale=with_scale)
    dp = parallel["datapoints"]
    rows = []
    for i in range(len(dp["timeInShot"])):
        rows.append({k: dp[k][i] for k in dp})
    return {
        "shotId": shot_id,
        "timestamp": parallel["timestamp"],
        "duration": parallel["duration"],
        "doseIn": "18.5",
        "datapoints": rows,
    }


def _make_visualizer_download_export(
    *,
    shot_id: str = "b6966bcd-2e0c-484f-8ebf-02647d4f5f6f",
    with_scale: bool = True,
    puck_conductance: float = 0.60,
    string_encoded: bool = True,
    duplicate_timestamp: bool = False,
) -> dict[str, Any]:
    """Synthetic Visualizer.coffee `/api/shots/{id}/download` JSON payload."""
    n = 110  # ~27.5 s at ~250 ms
    dt_s = 0.25
    wp = 0.0
    w = 0.0

    timeframe: list[Any] = []
    pressure: list[Any] = []
    p_goal: list[Any] = []
    flow: list[Any] = []
    f_goal: list[Any] = []
    weight: list[Any] = []
    flow_weight: list[Any] = []
    temp_basket: list[Any] = []
    temp_goal: list[Any] = []

    def _enc(val: float) -> Any:
        return f"{val:.3f}" if string_encoded else round(val, 3)

    for i in range(n):
        t_s = i * dt_s
        if duplicate_timestamp and i == 10:
            t_s = (i - 1) * dt_s
        if i < 16:
            tp, tf = 2.0, 5.5
            cp = 0.6 + 0.08 * i
            fl = 4.8 if i >= 2 else 0.0
            bf = 0.0
        else:
            tp, tf = 8.5, 2.4
            cp = min(8.5, 1.9 + 0.5 * (i - 16))
            bf = puck_conductance * np.sqrt(cp) if wp > 26.0 else 0.0
            fl = max(0.7, bf * 1.10 if bf > 0 else 2.2)

        wp += fl * dt_s
        w += bf * dt_s
        timeframe.append(_enc(t_s))
        pressure.append(_enc(cp))
        p_goal.append(_enc(tp))
        flow.append(_enc(fl))
        f_goal.append(_enc(tf))
        weight.append(_enc(w if with_scale else 0.0))
        flow_weight.append(_enc(bf if with_scale else 0.0))
        temp_basket.append(_enc(92.5 + 0.005 * i))
        temp_goal.append(_enc(93.0))

    return {
        "id": shot_id,
        "profile_title": "Default Blooming Espresso",
        "user_guid": f"user_{shot_id[:6]}",
        "start_time": "2026-06-06T09:00:00Z",
        "bean_weight": "18.2",
        "drink_weight": f"{w:.1f}" if with_scale else "37.0",
        "bean_brand": "Test Roaster",
        "bean_type": "Ethiopia Washed",
        "espresso_enjoyment": 92,  # Must be ignored by hydraulic world model!
        "data": {
            "timeframe": timeframe,
            "espresso_pressure": pressure,
            "espresso_pressure_goal": p_goal,
            "espresso_flow": flow,
            "espresso_flow_goal": f_goal,
            "espresso_weight": weight,
            "espresso_flow_weight": flow_weight,
            "espresso_temperature_basket": temp_basket,
            "espresso_temperature_goal": temp_goal,
        },
    }


class GaggiuinoAndVisualizerAdapterTests(unittest.TestCase):
    def test_gaggiuino_raw_scaled_by_10_firmware_export_decodes_cleanly(self) -> None:
        raw = _make_gaggiuino_parallel_export(
            shot_id=188,
            scaled_by_10=True,
            with_scale=True,
            cup_removed_at_end=True,
        )
        ep = parse_gaggiuino_export_payload(raw, trust_weight=0.25)

        self.assertTrue(ep.has_scale_telemetry)
        self.assertEqual(ep.weight_source, WeightSource.SCALE)
        # Tenths-scaled 90 bar -> 9.0 bar, 930 C -> 93.0 C.
        self.assertAlmostEqual(float(np.max(ep.sequence.pressure_bar)), 9.0, delta=0.25)
        self.assertAlmostEqual(float(np.max(ep.sequence.temperature_c)), 93.0, delta=0.5)
        self.assertGreater(float(np.max(ep.sequence.weight_g)), 20.0)
        # Trailing post-shot zero-pressure ticks close valve; cup removal masks scale.
        self.assertEqual(int(ep.sequence.valve_open[-1]), 0)
        self.assertEqual(int(ep.scale_observed_mask[-1]), 0)
        self.assertEqual(float(ep.sequence.weight_g[-1]), 0.0)
        self.assertEqual(ep.dose_in_g, 18.0)
        self.assertEqual(ep.dose_source, DoseSource.STRUCTURED)
        self.assertFalse(ep.grind_observed)

    def test_gaggiuino_no_scale_and_row_oriented_exports(self) -> None:
        raw_noscale = _make_gaggiuino_parallel_export(shot_id=189, scaled_by_10=False, with_scale=False)
        ep_ns = parse_gaggiuino_export_payload(raw_noscale, trust_weight=0.25)
        self.assertFalse(ep_ns.has_scale_telemetry)
        self.assertEqual(ep_ns.weight_source, WeightSource.TERMINAL_ONLY)
        self.assertTrue(np.all(ep_ns.scale_observed_mask == 0))
        self.assertTrue(np.all(ep_ns.sequence.weight_g == 0.0))
        self.assertEqual(ep_ns.terminal_yield_g, 36.5)

        raw_rows = _make_gaggiuino_row_export(shot_id=205, with_scale=True)
        ep_rows = parse_gaggiuino_export_payload(raw_rows, trust_weight=1.0)
        self.assertTrue(ep_rows.has_scale_telemetry)
        self.assertEqual(ep_rows.dose_in_g, 18.5)
        self.assertEqual(ep_rows.trust_weight, 1.0)

    def test_visualizer_download_handles_string_arrays_duplicates_and_no_scale(self) -> None:
        raw_scale = _make_visualizer_download_export(
            shot_id="shot-vis-1",
            with_scale=True,
            string_encoded=True,
            duplicate_timestamp=True,
        )
        ep = parse_visualizer_export_payload(raw_scale, trust_weight=0.25)
        self.assertTrue(ep.has_scale_telemetry)
        self.assertEqual(ep.weight_source, WeightSource.SCALE)
        self.assertAlmostEqual(float(np.max(ep.sequence.pressure_bar)), 8.5, delta=0.2)
        self.assertEqual(ep.dose_in_g, 18.2)
        self.assertEqual(ep.dose_source, DoseSource.STRUCTURED)
        self.assertTrue(ep.effective_group_key.startswith("user_"))

        raw_ns = _make_visualizer_download_export(
            shot_id="shot-vis-2",
            with_scale=False,
            string_encoded=False,
        )
        ep_ns = parse_visualizer_export_payload(raw_ns, trust_weight=0.25)
        self.assertFalse(ep_ns.has_scale_telemetry)
        self.assertEqual(ep_ns.weight_source, WeightSource.TERMINAL_ONLY)
        self.assertTrue(np.all(ep_ns.scale_observed_mask == 0))
        self.assertEqual(ep_ns.terminal_yield_g, 37.0)

    def test_visualizer_handles_decent_minus_one_sentinels_off_by_one_and_centiliter_water(self) -> None:
        raw = _make_visualizer_download_export(shot_id="shot-decent-quirks", with_scale=True)
        # Decent uses -1.0 for inactive pressure/flow goals in alternating phases.
        for idx in range(16):
            raw["data"]["espresso_pressure_goal"][idx] = "-1.0"
        for idx in range(16, len(raw["data"]["espresso_flow_goal"])):
            raw["data"]["espresso_flow_goal"][idx] = "-1.0"
        # Decent stores espresso_water_dispensed in 10 mL (centiliter) units (~6.5 -> 65 mL).
        n_pts = len(raw["data"]["espresso_flow"])
        raw["data"]["espresso_water_dispensed"] = [f"{6.5 * i / max(n_pts - 1, 1):.4f}" for i in range(n_pts)]
        # Decent sometimes has timeframe 1 sample shorter than data.* arrays.
        raw["data"]["timeframe"] = raw["data"]["timeframe"][:-1]

        ep = parse_visualizer_export_payload(raw, trust_weight=0.25)
        self.assertTrue(ep.has_scale_telemetry)
        self.assertEqual(float(ep.sequence.pressure_target_bar[5]), 0.0)
        self.assertEqual(int(ep.sequence.pump_target_mode[5]), 2)   # flow mode during pressure_goal=-1
        self.assertEqual(int(ep.sequence.pump_target_mode[40]), 1)  # pressure mode during flow_goal=-1
        self.assertGreater(float(ep.water_pumped_ml[-1]), 40.0)     # scaled 10 mL -> true mL!

    def test_visualizer_preserves_espresso_soup_and_excludes_tea_flush_and_pourover(self) -> None:
        # Low-pressure coarse espresso soup (0.9 bar, ~18 s) MUST be kept!
        soup = _make_visualizer_download_export(shot_id="shot-soup", with_scale=True)
        soup["profile_title"] = "Espresso Soup 1.2 bar"
        soup["data"]["espresso_pressure"] = [
            f"{min(0.95, 0.05 * i):.2f}" for i in range(len(soup["data"]["espresso_pressure"]))
        ]
        soup["data"]["espresso_pressure_goal"] = ["-1.0"] * len(soup["data"]["espresso_pressure"])
        ep_soup = parse_visualizer_export_payload(soup, trust_weight=0.25)
        self.assertTrue(ep_soup.has_scale_telemetry)
        self.assertLess(float(np.max(ep_soup.sequence.pressure_bar)), 1.5)

        # Tea portafilter, flush, and ViFPP pour-over MUST be excluded when espresso_only=True.
        for title in ("Tea portafilter/Tisane v2", "Quick Flush", "Filter 2.1 V60", "RB 90C 4 ViFPP"):
            non_esp = _make_visualizer_download_export(shot_id=f"non-{title}", with_scale=True)
            non_esp["profile_title"] = title
            with self.assertRaises(ValueError):
                parse_visualizer_export_payload(non_esp, espresso_only=True)

        # Open-air long low-pressure gravity drip (>60 s at <0.5 bar) excluded even with generic title.
        drip = _make_visualizer_download_export(shot_id="shot-drip", with_scale=True)
        drip["profile_title"] = "Custom Morning Brew"
        n_pts = len(drip["data"]["timeframe"])
        drip["data"]["timeframe"] = [f"{i * 0.8:.2f}" for i in range(n_pts)]  # ~87 s
        drip["data"]["espresso_pressure"] = ["0.35"] * n_pts
        with self.assertRaises(ValueError):
            parse_visualizer_export_payload(drip, espresso_only=True)

    def test_visualizer_converts_fahrenheit_temperatures_to_celsius(self) -> None:
        raw = _make_visualizer_download_export(shot_id="shot-fahrenheit", with_scale=True)
        n_pts = len(raw["data"]["timeframe"])
        # 199.4 F == 93.0 C, 204.8 F == 96.0 C
        raw["data"]["espresso_temperature_basket"] = ["199.4"] * n_pts
        raw["data"]["espresso_temperature_goal"] = ["204.8"] * n_pts
        ep = parse_visualizer_export_payload(raw, trust_weight=0.25)
        self.assertAlmostEqual(float(ep.sequence.temperature_c[10]), 93.0, delta=0.1)
        self.assertAlmostEqual(float(ep.sequence.temperature_target_c[10]), 96.0, delta=0.1)

    def test_sprofiler_top_level_reported_weight_distinguishes_real_scale_from_predictive(self) -> None:
        base = _make_gaggiuino_parallel_export(shot_id=501, scaled_by_10=False, with_scale=True)
        dp = base["datapoints"]
        rw = dp.pop("shotWeight")
        rwf = dp.pop("weightFlow")
        dp.pop("waterPumped", None)
        # Convert timeInShot to ms as seen in SproFiler exports.
        dp["timeInShot"] = [int(round(t * 1000)) for t in dp["timeInShot"]]

        real_scale = {
            "id": "sp-real-scale",
            "source": "sprofiler_public",
            "datapoints": dp,
            "reported_weight_g": rw,
            "reported_weight_flow_g_s": rwf,
        }
        ep_scale = parse_gaggiuino_export_payload(real_scale, trust_weight=0.25)
        self.assertTrue(ep_scale.has_scale_telemetry)
        self.assertEqual(ep_scale.weight_source, WeightSource.SCALE)
        self.assertGreater(float(np.max(ep_scale.sequence.weight_g)), 20.0)

        # Zero-trust guard: reported_weight_g > 0 with reported_weight_flow_g_s == 0 everywhere
        # (Gaggiuino predictive weight) MUST NOT be treated as ground-truth scale telemetry.
        predictive_only = {
            "id": "sp-predictive-only",
            "source": "sprofiler_public",
            "datapoints": dp,
            "reported_weight_g": rw,
            "reported_weight_flow_g_s": [0.0] * len(rw),
        }
        ep_pred = parse_gaggiuino_export_payload(predictive_only, trust_weight=0.25)
        self.assertFalse(ep_pred.has_scale_telemetry)
        self.assertEqual(ep_pred.weight_source, WeightSource.ESTIMATED)
        self.assertTrue(np.all(ep_pred.scale_observed_mask == 0))
        self.assertTrue(np.all(ep_pred.sequence.weight_g == 0.0))

    def test_zero_trust_rejects_invalid_gaggiuino_and_visualizer_payloads(self) -> None:
        bad_gg = _make_gaggiuino_parallel_export(shot_id=999, scaled_by_10=False)
        bad_gg["datapoints"]["timeInShot"][10] = bad_gg["datapoints"]["timeInShot"][9]
        with self.assertRaises(ValueError):
            parse_gaggiuino_export_payload(bad_gg)

        bad_gg_p = _make_gaggiuino_parallel_export(shot_id=998, scaled_by_10=False)
        bad_gg_p["datapoints"]["pressure"][12] = 19.5
        with self.assertRaises(ValueError):
            parse_gaggiuino_export_payload(bad_gg_p)

        bad_vis = _make_visualizer_download_export(shot_id="bad-vis")
        bad_vis["data"]["espresso_pressure"] = bad_vis["data"]["espresso_pressure"][:-3]
        with self.assertRaises(ValueError):
            parse_visualizer_export_payload(bad_vis)

        bad_vis_nan = _make_visualizer_download_export(shot_id="bad-vis-nan")
        bad_vis_nan["data"]["espresso_flow"][5] = "NaN"
        with self.assertRaises(ValueError):
            parse_visualizer_export_payload(bad_vis_nan)

    def test_unified_training_across_gaggimate_gaggiuino_and_visualizer_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gm_dir = root / "gaggimate"
            gg_dir = root / "gaggiuino"
            vis_dir = root / "visualizer"
            gm_dir.mkdir()
            gg_dir.mkdir()
            vis_dir.mkdir()

            (gm_dir / "gm_scale.json").write_text(
                json.dumps(_make_gaggimate_v8_export(shot_id="gm1", with_scale=True, puck_conductance=0.58)),
                encoding="utf-8",
            )
            (gm_dir / "gm_noscale.json").write_text(
                json.dumps(_make_gaggimate_v8_export(shot_id="gm2", with_scale=False, puck_conductance=0.64)),
                encoding="utf-8",
            )
            (gg_dir / "gg_scaled10.json").write_text(
                json.dumps(_make_gaggiuino_parallel_export(shot_id=101, scaled_by_10=True, with_scale=True, puck_conductance=0.66)),
                encoding="utf-8",
            )
            (gg_dir / "gg_noscale.json").write_text(
                json.dumps(_make_gaggiuino_parallel_export(shot_id=102, scaled_by_10=False, with_scale=False, puck_conductance=0.52)),
                encoding="utf-8",
            )
            (gg_dir / "corrupt.json").write_text("{\"datapoints\": []}", encoding="utf-8")

            (vis_dir / "vis_shots.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps(_make_visualizer_download_export(shot_id="vis1", with_scale=True, puck_conductance=0.60)),
                        json.dumps(_make_visualizer_download_export(shot_id="vis2", with_scale=False, puck_conductance=0.70)),
                        "not-json-line",
                    ]
                ),
                encoding="utf-8",
            )

            gm_src = GaggiMateExportEpisodeSource([gm_dir], trust_weight=1.0)
            gg_src = GaggiuinoExportEpisodeSource([gg_dir], trust_weight=0.25)
            vis_src = VisualizerExportEpisodeSource([vis_dir], trust_weight=0.25)

            service = HydraulicWorldModelTrainingService(
                sources=[gm_src, gg_src, vis_src],
                config=HydraulicWorldModelConfig(hidden_dim=16, epochs=5, seed=11),
                val_fraction=0.33,
            )
            report = service.run()
            self.assertEqual(report.total_episodes_loaded, 6)
            self.assertEqual(gg_src.rejected_count, 1)
            self.assertEqual(vis_src.rejected_count, 1)
            self.assertGreaterEqual(report.train_scale_count, 1)
            self.assertGreaterEqual(report.val_scale_count, 1)
            self.assertEqual(report.val_metrics.non_finite_count, 0)

            scripts_dir = Path(__file__).parents[1] / "scripts" / "training"
            sys.path.insert(0, str(scripts_dir))
            try:
                import train_hydraulic_world_model as cli

                out_ckpt = root / "out" / "unified_wm.json"
                rc = cli.main(
                    [
                        "--local-gaggimate-exports",
                        str(gm_dir),
                        "--gaggiuino-exports",
                        str(gg_dir),
                        "--visualizer-exports",
                        str(vis_dir),
                        "--out",
                        str(out_ckpt),
                        "--epochs",
                        "4",
                        "--hidden-dim",
                        "16",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue(out_ckpt.exists())
            finally:
                sys.path.remove(str(scripts_dir))


if __name__ == "__main__":
    unittest.main()
