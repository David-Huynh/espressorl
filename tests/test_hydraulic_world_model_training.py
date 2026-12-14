from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from espresso_rl.adapters.gaggimate_shot_export import (
    FileHydraulicWorldModelStore,
    GaggiMateExportEpisodeSource,
    ReplayShotEpisodeAdapter,
    parse_gaggimate_export_payload,
)
from espresso_rl.domain.hydraulic_control import HydraulicReplayShot
from espresso_rl.application.hydraulic_world_model_training import (
    HydraulicWorldModelTrainingService,
    split_episodes_group_stratified,
)
from espresso_rl.domain.hydraulic_world_model import (
    WORLD_MODEL_PUCK_LOG_G0_DEFAULT,
    WORLD_MODEL_PUCK_LOG_G0_RANGE,
    DoseSource,
    HydraulicTrainingEpisode,
    WeightSource,
    build_episode_tensors,
    estimate_episode_puck_log_conductance,
)
from espresso_rl.domain.models import (
    FIXED_CADENCE_SAMPLE_INTERVAL_MS,
    FixedCadenceShotSequence,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_PRESSURE
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    CHECKPOINT_FORMAT_V2,
    HydraulicWorldModelConfig,
    HydraulicWorldModelTrainer,
    VectorizedHydraulicGRUEnsemble,
    export_world_model_checkpoint,
    load_world_model_checkpoint,
)


def _make_gaggimate_v8_export(
    *,
    shot_id: str = "54",
    with_scale: bool = False,
    puck_conductance: float = 0.60,
    steady_pressure_bar: float = 9.0,
    dose_in: str = "18.0",
    dose_out: str = "38",
    cup_removed_at_end: bool = False,
    timestamp: int = 1796193363,
) -> dict[str, Any]:
    """Synthetic GaggiMate v8 shot export faithful to firmware v8 schema."""
    samples: list[dict[str, Any]] = []
    wp = 0.0
    weight = 0.0
    dt_s = 0.25
    fill_threshold_ml = 34.0 + 0.4 * (float(dose_in) - 18.0)

    for idx in range(120):  # 30 seconds at 250 ms
        t_ms = 120 + idx * 250
        if idx < 20:
            # Fill headspace at 2 bar / 6 ml/s
            tp, tf = 2.0, 6.0
            cp = 0.8 + 0.04 * idx
            fl = 5.5 if idx >= 3 else 0.0
            pf = 0.0
            bev_flow = 0.0
            phase = 1
            raw_sys = 32
        elif idx < 44:
            # Saturate & ramp
            frac = (idx - 20) / 24.0
            tp = 2.0 + (steady_pressure_bar - 2.0) * frac
            tf = 3.0
            cp = min(steady_pressure_bar, 1.4 + (steady_pressure_bar - 1.4) * frac)
            fl = max(0.8, puck_conductance * np.sqrt(max(cp, 0.1)) * 1.15)
            pf = max(0.0, puck_conductance * np.sqrt(max(cp, 0.1)) * 0.92) if wp >= fill_threshold_ml else 0.0
            bev_flow = max(0.0, puck_conductance * np.sqrt(max(cp, 0.1))) if wp >= fill_threshold_ml else 0.0
            phase = 4
            raw_sys = 160
        elif idx < 112:
            # Steady pressure extraction
            tp, tf = steady_pressure_bar, 2.4
            cp = steady_pressure_bar
            bev_flow = puck_conductance * np.sqrt(cp) * (1.0 + 0.002 * (idx - 44))
            fl = bev_flow * 1.12
            pf = bev_flow * 0.96
            phase = 6
            raw_sys = 160
        else:
            # Post-shot extended recording (valve closed)
            tp, tf = 0.0, 0.0
            cp = max(0.0, 2.0 - 0.3 * (idx - 112))
            fl = 0.0
            pf = 0.0
            bev_flow = 0.05 if idx < 115 else 0.0
            phase = 6
            raw_sys = 16  # extendedRecording=True, processIsBrew=False

        wp += fl * dt_s
        weight += bev_flow * dt_s

        logged_v = 0.0
        logged_vf = 0.0
        active_scale = with_scale
        if with_scale:
            logged_v = weight
            logged_vf = bev_flow
            if cup_removed_at_end and idx >= 116:
                logged_v = 0.0
                logged_vf = 0.0

        samples.append(
            {
                "t": t_ms,
                "tt": 93.0,
                "ct": 93.0 - 0.02 * idx,
                "tp": round(tp, 2),
                "cp": round(cp, 2),
                "fl": round(fl, 2),
                "tf": round(tf, 2),
                "pf": round(pf, 2),
                "vf": round(logged_vf, 2),
                "v": round(logged_v, 2),
                "ev": 0.0,
                "pr": round(cp / max(fl * fl, 0.05), 2),
                "wp": round(wp, 2),
                "systemInfo": {
                    "raw": raw_sys | (256 if active_scale else 0),
                    "shotStartedVolumetric": active_scale,
                    "currentlyVolumetric": active_scale,
                    "bluetoothScaleConnected": active_scale,
                    "volumetricAvailable": active_scale,
                    "extendedRecording": idx >= 112,
                    "processIsBrew": idx < 112,
                    "targetIsVolumetric": active_scale,
                    "phaseHasVolumetric": phase >= 2,
                    "activeScaleConnected": active_scale,
                },
                "phaseNumber": phase,
                "phaseDisplayNumber": phase + 1,
            }
        )

    final_yield = round(weight, 1) if with_scale else float(dose_out)
    return {
        "id": shot_id,
        "profile": "Classic [Automatic Pro] v3.6",
        "profileId": "8a0GM4APc9",
        "timestamp": timestamp,
        "duration": samples[-1]["t"],
        "samples": samples,
        "volume": final_yield,
        "incomplete": False,
        "notes": {
            "id": shot_id,
            "rating": 0,
            "beanType": "",
            "doseIn": dose_in,
            "doseOut": str(final_yield),
            "ratio": f"{final_yield / float(dose_in):.2f}",
            "grindSetting": "10",
            "balanceTaste": "balanced",
            "notes": "",
        },
        "version": 8,
        "sampleInterval": 250,
        "finalExitReason": 7 if not with_scale else 1,
        "finalExitReasonLabel": "Aborted" if not with_scale else "Volumetric target",
        "brewDelay": 800,
    }


class HydraulicWorldModelTrainingTests(unittest.TestCase):
    def test_gaggimate_v8_no_scale_export_masks_weight_and_keeps_pf_separate(self) -> None:
        raw = _make_gaggimate_v8_export(shot_id="54", with_scale=False, dose_in="18.0", dose_out="38")
        ep = parse_gaggimate_export_payload(raw, trust_weight=0.25)

        self.assertFalse(ep.has_scale_telemetry)
        self.assertEqual(ep.weight_source, WeightSource.TERMINAL_ONLY)
        self.assertTrue(np.all(ep.scale_observed_mask == 0))
        self.assertTrue(np.all(ep.sequence.weight_g == 0.0))
        self.assertTrue(np.all(ep.sequence.beverage_flow_g_s == 0.0))
        # Firmware heuristic pf must stay strictly separate from ground-truth beverage_flow_g_s.
        self.assertIsNotNone(ep.estimated_beverage_flow_g_s)
        self.assertGreater(float(np.max(ep.estimated_beverage_flow_g_s)), 1.0)  # type: ignore[arg-type]
        self.assertEqual(ep.dose_in_g, 18.0)
        self.assertTrue(ep.dose_observed)
        self.assertEqual(ep.dose_source, DoseSource.STRUCTURED)
        self.assertEqual(ep.terminal_yield_g, 38.0)
        self.assertTrue(ep.terminal_yield_observed)
        self.assertEqual(ep.shot_end_state, "manual_stop")
        self.assertFalse(ep.grind_observed)
        self.assertEqual(ep.trust_weight, 0.25)

    def test_gaggimate_v8_scale_export_handles_extended_recording_and_cup_removal(self) -> None:
        raw = _make_gaggimate_v8_export(
            shot_id="77",
            with_scale=True,
            cup_removed_at_end=True,
            puck_conductance=0.62,
        )
        ep = parse_gaggimate_export_payload(raw, trust_weight=1.0)

        self.assertTrue(ep.has_scale_telemetry)
        self.assertEqual(ep.weight_source, WeightSource.SCALE)
        # Active brew portion has valve_open=1 and scale_observed_mask=1.
        self.assertEqual(int(ep.sequence.valve_open[60]), 1)
        self.assertEqual(int(ep.scale_observed_mask[60]), 1)
        # Post-shot extendedRecording closes brew valve; cup-removal ticks are masked to 0.
        self.assertEqual(int(ep.sequence.valve_open[-1]), 0)
        self.assertEqual(int(ep.scale_observed_mask[-1]), 0)
        self.assertEqual(float(ep.sequence.weight_g[-1]), 0.0)
        self.assertGreater(float(np.max(ep.sequence.weight_g)), 25.0)
        self.assertTrue(ep.terminal_yield_observed)

        # Virtual-scale tensor builder must zero input scale features while keeping target mask.
        virt = build_episode_tensors(ep, mask_scale_inputs=True)
        self.assertTrue(np.all(virt.inputs[:, 9] == 0.0))   # weight_observed bit
        self.assertTrue(np.all(virt.inputs[:, 10] == 0.0))  # input weight
        self.assertTrue(np.all(virt.inputs[:, 11] == 0.0))  # input beverage flow
        self.assertGreater(float(np.sum(virt.scale_target_mask)), 80.0)

    def test_zero_trust_rejects_leaked_unmasked_weight_and_corrupted_exports(self) -> None:
        steps = 20
        seq_leaked = FixedCadenceShotSequence(
            sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
            pressure_bar=np.full(steps, 9.0, dtype=np.float32),
            pressure_target_bar=np.full(steps, 9.0, dtype=np.float32),
            pump_flow_ml_s=np.full(steps, 2.0, dtype=np.float32),
            pump_flow_target_ml_s=np.full(steps, 2.0, dtype=np.float32),
            beverage_flow_g_s=np.full(steps, 1.8, dtype=np.float32),
            weight_g=np.linspace(0.0, 10.0, steps, dtype=np.float32),
            temperature_c=np.full(steps, 93.0, dtype=np.float32),
            temperature_target_c=np.full(steps, 93.0, dtype=np.float32),
            pump_target_mode=np.full(steps, PUMP_TARGET_MODE_PRESSURE, dtype=np.uint8),
            valve_open=np.ones(steps, dtype=np.uint8),
        )
        # Unobserved mask with non-zero weight/flow MUST fail zero-trust validation.
        with self.assertRaises(ValueError):
            HydraulicTrainingEpisode(
                episode_id="bad_leak",
                source_adapter="test",
                sequence=seq_leaked,
                water_pumped_ml=np.linspace(0.0, 20.0, steps, dtype=np.float32),
                scale_observed_mask=np.zeros(steps, dtype=np.uint8),
                weight_source=WeightSource.NONE,
            )

        # Invalid trust weights rejected.
        with self.assertRaises(ValueError):
            HydraulicTrainingEpisode(
                episode_id="bad_trust",
                source_adapter="test",
                sequence=seq_leaked,
                water_pumped_ml=np.linspace(0.0, 20.0, steps, dtype=np.float32),
                scale_observed_mask=np.ones(steps, dtype=np.uint8),
                weight_source=WeightSource.SCALE,
                trust_weight=1.5,
            )

        # Non-monotonic timestamps rejected by adapter.
        bad_ts = _make_gaggimate_v8_export(shot_id="bad_ts")
        bad_ts["samples"][10]["t"] = bad_ts["samples"][9]["t"]
        with self.assertRaises(ValueError):
            parse_gaggimate_export_payload(bad_ts)

        # NaN / out-of-range pressure rejected by adapter.
        bad_cp = _make_gaggimate_v8_export(shot_id="bad_cp")
        bad_cp["samples"][15]["cp"] = 99.0
        with self.assertRaises(ValueError):
            parse_gaggimate_export_payload(bad_cp)

        # Out-of-range dose in notes is ignored rather than trusted.
        bad_dose = _make_gaggimate_v8_export(shot_id="bad_dose", dose_in="180.0")
        ep_bad_dose = parse_gaggimate_export_payload(bad_dose)
        self.assertFalse(ep_bad_dose.dose_observed)
        self.assertIsNone(ep_bad_dose.dose_in_g)

    def test_mixed_scale_and_no_scale_training_learns_virtual_scale_without_zero_collapse(self) -> None:
        # Mix 6 scale-connected shots and 6 no-scale shots across varying hidden puck conductances
        # (no grind setting provided — self-supervised latent resistance inference).
        episodes: list[HydraulicTrainingEpisode] = []
        conductances = [0.45, 0.52, 0.60, 0.68, 0.76, 0.84]
        for idx, cond in enumerate(conductances):
            raw_scale = _make_gaggimate_v8_export(
                shot_id=f"scale_{idx}",
                with_scale=True,
                puck_conductance=cond,
                dose_in=f"{17.5 + 0.3 * idx:.1f}",
                timestamp=1796190000 + idx * 100,
            )
            episodes.append(
                parse_gaggimate_export_payload(
                    raw_scale,
                    trust_weight=1.0,
                    context_group_key=f"scale_grp_{idx}",
                )
            )
            raw_noscale = _make_gaggimate_v8_export(
                shot_id=f"noscale_{idx}",
                with_scale=False,
                puck_conductance=cond,
                dose_in="18.0",
                dose_out=f"{26.0 + 18.0 * (cond - 0.45):.1f}",
                timestamp=1796200000 + idx * 100,
            )
            episodes.append(
                parse_gaggimate_export_payload(
                    raw_noscale,
                    trust_weight=0.25,
                    context_group_key=f"noscale_grp_{idx}",
                )
            )

        train_eps, val_eps = split_episodes_group_stratified(episodes, val_fraction=0.25, seed=17)
        self.assertGreaterEqual(sum(1 for e in train_eps if e.has_scale_telemetry), 3)
        self.assertGreaterEqual(sum(1 for e in val_eps if e.has_scale_telemetry), 1)
        self.assertEqual(
            {e.effective_group_key for e in train_eps} & {e.effective_group_key for e in val_eps},
            set(),
        )

        cfg = HydraulicWorldModelConfig(
            hidden_dim=32,
            num_layers=1,
            epochs=45,
            learning_rate=6e-3,
            scale_modality_dropout_prob=0.5,
            seed=17,
        )
        trainer = HydraulicWorldModelTrainer(cfg)
        model, losses = trainer.train(train_eps)
        self.assertLess(losses[-1], losses[0] * 0.5)

        val_metrics = trainer.evaluate(model, val_eps)
        self.assertEqual(val_metrics.non_finite_count, 0)
        self.assertIsNotNone(val_metrics.scale_fused_weight_mae_g)
        self.assertIsNotNone(val_metrics.virtual_scale_terminal_mae_g)
        self.assertIsNotNone(val_metrics.firmware_baseline_terminal_mae_g)
        # No-scale shots must NOT collapse virtual-scale predictions toward zero.
        self.assertLess(val_metrics.scale_fused_weight_mae_g, 1.5)  # type: ignore[arg-type]
        self.assertLess(val_metrics.virtual_scale_terminal_mae_g, 5.0)  # type: ignore[arg-type]

        # Checkpoint round-trip must reproduce predictions identically and reject tampered checkpoints.
        ckpt = export_world_model_checkpoint(model, cfg, train_loss_history=losses)
        reloaded, reloaded_cfg = load_world_model_checkpoint(ckpt)
        self.assertEqual(reloaded_cfg, cfg)
        p1 = trainer.predict_episode(model, val_eps[0], mask_scale_inputs=True)
        p2 = trainer.predict_episode(reloaded, val_eps[0], mask_scale_inputs=True)
        np.testing.assert_allclose(p1.integrated_weight_g, p2.integrated_weight_g, atol=1e-5)

        tampered = dict(ckpt)
        tampered["format"] = "bad_format"
        with self.assertRaises(ValueError):
            load_world_model_checkpoint(tampered)

    def test_directory_adapter_service_and_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            exports_dir = tmp_path / "exports"
            exports_dir.mkdir()
            for idx, (with_scale, cond) in enumerate(
                [(True, 0.55), (True, 0.72), (False, 0.60), (False, 0.68)]
            ):
                payload = _make_gaggimate_v8_export(
                    shot_id=f"file_{idx}",
                    with_scale=with_scale,
                    puck_conductance=cond,
                    timestamp=1796300000 + idx * 50,
                )
                (exports_dir / f"shot_{idx}.json").write_text(json.dumps(payload), encoding="utf-8")
            # Include one corrupted file to verify zero-trust skipping.
            (exports_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")

            source = GaggiMateExportEpisodeSource([exports_dir], trust_weight=0.25)
            loaded = source.list_episodes()
            self.assertEqual(len(loaded), 4)
            self.assertEqual(source.rejected_count, 1)

            ckpt_path = tmp_path / "out" / "world_model.json"
            store = FileHydraulicWorldModelStore(ckpt_path)
            service = HydraulicWorldModelTrainingService(
                sources=[source],
                store=store,
                config=HydraulicWorldModelConfig(hidden_dim=16, epochs=6, seed=7),
                val_fraction=0.35,
            )
            report = service.run()
            self.assertTrue(report.checkpoint_saved)
            self.assertEqual(report.total_episodes_loaded, 4)
            self.assertEqual(report.train_episode_count, 2)
            self.assertEqual(report.val_episode_count, 2)
            self.assertEqual(report.train_scale_count, 1)
            self.assertEqual(report.val_scale_count, 1)
            self.assertTrue(ckpt_path.exists())
            self.assertTrue(ckpt_path.with_suffix(".metrics.json").exists())
            self.assertIsNotNone(store.load_checkpoint())

            # Smoke test the CLI script entrypoint too.
            scripts_dir = Path(__file__).parents[1] / "scripts" / "training"
            sys.path.insert(0, str(scripts_dir))
            try:
                import train_hydraulic_world_model as cli

                rc = cli.main(
                    [
                        "--gaggimate-exports",
                        str(exports_dir),
                        "--out",
                        str(tmp_path / "cli_out" / "wm.json"),
                        "--epochs",
                        "4",
                        "--hidden-dim",
                        "16",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue((tmp_path / "cli_out" / "wm.json").exists())
            finally:
                sys.path.remove(str(scripts_dir))

    def test_replay_shot_episode_adapter_bridges_local_shots_at_full_trust(self) -> None:
        raw = _make_gaggimate_v8_export(shot_id="local_1", with_scale=True, puck_conductance=0.65)
        parsed = parse_gaggimate_export_payload(raw, trust_weight=1.0)
        replay_shot = HydraulicReplayShot(
            shot_id="local_1",
            timestamp=1796193363,
            bean_context_id="bean_ethiopia",
            grinder_context_id="mokkom_64",
            profile_id="8a0GM4APc9",
            profile_label="Classic",
            relative_grind_steps=-1.0,
            dose_in_g=18.0,
            target_yield_g=36.0,
            beverage_out_g=float(np.max(parsed.sequence.weight_g)),
            shot_end_state="finished",
            sequence=parsed.sequence,
        )

        class _FakeReplaySource:
            def list_replay_shots(self) -> list[HydraulicReplayShot]:
                return [replay_shot]

        episodes = ReplayShotEpisodeAdapter(_FakeReplaySource(), trust_weight=1.0).list_episodes()
        self.assertEqual(len(episodes), 1)
        ep = episodes[0]
        self.assertTrue(ep.has_scale_telemetry)
        self.assertEqual(ep.trust_weight, 1.0)
        self.assertTrue(ep.grind_observed)
        self.assertEqual(ep.relative_grind_steps, -1.0)
        self.assertEqual(ep.effective_group_key, "bean_ethiopia:mokkom_64")

    def test_neubay_vectorized_ensemble_anchored_map_rollout_and_v2_checkpoint(self) -> None:
        import base64
        import torch

        episodes: list[HydraulicTrainingEpisode] = []
        for idx, cond in enumerate([0.48, 0.56, 0.64, 0.72, 0.80, 0.88]):
            raw = _make_gaggimate_v8_export(
                shot_id=f"ens_scale_{idx}",
                with_scale=True,
                puck_conductance=cond,
                dose_in=f"{17.5 + 0.2 * idx:.1f}",
                timestamp=1796500000 + idx * 120,
            )
            # Trim slightly different lengths to exercise padded batching and valid_mask!
            raw["samples"] = raw["samples"][: 100 + (idx % 3) * 10]
            episodes.append(
                parse_gaggimate_export_payload(
                    raw,
                    trust_weight=1.0,
                    context_group_key=f"ens_grp_{idx}",
                )
            )
        # Add 2 no-scale episodes to verify mixed masking works in vectorized ensemble mode.
        for idx, cond in enumerate([0.55, 0.75]):
            raw_ns = _make_gaggimate_v8_export(
                shot_id=f"ens_noscale_{idx}",
                with_scale=False,
                puck_conductance=cond,
                dose_in="18.0",
                dose_out="36.0",
                timestamp=1796600000 + idx * 120,
            )
            episodes.append(
                parse_gaggimate_export_payload(
                    raw_ns,
                    trust_weight=0.25,
                    context_group_key=f"ens_ns_grp_{idx}",
                )
            )

        # Invalid ensemble configs must be rejected.
        for bad_kwargs in (
            {"ensemble_size": 0},
            {"ensemble_size": 300},
            {"ensemble_size": 4, "ensemble_pool_size": 2},
            {"ensemble_size": 4, "ensemble_pool_size": 300},
            {"ensemble_size": 1, "ensemble_pool_size": 4},
            {"early_stopping_patience": -1},
            {"early_stopping_min_rel_delta": -0.05},
            {"prior_anchor_weight": -0.1},
            {"aleatoric_nll_weight": -1.0},
            {"scheduled_sampling_prob": -0.1},
            {"scheduled_sampling_prob": 1.25},
            {"max_episode_steps": 4},
            {"device": "tpu"},
        ):
            with self.assertRaises(ValueError):
                HydraulicWorldModelConfig(**bad_kwargs)  # type: ignore[arg-type]

        train_eps, val_eps = split_episodes_group_stratified(episodes, val_fraction=0.25, seed=19)
        cfg = HydraulicWorldModelConfig(
            hidden_dim=16,
            num_layers=1,
            ensemble_size=6,
            epochs=25,
            batch_size=4,
            learning_rate=6e-3,
            prior_anchor_weight=1e-3,
            use_bootstrap=True,
            rollout_prefix_steps=12,
            device="cpu",
            seed=19,
        )
        trainer = HydraulicWorldModelTrainer(cfg)
        model, losses = trainer.train(train_eps)
        self.assertIsInstance(model, VectorizedHydraulicGRUEnsemble)
        self.assertLess(losses[-1], losses[0] * 0.65)

        val_metrics = trainer.evaluate(model, val_eps)
        self.assertEqual(val_metrics.ensemble_size, 6)
        self.assertEqual(val_metrics.non_finite_count, 0)
        self.assertIsNotNone(val_metrics.rollout_pressure_rmse_bar)
        self.assertIsNotNone(val_metrics.rollout_pump_flow_rmse_ml_s)
        self.assertIsNotNone(val_metrics.rollout_virtual_weight_mae_g)
        self.assertIsNotNone(val_metrics.rollout_virtual_terminal_mae_g)
        self.assertIsNotNone(val_metrics.pressure_epistemic_std_bar)
        self.assertIsNotNone(val_metrics.virtual_scale_epistemic_std_g)
        self.assertIsNotNone(val_metrics.pressure_interval_95_coverage)
        self.assertIsNotNone(val_metrics.rollout_pressure_95_coverage)
        # Anchored-MAP + bootstrap must keep genuine non-zero epistemic dispersion across members.
        self.assertGreater(val_metrics.pressure_epistemic_std_bar, 1e-4)  # type: ignore[arg-type]
        self.assertGreater(val_metrics.virtual_scale_epistemic_std_g, 1e-4)  # type: ignore[arg-type]

        # Autoregressive rollout returns exact (K, B, T) finite tensors.
        assert isinstance(model, VectorizedHydraulicGRUEnsemble)
        t_val = build_episode_tensors(val_eps[0], mask_scale_inputs=True)
        roll = model.rollout_autoregressive(
            torch.from_numpy(t_val.inputs).unsqueeze(0),
            dt_s=t_val.dt_s,
            prefix_steps=12,
            mask_scale_inputs=True,
        )
        self.assertEqual(tuple(roll.pressure_bar.shape), (6, 1, t_val.inputs.shape[0]))
        self.assertTrue(bool(torch.all(torch.isfinite(roll.pressure_bar)).item()))
        self.assertTrue(bool(torch.all(torch.isfinite(roll.integrated_weight_g)).item()))

        # Pickle-free v2 base64 checkpoint round-trip reproduces ensemble predictions identically.
        ckpt = export_world_model_checkpoint(model, cfg, train_loss_history=losses)
        self.assertEqual(ckpt["format"], CHECKPOINT_FORMAT_V2)
        self.assertFalse(any(k.startswith("anchor_") for k in ckpt["weights"]))
        reloaded, reloaded_cfg = load_world_model_checkpoint(ckpt)
        self.assertIsInstance(reloaded, VectorizedHydraulicGRUEnsemble)
        self.assertEqual(reloaded_cfg, cfg)
        p1 = trainer.predict_episode(model, val_eps[0], mask_scale_inputs=True)
        p2 = trainer.predict_episode(reloaded, val_eps[0], mask_scale_inputs=True)
        np.testing.assert_allclose(p1.pressure_bar, p2.pressure_bar, atol=1e-5)
        np.testing.assert_allclose(p1.integrated_weight_g, p2.integrated_weight_g, atol=1e-5)
        assert p1.pressure_epistemic_std_bar is not None and p2.pressure_epistemic_std_bar is not None
        np.testing.assert_allclose(p1.pressure_epistemic_std_bar, p2.pressure_epistemic_std_bar, atol=1e-5)

        # Zero-trust v2 checkpoint validation rejects corrupted base64, wrong byte length, and NaN weights.
        bad_b64 = json.loads(json.dumps(ckpt))
        bad_b64["weights"]["in_bias"]["b64"] = "!!!not-base64!!!"
        with self.assertRaises(ValueError):
            load_world_model_checkpoint(bad_b64)

        bad_len = json.loads(json.dumps(ckpt))
        bad_len["weights"]["in_bias"]["b64"] = base64.b64encode(b"\x00\x00\x00\x00").decode("ascii")
        with self.assertRaises(ValueError):
            load_world_model_checkpoint(bad_len)

        bad_nan = json.loads(json.dumps(ckpt))
        nan_arr = np.full(tuple(bad_nan["weights"]["in_bias"]["shape"]), np.nan, dtype="<f4")
        bad_nan["weights"]["in_bias"]["b64"] = base64.b64encode(nan_arr.tobytes()).decode("ascii")
        with self.assertRaises(ValueError):
            load_world_model_checkpoint(bad_nan)

    def test_neubay_ensemble_counterfactual_pressure_drop_lowers_rollout_pressure_and_flow(self) -> None:
        import torch

        episodes: list[HydraulicTrainingEpisode] = []
        combos = [
            (4.5, 0.52),
            (4.5, 0.72),
            (6.0, 0.56),
            (6.0, 0.76),
            (7.5, 0.54),
            (7.5, 0.74),
            (9.0, 0.52),
            (9.0, 0.72),
        ]
        for idx, (p_set, cond) in enumerate(combos):
            raw = _make_gaggimate_v8_export(
                shot_id=f"cf_{idx}",
                with_scale=True,
                puck_conductance=cond,
                steady_pressure_bar=p_set,
                dose_in="18.0",
                timestamp=1796700000 + idx * 90,
            )
            episodes.append(
                parse_gaggimate_export_payload(
                    raw,
                    trust_weight=1.0,
                    context_group_key=f"cf_grp_{idx}",
                )
            )

        cfg = HydraulicWorldModelConfig(
            hidden_dim=16,
            num_layers=1,
            ensemble_size=4,
            epochs=35,
            batch_size=4,
            learning_rate=8e-3,
            prior_anchor_weight=1e-3,
            use_bootstrap=True,
            rollout_prefix_steps=12,
            scheduled_sampling_prob=0.75,
            device="cpu",
            seed=23,
        )
        trainer = HydraulicWorldModelTrainer(cfg)
        model, _losses = trainer.train(episodes)
        assert isinstance(model, VectorizedHydraulicGRUEnsemble)

        # Confirm closed-loop autoregressive rollout tracks pressure accurately.
        metrics = trainer.evaluate(model, episodes)
        self.assertEqual(metrics.non_finite_count, 0)
        self.assertIsNotNone(metrics.rollout_pressure_rmse_bar)
        self.assertLess(metrics.rollout_pressure_rmse_bar, 1.0)  # type: ignore[arg-type]

        # Build a counterfactual intervention: identical prefix & ramp, then drop P_target 9.0 -> 4.5 bar at tick 50.
        base_ep = episodes[-1]  # 9.0 bar, conductance 0.72
        t_base = build_episode_tensors(base_ep, mask_scale_inputs=True)
        x_hi = torch.from_numpy(t_base.inputs).unsqueeze(0)
        x_lo = x_hi.clone()
        x_lo[:, 50:111, 1] = 4.5 / 10.0  # lower pressure_target_next mid-shot

        roll_hi = model.rollout_autoregressive(x_hi, dt_s=t_base.dt_s, prefix_steps=12, mask_scale_inputs=True)
        roll_lo = model.rollout_autoregressive(x_lo, dt_s=t_base.dt_s, prefix_steps=12, mask_scale_inputs=True)

        # Strict causality: predictions before tick 50 must be bit-for-bit identical.
        np.testing.assert_allclose(
            roll_hi.pressure_bar[:, :, :50].numpy(),
            roll_lo.pressure_bar[:, :, :50].numpy(),
            atol=1e-6,
        )
        # Causal hydraulic response: dropping P_target by 4.5 bar lowers steady rollout pressure and beverage flow.
        p_hi_tail = float(roll_hi.pressure_bar[:, :, 62:108].mean().item())
        p_lo_tail = float(roll_lo.pressure_bar[:, :, 62:108].mean().item())
        q_hi_tail = float(roll_hi.beverage_flow_g_s[:, :, 62:108].mean().item())
        q_lo_tail = float(roll_lo.beverage_flow_g_s[:, :, 62:108].mean().item())
        self.assertGreater(p_hi_tail - p_lo_tail, 2.0)
        self.assertGreater(q_hi_tail, q_lo_tail)

    def test_neubay_pool_pruning_and_early_stopping_round_trip(self) -> None:
        episodes: list[HydraulicTrainingEpisode] = []
        for idx, cond in enumerate([0.48, 0.54, 0.60, 0.66, 0.72, 0.78, 0.84, 0.90]):
            raw = _make_gaggimate_v8_export(
                shot_id=f"pool_{idx}",
                with_scale=True,
                puck_conductance=cond,
                steady_pressure_bar=6.0 + 1.0 * (idx % 4),
                dose_in="18.0",
                timestamp=1796800000 + idx * 90,
            )
            episodes.append(
                parse_gaggimate_export_payload(
                    raw,
                    trust_weight=1.0,
                    context_group_key=f"pool_grp_{idx}",
                )
            )
        train_eps, val_eps = split_episodes_group_stratified(episodes, val_fraction=0.25, seed=31)

        cfg = HydraulicWorldModelConfig(
            hidden_dim=16,
            num_layers=1,
            ensemble_size=4,
            ensemble_pool_size=8,
            epochs=30,
            early_stopping_patience=2,
            early_stopping_min_rel_delta=0.50,  # strict 50% threshold triggers clean early stop after ramp
            batch_size=4,
            learning_rate=6e-3,
            prior_anchor_weight=1e-3,
            use_bootstrap=True,
            rollout_prefix_steps=12,
            scheduled_sampling_prob=0.5,
            device="cpu",
            seed=31,
        )
        trainer = HydraulicWorldModelTrainer(cfg)
        model, losses = trainer.train(train_eps, val_episodes=val_eps)
        self.assertIsInstance(model, VectorizedHydraulicGRUEnsemble)
        assert isinstance(model, VectorizedHydraulicGRUEnsemble)
        # Pruned from pool of 8 -> top 4 members, and early stopping halted before all 30 epochs.
        self.assertEqual(model.ensemble_size, 4)
        self.assertEqual(tuple(model.in_weight.shape), (4, 15, 16))
        self.assertEqual(tuple(model.puck_w1_weight.shape), (4, 4, 16))
        self.assertLess(len(losses), cfg.epochs)

        # Invalid member selections must fail zero-trust checks.
        with self.assertRaises(ValueError):
            model.select_members([])
        with self.assertRaises(ValueError):
            model.select_members([0, 0])
        with self.assertRaises(ValueError):
            model.select_members([0, 99])

        # Exported v2 checkpoint retains target K=4 shapes, calibration scales, and round-trips identically.
        ckpt = export_world_model_checkpoint(model, cfg, train_loss_history=losses)
        reloaded, reloaded_cfg = load_world_model_checkpoint(ckpt)
        self.assertEqual(reloaded_cfg, cfg)
        self.assertIsInstance(reloaded, VectorizedHydraulicGRUEnsemble)
        assert isinstance(reloaded, VectorizedHydraulicGRUEnsemble)
        self.assertEqual(reloaded.ensemble_size, 4)
        self.assertAlmostEqual(float(reloaded.cal_1step_p_scale.item()), float(model.cal_1step_p_scale.item()), places=5)
        self.assertAlmostEqual(float(reloaded.cal_rollout_p_scale.item()), float(model.cal_rollout_p_scale.item()), places=5)

        # Zero-trust check rejects non-positive calibration scale in checkpoint.
        bad_cal = json.loads(json.dumps(ckpt))
        import base64
        bad_cal["weights"]["cal_rollout_p_scale"]["b64"] = base64.b64encode(
            np.asarray([-0.5], dtype="<f4").tobytes()
        ).decode("ascii")
        with self.assertRaises(ValueError):
            load_world_model_checkpoint(bad_cal)
        p1 = trainer.predict_episode(model, val_eps[0], mask_scale_inputs=True)
        p2 = trainer.predict_episode(reloaded, val_eps[0], mask_scale_inputs=True)
        np.testing.assert_allclose(p1.pressure_bar, p2.pressure_bar, atol=1e-5)

    def test_dual_limit_physics_caps_mass_continuity_parity_and_legacy_compat(self) -> None:
        import torch

        # Invalid boost values must be rejected.
        for bad_boost in (0.5, 0.0, -1.0, 25.0, float("nan")):
            with self.assertRaises(ValueError):
                HydraulicWorldModelConfig(low_pressure_loss_boost=bad_boost)

        # 1. Verify dual-limit 10-channel legacy physics head (without causal puck_net):
        #    (a) zero-pressure Flow-Mode still produces positive beverage flow via mass continuity c_pass * Q_pump
        #    (b) Flow-Mode active pressure cap suppresses pressure above Ptgt
        #    (c) Pressure-Mode active flow cap limits pump flow near Qtgt
        wm = VectorizedHydraulicGRUEnsemble(
            ensemble_size=2,
            hidden_dim=16,
            num_layers=1,
            dual_limit_physics=True,
            causal_puck_permeability=False,
        ).eval()
        with torch.no_grad():
            wm.head_weight.zero_()
            wm.head_bias.zero_()
            wm.head_bias[:, 0] = 1.5    # strong positive free dp_res (+3.0 bar/step)
            wm.head_bias[:, 1] = 2.0    # high alpha_ctrl (~0.88)
            wm.head_bias[:, 2] = 4.0    # high Darcy g_pump (~4.0)
            wm.head_bias[:, 3] = -8.0   # near-zero Darcy g_bev so flow tests c_pass directly
            wm.head_bias[:, 9] = 4.0    # high c_pass = sigmoid(2.5) ~ 0.92

            # Flow Mode with Ptgt = 3.0 bar cap & Qtgt = 3.5 ml/s target starting saturated (wp = 60 ml) at P = 0.05 bar.
            x_fl = torch.zeros((1, 8, 14), dtype=torch.float32)
            x_fl[:, :, 0] = 0.005   # 0.05 bar
            x_fl[:, :, 1] = 0.30    # 3.0 bar pressure cap
            x_fl[:, :, 2] = 3.5 / 6.0
            x_fl[:, :, 3] = 3.5 / 6.0
            x_fl[:, :, 4] = 1.0     # 60 ml water pumped (saturated puck: 1 - hs_gate ~ 0.95)
            x_fl[:, :, 6] = 1.0     # valve open
            x_fl[:, :, 8] = 1.0     # flow mode
            roll_fl = wm.rollout_autoregressive(x_fl, dt_s=0.25, prefix_steps=1, mask_scale_inputs=True)
            # Pressure stays capped near 3.0 bar despite +3.0 bar/step dp_res, AND saturated Flow-Mode continuity delivers > 2.5 g/s!
            self.assertLess(float(roll_fl.pressure_bar.max().item()), 3.6)
            self.assertGreater(float(roll_fl.beverage_flow_g_s[:, :, -1].mean().item()), 2.5)

            # Dry headspace fill (wp = 0 ml, t = 0) must NOT inject phantom pre-infusion beverage flow!
            x_dry = x_fl.clone()
            x_dry[:, :, 4] = 0.0    # 0 ml pumped -> sat_gate = 0.0 at t=0
            roll_dry = wm.rollout_autoregressive(x_dry, dt_s=0.25, prefix_steps=1, mask_scale_inputs=True)
            self.assertLess(float(roll_dry.beverage_flow_g_s[:, :, 0].mean().item()), 0.05)

            # Pressure Mode with Ptgt = 9.0 bar & tight Qtgt = 2.0 ml/s flow cap -> pump flow stays capped near 2.0 ml/s
            # AND Pressure Mode never adds c_pass phantom flow (g_bev ~ 0 => bev flow ~ 0)!
            x_pm = torch.zeros((1, 8, 14), dtype=torch.float32)
            x_pm[:, :, 0] = 0.20    # 2.0 bar
            x_pm[:, :, 1] = 0.90    # 9.0 bar target
            x_pm[:, :, 2] = 2.0 / 6.0
            x_pm[:, :, 3] = 2.0 / 6.0  # 2.0 ml/s flow cap
            x_pm[:, :, 4] = 1.0     # 60 ml water pumped
            x_pm[:, :, 6] = 1.0     # valve open
            x_pm[:, :, 7] = 1.0     # pressure mode
            roll_pm = wm.rollout_autoregressive(x_pm, dt_s=0.25, prefix_steps=1, mask_scale_inputs=True)
            self.assertLess(float(roll_pm.pump_flow_ml_s.max().item()), 2.6)
            self.assertLess(float(roll_pm.beverage_flow_g_s.max().item()), 0.05)

            # Exact parity between forward(x_roll) and rollout_autoregressive(x_fl) on dual-limit physics!
            t_len = x_fl.shape[1]
            x_pf = x_fl.unsqueeze(0).expand(2, 1, t_len, 14).clone()
            x_pf[:, :, 1:, 0] = roll_fl.pressure_bar[:, :, :-1] / 10.0
            x_pf[:, :, 1:, 2] = roll_fl.pump_flow_ml_s[:, :, :-1] / 6.0
            wp_base = x_fl[:, 0, 4].view(1, 1, 1) * 60.0
            wp_inc = torch.cumsum(roll_fl.pump_flow_ml_s[:, :, :-1] * 0.25, dim=2)
            x_pf[:, :, 1:, 4] = torch.clamp((wp_base + wp_inc) / 60.0, 0.0, 8.5)
            fp, fqp, fqb, *_ = wm.forward(x_pf, dt_s=0.25)
            self.assertLess(float(torch.max(torch.abs(fp - roll_fl.pressure_bar)).item()), 1e-5)
            self.assertLess(float(torch.max(torch.abs(fqp - roll_fl.pump_flow_ml_s)).item()), 1e-5)
            self.assertLess(float(torch.max(torch.abs(fqb - roll_fl.beverage_flow_g_s)).item()), 1e-5)

        # 2. Verify legacy 9-channel v2 checkpoint still loads cleanly with dual_limit_physics=False and causal_puck_permeability=False!
        legacy_cfg = HydraulicWorldModelConfig(
            hidden_dim=16,
            ensemble_size=2,
            dual_limit_physics=False,
            causal_puck_permeability=False,
            low_pressure_loss_boost=1.0,
            device="cpu",
        )
        wm_leg = VectorizedHydraulicGRUEnsemble(
            ensemble_size=2,
            hidden_dim=16,
            num_layers=1,
            dual_limit_physics=False,
            causal_puck_permeability=False,
        )
        ckpt_leg = export_world_model_checkpoint(wm_leg, legacy_cfg)
        # Strip new keys to simulate a real pre-upgrade checkpoint file on disk.
        ckpt_leg["config"].pop("dual_limit_physics", None)
        ckpt_leg["config"].pop("causal_puck_permeability", None)
        ckpt_leg["config"].pop("puck_hidden_dim", None)
        ckpt_leg["config"].pop("low_pressure_loss_boost", None)
        reloaded_leg, reloaded_leg_cfg = load_world_model_checkpoint(ckpt_leg)
        self.assertIsInstance(reloaded_leg, VectorizedHydraulicGRUEnsemble)
        assert isinstance(reloaded_leg, VectorizedHydraulicGRUEnsemble)
        self.assertFalse(reloaded_leg.dual_limit_physics)
        self.assertFalse(reloaded_leg.causal_puck_permeability)
        self.assertEqual(reloaded_leg.head_out_dim, 9)
        self.assertEqual(tuple(reloaded_leg.in_weight.shape), (2, 14, 16))
        self.assertFalse(reloaded_leg_cfg.dual_limit_physics)
        self.assertFalse(reloaded_leg_cfg.causal_puck_permeability)

    def test_causal_puck_permeability_zero_cmd_leakage_darcy_monotonicity_and_sim_parity(self) -> None:
        import torch
        from espresso_rl.domain.neubay_policy import (
            BrewStylePrior,
            PolicySafetyConfig,
            build_bean_taste_context,
            policy_obs_dim,
        )
        from espresso_rl.domain.preference_reward import BeanPreferenceHistory
        from espresso_rl.optimizers.neubay_actor_critic import (
            NeubayClosedLoopSimulator,
            PolicyShotContext,
            RecurrentTanhGaussianActor,
        )
        from test_neubay_actor_critic import _make_dummy_reward_artifact

        # 1. Invalid puck_hidden_dim and invalid puck_log_g0 inputs must fail zero-trust checks.
        for bad_ph in (0, 2, 256):
            with self.assertRaises(ValueError):
                HydraulicWorldModelConfig(puck_hidden_dim=bad_ph)
            with self.assertRaises(ValueError):
                VectorizedHydraulicGRUEnsemble(ensemble_size=2, hidden_dim=16, puck_hidden_dim=bad_ph)

        wm_chk = VectorizedHydraulicGRUEnsemble(ensemble_size=2, hidden_dim=16, causal_puck_permeability=True)
        x_tiny = torch.zeros((2, 6, 14), dtype=torch.float32)
        with self.assertRaises(ValueError):
            wm_chk(x_tiny, puck_log_g0=float("nan"))
        with self.assertRaises(ValueError):
            wm_chk(x_tiny, puck_log_g0=torch.tensor([0.0, float("inf")]))
        with self.assertRaises(ValueError):
            wm_chk(x_tiny, puck_log_g0=torch.zeros((3,)))

        # 2. Pure domain puck log(G_0) estimator: distinguishes coarse vs fine pucks, supports no-scale
        #    pump fallback, and returns default when unobserved.
        ep_fine = parse_gaggimate_export_payload(
            _make_gaggimate_v8_export(shot_id="g0_fine", with_scale=True, puck_conductance=0.40, steady_pressure_bar=9.0),
            trust_weight=1.0,
        )
        ep_coarse = parse_gaggimate_export_payload(
            _make_gaggimate_v8_export(shot_id="g0_coarse", with_scale=True, puck_conductance=2.40, steady_pressure_bar=2.5),
            trust_weight=1.0,
        )
        ep_noscale = parse_gaggimate_export_payload(
            _make_gaggimate_v8_export(shot_id="g0_noscale", with_scale=False, puck_conductance=0.70, steady_pressure_bar=8.0),
            trust_weight=0.25,
        )
        g0_fine, obs_fine = estimate_episode_puck_log_conductance(ep_fine)
        g0_coarse, obs_coarse = estimate_episode_puck_log_conductance(ep_coarse)
        g0_noscale, obs_noscale = estimate_episode_puck_log_conductance(ep_noscale)
        self.assertTrue(obs_fine and obs_coarse and obs_noscale)
        self.assertGreater(g0_coarse, g0_fine + 1.0)
        self.assertGreaterEqual(g0_fine, WORLD_MODEL_PUCK_LOG_G0_RANGE[0])
        self.assertLessEqual(g0_coarse, WORLD_MODEL_PUCK_LOG_G0_RANGE[1])

        empty_seq = FixedCadenceShotSequence(
            sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
            pressure_bar=np.zeros(8, dtype=np.float32),
            pressure_target_bar=np.zeros(8, dtype=np.float32),
            pump_flow_ml_s=np.zeros(8, dtype=np.float32),
            pump_flow_target_ml_s=np.zeros(8, dtype=np.float32),
            beverage_flow_g_s=np.zeros(8, dtype=np.float32),
            weight_g=np.zeros(8, dtype=np.float32),
            temperature_c=np.full(8, 93.0, dtype=np.float32),
            temperature_target_c=np.full(8, 93.0, dtype=np.float32),
            pump_target_mode=np.full(8, PUMP_TARGET_MODE_PRESSURE, dtype=np.uint8),
            valve_open=np.ones(8, dtype=np.uint8),
        )
        ep_empty = HydraulicTrainingEpisode(
            episode_id="empty_cold",
            source_adapter="test",
            sequence=empty_seq,
            water_pumped_ml=np.zeros(8, dtype=np.float32),
            scale_observed_mask=np.zeros(8, dtype=np.uint8),
            weight_source=WeightSource.NONE,
        )
        g0_empty, obs_empty = estimate_episode_puck_log_conductance(ep_empty)
        self.assertFalse(obs_empty)
        self.assertAlmostEqual(g0_empty, WORLD_MODEL_PUCK_LOG_G0_DEFAULT, places=6)

        # 3. Structural zero-leakage proof: in Pressure Mode, g_bev and g_pump have EXACT ZERO dependence
        #    on cmd_p, cmd_q, and mode (zero gradient w.r.t. command channels in forward)!
        x_grad = torch.zeros((1, 10, 14), dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            x_grad[:, :, 0] = 0.6
            x_grad[:, :, 1] = 0.9
            x_grad[:, :, 4] = 0.8
            x_grad[:, :, 6] = 1.0
            x_grad[:, :, 7] = 1.0
        g0_t = torch.tensor([0.2], dtype=torch.float32)
        _pp, _pqp, pqb, *_ = wm_chk(x_grad, dt_s=0.25, puck_log_g0=g0_t)
        # Note: pred_pressure is detached in p_drive inside _decode_physics, so ANY dependence of pqb
        # on x[..., 1] (cmd_p) or x[..., 3] (cmd_q) would ONLY exist if g_bev leaked command inputs!
        pqb.sum().backward()
        assert x_grad.grad is not None
        self.assertEqual(float(x_grad.grad[:, :, 1].abs().max().item()), 0.0)
        self.assertEqual(float(x_grad.grad[:, :, 3].abs().max().item()), 0.0)

        # 4. Train on a SEVERELY CONFOUNDED synthetic dataset (coarse pucks ONLY at 2.5 bar, fine pucks ONLY at 9.0 bar)
        #    and prove WM-v2 STILL preserves strict fixed-puck Darcy monotonicity: Q(9 bar) > Q(6 bar) > Q(3 bar)!
        conf_eps: list[HydraulicTrainingEpisode] = []
        conf_pairs = [
            (2.5, 1.80), (2.5, 2.20), (3.0, 1.50), (3.0, 1.90),
            (8.5, 0.42), (9.0, 0.38), (9.0, 0.48), (9.5, 0.35),
        ]
        for idx, (p_set, cond) in enumerate(conf_pairs):
            raw = _make_gaggimate_v8_export(
                shot_id=f"conf_{idx}",
                with_scale=True,
                puck_conductance=cond,
                steady_pressure_bar=p_set,
                dose_in="18.0",
                timestamp=1796900000 + idx * 60,
            )
            conf_eps.append(parse_gaggimate_export_payload(raw, trust_weight=1.0, context_group_key=f"cg_{idx}"))

        cfg = HydraulicWorldModelConfig(
            hidden_dim=16,
            num_layers=1,
            ensemble_size=4,
            epochs=25,
            batch_size=4,
            learning_rate=8e-3,
            causal_puck_permeability=True,
            puck_hidden_dim=12,
            rollout_prefix_steps=12,
            scheduled_sampling_prob=0.5,
            device="cpu",
            seed=29,
        )
        trainer = HydraulicWorldModelTrainer(cfg)
        model, _losses = trainer.train(conf_eps)
        assert isinstance(model, VectorizedHydraulicGRUEnsemble)
        self.assertTrue(model.causal_puck_permeability)

        # Exact parity between forward(x_pf) and rollout_autoregressive(x) with causal puck_net!
        t_probe = build_episode_tensors(ep_coarse, mask_scale_inputs=True)
        x_pr = torch.from_numpy(t_probe.inputs[:40]).unsqueeze(0)
        g0_pr = torch.tensor([t_probe.puck_log_g0], dtype=torch.float32)
        roll_pr = model.rollout_autoregressive(x_pr, dt_s=0.25, prefix_steps=1, mask_scale_inputs=True, puck_log_g0=g0_pr)
        x_pf = x_pr.unsqueeze(0).expand(4, 1, 40, 14).clone()
        x_pf[:, :, 1:, 0] = roll_pr.pressure_bar[:, :, :-1] / 10.0
        x_pf[:, :, 1:, 2] = roll_pr.pump_flow_ml_s[:, :, :-1] / 6.0
        wp_base = x_pr[:, 0, 4].view(1, 1, 1) * 60.0
        wp_inc = torch.cumsum(roll_pr.pump_flow_ml_s[:, :, :-1] * 0.25, dim=2)
        x_pf[:, :, 1:, 4] = torch.clamp((wp_base + wp_inc) / 60.0, 0.0, 8.5)
        fp, fqp, fqb, *_ = model.forward(x_pf, dt_s=0.25, puck_log_g0=g0_pr)
        self.assertLess(float(torch.max(torch.abs(fp - roll_pr.pressure_bar)).item()), 1e-5)
        self.assertLess(float(torch.max(torch.abs(fqp - roll_pr.pump_flow_ml_s)).item()), 1e-5)
        self.assertLess(float(torch.max(torch.abs(fqb - roll_pr.beverage_flow_g_s)).item()), 1e-5)

        # Fixed-puck counterfactual pressure sweep at 3 / 6 / 9 bar must be strictly monotonic!
        x_sw_base = torch.from_numpy(t_probe.inputs[:100]).unsqueeze(0).clone()
        x_sw_base[..., 3] = 0.0
        x_sw_base[..., 6] = 1.0
        x_sw_base[..., 7] = 1.0
        x_sw_base[..., 8] = 0.0
        flows_by_p: list[float] = []
        for p_bar in (3.0, 6.0, 9.0):
            x_sw = x_sw_base.clone()
            x_sw[..., 1] = p_bar / 10.0
            r_sw = model.rollout_autoregressive(x_sw, dt_s=0.25, prefix_steps=0, mask_scale_inputs=True, puck_log_g0=g0_pr)
            flows_by_p.append(float(r_sw.beverage_flow_g_s[:, :, 24:].mean().item()))
        self.assertGreater(flows_by_p[1], flows_by_p[0])
        self.assertGreater(flows_by_p[2], flows_by_p[1])

        # 5. NeubayClosedLoopSimulator integrates WM-v2 cleanly (pins puck_log_g0 inside simulator, hidden from Actor).
        rew_art = _make_dummy_reward_artifact(emb_dim=8)
        safety = PolicySafetyConfig()
        obs_d = policy_obs_dim(8, dual_limit=True)
        actor = RecurrentTanhGaussianActor(obs_d, rnn_hidden_dim=16, mlp_hidden_dim=16, dual_limit=True).eval()
        sim = NeubayClosedLoopSimulator(model, rew_art, safety, device=torch.device("cpu"))
        sp = BrewStylePrior.classic_9bar()
        b_ctx = build_bean_taste_context(
            rew_art, BeanPreferenceHistory.empty(), dose_in_g=18.0, target_yield_hint_g=36.0, style_prior=sp
        )
        ctxs = [
            PolicyShotContext("s_fine", "u1", ep_fine, BeanPreferenceHistory.empty(), 0.0, 36.0, b_ctx, 0.0, sp),
            PolicyShotContext("s_coarse", "u1", ep_coarse, BeanPreferenceHistory.empty(), 0.0, 36.0, b_ctx, 0.0, sp),
        ]
        sim_out = sim.rollout_batch(
            actor,
            ctxs,
            rng=np.random.default_rng(7),
            deterministic=True,
            seed_prefix_prob=0.0,
            max_seed_prefix_steps=0,
            fixed_member_indices=[0, 0],
        )
        self.assertEqual(sim_out.safety_violations, 0)
        # On the exact same actor and same WM member, the coarse puck reaches target yield faster than the fine puck!
        self.assertLess(float(sim_out.shot_times_s[1]), float(sim_out.shot_times_s[0]))

    def test_mass_conserving_pressure_mode_flow_cap_drops_pressure_and_couples_bev_flow(self) -> None:
        import torch

        wm = VectorizedHydraulicGRUEnsemble(
            ensemble_size=2,
            hidden_dim=16,
            num_layers=1,
            dual_limit_physics=True,
            causal_puck_permeability=False,
        ).eval()
        with torch.no_grad():
            wm.head_weight.zero_()
            wm.head_bias.zero_()
            wm.head_bias[:, 0] = 0.0    # neutral pressure residual
            wm.head_bias[:, 1] = 2.0    # alpha_ctrl ~ 0.88
            wm.head_bias[:, 2] = 1.5    # high Darcy g_pump (~1.7)
            wm.head_bias[:, 3] = 1.4    # high Darcy g_bev (~1.6)
            wm.head_bias[:, 7] = -6.0   # tiny q_fill
            wm.head_bias[:, 9] = 0.0

            # Saturated coarse puck in Pressure Mode with P_cmd = 9.0 bar and tight Q_cmd = 0.6 ml/s cap.
            x_cap = torch.zeros((1, 20, 14), dtype=torch.float32)
            x_cap[:, :, 0] = 0.90        # starts at 9.0 bar
            x_cap[:, :, 1] = 0.90        # P_cmd = 9.0 bar
            x_cap[:, :, 2] = 0.6 / 6.0   # prev Q_pump = 0.6 ml/s
            x_cap[:, :, 3] = 0.6 / 6.0   # tight Q_cmd = 0.6 ml/s cap
            x_cap[:, :, 4] = 1.2         # 72 ml pumped (saturated: sat_gate ~ 0.97)
            x_cap[:, :, 6] = 1.0         # valve open
            x_cap[:, :, 7] = 1.0         # pressure mode
            roll_cap = wm.rollout_autoregressive(x_cap, dt_s=0.25, prefix_steps=1, mask_scale_inputs=True)

            # 1. Pressure MUST relax downward well below 9.0 bar toward Darcy equilibrium P_eq!
            p_end = float(roll_cap.pressure_bar[:, :, -1].mean().item())
            qp_end = float(roll_cap.pump_flow_ml_s[:, :, -1].mean().item())
            qb_end = float(roll_cap.beverage_flow_g_s[:, :, -1].mean().item())
            self.assertLess(p_end, 4.0)
            self.assertLess(qp_end, 1.0)
            # 2. Incompressible mass continuity: saturated Q_bev NEVER violates Q_bev <= 1.15 * Q_pump + 0.1!
            self.assertLessEqual(qb_end, 1.15 * qp_end + 0.1)

            # 3. Exact < 1e-5 parity between forward(x_pf) and rollout_autoregressive(x_cap) under active Q_cap!
            t_len = x_cap.shape[1]
            x_pf = x_cap.unsqueeze(0).expand(2, 1, t_len, 14).clone()
            x_pf[:, :, 1:, 0] = roll_cap.pressure_bar[:, :, :-1] / 10.0
            x_pf[:, :, 1:, 2] = roll_cap.pump_flow_ml_s[:, :, :-1] / 6.0
            wp_base = x_cap[:, 0, 4].view(1, 1, 1) * 60.0
            wp_inc = torch.cumsum(roll_cap.pump_flow_ml_s[:, :, :-1] * 0.25, dim=2)
            x_pf[:, :, 1:, 4] = torch.clamp((wp_base + wp_inc) / 60.0, 0.0, 8.5)
            fp, fqp, fqb, *_ = wm.forward(x_pf, dt_s=0.25)
            self.assertLess(float(torch.max(torch.abs(fp - roll_cap.pressure_bar)).item()), 1e-5)
            self.assertLess(float(torch.max(torch.abs(fqp - roll_cap.pump_flow_ml_s)).item()), 1e-5)
            self.assertLess(float(torch.max(torch.abs(fqb - roll_cap.beverage_flow_g_s)).item()), 1e-5)

            # 4. Unconstrained Pressure Mode (Q_cmd = 8.0 ml/s) stays high-pressure & high-flow!
            x_unc = x_cap.clone()
            x_unc[:, :, 3] = 8.0 / 6.0
            roll_unc = wm.rollout_autoregressive(x_unc, dt_s=0.25, prefix_steps=1, mask_scale_inputs=True)
            self.assertGreater(float(roll_unc.pressure_bar[:, :, -1].mean().item()), 8.0)
            self.assertGreater(float(roll_unc.beverage_flow_g_s[:, :, -1].mean().item()), qb_end + 1.0)


if __name__ == "__main__":
    unittest.main()
