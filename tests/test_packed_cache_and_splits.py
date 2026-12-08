from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from espresso_rl.adapters.gaggimate_shot_export import (
    FileHydraulicWorldModelStore,
    parse_gaggimate_export_payload,
)
from espresso_rl.adapters.packed_hydraulic_cache import (
    PackedHydraulicCacheSource,
    build_packed_hydraulic_cache,
    manifest_path_for,
)
from espresso_rl.application.hydraulic_world_model_training import (
    HydraulicWorldModelTrainingService,
    split_episodes_train_val_test,
)
from espresso_rl.domain.hydraulic_world_model import HydraulicTrainingEpisode, build_episode_tensors
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    HydraulicWorldModelConfig,
    VectorizedHydraulicGRUEnsemble,
)

# Reuse synthetic fixture builder from existing world-model tests.
from test_hydraulic_world_model_training import _make_gaggimate_v8_export


class PackedCacheAndSplitTests(unittest.TestCase):
    def _build_fixture_episodes(self, count: int = 12) -> list[HydraulicTrainingEpisode]:
        episodes: list[HydraulicTrainingEpisode] = []
        for idx in range(count):
            with_scale = idx % 3 != 0
            raw = _make_gaggimate_v8_export(
                shot_id=f"cache_ep_{idx}",
                with_scale=with_scale,
                puck_conductance=0.50 + 0.03 * (idx % 6),
                steady_pressure_bar=5.5 + 1.0 * (idx % 4),
                dose_in=f"{17.5 + 0.2 * (idx % 4):.1f}",
                dose_out="36.0",
                timestamp=1797000000 + idx * 100,
            )
            raw["samples"] = raw["samples"][: 95 + (idx % 4) * 8]
            episodes.append(
                parse_gaggimate_export_payload(
                    raw,
                    trust_weight=1.0 if idx % 2 == 0 else 0.25,
                    source_adapter="gaggimate_local" if idx % 2 == 0 else "gaggimate_ext",
                    context_group_key=f"user_{idx % 8}",
                )
            )
        return episodes

    def test_packed_cache_lossless_round_trip_dedupes_highest_trust_and_rejects_tampering(self) -> None:
        episodes = self._build_fixture_episodes(10)
        # Inject duplicate episode with lower trust weight (must NOT overwrite trust=1.0 version).
        ep0_raw = _make_gaggimate_v8_export(
            shot_id="cache_ep_0",
            with_scale=False,
            puck_conductance=0.50,
            steady_pressure_bar=5.5,
            dose_in="17.5",
            dose_out="36.0",
            timestamp=1797000000,
        )
        ep0_raw["samples"] = ep0_raw["samples"][:95]
        low_trust_dup = parse_gaggimate_export_payload(
            ep0_raw,
            trust_weight=0.25,
            source_adapter="gaggimate_ext",
            context_group_key="user_0",
        )
        self.assertEqual(low_trust_dup.episode_id, episodes[0].episode_id)

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "corpus.npz"
            summary = build_packed_hydraulic_cache([low_trust_dup, *episodes], cache_path)
            self.assertEqual(summary.episode_count, 10)
            self.assertEqual(summary.duplicates_dropped, 1)
            self.assertTrue(cache_path.exists())
            self.assertTrue(manifest_path_for(cache_path).exists())

            reloaded = PackedHydraulicCacheSource(cache_path).list_episodes()
            self.assertEqual(len(reloaded), 10)
            by_id_orig = {ep.episode_id: ep for ep in episodes}
            for ep_r in reloaded:
                ep_o = by_id_orig[ep_r.episode_id]
                self.assertEqual(ep_r.trust_weight, ep_o.trust_weight)
                self.assertEqual(ep_r.source_adapter, ep_o.source_adapter)
                self.assertEqual(ep_r.context_group_key, ep_o.context_group_key)
                self.assertEqual(ep_r.weight_source, ep_o.weight_source)
                self.assertEqual(ep_r.dose_observed, ep_o.dose_observed)
                self.assertEqual(ep_r.dose_in_g, ep_o.dose_in_g)
                self.assertEqual(ep_r.terminal_yield_observed, ep_o.terminal_yield_observed)
                self.assertEqual(ep_r.terminal_yield_g, ep_o.terminal_yield_g)
                np.testing.assert_array_equal(ep_r.sequence.pressure_bar, ep_o.sequence.pressure_bar)
                np.testing.assert_array_equal(ep_r.sequence.pressure_target_bar, ep_o.sequence.pressure_target_bar)
                np.testing.assert_array_equal(ep_r.sequence.pump_flow_ml_s, ep_o.sequence.pump_flow_ml_s)
                np.testing.assert_array_equal(ep_r.sequence.beverage_flow_g_s, ep_o.sequence.beverage_flow_g_s)
                np.testing.assert_array_equal(ep_r.sequence.weight_g, ep_o.sequence.weight_g)
                np.testing.assert_array_equal(ep_r.sequence.pump_target_mode, ep_o.sequence.pump_target_mode)
                np.testing.assert_array_equal(ep_r.sequence.valve_open, ep_o.sequence.valve_open)
                np.testing.assert_array_equal(ep_r.water_pumped_ml, ep_o.water_pumped_ml)
                np.testing.assert_array_equal(ep_r.scale_observed_mask, ep_o.scale_observed_mask)
                if ep_o.estimated_beverage_flow_g_s is not None:
                    assert ep_r.estimated_beverage_flow_g_s is not None
                    np.testing.assert_array_equal(ep_r.estimated_beverage_flow_g_s, ep_o.estimated_beverage_flow_g_s)

            # Invalid trust override rejected.
            with self.assertRaises(ValueError):
                PackedHydraulicCacheSource(cache_path, trust_weight_override=1.5)

            # Tampering with `.npz` bytes must fail SHA-256 verification.
            raw_bytes = cache_path.read_bytes()
            tampered_path = Path(tmp) / "tampered.npz"
            tampered_path.write_bytes(raw_bytes[:-1] + bytes([raw_bytes[-1] ^ 0xFF]))
            manifest_path_for(tampered_path).write_text(
                manifest_path_for(cache_path).read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                PackedHydraulicCacheSource(tampered_path, verify_checksum=True).list_episodes()

            # Tampered manifest format must fail zero-trust validation.
            bad_manifest = json.loads(manifest_path_for(cache_path).read_text(encoding="utf-8"))
            bad_manifest["format"] = "wrong_format"
            manifest_path_for(cache_path).write_text(json.dumps(bad_manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                PackedHydraulicCacheSource(cache_path).list_episodes()

    def test_three_way_split_is_group_disjoint_stratified_and_test_frozen(self) -> None:
        episodes = self._build_fixture_episodes(16)
        # Ensure 12 distinct user groups across scale and no-scale shots.
        relabeled = [
            HydraulicTrainingEpisode(
                episode_id=ep.episode_id,
                source_adapter=ep.source_adapter,
                sequence=ep.sequence,
                water_pumped_ml=ep.water_pumped_ml,
                scale_observed_mask=ep.scale_observed_mask,
                weight_source=ep.weight_source,
                estimated_beverage_flow_g_s=ep.estimated_beverage_flow_g_s,
                dose_in_g=ep.dose_in_g,
                dose_observed=ep.dose_observed,
                dose_source=ep.dose_source,
                terminal_yield_g=ep.terminal_yield_g,
                terminal_yield_observed=ep.terminal_yield_observed,
                trust_weight=ep.trust_weight,
                context_group_key=f"usr_{idx % 12}",
            )
            for idx, ep in enumerate(episodes)
        ]

        tr, va, te = split_episodes_train_val_test(relabeled, val_fraction=0.15, test_fraction=0.15, seed=17)
        self.assertGreater(len(tr), 0)
        self.assertGreater(len(va), 0)
        self.assertGreater(len(te), 0)

        g_tr = {ep.effective_group_key for ep in tr}
        g_va = {ep.effective_group_key for ep in va}
        g_te = {ep.effective_group_key for ep in te}
        self.assertEqual(g_tr & g_va, set())
        self.assertEqual(g_tr & g_te, set())
        self.assertEqual(g_va & g_te, set())

        # All 3 splits retain scale-connected episodes.
        self.assertGreaterEqual(sum(1 for e in tr if e.has_scale_telemetry), 1)
        self.assertGreaterEqual(sum(1 for e in va if e.has_scale_telemetry), 1)
        self.assertGreaterEqual(sum(1 for e in te if e.has_scale_telemetry), 1)

        # Changing val_fraction preserves the exact frozen test split!
        _tr2, _va2, te2 = split_episodes_train_val_test(relabeled, val_fraction=0.25, test_fraction=0.15, seed=17)
        self.assertEqual([e.episode_id for e in te], [e.episode_id for e in te2])

        # Invalid fractions rejected.
        with self.assertRaises(ValueError):
            split_episodes_train_val_test(relabeled, val_fraction=0.5, test_fraction=0.4)

    def test_darcy_rollout_matches_stepwise_forward_and_service_runs_three_way_from_cache(self) -> None:
        # 1. Verify optimized fast Darcy + inverse-Darcy flow-mode rollout matches step-by-step forward() numerically.
        torch.manual_seed(7)
        model = VectorizedHydraulicGRUEnsemble(ensemble_size=4, hidden_dim=16, num_layers=1)
        model.eval()

        episodes = self._build_fixture_episodes(12)
        t_ep = build_episode_tensors(episodes[1], mask_scale_inputs=True)
        x = torch.from_numpy(t_ep.inputs).unsqueeze(0).clone()  # (1, T, 14)
        # Switch middle segment into flow-controlled mode (mode_P=0, mode_F=1) to verify inverse-Darcy equivalence too!
        x[:, 40:75, 7] = 0.0
        x[:, 40:75, 8] = 1.0
        x[:, 40:75, 3] = 2.2 / 6.0

        roll_fast = model.rollout_autoregressive(x, dt_s=t_ep.dt_s, prefix_steps=12, mask_scale_inputs=True)
        with torch.no_grad():
            hidden = None
            k, b, t_len, f_in = 4, 1, x.shape[1], x.shape[2]
            cur_p = x[:, 0, 0].unsqueeze(0).expand(k, b) * 10.0
            cur_qp = x[:, 0, 2].unsqueeze(0).expand(k, b) * 6.0
            cur_wp = x[:, 0, 4].unsqueeze(0).expand(k, b) * 60.0
            ref_p, ref_qp, ref_qb = [], [], []
            for t in range(t_len):
                step = x[:, t, :].unsqueeze(0).expand(k, b, f_in).clone()
                step[..., 9:12] = 0.0
                if t >= 12:
                    step[..., 0] = cur_p / 10.0
                    step[..., 2] = cur_qp / 6.0
                    step[..., 4] = torch.clamp(cur_wp / 60.0, 0.0, 8.5)
                pp, pqp, pqb, _iw, _fw, _sp, _sqp, _sqb, hidden = model(step.unsqueeze(2), dt_s=t_ep.dt_s, hidden=hidden)
                ref_p.append(pp[:, :, 0])
                ref_qp.append(pqp[:, :, 0])
                ref_qb.append(pqb[:, :, 0])
                if t + 1 < 12:
                    cur_p = x[:, t + 1, 0].unsqueeze(0).expand(k, b) * 10.0
                    cur_qp = x[:, t + 1, 2].unsqueeze(0).expand(k, b) * 6.0
                    cur_wp = x[:, t + 1, 4].unsqueeze(0).expand(k, b) * 60.0
                else:
                    cur_p = pp[:, :, 0]
                    cur_qp = pqp[:, :, 0]
                    if t < 12:
                        cur_wp = x[:, t, 4].unsqueeze(0).expand(k, b) * 60.0 + cur_qp * t_ep.dt_s
                    else:
                        cur_wp = cur_wp + cur_qp * t_ep.dt_s
        np.testing.assert_allclose(roll_fast.pressure_bar.numpy(), torch.stack(ref_p, dim=2).numpy(), atol=1e-5)
        np.testing.assert_allclose(roll_fast.pump_flow_ml_s.numpy(), torch.stack(ref_qp, dim=2).numpy(), atol=1e-5)
        np.testing.assert_allclose(roll_fast.beverage_flow_g_s.numpy(), torch.stack(ref_qb, dim=2).numpy(), atol=1e-5)

        # Verify flow-mode causal setpoint tracking: higher flow target raises rolled-out pump flow!
        x_hi_flow = x.clone()
        x_hi_flow[:, 40:75, 3] = 4.5 / 6.0
        roll_hi_flow = model.rollout_autoregressive(x_hi_flow, dt_s=t_ep.dt_s, prefix_steps=12, mask_scale_inputs=True)
        self.assertGreater(
            float(roll_hi_flow.pump_flow_ml_s[:, :, 45:75].mean().item()),
            float(roll_fast.pump_flow_ml_s[:, :, 45:75].mean().item()),
        )

        # 2. End-to-end 3-way training service + CLI smoke test reading directly from packed cache.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_path = tmp_path / "packed.npz"
            build_packed_hydraulic_cache(episodes, cache_path)
            ckpt_path = tmp_path / "wm.json"
            service = HydraulicWorldModelTrainingService(
                sources=[PackedHydraulicCacheSource(cache_path)],
                store=FileHydraulicWorldModelStore(ckpt_path),
                config=HydraulicWorldModelConfig(
                    hidden_dim=16,
                    ensemble_size=4,
                    ensemble_pool_size=6,
                    epochs=12,
                    batch_size=4,
                    learning_rate=6e-3,
                    scheduled_sampling_prob=0.5,
                    device="cpu",
                    seed=17,
                ),
                val_fraction=0.2,
                test_fraction=0.2,
            )
            report = service.run()
            self.assertTrue(report.checkpoint_saved)
            self.assertGreater(report.test_episode_count, 0)
            self.assertIsNotNone(report.test_metrics)
            assert report.test_metrics is not None
            self.assertEqual(report.test_metrics.ensemble_size, 4)
            self.assertEqual(report.test_metrics.non_finite_count, 0)
            self.assertIsNotNone(report.test_metrics.pressure_ci95_half_width_bar)
            self.assertIsNotNone(report.test_metrics.rollout_pressure_ci95_half_width_bar)

            scripts_dir = Path(__file__).parents[1] / "scripts" / "training"
            sys.path.insert(0, str(scripts_dir))
            try:
                import train_hydraulic_world_model as cli

                rc = cli.main(
                    [
                        "--packed-cache",
                        str(cache_path),
                        "--out",
                        str(tmp_path / "cli_wm.json"),
                        "--epochs",
                        "4",
                        "--hidden-dim",
                        "16",
                        "--ensemble-size",
                        "3",
                        "--val-fraction",
                        "0.2",
                        "--test-fraction",
                        "0.2",
                        "--device",
                        "cpu",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertTrue((tmp_path / "cli_wm.json").exists())
            finally:
                sys.path.remove(str(scripts_dir))


if __name__ == "__main__":
    unittest.main()
