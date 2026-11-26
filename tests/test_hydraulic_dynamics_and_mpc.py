from __future__ import annotations

import math
import unittest

import numpy as np

from espresso_rl.application.hydraulic_replay import (
    run_closed_loop_channeling_benchmark,
    run_phase1_model_comparison,
)
from espresso_rl.domain.hydraulic_control import (
    HydraulicControlEnvelope,
    HydraulicReplayShot,
    HydraulicState,
    SplineTrajectoryBasis,
)
from espresso_rl.domain.models import FIXED_CADENCE_SAMPLE_INTERVAL_MS, FixedCadenceShotSequence
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.optimizers.gp_mpc import CemGpMpcConfig, CemGpMpcController
from espresso_rl.optimizers.hydraulic_dynamics import (
    CombinedHydraulicPredictor,
    F32,
    FixedBasisVfeNystromGP,
    HydraulicPhysicsConfig,
    Matern32FilterConfig,
    Matern32StateSpaceFilter,
    OrthogonalRffGP,
    ResidualGPConfig,
    build_feature_matrix,
    build_feature_vector,
)


def _synthetic_shot(
    shot_id: str,
    timestamp: int,
    *,
    mode: int,
    grind: float = 0.0,
    dose: float = 18.0,
    true_offset: float = 0.25,
    erosion_slope: float = 0.20,
    steps: int = 80,
) -> HydraulicReplayShot:
    dt = 0.25
    p = np.zeros(steps, dtype=np.float32)
    pt = np.zeros(steps, dtype=np.float32)
    qp = np.zeros(steps, dtype=np.float32)
    qt = np.zeros(steps, dtype=np.float32)
    qb = np.zeros(steps, dtype=np.float32)
    w = np.zeros(steps, dtype=np.float32)
    temp = np.full(steps, 93.0, dtype=np.float32)
    modes = np.full(steps, mode, dtype=np.uint8)
    valve = np.ones(steps, dtype=np.uint8)

    cur_p = 7.5
    cur_w = 0.8
    cur_v = 10.0
    for idx in range(steps):
        if mode == PUMP_TARGET_MODE_PRESSURE:
            pt[idx] = float(8.5 - 2.0 * (idx / max(steps - 1, 1)))
            cur_p = cur_p + 0.5 * (pt[idx] - cur_p)
            ell = -0.45 - 0.035 * grind + true_offset + erosion_slope * (cur_v / 40.0)
            q_bev = math.exp(ell) * math.sqrt(max(cur_p, 0.1))
            q_in = q_bev / 0.80
        else:
            qt[idx] = 2.0
            q_in = 2.0
            ell = -0.45 - 0.035 * grind + true_offset + erosion_slope * (cur_v / 40.0)
            q_bev = math.exp(ell) * math.sqrt(max(cur_p, 0.1))
            cur_p = float(np.clip(cur_p + ((q_in - q_bev / 0.80) / 1.2) * dt, 0.5, 12.0))
        cur_v += q_in * dt
        cur_w += q_bev * dt
        p[idx] = cur_p
        qp[idx] = q_in
        qb[idx] = q_bev
        w[idx] = cur_w

    seq = FixedCadenceShotSequence(
        sample_interval_ms=FIXED_CADENCE_SAMPLE_INTERVAL_MS,
        pressure_bar=p,
        pressure_target_bar=pt,
        pump_flow_ml_s=qp,
        pump_flow_target_ml_s=qt,
        beverage_flow_g_s=qb,
        weight_g=w,
        temperature_c=temp,
        temperature_target_c=temp,
        pump_target_mode=modes,
        valve_open=valve,
    )
    return HydraulicReplayShot(
        shot_id=shot_id,
        timestamp=timestamp,
        bean_context_id="bean_test",
        grinder_context_id="grinder_test",
        profile_id=f"profile_mode_{mode}",
        profile_label=f"Profile Mode {mode}",
        relative_grind_steps=grind,
        dose_in_g=dose,
        target_yield_g=36.0,
        beverage_out_g=float(w[-1]),
        shot_end_state="finished",
        sequence=seq,
    )


class _InMemoryReplaySource:
    def __init__(self, shots: list[HydraulicReplayShot]) -> None:
        self._shots = shots

    def list_replay_shots(self) -> list[HydraulicReplayShot]:
        return list(self._shots)


class HydraulicDynamicsAndMpcTests(unittest.TestCase):
    def test_spline_basis_partition_of_unity_and_bounds(self) -> None:
        for k in (3, 4):
            basis = SplineTrajectoryBasis(knot_count=k, max_abs_delta=1.5)
            grid = np.linspace(0.0, 1.0, 51, dtype=F32)
            weights = basis.basis_weights(grid)
            self.assertEqual(weights.shape, (51, k))
            np.testing.assert_allclose(np.sum(weights, axis=-1), np.ones(51, dtype=F32), atol=1e-6)
            self.assertTrue(np.all(weights >= 0.0))

            # Assist-only zero delta preserves exact base curve.
            base = np.linspace(8.5, 6.0, 51, dtype=F32)
            warped_zero = basis.warp_target(base, grid, basis.zero_delta, minimum=0.0, maximum=12.0)
            np.testing.assert_allclose(warped_zero, base, atol=1e-6)

            # Out-of-range delta is clamped to max_abs_delta.
            extreme = tuple(10.0 for _ in range(k))
            offset = basis.offset_at(grid, extreme)
            self.assertTrue(np.all(offset <= 1.5 + 1e-6))

        with self.assertRaises(ValueError):
            SplineTrajectoryBasis(knot_count=5)
        with self.assertRaises(ValueError):
            SplineTrajectoryBasis(knot_count=3).validate_delta((0.0, float("nan"), 0.0))

    def test_control_envelope_clamps_corridor_and_slew_rate(self) -> None:
        env = HydraulicControlEnvelope(
            min_pressure_bar=0.0,
            max_pressure_bar=12.0,
            max_pressure_slew_bar_s=2.0,
            max_base_pressure_delta_bar=2.0,
        )
        # Slew rate caps 0.25 s step to +/- 0.5 bar from previous 8.0 -> 8.5
        clamped = env.clamp_pressure_target(11.5, base_bar=8.0, previous_bar=8.0, dt_s=0.25)
        self.assertAlmostEqual(clamped, 8.5, places=6)
        # Corridor caps drop around base 8.0 to >= 6.0 even if previous was 6.2
        clamped_lo = env.clamp_pressure_target(2.0, base_bar=8.0, previous_bar=6.2, dt_s=0.25)
        self.assertAlmostEqual(clamped_lo, 6.0, places=6)

        with self.assertRaises(ValueError):
            env.clamp_pressure_target(float("nan"), base_bar=8.0, previous_bar=8.0, dt_s=0.25)

    def test_vfe_nystrom_restores_prior_variance_ood_and_handles_duplicates(self) -> None:
        cfg = ResidualGPConfig(basis_size=32, signal_variance=0.20)
        gp = FixedBasisVfeNystromGP(cfg)

        # Repeated identical points should not break Pivoted Cholesky or float32 QR.
        z_dup = build_feature_matrix(
            np.full(80, 20.0, dtype=F32),
            np.full(80, 8.0, dtype=F32),
            0.0,
            18.0,
        )
        y_dup = np.full(80, 0.35, dtype=F32)
        gp.refresh_from_history(z_dup, y_dup, noise_var=0.04)

        mean_in, var_in = gp.predict(build_feature_vector(20.0, 8.0, 0.0, 18.0))
        mean_ood, var_ood = gp.predict(build_feature_vector(240.0, 25.0, 15.0, 30.0))

        self.assertGreater(mean_in, 0.20)
        self.assertLess(var_in, 0.05)
        # VFE residual restores near-full prior variance (0.20) far out-of-distribution.
        self.assertGreater(var_ood, 0.17)
        self.assertLess(abs(mean_ood), 0.05)

    def test_float32_qr_stability_for_nystrom_and_orf_over_many_updates(self) -> None:
        rng = np.random.default_rng(7)
        cfg = ResidualGPConfig(basis_size=48, random_seed=7)
        for model in (FixedBasisVfeNystromGP(cfg), OrthogonalRffGP(cfg)):
            for _ in range(40):
                z = build_feature_matrix(
                    rng.uniform(5.0, 50.0, size=25).astype(F32),
                    rng.uniform(2.0, 9.5, size=25).astype(F32),
                    float(rng.uniform(-5.0, 5.0)),
                    18.0,
                )
                y = (0.15 * z[:, 0] - 0.05 * z[:, 1] + rng.normal(0.0, 0.05, size=25)).astype(F32)
                model.update_from_shot(z, y, noise_var=0.04)
            means, vars_ = model.predict_batch(z)
            self.assertTrue(np.all(np.isfinite(means)))
            self.assertTrue(np.all(np.isfinite(vars_)))
            self.assertTrue(np.all(vars_ >= 0.0))

    def test_matern32_state_space_filter_tracks_channeling_and_stays_psd(self) -> None:
        kf = Matern32StateSpaceFilter(Matern32FilterConfig(signal_std=0.35, lengthscale_s=4.0, measurement_std=0.15))
        peak_rate = 0.0
        for step in range(20):
            kf.predict(0.25)
            # Linearly ramping channeling disturbance (+0.04 per tick = +0.16/s)
            kf.update(0.04 * step)
            peak_rate = max(peak_rate, float(kf.mean[1]))
            eigvals = np.linalg.eigvalsh(kf.cov.astype(np.float64))
            self.assertTrue(np.all(eigvals >= 0.0))
        self.assertGreater(float(kf.mean[0]), 0.45)
        self.assertGreater(peak_rate, 0.05)  # captures positive channeling slope during ramp
        self.assertGreater(float(kf.mean[1]), 0.0)  # stays positive while ramp continues
        # Non-finite measurement is ignored safely.
        prev = kf.mean.copy()
        kf.update(float("nan"))
        np.testing.assert_allclose(kf.mean, prev)
        kf.reset()
        np.testing.assert_allclose(kf.mean, np.zeros(2, dtype=F32))

    def test_cem_gp_mpc_respects_activation_invalid_inputs_and_rescues_channeling(self) -> None:
        gp = FixedBasisVfeNystromGP(ResidualGPConfig(basis_size=32))
        pred = CombinedHydraulicPredictor(gp, physics_config=HydraulicPhysicsConfig())
        env = HydraulicControlEnvelope()
        mpc = CemGpMpcController(pred, envelope=env, config=CemGpMpcConfig(horizon_steps=16))

        h = 16
        modes = np.full(h, PUMP_TARGET_MODE_PRESSURE, dtype=np.uint8)
        base_p = np.full(h, 8.0, dtype=F32)
        base_q = np.zeros(h, dtype=F32)
        ref_q = np.full(h, 2.0, dtype=F32)

        # Pre-infusion / unpressurized -> waits and returns unmodified base target.
        dry_state = HydraulicState(
            elapsed_s=2.0,
            pressure_bar=0.8,
            pump_flow_ml_s=8.0,
            beverage_flow_g_s=0.0,
            water_pumped_ml=6.0,
            weight_g=0.1,
            pump_target_mode=PUMP_TARGET_MODE_PRESSURE,
        )
        cmd_dry = mpc.compute_command(
            state=dry_state,
            base_modes=modes,
            base_pressure_targets=base_p,
            base_flow_targets=base_q,
            reference_beverage_flow=ref_q,
            delta_theta=(0.0, 0.0, 0.0),
            relative_grind_steps=0.0,
            dose_in_g=18.0,
            target_yield_g=36.0,
            in_brew_phase=False,
        )
        self.assertTrue(cmd_dry.fallback_used)
        self.assertEqual(cmd_dry.reason, "waiting_for_brew_activation")

        # Non-finite base target -> zero-trust fallback without crashing.
        bad_p = base_p.copy()
        bad_p[3] = F32(float("nan"))
        active_state = HydraulicState(
            elapsed_s=10.0,
            pressure_bar=8.0,
            pump_flow_ml_s=2.5,
            beverage_flow_g_s=2.0,
            water_pumped_ml=20.0,
            weight_g=10.0,
            pump_target_mode=PUMP_TARGET_MODE_PRESSURE,
        )
        cmd_bad = mpc.compute_command(
            state=active_state,
            base_modes=modes,
            base_pressure_targets=bad_p,
            base_flow_targets=base_q,
            reference_beverage_flow=ref_q,
            delta_theta=(0.0, 0.0, 0.0),
            relative_grind_steps=0.0,
            dose_in_g=18.0,
            target_yield_g=36.0,
            in_brew_phase=True,
        )
        self.assertTrue(cmd_bad.fallback_used)
        self.assertEqual(cmd_bad.reason, "invalid_horizon_inputs")

        # Closed-loop channeling rescue on both pressure-controlled & flow-controlled lever profiles.
        fast_cem = CemGpMpcConfig(horizon_steps=12, cem_iterations=2, candidate_count=16, elite_count=4, random_seed=17)
        res_p = run_closed_loop_channeling_benchmark(
            mode=PUMP_TARGET_MODE_PRESSURE, delta_theta=(0.0, 0.0, 0.0), cem_config=fast_cem
        )
        self.assertEqual(res_p.bounds_violations, 0)
        self.assertEqual(res_p.slew_violations, 0)
        self.assertLess(res_p.mpc_flow_rmse_g_s, res_p.open_loop_flow_rmse_g_s)
        self.assertLess(res_p.mpc_peak_flow_g_s, res_p.open_loop_peak_flow_g_s)

        res_p_spline = run_closed_loop_channeling_benchmark(
            mode=PUMP_TARGET_MODE_PRESSURE, delta_theta=(-0.2, 0.25, -0.2), cem_config=fast_cem
        )
        self.assertEqual(res_p_spline.bounds_violations, 0)
        self.assertEqual(res_p_spline.slew_violations, 0)
        self.assertLess(res_p_spline.mpc_flow_rmse_g_s, res_p_spline.open_loop_flow_rmse_g_s)

        res_q = run_closed_loop_channeling_benchmark(
            mode=PUMP_TARGET_MODE_FLOW, delta_theta=(0.0, 0.0, 0.0), cem_config=fast_cem
        )
        self.assertEqual(res_q.bounds_violations, 0)
        self.assertEqual(res_q.slew_violations, 0)
        self.assertLess(res_q.mpc_flow_rmse_g_s, res_q.open_loop_flow_rmse_g_s)

    def test_causal_replay_comparison_improves_over_physics_only_on_mixed_modes(self) -> None:
        shots = [
            _synthetic_shot(f"s_{i}", 1000 + i * 100, mode=PUMP_TARGET_MODE_PRESSURE, grind=float(i - 2))
            for i in range(4)
        ] + [
            _synthetic_shot(f"f_{i}", 2000 + i * 100, mode=PUMP_TARGET_MODE_FLOW, grind=float(i - 1))
            for i in range(3)
        ]
        reports = run_phase1_model_comparison(_InMemoryReplaySource(shots))
        by_name = {rep.model_name: rep for rep in reports}
        phys = by_name["physics_only"]
        nystrom = by_name["physics_plus_vfe_nystrom_m64_kf"]
        rff = by_name["physics_plus_orf_rff_m64_kf"]

        for rep in reports:
            self.assertEqual(rep.non_finite_count, 0)
            self.assertEqual(rep.shot_count_evaluated, len(shots) - 1)

        phys_4s = {m.horizon_s: m for m in phys.horizons}[4.0]
        nys_4s = {m.horizon_s: m for m in nystrom.horizons}[4.0]
        rff_4s = {m.horizon_s: m for m in rff.horizons}[4.0]
        self.assertLess(nys_4s.flow_rmse_g_s, phys_4s.flow_rmse_g_s)
        self.assertLess(rff_4s.flow_rmse_g_s, phys_4s.flow_rmse_g_s)
        self.assertLess(nys_4s.weight_rmse_g, phys_4s.weight_rmse_g)


if __name__ == "__main__":
    unittest.main()
