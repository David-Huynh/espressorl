from __future__ import annotations

import unittest
from dataclasses import dataclass

import numpy as np
import torch

from espresso_rl.adapters.gaggimate_profile_adapter import render_gaggimate_adaptive_profile
from espresso_rl.application.imagined_profile_service import (
    ImaginedProfileService,
    build_cold_fallback_preview,
)
from espresso_rl.application.live_assist import LiveAssistPolicyService
from espresso_rl.application.live_telemetry import LiveShotTelemetryService
from espresso_rl.domain.cpbo import (
    ComparisonMode,
    ControllerMode,
    OptimizationRun,
    OptimizationRunContext,
    OptimizerState,
    PhysicalShotStatus,
    PreferenceShot,
    RecipeParameter,
    RecipePoint,
    RecipeSpace,
    TrustRegionState,
)
from espresso_rl.domain.live_telemetry import (
    LiveControlCommandEvent,
    LiveShotEndedEvent,
    LiveShotSampleEvent,
    LiveShotSession,
    LiveShotStartedEvent,
)
from espresso_rl.domain.models import GrinderStepDirection
from espresso_rl.domain.neubay_policy import (
    ADAPTIVE_SYSTEM_PROFILE_ID,
    BrewStylePrior,
    ImaginedBrewPreview,
)
from espresso_rl.domain.preference_reward import BeanPreferenceHistory
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.optimizers.cpbo import ConsecutivePreferentialBayesianOptimizer
from espresso_rl.optimizers.cpbo_config import CPBOConfig, MESConfig
from espresso_rl.optimizers.hydraulic_world_model_trainer import VectorizedHydraulicGRUEnsemble
from test_esp32_binary_and_gaggimate_profile import _make_artifacts


class _InMemoryLiveSessionRepo:
    def __init__(self) -> None:
        self.sessions: dict[str, LiveShotSession] = {}
        self.samples: dict[tuple[str, int], LiveShotSampleEvent] = {}

    def get_session(self, shot_id: str) -> LiveShotSession | None:
        return self.sessions.get(shot_id)

    def upsert_session(self, session: LiveShotSession) -> None:
        self.sessions[session.shot_id] = session

    def get_sample(self, shot_id: str, sequence: int) -> LiveShotSampleEvent | None:
        return self.samples.get((shot_id, sequence))

    def append_sample(self, sample: LiveShotSampleEvent, session: LiveShotSession) -> None:
        self.samples[(sample.shot_id, sample.sequence)] = sample
        self.sessions[session.shot_id] = session

    def reconcile_session(self, session: LiveShotSession) -> None:
        self.sessions[session.shot_id] = session

    def expire_before(self, cutoff_ms: int, updated_at_ms: int) -> int:
        return 0


class _RecordingCommandPublisher:
    def __init__(self) -> None:
        self.commands: list[LiveControlCommandEvent] = []

    def publish_live_control_command(self, command: LiveControlCommandEvent) -> None:
        self.commands.append(command)


class _EmptyShotsRepo:
    def get_shot(self, shot_id: str):
        return None

    def list_machine_shots(self, install_id: str, machine_id: str, limit: int = 50):
        return []


class _EmptyTasteHistoryRepo:
    def list_bean_comparisons(self, install_id: str, machine_id: str, bean_context_id: str, *, limit: int = 16):
        return []

    def count_bean_comparisons(self, install_id: str, machine_id: str, bean_context_id: str) -> int:
        return 0

    def upsert_comparison(self, comparison) -> None:
        pass

    def delete_bean_comparisons(self, install_id: str, machine_id: str, bean_context_id: str) -> int:
        return 0

    def delete_owner_comparisons(self, install_id: str, machine_id: str) -> int:
        return 0


class _RecordingPreviewPublisher:
    def __init__(self) -> None:
        self.published: list[tuple[str, ImaginedBrewPreview]] = []

    def publish_preview(self, machine_id: str, preview: ImaginedBrewPreview) -> None:
        self.published.append((machine_id, preview))


class LiveBrewAndImaginedProfileTests(unittest.TestCase):
    def test_live_assist_enforces_style_corridor_valve_reset_shadow_and_missing_model_fallback(self) -> None:
        actor_art, h3_art = _make_artifacts(emb_dim=8)
        pub = _RecordingCommandPublisher()
        service = LiveAssistPolicyService(
            actor=actor_art,
            h3=h3_art,
            shots=_EmptyShotsRepo(),
            taste_history=_EmptyTasteHistoryRepo(),
            publisher=pub,
        )
        telemetry = LiveShotTelemetryService(
            _InMemoryLiveSessionRepo(),
            clock_ms=lambda: 1_700_000_000_000,
            consumer=service,
        )

        # 1. Equipped SOUP Starting Profile in Shadow Mode (live_assist_enabled=False):
        #    idle ticks before valve_open=True produce no command; once valve opens, all commands stay <= 3.5 bar Flow Mode!
        t0 = 1_700_000_000_000
        telemetry.start(
            LiveShotStartedEvent(
                "shot_soup",
                "inst1",
                "gm1",
                t0,
                250,
                "scale",
                "pump",
                dose_g=17.0,
                style_prior=BrewStylePrior.soup(),
                live_assist_enabled=False,
            )
        )
        # Two pre-brew idle ticks (valve_open=False).
        for seq in range(2):
            telemetry.append(
                LiveShotSampleEvent("shot_soup", "inst1", "gm1", t0 + seq * 250, seq, seq * 250, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 88.0, 88.0, 2, False)
            )
        self.assertEqual(len(pub.commands), 0)

        # Six active brew ticks (valve_open=True).
        for idx in range(6):
            seq = 2 + idx
            telemetry.append(
                LiveShotSampleEvent(
                    "shot_soup",
                    "inst1",
                    "gm1",
                    t0 + seq * 250,
                    seq,
                    seq * 250,
                    0.8 + 0.1 * idx,
                    2.5,
                    4.5,
                    5.2,
                    2.0,
                    idx * 0.6,
                    88.0,
                    88.0,
                    PUMP_TARGET_MODE_FLOW,
                    True,
                )
            )
        telemetry.end(LiveShotEndedEvent("shot_soup", "inst1", "gm1", t0 + 2500, 7, 2500, "finished"))
        self.assertEqual(len(pub.commands), 6)
        self.assertEqual(service.active_session_ids(), ())
        for cmd in pub.commands:
            self.assertEqual(cmd.shot_id, "shot_soup")
            self.assertTrue(cmd.shadow_mode)
            self.assertEqual(cmd.pump_mode, PUMP_TARGET_MODE_FLOW)
            self.assertLessEqual(cmd.pressure_target_bar, 3.5 + 1e-5)
            self.assertGreaterEqual(cmd.pressure_target_bar, 0.5 - 1e-5)
            self.assertLessEqual(cmd.flow_target_ml_s, 8.0 + 1e-5)
            self.assertGreaterEqual(cmd.flow_target_ml_s, 1.5 - 1e-5)

        # 2. Missing artifact cleanly stays idle and emits zero commands.
        pub_missing = _RecordingCommandPublisher()
        no_model_svc = LiveAssistPolicyService(
            actor=None,
            h3=h3_art,
            shots=_EmptyShotsRepo(),
            taste_history=_EmptyTasteHistoryRepo(),
            publisher=pub_missing,
        )
        self.assertFalse(no_model_svc.ready)
        no_model_svc.shot_started(LiveShotStartedEvent("shot_nomodel", "inst1", "gm1", t0, 250, "scale", "pump"))
        no_model_svc.shot_sample(
            LiveShotSampleEvent("shot_nomodel", "inst1", "gm1", t0 + 250, 0, 250, 2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 92.0, 93.0, 1, True)
        )
        self.assertEqual(len(pub_missing.commands), 0)

    def test_imagined_profile_service_generates_bounded_preview_and_world_model_bands(self) -> None:
        actor_art, h3_art = _make_artifacts(emb_dim=8)
        pub = _RecordingPreviewPublisher()

        # 1. Cold fallback (no world model required).
        cold_svc = ImaginedProfileService(actor=actor_art, reward_artifact=h3_art, world_model=None, publisher=pub)
        cold_prev = cold_svc.imagine_preview(machine_id="gm1", style_prior=BrewStylePrior.soup(), dose_in_g=17.0, publish=True)
        self.assertEqual(cold_prev.profile_id, ADAPTIVE_SYSTEM_PROFILE_ID)
        self.assertEqual(cold_prev.ensemble_size_used, 0)
        self.assertEqual(len(pub.published), 1)
        self.assertEqual(cold_prev.phases[0].pump_target_mode, PUMP_TARGET_MODE_FLOW)

        # 2. World-model ensemble preview compression into 4-6 phases + uncertainty bands.
        torch.manual_seed(9)
        wm = VectorizedHydraulicGRUEnsemble(ensemble_size=4, hidden_dim=16, num_layers=1, dual_limit_physics=True)
        wm_svc = ImaginedProfileService(
            actor=actor_art,
            reward_artifact=h3_art,
            world_model=wm,
            publisher=pub,
            preview_ensemble_members=4,
        )
        prev = wm_svc.imagine_preview(
            machine_id="gm1",
            style_prior=BrewStylePrior.soup(),
            dose_in_g=17.0,
            publish=True,
        )
        self.assertEqual(prev.profile_id, ADAPTIVE_SYSTEM_PROFILE_ID)
        self.assertEqual(prev.ensemble_size_used, 4)
        self.assertTrue(4 <= len(prev.phases) <= 6)
        self.assertIsNotNone(prev.phases[-1].stop_weight_g)
        for ph in prev.phases:
            self.assertLessEqual(ph.pressure_target_bar, 3.5 + 1e-5)
            self.assertEqual(ph.pump_target_mode, PUMP_TARGET_MODE_FLOW)
        for p10, p50, p90 in zip(prev.pressure_p10_bar, prev.pressure_p50_bar, prev.pressure_p90_bar):
            self.assertLessEqual(p10, p50 + 1e-5)
            self.assertLessEqual(p50, p90 + 1e-5)

        rendered = render_gaggimate_adaptive_profile(prev)
        self.assertEqual(rendered["id"], ADAPTIVE_SYSTEM_PROFILE_ID)

    def test_cpbo_optimizer_locks_target_output_to_2d_in_neubay_rl_mode_and_keeps_3d_static_fallback(self) -> None:
        space = RecipeSpace(
            grind=RecipeParameter("grind_size", -5.0, 5.0, 0.5, "steps"),
            dose=RecipeParameter("dose_g", 16.0, 20.0, 0.5, "g"),
            target_output=RecipeParameter("target_output_g", 24.0, 60.0, 1.0, "g"),
            grinder_step_direction=GrinderStepDirection.HIGHER_IS_COARSER,
        )
        opt = ConsecutivePreferentialBayesianOptimizer(
            CPBOConfig(
                acquisition=MESConfig(
                    sobol_candidate_count=64,
                    local_candidate_count=16,
                    posterior_max_function_samples=128,
                    gumbel_maximum_samples=256,
                    maximum_value_bins=4,
                    truncated_samples_per_bin=64,
                )
            )
        )

        def _run_one_suggestion(mode: ControllerMode) -> tuple[RecipePoint, tuple[float, float, float], tuple[float, float, float]]:
            ctx = OptimizationRunContext(
                install_id="inst1",
                machine_id="gm1",
                bean_context_id="bean1",
                grinder_context_id="grinder1",
                profile_id=ADAPTIVE_SYSTEM_PROFILE_ID,
                controller_mode=mode,
            )
            run = OptimizationRun(
                run_id=f"run_{mode.value}",
                context=ctx,
                recipe_space=space,
                comparison_mode=ComparisonMode.BEST_INCUMBENT,
                created_at=100,
                configuration_version=opt.config.effective_configuration_version,
            )
            base_rec = RecipePoint.create(run.run_id, space, 0.0, 18.0, 36.0, created_at=100)
            shot = PreferenceShot(
                shot_id="s1",
                recipe_id=base_rec.recipe_id,
                optimization_run_id=run.run_id,
                sequence_number=1,
                started_at=100,
                completed_at=130,
                status=PhysicalShotStatus.VALID,
                telemetry_available=False,
            )
            state = OptimizerState(
                optimization_run_id=run.run_id,
                configuration_version=run.configuration_version,
                iteration=1,
                random_seed=17,
                previous_valid_shot_id=shot.shot_id,
                incumbent_shot_id=shot.shot_id,
                trust_region_state=TrustRegionState(center=base_rec.normalized_x, length=0.5),
                model_checkpoint=None,
                trace_model_checkpoint=None,
                updated_at=130,
            )
            comp = opt.suggest(
                run=run,
                recipes=[base_rec],
                shots=[shot],
                comparisons=[],
                state=state,
                now=135,
            )
            return (
                comp.suggestion.recipe,
                comp.suggestion.trust_region.lower_bounds,
                comp.suggestion.trust_region.upper_bounds,
            )

        rec_rl, lo_rl, hi_rl = _run_one_suggestion(ControllerMode.NEUBAY_RL)
        self.assertAlmostEqual(rec_rl.target_output_g, 36.0, places=6)
        self.assertAlmostEqual(lo_rl[2], hi_rl[2], places=9)

        _rec_st, lo_st, hi_st = _run_one_suggestion(ControllerMode.STATIC_PROFILE)
        self.assertLess(lo_st[2], hi_st[2])


if __name__ == "__main__":
    unittest.main()
