from __future__ import annotations

import logging
import signal
import sys
import threading
from dataclasses import replace

from espresso_rl.adapters.delivery_receipts import DatabaseDeliveryReceipts
from espresso_rl.adapters.gaggimate_mqtt import GaggimateMQTTClient
from espresso_rl.adapters.json_grinder_catalog import JsonGrinderCatalog
from espresso_rl.adapters.neubay_model_loader import (
    LoadedNeubayModels,
    load_verified_follower_value,
    load_verified_neubay_models,
)
from espresso_rl.adapters.sqlite_repositories import (
    SQLiteActorTasteHistoryRepository,
    SQLiteLocalDataRepository,
    SQLiteLiveShotSessionRepository,
    SQLitePreferentialOptimizationRepository,
    SQLiteRecommendationRepository,
    SQLiteShotRepository,
    SQLiteStore,
)
from espresso_rl.application.cpbo_runtime import CPBORuntimeBridge, strict_context_from_shot
from espresso_rl.application.grinder_warm_start import LocalGrinderWarmStartService
from espresso_rl.application.live_assist import LiveAssistPolicyService, is_stage2_taste_run_id
from espresso_rl.application.live_telemetry import LiveShotTelemetryService
from espresso_rl.application.local_data import LocalDataService
from espresso_rl.application.preference_optimization import (
    ConsecutivePreferenceOptimizationService,
)
from espresso_rl.application.runtime_coordinator import (
    AutoTuningRuntimeCoordinator,
    PostShotOptimizationResult,
)
from espresso_rl.application.services import EspressoRLService
from espresso_rl.config import Config
from espresso_rl.domain.cpbo import (
    CPBOProfile,
    ControllerMode,
    OptimizerControlAction,
    RecipeDomain,
    RecipeParameter,
    RecipeSpace,
    derive_cpbo_controller_mode,
)
from espresso_rl.domain.events import (
    LocalResetEvent,
    MachineStateEvent,
    OptimizerControlEvent,
    OptimizerSettingsEvent,
    PreferenceFeedbackEvent,
    RecommendationApplyEvent,
    RecommendationDecisionEvent,
    ShotCorrectionEvent,
)
from espresso_rl.domain.models import (
    GrinderAdjustmentMode,
    Recipe,
    Recommendation,
    RecommendationStatus,
)
from espresso_rl.domain.optimization import OPTIMIZER_MODE_CPBO
from espresso_rl.domain.taste_goal import TasteGoal
from espresso_rl.optimizers.stackelberg_outer_optimizer import StackelbergPriorMeanOptimizer
from espresso_rl.optimizers.cpbo_config import (
    CPBOConfig,
    application_cpbo_config,
    paper_fidelity_cpbo_config,
)
from espresso_rl.ports.grinder_catalog import GrinderCatalogPort
from espresso_rl.ports.live_telemetry import ActorTasteHistoryRepository, LiveShotSessionRepository
from espresso_rl.ports.preference_optimization import PreferentialOptimizationRepository
from espresso_rl.ports.repositories import (
    LocalDataRepository,
    RecommendationRepository,
    ShotRepository,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-32s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    config = Config.load()
    run_public(config)


def run_public(config: Config) -> None:
    logger.info("EspressoRL starting [optimizer_mode=%s]", config.optimizer_mode)
    (
        shot_repo,
        recommendation_repo,
        local_data_repo,
        preference_optimization_repo,
        live_shot_repo,
    ) = open_repositories(config)
    actor_taste_repo: ActorTasteHistoryRepository = SQLiteActorTasteHistoryRepository(shot_repo._store)
    loaded_models: LoadedNeubayModels | None = load_verified_neubay_models(
        actor_override_path=config.live_assist_actor_path,
        h3_override_path=config.live_assist_h3_path,
    )
    grinder_catalog: GrinderCatalogPort = JsonGrinderCatalog.load()
    grinder_warm_start = LocalGrinderWarmStartService(
        shots=shot_repo,
        grinder_catalog=grinder_catalog,
    )
    cpbo_profiles = {
        CPBOProfile.APPLICATION.value: application_cpbo_config(),
        CPBOProfile.PAPER_FIDELITY.value: paper_fidelity_cpbo_config(),
    }
    cpbo_profiles[config.cpbo.profile_name] = config.cpbo

    follower_value = (
        loaded_models.follower_value
        if loaded_models is not None and loaded_models.follower_value is not None
        else load_verified_follower_value()[0]
    )

    def make_cpbo_service(cpbo_config: CPBOConfig) -> ConsecutivePreferenceOptimizationService:
        engine = StackelbergPriorMeanOptimizer(cpbo_config, follower_value=follower_value)
        return ConsecutivePreferenceOptimizationService(
            repository=preference_optimization_repo,
            optimizer=engine,
            recipe_space_factory=lambda baseline, recipe_domain: build_cpbo_recipe_space(
                baseline,
                cpbo_config=cpbo_config,
                recipe_domain=recipe_domain,
            ),
            random_seed=cpbo_config.random_seed,
            configuration_version=cpbo_config.effective_configuration_version,
            recipe_domain=cpbo_config.recipe_domain,
            initial_trust_region_length=cpbo_config.trust_region.initial_length,
            clock=config.now,
        )

    cpbo_service = make_cpbo_service(config.cpbo)
    service = EspressoRLService(
        shots=shot_repo,
        recommendations=recommendation_repo,
        clock=config.now,
    )
    live_assist_lock = threading.Lock()
    live_assist_flags: dict[str, bool] = {
        "live_assist_enabled": False,
        "taste_learning_enabled": False,
        "local_optimization_enabled": True,
    }

    def effective_controller_mode() -> ControllerMode:
        with live_assist_lock:
            la_enabled = live_assist_flags["live_assist_enabled"]
        return derive_cpbo_controller_mode(
            models_loaded=(loaded_models is not None),
            live_assist_enabled=la_enabled,
        )

    def context_factory_with_live_mode(shot):
        base = strict_context_from_shot(shot)
        return replace(base, controller_mode=effective_controller_mode())

    cpbo_runtime = CPBORuntimeBridge(
        optimizer=cpbo_service,
        shots=shot_repo,
        recommendation_sink=service.persist_generated_recommendation,
        context_factory=context_factory_with_live_mode,
        comparison_mode=config.cpbo.comparison_mode,
        grinder_warm_start=grinder_warm_start,
    )

    def _cpbo_stage_lookup(install_id: str, machine_id: str, bean_context_id: str | None) -> tuple[bool, bool]:
        with live_assist_lock:
            dial_in_on = live_assist_flags["local_optimization_enabled"]
        if not bean_context_id:
            return (dial_in_on, False)
        recent = shot_repo.list_recent(
            install_id=install_id,
            machine_id=machine_id,
            bean_context_id=bean_context_id,
            limit=20,
        )
        for s in reversed(recent):
            st = cpbo_runtime.local_optimization_status_for_shot(s)
            if st is not None:
                return (dial_in_on and not st.stopped_by_user, st.locally_converged)
        return (dial_in_on, False)

    mqtt_client_holder: dict[str, GaggimateMQTTClient | None] = {"client": None}

    class _LateBoundLiveCommandPublisher:
        def publish_live_control_command(self, command) -> None:
            client = mqtt_client_holder["client"]
            if client is not None:
                client.publish_live_control_command(command)

    live_assist = LiveAssistPolicyService(
        actor=loaded_models.actor if loaded_models is not None else None,
        h3=loaded_models.h3 if loaded_models is not None else None,
        seq_encoder=loaded_models.seq_encoder if loaded_models is not None else None,
        shots=shot_repo,
        taste_history=actor_taste_repo,
        publisher=_LateBoundLiveCommandPublisher(),
        cpbo_stage_lookup=_cpbo_stage_lookup,
        lease_duration_ms=config.live_assist_lease_duration_ms,
        clock_ms=lambda: int(config.now()) * 1000,
    )
    live_telemetry = LiveShotTelemetryService(
        live_shot_repo,
        clock_ms=lambda: int(config.now()) * 1000,
        consumer=live_assist,
    )
    local_data_service = LocalDataService(
        local_data_repo,
        install_id=config.install_id,
        machine_id=config.machine_id,
        clock=config.now,
    )
    stop_event = threading.Event()
    local_dashboard_thread = maybe_start_local_dashboard(
        config,
        stop_event,
        local_data_service=local_data_service,
        grinder_catalog=grinder_catalog,
    )

    status_context_lock = threading.Lock()
    status_context: dict[str, object | None] = {
        "machine_id": config.machine_id,
        "bean_context_id": config.bean_context_id,
        "grinder_context_id": config.grinder_context_id,
        "taste_goal": TasteGoal.balanced(),
    }
    mqtt_client: GaggimateMQTTClient

    def publish_status(
        machine_id: str,
        bean_context_id: str | None,
        grinder_context_id: str | None = None,
        *,
        profile_id: str | None = None,
        profile_label: str | None = None,
        last_shot_id: str | None = None,
        last_shot_at: int | None = None,
        last_recommendation_id: str | None = None,
        last_recommendation_at: int | None = None,
        mode: str | None = None,
        taste_goal: TasteGoal | None = None,
    ) -> None:
        with status_context_lock:
            status_context["machine_id"] = machine_id
            status_context["bean_context_id"] = bean_context_id
            status_context["grinder_context_id"] = grinder_context_id
            if taste_goal is not None:
                status_context["taste_goal"] = taste_goal
            active_taste_goal = status_context["taste_goal"]
        if not isinstance(active_taste_goal, TasteGoal):
            active_taste_goal = TasteGoal.balanced()
        with live_assist_lock:
            la_enabled = live_assist_flags["live_assist_enabled"]
            tl_enabled = live_assist_flags["taste_learning_enabled"]
            dial_in_enabled = live_assist_flags["local_optimization_enabled"]
        mqtt_client.publish_status(
            machine_id,
            build_status_payload(
                config=config,
                service=service,
                cpbo_runtime=cpbo_runtime,
                shot_repo=shot_repo,
                machine_id=machine_id,
                bean_context_id=bean_context_id,
                grinder_context_id=grinder_context_id,
                profile_id=profile_id,
                profile_label=profile_label,
                last_shot_id=last_shot_id,
                last_shot_at=last_shot_at,
                last_recommendation_id=last_recommendation_id,
                last_recommendation_at=last_recommendation_at,
                mode=mode,
                taste_goal=active_taste_goal,
                live_assist=live_assist,
                loaded_models=loaded_models,
                live_assist_enabled=la_enabled,
                taste_learning_enabled=tl_enabled,
                local_optimization_enabled=dial_in_enabled,
            ),
        )

    class RuntimePublisher:
        def publish_recommendation(self, recommendation: Recommendation) -> None:
            mqtt_client.publish_recommendation(recommendation)

        def clear_recommendation(self, machine_id: str) -> None:
            mqtt_client.clear_recommendation(machine_id)

        def publish_status(
            self,
            machine_id: str,
            bean_context_id: str | None,
            grinder_context_id: str | None,
            **kwargs,
        ) -> None:
            publish_status(machine_id, bean_context_id, grinder_context_id, **kwargs)

    def cpbo_recommendation_after_shot(shot) -> PostShotOptimizationResult:
        with live_assist_lock:
            dial_in_enabled = live_assist_flags["local_optimization_enabled"]
            la_enabled = live_assist_flags["live_assist_enabled"]
            tl_enabled = live_assist_flags["taste_learning_enabled"]
        if not dial_in_enabled:
            # Stage 2 or manual Live Assist: never mutate CPBO trust region or emit grind/dose recommendations.
            if la_enabled and tl_enabled and live_assist.ready:
                pref_req = live_assist.build_stage2_preference_request(
                    shot,
                    comparison_mode=config.cpbo.comparison_mode,
                )
                return PostShotOptimizationResult(recommendation=None, preference_request=pref_req)
            return PostShotOptimizationResult(recommendation=None, preference_request=None)
        outcome = cpbo_runtime.handle_shot(shot)
        if outcome.skipped_reason == "shot_already_processed":
            logger.info("CPBO ignored idempotent replay of shot %s", shot.shot_id)
        elif outcome.skipped_reason is not None:
            logger.warning("CPBO skipped shot %s reason=%s", shot.shot_id, outcome.skipped_reason)
        elif outcome.awaiting_preference:
            logger.info(
                "CPBO shot %s stored in run %s; awaiting three-outcome preference",
                shot.shot_id,
                outcome.optimization_run_id,
            )
        return PostShotOptimizationResult(
            recommendation=outcome.recommendation,
            preference_request=outcome.preference_request,
        )

    runtime_coordinator = AutoTuningRuntimeCoordinator(
        service=service,
        publisher=RuntimePublisher(),
        post_shot_recommendation=cpbo_recommendation_after_shot,
        live_telemetry=live_telemetry,
    )

    def on_preference(event: PreferenceFeedbackEvent) -> None:
        if is_stage2_taste_run_id(event.optimization_run_id):
            recorded = live_assist.handle_stage2_preference(event)
            logger.info(
                "Stage-2 actor taste preference run=%s new=%s anchor=%s recorded=%s",
                event.optimization_run_id,
                event.new_shot_id,
                event.anchor_shot_id,
                recorded,
            )
            shot = shot_repo.get(event.new_shot_id)
            publish_status(
                event.machine_id,
                shot.bean_context_id if shot is not None else None,
                shot.grinder_context_id if shot is not None else None,
                profile_id=shot.profile_id if shot is not None else None,
                profile_label=shot.profile_label if shot is not None else None,
                last_shot_id=event.new_shot_id,
                taste_goal=event.taste_goal,
            )
            return
        recommendation = cpbo_runtime.handle_preference(event)
        if recommendation is None:
            logger.info(
                "CPBO preference stored run=%s new=%s anchor=%s label=%s; no new candidate ready",
                event.optimization_run_id,
                event.new_shot_id,
                event.anchor_shot_id,
                "abstained" if event.abstained else event.label.value,
            )
            mqtt_client.clear_recommendation(event.machine_id)
            shot = shot_repo.get(event.new_shot_id)
            publish_status(
                event.machine_id,
                shot.bean_context_id if shot is not None else None,
                shot.grinder_context_id if shot is not None else None,
                profile_id=shot.profile_id if shot is not None else None,
                profile_label=shot.profile_label if shot is not None else None,
                last_shot_id=event.new_shot_id,
                taste_goal=event.taste_goal,
            )
            return
        logger.info(
            "CPBO preference stored run=%s new=%s anchor=%s label=%s next=%s",
            event.optimization_run_id,
            event.new_shot_id,
            event.anchor_shot_id,
            "abstained" if event.abstained else event.label.value,
            recommendation.recommendation_id,
        )
        mqtt_client.publish_recommendation(recommendation)
        publish_status(
            recommendation.machine_id,
            recommendation.bean_context_id,
            recommendation.grinder_context_id,
            profile_id=recommendation.profile_id,
            last_shot_id=event.new_shot_id,
            last_recommendation_id=recommendation.recommendation_id,
            last_recommendation_at=recommendation.updated_at,
            mode=recommendation.mode.value,
            taste_goal=recommendation.taste_goal,
        )

    def on_correction(event: ShotCorrectionEvent) -> None:
        shot = service.record_shot_correction(event)
        cpbo_outcome = cpbo_runtime.handle_shot_correction(
            shot,
            current_machine_state=runtime_coordinator.latest_machine_state_for(shot),
        )
        logger.info(
            "Correction stored shot=%s excluded=%s followed=%s attribution=%.2f cpbo=%s",
            shot.shot_id,
            shot.exclude_from_local_optimization,
            shot.recommendation_followed.value,
            shot.recommendation_attribution_weight,
            cpbo_outcome.skipped_reason or "reprocessed",
        )
        if cpbo_outcome.recommendation is not None:
            mqtt_client.publish_recommendation(cpbo_outcome.recommendation)
        publish_status(
            shot.machine_id,
            shot.bean_context_id,
            shot.grinder_context_id,
            profile_id=shot.profile_id,
            profile_label=shot.profile_label,
            last_shot_id=shot.shot_id,
            last_shot_at=shot.timestamp,
            last_recommendation_id=(
                cpbo_outcome.recommendation.recommendation_id
                if cpbo_outcome.recommendation is not None
                else None
            ),
            last_recommendation_at=(
                cpbo_outcome.recommendation.updated_at
                if cpbo_outcome.recommendation is not None
                else None
            ),
            mode=(
                cpbo_outcome.recommendation.mode.value
                if cpbo_outcome.recommendation is not None
                else None
            ),
            taste_goal=shot.taste_goal,
        )

    def on_decision(event: RecommendationDecisionEvent) -> None:
        recommendation = service.record_recommendation_decision(event)
        if recommendation.status in {RecommendationStatus.ACCEPTED, RecommendationStatus.EDITED}:
            mqtt_client.publish_recommendation(recommendation)
        else:
            mqtt_client.clear_recommendation(recommendation.machine_id)
        publish_status(
            recommendation.machine_id,
            recommendation.bean_context_id,
            recommendation.grinder_context_id,
            profile_id=recommendation.profile_id,
            last_recommendation_id=recommendation.recommendation_id,
            last_recommendation_at=recommendation.updated_at,
            mode=recommendation.mode.value,
            taste_goal=recommendation.taste_goal,
        )

    def on_apply(event: RecommendationApplyEvent) -> None:
        recommendation = service.record_recommendation_apply(event)
        if recommendation.status in {RecommendationStatus.ACCEPTED, RecommendationStatus.EDITED}:
            mqtt_client.publish_recommendation(recommendation)
        publish_status(
            recommendation.machine_id,
            recommendation.bean_context_id,
            recommendation.grinder_context_id,
            profile_id=recommendation.profile_id,
            last_recommendation_id=recommendation.recommendation_id,
            last_recommendation_at=recommendation.updated_at,
            mode=recommendation.mode.value,
            taste_goal=recommendation.taste_goal,
        )

    def on_optimizer_settings(event: OptimizerSettingsEvent) -> None:
        if event.install_id != config.install_id or not _same_machine_id(event.machine_id, config.machine_id):
            logger.warning(
                "Ignoring optimizer settings for unexpected owner install=%s machine=%s",
                event.install_id,
                event.machine_id,
            )
            return
        if event.optimizer_mode != OPTIMIZER_MODE_CPBO:
            raise ValueError("only CPBO is available")
        with live_assist_lock:
            if event.live_assist_enabled is not None:
                live_assist_flags["live_assist_enabled"] = event.live_assist_enabled
            if event.taste_learning_enabled is not None:
                live_assist_flags["taste_learning_enabled"] = event.taste_learning_enabled
            if event.local_optimization_enabled is not None:
                live_assist_flags["local_optimization_enabled"] = event.local_optimization_enabled
            cpbo_runtime.set_emit_recommendations(live_assist_flags["local_optimization_enabled"])
        recipe_domain = event.recipe_domain or config.cpbo.recipe_domain
        base_profile = cpbo_profiles[event.cpbo_profile_name.value]
        next_cpbo = replace(
            base_profile,
            comparison_mode=event.cpbo_comparison_mode,
            recipe_domain=recipe_domain,
        )
        configuration_changed = (
            next_cpbo.effective_configuration_version != config.cpbo.effective_configuration_version
            or next_cpbo.recipe_domain.effective_version != config.cpbo.recipe_domain.effective_version
        )
        if configuration_changed:
            logger.info(
                "Applying CPBO configuration profile=%s comparison=%s domain=%s",
                next_cpbo.profile_name,
                next_cpbo.comparison_mode.value,
                next_cpbo.recipe_domain.effective_version,
            )
            cpbo_runtime.configure_optimizer(
                make_cpbo_service(next_cpbo),
                comparison_mode=next_cpbo.comparison_mode,
            )
            config.cpbo = next_cpbo
            service.supersede_active_recommendation(
                install_id=event.install_id,
                machine_id=event.machine_id,
                bean_context_id=event.bean_context_id,
                grinder_context_id=event.grinder_context_id,
                profile_id=event.profile_id,
                taste_goal_fingerprint=event.taste_goal.fingerprint,
            )
            refresh_outcome = cpbo_runtime.refresh_after_optimizer_settings(
                event,
                current_machine_state=(
                    runtime_coordinator.latest_machine_state_for_optimizer_settings(event)
                ),
            )
            if refresh_outcome.recommendation is not None:
                logger.info(
                    "CPBO configuration retained run=%s and generated recommendation=%s",
                    refresh_outcome.optimization_run_id,
                    refresh_outcome.recommendation.recommendation_id,
                )
            elif refresh_outcome.skipped_reason != "no_matching_optimization_history":
                logger.info(
                    "CPBO configuration refresh deferred reason=%s",
                    refresh_outcome.skipped_reason,
                )
        current_recommendation = service.get_current_recommendation(
            install_id=event.install_id,
            machine_id=event.machine_id,
            bean_context_id=event.bean_context_id,
            grinder_context_id=event.grinder_context_id,
            profile_id=event.profile_id,
            taste_goal_fingerprint=event.taste_goal.fingerprint,
        )
        if current_recommendation is None:
            mqtt_client.clear_recommendation(event.machine_id)
        else:
            mqtt_client.publish_recommendation(current_recommendation)
        publish_status(
            event.machine_id,
            event.bean_context_id,
            event.grinder_context_id,
            profile_id=event.profile_id,
            profile_label=event.profile_label,
            last_recommendation_id=(
                current_recommendation.recommendation_id if current_recommendation is not None else None
            ),
            last_recommendation_at=(
                current_recommendation.updated_at if current_recommendation is not None else None
            ),
            mode=current_recommendation.mode.value if current_recommendation is not None else None,
            taste_goal=event.taste_goal,
        )

    def on_local_reset(event: LocalResetEvent) -> None:
        if event.install_id != config.install_id or not _same_machine_id(event.machine_id, config.machine_id):
            logger.warning("Ignoring local reset for unexpected owner")
            return
        result = local_data_service.reset_all(dry_run=event.dry_run)
        logger.warning("Local reset machine=%s dry_run=%s counts=%s", event.machine_id, event.dry_run, result.counts)
        if not event.dry_run:
            logger.warning("CPBO reset counts=%s", cpbo_runtime.reset_owner(event.install_id, event.machine_id))
            live_assist.clear_owner_taste_history(event.install_id, event.machine_id)
            mqtt_client.clear_recommendation(event.machine_id)
        publish_status(event.machine_id, None, None, taste_goal=TasteGoal.balanced())

    def on_optimizer_control(event: OptimizerControlEvent) -> None:
        if event.install_id != config.install_id or not _same_machine_id(
            event.machine_id,
            config.machine_id,
        ):
            logger.warning("Ignoring optimizer control for unexpected owner")
            return
        if event.action == OptimizerControlAction.CLEAR_TASTE_HISTORY:
            cleared = live_assist.clear_bean_taste_history(
                event.install_id,
                event.machine_id,
                event.bean_context_id,
            )
            logger.info(
                "Cleared %d Stage-2 actor taste comparisons for bean=%s",
                cleared,
                event.bean_context_id,
            )
            with status_context_lock:
                grinder_id = status_context["grinder_context_id"]
            publish_status(event.machine_id, event.bean_context_id, grinder_id)
            return
        outcome = cpbo_runtime.handle_optimizer_control(
            event, runtime_coordinator.latest_machine_state(event.install_id, event.machine_id),
        )
        recommendation = outcome.recommendation
        if recommendation is None:
            raise ValueError("optimizer control did not produce a recommendation")
        mqtt_client.publish_recommendation(recommendation)
        publish_status(
            recommendation.machine_id,
            recommendation.bean_context_id,
            recommendation.grinder_context_id,
            profile_id=recommendation.profile_id,
            last_recommendation_id=recommendation.recommendation_id,
            last_recommendation_at=recommendation.updated_at,
            mode=recommendation.mode.value,
            taste_goal=recommendation.taste_goal,
        )
        logger.info(
            "Completed CPBO control run=%s request=%s recommendation=%s",
            event.optimization_run_id,
            event.request_id,
            recommendation.recommendation_id,
        )

    def on_machine_state(event: MachineStateEvent) -> None:
        runtime_coordinator.handle_machine_state(event)

    mqtt_client = GaggimateMQTTClient(
        config=config,
        on_shot=runtime_coordinator.handle_shot,
        delivery_receipts=DatabaseDeliveryReceipts(shot_repo._store),
        on_preference=on_preference,
        on_correction=on_correction,
        on_decision=on_decision,
        on_apply=on_apply,
        on_machine_state=on_machine_state,
        on_optimizer_settings=on_optimizer_settings,
        on_optimizer_control=on_optimizer_control,
        on_local_reset=on_local_reset,
        on_live_shot=live_telemetry.handle,
    )
    mqtt_client_holder["client"] = mqtt_client

    def shutdown(sig: int, frame: object) -> None:
        logger.info("Shutting down (signal %d)", sig)
        stop_event.set()
        mqtt_client.stop()
        if local_dashboard_thread is not None:
            local_dashboard_thread.join(timeout=5)
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    mqtt_client.start()
    maybe_publish_startup_recommendation(
        config,
        service,
        mqtt_client,
        shot_repo=shot_repo,
        cpbo_runtime=cpbo_runtime,
        live_assist=live_assist,
        loaded_models=loaded_models,
    )
    logger.info("Listening for canonical CPBO events via Gaggimate MQTT adapter")
    signal.pause()


def maybe_publish_startup_recommendation(
    config: Config,
    service: EspressoRLService,
    mqtt_client: GaggimateMQTTClient,
    shot_repo: ShotRepository | None = None,
    cpbo_runtime: CPBORuntimeBridge | None = None,
    live_assist: LiveAssistPolicyService | None = None,
    loaded_models: LoadedNeubayModels | None = None,
    **_ignored: object,
) -> None:
    if config.machine_id == "gaggimate:local":
        return
    startup_taste_goal = TasteGoal.balanced()
    current = None
    if config.bean_context_id:
        current = service.get_current_recommendation(
            install_id=config.install_id,
            machine_id=config.machine_id,
            bean_context_id=config.bean_context_id,
            grinder_context_id=config.grinder_context_id,
            taste_goal_fingerprint=startup_taste_goal.fingerprint,
        )
    if current is not None:
        mqtt_client.publish_recommendation(current)
    mqtt_client.publish_status(
        config.machine_id,
        build_status_payload(
            config=config,
            service=service,
            cpbo_runtime=cpbo_runtime,
            shot_repo=shot_repo,
            machine_id=config.machine_id,
            bean_context_id=config.bean_context_id,
            grinder_context_id=config.grinder_context_id,
            last_recommendation_id=current.recommendation_id if current else None,
            last_recommendation_at=current.updated_at if current else None,
            mode=current.mode.value if current else None,
            taste_goal=startup_taste_goal,
            live_assist=live_assist,
            loaded_models=loaded_models,
        ),
    )


def build_status_payload(
    config: Config,
    service: EspressoRLService,
    cpbo_runtime: CPBORuntimeBridge | None,
    shot_repo: ShotRepository | None,
    machine_id: str,
    bean_context_id: str | None,
    grinder_context_id: str | None = None,
    *,
    profile_id: str | None = None,
    profile_label: str | None = None,
    last_shot_id: str | None = None,
    last_shot_at: int | None = None,
    last_recommendation_id: str | None = None,
    last_recommendation_at: int | None = None,
    mode: str | None = None,
    taste_goal: TasteGoal | None = None,
    live_assist: LiveAssistPolicyService | None = None,
    loaded_models: LoadedNeubayModels | None = None,
    live_assist_enabled: bool = False,
    taste_learning_enabled: bool = False,
    local_optimization_enabled: bool = True,
    **_ignored: object,
) -> dict:
    now = config.now()
    active_taste_goal = taste_goal or TasteGoal.balanced()
    all_recent = (
        shot_repo.list_recent(
            install_id=config.install_id,
            machine_id=machine_id,
            bean_context_id=bean_context_id,
            grinder_context_id=grinder_context_id,
            limit=1_000_000,
        )
        if shot_repo is not None
        else []
    )
    goal_recent = [
        shot
        for shot in all_recent
        if shot.taste_goal.fingerprint == active_taste_goal.fingerprint
    ]
    optimizer_profile_id = profile_id or next(
        (shot.profile_id for shot in reversed(goal_recent) if shot.profile_id),
        None,
    )
    recent = [
        shot
        for shot in goal_recent
        if optimizer_profile_id is None or _profile_ids_match(shot.profile_id, optimizer_profile_id)
    ]
    last_shot_record = (
        next((shot for shot in reversed(recent) if shot.shot_id == last_shot_id), None)
        if last_shot_id
        else (recent[-1] if recent else None)
    )
    if last_shot_record is not None:
        last_shot_id = last_shot_record.shot_id
        last_shot_at = last_shot_at or last_shot_record.timestamp
    optimizer_profile_label = profile_label or next(
        (shot.profile_label for shot in reversed(recent) if shot.profile_label),
        None,
    )
    optimizer_shots = [
        shot
        for shot in recent
        if shot.shot_type.value == "espresso"
        and not shot.exclude_from_local_optimization
        and shot.optimization_weight > 0.0
    ]
    current = service.get_current_recommendation(
        install_id=config.install_id,
        machine_id=machine_id,
        bean_context_id=bean_context_id,
        grinder_context_id=grinder_context_id,
        profile_id=optimizer_profile_id,
        taste_goal_fingerprint=active_taste_goal.fingerprint,
    )
    if current is not None:
        last_recommendation_id = last_recommendation_id or current.recommendation_id
        last_recommendation_at = last_recommendation_at or current.updated_at
        mode = mode or current.mode.value

    runtime_health = _runtime_health_payload(
        bean_context_id=bean_context_id,
        grinder_context_id=grinder_context_id,
        optimizer_shot_count=len(optimizer_shots),
        last_recommendation_id=last_recommendation_id,
    )
    cpbo_status = (
        cpbo_runtime.local_optimization_status_for_shot(last_shot_record)
        if cpbo_runtime is not None and last_shot_record is not None
        else None
    )
    return {
        "addon_online": True,
        "install_id": config.install_id,
        "bean_context_id": bean_context_id,
        "grinder_context_id": grinder_context_id,
        "taste_goal": active_taste_goal.to_dict(),
        "taste_goal_summary": active_taste_goal.summary,
        "optimizer_profile_id": optimizer_profile_id,
        "optimizer_profile_label": optimizer_profile_label,
        **runtime_health,
        "auto_tuning_diagnostic_steps": _auto_tuning_diagnostic_steps(
            bean_context_id=bean_context_id,
            grinder_context_id=grinder_context_id,
            last_shot_record=last_shot_record,
            last_recommendation_id=last_recommendation_id,
        ),
        "timestamp": now,
        "last_shot_id": last_shot_id,
        "last_shot_at": last_shot_at,
        "last_shot_type": last_shot_record.shot_type.value if last_shot_record else None,
        "last_shot_time_s": last_shot_record.shot_time_s if last_shot_record else None,
        "last_shot_beverage_out_g": last_shot_record.beverage_out_g if last_shot_record else None,
        "last_shot_target_yield_g": last_shot_record.target_yield_g if last_shot_record else None,
        "recent_shots": recent_shot_summaries(recent),
        "last_recommendation_id": last_recommendation_id,
        "last_recommendation_at": last_recommendation_at,
        "recommendation_apply_status": current.apply_status.value if current else None,
        "mode": mode,
        "optimizer_configured_mode": OPTIMIZER_MODE_CPBO,
        "optimizer_effective_mode": OPTIMIZER_MODE_CPBO,
        "optimizer_available_modes": [OPTIMIZER_MODE_CPBO],
        "optimizer_unavailable_modes": {},
        "optimizer_fallback_reason": None,
        "cpbo_profile_name": config.cpbo.profile_name,
        "cpbo_comparison_mode": config.cpbo.comparison_mode.value,
        "cpbo_optimization_run_id": (
            cpbo_status.optimization_run_id if cpbo_status is not None else None
        ),
        "cpbo_locally_converged": (
            cpbo_status.locally_converged if cpbo_status is not None else False
        ),
        "cpbo_stopped_by_user": cpbo_status.stopped_by_user if cpbo_status is not None else False,
        "cpbo_best_shot_id": cpbo_status.best_shot_id if cpbo_status is not None else None,
        "cpbo_trust_region_length": (
            cpbo_status.trust_region_length if cpbo_status is not None else None
        ),
        "cpbo_trust_region_success_count": (
            cpbo_status.trust_region_success_count if cpbo_status is not None else 0
        ),
        "cpbo_trust_region_failure_count": (
            cpbo_status.trust_region_failure_count if cpbo_status is not None else 0
        ),
        "cpbo_last_transition_action": (
            cpbo_status.last_transition_action.value
            if cpbo_status is not None
            and cpbo_status.last_transition_action is not None
            else None
        ),
        "local_shot_count": len(optimizer_shots),
        "best_known_recipe": None,
        "live_assist_ready": bool(live_assist is not None and live_assist.ready),
        "live_assist_models_loaded": bool(loaded_models is not None),
        "live_assist_actor_bytes": int(loaded_models.actor_bytes) if loaded_models is not None else 0,
        "live_assist_h3_bytes": int(loaded_models.h3_bytes) if loaded_models is not None else 0,
        "live_assist_control_mode": (
            "neubay_rl_2d"
            if (loaded_models is not None and live_assist_enabled)
            else "static_profile_3d"
        ),
        "live_assist_actor_history_pairs": (
            live_assist.count_bean_taste_comparisons(config.install_id, machine_id, bean_context_id)
            if live_assist is not None
            else 0
        ),
        "live_assist_last_tick_us": int(live_assist.last_inference_us) if live_assist is not None else 0,
    }


def _auto_tuning_diagnostic_steps(
    *,
    bean_context_id: str | None,
    grinder_context_id: str | None,
    last_shot_record,
    last_recommendation_id: str | None,
) -> list[dict[str, str]]:
    def step(key: str, label: str, state: str, detail: str) -> dict[str, str]:
        return {"key": key, "label": label, "state": state, "detail": detail}

    context_ready = bool(bean_context_id and grinder_context_id)
    return [
        step(
            "context",
            "Context",
            "ok" if context_ready else "waiting",
            "Bean and grinder selected." if context_ready else "Select a bean and grinder.",
        ),
        step(
            "shot_observed",
            "Physical shot",
            "ok" if last_shot_record is not None else "waiting",
            "Latest shot is stored." if last_shot_record is not None else "Waiting for a shot.",
        ),
        step(
            "preference",
            "Preference cycle",
            "ok" if last_recommendation_id else "waiting",
            "Candidate recipe is available."
            if last_recommendation_id
            else "A valid baseline or comparison is still required.",
        ),
    ]


def _runtime_health_payload(
    *,
    bean_context_id: str | None,
    grinder_context_id: str | None,
    optimizer_shot_count: int,
    last_recommendation_id: str | None,
) -> dict[str, object]:
    waiting_reasons: list[str] = []
    warnings: list[str] = []
    if not bean_context_id:
        waiting_reasons.append("Select a bean context.")
    if not grinder_context_id:
        waiting_reasons.append("Select a grinder context.")
    if waiting_reasons:
        status, summary = "waiting", "Setup incomplete"
    elif optimizer_shot_count <= 0:
        status, summary = "waiting", "Ready - waiting for the first shot"
    elif not last_recommendation_id:
        status, summary = "waiting", "Ready - waiting for preference feedback"
    else:
        status, summary = "ok", "Connected"
    return {
        "runtime_health_status": status,
        "runtime_health_summary": summary,
        "runtime_health_warnings": warnings,
        "runtime_health_waiting_reasons": waiting_reasons,
        "runtime_health_storage_backend": "sqlite",
        "runtime_health_storage_available": True,
    }


def recent_shot_summaries(shots: list, limit: int = 10) -> list[dict]:
    return [
        {
            "shot_id": shot.shot_id,
            "timestamp": shot.timestamp,
            "bean_context_id": shot.bean_context_id,
            "grinder_context_id": shot.grinder_context_id,
            "taste_goal": shot.taste_goal.to_dict(),
            "shot_type": shot.shot_type.value,
            "shot_time_s": shot.shot_time_s,
            "beverage_out_g": shot.beverage_out_g,
            "target_yield_g": shot.target_yield_g,
            "exclude_from_local_optimization": shot.exclude_from_local_optimization,
            "optimization_weight": shot.optimization_weight,
            "profile_label": shot.profile_label,
            "profile_type": shot.profile_type,
            "shot_end_state": shot.shot_end_state,
            "profile_flow_valid": shot.profile_flow_valid,
            "profile_flow_masked": shot.profile_flow_masked,
        }
        for shot in reversed(shots[-limit:])
    ]


def maybe_start_local_dashboard(
    config: Config,
    stop_event: threading.Event,
    *,
    local_data_service: LocalDataService,
    grinder_catalog: GrinderCatalogPort | None = None,
) -> threading.Thread | None:
    if not config.local_dashboard_enabled:
        return None
    if len(config.local_dashboard_token) < 32:
        logger.warning("Local dashboard token is missing or too short.")
        return None
    from espresso_rl.adapters.local_dashboard import start_local_dashboard

    return start_local_dashboard(
        local_data_service,
        local_token=config.local_dashboard_token,
        host=config.local_dashboard_host,
        port=config.local_dashboard_port,
        stop_event=stop_event,
        grinder_catalog=grinder_catalog,
    )


def build_cpbo_recipe_space(
    baseline: Recipe,
    *,
    cpbo_config: CPBOConfig,
    recipe_domain: RecipeDomain,
) -> RecipeSpace:
    grind_resolution = (
        cpbo_config.stepless_grind_resolution
        if baseline.grinder_adjustment_mode == GrinderAdjustmentMode.STEPLESS
        else cpbo_config.stepped_grind_resolution
    )
    grind_radius = recipe_domain.grind_radius_steps
    return RecipeSpace(
        grind=RecipeParameter(
            name="grind_size",
            physical_min=baseline.relative_grind_steps_from_reference - grind_radius,
            physical_max=baseline.relative_grind_steps_from_reference + grind_radius,
            resolution=grind_resolution,
            unit="grinder_step_from_reference",
            constraints=("configured_recipe_domain",),
        ),
        dose=RecipeParameter(
            name="dose_g",
            physical_min=recipe_domain.dose_min_g,
            physical_max=recipe_domain.dose_max_g,
            resolution=cpbo_config.dose_resolution_g,
            unit="g",
            constraints=("configured_recipe_domain",),
        ),
        target_output=RecipeParameter(
            name="target_output_g",
            physical_min=recipe_domain.target_output_min_g,
            physical_max=recipe_domain.target_output_max_g,
            resolution=cpbo_config.target_output_resolution_g,
            unit="g",
            constraints=("configured_recipe_domain",),
        ),
        grinder_step_direction=baseline.grinder_step_direction,
        version=recipe_domain.effective_version,
    )


def open_repositories(
    config: Config,
) -> tuple[
    ShotRepository,
    RecommendationRepository,
    LocalDataRepository,
    PreferentialOptimizationRepository,
    LiveShotSessionRepository,
]:
    store = SQLiteStore(config.data_dir / "espresso_rl.db")
    return (
        SQLiteShotRepository(store),
        SQLiteRecommendationRepository(store),
        SQLiteLocalDataRepository(store),
        SQLitePreferentialOptimizationRepository(store),
        SQLiteLiveShotSessionRepository(store),
    )


def _same_machine_id(left: str, right: str) -> bool:
    if left == right:
        return True
    if left.startswith("gaggimate:") and right.startswith("gaggimate:"):
        return left.removeprefix("gaggimate:").casefold() == right.removeprefix(
            "gaggimate:"
        ).casefold()
    return False


def _profile_ids_match(left: str | None, right: str | None) -> bool:
    if left is None or right is None:
        return left is right
    return left.strip().casefold() == right.strip().casefold()


if __name__ == "__main__":
    main()
