from __future__ import annotations

import logging
import signal
import sys
import threading
from dataclasses import replace
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

from espresso_rl.adapters.gaggimate_mqtt import GaggimateMQTTClient
from espresso_rl.adapters.json_grinder_catalog import JsonGrinderCatalog
from espresso_rl.adapters.neubay_model_loader import LoadedNeubayModels, load_verified_neubay_models
from espresso_rl.adapters.delivery_receipts import DatabaseDeliveryReceipts
from espresso_rl.adapters.postgres_repositories import (
    PostgresActorTasteHistoryRepository,
    PostgresCommunityWarehouse,
    PostgresLocalDataRepository,
    PostgresLiveShotSessionRepository,
    PostgresPreferentialOptimizationRepository,
    PostgresRecommendationRepository,
    PostgresShotRepository,
    PostgresStore,
    PostgresUploadQueueRepository,
)
from espresso_rl.adapters.sqlite_repositories import (
    SQLiteActorTasteHistoryRepository,
    SQLiteLocalDataRepository,
    SQLiteLiveShotSessionRepository,
    SQLitePreferentialOptimizationRepository,
    SQLiteRecommendationRepository,
    SQLiteShotRepository,
    SQLiteStore,
    SQLiteUploadQueueRepository,
)
from espresso_rl.adapters.supabase_community_queue import (
    SupabaseCommunityQueueClient,
    SupabaseCommunityQueueConfig,
)
from espresso_rl.adapters.supabase_credentials import (
    JsonCommunityCredentialStore,
    SupabaseCredentialRegistrar,
    SupabaseCredentialRegistrarConfig,
)
from espresso_rl.adapters.supabase_upload import (
    SignedSupabaseUploadClient,
    SignedUploadConfig,
    UploadQueueWorker,
)
from espresso_rl.application.admin_pipeline import AdminPipelineService
from espresso_rl.application.live_assist import LiveAssistPolicyService, is_stage2_taste_run_id
from espresso_rl.application.live_telemetry import LiveShotTelemetryService
from espresso_rl.application.community_credentials import CommunityCredentialService
from espresso_rl.application.community_mirror import CommunityMirrorService
from espresso_rl.application.community_validation import CommunityValidationService
from espresso_rl.application.cpbo_runtime import CPBORuntimeBridge, strict_context_from_shot
from espresso_rl.application.grinder_warm_start import LocalGrinderWarmStartService
from espresso_rl.application.local_data import LocalDataService
from espresso_rl.application.offline_dataset_export import OfflineDatasetExportService
from espresso_rl.application.preference_optimization import (
    ConsecutivePreferenceOptimizationService,
)
from espresso_rl.application.runtime_coordinator import (
    AutoTuningRuntimeCoordinator,
    PostShotOptimizationResult,
)
from espresso_rl.application.services import EspressoRLService
from espresso_rl.application.upload_maintenance import UploadQueueMaintenanceService
from espresso_rl.config import Config
from espresso_rl.domain.community import CommunityUploadCredentials
from espresso_rl.domain.cpbo import (
    CPBOProfile,
    ComparisonMode,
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
    UploadQueueMaintenanceEvent,
)
from espresso_rl.domain.models import (
    GrinderAdjustmentMode,
    Recipe,
    Recommendation,
    RecommendationStatus,
    UploadQueueStatus,
)
from espresso_rl.domain.optimization import DEFAULT_OPTIMIZER_MODE, OPTIMIZER_MODE_CPBO
from espresso_rl.domain.taste_goal import TasteGoal
from espresso_rl.optimizers.cpbo import ConsecutivePreferentialBayesianOptimizer
from espresso_rl.optimizers.cpbo_config import (
    CPBOConfig,
    application_cpbo_config,
    paper_fidelity_cpbo_config,
)
from espresso_rl.optimizers.cpbo_trace import TRACE_FEATURE_NAMES, extract_trace_features
from espresso_rl.ports.community import CommunityCredentialRegistrar, CommunityCredentialStore
from espresso_rl.ports.grinder_catalog import GrinderCatalogPort
from espresso_rl.ports.live_telemetry import ActorTasteHistoryRepository, LiveShotSessionRepository
from espresso_rl.ports.preference_optimization import PreferentialOptimizationRepository
from espresso_rl.ports.repositories import (
    LocalDataRepository,
    RecommendationRepository,
    ShotRepository,
    UploadQueueRepository,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-32s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    config = Config.load()
    if config.deployment_role == "admin":
        run_admin(config)
        return
    run_public(config)


def run_public(config: Config) -> None:
    logger.info("EspressoRL starting [optimizer_mode=%s]", config.optimizer_mode)
    maybe_resolve_community_upload_credentials(config)
    (
        shot_repo,
        recommendation_repo,
        upload_queue_repo,
        local_data_repo,
        preference_optimization_repo,
        live_shot_repo,
    ) = open_repositories(config)
    actor_taste_repo: ActorTasteHistoryRepository = (
        PostgresActorTasteHistoryRepository(shot_repo._store)
        if config.storage_backend == "postgres"
        else SQLiteActorTasteHistoryRepository(shot_repo._store)
    )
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

    def make_cpbo_service(cpbo_config: CPBOConfig) -> ConsecutivePreferenceOptimizationService:
        return ConsecutivePreferenceOptimizationService(
            repository=preference_optimization_repo,
            optimizer=ConsecutivePreferentialBayesianOptimizer(cpbo_config),
            recipe_space_factory=lambda baseline, recipe_domain: build_cpbo_recipe_space(
                baseline,
                cpbo_config=cpbo_config,
                recipe_domain=recipe_domain,
            ),
            random_seed=cpbo_config.random_seed,
            configuration_version=cpbo_config.effective_configuration_version,
            recipe_domain=cpbo_config.recipe_domain,
            initial_trust_region_length=cpbo_config.trust_region.initial_length,
            trace_feature_extractor=lambda sequence: (
                TRACE_FEATURE_NAMES,
                extract_trace_features(sequence, cpbo_config.trace).values,
            ),
            clock=config.now,
        )

    cpbo_service = make_cpbo_service(config.cpbo)
    service = EspressoRLService(
        shots=shot_repo,
        recommendations=recommendation_repo,
        upload_queue=upload_queue_for_service(config, upload_queue_repo),
        clock=config.now,
        community_upload_enabled_default=False,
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
        comparison_sink=service.enqueue_comparison_upload,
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
    upload_maintenance = UploadQueueMaintenanceService(upload_queue_repo, clock=config.now)
    local_data_service = LocalDataService(
        local_data_repo,
        install_id=config.install_id,
        machine_id=config.machine_id,
        clock=config.now,
    )
    stop_event = threading.Event()
    admin_pipeline = maybe_build_admin_pipeline_service(config)
    collector_thread = maybe_start_admin_collector_worker(
        config,
        stop_event,
        admin_pipeline=admin_pipeline,
    )
    dashboard_thread = maybe_start_admin_dashboard(
        config,
        stop_event,
        admin_pipeline=admin_pipeline,
    )
    local_dashboard_thread = maybe_start_local_dashboard(
        config,
        stop_event,
        local_data_service=local_data_service,
        upload_maintenance=upload_maintenance,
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
                upload_maintenance=upload_maintenance,
                shot_repo=shot_repo,
                upload_queue_repo=upload_queue_repo,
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

    def publish_upload_queue_status() -> None:
        with status_context_lock:
            machine_id = status_context["machine_id"] or config.machine_id
            bean_context_id = status_context["bean_context_id"]
            grinder_context_id = status_context["grinder_context_id"]
        publish_status(machine_id, bean_context_id, grinder_context_id)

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

    def on_upload_maintenance(event: UploadQueueMaintenanceEvent) -> None:
        if event.action == "purge_rejected":
            result = upload_maintenance.purge_rejected(
                limit=event.limit,
                local_record_id=event.local_record_id,
            )
            logger.info("Upload purge result=%s", result)
        else:
            result = upload_maintenance.requeue_valid_rejected(limit=event.limit)
            logger.info("Upload requeue result=%s", result)
        publish_status(event.machine_id, event.bean_context_id, event.grinder_context_id)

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
        on_upload_maintenance=on_upload_maintenance,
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
        for thread in (upload_thread, collector_thread, dashboard_thread, local_dashboard_thread):
            if thread is not None:
                thread.join(timeout=5)
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    mqtt_client.start()
    upload_thread = maybe_start_upload_worker(
        config,
        upload_queue_repo,
        stop_event,
        on_queue_changed=publish_upload_queue_status,
    )
    maybe_publish_startup_recommendation(
        config,
        service,
        mqtt_client,
        upload_maintenance=upload_maintenance,
        shot_repo=shot_repo,
        upload_queue_repo=upload_queue_repo,
        cpbo_runtime=cpbo_runtime,
        live_assist=live_assist,
        loaded_models=loaded_models,
    )
    logger.info("Listening for canonical CPBO events via Gaggimate MQTT adapter")
    signal.pause()


def run_admin(config: Config) -> None:
    logger.info("EspressoRL admin runtime starting")
    stop_event = threading.Event()
    admin_pipeline = maybe_build_admin_pipeline_service(config)
    collector_thread = maybe_start_admin_collector_worker(
        config,
        stop_event,
        admin_pipeline=admin_pipeline,
    )
    dashboard_thread = maybe_start_admin_dashboard(
        config,
        stop_event,
        admin_pipeline=admin_pipeline,
    )

    def shutdown(sig: int, frame: object) -> None:
        logger.info("Shutting down admin runtime (signal %d)", sig)
        stop_event.set()
        for thread in (collector_thread, dashboard_thread):
            if thread is not None:
                thread.join(timeout=5)
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    if collector_thread is None and dashboard_thread is None:
        logger.warning("Admin runtime has no enabled collector or dashboard; waiting for shutdown.")
    signal.pause()


def maybe_publish_startup_recommendation(
    config: Config,
    service: EspressoRLService,
    mqtt_client: GaggimateMQTTClient,
    upload_maintenance: UploadQueueMaintenanceService | None = None,
    shot_repo: ShotRepository | None = None,
    upload_queue_repo: UploadQueueRepository | None = None,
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
            upload_maintenance=upload_maintenance,
            shot_repo=shot_repo,
            upload_queue_repo=upload_queue_repo,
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
    cpbo_runtime: CPBORuntimeBridge,
    upload_maintenance: UploadQueueMaintenanceService | None,
    shot_repo: ShotRepository | None,
    upload_queue_repo: UploadQueueRepository | None,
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

    upload_queue_count = 0
    upload_queue_status_counts: dict[str, int] = {}
    if upload_queue_repo is not None:
        upload_queue_count = len(upload_queue_repo.list_ready(now=now, limit=1_000_000))
        upload_queue_status_counts = {
            status.value: count for status, count in upload_queue_repo.count_by_status().items()
        }
    rejected_summaries = (
        upload_maintenance.list_rejected(limit=20)
        if upload_maintenance is not None
        else []
    )
    latest_rejected = rejected_summaries[0] if rejected_summaries else None
    rejected_record_ids = {
        item.local_record_id
        for item in rejected_summaries
        if item.local_record_type == "shot" and item.local_record_id
    }
    community_upload_enabled = (
        config.should_enqueue_community_uploads()
        and service.community_upload_enabled_for(config.install_id, machine_id)
    )
    runtime_health = _runtime_health_payload(
        config=config,
        bean_context_id=bean_context_id,
        grinder_context_id=grinder_context_id,
        optimizer_shot_count=len(optimizer_shots),
        last_recommendation_id=last_recommendation_id,
        upload_queue_status_counts=upload_queue_status_counts,
        upload_queue_available=upload_queue_repo is not None,
        community_upload_requested=community_upload_enabled,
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
            community_upload_enabled=community_upload_enabled,
            upload_queue_status_counts=upload_queue_status_counts,
        ),
        "timestamp": now,
        "last_shot_id": last_shot_id,
        "last_shot_at": last_shot_at,
        "last_shot_type": last_shot_record.shot_type.value if last_shot_record else None,
        "last_shot_time_s": last_shot_record.shot_time_s if last_shot_record else None,
        "last_shot_beverage_out_g": last_shot_record.beverage_out_g if last_shot_record else None,
        "last_shot_target_yield_g": last_shot_record.target_yield_g if last_shot_record else None,
        "recent_shots": recent_shot_summaries(recent, rejected_record_ids),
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
        "upload_queue_count": upload_queue_count,
        "upload_queue_pending_count": upload_queue_status_counts.get(UploadQueueStatus.PENDING.value, 0),
        "upload_queue_failed_count": upload_queue_status_counts.get(UploadQueueStatus.FAILED.value, 0),
        "upload_queue_rejected_count": upload_queue_status_counts.get(UploadQueueStatus.REJECTED.value, 0),
        "upload_queue_uploaded_count": upload_queue_status_counts.get(UploadQueueStatus.UPLOADED.value, 0),
        "upload_queue_last_rejected_id": latest_rejected.upload_id if latest_rejected else None,
        "upload_queue_last_rejected_record_type": latest_rejected.local_record_type if latest_rejected else None,
        "upload_queue_last_rejected_record_id": latest_rejected.local_record_id if latest_rejected else None,
        "upload_queue_last_rejected_error": latest_rejected.error_message if latest_rejected else None,
        "upload_queue_last_rejected_at": latest_rejected.updated_at if latest_rejected else None,
        "community_upload_enabled": community_upload_enabled,
        "grinder_catalog_search_url": grinder_catalog_search_url(config),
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
    community_upload_enabled: bool,
    upload_queue_status_counts: dict[str, int],
) -> list[dict[str, str]]:
    def step(key: str, label: str, state: str, detail: str) -> dict[str, str]:
        return {"key": key, "label": label, "state": state, "detail": detail}

    context_ready = bool(bean_context_id and grinder_context_id)
    steps = [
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
    pending = upload_queue_status_counts.get(UploadQueueStatus.PENDING.value, 0)
    failed = upload_queue_status_counts.get(UploadQueueStatus.FAILED.value, 0)
    rejected = upload_queue_status_counts.get(UploadQueueStatus.REJECTED.value, 0)
    if not community_upload_enabled:
        state, detail = "off", "Community upload is disabled."
    elif rejected:
        state, detail = "attention", f"{rejected} upload record(s) rejected."
    elif failed:
        state, detail = "attention", f"{failed} upload record(s) waiting to retry."
    elif pending:
        state, detail = "waiting", f"{pending} upload record(s) queued."
    else:
        state, detail = "ok", "Upload queue is clear."
    steps.append(step("community_upload", "Community upload", state, detail))
    return steps


def _runtime_health_payload(
    *,
    config: Config,
    bean_context_id: str | None,
    grinder_context_id: str | None,
    optimizer_shot_count: int,
    last_recommendation_id: str | None,
    upload_queue_status_counts: dict[str, int],
    upload_queue_available: bool,
    community_upload_requested: bool,
) -> dict[str, object]:
    upload_configured = bool(
        config.supabase_ingest_url
        and (
            (config.upload_auth_scheme == "ed25519" and config.upload_ed25519_private_seed)
            or config.upload_secret
        )
    )
    pending = upload_queue_status_counts.get(UploadQueueStatus.PENDING.value, 0)
    failed = upload_queue_status_counts.get(UploadQueueStatus.FAILED.value, 0)
    rejected = upload_queue_status_counts.get(UploadQueueStatus.REJECTED.value, 0)
    waiting_reasons: list[str] = []
    warnings: list[str] = []
    if not bean_context_id:
        waiting_reasons.append("Select a bean context.")
    if not grinder_context_id:
        waiting_reasons.append("Select a grinder context.")
    if community_upload_requested and not upload_queue_available:
        warnings.append("Community upload is enabled but the local upload queue is unavailable.")
    if community_upload_requested and not upload_configured:
        warnings.append("Community upload is enabled but upload credentials are incomplete.")
    if rejected:
        warnings.append(f"{rejected} community upload record(s) were rejected by the backend.")
    if failed:
        warnings.append(f"{failed} community upload record(s) are waiting to retry.")
    if warnings:
        status, summary = "attention", warnings[0]
    elif waiting_reasons:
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
        "runtime_health_storage_backend": config.storage_backend,
        "runtime_health_storage_available": True,
        "runtime_health_upload_configured": upload_configured,
        "runtime_health_community_upload_requested": community_upload_requested,
        "runtime_health_pending_upload_count": pending,
        "runtime_health_failed_upload_count": failed,
        "runtime_health_rejected_upload_count": rejected,
    }


def recent_shot_summaries(shots: list, rejected_record_ids: set[str], limit: int = 10) -> list[dict]:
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
            "rejected_upload": shot.shot_id in rejected_record_ids,
        }
        for shot in reversed(shots[-limit:])
    ]


def grinder_catalog_search_url(config: Config) -> str:
    for source_url in (config.supabase_ingest_url, config.supabase_registration_url):
        derived = _derive_supabase_function_url(source_url, "espresso-rl-grinder-search")
        if derived:
            return derived
    if config.local_dashboard_enabled:
        host = str(config.local_dashboard_host or "").strip()
        if host and host.lower() not in {"127.0.0.1", "localhost", "0.0.0.0", "::", "::1"}:
            return f"http://{host}:{int(config.local_dashboard_port)}/api/grinders/search"
    return ""


def _derive_supabase_function_url(source_url: str, function_name: str) -> str:
    text = str(source_url or "").strip().rstrip("/")
    if not text:
        return ""
    parts = urlsplit(text)
    if not parts.scheme or not parts.netloc:
        return ""
    path_parts = [part for part in parts.path.split("/") if part]
    if len(path_parts) >= 3 and path_parts[-3] == "functions" and path_parts[-2] == "v1":
        path_parts[-1] = function_name
    else:
        path_parts.extend(["functions", "v1", function_name])
    return urlunsplit((parts.scheme, parts.netloc, "/" + "/".join(path_parts), "", ""))


def maybe_start_upload_worker(
    config: Config,
    upload_queue_repo: UploadQueueRepository,
    stop_event: threading.Event,
    *,
    on_queue_changed: Callable[[], None] | None = None,
) -> threading.Thread | None:
    if config.deployment_role == "admin" or not config.community_upload_enabled:
        return None
    has_credential = bool(
        (config.upload_auth_scheme == "ed25519" and config.upload_ed25519_private_seed)
        or config.upload_secret
    )
    if not config.supabase_ingest_url or not has_credential:
        logger.warning("Community upload configured without an ingest URL/credential; records remain local.")
        return None
    worker = UploadQueueWorker(
        upload_queue_repo,
        SignedSupabaseUploadClient(
            SignedUploadConfig(
                ingest_url=config.supabase_ingest_url,
                install_id=config.install_id,
                upload_secret=config.upload_secret,
                upload_token_id=config.upload_token_id,
                auth_scheme=config.upload_auth_scheme,
                ed25519_private_seed=config.upload_ed25519_private_seed,
                ed25519_public_key=config.upload_ed25519_public_key,
                max_payload_bytes=config.upload_max_payload_bytes,
            )
        ),
        clock=config.now,
        on_queue_changed=on_queue_changed,
    )

    def loop() -> None:
        while not stop_event.is_set():
            try:
                worker.run_once()
            except Exception:
                logger.exception("Upload worker cycle failed")
            stop_event.wait(config.upload_worker_interval_s)

    thread = threading.Thread(target=loop, name="espresso-rl-upload", daemon=True)
    thread.start()
    return thread


def maybe_resolve_community_upload_credentials(
    config: Config,
    *,
    store: CommunityCredentialStore | None = None,
    registrar: CommunityCredentialRegistrar | None = None,
) -> CommunityUploadCredentials | None:
    if config.deployment_role == "admin" or not config.community_upload_enabled:
        return None
    configured = _configured_upload_credentials(config)
    if configured is not None:
        return _apply_upload_credentials(config, configured)
    credential_store = store or JsonCommunityCredentialStore(
        config.data_dir / "community_upload_credentials.json"
    )
    stored = credential_store.load()
    if stored is not None:
        return _apply_upload_credentials(config, stored)
    if registrar is None and not config.supabase_registration_url:
        logger.warning("Community upload has no credentials or registration URL.")
        return None
    credential_registrar = registrar or SupabaseCredentialRegistrar(
        SupabaseCredentialRegistrarConfig(registration_url=config.supabase_registration_url)
    )
    try:
        credentials = CommunityCredentialService(
            store=credential_store,
            registrar=credential_registrar,
        ).resolve_for_upload(allow_registration=True)
    except Exception as exc:
        logger.warning("Community upload registration failed: %s", exc)
        return None
    return _apply_upload_credentials(config, credentials) if credentials is not None else None


def _configured_upload_credentials(config: Config) -> CommunityUploadCredentials | None:
    if config.upload_auth_scheme == "ed25519" and config.upload_ed25519_private_seed and config.upload_ed25519_public_key:
        return CommunityUploadCredentials(
            install_id=config.install_id,
            upload_token_id=config.upload_token_id,
            auth_scheme="ed25519",
            ed25519_public_key=config.upload_ed25519_public_key,
            ed25519_private_seed=config.upload_ed25519_private_seed,
        )
    if not config.upload_secret:
        return None
    return CommunityUploadCredentials(
        install_id=config.install_id,
        upload_token_id=config.upload_token_id,
        upload_secret=config.upload_secret,
        auth_scheme="hmac",
    )


def _apply_upload_credentials(
    config: Config,
    credentials: CommunityUploadCredentials,
) -> CommunityUploadCredentials:
    config.install_id = credentials.install_id
    config.upload_token_id = credentials.upload_token_id
    config.upload_auth_scheme = credentials.auth_scheme
    config.upload_secret = credentials.upload_secret
    config.upload_ed25519_public_key = credentials.ed25519_public_key
    config.upload_ed25519_private_seed = credentials.ed25519_private_seed
    return credentials


def maybe_start_admin_collector_worker(
    config: Config,
    stop_event: threading.Event,
    admin_pipeline: AdminPipelineService | None = None,
) -> threading.Thread | None:
    if config.deployment_role != "admin" or not config.admin_collector_enabled:
        return None
    if config.storage_backend != "postgres":
        logger.warning("Admin collector requires Postgres storage.")
        return None
    if not config.supabase_rest_url or not config.supabase_service_role_key:
        logger.warning("Admin collector is missing Supabase admin credentials.")
        return None
    pipeline = admin_pipeline or build_admin_pipeline_service(config)

    def loop() -> None:
        last_source_purge_at = 0
        while not stop_event.is_set():
            try:
                pipeline.mirror_once(
                    limit=config.admin_collector_batch_size,
                    requested_by="admin_collector",
                )
                pipeline.validate_once(
                    limit=config.admin_collector_batch_size,
                    requested_by="admin_collector",
                )
                now = config.now()
                if config.admin_source_purge_enabled and now - last_source_purge_at >= 3600:
                    pipeline.purge_source_once(requested_by="admin_collector")
                    last_source_purge_at = now
            except Exception:
                logger.exception("Admin community pipeline cycle failed")
            stop_event.wait(config.admin_collector_interval_s)

    thread = threading.Thread(target=loop, name="espresso-rl-admin-mirror", daemon=True)
    thread.start()
    return thread


def maybe_start_admin_dashboard(
    config: Config,
    stop_event: threading.Event,
    admin_pipeline: AdminPipelineService | None = None,
) -> threading.Thread | None:
    if config.deployment_role != "admin" or not config.admin_dashboard_enabled:
        return None
    if config.storage_backend != "postgres":
        logger.warning("Admin dashboard requires Postgres storage.")
        return None
    if len(config.admin_dashboard_token) < 32:
        logger.warning("Admin dashboard token is missing or too short.")
        return None
    from espresso_rl.adapters.admin_dashboard import start_admin_dashboard

    return start_admin_dashboard(
        admin_pipeline or build_admin_pipeline_service(config),
        admin_token=config.admin_dashboard_token,
        host=config.admin_dashboard_host,
        port=config.admin_dashboard_port,
        stop_event=stop_event,
    )


def maybe_start_local_dashboard(
    config: Config,
    stop_event: threading.Event,
    *,
    local_data_service: LocalDataService,
    upload_maintenance: UploadQueueMaintenanceService,
    grinder_catalog: GrinderCatalogPort | None = None,
) -> threading.Thread | None:
    if config.deployment_role != "public" or not config.local_dashboard_enabled:
        return None
    if len(config.local_dashboard_token) < 32:
        logger.warning("Local dashboard token is missing or too short.")
        return None
    from espresso_rl.adapters.local_dashboard import start_local_dashboard

    return start_local_dashboard(
        local_data_service,
        upload_maintenance,
        local_token=config.local_dashboard_token,
        host=config.local_dashboard_host,
        port=config.local_dashboard_port,
        stop_event=stop_event,
        grinder_catalog=grinder_catalog,
    )


def maybe_build_admin_pipeline_service(config: Config) -> AdminPipelineService | None:
    if config.deployment_role != "admin" or config.storage_backend != "postgres":
        return None
    collector_ready = (
        config.admin_collector_enabled
        and bool(config.supabase_rest_url)
        and bool(config.supabase_service_role_key)
    )
    dashboard_ready = config.admin_dashboard_enabled and len(config.admin_dashboard_token) >= 32
    return build_admin_pipeline_service(config) if collector_ready or dashboard_ready else None


def build_admin_pipeline_service(config: Config) -> AdminPipelineService:
    warehouse = PostgresCommunityWarehouse(PostgresStore(config.postgres_dsn))
    mirror = None
    if config.supabase_rest_url and config.supabase_service_role_key:
        mirror = CommunityMirrorService(
            source=SupabaseCommunityQueueClient(
                SupabaseCommunityQueueConfig(
                    rest_url=config.supabase_rest_url,
                    service_role_key=config.supabase_service_role_key,
                    admin_id=config.admin_collector_id,
                    claim_lease_seconds=config.admin_collector_lease_seconds,
                )
            ),
            warehouse=warehouse,
        )
    return AdminPipelineService(
        warehouse=warehouse,
        mirror=mirror,
        validator=CommunityValidationService(warehouse=warehouse),
        offline_dataset_exporter=OfflineDatasetExportService(
            warehouse,
            clock=config.now,
            exporter_version=config.build_git_sha or "development",
        ),
        source_mirrored_retention_days=config.admin_source_mirrored_retention_days,
        source_rejected_retention_days=config.admin_source_rejected_retention_days,
        source_failed_retention_days=config.admin_source_failed_retention_days,
        clock=config.now,
    )


def upload_queue_for_service(
    config: Config,
    upload_queue_repo: UploadQueueRepository,
) -> UploadQueueRepository | None:
    return upload_queue_repo if config.should_enqueue_community_uploads() else None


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
    UploadQueueRepository,
    LocalDataRepository,
    PreferentialOptimizationRepository,
    LiveShotSessionRepository,
]:
    if config.storage_backend == "postgres":
        store = PostgresStore(config.postgres_dsn)
        return (
            PostgresShotRepository(store),
            PostgresRecommendationRepository(store),
            PostgresUploadQueueRepository(store),
            PostgresLocalDataRepository(store),
            PostgresPreferentialOptimizationRepository(store),
            PostgresLiveShotSessionRepository(store),
        )
    store = SQLiteStore(config.data_dir / "espresso_rl.db")
    return (
        SQLiteShotRepository(store),
        SQLiteRecommendationRepository(store),
        SQLiteUploadQueueRepository(store),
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
