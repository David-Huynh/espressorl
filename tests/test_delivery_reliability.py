import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import test_cpbo_runtime_bridge as runtime
import test_gaggimate_adapter as mqtt
from espresso_rl.adapters.delivery_receipts import DatabaseDeliveryReceipts
from espresso_rl.adapters.sqlite_repositories import SQLiteStore, SQLiteUploadQueueRepository
from espresso_rl.application.cpbo_runtime import _physical_status
from espresso_rl.domain.cpbo import PhysicalShotStatus


class DeliveryReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = SQLiteStore(Path(self.directory.name) / "test.db")
        self.addCleanup(self.store.close)
        self.fixture = mqtt.GaggimateAdapterTests()
        self.fixture.setUp()
        self.client = self.fixture.client
        self.broker = mqtt.FakeMQTT()
        self.client._client = self.broker
        self.client._delivery_receipts = DatabaseDeliveryReceipts(self.store)
        self.topic = "gaggimate/AA_BB/rl/preference"

    def deliver(self, payload):
        raw = json.dumps(payload)
        self.client._on_message(self.broker, None, SimpleNamespace(topic=self.topic, payload=raw.encode()))
        return hashlib.sha256((self.topic + "\n" + raw).encode()).hexdigest()

    def preference(self):
        return dict(event_type="preference_feedback", schema_version=1, optimization_run_id="run",
                    new_shot_id="new", anchor_shot_id="anchor", label="abstain", install_id="install",
                    machine_id="gaggimate:AA_BB", timestamp=200, comparison_mode="best_incumbent",
                    taste_goal={"schema_version": 1, "mode": "balanced", "targets": {}}, source="webui")

    def test_offline_retry_then_durable_receipt_and_restart_replay(self):
        handle = Mock(side_effect=RuntimeError("model unavailable"))
        self.client._on_preference = handle
        identity = self.deliver(self.preference())
        self.assertEqual(self.broker.published, [])
        self.assertIsNone(self.client._delivery_receipts.get(identity))
        handle.side_effect = None
        self.deliver(self.preference())
        receipt = json.loads(self.broker.published[-1][1])
        self.assertEqual(receipt["delivery_id"], identity)
        self.assertEqual(receipt["outcome"], "accepted")
        self.client._delivery_receipts = DatabaseDeliveryReceipts(self.store)
        self.deliver(self.preference())
        self.assertEqual(handle.call_count, 2)
        self.assertEqual(len(self.broker.published), 2)

    def test_invalid_label_is_rejected_without_calling_application(self):
        self.client._on_preference = Mock()
        identity = self.deliver({**self.preference(), "label": "guess"})
        self.client._on_preference.assert_not_called()
        self.assertEqual(self.client._delivery_receipts.get(identity), "permanent_rejection")
        self.assertEqual(json.loads(self.broker.published[-1][1])["outcome"], "permanent_rejection")

    def test_receipt_journal_failure_does_not_acknowledge(self):
        self.client._on_preference = Mock()
        self.client._delivery_receipts = Mock(get=Mock(return_value=None), record=Mock(side_effect=OSError("disk full")))
        self.deliver(self.preference())
        self.assertEqual(self.broker.published, [])

    def test_queue_failure_retains_saved_shot_for_retry(self):
        import test_application_service as application
        from espresso_rl.application.services import EspressoRLService
        from espresso_rl.adapters.sqlite_repositories import SQLiteShotRepository, SQLiteRecommendationRepository
        shots = SQLiteShotRepository(self.store)
        queue = SQLiteUploadQueueRepository(self.store)
        failing_queue = Mock(wraps=queue)
        failing_queue.enqueue.side_effect = OSError("disk full")
        service = EspressoRLService(shots, SQLiteRecommendationRepository(self.store),
                                   upload_queue=failing_queue, clock=lambda: 200)
        event = application._shot_event(community_upload_enabled=True)
        with self.assertRaises(OSError):
            service.ingest_shot_profile(event)
        self.assertIsNotNone(shots.get(event.shot_id))
        self.assertEqual(queue.list_ready(200), [])
        failing_queue.enqueue.side_effect = None
        result = service.ingest_shot_profile(event)
        self.assertTrue(result.replayed)
        self.assertEqual(len(queue.list_ready(200)), 1)

    def test_persisted_preference_recovers_after_model_failure_and_restart(self):
        fixture = runtime.CPBORuntimeBridgeTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        bridge = fixture.bridge([6, 7])
        baseline = runtime._shot("baseline", grind=5)
        candidate = runtime._shot("new", grind=6)
        fixture.shots.rows.update(baseline=baseline, new=candidate)
        first = bridge.handle_shot(baseline).recommendation
        bridge.handle_shot(candidate)
        bridge._optimizer.suggest_next = Mock(side_effect=ValueError("model fit failed"))
        self.client._on_preference = bridge.handle_preference
        payload = {**self.preference(), "label": "new_better", "anchor_shot_id": "baseline",
                   "optimization_run_id": first.optimization_run_id}
        identity = self.deliver(payload)
        self.assertIsNone(self.client._delivery_receipts.get(identity))
        self.assertEqual(len(fixture.repository.list_comparisons(first.optimization_run_id)), 1)
        # Reconstruct the application service against persisted optimizer state.
        recovered = fixture.bridge([7])
        self.client._on_preference = recovered.handle_preference
        self.deliver(payload)
        self.assertEqual(self.client._delivery_receipts.get(identity), "accepted")
        self.assertEqual(len(fixture.repository.list_comparisons(first.optimization_run_id)), 1)
        self.assertEqual(fixture.recommendations[-1].projected_relative_step_from_reference, 7)

    def test_completion_allowlist_never_promotes_ambiguous_or_unknown_outcomes(self):
        for outcome in (None, "", "manual_or_interrupted", "interrupted", "typo", "aborted"):
            with self.subTest(outcome=outcome):
                self.assertEqual(_physical_status(runtime._shot("shot", grind=5, shot_end_state=outcome)), PhysicalShotStatus.ABORTED)
        for outcome in ("finished", "manual_finished"):
            self.assertEqual(_physical_status(runtime._shot("shot", grind=5, shot_end_state=outcome)), PhysicalShotStatus.VALID)
        self.assertEqual(_physical_status(runtime._shot("shot", grind=5, shot_end_state="machine_failure")), PhysicalShotStatus.MACHINE_FAILURE)

    def test_apply_success_does_not_prove_manual_grinder_was_moved(self):
        import test_application_service as application
        from espresso_rl.domain.follow_through import infer_follow_through
        from espresso_rl.domain.models import RecommendationApplyStatus, RecommendationDecision, FollowThroughState
        recommendation = application._recommendation()
        recommendation.apply_status = RecommendationApplyStatus.APPLIED
        actual = runtime._shot("actual", grind=2)
        result = infer_follow_through(actual, recommendation, RecommendationDecision.ACCEPTED)
        self.assertEqual(result.state, FollowThroughState.PARTIALLY_FOLLOWED)
        self.assertLess(result.attribution_weight, 1)
        self.assertEqual(actual.relative_grind_steps_from_reference, 2)

    def test_unknown_grind_never_becomes_followed_even_when_targets_match(self):
        import test_application_service as application
        from espresso_rl.domain.follow_through import infer_follow_through
        from espresso_rl.domain.models import RecommendationDecision, FollowThroughState
        recommendation = application._recommendation()
        shot = runtime._shot("unknown", grind=3)
        shot.grind_observed = False
        result = infer_follow_through(shot, recommendation, RecommendationDecision.ACCEPTED)
        self.assertEqual(result.state, FollowThroughState.UNKNOWN)
        fixture = runtime.CPBORuntimeBridgeTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        fixture.shots.rows[shot.shot_id] = shot
        outcome = fixture.bridge([4]).handle_shot(shot)
        self.assertEqual(outcome.skipped_reason, "recipe_controls_not_fully_known")
        self.assertFalse(outcome.awaiting_preference)

    def test_interrupted_candidate_does_not_request_a_comparison(self):
        fixture = runtime.CPBORuntimeBridgeTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        bridge = fixture.bridge([6, 7])
        baseline = runtime._shot("baseline", grind=5)
        fixture.shots.rows[baseline.shot_id] = baseline
        bridge.handle_shot(baseline)
        interrupted = runtime._shot("interrupted", grind=6, shot_end_state="manual_or_interrupted")
        fixture.shots.rows[interrupted.shot_id] = interrupted
        result = bridge.handle_shot(interrupted)
        self.assertFalse(result.awaiting_preference)
        self.assertIsNone(result.preference_request)
        self.assertEqual(fixture.repository.get_shot(interrupted.shot_id).status, PhysicalShotStatus.ABORTED)
