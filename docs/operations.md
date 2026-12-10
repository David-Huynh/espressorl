# EspressoRL Operations

## Local Runtime

An EspressoRL container connects to one machine's MQTT broker and owns its local
optimization state. It receives canonicalized Gaggimate shot and preference
events, stores them in SQLite (`/data/espresso_rl/espresso_rl.db`), and publishes
CPBO recommendations and 4 Hz Live Assist commands.

Required MQTT topics:

```text
gaggimate/{topic_id}/shot/profile
gaggimate/{topic_id}/machine/state
gaggimate/{topic_id}/rl/preference
gaggimate/{topic_id}/rl/recommendation
gaggimate/{topic_id}/rl/status
gaggimate/{topic_id}/rl/shot/ack
gaggimate/{topic_id}/rl/shot/live
gaggimate/{topic_id}/rl/lifecycle/ack
```

Shot profiles and acknowledgements use QoS 1. The acknowledgement is an
adapter protocol emitted only after the canonical application use case returns:

- `accepted`: the physical shot was stored and processing completed.
- `already_processed`: an exact immutable replay was handled idempotently.
- `transient_failure`: storage or runtime processing was unavailable; retry.
- `permanent_rejection`: the payload or application classification is terminal;
  do not retry.

Every receipt carries the original `shot_id`, topic-bound `machine_id`, a
bounded reason code, retryability, and timestamp. Shot `machine_id` must match
the MQTT topic. Exception text and infrastructure details are never published.
The receipt is non-retained, so a lost receipt causes a safe idempotent replay
rather than accepting stale broker state.

The retained Gaggimate status packet is capped at 7,168 bytes, including at
most 4,096 bytes of recent-shot summaries. The adapter drops the oldest
summaries first and keeps the newest entries. This affects only the diagnostic
UI projection; physical shots, comparisons, recommendations, and CPBO state
remain in their repositories. If non-history status details cannot be encoded
within the budget, the adapter publishes a minimal attention status instead of
an oversized or invalid retained packet.

Live shot telemetry uses non-retained QoS 0 start, sample, and end events at a
nominal 250 ms cadence. The MQTT adapter validates topic ownership and channel
bounds before translating these payloads into canonical live-shot events. The
application service persists sequence gaps and session state through a
`LiveShotSessionRepository` backed by SQLite.
Live sessions never mutate recommendation or follow-through state. When the
immutable completed shot arrives over QoS 1, it becomes authoritative and the
duplicate live samples are removed. Stale sessions expire after 24 hours.

Corrections may exclude bad puck preparation, utility brews, or unobserved
recipe controls. Failed and aborted physical shots remain operational records
but never become preference observations. Only `finished` and `manual_finished`
are eligible completion states. Ordinary deactivation, `manual_or_interrupted`,
missing states and unknown strings are aborted, never silently valid.
`manual_finished` is reserved for an explicit finish operation.

## Post-shot recipe confirmation

"Use" displays the intended manual grinder setting. The firmware snapshots it at
brew start with `grind_observed=false` until the user confirms the combined grind
and dose prompt. Both interfaces offer Yes, Change values (editable grind/dose),
and Not sure. Editing reports the actual recipe for the completed shot without
changing machine targets. User-reported dose uses `dose_target_confirmed`; measured
dose remains measured when unchanged. `grind_observed` includes explicit user
reports and does not imply a grinder position sensor.

Not sure preserves the physical shot while its recipe stays unknown. Existing
CPBO recipe gating excludes it, and follow-through also requires known grind and
dose rather than assuming matching target numbers prove compliance. The prompt
uses existing durable artifact revisions and needs no additional MQTT round trip
to save an answer while the container is offline.

## Local Dashboard

```json
{
  "local_dashboard_enabled": true,
  "local_dashboard_port": 8081,
  "local_dashboard_token": "AT_LEAST_32_RANDOM_CHARS"
}
```

The dashboard can inspect local physical shots, CPBO eligibility, and context
resets, and exposes a local bundled grinder-catalog search endpoint
(`/api/grinders/search`). It must not render credentials, request headers, or
complete telemetry blobs.

## Delivery Reliability

The MQTT adapter uses a stable client ID, persistent session and QoS 1 lifecycle
subscriptions. Each lifecycle receipt identifies the SHA-256 of the exact topic,
a newline, and payload bytes. Broker acknowledgement alone never deletes the
firmware record. `DeliveryReceiptRepository` is a port; its SQLite adapter
journals completed processing before publishing a non-retained application
receipt. Storage/model failures remain retryable. A retry after saved feedback
resumes suggestion generation without adding another comparison. This is
at-least-once delivery: handlers must remain replay-safe because a process can
stop between application persistence and journaling its receipt.

## Verification

```bash
uv run python -m unittest discover -s tests -v
uv run python -m compileall -q src tests
```
