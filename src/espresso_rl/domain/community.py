from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from espresso_rl.domain.taste_goal import TasteGoal

SAFE_COMMUNITY_REJECTION_CATEGORIES = frozenset(
    {
        "invalid_schema",
        "invalid_signature",
        "rate_limited",
        "impossible_flow",
        "duplicate_shot_id",
        "payload_too_large",
    }
)

COMMUNITY_COMPARISON_LABELS = frozenset({"new_better", "anchor_better", "tie"})
COMMUNITY_COMPARISON_MODES = frozenset({"global_previous", "best_incumbent"})


COMMUNITY_AUTH_SCHEMES = frozenset({"hmac", "ed25519"})


@dataclass(frozen=True)
class CommunityUploadCredentials:
    install_id: str
    upload_token_id: str
    upload_secret: str = ""
    auth_scheme: str = "hmac"
    ed25519_public_key: str = ""
    ed25519_private_seed: str = ""

    def __post_init__(self) -> None:
        if not self.install_id:
            raise ValueError("install_id is required")
        if self.upload_token_id is None:
            raise ValueError("upload_token_id is required")
        scheme = (self.auth_scheme or "hmac").strip().lower()
        if scheme not in COMMUNITY_AUTH_SCHEMES:
            raise ValueError("auth_scheme must be 'hmac' or 'ed25519'")
        object.__setattr__(self, "auth_scheme", scheme)
        if scheme == "ed25519":
            if len(self.ed25519_public_key) != 64 or any(
                c not in "0123456789abcdef" for c in self.ed25519_public_key.lower()
            ):
                raise ValueError("ed25519_public_key must be a 64-char hex digest")
            if len(self.ed25519_private_seed) != 64 or any(
                c not in "0123456789abcdef" for c in self.ed25519_private_seed.lower()
            ):
                raise ValueError("ed25519_private_seed must be a 64-char hex digest")
            object.__setattr__(self, "ed25519_public_key", self.ed25519_public_key.lower())
            object.__setattr__(self, "ed25519_private_seed", self.ed25519_private_seed.lower())
        else:
            if len(self.upload_secret) < 32:
                raise ValueError("upload_secret must be at least 32 characters")

    @property
    def is_ed25519(self) -> bool:
        return self.auth_scheme == "ed25519"


@dataclass(frozen=True)
class CommunityRawUpload:
    install_id: str
    upload_id: str
    payload_hash: str
    event_type: str
    payload_json: dict[str, Any]
    received_at: str | None = None

    def __post_init__(self) -> None:
        if not self.install_id:
            raise ValueError("install_id is required")
        if not self.upload_id:
            raise ValueError("upload_id is required")
        if len(self.payload_hash) != 64 or any(char not in "0123456789abcdef" for char in self.payload_hash.lower()):
            raise ValueError("payload_hash must be a sha256 hex digest")
        if self.event_type not in {"shot_record", "recommendation_record", "comparison_record"}:
            raise ValueError("unsupported community upload event_type")


@dataclass(frozen=True)
class CommunityValidatedShot:
    install_id: str
    upload_id: str
    shot_id: str
    payload_json: dict[str, Any]
    trust_weight: float
    validation_summary: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.install_id:
            raise ValueError("install_id is required")
        if not self.upload_id:
            raise ValueError("upload_id is required")
        if not self.shot_id:
            raise ValueError("shot_id is required")
        if self.payload_json.get("event_type") != "shot_record":
            raise ValueError("validated shot payload must be a shot_record")
        if self.payload_json.get("install_id") != self.install_id:
            raise ValueError("validated shot install_id does not match payload")
        if self.payload_json.get("shot_id") != self.shot_id:
            raise ValueError("validated shot_id does not match payload")
        if not 0.0 <= float(self.trust_weight) <= 1.0:
            raise ValueError("trust_weight must be between 0 and 1")
        TasteGoal.from_dict(self.payload_json.get("taste_goal"))


@dataclass(frozen=True)
class CommunityRecommendationRecord:
    install_id: str
    upload_id: str
    recommendation_id: str
    payload_json: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.install_id:
            raise ValueError("install_id is required")
        if not self.upload_id:
            raise ValueError("upload_id is required")
        if not self.recommendation_id:
            raise ValueError("recommendation_id is required")
        if self.payload_json.get("event_type") != "recommendation_record":
            raise ValueError("recommendation payload must be a recommendation_record")
        TasteGoal.from_dict(self.payload_json.get("taste_goal"))


@dataclass(frozen=True)
class PairwiseShotComparison:
    """Canonical comparison data, independent of the proposing optimizer."""

    comparison_id: str
    optimization_run_id: str
    new_shot_id: str
    anchor_shot_id: str
    label: str
    comparison_mode: str
    created_at: int
    install_id: str
    machine_id: str
    machine_adapter: str | None = None
    recommendation_id: str | None = None
    bean_context_id: str | None = None
    grinder_context_id: str | None = None
    profile_id: str | None = None
    raw_profile_hash: str | None = None
    taste_goal: TasteGoal = field(default_factory=TasteGoal.balanced)

    def __post_init__(self) -> None:
        required = (
            self.comparison_id,
            self.optimization_run_id,
            self.new_shot_id,
            self.anchor_shot_id,
            self.install_id,
            self.machine_id,
        )
        if any(not isinstance(value, str) or not value.strip() for value in required):
            raise ValueError("comparison identifiers are required")
        if self.new_shot_id == self.anchor_shot_id:
            raise ValueError("comparison requires two distinct physical shots")
        if self.label not in COMMUNITY_COMPARISON_LABELS:
            raise ValueError("comparison label is invalid")
        if self.comparison_mode not in COMMUNITY_COMPARISON_MODES:
            raise ValueError("comparison mode is invalid")
        if self.created_at < 0:
            raise ValueError("comparison created_at must be nonnegative")
        if not isinstance(self.taste_goal, TasteGoal):
            object.__setattr__(self, "taste_goal", TasteGoal.from_dict(self.taste_goal))


@dataclass(frozen=True)
class CommunityComparisonRecord:
    """An optimizer-neutral, oriented comparison between two physical shots."""

    install_id: str
    upload_id: str
    comparison_id: str
    payload_json: dict[str, Any]
    trust_weight: float
    validation_summary: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.install_id:
            raise ValueError("install_id is required")
        if not self.upload_id:
            raise ValueError("upload_id is required")
        if not self.comparison_id:
            raise ValueError("comparison_id is required")
        if self.payload_json.get("event_type") != "comparison_record":
            raise ValueError("comparison payload must be a comparison_record")
        if self.payload_json.get("install_id") != self.install_id:
            raise ValueError("comparison install_id does not match payload")
        if self.payload_json.get("comparison_id") != self.comparison_id:
            raise ValueError("comparison_id does not match payload")
        if self.payload_json.get("label") not in COMMUNITY_COMPARISON_LABELS:
            raise ValueError("comparison label is invalid")
        if self.payload_json.get("comparison_mode") not in COMMUNITY_COMPARISON_MODES:
            raise ValueError("comparison mode is invalid")
        if self.payload_json.get("new_shot_id") == self.payload_json.get("anchor_shot_id"):
            raise ValueError("comparison requires two distinct physical shots")
        for field_name in ("optimization_run_id", "new_shot_id", "anchor_shot_id", "machine_id"):
            value = self.payload_json.get(field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"comparison {field_name} is required")
        created_at = self.payload_json.get("created_at")
        if isinstance(created_at, bool) or not isinstance(created_at, int) or created_at < 0:
            raise ValueError("comparison created_at must be a nonnegative integer")
        if not 0.0 <= float(self.trust_weight) <= 1.0:
            raise ValueError("trust_weight must be between 0 and 1")
        TasteGoal.from_dict(self.payload_json.get("taste_goal"))


@dataclass(frozen=True)
class CommunityInstallStats:
    validated_shots: int = 0
    rejected_uploads: int = 0
    abuse_events: int = 0


@dataclass(frozen=True)
class InstallTrustScore:
    install_id: str
    trust_score: float
    reason: str

    def __post_init__(self) -> None:
        if not self.install_id:
            raise ValueError("install_id is required")
        if not 0.0 <= float(self.trust_score) <= 1.0:
            raise ValueError("trust_score must be between 0 and 1")


@dataclass(frozen=True)
class CommunityAbuseEvent:
    install_id: str
    upload_id: str
    payload_hash: str
    reason: str
    detail: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.install_id:
            raise ValueError("install_id is required")
        if not self.upload_id:
            raise ValueError("upload_id is required")
        if len(self.payload_hash) != 64:
            raise ValueError("payload_hash must be a sha256 hex digest")
        if not self.reason:
            raise ValueError("reason is required")


@dataclass(frozen=True)
class CommunityRejectionSummary:
    install_id: str
    upload_id: str
    event_type: str
    validation_errors: list[str]
    rejected_at: str | None = None

    def __post_init__(self) -> None:
        if not self.install_id:
            raise ValueError("install_id is required")
        if not self.upload_id:
            raise ValueError("upload_id is required")
        if not self.event_type:
            raise ValueError("event_type is required")
        for category in self.validation_errors:
            if category not in SAFE_COMMUNITY_REJECTION_CATEGORIES:
                raise ValueError("community rejection summaries must use safe categories")


@dataclass(frozen=True)
class AdminActionLogEntry:
    action_type: str
    requested_at: int
    requested_by: str
    dry_run: bool
    status: str
    rows_seen: int
    rows_changed: int
    warnings_count: int
    error_summary: str | None = None

    def __post_init__(self) -> None:
        if not self.action_type:
            raise ValueError("action_type is required")
        if self.requested_at <= 0:
            raise ValueError("requested_at is required")
        if not self.requested_by:
            raise ValueError("requested_by is required")
        if self.status not in {"completed", "already_running", "failed"}:
            raise ValueError("unsupported admin action status")
        if self.rows_seen < 0:
            raise ValueError("rows_seen cannot be negative")
        if self.rows_changed < 0:
            raise ValueError("rows_changed cannot be negative")
        if self.warnings_count < 0:
            raise ValueError("warnings_count cannot be negative")


def community_rejection_category(error: object) -> str:
    text = str(error).strip().lower()
    if text in SAFE_COMMUNITY_REJECTION_CATEGORIES:
        return text
    if "signature" in text or "hmac" in text:
        return "invalid_signature"
    if "rate" in text and "limit" in text:
        return "rate_limited"
    if "payload" in text and ("too large" in text or "size" in text):
        return "payload_too_large"
    if "duplicate" in text and "shot" in text:
        return "duplicate_shot_id"
    if "flow" in text and ("range" in text or "impossible" in text):
        return "impossible_flow"
    return "invalid_schema"


def community_rejection_categories(errors: list[object]) -> list[str]:
    categories: list[str] = []
    for error in errors:
        category = community_rejection_category(error)
        if category not in categories:
            categories.append(category)
    return categories or ["invalid_schema"]
