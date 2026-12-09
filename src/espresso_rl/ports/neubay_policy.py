from __future__ import annotations

from typing import Protocol

from espresso_rl.domain.neubay_policy import (
    ImaginedBrewPreview,
    NeubayActorArtifact,
    NeubayPolicyEvalMetrics,
)


class NeubayPolicyStore(Protocol):
    """Port for persisting and loading closed-loop NEUBAY actor policy artifacts."""

    def save_artifact(
        self,
        artifact: NeubayActorArtifact,
        metrics: NeubayPolicyEvalMetrics,
    ) -> None:
        ...

    def load_artifact(self) -> NeubayActorArtifact | None:
        ...


class PreviewProfilePublisher(Protocol):
    """Port publishing updated predicted / deadman-fallback curves to a machine adapter."""

    def publish_preview(self, machine_id: str, preview: ImaginedBrewPreview) -> None:
        ...

