from __future__ import annotations

from typing import Protocol

from espresso_rl.domain.hydraulic_control import ControlCommand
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


class LiveBrewCommandSink(Protocol):
    """Port receiving safety-validated 4 Hz live control commands (or shadow logs)."""

    def emit_command(
        self,
        shot_id: str,
        sequence: int,
        command: ControlCommand,
        *,
        shadow_only: bool,
    ) -> None:
        ...

    def notify_fallback(self, shot_id: str, reason: str) -> None:
        ...


class PreviewProfilePublisher(Protocol):
    """Port publishing updated predicted / deadman-fallback curves to a machine adapter."""

    def publish_preview(self, machine_id: str, preview: ImaginedBrewPreview) -> None:
        ...

