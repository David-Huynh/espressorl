from __future__ import annotations

from typing import Protocol

from espresso_rl.domain.trajectory_prior import (
    CommunityPreferencePair,
    CommunityTrajectoryShot,
    TrajectoryTastePriorArtifact,
)


class CommunityTrajectorySource(Protocol):
    """Port providing validated community shots and pairwise preference comparisons."""

    def load_validated_shots(self) -> list[CommunityTrajectoryShot]:
        ...

    def load_validated_comparisons(self) -> list[CommunityPreferencePair]:
        ...


class TrajectoryPriorStore(Protocol):
    """Port for persisting and reading exported ETP1 trajectory taste prior artifacts."""

    def save_artifact(self, artifact: TrajectoryTastePriorArtifact) -> None:
        ...

    def load_artifact(self) -> TrajectoryTastePriorArtifact | None:
        ...
