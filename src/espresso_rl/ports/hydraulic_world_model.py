from __future__ import annotations

from typing import Any, Protocol, Sequence

from espresso_rl.domain.hydraulic_world_model import (
    HydraulicTrainingEpisode,
    HydraulicWorldModelEvalMetrics,
)


class HydraulicEpisodeSource(Protocol):
    """Port supplying validated canonical hydraulic episodes for offline world-model training."""

    def list_episodes(self) -> Sequence[HydraulicTrainingEpisode]:
        ...


class HydraulicWorldModelStore(Protocol):
    """Port for persisting and loading trained hydraulic world-model checkpoints."""

    def save_checkpoint(
        self,
        checkpoint: dict[str, Any],
        metrics: HydraulicWorldModelEvalMetrics,
    ) -> None:
        ...

    def load_checkpoint(self) -> dict[str, Any] | None:
        ...
