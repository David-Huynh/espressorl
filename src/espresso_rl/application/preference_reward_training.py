from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from espresso_rl.domain.preference_reward import (
    BeanPreferencePair,
    PreferenceRewardArtifact,
    PreferenceRewardEvalMetrics,
    RatedPreferenceShot,
)
from espresso_rl.optimizers.preference_reward_trainer import (
    PreferenceRewardConfig,
    PreferenceRewardTrainer,
)
from espresso_rl.ports.preference_reward import (
    PreferenceRewardSource,
    PreferenceRewardStore,
)


@dataclass(frozen=True)
class PreferenceRewardTrainingReport:
    """Result summary for an offline H3 preference reward training run."""

    total_shots_loaded: int
    total_pairs_loaded: int
    artifact: PreferenceRewardArtifact
    metrics: PreferenceRewardEvalMetrics
    artifact_saved: bool


class PreferenceRewardTrainingService:
    """Application use case orchestrating rated shot ingestion, H3 CV/training, and artifact persistence."""

    def __init__(
        self,
        *,
        sources: Sequence[PreferenceRewardSource],
        store: PreferenceRewardStore | None = None,
        config: PreferenceRewardConfig | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        if not sources:
            raise ValueError("at least one PreferenceRewardSource is required")
        self._sources = list(sources)
        self._store = store
        self._config = config or PreferenceRewardConfig()
        self._progress_callback = progress_callback

    def run(self) -> PreferenceRewardTrainingReport:
        shots: list[RatedPreferenceShot] = []
        pairs: list[BeanPreferencePair] = []
        for src in self._sources:
            shots.extend(src.load_rated_shots())
            pairs.extend(src.load_preference_pairs())

        if not shots or not pairs:
            raise ValueError("no valid rated shots or preference pairs available from configured sources")

        trainer = PreferenceRewardTrainer(self._config)
        artifact, metrics = trainer.train_and_evaluate(
            shots,
            pairs,
            progress_callback=self._progress_callback,
        )

        saved = False
        if self._store is not None:
            self._store.save_artifact(artifact, metrics)
            saved = True

        return PreferenceRewardTrainingReport(
            total_shots_loaded=len({s.shot_id for s in shots if not s.excluded}),
            total_pairs_loaded=len({p.pair_id for p in pairs if p.label != 0}),
            artifact=artifact,
            metrics=metrics,
            artifact_saved=saved,
        )
