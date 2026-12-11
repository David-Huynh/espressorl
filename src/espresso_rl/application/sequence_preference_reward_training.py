"""Application use case orchestrating Sequence RbRL Preference Reward Ensemble training."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from espresso_rl.domain.preference_reward import PreferenceRewardEvalMetrics
from espresso_rl.domain.sequence_preference_reward import SequencePreferenceRewardEnsembleArtifact
from espresso_rl.optimizers.sequence_preference_reward_trainer import (
    SequencePreferenceRewardConfig,
    SequencePreferenceRewardTrainer,
)
from espresso_rl.ports.hydraulic_world_model import HydraulicEpisodeSource
from espresso_rl.ports.preference_reward import PreferenceRewardSource
from espresso_rl.ports.sequence_preference_reward import SequencePreferenceRewardStore


@dataclass(frozen=True)
class SequencePreferenceRewardTrainingReport:
    """Summary of an offline Sequence RbRL preference reward ensemble training run."""

    total_episodes_loaded: int
    total_rated_shots_loaded: int
    total_pairs_loaded: int
    ensemble: SequencePreferenceRewardEnsembleArtifact
    metrics: PreferenceRewardEvalMetrics
    artifact_saved: bool


class SequencePreferenceRewardTrainingService:
    """Application service coordinating hydraulic & preference ports to train `A3 (K_R=5)`."""

    def __init__(
        self,
        *,
        hydraulic_sources: Sequence[HydraulicEpisodeSource],
        preference_sources: Sequence[PreferenceRewardSource],
        store: SequencePreferenceRewardStore,
        config: SequencePreferenceRewardConfig | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        if not hydraulic_sources or not preference_sources:
            raise ValueError("hydraulic_sources and preference_sources must both be non-empty")
        self._hydraulic_sources = tuple(hydraulic_sources)
        self._preference_sources = tuple(preference_sources)
        self._store = store
        self._config = config or SequencePreferenceRewardConfig()
        self._progress_callback = progress_callback

    def run(self) -> SequencePreferenceRewardTrainingReport:
        episodes = [ep for src in self._hydraulic_sources for ep in src.list_episodes()]
        shots = [s for src in self._preference_sources for s in src.load_rated_shots()]
        pairs = [p for src in self._preference_sources for p in src.load_preference_pairs()]
        trainer = SequencePreferenceRewardTrainer(self._config)
        ensemble, metrics = trainer.train_and_evaluate(
            episodes=episodes,
            rated_shots=shots,
            preference_pairs=pairs,
            progress_callback=self._progress_callback,
        )
        self._store.save_ensemble(ensemble, metrics)
        return SequencePreferenceRewardTrainingReport(
            total_episodes_loaded=len(episodes),
            total_rated_shots_loaded=len(shots),
            total_pairs_loaded=len(pairs),
            ensemble=ensemble,
            metrics=metrics,
            artifact_saved=True,
        )
