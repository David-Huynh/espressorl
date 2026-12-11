"""Port interface for persisting and loading Sequence RbRL preference reward ensembles."""
from __future__ import annotations

from typing import Protocol

from espresso_rl.domain.preference_reward import PreferenceRewardEvalMetrics
from espresso_rl.domain.sequence_preference_reward import SequencePreferenceRewardEnsembleArtifact


class SequencePreferenceRewardStore(Protocol):
    """Port for persisting and loading pickle-free Sequence RbRL preference reward ensembles."""

    def save_ensemble(
        self,
        ensemble: SequencePreferenceRewardEnsembleArtifact,
        metrics: PreferenceRewardEvalMetrics,
    ) -> None:
        ...

    def load_ensemble(self) -> SequencePreferenceRewardEnsembleArtifact | None:
        ...
