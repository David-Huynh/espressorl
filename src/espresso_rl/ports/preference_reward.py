from __future__ import annotations

from typing import Protocol, Sequence

from espresso_rl.domain.preference_reward import (
    BeanPreferencePair,
    PreferenceRewardArtifact,
    PreferenceRewardEvalMetrics,
    RatedPreferenceShot,
)


class PreferenceRewardSource(Protocol):
    """Port supplying validated 22D rated shots and same-bean preference comparisons."""

    def load_rated_shots(self) -> Sequence[RatedPreferenceShot]:
        ...

    def load_preference_pairs(self) -> Sequence[BeanPreferencePair]:
        ...


class PreferenceRewardStore(Protocol):
    """Port for persisting and loading pickle-free H3 preference reward artifacts."""

    def save_artifact(
        self,
        artifact: PreferenceRewardArtifact,
        metrics: PreferenceRewardEvalMetrics,
    ) -> None:
        ...

    def load_artifact(self) -> PreferenceRewardArtifact | None:
        ...
