"""File-system JSON adapter for Sequence RbRL preference reward ensembles (outside core)."""
from __future__ import annotations

import json
from pathlib import Path

from espresso_rl.domain.preference_reward import PreferenceRewardEvalMetrics
from espresso_rl.domain.sequence_preference_reward import SequencePreferenceRewardEnsembleArtifact


class FileSequencePreferenceRewardStore:
    """Pickle-free JSON file adapter implementing `SequencePreferenceRewardStore`."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._metrics_path = self._path.with_suffix(".metrics.json")

    @property
    def path(self) -> Path:
        return self._path

    def save_ensemble(
        self,
        ensemble: SequencePreferenceRewardEnsembleArtifact,
        metrics: PreferenceRewardEvalMetrics,
    ) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(ensemble.to_dict(), indent=2), encoding="utf-8")
        self._metrics_path.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")

    def load_ensemble(self) -> SequencePreferenceRewardEnsembleArtifact | None:
        if not self._path.is_file():
            return None
        payload = json.loads(self._path.read_text(encoding="utf-8"))
        return SequencePreferenceRewardEnsembleArtifact.from_dict(payload)
