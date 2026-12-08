from __future__ import annotations

import json
from pathlib import Path

from espresso_rl.domain.neubay_policy import (
    NeubayActorArtifact,
    NeubayPolicyEvalMetrics,
)
from espresso_rl.ports.neubay_policy import NeubayPolicyStore


class FileNeubayPolicyStore:
    """Adapter persisting pickle-free NEUBAY actor policy artifacts and anti-hack audit metrics."""

    def __init__(self, artifact_path: Path) -> None:
        self._artifact_path = Path(artifact_path)

    def save_artifact(
        self,
        artifact: NeubayActorArtifact,
        metrics: NeubayPolicyEvalMetrics,
    ) -> None:
        self._artifact_path.parent.mkdir(parents=True, exist_ok=True)
        self._artifact_path.write_text(
            json.dumps(artifact.to_dict(), indent=2),
            encoding="utf-8",
        )
        metrics_path = self._artifact_path.with_suffix(".metrics.json")
        metrics_path.write_text(
            json.dumps(metrics.to_dict(), indent=2),
            encoding="utf-8",
        )

    def load_artifact(self) -> NeubayActorArtifact | None:
        if not self._artifact_path.is_file():
            return None
        data = json.loads(self._artifact_path.read_text(encoding="utf-8"))
        return NeubayActorArtifact.from_dict(data)


def _check_protocol(store: FileNeubayPolicyStore) -> NeubayPolicyStore:
    return store
