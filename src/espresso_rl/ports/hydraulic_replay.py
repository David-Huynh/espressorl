from __future__ import annotations

from typing import Protocol, Sequence

from espresso_rl.domain.hydraulic_control import HydraulicReplayShot


class HydraulicReplayShotSource(Protocol):
    """Port supplying validated canonical local shots for offline hydraulic world-model training."""

    def list_replay_shots(self) -> Sequence[HydraulicReplayShot]:
        ...

