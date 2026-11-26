from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from espresso_rl.domain.hydraulic_control import HydraulicReplayShot


class HydraulicReplayShotSource(Protocol):
    """Port supplying validated canonical shots for offline hydraulic replay."""

    def list_replay_shots(self) -> Sequence[HydraulicReplayShot]:
        ...


class ResidualConductanceModel(Protocol):
    """Port for bounded-memory cross-shot GP residual models (Nyström / RFF)."""

    @property
    def name(self) -> str:
        ...

    @property
    def basis_size(self) -> int:
        ...

    @property
    def cholesky_fallback_count(self) -> int:
        ...

    def reset(self) -> None:
        ...

    def predict(self, z: np.ndarray) -> tuple[float, float]:
        """Predict residual log-conductance (mean, variance) in float32."""
        ...

    def predict_batch(self, z_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized float32 prediction returning (means, variances)."""
        ...

    def update_from_shot(self, z_rows: np.ndarray, y_values: np.ndarray, noise_var: float) -> None:
        """Fold one completed shot's residuals into the cross-shot posterior."""
        ...

    def refresh_from_history(
        self,
        z_rows: np.ndarray,
        y_values: np.ndarray,
        noise_var: float,
    ) -> None:
        """Between-shot refresh (e.g. Pivoted Cholesky anchor selection + L_MM^-1)."""
        ...
