from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from espresso_rl.domain.models import (
    FIXED_CADENCE_SAMPLE_INTERVAL_MS,
    PROFILE_DTYPE,
    FixedCadenceShotSequence,
)
from espresso_rl.domain.profile import (
    FLOW_RANGE,
    PUMP_TARGET_MODE_FLOW,
    PUMP_TARGET_MODE_PRESSURE,
)

WORLD_MODEL_STEP_INPUT_DIM = 14
WORLD_MODEL_TARGET_DIM = 4
WORLD_MODEL_DOSE_MIN_G = 4.0
WORLD_MODEL_DOSE_MAX_G = 40.0
WORLD_MODEL_YIELD_MIN_G = 1.0
WORLD_MODEL_YIELD_MAX_G = 250.0
WORLD_MODEL_WATER_PUMPED_MAX_ML = 500.0
WORLD_MODEL_SCALE_MIN_ACTIVE_WEIGHT_G = 0.5
WORLD_MODEL_WATER_MONOTONIC_TOL_ML = 0.1
WORLD_MODEL_PUCK_LOG_G0_DEFAULT = -0.25
WORLD_MODEL_PUCK_LOG_G0_RANGE = (-2.2, 2.6)
WORLD_MODEL_PUMP_TO_BEV_LOG_OFFSET = 0.11


class WeightSource(str, Enum):
    """Provenance of beverage weight/flow observations for hydraulic modeling."""

    SCALE = "scale"
    ESTIMATED = "estimated"
    TERMINAL_ONLY = "terminal_only"
    NONE = "none"


class DoseSource(str, Enum):
    """Provenance of coffee dose metadata."""

    STRUCTURED = "structured"
    INFERRED = "inferred"
    UNKNOWN = "unknown"


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


@dataclass(frozen=True)
class HydraulicTrainingEpisode:
    """Canonical, taste-agnostic episode for masked hydraulic world-model training.

    Enforces strict zero-trust observability invariants:
    - `scale_observed_mask[t] == 0` requires `sequence.weight_g[t] == 0.0` and
      `sequence.beverage_flow_g_s[t] == 0.0` so unobserved ticks can never leak
      firmware estimates or stale values as scale ground truth.
    - Firmware flow estimates (e.g. GaggiMate `pf`) stay strictly separate in
      `estimated_beverage_flow_g_s` for baseline comparison only.
    - Taste ratings and preference labels are intentionally absent.
    """

    episode_id: str
    source_adapter: str
    sequence: FixedCadenceShotSequence
    water_pumped_ml: np.ndarray
    scale_observed_mask: np.ndarray
    weight_source: WeightSource
    estimated_beverage_flow_g_s: np.ndarray | None = None
    dose_in_g: float | None = None
    dose_observed: bool = False
    dose_source: DoseSource = DoseSource.UNKNOWN
    terminal_yield_g: float | None = None
    terminal_yield_observed: bool = False
    shot_end_state: str = "finished"
    relative_grind_steps: float | None = None
    grind_observed: bool = False
    trust_weight: float = 0.25
    context_group_key: str = ""

    def __post_init__(self) -> None:
        if not self.episode_id or not self.episode_id.strip():
            raise ValueError("episode_id must be non-empty")
        if not self.source_adapter or not self.source_adapter.strip():
            raise ValueError("source_adapter must be non-empty")
        if self.sequence.sample_interval_ms != FIXED_CADENCE_SAMPLE_INTERVAL_MS:
            raise ValueError(
                f"HydraulicTrainingEpisode requires {FIXED_CADENCE_SAMPLE_INTERVAL_MS} ms cadence"
            )

        weight_source = WeightSource(self.weight_source)
        dose_source = DoseSource(self.dose_source)
        object.__setattr__(self, "weight_source", weight_source)
        object.__setattr__(self, "dose_source", dose_source)

        trust = _require_finite(self.trust_weight, "trust_weight")
        if not (0.0 < trust <= 1.0):
            raise ValueError("trust_weight must be in (0.0, 1.0]")
        object.__setattr__(self, "trust_weight", trust)

        steps = self.sequence.step_count

        wp = np.asarray(self.water_pumped_ml, dtype=PROFILE_DTYPE)
        if wp.ndim != 1 or len(wp) != steps or not np.all(np.isfinite(wp)):
            raise ValueError("water_pumped_ml must be a finite 1D array matching sequence length")
        if np.any(wp < 0.0) or np.any(wp > WORLD_MODEL_WATER_PUMPED_MAX_ML):
            raise ValueError("water_pumped_ml out of physical range")
        if len(wp) >= 2 and np.any(np.diff(wp) < -WORLD_MODEL_WATER_MONOTONIC_TOL_ML):
            raise ValueError("water_pumped_ml must be monotonically non-decreasing")
        object.__setattr__(self, "water_pumped_ml", wp)

        raw_mask = np.asarray(self.scale_observed_mask)
        if raw_mask.ndim != 1 or len(raw_mask) != steps or not np.all((raw_mask == 0) | (raw_mask == 1)):
            raise ValueError("scale_observed_mask must be a 0/1 1D array matching sequence length")
        mask = raw_mask.astype(np.uint8, copy=False)
        object.__setattr__(self, "scale_observed_mask", mask)

        unobserved = mask == 0
        if np.any(unobserved):
            if np.any(np.abs(self.sequence.weight_g[unobserved]) > 1e-6):
                raise ValueError(
                    "unobserved scale ticks must zero sequence.weight_g to prevent data leakage"
                )
            if np.any(np.abs(self.sequence.beverage_flow_g_s[unobserved]) > 1e-6):
                raise ValueError(
                    "unobserved scale ticks must zero sequence.beverage_flow_g_s to prevent data leakage"
                )

        if weight_source == WeightSource.SCALE:
            if not np.any(mask == 1):
                raise ValueError("weight_source=scale requires at least one observed scale tick")
            max_obs_weight = float(np.max(self.sequence.weight_g[mask == 1]))
            if max_obs_weight < WORLD_MODEL_SCALE_MIN_ACTIVE_WEIGHT_G:
                raise ValueError("weight_source=scale requires observed cup weight progression")
        else:
            if np.any(mask == 1):
                raise ValueError("non-scale weight_source must have all-zero scale_observed_mask")

        if self.estimated_beverage_flow_g_s is not None:
            est = np.asarray(self.estimated_beverage_flow_g_s, dtype=PROFILE_DTYPE)
            if est.ndim != 1 or len(est) != steps or not np.all(np.isfinite(est)):
                raise ValueError(
                    "estimated_beverage_flow_g_s must be finite and match sequence length"
                )
            if np.any(est < FLOW_RANGE[0]) or np.any(est > FLOW_RANGE[1]):
                raise ValueError("estimated_beverage_flow_g_s out of range")
            object.__setattr__(self, "estimated_beverage_flow_g_s", est)

        if self.dose_observed:
            if self.dose_in_g is None:
                raise ValueError("dose_observed=True requires dose_in_g")
            dose = _require_finite(self.dose_in_g, "dose_in_g")
            if not (WORLD_MODEL_DOSE_MIN_G <= dose <= WORLD_MODEL_DOSE_MAX_G):
                raise ValueError("dose_in_g out of espresso physical bounds")
            object.__setattr__(self, "dose_in_g", dose)
        else:
            if self.dose_in_g is not None:
                dose = _require_finite(self.dose_in_g, "dose_in_g")
                if not (WORLD_MODEL_DOSE_MIN_G <= dose <= WORLD_MODEL_DOSE_MAX_G):
                    raise ValueError("dose_in_g out of espresso physical bounds")
                object.__setattr__(self, "dose_in_g", dose)

        if self.terminal_yield_observed:
            if self.terminal_yield_g is None:
                raise ValueError("terminal_yield_observed=True requires terminal_yield_g")
            ty = _require_finite(self.terminal_yield_g, "terminal_yield_g")
            if not (WORLD_MODEL_YIELD_MIN_G <= ty <= WORLD_MODEL_YIELD_MAX_G):
                raise ValueError("terminal_yield_g out of physical bounds")
            object.__setattr__(self, "terminal_yield_g", ty)
        elif self.terminal_yield_g is not None:
            ty = _require_finite(self.terminal_yield_g, "terminal_yield_g")
            if not (WORLD_MODEL_YIELD_MIN_G <= ty <= WORLD_MODEL_YIELD_MAX_G):
                raise ValueError("terminal_yield_g out of physical bounds")
            object.__setattr__(self, "terminal_yield_g", ty)

        if self.grind_observed:
            if self.relative_grind_steps is None:
                raise ValueError("grind_observed=True requires relative_grind_steps")
            object.__setattr__(
                self,
                "relative_grind_steps",
                _require_finite(self.relative_grind_steps, "relative_grind_steps"),
            )
        elif self.relative_grind_steps is not None:
            object.__setattr__(
                self,
                "relative_grind_steps",
                _require_finite(self.relative_grind_steps, "relative_grind_steps"),
            )

    @property
    def step_count(self) -> int:
        return self.sequence.step_count

    @property
    def has_scale_telemetry(self) -> bool:
        return self.weight_source == WeightSource.SCALE and bool(np.any(self.scale_observed_mask == 1))

    @property
    def dt_s(self) -> float:
        return self.sequence.sample_interval_ms / 1000.0

    @property
    def effective_group_key(self) -> str:
        return self.context_group_key.strip() or self.episode_id


@dataclass(frozen=True)
class EpisodeTensors:
    """Canonical float32 arrays for one episode's step transitions (t -> t+1).

    Shapes:
      inputs: (T - 1, WORLD_MODEL_STEP_INPUT_DIM)
      targets: (T - 1, WORLD_MODEL_TARGET_DIM) = [pressure_bar, pump_flow_ml_s, beverage_flow_g_s, weight_g]
      scale_target_mask: (T - 1,) float32 in {0.0, 1.0}
      step_mask: (T - 1,) float32 all ones for valid steps
    """

    inputs: np.ndarray
    targets: np.ndarray
    scale_target_mask: np.ndarray
    dt_s: float
    trust_weight: float
    terminal_yield_g: float | None
    terminal_yield_observed: bool
    has_scale_telemetry: bool
    puck_log_g0: float = WORLD_MODEL_PUCK_LOG_G0_DEFAULT
    puck_g0_observed: bool = False


def estimate_episode_puck_log_conductance(
    episode: HydraulicTrainingEpisode,
) -> tuple[float, bool]:
    """Deterministically estimate static puck log-conductance `log(G_0)` under Darcy-Forchheimer drive.

    Uses `phi(P) = P / sqrt(P + 1.0)` so `G = Q / phi(P)`:
    1. Primary (scale telemetry): active valve-open scale ticks with `P >= 0.20 bar`,
       `Q_bev >= 0.15 g/s`, and `W >= 1.0 g`.
    2. Fallback (no-scale or insufficient scale ticks): saturated valve-open pump ticks with
       `water_pumped >= 20 ml`, `P >= 0.30 bar`, and `Q_pump >= 0.15 ml/s`, adjusted by the
       empirical `log(G_pump) - log(G_bev)` retention offset (`-0.11`).
    3. Default when unobserved (e.g. cold synthetic start): `(WORLD_MODEL_PUCK_LOG_G0_DEFAULT, False)`.
    """
    seq = episode.sequence
    p = np.asarray(seq.pressure_bar, dtype=np.float64)
    qb = np.asarray(seq.beverage_flow_g_s, dtype=np.float64)
    qp = np.asarray(seq.pump_flow_ml_s, dtype=np.float64)
    w = np.asarray(seq.weight_g, dtype=np.float64)
    wp = np.asarray(episode.water_pumped_ml, dtype=np.float64)
    valve = np.asarray(seq.valve_open, dtype=np.uint8) == 1
    sm = np.asarray(episode.scale_observed_mask, dtype=np.uint8) == 1

    phi = p / np.sqrt(np.maximum(p, 0.0) + 1.0)
    lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE

    if episode.has_scale_telemetry:
        m_scale = valve & sm & (p >= 0.20) & (qb >= 0.15) & (w >= 1.0) & (phi > 1e-6)
        if int(np.sum(m_scale)) >= 2:
            g_med = float(np.median(qb[m_scale] / phi[m_scale]))
            if math.isfinite(g_med) and g_med > 1e-6:
                return float(np.clip(math.log(g_med), lo_g, hi_g)), True

    m_pump = valve & (wp >= 20.0) & (p >= 0.30) & (qp >= 0.15) & (phi > 1e-6)
    if int(np.sum(m_pump)) >= 2:
        g_med = float(np.median(qp[m_pump] / phi[m_pump]))
        if math.isfinite(g_med) and g_med > 1e-6:
            log_g = math.log(g_med) - WORLD_MODEL_PUMP_TO_BEV_LOG_OFFSET
            return float(np.clip(log_g, lo_g, hi_g)), True

    return float(WORLD_MODEL_PUCK_LOG_G0_DEFAULT), False


def build_episode_tensors(
    episode: HydraulicTrainingEpisode,
    *,
    mask_scale_inputs: bool = False,
) -> EpisodeTensors:
    """Build normalized transition inputs & targets for a single episode.

    When `mask_scale_inputs=True`, scale observations are hidden on the input side
    (`weight_observed = 0`, input weight & beverage flow = 0) while preserving
    `scale_target_mask` on the target side. This drives predictive-weight /
    virtual-scale training and evaluation.
    """
    seq = episode.sequence
    t_steps = seq.step_count - 1

    scale_in_mask = (
        np.zeros(t_steps, dtype=PROFILE_DTYPE)
        if mask_scale_inputs
        else episode.scale_observed_mask[:-1].astype(PROFILE_DTYPE)
    )
    scale_target_mask = episode.scale_observed_mask[1:].astype(PROFILE_DTYPE)

    pressure_in = seq.pressure_bar[:-1] / np.float32(10.0)
    pressure_target_next = seq.pressure_target_bar[1:] / np.float32(10.0)
    pump_flow_in = seq.pump_flow_ml_s[:-1] / np.float32(6.0)
    pump_flow_target_next = seq.pump_flow_target_ml_s[1:] / np.float32(6.0)
    water_pumped_in = episode.water_pumped_ml[:-1] / np.float32(60.0)
    temp_in = (seq.temperature_c[:-1] - np.float32(90.0)) / np.float32(10.0)
    valve_next = seq.valve_open[1:].astype(PROFILE_DTYPE)
    mode_pressure_next = (seq.pump_target_mode[1:] == PUMP_TARGET_MODE_PRESSURE).astype(PROFILE_DTYPE)
    mode_flow_next = (seq.pump_target_mode[1:] == PUMP_TARGET_MODE_FLOW).astype(PROFILE_DTYPE)

    weight_in = (seq.weight_g[:-1] / np.float32(50.0)) * scale_in_mask
    bev_flow_in = (seq.beverage_flow_g_s[:-1] / np.float32(4.0)) * scale_in_mask

    dose_obs_val = np.float32(1.0 if episode.dose_observed and episode.dose_in_g is not None else 0.0)
    dose_norm_val = (
        np.float32((episode.dose_in_g - 18.0) / 4.0) * dose_obs_val
        if episode.dose_in_g is not None
        else np.float32(0.0)
    )
    dose_obs_col = np.full(t_steps, dose_obs_val, dtype=PROFILE_DTYPE)
    dose_norm_col = np.full(t_steps, dose_norm_val, dtype=PROFILE_DTYPE)

    inputs = np.stack(
        [
            pressure_in,
            pressure_target_next,
            pump_flow_in,
            pump_flow_target_next,
            water_pumped_in,
            temp_in,
            valve_next,
            mode_pressure_next,
            mode_flow_next,
            scale_in_mask,
            weight_in,
            bev_flow_in,
            dose_obs_col,
            dose_norm_col,
        ],
        axis=-1,
    ).astype(PROFILE_DTYPE)

    targets = np.stack(
        [
            seq.pressure_bar[1:],
            seq.pump_flow_ml_s[1:],
            seq.beverage_flow_g_s[1:],
            seq.weight_g[1:],
        ],
        axis=-1,
    ).astype(PROFILE_DTYPE)

    puck_log_g0, puck_g0_observed = estimate_episode_puck_log_conductance(episode)

    return EpisodeTensors(
        inputs=inputs,
        targets=targets,
        scale_target_mask=scale_target_mask,
        dt_s=episode.dt_s,
        trust_weight=episode.trust_weight,
        terminal_yield_g=episode.terminal_yield_g,
        terminal_yield_observed=episode.terminal_yield_observed,
        has_scale_telemetry=episode.has_scale_telemetry,
        puck_log_g0=puck_log_g0,
        puck_g0_observed=puck_g0_observed,
    )


@dataclass(frozen=True)
class HydraulicWorldModelEvalMetrics:
    """Evaluation report covering scale-fused, virtual-scale, autoregressive rollout, and uncertainty calibration."""

    episode_count: int
    scale_episode_count: int
    no_scale_episode_count: int
    pressure_rmse_bar: float
    pump_flow_rmse_ml_s: float
    scale_fused_flow_rmse_g_s: float | None
    scale_fused_weight_mae_g: float | None
    virtual_scale_flow_rmse_g_s: float | None
    virtual_scale_weight_mae_g: float | None
    virtual_scale_terminal_mae_g: float | None
    firmware_baseline_terminal_mae_g: float | None
    non_finite_count: int = 0
    ensemble_size: int = 1
    rollout_pressure_rmse_bar: float | None = None
    rollout_pump_flow_rmse_ml_s: float | None = None
    rollout_virtual_weight_mae_g: float | None = None
    rollout_virtual_terminal_mae_g: float | None = None
    pressure_epistemic_std_bar: float | None = None
    virtual_scale_epistemic_std_g: float | None = None
    pressure_interval_95_coverage: float | None = None
    pressure_ci95_half_width_bar: float | None = None
    virtual_scale_interval_95_coverage: float | None = None
    rollout_pressure_95_coverage: float | None = None
    rollout_pressure_ci95_half_width_bar: float | None = None
    epistemic_error_correlation: float | None = None
    counterfactual_pressure_drop_bar: float | None = None
    counterfactual_bev_flow_delta_g_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_count": self.episode_count,
            "scale_episode_count": self.scale_episode_count,
            "no_scale_episode_count": self.no_scale_episode_count,
            "pressure_rmse_bar": self.pressure_rmse_bar,
            "pump_flow_rmse_ml_s": self.pump_flow_rmse_ml_s,
            "scale_fused_flow_rmse_g_s": self.scale_fused_flow_rmse_g_s,
            "scale_fused_weight_mae_g": self.scale_fused_weight_mae_g,
            "virtual_scale_flow_rmse_g_s": self.virtual_scale_flow_rmse_g_s,
            "virtual_scale_weight_mae_g": self.virtual_scale_weight_mae_g,
            "virtual_scale_terminal_mae_g": self.virtual_scale_terminal_mae_g,
            "firmware_baseline_terminal_mae_g": self.firmware_baseline_terminal_mae_g,
            "non_finite_count": self.non_finite_count,
            "ensemble_size": self.ensemble_size,
            "rollout_pressure_rmse_bar": self.rollout_pressure_rmse_bar,
            "rollout_pump_flow_rmse_ml_s": self.rollout_pump_flow_rmse_ml_s,
            "rollout_virtual_weight_mae_g": self.rollout_virtual_weight_mae_g,
            "rollout_virtual_terminal_mae_g": self.rollout_virtual_terminal_mae_g,
            "pressure_epistemic_std_bar": self.pressure_epistemic_std_bar,
            "virtual_scale_epistemic_std_g": self.virtual_scale_epistemic_std_g,
            "pressure_interval_95_coverage": self.pressure_interval_95_coverage,
            "pressure_ci95_half_width_bar": self.pressure_ci95_half_width_bar,
            "virtual_scale_interval_95_coverage": self.virtual_scale_interval_95_coverage,
            "rollout_pressure_95_coverage": self.rollout_pressure_95_coverage,
            "rollout_pressure_ci95_half_width_bar": self.rollout_pressure_ci95_half_width_bar,
            "epistemic_error_correlation": self.epistemic_error_correlation,
            "counterfactual_pressure_drop_bar": self.counterfactual_pressure_drop_bar,
            "counterfactual_bev_flow_delta_g_s": self.counterfactual_bev_flow_delta_g_s,
        }
