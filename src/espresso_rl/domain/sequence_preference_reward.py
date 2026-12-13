"""Pure domain models & NumPy inference for the Extraction-Physics Per-Step Sequence RbRL Reward Model.

Zero PyTorch, zero adapters, zero machine-specific code (Hexagonal Architecture).
Operates strictly on canonical 2 Hz bin-averaged hydraulic trajectories (no pressure/flow targets):
  - Per-step 10D input: [P/10, Q_bev/4, ratio/3, dP/2, dQ/2, log_G/2, d_log_G/1.5, (T-90)/10, t/60, roast]
  - Length-invariant mass-weighted extraction integral: sum_t (m_t / sum(m)) * r_step(s_t)
  - Bounded terminal cup-balance MLP over [mass_pool(h), max_pool(h), term_8d]
  - Distance-gated local preference override on learned trajectory embeddings phi(tau)
  - K_R-member ensemble supporting conservative LCB scoring (`mean - beta * std`) and exact
    telescopic dense per-step rewards (`sum_t r_t == lcb_score`) for offline RL credit assignment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from espresso_rl.domain.hydraulic_world_model import HydraulicTrainingEpisode
from espresso_rl.domain.preference_reward import SYSTEM_INFO_EXTENDED_RECORDING

SEQ_REWARD_FORMAT = "espresso_rl_sequence_reward_rbrl_v1"
SEQ_REWARD_V2_FORMAT = "espresso_rl_sequence_reward_tcn_v2"
SEQ_REWARD_SUPPORTED_FORMATS: tuple[str, ...] = (SEQ_REWARD_FORMAT, SEQ_REWARD_V2_FORMAT)
SEQ_REWARD_ENSEMBLE_FORMAT = "espresso_rl_sequence_reward_ensemble_v1"

SEQ_REWARD_ENCODER_MLP = "mlp"
SEQ_REWARD_ENCODER_TCN = "tcn"
SEQ_REWARD_SUPPORTED_ENCODERS: tuple[str, ...] = (SEQ_REWARD_ENCODER_MLP, SEQ_REWARD_ENCODER_TCN)

SEQ_REWARD_DT_S = 0.5
SEQ_REWARD_MAX_LEN = 128
SEQ_REWARD_IN_DIM = 10
SEQ_REWARD_TERM_DIM = 8
SEQ_REWARD_V2_IN_DIM = 13
SEQ_REWARD_V2_TERM_DIM = 11
SEQ_REWARD_TCN_KERNEL_SIZE = 5
SEQ_REWARD_TCN_DILATION2 = 2
SEQ_REWARD_NUIS_DIM = 3
SEQ_REWARD_STEP_BOUND = 3.0
SEQ_REWARD_TERM_BOUND = 3.0

SEQ_REWARD_STEP_CHANNEL_NAMES: tuple[str, ...] = (
    "pressure_norm",
    "beverage_flow_norm",
    "cum_ratio_norm",
    "pressure_rate_norm",
    "flow_rate_norm",
    "log_conductance_norm",
    "delta_log_conductance_norm",
    "temperature_norm",
    "elapsed_time_norm",
    "roast_norm",
)

SEQ_REWARD_V2_STEP_CHANNEL_NAMES: tuple[str, ...] = SEQ_REWARD_STEP_CHANNEL_NAMES + (
    "pump_flow_norm",
    "pump_flow_rate_norm",
    "pump_minus_beverage_flow_norm",
)

SEQ_REWARD_TERM_CHANNEL_NAMES: tuple[str, ...] = (
    "log_ratio_over_2",
    "log_time_over_25",
    "peak_pressure_norm",
    "mean_pressure_norm",
    "pressure_decline_norm",
    "preinfusion_fraction",
    "ttfd_norm",
    "roast_norm",
)

SEQ_REWARD_V2_TERM_CHANNEL_NAMES: tuple[str, ...] = (
    "log_ratio_over_2",
    "log_time_over_25",
    "peak_pressure_norm",
    "mean_pressure_norm",
    "pressure_decline_norm",
    "soak_fraction",
    "ttfd_norm",
    "roast_norm",
    "mean_beverage_flow_norm",
    "beverage_flow_roughness_norm",
    "mean_pump_flow_norm",
)


def _require_finite(value: float, name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -60.0, 60.0)
    return xc / (1.0 + np.exp(-xc))


def _layer_norm_np(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _validate_matrix(raw: Any, rows: int, cols: int, name: str) -> tuple[tuple[float, ...], ...]:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (rows, cols) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite ({rows}, {cols}) matrix, got shape {arr.shape}")
    return tuple(tuple(float(v) for v in row) for row in arr)


def _validate_vector(raw: Any, length: int, name: str) -> tuple[float, ...]:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != (length,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite ({length},) vector, got shape {arr.shape}")
    return tuple(float(v) for v in arr)


@dataclass(frozen=True)
class SequenceShotObservation:
    """Validated canonical 2 Hz trajectory observation for Sequence RbRL reward scoring (v1 10D/8D or v2 13D/11D)."""

    seq: np.ndarray   # (T, 10) or (T, 13) float32
    mass: np.ndarray  # (T,) float32, strictly > 0
    term: np.ndarray  # (8,) or (11,) float32
    nuis: np.ndarray  # (3,) float32 (training-only permeability summary; ignored at inference)

    def __post_init__(self) -> None:
        seq_a = np.asarray(self.seq, dtype=np.float32)
        mass_a = np.asarray(self.mass, dtype=np.float32)
        term_a = np.asarray(self.term, dtype=np.float32)
        nuis_a = np.asarray(self.nuis, dtype=np.float32)
        if seq_a.ndim != 2 or term_a.ndim != 1:
            raise ValueError(f"invalid seq/term ndim: seq={seq_a.shape}, term={term_a.shape}")
        valid_pairs = (
            (SEQ_REWARD_IN_DIM, SEQ_REWARD_TERM_DIM),
            (SEQ_REWARD_V2_IN_DIM, SEQ_REWARD_V2_TERM_DIM),
        )
        if (seq_a.shape[1], term_a.shape[0]) not in valid_pairs:
            raise ValueError(
                f"(seq_dim, term_dim) must be in {valid_pairs}, got ({seq_a.shape[1]}, {term_a.shape[0]})"
            )
        if not (2 <= seq_a.shape[0] <= SEQ_REWARD_MAX_LEN):
            raise ValueError(f"seq length T must be in [2, {SEQ_REWARD_MAX_LEN}], got {seq_a.shape[0]}")
        if mass_a.shape != (seq_a.shape[0],):
            raise ValueError(f"mass must have shape ({seq_a.shape[0]},), got {mass_a.shape}")
        if nuis_a.shape != (SEQ_REWARD_NUIS_DIM,):
            raise ValueError(f"nuis must have shape ({SEQ_REWARD_NUIS_DIM},), got {nuis_a.shape}")
        if not (
            np.all(np.isfinite(seq_a))
            and np.all(np.isfinite(mass_a))
            and np.all(np.isfinite(term_a))
            and np.all(np.isfinite(nuis_a))
        ):
            raise ValueError("SequenceShotObservation arrays must contain only finite values")
        if bool(np.any(mass_a <= 0.0)):
            raise ValueError("mass weights must be strictly positive")
        object.__setattr__(self, "seq", np.ascontiguousarray(seq_a))
        object.__setattr__(self, "mass", np.ascontiguousarray(mass_a))
        object.__setattr__(self, "term", np.ascontiguousarray(term_a))
        object.__setattr__(self, "nuis", np.ascontiguousarray(nuis_a))

    @property
    def step_count(self) -> int:
        return int(self.seq.shape[0])

    @property
    def in_dim(self) -> int:
        return int(self.seq.shape[1])

    @property
    def term_dim(self) -> int:
        return int(self.term.shape[0])

    @property
    def feature_version(self) -> int:
        return 2 if self.in_dim == SEQ_REWARD_V2_IN_DIM else 1


@dataclass(frozen=True)
class SequenceHistoricalPreferenceObservation:
    """One past pairwise taste comparison `(winner > loser)` on the same bean session."""

    winner_obs: SequenceShotObservation
    loser_obs: SequenceShotObservation
    confidence: float = 1.0

    def __post_init__(self) -> None:
        c = _require_finite(self.confidence, "confidence")
        if not (0.0 < c <= 5.0):
            raise ValueError("confidence must be in (0.0, 5.0]")
        object.__setattr__(self, "confidence", c)


@dataclass(frozen=True)
class SequencePreferenceHistory:
    """Strictly-causal past preferences and prior shots for one `(user, bean_session)`."""

    comparisons: tuple[SequenceHistoricalPreferenceObservation, ...] = ()
    prior_shot_observations: tuple[SequenceShotObservation, ...] = ()

    @classmethod
    def empty(cls) -> "SequencePreferenceHistory":
        return cls(comparisons=(), prior_shot_observations=())


def build_sequence_reward_trajectory(
    *,
    pressure_bar: Sequence[float] | np.ndarray,
    beverage_flow_gs: Sequence[float] | np.ndarray,
    weight_g: Sequence[float] | np.ndarray,
    temperature_c: Sequence[float] | np.ndarray,
    valve_open: Sequence[bool | int] | np.ndarray,
    dose_g: float,
    roast_level_code: float = 0.0,
    dt_in_s: float = 0.25,
    ema_alpha: float = 1.0,
    pump_flow_ml_s: Sequence[float] | np.ndarray | None = None,
    feature_version: int = 1,
    pump_flow_scale: float = 1.0,
) -> SequenceShotObservation:
    """Build a canonical 2 Hz `SequenceShotObservation` from machine-agnostic telemetry.

    Zero-trust validation: rejects non-finite arrays, short shots, or out-of-range parameters.
    Never reads machine-specific command/target channels.
    - `feature_version=1`: 10D step channels + 8D terminal summary (legacy A3-MLP).
    - `feature_version=2`: 13D step channels (+Q_pump, dQ_pump, Q_pump-Q_bev) + 11D terminal summary
      (replaces `P < 3.0` preinf_frac with true `W < 0.5` soak_frac, adds mean_q_bev, q_bev_roughness, mean_q_pump).
    """
    fv = int(feature_version)
    if fv not in (1, 2):
        raise ValueError(f"feature_version must be 1 or 2, got {feature_version!r}")
    qp_gain = _require_finite(pump_flow_scale, "pump_flow_scale")
    if not (0.1 <= qp_gain <= 10.0):
        raise ValueError(f"pump_flow_scale must be in [0.1, 10.0], got {qp_gain}")

    p_raw = np.asarray(pressure_bar, dtype=np.float64)
    q_raw = np.asarray(beverage_flow_gs, dtype=np.float64)
    w_raw = np.asarray(weight_g, dtype=np.float64)
    t_raw = np.asarray(temperature_c, dtype=np.float64)
    v_raw = np.asarray(valve_open, dtype=np.bool_)

    n_in = len(p_raw)
    if n_in < 4:
        raise ValueError(f"trajectory must contain at least 4 samples, got {n_in}")
    if not (len(q_raw) == len(w_raw) == len(t_raw) == len(v_raw) == n_in):
        raise ValueError("trajectory arrays must have identical lengths")
    if not (np.all(np.isfinite(p_raw)) and np.all(np.isfinite(q_raw)) and np.all(np.isfinite(w_raw))):
        raise ValueError("pressure, flow, and weight arrays must be finite")
    qp_raw: np.ndarray | None = None
    if fv == 2:
        if pump_flow_ml_s is None:
            raise ValueError("pump_flow_ml_s is required when feature_version == 2")
        qp_raw = np.asarray(pump_flow_ml_s, dtype=np.float64)
        if len(qp_raw) != n_in or not np.all(np.isfinite(qp_raw)):
            raise ValueError("pump_flow_ml_s must be finite and match trajectory length")
    dose = _require_finite(dose_g, "dose_g")
    if not (4.0 <= dose <= 40.0):
        raise ValueError(f"dose_g must be in [4.0, 40.0], got {dose}")
    dt_f = _require_finite(dt_in_s, "dt_in_s")
    if not (0.05 <= dt_f <= 1.0):
        raise ValueError(f"dt_in_s must be in [0.05, 1.0], got {dt_f}")
    alpha = _require_finite(ema_alpha, "ema_alpha")
    if not (0.05 <= alpha <= 1.0):
        raise ValueError(f"ema_alpha must be in [0.05, 1.0], got {alpha}")
    rc = _require_finite(roast_level_code, "roast_level_code")
    roast_norm = ((rc - 3.0) / 2.0) if (1.0 <= rc <= 5.0) else (float(np.clip(rc, -1.0, 1.0)) if abs(rc) <= 1.0 else 0.0)

    # Trim trailing closed-valve ticks after last open valve.
    if int(v_raw.sum()) >= 4:
        end_in = int(np.flatnonzero(v_raw)[-1]) + 1
    else:
        end_in = n_in
    bin_size = max(1, int(round(SEQ_REWARD_DT_S / dt_f)))
    max_in = SEQ_REWARD_MAX_LEN * bin_size
    end_in = max(bin_size * 2, min(end_in, max_in))
    end_in = min(end_in, n_in)

    p = np.clip(p_raw[:end_in], 0.0, 15.0).astype(np.float32)
    q = np.clip(q_raw[:end_in], 0.0, 12.0).astype(np.float32)
    w = np.maximum.accumulate(np.clip(w_raw[:end_in], 0.0, 300.0)).astype(np.float32)
    temp_slice = t_raw[:end_in]
    temp = np.where(np.isfinite(temp_slice) & (temp_slice >= 60.0) & (temp_slice <= 110.0), temp_slice, 93.0).astype(np.float32)
    qp = np.clip(qp_raw[:end_in] * qp_gain, 0.0, 10.0).astype(np.float32) if qp_raw is not None else None

    if alpha < 0.999:
        ps = np.empty_like(p)
        qs = np.empty_like(q)
        ps[0], qs[0] = p[0], q[0]
        oma = 1.0 - alpha
        for i in range(1, len(p)):
            ps[i] = alpha * p[i] + oma * ps[i - 1]
            qs[i] = alpha * q[i] + oma * qs[i - 1]
        p, q = ps, qs
        if qp is not None:
            qps = np.empty_like(qp)
            qps[0] = qp[0]
            for i in range(1, len(qp)):
                qps[i] = alpha * qp[i] + oma * qps[i - 1]
            qp = qps

    n2 = len(p) // bin_size
    if n2 < 2:
        n2 = 2
        p2 = np.resize(p, n2).astype(np.float32)
        q2 = np.resize(q, n2).astype(np.float32)
        w2 = np.resize(w, n2).astype(np.float32)
        temp2 = np.resize(temp, n2).astype(np.float32)
        qp2 = np.resize(qp, n2).astype(np.float32) if qp is not None else None
    else:
        m = n2 * bin_size
        p2 = p[:m].reshape(n2, bin_size).mean(axis=1)
        q2 = q[:m].reshape(n2, bin_size).mean(axis=1)
        w2 = w[:m].reshape(n2, bin_size)[:, -1]
        temp2 = temp[:m].reshape(n2, bin_size).mean(axis=1)
        qp2 = qp[:m].reshape(n2, bin_size).mean(axis=1) if qp is not None else None

    n2 = min(n2, SEQ_REWARD_MAX_LEN)
    p2, q2, w2, temp2 = p2[:n2], q2[:n2], w2[:n2], temp2[:n2]
    if qp2 is not None:
        qp2 = qp2[:n2]

    ratio_t = np.clip(w2 / dose, 0.0, 12.0)
    dp = np.zeros(n2, dtype=np.float32)
    dq = np.zeros(n2, dtype=np.float32)
    dp[1:] = np.clip((p2[1:] - p2[:-1]) / SEQ_REWARD_DT_S, -6.0, 6.0)
    dq[1:] = np.clip((q2[1:] - q2[:-1]) / SEQ_REWARD_DT_S, -6.0, 6.0)

    g_inst = np.clip(q2 / np.sqrt(np.maximum(p2, 0.25)), 0.05, 4.0)
    log_g = np.log(g_inst).astype(np.float32)

    flowing = (w2 >= 1.0) & (p2 >= 0.3) & (q2 >= 0.15)
    if int(flowing.sum()) >= 3:
        fl_idx = np.flatnonzero(flowing)
        early_slice = fl_idx[: max(2, min(6, len(fl_idx) // 3))]
        log_g_base = float(np.median(log_g[early_slice]))
        log_g_med = float(np.median(log_g[fl_idx]))
        log_g_pk = float(np.percentile(log_g[fl_idx], 95))
    else:
        log_g_base = -0.3
        log_g_med = -0.3
        log_g_pk = -0.3
    d_log_g = np.where(flowing, np.clip(log_g - log_g_base, -2.5, 2.5), 0.0).astype(np.float32)

    elapsed = (np.arange(n2, dtype=np.float32) + 1.0) * SEQ_REWARD_DT_S
    dw = np.empty(n2, dtype=np.float32)
    dw[0] = max(0.0, float(w2[0]))
    dw[1:] = np.maximum(0.0, w2[1:] - w2[:-1])
    mass_w = (dw + 0.02 * SEQ_REWARD_DT_S).astype(np.float32)

    in_dim = SEQ_REWARD_V2_IN_DIM if fv == 2 else SEQ_REWARD_IN_DIM
    seq = np.zeros((n2, in_dim), dtype=np.float32)
    seq[:, 0] = p2 / 10.0
    seq[:, 1] = q2 / 4.0
    seq[:, 2] = ratio_t / 3.0
    seq[:, 3] = dp / 2.0
    seq[:, 4] = dq / 2.0
    seq[:, 5] = log_g / 2.0
    seq[:, 6] = d_log_g / 1.5
    seq[:, 7] = (temp2 - 90.0) / 10.0
    seq[:, 8] = elapsed / 60.0
    seq[:, 9] = float(roast_norm)
    if fv == 2:
        assert qp2 is not None
        dqp = np.zeros(n2, dtype=np.float32)
        dqp[1:] = np.clip((qp2[1:] - qp2[:-1]) / SEQ_REWARD_DT_S, -6.0, 6.0)
        qdiff = np.clip(qp2 - q2, -2.0, 10.0)
        seq[:, 10] = qp2 / 6.0
        seq[:, 11] = dqp / 3.0
        seq[:, 12] = qdiff / 4.0

    final_w = float(max(w2[-1], 0.5))
    final_ratio = float(np.clip(final_w / dose, 0.3, 8.0))
    total_time = float(np.clip(elapsed[-1], 2.0, 120.0))
    active_p = p2[(p2 >= 1.0) & ((w2 >= 0.5) | (q2 >= 0.15))]
    if len(active_p) < 2:
        active_p = p2
    peak_p = float(np.max(active_p))
    mean_p = float(np.mean(active_p))
    tail_n = max(1, len(active_p) // 4)
    tail_p = float(np.mean(active_p[-tail_n:]))
    p_decline = float(np.clip(peak_p - tail_p, -3.0, 12.0))
    preinf_frac = float(np.mean(p2 < 3.0))
    drip_idx = np.flatnonzero(w2 >= 0.5)
    ttfd = float(elapsed[int(drip_idx[0])]) if len(drip_idx) > 0 else min(total_time, 15.0)

    if fv == 2:
        assert qp2 is not None
        soak_frac = float(np.mean(w2 < 0.5))
        fl_mask = (w2 >= 0.5) | (q2 >= 0.15)
        q_fl = q2[fl_mask] if int(fl_mask.sum()) >= 2 else q2
        mean_qb = float(np.clip(np.mean(q_fl), 0.0, 10.0))
        rough_qb = float(np.clip(np.mean(np.abs(np.diff(q_fl))), 0.0, 4.0)) if len(q_fl) >= 2 else 0.0
        mean_qp = float(np.clip(np.mean(qp2), 0.0, 10.0))
        term = np.asarray(
            [
                math.log(final_ratio / 2.0),
                math.log(total_time / 25.0),
                peak_p / 10.0,
                mean_p / 10.0,
                p_decline / 5.0,
                soak_frac,
                min(ttfd, 30.0) / 20.0,
                float(roast_norm),
                mean_qb / 4.0,
                rough_qb / 2.0,
                mean_qp / 6.0,
            ],
            dtype=np.float32,
        )
    else:
        term = np.asarray(
            [
                math.log(final_ratio / 2.0),
                math.log(total_time / 25.0),
                peak_p / 10.0,
                mean_p / 10.0,
                p_decline / 5.0,
                preinf_frac,
                min(ttfd, 30.0) / 20.0,
                float(roast_norm),
            ],
            dtype=np.float32,
        )
    nuis = np.asarray([(dose - 18.0) / 4.0, log_g_med / 2.0, log_g_pk / 2.0], dtype=np.float32)
    return SequenceShotObservation(seq=seq, mass=mass_w, term=term, nuis=nuis)


def extract_sequence_reward_observation(
    *,
    elapsed_s: Sequence[float] | np.ndarray,
    pressure_bar: Sequence[float] | np.ndarray,
    beverage_flow_gs: Sequence[float] | np.ndarray,
    weight_g: Sequence[float] | np.ndarray,
    dose_g: float,
    temperature_c: Sequence[float] | np.ndarray | None = None,
    valve_open: Sequence[bool | int] | np.ndarray | None = None,
    system_info: Sequence[int] | np.ndarray | None = None,
    roast_level_code: float = 0.0,
    pump_flow_ml_s: Sequence[float] | np.ndarray | None = None,
    feature_version: int = 1,
) -> SequenceShotObservation:
    """Build a canonical 2 Hz `SequenceShotObservation` from raw telemetry with zero-trust filtering.

    Matches C++17 `EspressoRL::extractSequenceTrajectory` identically:
    1. Drops `SYSTEM_INFO_EXTENDED_RECORDING` ticks, non-finite samples, and post-cup-removal weight drops.
    2. Trims trailing closed-valve ticks after the last open valve (when >= 4 open-valve ticks exist).
    3. Resamples onto uniform 4 Hz (`0.25 s`) knots via monotonic linear interpolation so jittered firmware
       sample intervals preserve exact wall-clock shot time and physical derivatives (`dP/dt`, `dQ/dt`).
    4. Runs `build_sequence_reward_trajectory(..., dt_in_s=0.25)`.
    """
    fv = int(feature_version)
    if fv not in (1, 2):
        raise ValueError(f"feature_version must be 1 or 2, got {feature_version!r}")
    dose = _require_finite(dose_g, "dose_g")
    if not (4.0 <= dose <= 40.0):
        raise ValueError(f"dose_g must be in [4.0, 40.0], got {dose}")
    _require_finite(roast_level_code, "roast_level_code")

    t_in = np.asarray(elapsed_s, dtype=np.float64)
    p_in = np.asarray(pressure_bar, dtype=np.float64)
    q_in = np.asarray(beverage_flow_gs, dtype=np.float64)
    w_in = np.asarray(weight_g, dtype=np.float64)
    n = len(t_in)
    if n < 4 or len(p_in) != n or len(q_in) != n or len(w_in) != n:
        raise ValueError("trajectory arrays must have equal length >= 4")
    qp_in: np.ndarray | None = None
    if fv == 2:
        if pump_flow_ml_s is None:
            raise ValueError("pump_flow_ml_s is required when feature_version == 2")
        qp_in = np.asarray(pump_flow_ml_s, dtype=np.float64)
        if len(qp_in) != n:
            raise ValueError("pump_flow_ml_s must match trajectory length")

    temp_in = (
        np.asarray(temperature_c, dtype=np.float64)
        if temperature_c is not None and len(temperature_c) == n
        else np.full(n, 93.0, dtype=np.float64)
    )
    valve_in = (
        np.asarray(valve_open, dtype=bool)
        if valve_open is not None and len(valve_open) == n
        else np.ones(n, dtype=bool)
    )
    sys_in = (
        np.asarray(system_info, dtype=np.int64)
        if system_info is not None and len(system_info) == n
        else np.zeros(n, dtype=np.int64)
    )

    valid_idx: list[int] = []
    max_w = 0.0
    for i in range(n):
        if (int(sys_in[i]) & SYSTEM_INFO_EXTENDED_RECORDING) != 0:
            continue
        if not (math.isfinite(t_in[i]) and math.isfinite(p_in[i]) and math.isfinite(q_in[i]) and math.isfinite(w_in[i])):
            continue
        if qp_in is not None and not math.isfinite(qp_in[i]):
            continue
        if w_in[i] + 1.0 < max_w:
            continue
        if w_in[i] > max_w:
            max_w = float(w_in[i])
        valid_idx.append(i)

    if len(valid_idx) < 4:
        raise ValueError("insufficient valid trajectory samples after filtering")

    idx = np.asarray(valid_idx, dtype=np.int64)
    v_f = valve_in[idx]
    if int(np.sum(v_f)) >= 4:
        end_v = int(np.flatnonzero(v_f)[-1]) + 1
        idx = idx[: max(4, end_v)]

    t_v = np.clip(t_in[idx], 0.0, 300.0)
    p_v = np.clip(p_in[idx], 0.0, 15.0)
    q_v = np.clip(q_in[idx], 0.0, 12.0)
    w_v = np.clip(w_in[idx], 0.0, 300.0)
    qp_v = np.clip(qp_in[idx], 0.0, 10.0) if qp_in is not None else None
    temp_raw = temp_in[idx]
    temp_v = np.where(np.isfinite(temp_raw) & (temp_raw >= 60.0) & (temp_raw <= 110.0), temp_raw, 93.0)

    t_rel = np.maximum.accumulate(np.maximum(0.0, t_v - float(t_v[0])))
    t_end = float(t_rel[-1])
    if t_end >= 0.75:
        n_4hz = max(4, min(SEQ_REWARD_MAX_LEN * 2, int(round(t_end / 0.25)) + 1))
        grid = np.arange(n_4hz, dtype=np.float64) * 0.25
        p_u = np.interp(grid, t_rel, p_v)
        q_u = np.interp(grid, t_rel, q_v)
        w_u = np.interp(grid, t_rel, w_v)
        temp_u = np.interp(grid, t_rel, temp_v)
        qp_u = np.interp(grid, t_rel, qp_v) if qp_v is not None else None
        valve_u = np.ones(n_4hz, dtype=np.bool_)
    else:
        p_u, q_u, w_u, temp_u, qp_u = p_v, q_v, w_v, temp_v, qp_v
        valve_u = np.ones(len(p_v), dtype=np.bool_)

    return build_sequence_reward_trajectory(
        pressure_bar=p_u,
        beverage_flow_gs=q_u,
        weight_g=w_u,
        temperature_c=temp_u,
        valve_open=valve_u,
        dose_g=dose,
        roast_level_code=roast_level_code,
        dt_in_s=0.25,
        ema_alpha=1.0,
        pump_flow_ml_s=qp_u,
        feature_version=fv,
    )


def extract_shot_physical_summary_8d_from_sequence(obs: SequenceShotObservation) -> np.ndarray:
    """Extract 8 normalized physical control-axis summary scalars directly from a 2 Hz `SequenceShotObservation`.

    Matches the exact 8 axes used by `neubay_policy.extract_shot_physical_summary_8d`:
    `[brew_ratio, total_time_s, mean_flow_gs, peak_p, mean_p, p_decline, mean_g, preinfusion_frac]`.
    """
    term = obs.term
    seq = obs.seq
    final_ratio = float(2.0 * math.exp(float(term[0])))
    total_time = float(25.0 * math.exp(float(term[1])))
    peak_p = float(term[2]) * 10.0
    mean_p = float(term[3]) * 10.0
    p_decline = float(term[4]) * 5.0
    preinf_frac = float(term[5])

    q2 = seq[:, 1].astype(np.float64) * 4.0
    g2 = np.exp(np.clip(seq[:, 5].astype(np.float64) * 2.0, -4.0, 4.0))
    flowing = q2 >= 0.15
    if bool(np.any(flowing)):
        mean_flow = float(np.mean(q2[flowing]))
        mean_g = float(np.mean(g2[flowing]))
    else:
        mean_flow = float(np.mean(q2))
        mean_g = float(np.mean(g2))

    return np.asarray(
        [
            float(np.clip((final_ratio - 2.0) / 1.5, -2.5, 4.0)),
            float(np.clip((total_time - 30.0) / 15.0, -2.5, 4.0)),
            float(np.clip(mean_flow / 2.5, 0.0, 4.0)),
            float(np.clip(peak_p / 10.0, 0.0, 1.5)),
            float(np.clip(mean_p / 10.0, 0.0, 1.5)),
            float(np.clip(p_decline / 5.0, -2.0, 2.0)),
            float(np.clip(mean_g / 2.0, 0.0, 3.0)),
            float(np.clip(preinf_frac, 0.0, 1.0)),
        ],
        dtype=np.float32,
    )


def invert_sequence_preference_history(history: SequencePreferenceHistory) -> SequencePreferenceHistory:
    """Return a copy of `SequencePreferenceHistory` with every comparison's winner and loser swapped."""
    swapped = tuple(
        SequenceHistoricalPreferenceObservation(
            winner_obs=obs.loser_obs,
            loser_obs=obs.winner_obs,
            confidence=obs.confidence,
        )
        for obs in history.comparisons
    )
    return SequencePreferenceHistory(
        comparisons=swapped,
        prior_shot_observations=history.prior_shot_observations,
    )


def build_sequence_reward_trajectory_from_episode(
    episode: HydraulicTrainingEpisode,
    *,
    roast_level_code: float = 0.0,
    ema_alpha: float = 1.0,
    feature_version: int = 1,
    pump_flow_scale: float = 1.0,
) -> SequenceShotObservation:
    """Build a canonical 2 Hz `SequenceShotObservation` from a `HydraulicTrainingEpisode`."""
    seq = episode.sequence
    dose = float(episode.dose_in_g) if (episode.dose_in_g is not None and math.isfinite(episode.dose_in_g)) else 18.0
    return build_sequence_reward_trajectory(
        pressure_bar=seq.pressure_bar,
        beverage_flow_gs=seq.beverage_flow_g_s,
        weight_g=seq.weight_g,
        temperature_c=seq.temperature_c,
        valve_open=seq.valve_open,
        dose_g=dose,
        roast_level_code=roast_level_code,
        dt_in_s=float(episode.dt_s),
        ema_alpha=ema_alpha,
        pump_flow_ml_s=seq.pump_flow_ml_s if int(feature_version) == 2 else None,
        feature_version=int(feature_version),
        pump_flow_scale=pump_flow_scale,
    )


@dataclass(frozen=True)
class SequencePreferenceRewardArtifact:
    """One pickle-free Extraction-Physics Sequence RbRL Preference Reward member (`v1 MLP-10D` or `v2 Causal-TCN-13D`)."""

    # Step trunk:
    # - v1 (`mlp`): step_fc1 (H, 10), step_fc2 (H, H), step_skip_*=None
    # - v2 (`tcn`): step_skip (H, 13), step_fc1 (H, 5*13), step_fc2 (H, 5*H) with causal replicate pad + dilations (1, 2)
    step_fc1_weight: tuple[tuple[float, ...], ...]
    step_fc1_bias: tuple[float, ...]
    step_ln1_weight: tuple[float, ...]
    step_ln1_bias: tuple[float, ...]
    step_fc2_weight: tuple[tuple[float, ...], ...]
    step_fc2_bias: tuple[float, ...]
    step_ln2_weight: tuple[float, ...]
    step_ln2_bias: tuple[float, ...]
    step_rew_weight: tuple[float, ...]
    step_rew_bias: float

    # Terminal cup-balance MLP: (2H + term_dim -> H -> 1)
    term_fc1_weight: tuple[tuple[float, ...], ...]
    term_fc1_bias: tuple[float, ...]
    term_ln_weight: tuple[float, ...]
    term_ln_bias: tuple[float, ...]
    term_fc2_weight: tuple[float, ...]
    term_fc2_bias: float

    # Learned trajectory embedding & local override kernel:
    base_fc_weight: tuple[tuple[float, ...], ...]
    base_fc_bias: tuple[float, ...]
    base_ln_weight: tuple[float, ...]
    base_ln_bias: tuple[float, ...]
    phi_fc1_weight: tuple[tuple[float, ...], ...]
    phi_fc1_bias: tuple[float, ...]
    phi_ln_weight: tuple[float, ...]
    phi_ln_bias: tuple[float, ...]
    phi_fc2_weight: tuple[tuple[float, ...], ...]
    phi_fc2_bias: tuple[float, ...]

    log_lengthscale: float
    kernel_weight: float
    temperature: float
    prior_strength: float
    local_prior_decay: float
    max_history_pairs: int = 10
    format: str = SEQ_REWARD_FORMAT
    encoder_type: str = SEQ_REWARD_ENCODER_MLP
    in_dim: int = SEQ_REWARD_IN_DIM
    term_dim: int = SEQ_REWARD_TERM_DIM
    step_skip_weight: tuple[tuple[float, ...], ...] | None = None
    step_skip_bias: tuple[float, ...] | None = None
    tcn_kernel_size: int = 1
    tcn_dilation2: int = 1
    _np_cache: dict[str, np.ndarray] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.format not in SEQ_REWARD_SUPPORTED_FORMATS:
            raise ValueError(f"unsupported sequence reward format: {self.format!r}")
        enc = str(self.encoder_type)
        if enc not in SEQ_REWARD_SUPPORTED_ENCODERS:
            raise ValueError(f"unsupported sequence reward encoder_type: {enc!r}")
        h = len(self.step_fc1_bias)
        e = len(self.base_fc_bias)
        p_h = len(self.phi_fc1_bias)
        if not (4 <= h <= 256) or not (4 <= e <= 128) or not (4 <= p_h <= 256):
            raise ValueError(f"invalid network dimensions: step_hidden={h}, emb_dim={e}, phi_hidden={p_h}")

        in_d = int(self.in_dim)
        term_d = int(self.term_dim)
        if enc == SEQ_REWARD_ENCODER_MLP:
            if self.format != SEQ_REWARD_FORMAT or in_d != SEQ_REWARD_IN_DIM or term_d != SEQ_REWARD_TERM_DIM:
                raise ValueError(
                    f"mlp encoder requires format={SEQ_REWARD_FORMAT!r}, in_dim={SEQ_REWARD_IN_DIM}, term_dim={SEQ_REWARD_TERM_DIM}"
                )
            if self.step_skip_weight is not None or self.step_skip_bias is not None:
                raise ValueError("mlp encoder must not specify step_skip_weight/step_skip_bias")
            k_sz = 1
            dil2 = 1
            fc1_in = in_d
            fc2_in = h
        else:
            if self.format != SEQ_REWARD_V2_FORMAT or in_d != SEQ_REWARD_V2_IN_DIM or term_d != SEQ_REWARD_V2_TERM_DIM:
                raise ValueError(
                    f"tcn encoder requires format={SEQ_REWARD_V2_FORMAT!r}, in_dim={SEQ_REWARD_V2_IN_DIM}, term_dim={SEQ_REWARD_V2_TERM_DIM}"
                )
            k_sz = int(self.tcn_kernel_size)
            dil2 = int(self.tcn_dilation2)
            if k_sz != SEQ_REWARD_TCN_KERNEL_SIZE or dil2 != SEQ_REWARD_TCN_DILATION2:
                raise ValueError(
                    f"tcn encoder requires kernel_size={SEQ_REWARD_TCN_KERNEL_SIZE}, dilation2={SEQ_REWARD_TCN_DILATION2}"
                )
            if self.step_skip_weight is None or self.step_skip_bias is None:
                raise ValueError("tcn encoder requires step_skip_weight and step_skip_bias")
            object.__setattr__(self, "step_skip_weight", _validate_matrix(self.step_skip_weight, h, in_d, "step_skip_weight"))
            object.__setattr__(self, "step_skip_bias", _validate_vector(self.step_skip_bias, h, "step_skip_bias"))
            fc1_in = k_sz * in_d
            fc2_in = k_sz * h

        sum_dim = 2 * h + term_d

        object.__setattr__(self, "encoder_type", enc)
        object.__setattr__(self, "in_dim", in_d)
        object.__setattr__(self, "term_dim", term_d)
        object.__setattr__(self, "tcn_kernel_size", k_sz)
        object.__setattr__(self, "tcn_dilation2", dil2)

        object.__setattr__(self, "step_fc1_weight", _validate_matrix(self.step_fc1_weight, h, fc1_in, "step_fc1_weight"))
        object.__setattr__(self, "step_fc1_bias", _validate_vector(self.step_fc1_bias, h, "step_fc1_bias"))
        object.__setattr__(self, "step_ln1_weight", _validate_vector(self.step_ln1_weight, h, "step_ln1_weight"))
        object.__setattr__(self, "step_ln1_bias", _validate_vector(self.step_ln1_bias, h, "step_ln1_bias"))
        object.__setattr__(self, "step_fc2_weight", _validate_matrix(self.step_fc2_weight, h, fc2_in, "step_fc2_weight"))
        object.__setattr__(self, "step_fc2_bias", _validate_vector(self.step_fc2_bias, h, "step_fc2_bias"))
        object.__setattr__(self, "step_ln2_weight", _validate_vector(self.step_ln2_weight, h, "step_ln2_weight"))
        object.__setattr__(self, "step_ln2_bias", _validate_vector(self.step_ln2_bias, h, "step_ln2_bias"))
        object.__setattr__(self, "step_rew_weight", _validate_vector(self.step_rew_weight, h, "step_rew_weight"))
        object.__setattr__(self, "step_rew_bias", _require_finite(self.step_rew_bias, "step_rew_bias"))

        object.__setattr__(self, "term_fc1_weight", _validate_matrix(self.term_fc1_weight, h, sum_dim, "term_fc1_weight"))
        object.__setattr__(self, "term_fc1_bias", _validate_vector(self.term_fc1_bias, h, "term_fc1_bias"))
        object.__setattr__(self, "term_ln_weight", _validate_vector(self.term_ln_weight, h, "term_ln_weight"))
        object.__setattr__(self, "term_ln_bias", _validate_vector(self.term_ln_bias, h, "term_ln_bias"))
        object.__setattr__(self, "term_fc2_weight", _validate_vector(self.term_fc2_weight, h, "term_fc2_weight"))
        object.__setattr__(self, "term_fc2_bias", _require_finite(self.term_fc2_bias, "term_fc2_bias"))

        object.__setattr__(self, "base_fc_weight", _validate_matrix(self.base_fc_weight, e, sum_dim, "base_fc_weight"))
        object.__setattr__(self, "base_fc_bias", _validate_vector(self.base_fc_bias, e, "base_fc_bias"))
        object.__setattr__(self, "base_ln_weight", _validate_vector(self.base_ln_weight, e, "base_ln_weight"))
        object.__setattr__(self, "base_ln_bias", _validate_vector(self.base_ln_bias, e, "base_ln_bias"))
        object.__setattr__(self, "phi_fc1_weight", _validate_matrix(self.phi_fc1_weight, p_h, 2 * e, "phi_fc1_weight"))
        object.__setattr__(self, "phi_fc1_bias", _validate_vector(self.phi_fc1_bias, p_h, "phi_fc1_bias"))
        object.__setattr__(self, "phi_ln_weight", _validate_vector(self.phi_ln_weight, p_h, "phi_ln_weight"))
        object.__setattr__(self, "phi_ln_bias", _validate_vector(self.phi_ln_bias, p_h, "phi_ln_bias"))
        object.__setattr__(self, "phi_fc2_weight", _validate_matrix(self.phi_fc2_weight, e, p_h, "phi_fc2_weight"))
        object.__setattr__(self, "phi_fc2_bias", _validate_vector(self.phi_fc2_bias, e, "phi_fc2_bias"))

        ls = _require_finite(self.log_lengthscale, "log_lengthscale")
        kw = _require_finite(self.kernel_weight, "kernel_weight")
        temp = _require_finite(self.temperature, "temperature")
        ps = _require_finite(self.prior_strength, "prior_strength")
        lpd = _require_finite(self.local_prior_decay, "local_prior_decay")
        if kw <= 0.0:
            raise ValueError("kernel_weight must be > 0")
        if not (0.05 <= temp <= 20.0):
            raise ValueError("temperature must be in [0.05, 20.0]")
        if not (0.05 <= ps <= 100.0):
            raise ValueError("prior_strength must be in [0.05, 100.0]")
        if not (0.0 <= lpd <= 1.0):
            raise ValueError("local_prior_decay must be in [0.0, 1.0]")
        if not (1 <= int(self.max_history_pairs) <= 100):
            raise ValueError("max_history_pairs must be in [1, 100]")

        object.__setattr__(self, "log_lengthscale", ls)
        object.__setattr__(self, "kernel_weight", kw)
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "prior_strength", ps)
        object.__setattr__(self, "local_prior_decay", lpd)
        object.__setattr__(self, "max_history_pairs", int(self.max_history_pairs))

        cache: dict[str, np.ndarray] = {
            "step_fc1_w_t": np.ascontiguousarray(np.asarray(self.step_fc1_weight, dtype=np.float64).T),
            "step_fc1_b": np.asarray(self.step_fc1_bias, dtype=np.float64),
            "step_ln1_w": np.asarray(self.step_ln1_weight, dtype=np.float64),
            "step_ln1_b": np.asarray(self.step_ln1_bias, dtype=np.float64),
            "step_fc2_w_t": np.ascontiguousarray(np.asarray(self.step_fc2_weight, dtype=np.float64).T),
            "step_fc2_b": np.asarray(self.step_fc2_bias, dtype=np.float64),
            "step_ln2_w": np.asarray(self.step_ln2_weight, dtype=np.float64),
            "step_ln2_b": np.asarray(self.step_ln2_bias, dtype=np.float64),
            "step_rew_w": np.asarray(self.step_rew_weight, dtype=np.float64),
            "term_fc1_w_t": np.ascontiguousarray(np.asarray(self.term_fc1_weight, dtype=np.float64).T),
            "term_fc1_b": np.asarray(self.term_fc1_bias, dtype=np.float64),
            "term_ln_w": np.asarray(self.term_ln_weight, dtype=np.float64),
            "term_ln_b": np.asarray(self.term_ln_bias, dtype=np.float64),
            "term_fc2_w": np.asarray(self.term_fc2_weight, dtype=np.float64),
            "base_fc_w_t": np.ascontiguousarray(np.asarray(self.base_fc_weight, dtype=np.float64).T),
            "base_fc_b": np.asarray(self.base_fc_bias, dtype=np.float64),
            "base_ln_w": np.asarray(self.base_ln_weight, dtype=np.float64),
            "base_ln_b": np.asarray(self.base_ln_bias, dtype=np.float64),
            "phi_fc1_w_t": np.ascontiguousarray(np.asarray(self.phi_fc1_weight, dtype=np.float64).T),
            "phi_fc1_b": np.asarray(self.phi_fc1_bias, dtype=np.float64),
            "phi_ln_w": np.asarray(self.phi_ln_weight, dtype=np.float64),
            "phi_ln_b": np.asarray(self.phi_ln_bias, dtype=np.float64),
            "phi_fc2_w_t": np.ascontiguousarray(np.asarray(self.phi_fc2_weight, dtype=np.float64).T),
            "phi_fc2_b": np.asarray(self.phi_fc2_bias, dtype=np.float64),
        }
        if enc == SEQ_REWARD_ENCODER_TCN:
            assert self.step_skip_weight is not None and self.step_skip_bias is not None
            cache["step_skip_w_t"] = np.ascontiguousarray(np.asarray(self.step_skip_weight, dtype=np.float64).T)
            cache["step_skip_b"] = np.asarray(self.step_skip_bias, dtype=np.float64)
        for arr in cache.values():
            arr.setflags(write=False)
        object.__setattr__(self, "_np_cache", cache)

    @property
    def step_hidden_dim(self) -> int:
        return len(self.step_fc1_bias)

    @property
    def emb_dim(self) -> int:
        return len(self.base_fc_bias)

    @property
    def phi_hidden_dim(self) -> int:
        return len(self.phi_fc1_bias)

    @property
    def feature_version(self) -> int:
        return 2 if self.encoder_type == SEQ_REWARD_ENCODER_TCN else 1

    def encode_trajectory(self, obs: SequenceShotObservation) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Pure-NumPy forward pass over one 2 Hz trajectory.

        Returns `(r_curve, r_term, base_emb [E], r_step_seq [T])`.
        """
        if obs.in_dim != self.in_dim or obs.term_dim != self.term_dim:
            raise ValueError(
                f"observation dims ({obs.in_dim}, {obs.term_dim}) mismatch artifact dims ({self.in_dim}, {self.term_dim})"
            )
        seq = obs.seq.astype(np.float64)
        mass = obs.mass.astype(np.float64)
        term = obs.term.astype(np.float64)
        m_norm = mass / max(float(np.sum(mass)), 1e-5)
        c = self._np_cache

        if self.encoder_type == SEQ_REWARD_ENCODER_TCN:
            t_len = seq.shape[0]
            k_sz = self.tcn_kernel_size
            dil2 = self.tcn_dilation2

            pad1 = np.repeat(seq[:1, :], k_sz - 1, axis=0)
            x1 = np.concatenate([pad1, seq], axis=0)
            win1 = np.concatenate([x1[i : i + t_len, :] for i in range(k_sz)], axis=1)
            h1 = _silu_np(
                _layer_norm_np(
                    win1 @ c["step_fc1_w_t"] + c["step_fc1_b"] + seq @ c["step_skip_w_t"] + c["step_skip_b"],
                    c["step_ln1_w"],
                    c["step_ln1_b"],
                )
            )

            pad2 = np.repeat(h1[:1, :], (k_sz - 1) * dil2, axis=0)
            x2 = np.concatenate([pad2, h1], axis=0)
            win2 = np.concatenate([x2[i * dil2 : i * dil2 + t_len, :] for i in range(k_sz)], axis=1)
            h2 = _silu_np(
                _layer_norm_np(win2 @ c["step_fc2_w_t"] + c["step_fc2_b"] + h1, c["step_ln2_w"], c["step_ln2_b"])
            )  # (T, H)
        else:
            h1 = _silu_np(_layer_norm_np(seq @ c["step_fc1_w_t"] + c["step_fc1_b"], c["step_ln1_w"], c["step_ln1_b"]))
            h2 = _silu_np(_layer_norm_np(h1 @ c["step_fc2_w_t"] + c["step_fc2_b"], c["step_ln2_w"], c["step_ln2_b"]))  # (T, H)

        r_step_raw = h2 @ c["step_rew_w"] + float(self.step_rew_bias)
        r_step = SEQ_REWARD_STEP_BOUND * np.tanh(r_step_raw / SEQ_REWARD_STEP_BOUND)
        r_curve = float(np.sum(r_step * m_norm))

        h_mass = np.sum(h2 * m_norm[:, None], axis=0)
        h_max = np.max(h2, axis=0)
        summary = np.concatenate([h_mass, h_max, term], axis=0)

        th = _silu_np(_layer_norm_np(summary[None, :] @ c["term_fc1_w_t"] + c["term_fc1_b"], c["term_ln_w"], c["term_ln_b"]))[0]
        r_term_raw = float(np.dot(th, c["term_fc2_w"]) + float(self.term_fc2_bias))
        r_term = float(SEQ_REWARD_TERM_BOUND * math.tanh(r_term_raw / SEQ_REWARD_TERM_BOUND))

        base_emb = _silu_np(_layer_norm_np(summary[None, :] @ c["base_fc_w_t"] + c["base_fc_b"], c["base_ln_w"], c["base_ln_b"]))[0]
        return r_curve, r_term, base_emb, r_step

    def encode_phi_from_base(
        self,
        base_embs: np.ndarray,
        mean_emb: np.ndarray | None = None,
    ) -> np.ndarray:
        """Contextualize pre-encoded base embeddings `(N, E)` or `(E,)` through `phi(e, e - e_mean)`."""
        arr = np.asarray(base_embs, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.emb_dim:
            raise ValueError(f"base_embs must have last dim {self.emb_dim}, got shape {arr.shape}")
        if mean_emb is None:
            rel = np.zeros_like(arr)
        else:
            m = np.asarray(mean_emb, dtype=np.float64).reshape(1, self.emb_dim)
            rel = arr - m
        out = self._phi_np(arr, rel).astype(np.float32)
        return out[0] if single else out

    def _phi_np(self, base_emb: np.ndarray, rel_emb: np.ndarray) -> np.ndarray:
        inp = np.concatenate([base_emb, rel_emb], axis=-1).astype(np.float64)
        c = self._np_cache
        h = _silu_np(_layer_norm_np(inp @ c["phi_fc1_w_t"] + c["phi_fc1_b"], c["phi_ln_w"], c["phi_ln_b"]))
        return h @ c["phi_fc2_w_t"] + c["phi_fc2_b"]

    def _local_override_components(
        self,
        base_emb_q: np.ndarray,
        history: SequencePreferenceHistory | None,
    ) -> tuple[float, float]:
        """Compute `(prior_scale, local_vote_term)` for Distance-Gated Local Preference Override."""
        if history is None or not history.comparisons:
            return 1.0, 0.0

        recent = history.comparisons[-self.max_history_pairs :]
        w_embs = np.stack([self.encode_trajectory(o.winner_obs)[2] for o in recent], axis=0)
        l_embs = np.stack([self.encode_trajectory(o.loser_obs)[2] for o in recent], axis=0)
        if history.prior_shot_observations:
            p_embs = np.stack([self.encode_trajectory(o)[2] for o in history.prior_shot_observations], axis=0)
            e_mean = np.mean(p_embs, axis=0)
        else:
            all_pair_embs = np.concatenate([w_embs, l_embs], axis=0)
            e_mean = np.mean(all_pair_embs, axis=0)

        q_phi = self._phi_np(base_emb_q[None, :], (base_emb_q - e_mean)[None, :])[0]
        w_phi = self._phi_np(w_embs, w_embs - e_mean[None, :])
        l_phi = self._phi_np(l_embs, l_embs - e_mean[None, :])
        conf = np.asarray([o.confidence for o in recent], dtype=np.float64)

        ls2 = math.exp(2.0 * min(max(self.log_lengthscale, -1.5), 2.5))
        kw_mat = np.exp(-np.mean((q_phi[None, :] - w_phi) ** 2, axis=-1) / ls2)
        kl_mat = np.exp(-np.mean((q_phi[None, :] - l_phi) ** 2, axis=-1) / ls2)

        s_loc = float(np.sum((kw_mat + kl_mat) * conf))
        d_loc = float(np.sum((kw_mat - kl_mat) * conf))
        denom = s_loc + self.prior_strength
        alpha_loc = s_loc / denom
        prior_scale = 1.0 - self.local_prior_decay * alpha_loc
        local_term = self.kernel_weight * (d_loc / denom)
        return prior_scale, local_term

    def encode_embedding(
        self,
        obs: SequenceShotObservation,
        history: SequencePreferenceHistory | None = None,
    ) -> np.ndarray:
        """Compute contextualized `emb_dim` learned curve embedding `phi(tau | H_bean)`."""
        _rc, _rt, base_q, _rs = self.encode_trajectory(obs)
        if history is None or (not history.comparisons and not history.prior_shot_observations):
            return self._phi_np(base_q[None, :], np.zeros((1, self.emb_dim), dtype=np.float64))[0].astype(np.float32)
        if history.prior_shot_observations:
            p_embs = np.stack([self.encode_trajectory(o)[2] for o in history.prior_shot_observations], axis=0)
            e_mean = np.mean(p_embs, axis=0)
        else:
            recent = history.comparisons[-self.max_history_pairs :]
            w_embs = np.stack([self.encode_trajectory(o.winner_obs)[2] for o in recent], axis=0)
            l_embs = np.stack([self.encode_trajectory(o.loser_obs)[2] for o in recent], axis=0)
            e_mean = np.mean(np.concatenate([w_embs, l_embs], axis=0), axis=0)
        return self._phi_np(base_q[None, :], (base_q - e_mean)[None, :])[0].astype(np.float32)

    def score_steps(
        self,
        obs: SequenceShotObservation,
        history: SequencePreferenceHistory | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return `(per_step_rewards [T], total_calibrated_score)` with exact telescopic identity `sum(r_t) == total`."""
        r_curve, r_term, base_q, r_step = self.encode_trajectory(obs)
        prior_scale, local_term = self._local_override_components(base_q, history)

        mass = obs.mass.astype(np.float64)
        m_norm = mass / max(float(np.sum(mass)), 1e-5)
        inv_t = 1.0 / self.temperature
        per_step = (prior_scale * m_norm * r_step) * inv_t
        per_step[-1] += (prior_scale * r_term + local_term) * inv_t
        total = float((prior_scale * (r_curve + r_term) + local_term) * inv_t)
        return per_step.astype(np.float64), total

    def score_raw(
        self,
        obs: SequenceShotObservation,
        history: SequencePreferenceHistory | None = None,
    ) -> float:
        r_curve, r_term, base_q, _rs = self.encode_trajectory(obs)
        prior_scale, local_term = self._local_override_components(base_q, history)
        return float(prior_scale * (r_curve + r_term) + local_term)

    def score(
        self,
        obs: SequenceShotObservation,
        history: SequencePreferenceHistory | None = None,
    ) -> float:
        return float(self.score_raw(obs, history) / self.temperature)

    def compare_probability(
        self,
        obs_a: SequenceShotObservation,
        obs_b: SequenceShotObservation,
        history: SequencePreferenceHistory | None = None,
    ) -> float:
        ra = self.score(obs_a, history)
        rb = self.score(obs_b, history)
        logit = max(-20.0, min(20.0, ra - rb))
        return 1.0 / (1.0 + math.exp(-logit))

    def to_dict(self) -> dict[str, Any]:
        is_tcn = self.encoder_type == SEQ_REWARD_ENCODER_TCN
        out: dict[str, Any] = {
            "format": self.format,
            "encoder_type": self.encoder_type,
            "in_dim": self.in_dim,
            "term_dim": self.term_dim,
            "step_channels": list(SEQ_REWARD_V2_STEP_CHANNEL_NAMES if is_tcn else SEQ_REWARD_STEP_CHANNEL_NAMES),
            "term_channels": list(SEQ_REWARD_V2_TERM_CHANNEL_NAMES if is_tcn else SEQ_REWARD_TERM_CHANNEL_NAMES),
            "step_fc1_weight": [list(r) for r in self.step_fc1_weight],
            "step_fc1_bias": list(self.step_fc1_bias),
            "step_ln1_weight": list(self.step_ln1_weight),
            "step_ln1_bias": list(self.step_ln1_bias),
            "step_fc2_weight": [list(r) for r in self.step_fc2_weight],
            "step_fc2_bias": list(self.step_fc2_bias),
            "step_ln2_weight": list(self.step_ln2_weight),
            "step_ln2_bias": list(self.step_ln2_bias),
            "step_rew_weight": list(self.step_rew_weight),
            "step_rew_bias": self.step_rew_bias,
            "term_fc1_weight": [list(r) for r in self.term_fc1_weight],
            "term_fc1_bias": list(self.term_fc1_bias),
            "term_ln_weight": list(self.term_ln_weight),
            "term_ln_bias": list(self.term_ln_bias),
            "term_fc2_weight": list(self.term_fc2_weight),
            "term_fc2_bias": self.term_fc2_bias,
            "base_fc_weight": [list(r) for r in self.base_fc_weight],
            "base_fc_bias": list(self.base_fc_bias),
            "base_ln_weight": list(self.base_ln_weight),
            "base_ln_bias": list(self.base_ln_bias),
            "phi_fc1_weight": [list(r) for r in self.phi_fc1_weight],
            "phi_fc1_bias": list(self.phi_fc1_bias),
            "phi_ln_weight": list(self.phi_ln_weight),
            "phi_ln_bias": list(self.phi_ln_bias),
            "phi_fc2_weight": [list(r) for r in self.phi_fc2_weight],
            "phi_fc2_bias": list(self.phi_fc2_bias),
            "log_lengthscale": self.log_lengthscale,
            "kernel_weight": self.kernel_weight,
            "temperature": self.temperature,
            "prior_strength": self.prior_strength,
            "local_prior_decay": self.local_prior_decay,
            "max_history_pairs": self.max_history_pairs,
        }
        if is_tcn:
            assert self.step_skip_weight is not None and self.step_skip_bias is not None
            out["tcn_kernel_size"] = self.tcn_kernel_size
            out["tcn_dilation2"] = self.tcn_dilation2
            out["step_skip_weight"] = [list(r) for r in self.step_skip_weight]
            out["step_skip_bias"] = list(self.step_skip_bias)
        return out

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SequencePreferenceRewardArtifact":
        fmt = str(payload.get("format", SEQ_REWARD_FORMAT))
        default_enc = SEQ_REWARD_ENCODER_TCN if fmt == SEQ_REWARD_V2_FORMAT else SEQ_REWARD_ENCODER_MLP
        enc = str(payload.get("encoder_type", default_enc))
        is_tcn = enc == SEQ_REWARD_ENCODER_TCN
        return cls(
            step_fc1_weight=payload["step_fc1_weight"],
            step_fc1_bias=payload["step_fc1_bias"],
            step_ln1_weight=payload["step_ln1_weight"],
            step_ln1_bias=payload["step_ln1_bias"],
            step_fc2_weight=payload["step_fc2_weight"],
            step_fc2_bias=payload["step_fc2_bias"],
            step_ln2_weight=payload["step_ln2_weight"],
            step_ln2_bias=payload["step_ln2_bias"],
            step_rew_weight=payload["step_rew_weight"],
            step_rew_bias=float(payload["step_rew_bias"]),
            term_fc1_weight=payload["term_fc1_weight"],
            term_fc1_bias=payload["term_fc1_bias"],
            term_ln_weight=payload["term_ln_weight"],
            term_ln_bias=payload["term_ln_bias"],
            term_fc2_weight=payload["term_fc2_weight"],
            term_fc2_bias=float(payload["term_fc2_bias"]),
            base_fc_weight=payload["base_fc_weight"],
            base_fc_bias=payload["base_fc_bias"],
            base_ln_weight=payload["base_ln_weight"],
            base_ln_bias=payload["base_ln_bias"],
            phi_fc1_weight=payload["phi_fc1_weight"],
            phi_fc1_bias=payload["phi_fc1_bias"],
            phi_ln_weight=payload["phi_ln_weight"],
            phi_ln_bias=payload["phi_ln_bias"],
            phi_fc2_weight=payload["phi_fc2_weight"],
            phi_fc2_bias=payload["phi_fc2_bias"],
            log_lengthscale=float(payload["log_lengthscale"]),
            kernel_weight=float(payload["kernel_weight"]),
            temperature=float(payload["temperature"]),
            prior_strength=float(payload["prior_strength"]),
            local_prior_decay=float(payload["local_prior_decay"]),
            max_history_pairs=int(payload.get("max_history_pairs", 10)),
            format=fmt,
            encoder_type=enc,
            in_dim=int(payload.get("in_dim", SEQ_REWARD_V2_IN_DIM if is_tcn else SEQ_REWARD_IN_DIM)),
            term_dim=int(payload.get("term_dim", SEQ_REWARD_V2_TERM_DIM if is_tcn else SEQ_REWARD_TERM_DIM)),
            step_skip_weight=payload.get("step_skip_weight"),
            step_skip_bias=payload.get("step_skip_bias"),
            tcn_kernel_size=int(payload.get("tcn_kernel_size", SEQ_REWARD_TCN_KERNEL_SIZE if is_tcn else 1)),
            tcn_dilation2=int(payload.get("tcn_dilation2", SEQ_REWARD_TCN_DILATION2 if is_tcn else 1)),
        )


@dataclass(frozen=True)
class SequencePreferenceRewardEnsembleArtifact:
    """K_R-member CV+ ensemble of `SequencePreferenceRewardArtifact` models for anti-hack LCB RL rewards."""

    members: tuple[SequencePreferenceRewardArtifact, ...]
    representative_index: int = 0
    default_lcb_beta: float = 0.5
    format: str = SEQ_REWARD_ENSEMBLE_FORMAT

    def __post_init__(self) -> None:
        if self.format != SEQ_REWARD_ENSEMBLE_FORMAT:
            raise ValueError(f"unsupported sequence reward ensemble format: {self.format!r}")
        if not self.members or len(self.members) > 32:
            raise ValueError("ensemble must contain between 1 and 32 members")
        ref = self.members[0]
        for idx, m in enumerate(self.members):
            if (
                m.format != ref.format
                or m.encoder_type != ref.encoder_type
                or m.in_dim != ref.in_dim
                or m.term_dim != ref.term_dim
                or m.emb_dim != ref.emb_dim
                or m.step_hidden_dim != ref.step_hidden_dim
                or m.phi_hidden_dim != ref.phi_hidden_dim
            ):
                raise ValueError(f"ensemble member {idx} architecture/dimensions mismatch member 0")
        rep_i = int(self.representative_index)
        if not (0 <= rep_i < len(self.members)):
            raise ValueError(f"representative_index {rep_i} out of bounds for K={len(self.members)}")
        beta = _require_finite(self.default_lcb_beta, "default_lcb_beta")
        if not (0.0 <= beta <= 5.0):
            raise ValueError("default_lcb_beta must be in [0.0, 5.0]")
        object.__setattr__(self, "representative_index", rep_i)
        object.__setattr__(self, "default_lcb_beta", beta)

    @property
    def ensemble_size(self) -> int:
        return len(self.members)

    @property
    def emb_dim(self) -> int:
        return self.members[0].emb_dim

    @property
    def step_hidden_dim(self) -> int:
        return self.members[0].step_hidden_dim

    @property
    def in_dim(self) -> int:
        return self.members[0].in_dim

    @property
    def term_dim(self) -> int:
        return self.members[0].term_dim

    @property
    def encoder_type(self) -> str:
        return self.members[0].encoder_type

    @property
    def feature_version(self) -> int:
        return self.members[0].feature_version

    @property
    def max_history_pairs(self) -> int:
        return self.members[0].max_history_pairs

    @property
    def representative_member(self) -> SequencePreferenceRewardArtifact:
        return self.members[self.representative_index]

    def score_member_stats(
        self,
        obs: SequenceShotObservation,
        history: SequencePreferenceHistory | None = None,
    ) -> tuple[float, float, np.ndarray]:
        scores = np.asarray([m.score(obs, history) for m in self.members], dtype=np.float64)
        return float(np.mean(scores)), float(np.std(scores)), scores

    def score_lcb(
        self,
        obs: SequenceShotObservation,
        history: SequencePreferenceHistory | None = None,
        *,
        lcb_beta: float | None = None,
    ) -> float:
        beta = self.default_lcb_beta if lcb_beta is None else _require_finite(lcb_beta, "lcb_beta")
        if beta < 0.0:
            raise ValueError("lcb_beta must be >= 0")
        mu, sd, _ = self.score_member_stats(obs, history)
        return float(mu - beta * sd)

    def score_steps_lcb(
        self,
        obs: SequenceShotObservation,
        history: SequencePreferenceHistory | None = None,
        *,
        lcb_beta: float | None = None,
    ) -> tuple[np.ndarray, float, float, float]:
        """Return `(per_step_rewards [T], mean_score, std_score, lcb_score)` with `sum(per_step) == lcb_score`."""
        beta = self.default_lcb_beta if lcb_beta is None else _require_finite(lcb_beta, "lcb_beta")
        if beta < 0.0:
            raise ValueError("lcb_beta must be >= 0")
        step_mat = []
        totals = []
        for m in self.members:
            r_steps, tot = m.score_steps(obs, history)
            step_mat.append(r_steps)
            totals.append(tot)
        mean_steps = np.mean(np.stack(step_mat, axis=0), axis=0)
        tot_arr = np.asarray(totals, dtype=np.float64)
        mu = float(np.mean(tot_arr))
        sd = float(np.std(tot_arr))
        lcb = float(mu - beta * sd)
        # Apply conservative epistemic uncertainty penalty at terminal tick to preserve telescopic identity.
        mean_steps[-1] -= beta * sd
        return mean_steps, mu, sd, lcb

    def compare_probability(
        self,
        obs_a: SequenceShotObservation,
        obs_b: SequenceShotObservation,
        history: SequencePreferenceHistory | None = None,
    ) -> float:
        """Strictly antisymmetric calibrated ensemble win probability P(A > B | H_bean)."""
        mu_a, _sa, _ = self.score_member_stats(obs_a, history)
        mu_b, _sb, _ = self.score_member_stats(obs_b, history)
        logit = max(-20.0, min(20.0, mu_a - mu_b))
        return 1.0 / (1.0 + math.exp(-logit))

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "ensemble_size": self.ensemble_size,
            "representative_index": self.representative_index,
            "default_lcb_beta": self.default_lcb_beta,
            "members": [m.to_dict() for m in self.members],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "SequencePreferenceRewardEnsembleArtifact":
        return cls(
            members=tuple(SequencePreferenceRewardArtifact.from_dict(m) for m in payload["members"]),
            representative_index=int(payload.get("representative_index", 0)),
            default_lcb_beta=float(payload.get("default_lcb_beta", 0.5)),
            format=str(payload.get("format", SEQ_REWARD_ENSEMBLE_FORMAT)),
        )
