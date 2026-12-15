"""Pure domain Stackelberg Follower Best-Response Value Surface `V^{pi*}(log_g0, dose, style, H_bean)`.

Distilled from multi-trajectory closed-loop rollouts of the frozen inner RL Actor (`neubay_actor_v10`)
inside the Hydraulic World Model (`hydraulic_world_model_k100_v3`) scored by the Sequence Preference
Reward Ensemble (`sequence_reward_tcn_v10_k5`).

Predicts, for any candidate puck permeability `log(G_0)`, `dose_g`, equipped `BrewStylePrior`
(including 3-mode `Adaptive / Pressure-Only / Flow-Only` override), and bean preference summary:
  - `expected_reward`: Expected closed-loop taste reward under the frozen inner actor `pi*`.
  - `reward_std`: Predictive epistemic+aleatoric std across world-model / reward-model draws.
  - `timeout_prob`: Probability the shot hits the 65 s timeout (choked puck warning).
  - `expected_duration_s`: Expected closed-loop shot duration (seconds).

Zero PyTorch / infrastructure dependencies (pure deterministic NumPy + JSON).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from espresso_rl.domain.hydraulic_world_model import WORLD_MODEL_PUCK_LOG_G0_RANGE
from espresso_rl.domain.neubay_policy import BrewStylePrior

FOLLOWER_VALUE_FORMAT = "espresso_rl_stackelberg_follower_value_v1"
FOLLOWER_VALUE_BASE_FEAT_DIM = 8  # [log_g0, dose_norm, ratio_norm, temp_norm, max_p/10, min_p/10, max_q/6, mode_flag]


def _require_finite(value: float, name: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return x_clip / (1.0 + np.exp(-x_clip))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def build_follower_value_features(
    *,
    log_g0: float,
    dose_g: float,
    style_prior: BrewStylePrior,
    target_yield_hint_g: float | None = None,
    temperature_c: float | None = None,
    history_pref_vec: Sequence[float] | np.ndarray | None = None,
    history_dim: int = 0,
) -> np.ndarray:
    """Build deterministic canonical input features for `FollowerValueSurfaceArtifact`."""
    lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
    lg = float(np.clip(_require_finite(log_g0, "log_g0"), lo_g, hi_g))
    dose = float(np.clip(_require_finite(dose_g, "dose_g"), 6.0, 30.0))
    yield_hint = (
        float(np.clip(_require_finite(target_yield_hint_g, "target_yield_hint_g"), 12.0, 120.0))
        if target_yield_hint_g is not None
        else style_prior.suggested_yield_g(dose)
    )
    ratio = float(np.clip(yield_hint / max(dose, 1.0), 0.8, 6.0))
    temp = (
        float(np.clip(_require_finite(temperature_c, "temperature_c"), 70.0, 105.0))
        if temperature_c is not None
        else float(style_prior.default_temperature_c)
    )
    s0, s1, s2, s3 = style_prior.style_meta_features()
    base = np.array(
        [
            lg / 2.0,
            (dose - 18.0) / 4.0,
            (ratio - 2.2) / 1.0,
            (temp - 92.0) / 6.0,
            s0,
            s1,
            s2,
            s3,
        ],
        dtype=np.float32,
    )
    if history_dim <= 0:
        return base
    if history_pref_vec is None:
        h_vec = np.zeros(history_dim, dtype=np.float32)
    else:
        h_arr = np.asarray(history_pref_vec, dtype=np.float32).reshape(-1)
        if h_arr.shape != (history_dim,) or not np.all(np.isfinite(h_arr)):
            raise ValueError(f"history_pref_vec must be finite shape ({history_dim},)")
        h_vec = h_arr
    return np.concatenate([base, h_vec], axis=0)


@dataclass(frozen=True)
class FollowerValuePrediction:
    """Predicted closed-loop outcome of the frozen inner actor `pi*` at a candidate `(log_g0, dose)`."""

    expected_reward: float
    reward_std: float
    timeout_prob: float
    expected_duration_s: float


@dataclass(frozen=True)
class FollowerValueSurfaceArtifact:
    """Compact pure-NumPy 2-layer LayerNorm-SiLU surrogate for `V^{pi*}(log_g0, dose, style, H)`."""

    input_dim: int
    hidden_dim: int
    history_dim: int
    fc1_weight: np.ndarray  # (H, D)
    fc1_bias: np.ndarray    # (H,)
    ln1_weight: np.ndarray  # (H,)
    ln1_bias: np.ndarray    # (H,)
    fc2_weight: np.ndarray  # (H, H)
    fc2_bias: np.ndarray    # (H,)
    ln2_weight: np.ndarray  # (H,)
    ln2_bias: np.ndarray    # (H,)
    head_weight: np.ndarray  # (4, H) -> [reward_mean, raw_std, timeout_logit, raw_duration_norm]
    head_bias: np.ndarray    # (4,)
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        d = int(self.input_dim)
        h = int(self.hidden_dim)
        hd = int(self.history_dim)
        if d != FOLLOWER_VALUE_BASE_FEAT_DIM + hd:
            raise ValueError(f"input_dim ({d}) must equal {FOLLOWER_VALUE_BASE_FEAT_DIM} + history_dim ({hd})")
        if h < 8 or hd < 0:
            raise ValueError("invalid FollowerValueSurfaceArtifact dimensions")
        checks = (
            ("fc1_weight", self.fc1_weight, (h, d)),
            ("fc1_bias", self.fc1_bias, (h,)),
            ("ln1_weight", self.ln1_weight, (h,)),
            ("ln1_bias", self.ln1_bias, (h,)),
            ("fc2_weight", self.fc2_weight, (h, h)),
            ("fc2_bias", self.fc2_bias, (h,)),
            ("ln2_weight", self.ln2_weight, (h,)),
            ("ln2_bias", self.ln2_bias, (h,)),
            ("head_weight", self.head_weight, (4, h)),
            ("head_bias", self.head_bias, (4,)),
        )
        for name, arr, expected in checks:
            a = np.asarray(arr, dtype=np.float32)
            if a.shape != expected or not np.all(np.isfinite(a)):
                raise ValueError(f"{name} must be finite with shape {expected}, got {a.shape}")
            object.__setattr__(self, name, a)

    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        """Pure-NumPy forward pass on `(N, D)` features -> `(N, 4)`: `[reward, std, timeout_prob, duration_s]`."""
        x = np.asarray(features, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.input_dim or not np.all(np.isfinite(x)):
            raise ValueError(f"features must be finite shape (N, {self.input_dim})")
        h1 = _silu(_layer_norm(x @ self.fc1_weight.T + self.fc1_bias, self.ln1_weight, self.ln1_bias))
        h2 = _silu(_layer_norm(h1 @ self.fc2_weight.T + self.fc2_bias, self.ln2_weight, self.ln2_bias))
        raw = h2 @ self.head_weight.T + self.head_bias  # (N, 4)
        reward = raw[:, 0]
        std = 0.02 + _softplus(raw[:, 1])
        timeout_p = _sigmoid(raw[:, 2])
        duration_s = np.clip(30.0 + 25.0 * raw[:, 3], 6.0, 65.0)
        return np.stack([reward, std, timeout_p, duration_s], axis=-1).astype(np.float32)

    def predict(
        self,
        *,
        log_g0: float,
        dose_g: float,
        style_prior: BrewStylePrior,
        target_yield_hint_g: float | None = None,
        temperature_c: float | None = None,
        history_pref_vec: Sequence[float] | np.ndarray | None = None,
    ) -> FollowerValuePrediction:
        feat = build_follower_value_features(
            log_g0=log_g0,
            dose_g=dose_g,
            style_prior=style_prior,
            target_yield_hint_g=target_yield_hint_g,
            temperature_c=temperature_c,
            history_pref_vec=history_pref_vec,
            history_dim=self.history_dim,
        )
        out = self.predict_batch(feat)[0]
        return FollowerValuePrediction(
            expected_reward=float(out[0]),
            reward_std=float(out[1]),
            timeout_prob=float(out[2]),
            expected_duration_s=float(out[3]),
        )

    def expected_value_under_gaussian_log_g0(
        self,
        *,
        mean_log_g0: float,
        std_log_g0: float,
        dose_g: float,
        style_prior: BrewStylePrior,
        target_yield_hint_g: float | None = None,
        temperature_c: float | None = None,
        history_pref_vec: Sequence[float] | np.ndarray | None = None,
    ) -> FollowerValuePrediction:
        """5-point Gauss-Hermite expectation of `V^{pi*}` integrating over permeability uncertainty `N(mean, std^2)`."""
        mu = _require_finite(mean_log_g0, "mean_log_g0")
        sig = max(0.0, _require_finite(std_log_g0, "std_log_g0"))
        if sig < 1e-4:
            return self.predict(
                log_g0=mu,
                dose_g=dose_g,
                style_prior=style_prior,
                target_yield_hint_g=target_yield_hint_g,
                temperature_c=temperature_c,
                history_pref_vec=history_pref_vec,
            )
        # 5-point Gauss-Hermite nodes/weights for N(0, 1).
        nodes = np.array([-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287], dtype=np.float64)
        weights = np.array([0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324], dtype=np.float64)
        weights /= np.sum(weights)
        feats = np.stack(
            [
                build_follower_value_features(
                    log_g0=mu + sig * float(z),
                    dose_g=dose_g,
                    style_prior=style_prior,
                    target_yield_hint_g=target_yield_hint_g,
                    temperature_c=temperature_c,
                    history_pref_vec=history_pref_vec,
                    history_dim=self.history_dim,
                )
                for z in nodes
            ],
            axis=0,
        )
        preds = self.predict_batch(feats).astype(np.float64)  # (5, 4)
        exp_r = float(np.sum(weights * preds[:, 0]))
        var_r = float(np.sum(weights * (preds[:, 1] ** 2 + (preds[:, 0] - exp_r) ** 2)))
        exp_to = float(np.sum(weights * preds[:, 2]))
        exp_dur = float(np.sum(weights * preds[:, 3]))
        return FollowerValuePrediction(
            expected_reward=exp_r,
            reward_std=math.sqrt(max(1e-6, var_r)),
            timeout_prob=float(np.clip(exp_to, 0.0, 1.0)),
            expected_duration_s=exp_dur,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FOLLOWER_VALUE_FORMAT,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "history_dim": self.history_dim,
            "fc1_weight": self.fc1_weight.tolist(),
            "fc1_bias": self.fc1_bias.tolist(),
            "ln1_weight": self.ln1_weight.tolist(),
            "ln1_bias": self.ln1_bias.tolist(),
            "fc2_weight": self.fc2_weight.tolist(),
            "fc2_bias": self.fc2_bias.tolist(),
            "ln2_weight": self.ln2_weight.tolist(),
            "ln2_bias": self.ln2_bias.tolist(),
            "head_weight": self.head_weight.tolist(),
            "head_bias": self.head_bias.tolist(),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FollowerValueSurfaceArtifact":
        if str(data.get("format")) != FOLLOWER_VALUE_FORMAT:
            raise ValueError(f"unsupported follower value format: {data.get('format')!r}")
        return cls(
            input_dim=int(data["input_dim"]),
            hidden_dim=int(data["hidden_dim"]),
            history_dim=int(data["history_dim"]),
            fc1_weight=np.asarray(data["fc1_weight"], dtype=np.float32),
            fc1_bias=np.asarray(data["fc1_bias"], dtype=np.float32),
            ln1_weight=np.asarray(data["ln1_weight"], dtype=np.float32),
            ln1_bias=np.asarray(data["ln1_bias"], dtype=np.float32),
            fc2_weight=np.asarray(data["fc2_weight"], dtype=np.float32),
            fc2_bias=np.asarray(data["fc2_bias"], dtype=np.float32),
            ln2_weight=np.asarray(data["ln2_weight"], dtype=np.float32),
            ln2_bias=np.asarray(data["ln2_bias"], dtype=np.float32),
            head_weight=np.asarray(data["head_weight"], dtype=np.float32),
            head_bias=np.asarray(data["head_bias"], dtype=np.float32),
            metadata=dict(data.get("metadata") or {}),
        )
