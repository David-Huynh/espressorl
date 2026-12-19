from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from espresso_rl.domain.hydraulic_world_model import (
    WORLD_MODEL_PUCK_LOG_G0_DEFAULT,
    WORLD_MODEL_PUCK_LOG_G0_RANGE,
    WORLD_MODEL_STEP_INPUT_DIM,
    EpisodeTensors,
    HydraulicTrainingEpisode,
    HydraulicWorldModelEvalMetrics,
    build_episode_tensors,
)

CHECKPOINT_FORMAT = "espresso_rl_hydraulic_world_model_v1"
CHECKPOINT_FORMAT_V2 = "espresso_rl_hydraulic_world_model_v2"
_LOG_STD_MIN = -3.0
_LOG_STD_MAX = 1.2


def resolve_torch_device(device_spec: str) -> torch.device:
    spec = (device_spec or "cpu").strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec in {"cpu", "cuda"} or spec.startswith("cuda:"):
        if spec.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("requested CUDA/ROCm device, but torch.cuda.is_available() is False")
        return torch.device(spec)
    raise ValueError(f"unsupported device specification: {device_spec!r}")


@dataclass(frozen=True)
class HydraulicWorldModelConfig:
    """Hyperparameters for the masked recurrent hydraulic + virtual-scale world model / NEUBAY ensemble."""

    hidden_dim: int = 48
    num_layers: int = 1
    ensemble_size: int = 1
    ensemble_pool_size: int | None = None
    epochs: int = 40
    early_stopping_patience: int = 0
    early_stopping_min_rel_delta: float = 0.01
    batch_size: int = 16
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    prior_anchor_weight: float = 1e-3
    use_bootstrap: bool = True
    aleatoric_nll_weight: float = 0.15
    grad_clip_norm: float = 5.0
    scale_modality_dropout_prob: float = 0.5
    pressure_loss_weight: float = 1.0
    pump_flow_loss_weight: float = 1.0
    beverage_flow_loss_weight: float = 1.5
    cumulative_weight_loss_weight: float = 1.25
    terminal_yield_loss_weight: float = 0.15
    rollout_prefix_steps: int = 12
    scheduled_sampling_prob: float = 0.75
    max_episode_steps: int = 240
    dual_limit_physics: bool = True
    causal_puck_permeability: bool = True
    puck_hidden_dim: int = 16
    poroelastic_flow_physics: bool = True
    low_pressure_loss_boost: float = 3.0
    device: str = "cpu"
    seed: int = 17

    def __post_init__(self) -> None:
        if self.hidden_dim < 8 or self.hidden_dim > 512:
            raise ValueError("hidden_dim must be in [8, 512]")
        if self.num_layers not in {1, 2}:
            raise ValueError("num_layers must be 1 or 2")
        if self.ensemble_size < 1 or self.ensemble_size > 256:
            raise ValueError("ensemble_size must be in [1, 256]")
        if self.ensemble_pool_size is not None:
            if self.ensemble_size == 1 and self.ensemble_pool_size != 1:
                raise ValueError("ensemble_pool_size > 1 requires ensemble_size > 1")
            if self.ensemble_pool_size < self.ensemble_size or self.ensemble_pool_size > 256:
                raise ValueError("ensemble_pool_size must be in [ensemble_size, 256]")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be >= 0")
        if not math.isfinite(self.early_stopping_min_rel_delta) or self.early_stopping_min_rel_delta < 0.0:
            raise ValueError("early_stopping_min_rel_delta must be finite and >= 0")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not (0.0 < self.learning_rate <= 1.0):
            raise ValueError("learning_rate must be in (0, 1]")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0")
        if not math.isfinite(self.prior_anchor_weight) or self.prior_anchor_weight < 0.0:
            raise ValueError("prior_anchor_weight must be finite and >= 0")
        if not math.isfinite(self.aleatoric_nll_weight) or self.aleatoric_nll_weight < 0.0:
            raise ValueError("aleatoric_nll_weight must be finite and >= 0")
        if self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be > 0")
        if not (0.0 <= self.scale_modality_dropout_prob <= 1.0):
            raise ValueError("scale_modality_dropout_prob must be in [0, 1]")
        if self.rollout_prefix_steps < 0:
            raise ValueError("rollout_prefix_steps must be >= 0")
        if not math.isfinite(self.scheduled_sampling_prob) or not (0.0 <= self.scheduled_sampling_prob <= 1.0):
            raise ValueError("scheduled_sampling_prob must be in [0, 1]")
        if self.max_episode_steps < 16:
            raise ValueError("max_episode_steps must be >= 16")
        if self.puck_hidden_dim < 4 or self.puck_hidden_dim > 128:
            raise ValueError("puck_hidden_dim must be in [4, 128]")
        if not math.isfinite(self.low_pressure_loss_boost) or self.low_pressure_loss_boost < 1.0 or self.low_pressure_loss_boost > 20.0:
            raise ValueError("low_pressure_loss_boost must be in [1.0, 20.0]")
        if not self.dual_limit_physics and self.poroelastic_flow_physics:
            object.__setattr__(self, "poroelastic_flow_physics", False)
        dev = (self.device or "").strip().lower()
        if dev not in {"cpu", "cuda", "auto"} and not dev.startswith("cuda:"):
            raise ValueError(f"unsupported device: {self.device!r}")
        for name in (
            "pressure_loss_weight",
            "pump_flow_loss_weight",
            "beverage_flow_loss_weight",
            "cumulative_weight_loss_weight",
            "terminal_yield_loss_weight",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")

    @property
    def effective_pool_size(self) -> int:
        return self.ensemble_pool_size if self.ensemble_pool_size is not None else self.ensemble_size

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "ensemble_size": self.ensemble_size,
            "ensemble_pool_size": self.ensemble_pool_size,
            "epochs": self.epochs,
            "early_stopping_patience": self.early_stopping_patience,
            "early_stopping_min_rel_delta": self.early_stopping_min_rel_delta,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "prior_anchor_weight": self.prior_anchor_weight,
            "use_bootstrap": self.use_bootstrap,
            "aleatoric_nll_weight": self.aleatoric_nll_weight,
            "grad_clip_norm": self.grad_clip_norm,
            "scale_modality_dropout_prob": self.scale_modality_dropout_prob,
            "pressure_loss_weight": self.pressure_loss_weight,
            "pump_flow_loss_weight": self.pump_flow_loss_weight,
            "beverage_flow_loss_weight": self.beverage_flow_loss_weight,
            "cumulative_weight_loss_weight": self.cumulative_weight_loss_weight,
            "terminal_yield_loss_weight": self.terminal_yield_loss_weight,
            "rollout_prefix_steps": self.rollout_prefix_steps,
            "scheduled_sampling_prob": self.scheduled_sampling_prob,
            "max_episode_steps": self.max_episode_steps,
            "dual_limit_physics": self.dual_limit_physics,
            "causal_puck_permeability": self.causal_puck_permeability,
            "puck_hidden_dim": self.puck_hidden_dim,
            "poroelastic_flow_physics": self.poroelastic_flow_physics,
            "low_pressure_loss_boost": self.low_pressure_loss_boost,
            "device": self.device,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HydraulicWorldModelConfig":
        if not isinstance(data, dict):
            raise ValueError("config must be a mapping")
        raw_pool = data.get("ensemble_pool_size")
        return cls(
            hidden_dim=int(data.get("hidden_dim", 48)),
            num_layers=int(data.get("num_layers", 1)),
            ensemble_size=int(data.get("ensemble_size", 1)),
            ensemble_pool_size=None if raw_pool is None else int(raw_pool),
            epochs=int(data.get("epochs", 40)),
            early_stopping_patience=int(data.get("early_stopping_patience", 0)),
            early_stopping_min_rel_delta=float(data.get("early_stopping_min_rel_delta", 0.01)),
            batch_size=int(data.get("batch_size", 16)),
            learning_rate=float(data.get("learning_rate", 3e-3)),
            weight_decay=float(data.get("weight_decay", 1e-4)),
            prior_anchor_weight=float(data.get("prior_anchor_weight", 1e-3)),
            use_bootstrap=bool(data.get("use_bootstrap", True)),
            aleatoric_nll_weight=float(data.get("aleatoric_nll_weight", 0.15)),
            grad_clip_norm=float(data.get("grad_clip_norm", 5.0)),
            scale_modality_dropout_prob=float(data.get("scale_modality_dropout_prob", 0.5)),
            pressure_loss_weight=float(data.get("pressure_loss_weight", 1.0)),
            pump_flow_loss_weight=float(data.get("pump_flow_loss_weight", 1.0)),
            beverage_flow_loss_weight=float(data.get("beverage_flow_loss_weight", 1.5)),
            cumulative_weight_loss_weight=float(data.get("cumulative_weight_loss_weight", 1.25)),
            terminal_yield_loss_weight=float(data.get("terminal_yield_loss_weight", 0.15)),
            rollout_prefix_steps=int(data.get("rollout_prefix_steps", 12)),
            scheduled_sampling_prob=float(data.get("scheduled_sampling_prob", 0.75)),
            max_episode_steps=int(data.get("max_episode_steps", 240)),
            dual_limit_physics=bool(data.get("dual_limit_physics", False)),
            causal_puck_permeability=bool(data.get("causal_puck_permeability", False)),
            puck_hidden_dim=int(data.get("puck_hidden_dim", 16)),
            poroelastic_flow_physics=bool(data.get("poroelastic_flow_physics", False)),
            low_pressure_loss_boost=float(data.get("low_pressure_loss_boost", 1.0)),
            device=str(data.get("device", "cpu")),
            seed=int(data.get("seed", 17)),
        )


@dataclass(frozen=True)
class EpisodePrediction:
    """Model predictions over an episode's transitions (length T - 1).

    For ensemble models, point predictions are posterior means across all K members,
    and optional `*_std` fields carry epistemic dispersion across the K members.
    """

    pressure_bar: np.ndarray
    pump_flow_ml_s: np.ndarray
    beverage_flow_g_s: np.ndarray
    integrated_weight_g: np.ndarray
    fused_weight_g: np.ndarray
    pressure_epistemic_std_bar: np.ndarray | None = None
    integrated_weight_epistemic_std_g: np.ndarray | None = None


@dataclass(frozen=True)
class EnsembleRolloutResult:
    """Full-shot autoregressive rollout trajectories across all K ensemble members.

    Shapes: (K, B, T) float32 tensors on the model's device.
    """

    pressure_bar: torch.Tensor
    pump_flow_ml_s: torch.Tensor
    beverage_flow_g_s: torch.Tensor
    integrated_weight_g: torch.Tensor
    aleatoric_pressure_std_bar: torch.Tensor
    aleatoric_bev_flow_std_g_s: torch.Tensor


class MaskedHydraulicGRUWorldModel(nn.Module):
    """Single-model self-supervised hydraulic dynamics & virtual-scale world model (v1)."""

    def __init__(self, hidden_dim: int = 48, num_layers: int = 1) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.ensemble_size = 1
        self.input_proj = nn.Sequential(
            nn.Linear(WORLD_MODEL_STEP_INPUT_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_dim, 3)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        dt_s: float = 0.25,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.input_proj(inputs)
        gru_out, next_hidden = self.gru(emb, hidden)
        raw = self.head(gru_out)

        prev_pressure = inputs[..., 0] * 10.0
        valve_next = torch.clamp(inputs[..., 6], 0.0, 1.0)
        scale_in_mask = torch.clamp(inputs[..., 9], 0.0, 1.0)
        prev_obs_weight = inputs[..., 10] * 50.0

        pred_pressure = torch.clamp(prev_pressure + raw[..., 0] * 2.0, 0.0, 15.0)
        pred_pump_flow = F.softplus(raw[..., 1]) * valve_next
        pred_bev_flow = F.softplus(raw[..., 2] - 0.5) * valve_next

        delta_w = pred_bev_flow * float(dt_s)
        integrated_weight = torch.cumsum(delta_w, dim=1)
        fused_weight = scale_in_mask * (prev_obs_weight + delta_w) + (1.0 - scale_in_mask) * integrated_weight
        return (
            pred_pressure,
            pred_pump_flow,
            pred_bev_flow,
            integrated_weight,
            fused_weight,
            next_hidden,
        )


class VectorizedHydraulicGRUEnsemble(nn.Module):
    """NEUBAY-style vectorized K-member Anchored-MAP GRU Hydraulic World Model Ensemble.

    All K members execute in parallel via batched 3D `torch.bmm` kernels (mapping directly to
    hipBLAS / cuBLAS strided batched GEMM on GPU and batched BLAS on CPU — zero Python loop over K).
    Supports both teacher-forced training `(B, T, 14)` and closed-loop per-member autoregressive
    rollouts `(K, B, T, 14)` for Step 3 NEUBAY offline RL.
    """

    def __init__(
        self,
        ensemble_size: int = 100,
        hidden_dim: int = 32,
        num_layers: int = 1,
        *,
        dual_limit_physics: bool = True,
        causal_puck_permeability: bool = True,
        puck_hidden_dim: int = 16,
        poroelastic_flow_physics: bool = True,
    ) -> None:
        super().__init__()
        if ensemble_size < 1:
            raise ValueError("ensemble_size must be >= 1")
        if num_layers not in {1, 2}:
            raise ValueError("num_layers must be 1 or 2")
        if puck_hidden_dim < 4 or puck_hidden_dim > 128:
            raise ValueError("puck_hidden_dim must be in [4, 128]")
        self.ensemble_size = ensemble_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dual_limit_physics = bool(dual_limit_physics)
        self.causal_puck_permeability = bool(causal_puck_permeability)
        self.puck_hidden_dim = int(puck_hidden_dim)
        self.poroelastic_flow_physics = bool(poroelastic_flow_physics and self.dual_limit_physics)
        self.head_out_dim = 10 if self.dual_limit_physics else 9

        k = ensemble_size
        h = hidden_dim
        f_in = WORLD_MODEL_STEP_INPUT_DIM + (1 if self.causal_puck_permeability else 0)

        in_scale = 1.0 / math.sqrt(float(f_in))
        self.in_weight = nn.Parameter(torch.empty(k, f_in, h).uniform_(-in_scale, in_scale))
        self.in_bias = nn.Parameter(torch.zeros(k, h))
        self.ln_weight = nn.Parameter(torch.ones(k, h))
        self.ln_bias = nn.Parameter(torch.zeros(k, h))

        gru_scale = 1.0 / math.sqrt(float(h))
        self.gru_w_ih = nn.ParameterList()
        self.gru_b_ih = nn.ParameterList()
        self.gru_w_hh = nn.ParameterList()
        self.gru_b_hh = nn.ParameterList()
        for _ in range(num_layers):
            self.gru_w_ih.append(nn.Parameter(torch.empty(k, h, 3 * h).uniform_(-gru_scale, gru_scale)))
            self.gru_b_ih.append(nn.Parameter(torch.zeros(k, 3 * h)))
            self.gru_w_hh.append(nn.Parameter(torch.empty(k, h, 3 * h).uniform_(-gru_scale, gru_scale)))
            self.gru_b_hh.append(nn.Parameter(torch.zeros(k, 3 * h)))

        head_scale = 1.0 / math.sqrt(float(h))
        # Outputs (9 legacy, 10 dual-limit):
        # [dp_res, alpha_ctrl_logit, raw_gp, raw_gb, log_std_p, log_std_qp, log_std_qb, raw_qfill, raw_dq_flow (, raw_c_pass)]
        self.head_weight = nn.Parameter(torch.empty(k, h, self.head_out_dim).uniform_(-head_scale, head_scale))
        head_bias = torch.zeros(k, self.head_out_dim)
        head_bias[:, 1] = -1.5   # initial setpoint relaxation gain ~0.18 when control mode active
        head_bias[:, 2] = -0.5   # initial Darcy pump conductance (legacy path)
        head_bias[:, 3] = -1.0   # initial Darcy beverage conductance (legacy path)
        head_bias[:, 4:7] = -0.5  # moderate initial aleatoric log-std (~0.6 physical units)
        if self.dual_limit_physics:
            head_bias[:, 9] = 0.0  # sigmoid(0 - 1.5) ~ 0.18 initial saturated mass-continuity pass-through
        self.head_bias = nn.Parameter(head_bias)

        # Causal G_0-pinned puck-permeability sub-network: takes ONLY [log_G0, wp/60, dose_norm, temp_norm]
        # with ZERO pressure/flow command or mode inputs, structurally enforcing dQ_bev/dP > 0 on fixed pucks.
        if self.causal_puck_permeability:
            p_h = self.puck_hidden_dim
            p1_scale = 1.0 / math.sqrt(4.0)
            p2_scale = 1.0 / math.sqrt(float(p_h))
            self.puck_w1_weight = nn.Parameter(torch.empty(k, 4, p_h).uniform_(-p1_scale, p1_scale))
            self.puck_b1 = nn.Parameter(torch.zeros(k, p_h))
            self.puck_w2_weight = nn.Parameter(torch.empty(k, p_h, 4).uniform_(-p2_scale, p2_scale))
            puck_b2 = torch.zeros(k, 4)
            puck_b2[:, 0] = 0.0  # wet_bev_logit
            puck_b2[:, 1] = 0.0  # erode_bev_raw -> exp(0) = 1.0x
            puck_b2[:, 2] = 1.0  # wet_pump_logit
            puck_b2[:, 3] = 0.0  # erode_pump_raw -> exp(0) = 1.0x
            self.puck_b2 = nn.Parameter(puck_b2)

        # Learned per-member poroelastic coffee-bed compaction parameters (v4):
        # [raw_gamma -> (0, 0.065)/bar, raw_p_knee -> [3.0, 7.0] bar] (Waszkiewicz et al., Phys. Fluids 2026).
        if self.poroelastic_flow_physics:
            self.puck_comp_raw = nn.Parameter(torch.empty(k, 2).uniform_(-0.25, 0.25))

        # Persistent post-hoc validation calibration multipliers for 1-step & rollout 95% intervals.
        self.register_buffer("cal_1step_p_scale", torch.ones(1, dtype=torch.float32), persistent=True)
        self.register_buffer("cal_rollout_p_scale", torch.ones(1, dtype=torch.float32), persistent=True)

        # Register frozen NEUBAY / Pearce-et-al. random prior anchors for weight tensors.
        self._anchor_pairs: list[tuple[str, str]] = []
        self._register_prior_anchors()

    def _register_prior_anchors(self) -> None:
        self._anchor_pairs.clear()
        for name, param in list(self.named_parameters()):
            if "weight" not in name or name == "ln_weight":
                continue
            buf_name = "anchor_" + name.replace(".", "_")
            self.register_buffer(buf_name, param.detach().clone(), persistent=False)
            self._anchor_pairs.append((name, buf_name))

    def refresh_prior_anchors(self) -> None:
        """Snapshot current parameter values as frozen Anchored-MAP prior centers."""
        param_map = dict(self.named_parameters())
        for p_name, b_name in self._anchor_pairs:
            getattr(self, b_name).copy_(param_map[p_name].detach())

    @torch.no_grad()
    def select_members(self, indices: Sequence[int] | np.ndarray) -> "VectorizedHydraulicGRUEnsemble":
        """Return a new ensemble sliced to the requested unique member indices (e.g. top 100 of 128)."""
        idx_list = [int(i) for i in indices]
        if not idx_list:
            raise ValueError("indices must be non-empty")
        if len(set(idx_list)) != len(idx_list):
            raise ValueError("indices must be unique")
        if any(i < 0 or i >= self.ensemble_size for i in idx_list):
            raise ValueError(f"member index out of range [0, {self.ensemble_size})")

        device = self.in_weight.device
        dtype = self.in_weight.dtype
        idx_t = torch.tensor(idx_list, dtype=torch.long, device=device)

        selected = VectorizedHydraulicGRUEnsemble(
            ensemble_size=len(idx_list),
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dual_limit_physics=self.dual_limit_physics,
            causal_puck_permeability=self.causal_puck_permeability,
            puck_hidden_dim=self.puck_hidden_dim,
            poroelastic_flow_physics=self.poroelastic_flow_physics,
        ).to(device=device, dtype=dtype)

        src_params = dict(self.named_parameters())
        dst_params = dict(selected.named_parameters())
        for name, dst_p in dst_params.items():
            dst_p.copy_(src_params[name].index_select(0, idx_t))
        for _p_name, b_name in self._anchor_pairs:
            getattr(selected, b_name).copy_(getattr(self, b_name).index_select(0, idx_t))
        selected.cal_1step_p_scale.copy_(self.cal_1step_p_scale)
        selected.cal_rollout_p_scale.copy_(self.cal_rollout_p_scale)
        selected.train(self.training)
        return selected

    def anchored_prior_loss_per_member(self) -> torch.Tensor:
        """Return (K,) mean squared distance from each member's frozen random prior anchor."""
        param_map = dict(self.named_parameters())
        acc = torch.zeros(self.ensemble_size, device=self.in_weight.device, dtype=self.in_weight.dtype)
        total_elems = 0
        for p_name, b_name in self._anchor_pairs:
            p = param_map[p_name]
            anc = getattr(self, b_name)
            diff2 = (p - anc) ** 2
            per_k = diff2.reshape(self.ensemble_size, -1).sum(dim=-1)
            acc = acc + per_k
            total_elems += diff2[0].numel()
        return acc / max(float(total_elems), 1.0)

    def _step_gru(
        self,
        cur: torch.Tensor,
        hidden: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run vectorized multi-layer GRU over cur of shape (K, B, T, H)."""
        k, b, t_len, h = cur.shape
        next_hiddens: list[torch.Tensor] = []

        for layer_idx in range(self.num_layers):
            w_ih = self.gru_w_ih[layer_idx]
            b_ih = self.gru_b_ih[layer_idx]
            w_hh = self.gru_w_hh[layer_idx]
            b_hh = self.gru_b_hh[layer_idx]

            # Precompute input-to-hidden gates across ALL timesteps in one fused batched GEMM.
            gi = torch.baddbmm(
                b_ih.view(k, 1, 3 * h).expand(k, b * t_len, 3 * h),
                cur.reshape(k, b * t_len, h),
                w_ih,
            ).view(k, b, t_len, 3 * h)

            h_t = (
                torch.zeros((k, b, h), device=cur.device, dtype=cur.dtype)
                if hidden is None
                else hidden[layer_idx]
            )
            b_hh_r, b_hh_z, b_hh_n = b_hh.unsqueeze(1).chunk(3, dim=-1)
            if t_len == 1:
                gi_r, gi_z, gi_n = gi[:, :, 0, :].chunk(3, dim=-1)
                gh_r, gh_z, gh_n = torch.bmm(h_t, w_hh).chunk(3, dim=-1)
                r = torch.sigmoid(gi_r + gh_r + b_hh_r)
                z = torch.sigmoid(gi_z + gh_z + b_hh_z)
                n = torch.tanh(gi_n + r * (gh_n + b_hh_n))
                h_t = (1.0 - z) * n + z * h_t
                cur = h_t.unsqueeze(2)
            else:
                # Unbind along time once before the loop so backward uses a single stack instead of
                # 3*T SelectBackward0 zero-buffer allocations (11x faster backward on GPU).
                gi_steps = gi.permute(2, 0, 1, 3).contiguous().unbind(0)
                outs_list: list[torch.Tensor] = []
                for gi_step in gi_steps:
                    gi_r, gi_z, gi_n = gi_step.chunk(3, dim=-1)
                    gh_r, gh_z, gh_n = torch.bmm(h_t, w_hh).chunk(3, dim=-1)
                    r = torch.sigmoid(gi_r + gh_r + b_hh_r)
                    z = torch.sigmoid(gi_z + gh_z + b_hh_z)
                    n = torch.tanh(gi_n + r * (gh_n + b_hh_n))
                    h_t = (1.0 - z) * n + z * h_t
                    outs_list.append(h_t)
                cur = torch.stack(outs_list, dim=2)
            next_hiddens.append(h_t)

        return cur, next_hiddens

    def _resolve_puck_log_g0(
        self,
        puck_log_g0: torch.Tensor | float | None,
        *,
        k: int,
        b: int,
        t_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Broadcast and clamp per-episode static puck `log(G_0)` to shape `(K, B, T)`."""
        lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
        if puck_log_g0 is None:
            return torch.full((k, b, t_len), float(WORLD_MODEL_PUCK_LOG_G0_DEFAULT), device=device, dtype=dtype)
        if not isinstance(puck_log_g0, torch.Tensor):
            val = float(puck_log_g0)
            if not math.isfinite(val):
                raise ValueError("puck_log_g0 must be finite")
            return torch.full((k, b, t_len), float(max(lo_g, min(hi_g, val))), device=device, dtype=dtype)
        g0 = puck_log_g0.to(device=device, dtype=dtype)
        if not bool(torch.isfinite(g0).all().item()):
            raise ValueError("puck_log_g0 must be finite")
        g0 = torch.clamp(g0, float(lo_g), float(hi_g))
        if g0.ndim == 0:
            return g0.view(1, 1, 1).expand(k, b, t_len)
        if g0.ndim == 1:
            if g0.shape[0] != b:
                raise ValueError(f"expected puck_log_g0 shape ({b},), got {tuple(g0.shape)}")
            return g0.view(1, b, 1).expand(k, b, t_len)
        if g0.ndim == 2:
            if g0.shape == (b, 1):
                return g0.view(1, b, 1).expand(k, b, t_len)
            if g0.shape == (k, b):
                return g0.unsqueeze(-1).expand(k, b, t_len)
            raise ValueError(f"unsupported 2D puck_log_g0 shape {tuple(g0.shape)}")
        if g0.ndim == 3 and g0.shape[0] == k and g0.shape[1] == b and g0.shape[2] in {1, t_len}:
            return g0.expand(k, b, t_len)
        raise ValueError(f"unsupported puck_log_g0 shape {tuple(g0.shape)}")

    def _eval_puck_conductance(
        self,
        log_g0: torch.Tensor,
        wp_norm: torch.Tensor,
        dose_norm: torch.Tensor,
        temp_norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Causal puck-permeability sub-network `(log_G0, wp/60, dose, temp) -> (g_pump, g_bev)`."""
        u_puck = torch.stack((log_g0, torch.clamp(wp_norm, 0.0, 8.5), dose_norm, temp_norm), dim=-1)
        k, b, t_len, _ = u_puck.shape
        h1 = F.silu(
            torch.bmm(u_puck.reshape(k, b * t_len, 4), self.puck_w1_weight)
            + self.puck_b1.unsqueeze(1)
        )
        p_raw = (torch.bmm(h1, self.puck_w2_weight) + self.puck_b2.unsqueeze(1)).view(k, b, t_len, 4)
        base_g = torch.exp(log_g0)
        g_bev = base_g * torch.sigmoid(p_raw[..., 0]) * torch.exp(0.65 * torch.tanh(p_raw[..., 1]))
        g_pump = base_g * torch.sigmoid(p_raw[..., 2]) * torch.exp(0.65 * torch.tanh(p_raw[..., 3]))
        return g_pump, g_bev

    def _poroelastic_params(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-member poroelastic compaction `(gamma_k, p_knee_k)` of shape `(K,)`.

        `gamma_k` is bounded in `(0, 0.065) / bar` and `p_knee_k` in `[3.0, 7.0] bar`,
        reproducing the ~4.5-6 bar flow plateau while preserving fixed-puck Darcy monotonicity.
        """
        gamma_k = 0.065 * torch.sigmoid(self.puck_comp_raw[:, 0])
        p_knee_k = 3.0 + 4.0 * torch.sigmoid(self.puck_comp_raw[:, 1])
        return gamma_k, p_knee_k

    @staticmethod
    def _causal_compaction_pressure(prev_pressure: torch.Tensor) -> torch.Tensor:
        """Exact vectorized causal peak-pressure compaction ratchet along the last dimension.

        Computes `p_comp[t] = max(0.992 * p_comp[t - 1], max(prev_pressure[t], 0.0))` in O(1)
        Python steps with exact parity to step-by-step autoregressive rollouts.
        """
        p_pos = torch.clamp(prev_pressure, min=0.0)
        t_len = int(p_pos.shape[-1])
        if t_len <= 1:
            return p_pos
        t_idx = torch.arange(t_len, device=p_pos.device, dtype=torch.float32)
        decay = torch.pow(torch.tensor(0.992, device=p_pos.device, dtype=torch.float32), t_idx)
        inv_decay = torch.pow(torch.tensor(1.0 / 0.992, device=p_pos.device, dtype=torch.float32), t_idx)
        scaled = p_pos.to(torch.float32) * inv_decay
        running_max = torch.cummax(scaled, dim=-1).values
        return (running_max * decay).to(prev_pressure.dtype)

    def _decode_physics(
        self,
        x: torch.Tensor,
        raw: torch.Tensor,
        *,
        dt_s: float,
        log_g0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        prev_pressure = x[..., 0] * 10.0
        pressure_target_next = x[..., 1] * 10.0
        prev_pump_flow = x[..., 2] * 6.0
        pump_flow_target_next = x[..., 3] * 6.0
        water_pumped_ml = torch.clamp(x[..., 4] * 60.0, min=0.0)
        valve_next = torch.clamp(x[..., 6], 0.0, 1.0)
        mode_pressure_next = torch.clamp(x[..., 7], 0.0, 1.0)
        mode_flow_next = torch.clamp(x[..., 8], 0.0, 1.0)
        scale_in_mask = torch.clamp(x[..., 9], 0.0, 1.0)
        prev_obs_weight = x[..., 10] * 50.0

        # 1. Dual-regime gray-box hydraulics:
        #    - Pressure-mode relaxes causally toward P_target; flow obeys Darcy conductance + headspace fill.
        #    - Flow-mode relaxes pump flow causally toward Q_target; pressure evolves smoothly via GRU puck dynamics.
        alpha_ctrl = torch.sigmoid(raw[..., 1])
        headspace_gate = torch.exp(-water_pumped_ml * (0.08 if self.poroelastic_flow_physics else 0.05))
        if self.causal_puck_permeability:
            assert log_g0 is not None
            g_pump, g_bev = self._eval_puck_conductance(log_g0, x[..., 4], x[..., 13], x[..., 5])
        else:
            g_pump = F.softplus(raw[..., 2])
            g_bev = F.softplus(raw[..., 3])
        q_fill = F.softplus(raw[..., 7]) * headspace_gate
        sat_gate = 1.0 - headspace_gate

        if self.poroelastic_flow_physics:
            # v4.2 Physics: Poroelastic bed compaction + Darcy-coupled Flow-Mode backpressure +
            # bounded-steady-state Flow-Mode PID tracking + asymmetric upward pressure ceiling
            # (preserving dry-fill/coarse-puck shortfalls and handling unset Ptgt==0 logs cleanly).
            gamma_k, p_knee_k = self._poroelastic_params()
            p_comp = self._causal_compaction_pressure(prev_pressure)
            comp_factor = torch.exp(-gamma_k.view(-1, 1, 1) * F.softplus(p_comp - p_knee_k.view(-1, 1, 1)))
            g_pump_eff = g_pump * comp_factor
            g_bev_eff = g_bev * comp_factor

            has_q_cap = (pump_flow_target_next > 0.1).to(raw.dtype)
            has_p_cap_bool = pressure_target_next > 0.1
            has_p_cap = has_p_cap_bool.to(raw.dtype)
            q_puck_req = torch.clamp(pump_flow_target_next - q_fill.detach() * 0.8, min=0.0)
            y_q = torch.clamp(q_puck_req / torch.clamp(g_pump_eff.detach(), min=0.15), min=0.0, max=6.0)
            p_eq_q = torch.clamp(0.5 * (y_q * y_q + y_q * torch.sqrt(y_q * y_q + 4.0)), 0.0, 15.0)

            pm_has_target = mode_pressure_next * torch.clamp(has_p_cap + has_q_cap, 0.0, 1.0)
            pm_ctrl = pm_has_target * valve_next
            fm_ctrl = mode_flow_next * valve_next
            active_ctrl = torch.clamp(pm_ctrl + fm_ctrl, 0.0, 1.0)

            q_cap_sat = has_q_cap * sat_gate
            p_tgt_pm_with_p = (1.0 - q_cap_sat) * pressure_target_next + q_cap_sat * torch.minimum(
                pressure_target_next, p_eq_q
            )
            p_flow_raw = sat_gate * p_eq_q
            p_tgt_pm = torch.where(has_p_cap_bool, p_tgt_pm_with_p, p_flow_raw)
            p_tgt_fm = torch.where(has_p_cap_bool, torch.minimum(p_flow_raw, pressure_target_next), p_flow_raw)

            raw_p_tanh = torch.tanh(raw[..., 0])
            p_tgt_fm_biased = torch.clamp(p_tgt_fm + 2.5 * raw_p_tanh, 0.0, 15.0)
            p_step_pm = alpha_ctrl * (p_tgt_pm - prev_pressure) + 0.65 * raw_p_tanh
            p_step_fm = (0.08 + 0.65 * alpha_ctrl) * (p_tgt_fm_biased - prev_pressure)
            p_free = torch.clamp(
                prev_pressure + pm_ctrl * p_step_pm + fm_ctrl * p_step_fm + (1.0 - active_ctrl) * (2.0 * raw_p_tanh),
                0.0,
                15.0,
            )
            ceil_gate = active_ctrl * has_p_cap
            p_ceil = torch.maximum(prev_pressure, pressure_target_next + 0.35)
            pred_pressure = torch.clamp(
                p_free - ceil_gate * F.softplus((p_free - p_ceil) * 3.0) * (1.0 / 3.0),
                0.0,
                15.0,
            )

            p_for_drive = pred_pressure.detach()
            p_drive = p_for_drive * torch.rsqrt(p_for_drive + 1.0)
            q_darcy_pump = g_pump_eff * p_drive + q_fill
            q_darcy_pump = torch.clamp(
                q_darcy_pump - has_q_cap * F.softplus((q_darcy_pump - pump_flow_target_next) * 2.0) * 0.5,
                0.0,
                15.0,
            )
            alpha_q = 0.25 + 0.60 * torch.sigmoid(raw[..., 1] + 1.0)
            q_target_eff = torch.clamp(pump_flow_target_next + 0.35 * torch.tanh(raw[..., 8]), 0.0, 15.0)
            q_flow_track = prev_pump_flow + alpha_q * (q_target_eff - prev_pump_flow)
            p_ceil_drive = (pressure_target_next + 0.5) * torch.rsqrt(pressure_target_next + 1.5)
            q_max_pceil = g_pump_eff.detach() * p_ceil_drive + q_fill.detach() + 0.15
            q_flow_ctrl = torch.clamp(
                q_flow_track - (has_p_cap * sat_gate) * F.softplus((q_flow_track - q_max_pceil) * 2.5) * 0.4,
                0.0,
                15.0,
            )
            pred_pump_flow = ((1.0 - mode_flow_next) * q_darcy_pump + mode_flow_next * q_flow_ctrl) * valve_next

            non_p_mode = 1.0 - mode_pressure_next
            c_pass = torch.sigmoid(raw[..., 9] - 1.5)
            qp_det = pred_pump_flow.detach()
            raw_bev_flow = torch.clamp(
                (g_bev_eff * p_drive + non_p_mode * (c_pass * sat_gate * qp_det)) * valve_next,
                0.0,
                15.0,
            )
            q_darcy_only = torch.clamp(torch.clamp(g_pump_eff.detach() * p_drive, 0.0, 15.0), min=0.05)
            q_p_for_puck = torch.clamp(qp_det - q_fill.detach() * 0.5, min=0.0)
            cap_scale = torch.clamp(q_p_for_puck / q_darcy_only, 0.0, 1.0)
            pm_cap_gate = mode_pressure_next * has_q_cap * sat_gate
            pm_scale = (1.0 - pm_cap_gate) + pm_cap_gate * cap_scale
            dp_neg = torch.clamp(prev_pressure - p_for_drive, min=0.0)
            sat_max_qb = (qp_det * 1.10 + 0.15 * dp_neg + 0.05) * valve_next
            pred_bev_flow = torch.minimum(raw_bev_flow * pm_scale, sat_max_qb)
        else:
            q_flow_ctrl = torch.clamp(
                prev_pump_flow + alpha_ctrl * (pump_flow_target_next - prev_pump_flow) + raw[..., 8] * 1.5,
                0.0,
                15.0,
            )

            alpha_p = alpha_ctrl * mode_pressure_next * valve_next
            if self.dual_limit_physics:
                has_q_cap = (pump_flow_target_next > 0.1).to(raw.dtype)
                has_p_cap = (pressure_target_next > 0.1).to(raw.dtype)
                # In Pressure Mode with an active flow cap, once saturated (sat_gate -> 1), pressure relaxes
                # toward Darcy equilibrium P_eq where g_pump * phi(P_eq) == Q_cap (prevents Q_bev > Q_pump exploit).
                y_cap = torch.clamp((pump_flow_target_next + 0.25) / torch.clamp(g_pump.detach(), min=0.05), min=0.0, max=6.0)
                p_eq_cap = torch.clamp(0.5 * (y_cap * y_cap + y_cap * torch.sqrt(y_cap * y_cap + 4.0)), 0.0, 15.0)
                p_cap_eff = (1.0 - has_q_cap * sat_gate) * pressure_target_next + (
                    has_q_cap * sat_gate
                ) * torch.minimum(pressure_target_next, p_eq_cap)
                p_free = torch.clamp(prev_pressure + alpha_p * (p_cap_eff - prev_pressure) + raw[..., 0] * 2.0, 0.0, 15.0)
                # In Flow Mode, enforce active pressure ceiling smoothly when a pressure limit (> 0.1 bar) is set.
                pred_pressure = torch.clamp(
                    p_free - (mode_flow_next * has_p_cap) * F.softplus((p_free - pressure_target_next) * 2.0) * 0.5,
                    0.0,
                    15.0,
                )
            else:
                pred_pressure = torch.clamp(
                    prev_pressure + alpha_p * (pressure_target_next - prev_pressure) + raw[..., 0] * 2.0,
                    0.0,
                    15.0,
                )

            # 2. Structural Darcy-Forchheimer forward flow: phi(P) = P / sqrt(P + 1), strictly increasing in P >= 0.
            # Detach pred_pressure in the flow drive during training so noisy scale/weight gradients never
            # pull pressure predictions off-target (forward & closed-loop rollout physics stay 100% coupled).
            p_for_drive = pred_pressure.detach()
            p_drive = p_for_drive * torch.rsqrt(p_for_drive + 1.0)

            q_darcy_pump = g_pump * p_drive + q_fill
            if self.dual_limit_physics:
                has_q_cap = (pump_flow_target_next > 0.1).to(raw.dtype)
                q_darcy_pump = torch.clamp(
                    q_darcy_pump - has_q_cap * F.softplus((q_darcy_pump - pump_flow_target_next) * 2.0) * 0.5,
                    0.0,
                    15.0,
                )
            else:
                q_darcy_pump = torch.clamp(q_darcy_pump, 0.0, 15.0)
            pred_pump_flow = ((1.0 - mode_flow_next) * q_darcy_pump + mode_flow_next * q_flow_ctrl) * valve_next

            if self.dual_limit_physics:
                # Mode-separated mass-continuity beverage flow:
                # - Pressure Mode: purely monotonic Darcy `g_bev * p_drive`, scaled down proportionally when an active
                #   flow cap throttles `pred_pump_flow` below unconstrained Darcy flow, and capped by incompressible
                #   mass continuity `Q_bev <= 1.10 * Q_pump + transient decompression`.
                # - Flow & Zero-Pressure Modes: adds saturated pump-to-beverage continuity gated by `sat_gate`.
                non_p_mode = 1.0 - mode_pressure_next
                c_pass = torch.sigmoid(raw[..., 9] - 1.5)
                qp_det = pred_pump_flow.detach()
                raw_bev_flow = torch.clamp(
                    (g_bev * p_drive + non_p_mode * (c_pass * sat_gate * qp_det)) * valve_next,
                    0.0,
                    15.0,
                )
                q_darcy_only = torch.clamp(torch.clamp(g_pump.detach() * p_drive, 0.0, 15.0), min=0.05)
                q_p_for_puck = torch.clamp(qp_det - q_fill.detach() * 0.5, min=0.0)
                cap_scale = torch.clamp(q_p_for_puck / q_darcy_only, 0.0, 1.0)
                pm_cap_gate = mode_pressure_next * has_q_cap * sat_gate
                pm_scale = (1.0 - pm_cap_gate) + pm_cap_gate * cap_scale
                dp_neg = torch.clamp(prev_pressure - p_for_drive, min=0.0)
                sat_max_qb = (qp_det * 1.10 + 0.15 * dp_neg + 0.05) * valve_next
                pred_bev_flow = torch.minimum(raw_bev_flow * pm_scale, sat_max_qb)
            else:
                pred_bev_flow = g_bev * p_drive * valve_next
                if self.causal_puck_permeability:
                    pred_bev_flow = torch.clamp(pred_bev_flow, 0.0, 15.0)

        std_pressure = torch.exp(torch.clamp(raw[..., 4], _LOG_STD_MIN, _LOG_STD_MAX))
        std_pump_flow = torch.exp(torch.clamp(raw[..., 5], _LOG_STD_MIN, _LOG_STD_MAX))
        std_bev_flow = torch.exp(torch.clamp(raw[..., 6], _LOG_STD_MIN, _LOG_STD_MAX))

        delta_w = pred_bev_flow * float(dt_s)
        integrated_weight = torch.cumsum(delta_w, dim=2)
        fused_weight = scale_in_mask * (prev_obs_weight + delta_w) + (1.0 - scale_in_mask) * integrated_weight
        return (
            pred_pressure,
            pred_pump_flow,
            pred_bev_flow,
            integrated_weight,
            fused_weight,
            std_pressure,
            std_pump_flow,
            std_bev_flow,
        )

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        dt_s: float = 0.25,
        hidden: list[torch.Tensor] | None = None,
        puck_log_g0: torch.Tensor | float | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
    ]:
        """Vectorized ensemble forward pass.

        Args:
            inputs: shape `(B, T, 14)` (broadcast across K) or `(K, B, T, 14)` (per-member states).
            puck_log_g0: optional per-episode static `log(G_0)` (shape `(B,)`, `(K, B)`, or scalar)
                used when `causal_puck_permeability=True`.
        Returns:
            `(pred_p, pred_qp, pred_qb, integ_w, fused_w, std_p, std_qp, std_qb, next_hidden)`
            each tensor with shape `(K, B, T)`.
        """
        k = self.ensemble_size
        h = self.hidden_dim
        if inputs.ndim == 3:
            b, t_len, f_in = inputs.shape
            x = inputs.unsqueeze(0).expand(k, b, t_len, f_in)
        elif inputs.ndim == 4:
            if inputs.shape[0] != k:
                raise ValueError(f"expected leading ensemble dim {k}, got {inputs.shape[0]}")
            _, b, t_len, f_in = inputs.shape
            x = inputs
        else:
            raise ValueError(f"inputs must be 3D or 4D, got shape {tuple(inputs.shape)}")

        if self.causal_puck_permeability:
            log_g0: torch.Tensor | None = self._resolve_puck_log_g0(
                puck_log_g0,
                k=k,
                b=b,
                t_len=t_len,
                device=x.device,
                dtype=x.dtype,
            )
            x_gru = torch.cat((x, log_g0.unsqueeze(-1)), dim=-1)
            x_flat = x_gru.reshape(k, b * t_len, f_in + 1)
        else:
            log_g0 = None
            x_flat = x.reshape(k, b * t_len, f_in)

        proj = torch.bmm(x_flat, self.in_weight).view(k, b, t_len, h) + self.in_bias.view(k, 1, 1, h)
        mean = proj.mean(dim=-1, keepdim=True)
        var = proj.var(dim=-1, unbiased=False, keepdim=True)
        normed = ((proj - mean) / torch.sqrt(var + 1e-5)) * self.ln_weight.view(k, 1, 1, h) + self.ln_bias.view(
            k, 1, 1, h
        )
        emb = F.silu(normed)

        gru_out, next_hidden = self._step_gru(emb, hidden)
        hd = self.head_out_dim
        raw = torch.bmm(gru_out.reshape(k, b * t_len, h), self.head_weight).view(k, b, t_len, hd) + self.head_bias.view(
            k, 1, 1, hd
        )

        (
            pred_pressure,
            pred_pump_flow,
            pred_bev_flow,
            integrated_weight,
            fused_weight,
            std_pressure,
            std_pump_flow,
            std_bev_flow,
        ) = self._decode_physics(x, raw, dt_s=dt_s, log_g0=log_g0)
        return (
            pred_pressure,
            pred_pump_flow,
            pred_bev_flow,
            integrated_weight,
            fused_weight,
            std_pressure,
            std_pump_flow,
            std_bev_flow,
            next_hidden,
        )

    def forward_pushforward_rollout(
        self,
        inputs: torch.Tensor,
        *,
        dt_s: float = 0.25,
        prefix_steps: int = 8,
        puck_log_g0: torch.Tensor | float | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[torch.Tensor],
    ]:
        """Differentiable pushforward scheduled-sampling forward pass for training.

        First generates detached per-member closed-loop rollout state inputs `(K, B, T, 14)`
        (using actual telemetry for `t < prefix_steps` and each member's own predicted
        `(P, Q_pump, water_pumped)` for `t >= prefix_steps`), then runs one fast vectorized
        differentiable `forward(x_rollout)` pass! This trains all K members directly on their
        own multi-step closed-loop distribution with zero exploding-BPTT instability.
        """
        with torch.no_grad():
            roll = self.rollout_autoregressive(
                inputs,
                dt_s=dt_s,
                prefix_steps=prefix_steps,
                mask_scale_inputs=False,
                puck_log_g0=puck_log_g0,
            )
            k = self.ensemble_size
            b, t_len, f_in = inputs.shape
            x_pf = inputs.unsqueeze(0).expand(k, b, t_len, f_in).clone()
            eff_prefix = max(1, min(prefix_steps, t_len))
            if eff_prefix < t_len:
                # Shift predictions by 1 step: step t receives step t-1's predicted (P, Q_pump, water_pumped).
                x_pf[:, :, eff_prefix:, 0] = roll.pressure_bar[:, :, eff_prefix - 1 : t_len - 1] / 10.0
                x_pf[:, :, eff_prefix:, 2] = roll.pump_flow_ml_s[:, :, eff_prefix - 1 : t_len - 1] / 6.0
                # Reconstruct cumulative predicted water_pumped starting from prefix boundary.
                wp_base = inputs[:, eff_prefix - 1, 4].view(1, b, 1) * 60.0
                wp_inc = torch.cumsum(roll.pump_flow_ml_s[:, :, eff_prefix - 1 : t_len - 1] * float(dt_s), dim=2)
                x_pf[:, :, eff_prefix:, 4] = torch.clamp((wp_base + wp_inc) / 60.0, 0.0, 8.5)
                # Hide scale inputs during autoregressive rollout tail so virtual-scale also trains on drifted inputs.
                x_pf[:, :, eff_prefix:, 9] = 0.0
                x_pf[:, :, eff_prefix:, 10] = 0.0
                x_pf[:, :, eff_prefix:, 11] = 0.0

        return self.forward(x_pf, dt_s=dt_s, puck_log_g0=puck_log_g0)

    @torch.no_grad()
    def rollout_autoregressive(
        self,
        inputs: torch.Tensor,
        *,
        dt_s: float = 0.25,
        prefix_steps: int = 12,
        mask_scale_inputs: bool = True,
        puck_log_g0: torch.Tensor | float | None = None,
    ) -> EnsembleRolloutResult:
        """Full-shot closed-loop autoregressive rollout across all K ensemble members.

        For `t < prefix_steps`, feeds observed prefix `(P, Q_pump, water_pumped)` so each member's
        GRU hidden state infers the puck's latent hydraulic state.
        For `t >= prefix_steps`, feeds each member's own predicted `(P, Q_pump, water_pumped)` back
        in while keeping the episode's control setpoints `(P_target, Q_target, valve, mode, temp, dose)`
        and fixed static puck permeability `puck_log_g0`.
        """
        if inputs.ndim != 3:
            raise ValueError("rollout_autoregressive expects inputs of shape (B, T, 14)")
        k = self.ensemble_size
        h = self.hidden_dim
        b, t_len, f_in = inputs.shape

        # Step 1: Run observed prefix (always at least t=0 initial state) in ONE vectorized forward pass.
        run_pfx = max(1, min(prefix_steps, t_len))
        x_pfx = inputs[:, :run_pfx, :]
        if mask_scale_inputs:
            x_pfx = x_pfx.clone()
            x_pfx[..., 9] = 0.0
            x_pfx[..., 10] = 0.0
            x_pfx[..., 11] = 0.0

        pfx_p, pfx_qp, pfx_qb, pfx_w, _pfx_fw, pfx_std_p, _pfx_std_qp, pfx_std_qb, hidden = self.forward(
            x_pfx,
            dt_s=dt_s,
            hidden=None,
            puck_log_g0=puck_log_g0,
        )
        if run_pfx >= t_len:
            return EnsembleRolloutResult(
                pressure_bar=pfx_p,
                pump_flow_ml_s=pfx_qp,
                beverage_flow_g_s=pfx_qb,
                integrated_weight_g=pfx_w,
                aleatoric_pressure_std_bar=pfx_std_p,
                aleatoric_bev_flow_std_g_s=pfx_std_qb,
            )

        # Step 2: Precompute static control projections for the entire autoregressive tail in ONE GEMM.
        t_tail = t_len - run_pfx
        x_static_tail = inputs[:, run_pfx:, :].clone()
        x_static_tail[..., 0] = 0.0
        x_static_tail[..., 2] = 0.0
        x_static_tail[..., 4] = 0.0
        x_static_tail[..., 9] = 0.0
        x_static_tail[..., 10] = 0.0
        x_static_tail[..., 11] = 0.0

        x_static_k = x_static_tail.unsqueeze(0).expand(k, b, t_tail, f_in)
        if self.causal_puck_permeability:
            log_g0_kb = self._resolve_puck_log_g0(
                puck_log_g0,
                k=k,
                b=b,
                t_len=1,
                device=inputs.device,
                dtype=inputs.dtype,
            ).squeeze(-1)  # (K, B)
            log_g0_tail = log_g0_kb.unsqueeze(2).expand(k, b, t_tail)
            x_static_k = torch.cat((x_static_k, log_g0_tail.unsqueeze(-1)), dim=-1)
            f_gru = f_in + 1
            p_h = self.puck_hidden_dim
            dose_tail = inputs[:, run_pfx:, 13].unsqueeze(0).expand(k, b, t_tail)
            temp_tail = inputs[:, run_pfx:, 5].unsqueeze(0).expand(k, b, t_tail)
            u_puck_static = torch.stack(
                (log_g0_tail, torch.zeros_like(log_g0_tail), dose_tail, temp_tail),
                dim=-1,
            )
            puck_static_h = (
                torch.baddbmm(
                    self.puck_b1.view(k, 1, p_h).expand(k, b * t_tail, p_h),
                    u_puck_static.reshape(k, b * t_tail, 4),
                    self.puck_w1_weight,
                )
                .view(k, b, t_tail, p_h)
                .permute(2, 0, 1, 3)
                .contiguous()
            )  # (T_tail, K, B, p_h)
            puck_w1_wp = self.puck_w1_weight[:, 1:2, :].contiguous()  # (K, 1, p_h)
            puck_w2 = self.puck_w2_weight                              # (K, p_h, 4)
            puck_b2_exp = self.puck_b2.unsqueeze(1).expand(k, b, 4)
            base_g_kb = torch.exp(log_g0_kb)                           # (K, B)
        else:
            f_gru = f_in
            puck_static_h = None
            puck_w1_wp = None
            puck_w2 = None
            puck_b2_exp = None
            base_g_kb = None

        static_proj = (
            torch.baddbmm(
                self.in_bias.view(k, 1, h).expand(k, b * t_tail, h),
                x_static_k.reshape(k, b * t_tail, f_gru),
                self.in_weight,
            )
            .view(k, b, t_tail, h)
            .permute(2, 0, 1, 3)
            .contiguous()
        )  # (T_tail, K, B, H)

        w_dyn = self.in_weight[:, [0, 2, 4], :].contiguous()  # (K, 3, H)
        ln_w = self.ln_weight.unsqueeze(1)                    # (K, 1, H)
        ln_b = self.ln_bias.unsqueeze(1)                      # (K, 1, H)
        w_ih_list = [self.gru_w_ih[i] for i in range(self.num_layers)]
        b_ih_list = [self.gru_b_ih[i].unsqueeze(1).expand(k, b, 3 * h) for i in range(self.num_layers)]
        w_hh_list = [self.gru_w_hh[i] for i in range(self.num_layers)]
        b_hh_list = [self.gru_b_hh[i].unsqueeze(1).expand(k, b, 3 * h) for i in range(self.num_layers)]
        head_w = self.head_weight                             # (K, H, hd)
        head_b = self.head_bias.unsqueeze(1).expand(k, b, self.head_out_dim)

        p_tgt_tail = (inputs[:, run_pfx:, 1] * 10.0).transpose(0, 1).unsqueeze(1).contiguous()
        q_tgt_tail = (inputs[:, run_pfx:, 3] * 6.0).transpose(0, 1).unsqueeze(1).contiguous()
        valve_tail = torch.clamp(inputs[:, run_pfx:, 6], 0.0, 1.0).transpose(0, 1).unsqueeze(1).contiguous()
        mode_p_tail = torch.clamp(inputs[:, run_pfx:, 7], 0.0, 1.0).transpose(0, 1).unsqueeze(1).contiguous()
        mode_f_tail = torch.clamp(inputs[:, run_pfx:, 8], 0.0, 1.0).transpose(0, 1).unsqueeze(1).contiguous()

        cur_p = pfx_p[:, :, -1]
        cur_qp = pfx_qp[:, :, -1]
        cur_wp = inputs[:, run_pfx - 1, 4].unsqueeze(0).expand(k, b) * 60.0 + cur_qp * float(dt_s)
        cum_w = pfx_w[:, :, -1]
        h_state = list(hidden)
        if self.poroelastic_flow_physics:
            comp_gamma_kb, comp_knee_kb = self._poroelastic_params()
            comp_gamma_kb = comp_gamma_kb.unsqueeze(1)
            comp_knee_kb = comp_knee_kb.unsqueeze(1)
            cur_p_comp = (
                self._causal_compaction_pressure(x_pfx[:, :, 0] * 10.0)[:, -1]
                .unsqueeze(0)
                .expand(k, b)
                .clone()
            )
            # Precompute all static per-tick masks & control constants ONCE outside the autoregressive loop
            # (cuts CPU rollout overhead by ~30% while remaining bit-for-bit identical to _decode_physics).
            has_q_cap_tail = (q_tgt_tail > 0.1).to(inputs.dtype)
            has_p_cap_bool_tail = p_tgt_tail > 0.1
            has_p_cap_tail = has_p_cap_bool_tail.to(inputs.dtype)
            pm_ctrl_tail = mode_p_tail * torch.clamp(has_p_cap_tail + has_q_cap_tail, 0.0, 1.0) * valve_tail
            fm_ctrl_tail = mode_f_tail * valve_tail
            active_ctrl_tail = torch.clamp(pm_ctrl_tail + fm_ctrl_tail, 0.0, 1.0)
            inactive_ctrl_tail = 1.0 - active_ctrl_tail
            ceil_gate_tail = active_ctrl_tail * has_p_cap_tail
            p_ceil_base_tail = p_tgt_tail + 0.35
            p_ceil_drive_tail = (p_tgt_tail + 0.5) * torch.rsqrt(p_tgt_tail + 1.5)
            non_p_mode_tail = 1.0 - mode_p_tail
            non_f_mode_tail = 1.0 - mode_f_tail
            pm_q_cap_tail = mode_p_tail * has_q_cap_tail
            hs_decay = 0.08
        else:
            comp_gamma_kb = None
            comp_knee_kb = None
            cur_p_comp = None
            has_q_cap_tail = None
            has_p_cap_bool_tail = None
            has_p_cap_tail = None
            pm_ctrl_tail = None
            fm_ctrl_tail = None
            active_ctrl_tail = None
            inactive_ctrl_tail = None
            ceil_gate_tail = None
            p_ceil_base_tail = None
            p_ceil_drive_tail = None
            non_p_mode_tail = None
            non_f_mode_tail = None
            pm_q_cap_tail = None
            hs_decay = 0.05

        tail_p: list[torch.Tensor] = []
        tail_qp: list[torch.Tensor] = []
        tail_qb: list[torch.Tensor] = []
        tail_w: list[torch.Tensor] = []
        tail_std_p: list[torch.Tensor] = []
        tail_std_qb: list[torch.Tensor] = []

        inv_10 = 0.1
        inv_6 = 1.0 / 6.0
        inv_60 = 1.0 / 60.0
        dt_f = float(dt_s)

        for i in range(t_tail):
            wp_clamped = torch.clamp(cur_wp, 0.0, 510.0)
            wp_norm_t = wp_clamped * inv_60
            dyn_in = torch.stack((cur_p * inv_10, cur_qp * inv_6, wp_norm_t), dim=-1)
            proj_t = torch.baddbmm(static_proj[i], dyn_in, w_dyn)
            mean_t = proj_t.mean(dim=-1, keepdim=True)
            var_t = proj_t.var(dim=-1, unbiased=False, keepdim=True)
            cur_h = F.silu(((proj_t - mean_t) * torch.rsqrt(var_t + 1e-5)) * ln_w + ln_b)

            for layer_idx in range(self.num_layers):
                gi_t = torch.baddbmm(b_ih_list[layer_idx], cur_h, w_ih_list[layer_idx])
                gh_t = torch.baddbmm(b_hh_list[layer_idx], h_state[layer_idx], w_hh_list[layer_idx])
                gi_r, gi_z, gi_n = gi_t.chunk(3, dim=-1)
                gh_r, gh_z, gh_n = gh_t.chunk(3, dim=-1)
                r = torch.sigmoid(gi_r + gh_r)
                z = torch.sigmoid(gi_z + gh_z)
                n = torch.tanh(gi_n + r * gh_n)
                h_next = (1.0 - z) * n + z * h_state[layer_idx]
                h_state[layer_idx] = h_next
                cur_h = h_next

            raw_t = torch.baddbmm(head_b, cur_h, head_w)
            v_t = valve_tail[i]
            mp_t = mode_p_tail[i]
            mf_t = mode_f_tail[i]
            ptgt_t = p_tgt_tail[i]
            alpha_ctrl = torch.sigmoid(raw_t[..., 1])
            hs_gate = torch.exp(-wp_clamped * hs_decay)
            if self.causal_puck_permeability:
                assert puck_static_h is not None and puck_w1_wp is not None and puck_w2 is not None and puck_b2_exp is not None and base_g_kb is not None
                p_h1 = F.silu(puck_static_h[i] + wp_norm_t.unsqueeze(-1) * puck_w1_wp)
                p_raw = torch.baddbmm(puck_b2_exp, p_h1, puck_w2)
                g_bev = base_g_kb * torch.sigmoid(p_raw[..., 0]) * torch.exp(0.65 * torch.tanh(p_raw[..., 1]))
                g_pump = base_g_kb * torch.sigmoid(p_raw[..., 2]) * torch.exp(0.65 * torch.tanh(p_raw[..., 3]))
            else:
                g_pump = F.softplus(raw_t[..., 2])
                g_bev = F.softplus(raw_t[..., 3])
            q_fill = F.softplus(raw_t[..., 7]) * hs_gate
            sat_gate = 1.0 - hs_gate
            qtgt_t = q_tgt_tail[i]
            if self.poroelastic_flow_physics:
                assert (
                    comp_gamma_kb is not None
                    and comp_knee_kb is not None
                    and cur_p_comp is not None
                    and has_q_cap_tail is not None
                    and has_p_cap_bool_tail is not None
                    and has_p_cap_tail is not None
                    and pm_ctrl_tail is not None
                    and fm_ctrl_tail is not None
                    and inactive_ctrl_tail is not None
                    and ceil_gate_tail is not None
                    and p_ceil_base_tail is not None
                    and p_ceil_drive_tail is not None
                    and non_p_mode_tail is not None
                    and non_f_mode_tail is not None
                    and pm_q_cap_tail is not None
                )
                cur_p_comp = torch.maximum(0.992 * cur_p_comp, torch.clamp(cur_p, min=0.0))
                comp_factor = torch.exp(-comp_gamma_kb * F.softplus(cur_p_comp - comp_knee_kb))
                g_pump_eff = g_pump * comp_factor
                g_bev_eff = g_bev * comp_factor

                has_q_cap = has_q_cap_tail[i]
                has_p_cap = has_p_cap_tail[i]
                q_puck_req = torch.clamp(qtgt_t - q_fill * 0.8, min=0.0)
                y_q = torch.clamp(q_puck_req / torch.clamp(g_pump_eff, min=0.15), min=0.0, max=6.0)
                p_eq_q = torch.clamp(0.5 * (y_q * y_q + y_q * torch.sqrt(y_q * y_q + 4.0)), 0.0, 15.0)

                q_cap_sat = has_q_cap * sat_gate
                p_tgt_pm_with_p = (1.0 - q_cap_sat) * ptgt_t + q_cap_sat * torch.minimum(ptgt_t, p_eq_q)
                p_flow_raw = sat_gate * p_eq_q
                has_p_bool_i = has_p_cap_bool_tail[i]
                p_tgt_pm = torch.where(has_p_bool_i, p_tgt_pm_with_p, p_flow_raw)
                p_tgt_fm = torch.where(has_p_bool_i, torch.minimum(p_flow_raw, ptgt_t), p_flow_raw)

                raw_p_tanh = torch.tanh(raw_t[..., 0])
                p_tgt_fm_biased = torch.clamp(p_tgt_fm + 2.5 * raw_p_tanh, 0.0, 15.0)
                p_step_pm = alpha_ctrl * (p_tgt_pm - cur_p) + 0.65 * raw_p_tanh
                p_step_fm = (0.08 + 0.65 * alpha_ctrl) * (p_tgt_fm_biased - cur_p)
                p_free = torch.clamp(
                    cur_p
                    + pm_ctrl_tail[i] * p_step_pm
                    + fm_ctrl_tail[i] * p_step_fm
                    + inactive_ctrl_tail[i] * (2.0 * raw_p_tanh),
                    0.0,
                    15.0,
                )
                p_ceil = torch.maximum(cur_p, p_ceil_base_tail[i])
                p_t = torch.clamp(
                    p_free - ceil_gate_tail[i] * F.softplus((p_free - p_ceil) * 3.0) * (1.0 / 3.0),
                    0.0,
                    15.0,
                )

                p_drive = p_t * torch.rsqrt(p_t + 1.0)
                q_darcy_pump = g_pump_eff * p_drive + q_fill
                q_darcy_pump = torch.clamp(
                    q_darcy_pump - has_q_cap * F.softplus((q_darcy_pump - qtgt_t) * 2.0) * 0.5,
                    0.0,
                    15.0,
                )
                alpha_q = 0.25 + 0.60 * torch.sigmoid(raw_t[..., 1] + 1.0)
                q_target_eff = torch.clamp(qtgt_t + 0.35 * torch.tanh(raw_t[..., 8]), 0.0, 15.0)
                q_flow_track = cur_qp + alpha_q * (q_target_eff - cur_qp)
                q_max_pceil = g_pump_eff * p_ceil_drive_tail[i] + q_fill + 0.15
                q_flow_ctrl = torch.clamp(
                    q_flow_track - (has_p_cap * sat_gate) * F.softplus((q_flow_track - q_max_pceil) * 2.5) * 0.4,
                    0.0,
                    15.0,
                )
                qp_t = (non_f_mode_tail[i] * q_darcy_pump + mf_t * q_flow_ctrl) * v_t

                c_pass = torch.sigmoid(raw_t[..., 9] - 1.5)
                raw_qb = torch.clamp((g_bev_eff * p_drive + non_p_mode_tail[i] * (c_pass * sat_gate * qp_t)) * v_t, 0.0, 15.0)
                q_darcy_only = torch.clamp(torch.clamp(g_pump_eff * p_drive, 0.0, 15.0), min=0.05)
                q_p_for_puck = torch.clamp(qp_t - q_fill * 0.5, min=0.0)
                cap_scale = torch.clamp(q_p_for_puck / q_darcy_only, 0.0, 1.0)
                pm_cap_gate = pm_q_cap_tail[i] * sat_gate
                pm_scale = (1.0 - pm_cap_gate) + pm_cap_gate * cap_scale
                dp_neg = torch.clamp(cur_p - p_t, min=0.0)
                sat_max_qb = (qp_t * 1.10 + 0.15 * dp_neg + 0.05) * v_t
                qb_t = torch.minimum(raw_qb * pm_scale, sat_max_qb)
            else:
                q_flow_ctrl = torch.clamp(
                    cur_qp + alpha_ctrl * (qtgt_t - cur_qp) + raw_t[..., 8] * 1.5,
                    0.0,
                    15.0,
                )

                alpha_p = alpha_ctrl * mp_t * v_t
                if self.dual_limit_physics:
                    has_q_cap = (qtgt_t > 0.1).to(raw_t.dtype)
                    has_p_cap = (ptgt_t > 0.1).to(raw_t.dtype)
                    y_cap = torch.clamp((qtgt_t + 0.25) / torch.clamp(g_pump, min=0.05), min=0.0, max=6.0)
                    p_eq_cap = torch.clamp(0.5 * (y_cap * y_cap + y_cap * torch.sqrt(y_cap * y_cap + 4.0)), 0.0, 15.0)
                    p_cap_eff = (1.0 - has_q_cap * sat_gate) * ptgt_t + (has_q_cap * sat_gate) * torch.minimum(
                        ptgt_t, p_eq_cap
                    )
                    p_free = torch.clamp(cur_p + alpha_p * (p_cap_eff - cur_p) + raw_t[..., 0] * 2.0, 0.0, 15.0)
                    p_t = torch.clamp(
                        p_free - (mf_t * has_p_cap) * F.softplus((p_free - ptgt_t) * 2.0) * 0.5,
                        0.0,
                        15.0,
                    )
                else:
                    p_t = torch.clamp(cur_p + alpha_p * (ptgt_t - cur_p) + raw_t[..., 0] * 2.0, 0.0, 15.0)

                p_drive = p_t * torch.rsqrt(p_t + 1.0)
                q_darcy_pump = g_pump * p_drive + q_fill
                if self.dual_limit_physics:
                    has_q_cap = (qtgt_t > 0.1).to(raw_t.dtype)
                    q_darcy_pump = torch.clamp(
                        q_darcy_pump - has_q_cap * F.softplus((q_darcy_pump - qtgt_t) * 2.0) * 0.5,
                        0.0,
                        15.0,
                    )
                else:
                    q_darcy_pump = torch.clamp(q_darcy_pump, 0.0, 15.0)
                qp_t = ((1.0 - mf_t) * q_darcy_pump + mf_t * q_flow_ctrl) * v_t
                if self.dual_limit_physics:
                    non_p_mode = 1.0 - mp_t
                    c_pass = torch.sigmoid(raw_t[..., 9] - 1.5)
                    raw_qb = torch.clamp((g_bev * p_drive + non_p_mode * (c_pass * sat_gate * qp_t)) * v_t, 0.0, 15.0)
                    q_darcy_only = torch.clamp(torch.clamp(g_pump * p_drive, 0.0, 15.0), min=0.05)
                    q_p_for_puck = torch.clamp(qp_t - q_fill * 0.5, min=0.0)
                    cap_scale = torch.clamp(q_p_for_puck / q_darcy_only, 0.0, 1.0)
                    pm_cap_gate = mp_t * has_q_cap * sat_gate
                    pm_scale = (1.0 - pm_cap_gate) + pm_cap_gate * cap_scale
                    dp_neg = torch.clamp(cur_p - p_t, min=0.0)
                    sat_max_qb = (qp_t * 1.10 + 0.15 * dp_neg + 0.05) * v_t
                    qb_t = torch.minimum(raw_qb * pm_scale, sat_max_qb)
                else:
                    qb_t = g_bev * p_drive * v_t
                    if self.causal_puck_permeability:
                        qb_t = torch.clamp(qb_t, 0.0, 15.0)
            cum_w = cum_w + qb_t * dt_f

            tail_p.append(p_t)
            tail_qp.append(qp_t)
            tail_qb.append(qb_t)
            tail_w.append(cum_w)
            tail_std_p.append(torch.exp(torch.clamp(raw_t[..., 4], _LOG_STD_MIN, _LOG_STD_MAX)))
            tail_std_qb.append(torch.exp(torch.clamp(raw_t[..., 6], _LOG_STD_MIN, _LOG_STD_MAX)))

            cur_p = p_t
            cur_qp = qp_t
            cur_wp = cur_wp + qp_t * dt_f

        return EnsembleRolloutResult(
            pressure_bar=torch.cat((pfx_p, torch.stack(tail_p, dim=2)), dim=2),
            pump_flow_ml_s=torch.cat((pfx_qp, torch.stack(tail_qp, dim=2)), dim=2),
            beverage_flow_g_s=torch.cat((pfx_qb, torch.stack(tail_qb, dim=2)), dim=2),
            integrated_weight_g=torch.cat((pfx_w, torch.stack(tail_w, dim=2)), dim=2),
            aleatoric_pressure_std_bar=torch.cat((pfx_std_p, torch.stack(tail_std_p, dim=2)), dim=2),
            aleatoric_bev_flow_std_g_s=torch.cat((pfx_std_qb, torch.stack(tail_std_qb, dim=2)), dim=2),
        )


HydraulicWorldModel = MaskedHydraulicGRUWorldModel | VectorizedHydraulicGRUEnsemble


def _collate_padded_batch(
    batch_tensors: Sequence[EpisodeTensors],
    *,
    max_steps: int | None,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Collate variable-length EpisodeTensors into GPU-ready padded tensors.

    Returns:
      (inputs [B,T,14], targets [B,T,4], scale_mask [B,T], valid_mask [B,T],
       lengths [B], trust_w [B], term_y [B], term_obs [B], puck_log_g0 [B])
    """
    b = len(batch_tensors)
    raw_lens = [t.inputs.shape[0] for t in batch_tensors]
    eff_lens = [min(l, max_steps) if max_steps is not None else l for l in raw_lens]
    t_max = max(eff_lens)

    inputs = np.zeros((b, t_max, WORLD_MODEL_STEP_INPUT_DIM), dtype=np.float32)
    targets = np.zeros((b, t_max, 4), dtype=np.float32)
    scale_mask = np.zeros((b, t_max), dtype=np.float32)
    valid_mask = np.zeros((b, t_max), dtype=np.float32)
    trust_w = np.zeros((b,), dtype=np.float32)
    term_y = np.zeros((b,), dtype=np.float32)
    term_obs = np.zeros((b,), dtype=np.float32)
    puck_log_g0 = np.full((b,), float(WORLD_MODEL_PUCK_LOG_G0_DEFAULT), dtype=np.float32)

    for i, (t, length) in enumerate(zip(batch_tensors, eff_lens)):
        inputs[i, :length] = t.inputs[:length]
        targets[i, :length] = t.targets[:length]
        scale_mask[i, :length] = t.scale_target_mask[:length]
        valid_mask[i, :length] = 1.0
        trust_w[i] = float(t.trust_weight)
        puck_log_g0[i] = float(t.puck_log_g0)
        # Only enforce terminal-yield constraint when the episode was not truncated.
        if t.terminal_yield_observed and t.terminal_yield_g is not None and length == t.inputs.shape[0]:
            term_y[i] = float(t.terminal_yield_g)
            term_obs[i] = 1.0

    return (
        torch.from_numpy(inputs).to(device),
        torch.from_numpy(targets).to(device),
        torch.from_numpy(scale_mask).to(device),
        torch.from_numpy(valid_mask).to(device),
        torch.tensor(eff_lens, dtype=torch.long, device=device),
        torch.from_numpy(trust_w).to(device),
        torch.from_numpy(term_y).to(device),
        torch.from_numpy(term_obs).to(device),
        torch.from_numpy(puck_log_g0).to(device),
    )


def _huberized_gaussian_nll(
    pred: torch.Tensor,
    target: torch.Tensor,
    std: torch.Tensor,
    *,
    err_cap: float,
) -> torch.Tensor:
    """Robust heteroscedastic Gaussian NLL capping single-tick telemetry spikes."""
    err_sq = torch.clamp((pred.detach() - target) ** 2, max=err_cap * err_cap)
    var = std * std + 1e-6
    return 0.5 * (err_sq / var + 2.0 * torch.log(std + 1e-6))


class HydraulicWorldModelTrainer:
    """Offline trainer and evaluator for single-model and NEUBAY K-member ensemble world models."""

    def __init__(self, config: HydraulicWorldModelConfig | None = None) -> None:
        self.config = config or HydraulicWorldModelConfig()

    def train(
        self,
        train_episodes: Sequence[HydraulicTrainingEpisode],
        *,
        val_episodes: Sequence[HydraulicTrainingEpisode] | None = None,
        progress_callback: Callable[[int, int, float], None] | None = None,
    ) -> tuple[HydraulicWorldModel, list[float]]:
        if not train_episodes:
            raise ValueError("train_episodes must be non-empty")

        cfg = self.config
        device = resolve_torch_device(cfg.device)
        torch.manual_seed(cfg.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)
        rng = np.random.default_rng(cfg.seed)

        if cfg.ensemble_size == 1:
            return self._train_single_v1(train_episodes, device=device, rng=rng, progress_callback=progress_callback)
        return self._train_ensemble_v2(
            train_episodes,
            val_episodes=val_episodes,
            device=device,
            rng=rng,
            progress_callback=progress_callback,
        )

    def _train_single_v1(
        self,
        train_episodes: Sequence[HydraulicTrainingEpisode],
        *,
        device: torch.device,
        rng: np.random.Generator,
        progress_callback: Callable[[int, int, float], None] | None,
    ) -> tuple[MaskedHydraulicGRUWorldModel, list[float]]:
        cfg = self.config
        model = MaskedHydraulicGRUWorldModel(
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        fused_tensors = [build_episode_tensors(ep, mask_scale_inputs=False) for ep in train_episodes]
        virtual_tensors = [build_episode_tensors(ep, mask_scale_inputs=True) for ep in train_episodes]
        mean_trust = max(float(np.mean([ep.trust_weight for ep in train_episodes])), 1e-6)
        dt_s = float(train_episodes[0].dt_s)

        loss_history: list[float] = []
        n_eps = len(train_episodes)
        batch_size = max(1, min(cfg.batch_size, n_eps))
        model.train()

        for epoch in range(cfg.epochs):
            order = rng.permutation(n_eps)
            epoch_loss_sum = 0.0

            for start in range(0, n_eps, batch_size):
                chunk = order[start : start + batch_size]
                batch_list: list[EpisodeTensors] = []
                use_virt_flags: list[float] = []
                for idx in chunk:
                    ep_idx = int(idx)
                    use_virt = bool(
                        fused_tensors[ep_idx].has_scale_telemetry
                        and rng.random() < cfg.scale_modality_dropout_prob
                    )
                    batch_list.append(virtual_tensors[ep_idx] if use_virt else fused_tensors[ep_idx])
                    use_virt_flags.append(1.0 if use_virt else 0.0)

                x, y, s_mask, v_mask, lengths, trust_w, term_y, term_obs, _puck_g0 = _collate_padded_batch(
                    batch_list, max_steps=cfg.max_episode_steps, device=device
                )
                use_virt_t = torch.tensor(use_virt_flags, dtype=torch.float32, device=device)

                optimizer.zero_grad(set_to_none=True)
                pred_p, pred_qp, pred_qb, integ_w, fused_w, _ = model(x, dt_s=dt_s)

                v_denom = v_mask.sum(dim=1).clamp_min(1.0)
                loss_p = (F.smooth_l1_loss(pred_p / 10.0, y[..., 0] / 10.0, reduction="none") * v_mask).sum(dim=1) / v_denom
                loss_qp = (F.smooth_l1_loss(pred_qp / 6.0, y[..., 1] / 6.0, reduction="none") * v_mask).sum(dim=1) / v_denom
                ep_loss = cfg.pressure_loss_weight * loss_p + cfg.pump_flow_loss_weight * loss_qp

                s_eff = s_mask * v_mask
                s_sum = s_eff.sum(dim=1)
                has_s = (s_sum > 0.0).float()
                s_denom = s_sum.clamp_min(1.0)

                loss_qb = (F.smooth_l1_loss(pred_qb / 4.0, y[..., 2] / 4.0, reduction="none") * s_eff).sum(dim=1) / s_denom
                loss_wi = (F.smooth_l1_loss(integ_w / 40.0, y[..., 3] / 40.0, reduction="none") * s_eff).sum(dim=1) / s_denom
                loss_wf = (F.smooth_l1_loss(fused_w / 40.0, y[..., 3] / 40.0, reduction="none") * s_eff).sum(dim=1) / s_denom
                loss_w = use_virt_t * loss_wi + (1.0 - use_virt_t) * (0.5 * loss_wi + 0.5 * loss_wf)
                ep_loss = ep_loss + has_s * (
                    cfg.beverage_flow_loss_weight * loss_qb + cfg.cumulative_weight_loss_weight * loss_w
                )

                # No-scale terminal yield constraint
                b_idx = torch.arange(len(chunk), device=device)
                end_w = integ_w[b_idx, (lengths - 1).clamp_min(0)]
                loss_term = F.smooth_l1_loss(end_w / 25.0, term_y / 25.0, reduction="none")
                ep_loss = ep_loss + (1.0 - has_s) * term_obs * cfg.terminal_yield_loss_weight * loss_term

                norm_w = trust_w / mean_trust
                batch_loss = (ep_loss * norm_w).mean()
                if not torch.isfinite(batch_loss):
                    raise RuntimeError("non-finite hydraulic world-model training loss encountered")
                batch_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                optimizer.step()

                epoch_loss_sum += float((ep_loss.detach() * norm_w).sum().cpu().item())

            mean_ep_loss = epoch_loss_sum / float(n_eps)
            loss_history.append(mean_ep_loss)
            if progress_callback is not None:
                progress_callback(epoch + 1, cfg.epochs, mean_ep_loss)

        model.eval()
        return model, loss_history

    @torch.no_grad()
    def _score_members_val_rollout(
        self,
        model: VectorizedHydraulicGRUEnsemble,
        val_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        dt_s: float,
    ) -> np.ndarray:
        """Compute per-member normalized closed-loop rollout error `(pool_k,)` on validation batches."""
        was_training = model.training
        model.eval()
        k = model.ensemble_size
        prefix_steps = self.config.rollout_prefix_steps

        p_sq_sum = torch.zeros(k, device=model.in_weight.device, dtype=torch.float64)
        qp_sq_sum = torch.zeros(k, device=model.in_weight.device, dtype=torch.float64)
        valid_tot = 0.0
        w_sq_sum = torch.zeros(k, device=model.in_weight.device, dtype=torch.float64)
        scale_tot = 0.0

        for x_v, y_v, s_mask, v_mask, g0_v in val_batches:
            roll = model.rollout_autoregressive(
                x_v,
                dt_s=dt_s,
                prefix_steps=prefix_steps,
                mask_scale_inputs=True,
                puck_log_g0=g0_v,
            )
            t_len = x_v.shape[1]
            p0 = min(prefix_steps, max(0, t_len - 1))
            tail_vm = v_mask[:, p0:].unsqueeze(0)  # (1, B, T_tail)
            n_v = float(tail_vm.sum().item())
            if n_v > 0.0:
                dp = (roll.pressure_bar[:, :, p0:] - y_v[:, p0:, 0].unsqueeze(0)) / 10.0
                dqp = (roll.pump_flow_ml_s[:, :, p0:] - y_v[:, p0:, 1].unsqueeze(0)) / 6.0
                p_sq_sum = p_sq_sum + (dp * dp * tail_vm).sum(dim=(1, 2)).to(torch.float64)
                qp_sq_sum = qp_sq_sum + (dqp * dqp * tail_vm).sum(dim=(1, 2)).to(torch.float64)
                valid_tot += n_v

            s_eff = (s_mask * v_mask).unsqueeze(0)
            n_s = float(s_eff.sum().item())
            if n_s > 0.0:
                dw = (roll.integrated_weight_g - y_v[:, :, 3].unsqueeze(0)) / 40.0
                w_sq_sum = w_sq_sum + (dw * dw * s_eff).sum(dim=(1, 2)).to(torch.float64)
                scale_tot += n_s

        score = (p_sq_sum + qp_sq_sum) / max(valid_tot, 1.0)
        if scale_tot > 0.0:
            score = score + 0.5 * (w_sq_sum / scale_tot)
        scores_np = score.cpu().numpy()
        scores_np = np.where(np.isfinite(scores_np), scores_np, np.inf)
        model.train(was_training)
        return scores_np

    def _train_ensemble_v2(
        self,
        train_episodes: Sequence[HydraulicTrainingEpisode],
        *,
        val_episodes: Sequence[HydraulicTrainingEpisode] | None,
        device: torch.device,
        rng: np.random.Generator,
        progress_callback: Callable[[int, int, float], None] | None,
    ) -> tuple[VectorizedHydraulicGRUEnsemble, list[float]]:
        cfg = self.config
        target_k = cfg.ensemble_size
        k = cfg.effective_pool_size
        model = VectorizedHydraulicGRUEnsemble(
            ensemble_size=k,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dual_limit_physics=cfg.dual_limit_physics,
            causal_puck_permeability=cfg.causal_puck_permeability,
            puck_hidden_dim=cfg.puck_hidden_dim,
            poroelastic_flow_physics=cfg.poroelastic_flow_physics,
        ).to(device)
        # Note: prior anchoring replaces standard zero-centered weight decay for weight matrices.
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=0.0 if cfg.prior_anchor_weight > 0.0 else cfg.weight_decay,
        )

        fused_tensors = [build_episode_tensors(ep, mask_scale_inputs=False) for ep in train_episodes]
        virtual_tensors = [build_episode_tensors(ep, mask_scale_inputs=True) for ep in train_episodes]
        mean_trust = max(float(np.mean([ep.trust_weight for ep in train_episodes])), 1e-6)
        dt_s = float(train_episodes[0].dt_s)
        n_eps = len(train_episodes)

        # Regime-stratified episode weights so rare intentional low-pressure SOUP shots (Flow-Mode and
        # intentional Pressure-Mode with target <= 4.0 bar) receive strong gradient signal without boosting
        # unpredictable 9-bar coarse-puck gushing failures or starving Mid/Classic espresso shots.
        boost = float(cfg.low_pressure_loss_boost)
        regime_w_np = np.ones(n_eps, dtype=np.float32)
        if boost > 1.0:
            for i, ep in enumerate(train_episodes):
                pk = float(np.max(ep.sequence.pressure_bar))
                if pk <= 3.5:
                    flow_frac = float(np.mean(ep.sequence.pump_target_mode == 2))
                    ptgt_max = float(np.max(ep.sequence.pressure_target_bar))
                    if flow_frac >= 0.5:
                        regime_w_np[i] = float(boost)
                    elif ptgt_max <= 4.0:
                        regime_w_np[i] = float(min(20.0, 1.35 * boost))
                elif pk <= 5.5:
                    regime_w_np[i] = float(1.0 + 0.25 * (boost - 1.0))
            regime_w_np = regime_w_np / max(float(np.mean(regime_w_np)), 1e-6)
        regime_w_gpu = torch.from_numpy(regime_w_np).to(device)  # (N,)

        # Pre-collate up to 256 regime-stratified validation episodes once for fast per-epoch rollout
        # early stopping, pool pruning, and post-hoc 95% interval calibration.
        val_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        need_val_scoring = bool(cfg.early_stopping_patience > 0 or k > target_k or val_episodes)
        if need_val_scoring:
            pool_eps = list(val_episodes) if val_episodes else list(train_episodes)
            if len(pool_eps) > 256:
                r_groups: list[list[HydraulicTrainingEpisode]] = [[], [], [], [], []]
                for ep in pool_eps:
                    pk = float(np.max(ep.sequence.pressure_bar))
                    if pk <= 3.5:
                        flow_frac = float(np.mean(ep.sequence.pump_target_mode == 2))
                        ptgt_max = float(np.max(ep.sequence.pressure_target_bar))
                        if flow_frac >= 0.5:
                            r_groups[1].append(ep)
                        elif ptgt_max <= 4.0:
                            r_groups[0].append(ep)
                        else:
                            r_groups[2].append(ep)
                    elif pk <= 5.5:
                        r_groups[2].append(ep)
                    elif pk <= 7.5:
                        r_groups[3].append(ep)
                    else:
                        r_groups[4].append(ep)
                non_empty = [g for g in r_groups if g]
                per_g = max(1, 256 // max(len(non_empty), 1))
                score_eps: list[HydraulicTrainingEpisode] = []
                for g in non_empty:
                    take = min(per_g, len(g))
                    idxs = np.linspace(0, len(g) - 1, num=take, dtype=np.int64)
                    score_eps.extend(g[int(idx)] for idx in idxs)
                if len(score_eps) < 256:
                    rem = 256 - len(score_eps)
                    stride_idx = np.linspace(0, len(pool_eps) - 1, num=rem, dtype=np.int64)
                    score_eps.extend(pool_eps[int(idx)] for idx in stride_idx)
            else:
                score_eps = pool_eps
            val_virt = [build_episode_tensors(ep, mask_scale_inputs=True) for ep in score_eps]
            val_bsz = max(1, min(cfg.batch_size, 64))
            for s_idx in range(0, len(val_virt), val_bsz):
                xv, yv, smv, vmv, _lv, _twv, _tyv, _tov, g0v = _collate_padded_batch(
                    val_virt[s_idx : s_idx + val_bsz],
                    max_steps=cfg.max_episode_steps,
                    device=device,
                )
                val_batches.append((xv, yv, smv, vmv, g0v))

        # Independent per-member Poisson(1) Bayesian bootstrap weights (N, K).
        if cfg.use_bootstrap and k > 1:
            boot_np = rng.poisson(1.0, size=(n_eps, k)).astype(np.float32)
            # Guarantee every member has non-zero total weight even on tiny synthetic datasets.
            empty_cols = boot_np.sum(axis=0) <= 0.0
            if np.any(empty_cols):
                boot_np[:, empty_cols] = 1.0
            # Normalize per member so average weight = 1.0.
            boot_np = boot_np / np.maximum(boot_np.mean(axis=0, keepdims=True), 1e-6)
        else:
            boot_np = np.ones((n_eps, k), dtype=np.float32)
        boot_gpu = torch.from_numpy(boot_np).to(device)  # (N, K)

        loss_history: list[float] = []
        batch_size = max(1, min(cfg.batch_size, n_eps))
        clip_norm_total = cfg.grad_clip_norm * math.sqrt(float(k))
        ramp_den = max(1, int(round(0.6 * cfg.epochs))) if (cfg.scheduled_sampling_prob > 0.0 and cfg.epochs > 1) else 0
        best_val_score: float | None = None
        best_patience_ref: float | None = None
        best_state: dict[str, torch.Tensor] | None = None
        best_member_scores: np.ndarray | None = None
        stale_epochs = 0
        model.train()

        for epoch in range(cfg.epochs):
            # Linearly ramp pushforward scheduled-sampling probability from 0 -> scheduled_sampling_prob
            # after the initial warm-up epoch so 1-step dynamics stabilize before multi-step pushforward.
            if ramp_den > 0:
                epoch_ss_prob = cfg.scheduled_sampling_prob * min(1.0, float(epoch) / float(ramp_den))
            else:
                epoch_ss_prob = 0.0

            # Mild length-bucketing with random jitter reduces padding overhead dramatically on 50k shots.
            lengths_arr = np.asarray([min(t.inputs.shape[0], cfg.max_episode_steps) for t in fused_tensors], dtype=np.float32)
            noisy_len = lengths_arr + rng.normal(0.0, 24.0, size=n_eps)
            sorted_idx = np.argsort(noisy_len)
            # Shuffle mini-batch order while keeping episodes inside each mini-batch similarly sized!
            batches = [sorted_idx[s : s + batch_size] for s in range(0, n_eps, batch_size)]
            batch_order = rng.permutation(len(batches))

            epoch_loss_sum = 0.0
            for b_pos in batch_order:
                chunk = batches[int(b_pos)]
                batch_list: list[EpisodeTensors] = []
                use_virt_flags: list[float] = []
                for idx in chunk:
                    ep_idx = int(idx)
                    use_virt = bool(
                        fused_tensors[ep_idx].has_scale_telemetry
                        and rng.random() < cfg.scale_modality_dropout_prob
                    )
                    batch_list.append(virtual_tensors[ep_idx] if use_virt else fused_tensors[ep_idx])
                    use_virt_flags.append(1.0 if use_virt else 0.0)

                x, y, s_mask, v_mask, lengths, trust_w, term_y, term_obs, puck_g0 = _collate_padded_batch(
                    batch_list, max_steps=cfg.max_episode_steps, device=device
                )
                use_virt_t = torch.tensor(use_virt_flags, dtype=torch.float32, device=device).unsqueeze(0)  # (1, B)
                chunk_t = torch.from_numpy(chunk.astype(np.int64)).to(device)
                boot_kb = boot_gpu[chunk_t].transpose(0, 1)  # (K, B)

                optimizer.zero_grad(set_to_none=True)
                use_pushforward = bool(epoch_ss_prob > 0.0 and rng.random() < epoch_ss_prob)
                if use_pushforward:
                    # Sample prefixes across open-loop (0..16), puck-contact (16..48), and post-bloom (48..80)
                    # so both early open-loop and mid-shot blooming/flow-mode rollouts stay sharp!
                    t_cur = int(x.shape[1])
                    u_regime = float(rng.random())
                    if u_regime < 0.35 or t_cur < 36:
                        hi = min(16, max(1, t_cur // 3))
                        pfx = int(rng.integers(0, hi + 1))
                    elif u_regime < 0.80 or t_cur < 100:
                        lo = min(16, max(1, t_cur // 4))
                        hi = min(48, max(lo + 1, t_cur // 2))
                        pfx = int(rng.integers(lo, hi + 1))
                    else:
                        lo = min(48, max(1, t_cur // 3))
                        hi = min(80, max(lo + 1, (2 * t_cur) // 3))
                        pfx = int(rng.integers(lo, hi + 1))
                    pred_p, pred_qp, pred_qb, integ_w, fused_w, std_p, std_qp, std_qb, _ = (
                        model.forward_pushforward_rollout(x, dt_s=dt_s, prefix_steps=pfx, puck_log_g0=puck_g0)
                    )
                    use_virt_t = torch.ones_like(use_virt_t)
                else:
                    pred_p, pred_qp, pred_qb, integ_w, fused_w, std_p, std_qp, std_qb, _ = model(
                        x, dt_s=dt_s, puck_log_g0=puck_g0
                    )

                vm = v_mask.unsqueeze(0)                         # (1, B, T)
                v_denom = vm.sum(dim=2).clamp_min(1.0)           # (1, B)
                yp = y[..., 0].unsqueeze(0).expand_as(pred_p)
                yqp = y[..., 1].unsqueeze(0).expand_as(pred_qp)
                yqb = y[..., 2].unsqueeze(0).expand_as(pred_qb)
                yw = y[..., 3].unsqueeze(0).expand_as(integ_w)

                loss_p = (F.smooth_l1_loss(pred_p / 10.0, yp / 10.0, reduction="none") * vm).sum(dim=2) / v_denom
                loss_qp = (F.smooth_l1_loss(pred_qp / 6.0, yqp / 6.0, reduction="none") * vm).sum(dim=2) / v_denom
                ep_loss_kb = cfg.pressure_loss_weight * loss_p + cfg.pump_flow_loss_weight * loss_qp

                # Train 1-step heteroscedastic aleatoric NLL only on teacher-forced batches so multi-step
                # rollout drift never inflates 1-step aleatoric std!
                train_aleatoric = bool(cfg.aleatoric_nll_weight > 0.0 and not use_pushforward)
                if train_aleatoric:
                    nll_p = (_huberized_gaussian_nll(pred_p, yp, std_p, err_cap=4.0) * vm).sum(dim=2) / v_denom
                    nll_qp = (_huberized_gaussian_nll(pred_qp, yqp, std_qp, err_cap=3.0) * vm).sum(dim=2) / v_denom
                    ep_loss_kb = ep_loss_kb + cfg.aleatoric_nll_weight * (0.5 * nll_p + 0.5 * nll_qp)

                s_eff = (s_mask * v_mask).unsqueeze(0)           # (1, B, T)
                s_sum = s_eff.sum(dim=2)                         # (1, B)
                has_s = (s_sum > 0.0).float()
                s_denom = s_sum.clamp_min(1.0)

                loss_qb = (F.smooth_l1_loss(pred_qb / 4.0, yqb / 4.0, reduction="none") * s_eff).sum(dim=2) / s_denom
                loss_wi = (F.smooth_l1_loss(integ_w / 40.0, yw / 40.0, reduction="none") * s_eff).sum(dim=2) / s_denom
                loss_wf = (F.smooth_l1_loss(fused_w / 40.0, yw / 40.0, reduction="none") * s_eff).sum(dim=2) / s_denom
                loss_w = use_virt_t * loss_wi + (1.0 - use_virt_t) * (0.5 * loss_wi + 0.5 * loss_wf)
                scale_term = cfg.beverage_flow_loss_weight * loss_qb + cfg.cumulative_weight_loss_weight * loss_w
                if train_aleatoric:
                    nll_qb = (_huberized_gaussian_nll(pred_qb, yqb, std_qb, err_cap=2.5) * s_eff).sum(dim=2) / s_denom
                    scale_term = scale_term + cfg.aleatoric_nll_weight * 0.5 * nll_qb
                ep_loss_kb = ep_loss_kb + has_s * scale_term

                # Weak terminal yield integral constraint for no-scale shots.
                b_idx = torch.arange(len(chunk), device=device)
                end_w = integ_w[:, b_idx, (lengths - 1).clamp_min(0)]  # (K, B)
                term_y_exp = term_y.unsqueeze(0).expand_as(end_w)
                loss_term = F.smooth_l1_loss(end_w / 25.0, term_y_exp / 25.0, reduction="none")
                ep_loss_kb = ep_loss_kb + (1.0 - has_s) * term_obs.unsqueeze(0) * cfg.terminal_yield_loss_weight * loss_term

                # Per-member normalized episode weights -> SUM over K so each member's LR is invariant to K!
                reg_b = regime_w_gpu[chunk_t].unsqueeze(0)             # (1, B)
                w_kb = (trust_w.unsqueeze(0) / mean_trust) * reg_b * boot_kb  # (K, B)
                data_loss_per_k = (ep_loss_kb * w_kb).mean(dim=1)     # (K,)
                prior_loss_per_k = (
                    cfg.prior_anchor_weight * model.anchored_prior_loss_per_member()
                    if cfg.prior_anchor_weight > 0.0
                    else torch.zeros_like(data_loss_per_k)
                )
                total_loss = (data_loss_per_k + prior_loss_per_k).sum()
                if not torch.isfinite(total_loss):
                    raise RuntimeError("non-finite hydraulic world-model ensemble training loss encountered")

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm_total)
                optimizer.step()

                # Track mean per-member data loss for clean apples-to-apples logging.
                epoch_loss_sum += float((ep_loss_kb.detach() * w_kb).mean(dim=0).sum().cpu().item())

            mean_ep_loss = epoch_loss_sum / float(n_eps)
            loss_history.append(mean_ep_loss)
            if progress_callback is not None:
                progress_callback(epoch + 1, cfg.epochs, mean_ep_loss)

            # NEUBAY/MOBILE validation early stopping (activated once scheduled-sampling ramp finishes).
            if val_batches and cfg.early_stopping_patience > 0 and epoch >= ramp_den:
                member_scores = self._score_members_val_rollout(model, val_batches, dt_s=dt_s)
                finite_scores = np.sort(member_scores[np.isfinite(member_scores)])
                if len(finite_scores) >= target_k:
                    top_score = float(np.mean(finite_scores[:target_k]))
                    if best_val_score is None or top_score < best_val_score:
                        best_val_score = top_score
                        best_state = {name: t.detach().cpu().clone() for name, t in model.state_dict().items()}
                        best_member_scores = member_scores.copy()
                    if best_patience_ref is None:
                        best_patience_ref = top_score
                        stale_epochs = 0
                    else:
                        rel_improv = (best_patience_ref - top_score) / max(best_patience_ref, 1e-8)
                        if rel_improv > cfg.early_stopping_min_rel_delta:
                            best_patience_ref = top_score
                            stale_epochs = 0
                        else:
                            stale_epochs += 1
                    if stale_epochs >= cfg.early_stopping_patience:
                        break

        if best_state is not None:
            model.load_state_dict({name: t.to(device) for name, t in best_state.items()}, strict=True)

        # NEUBAY pool pruning: select top `ensemble_size` members from `ensemble_pool_size` (e.g. 128 -> 100).
        if k > target_k:
            final_scores = (
                best_member_scores
                if best_member_scores is not None
                else self._score_members_val_rollout(model, val_batches, dt_s=dt_s)
            )
            order_k = np.argsort(final_scores)
            finite_order = [int(i) for i in order_k if np.isfinite(final_scores[int(i)])]
            if len(finite_order) < target_k:
                raise RuntimeError("fewer than ensemble_size finite pool members available after training")
            model = model.select_members(finite_order[:target_k])

        # Post-hoc 1-scalar validation calibration so 1-step & rollout 95% intervals target ~95% coverage tightly.
        if val_batches and val_episodes:
            self._calibrate_pressure_intervals(model, val_batches, dt_s=dt_s)

        model.eval()
        return model, loss_history

    @torch.no_grad()
    def _calibrate_pressure_intervals(
        self,
        model: VectorizedHydraulicGRUEnsemble,
        val_batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        dt_s: float,
    ) -> None:
        """Fit 1-scalar conformal/quantile multipliers on `val` so +/-1.96*s*std lands cleanly at 95% coverage."""
        was_training = model.training
        model.eval()
        prefix_steps = self.config.rollout_prefix_steps
        z1_list: list[np.ndarray] = []
        zr_list: list[np.ndarray] = []

        for x_v, y_v, _sm, v_mask, g0_v in val_batches:
            vm = v_mask.cpu().numpy() > 0.5
            yp = y_v[..., 0].cpu().numpy()

            pp, _pqp, _pqb, _iw, _fw, sp, _sqp, _sqb, _ = model(x_v, dt_s=dt_s, puck_log_g0=g0_v)
            p_m = pp.mean(dim=0).cpu().numpy()
            p_epi = pp.std(dim=0, unbiased=False).cpu().numpy()
            p_ale_var = (sp * sp).mean(dim=0).cpu().numpy()
            p_raw_std = np.sqrt(p_epi * p_epi + p_ale_var)
            if np.any(vm):
                z1_list.append(np.abs(p_m[vm] - yp[vm]) / np.maximum(p_raw_std[vm], 1e-4))

            roll = model.rollout_autoregressive(
                x_v,
                dt_s=dt_s,
                prefix_steps=prefix_steps,
                mask_scale_inputs=True,
                puck_log_g0=g0_v,
            )
            rp = roll.pressure_bar.mean(dim=0).cpu().numpy()
            rp_epi = roll.pressure_bar.std(dim=0, unbiased=False).cpu().numpy()
            rp_ale_var = (roll.aleatoric_pressure_std_bar ** 2).mean(dim=0).cpu().numpy()
            rp_raw_std = np.sqrt(rp_epi * rp_epi + rp_ale_var)
            p0 = min(prefix_steps, max(0, x_v.shape[1] - 1))
            tail_vm = vm.copy()
            tail_vm[:, :p0] = False
            if np.any(tail_vm):
                zr_list.append(np.abs(rp[tail_vm] - yp[tail_vm]) / np.maximum(rp_raw_std[tail_vm], 1e-4))

        if z1_list:
            q95_1 = float(np.quantile(np.concatenate(z1_list), 0.95))
            scale_1 = float(np.clip(q95_1 / 1.96, 0.15, 5.0))
            model.cal_1step_p_scale.fill_(scale_1)
        if zr_list:
            q95_r = float(np.quantile(np.concatenate(zr_list), 0.95))
            scale_r = float(np.clip(q95_r / 1.96, 0.15, 5.0))
            model.cal_rollout_p_scale.fill_(scale_r)
        model.train(was_training)

    @torch.no_grad()
    def predict_episode(
        self,
        model: HydraulicWorldModel,
        episode: HydraulicTrainingEpisode,
        *,
        mask_scale_inputs: bool = False,
    ) -> EpisodePrediction:
        model.eval()
        device = next(model.parameters()).device
        tensors = build_episode_tensors(episode, mask_scale_inputs=mask_scale_inputs)
        x = torch.from_numpy(tensors.inputs).unsqueeze(0).to(device)
        if isinstance(model, VectorizedHydraulicGRUEnsemble):
            g0_t = torch.tensor([float(tensors.puck_log_g0)], dtype=torch.float32, device=device)
            pred_p, pred_qp, pred_qb, integ_w, fused_w, _sp, _sqp, _sqb, _ = model(
                x, dt_s=tensors.dt_s, puck_log_g0=g0_t
            )
            p_mean = pred_p.mean(dim=0).squeeze(0).cpu().numpy().astype(np.float32)
            p_std = pred_p.std(dim=0, unbiased=False).squeeze(0).cpu().numpy().astype(np.float32)
            qp_mean = pred_qp.mean(dim=0).squeeze(0).cpu().numpy().astype(np.float32)
            qb_mean = pred_qb.mean(dim=0).squeeze(0).cpu().numpy().astype(np.float32)
            iw_mean = integ_w.mean(dim=0).squeeze(0).cpu().numpy().astype(np.float32)
            iw_std = integ_w.std(dim=0, unbiased=False).squeeze(0).cpu().numpy().astype(np.float32)
            fw_mean = fused_w.mean(dim=0).squeeze(0).cpu().numpy().astype(np.float32)
            return EpisodePrediction(
                pressure_bar=p_mean,
                pump_flow_ml_s=qp_mean,
                beverage_flow_g_s=qb_mean,
                integrated_weight_g=iw_mean,
                fused_weight_g=fw_mean,
                pressure_epistemic_std_bar=p_std,
                integrated_weight_epistemic_std_g=iw_std,
            )

        pred_p, pred_q_pump, pred_q_bev, integ_w, fused_w, _ = model(x, dt_s=tensors.dt_s)
        return EpisodePrediction(
            pressure_bar=pred_p.squeeze(0).cpu().numpy().astype(np.float32),
            pump_flow_ml_s=pred_q_pump.squeeze(0).cpu().numpy().astype(np.float32),
            beverage_flow_g_s=pred_q_bev.squeeze(0).cpu().numpy().astype(np.float32),
            integrated_weight_g=integ_w.squeeze(0).cpu().numpy().astype(np.float32),
            fused_weight_g=fused_w.squeeze(0).cpu().numpy().astype(np.float32),
        )

    @torch.no_grad()
    def evaluate(
        self,
        model: HydraulicWorldModel,
        episodes: Sequence[HydraulicTrainingEpisode],
        *,
        eval_batch_size: int = 64,
        rollout_eval_limit: int = 1024,
    ) -> HydraulicWorldModelEvalMetrics:
        if not episodes:
            raise ValueError("evaluation episodes must be non-empty")
        model.eval()
        device = next(model.parameters()).device
        is_ens = isinstance(model, VectorizedHydraulicGRUEnsemble)
        ens_k = model.ensemble_size if is_ens else 1
        dt_s = float(episodes[0].dt_s)

        p_sq_err: list[np.ndarray] = []
        q_pump_sq_err: list[np.ndarray] = []
        fused_flow_sq_err: list[np.ndarray] = []
        fused_w_abs_err: list[np.ndarray] = []
        virt_flow_sq_err: list[np.ndarray] = []
        virt_w_abs_err: list[np.ndarray] = []
        virt_term_abs_err: list[float] = []
        fw_baseline_term_abs_err: list[float] = []

        # Posterior uncertainty & calibration accumulators (populated for ensemble models).
        p_epi_list: list[np.ndarray] = []
        p_abs_err_list: list[np.ndarray] = []
        p_ci95_hw_list: list[np.ndarray] = []
        p_cov_hits = 0
        p_cov_total = 0
        w_epi_list: list[np.ndarray] = []
        w_cov_hits = 0
        w_cov_total = 0

        # Autoregressive closed-loop rollout accumulators (populated for ensemble models).
        roll_p_sq: list[np.ndarray] = []
        roll_qp_sq: list[np.ndarray] = []
        roll_w_abs: list[np.ndarray] = []
        roll_term_abs: list[float] = []
        roll_p_ci95_hw_list: list[np.ndarray] = []
        roll_p_cov_hits = 0
        roll_p_cov_total = 0
        cf_dp_list: list[np.ndarray] = []
        cf_dq_list: list[np.ndarray] = []
        cf_done = 0

        cal_1s = float(model.cal_1step_p_scale.item()) if is_ens else 1.0
        cal_r = float(model.cal_rollout_p_scale.item()) if is_ens else 1.0

        scale_count = 0
        no_scale_count = 0
        non_finite = 0

        # Evaluate in padded GPU/CPU batches so evaluating 10k+ episodes at K=100 finishes in seconds.
        fused_all = [build_episode_tensors(ep, mask_scale_inputs=False) for ep in episodes]
        virtual_all = [build_episode_tensors(ep, mask_scale_inputs=True) for ep in episodes]
        bsz = max(1, eval_batch_size)
        prefix_steps = self.config.rollout_prefix_steps

        rollout_done = 0
        for start in range(0, len(episodes), bsz):
            ep_slice = episodes[start : start + bsz]
            f_slice = fused_all[start : start + bsz]
            v_slice = virtual_all[start : start + bsz]
            lengths = [t.inputs.shape[0] for t in f_slice]

            x_f, y_f, _sm, _vm, _lt, _tw, _ty, _to, g0_f = _collate_padded_batch(f_slice, max_steps=None, device=device)
            if is_ens:
                assert isinstance(model, VectorizedHydraulicGRUEnsemble)
                pp, pqp, pqb, piw, pfw, sp, _sqp, sqb, _ = model(x_f, dt_s=dt_s, puck_log_g0=g0_f)
                p_mean_b = pp.mean(dim=0).cpu().numpy()
                p_epi_b = pp.std(dim=0, unbiased=False).cpu().numpy()
                p_ale_var_b = (sp * sp).mean(dim=0).cpu().numpy()
                qp_mean_b = pqp.mean(dim=0).cpu().numpy()
                qb_mean_b = pqb.mean(dim=0).cpu().numpy()
                fw_mean_b = pfw.mean(dim=0).cpu().numpy()
            else:
                pp, pqp, pqb, piw, pfw, _ = model(x_f, dt_s=dt_s)
                p_mean_b = pp.cpu().numpy()
                p_epi_b = None
                p_ale_var_b = None
                qp_mean_b = pqp.cpu().numpy()
                qb_mean_b = pqb.cpu().numpy()
                fw_mean_b = pfw.cpu().numpy()

            # Virtual-scale pass only for episodes in this batch that have real scale telemetry.
            scale_local_idxs = [i for i, ep in enumerate(ep_slice) if ep.has_scale_telemetry]
            virt_qb_map: dict[int, np.ndarray] = {}
            virt_iw_map: dict[int, np.ndarray] = {}
            virt_iw_epi_map: dict[int, np.ndarray] = {}
            virt_iw_tot_std_map: dict[int, np.ndarray] = {}

            if scale_local_idxs:
                v_sub = [v_slice[i] for i in scale_local_idxs]
                x_v, _yv, _smv, _vmv, _ltv, _twv, _tyv, _tov, g0_v = _collate_padded_batch(
                    v_sub, max_steps=None, device=device
                )
                if is_ens:
                    assert isinstance(model, VectorizedHydraulicGRUEnsemble)
                    _vp, _vqp, vqb, viw, _vfw, _vsp, _vsqp, vsqb, _ = model(x_v, dt_s=dt_s, puck_log_g0=g0_v)
                    vqb_m = vqb.mean(dim=0).cpu().numpy()
                    viw_m = viw.mean(dim=0).cpu().numpy()
                    viw_epi = viw.std(dim=0, unbiased=False).cpu().numpy()
                    # Integrated aleatoric variance grows with sqrt(t) along cumulative flow integral.
                    vqb_ale_var = (vsqb * vsqb).mean(dim=0).cpu().numpy()
                    viw_ale_var = np.cumsum(vqb_ale_var * (dt_s * dt_s), axis=1)
                    viw_tot_std = np.sqrt(viw_epi * viw_epi + viw_ale_var)
                    for sub_i, loc_i in enumerate(scale_local_idxs):
                        l_ep = lengths[loc_i]
                        virt_qb_map[loc_i] = vqb_m[sub_i, :l_ep]
                        virt_iw_map[loc_i] = viw_m[sub_i, :l_ep]
                        virt_iw_epi_map[loc_i] = viw_epi[sub_i, :l_ep]
                        virt_iw_tot_std_map[loc_i] = viw_tot_std[sub_i, :l_ep]
                else:
                    _vp, _vqp, vqb, viw, _vfw, _ = model(x_v, dt_s=dt_s)
                    vqb_m = vqb.cpu().numpy()
                    viw_m = viw.cpu().numpy()
                    for sub_i, loc_i in enumerate(scale_local_idxs):
                        l_ep = lengths[loc_i]
                        virt_qb_map[loc_i] = vqb_m[sub_i, :l_ep]
                        virt_iw_map[loc_i] = viw_m[sub_i, :l_ep]

            # Autoregressive closed-loop rollout evaluation on up to `rollout_eval_limit` episodes.
            if is_ens and rollout_done < rollout_eval_limit:
                assert isinstance(model, VectorizedHydraulicGRUEnsemble)
                take = min(len(ep_slice), rollout_eval_limit - rollout_done)
                x_r, _yr, _smr, _vmr, _ltr, _twr, _tyr, _tor, g0_r = _collate_padded_batch(
                    v_slice[:take], max_steps=self.config.max_episode_steps, device=device
                )
                roll = model.rollout_autoregressive(
                    x_r,
                    dt_s=dt_s,
                    prefix_steps=prefix_steps,
                    mask_scale_inputs=True,
                    puck_log_g0=g0_r,
                )
                rp_m = roll.pressure_bar.mean(dim=0).cpu().numpy()
                rp_epi = roll.pressure_bar.std(dim=0, unbiased=False).cpu().numpy()
                rp_ale_var = (roll.aleatoric_pressure_std_bar ** 2).mean(dim=0).cpu().numpy()
                rp_tot_std = np.sqrt(rp_epi * rp_epi + rp_ale_var) * cal_r
                rqp_m = roll.pump_flow_ml_s.mean(dim=0).cpu().numpy()
                rw_m = roll.integrated_weight_g.mean(dim=0).cpu().numpy()

                roll_qb_m = roll.beverage_flow_g_s.mean(dim=0).cpu().numpy()

                # Counterfactual Darcy diagnostic (-3.0 bar P_target from t=40) on up to 256 rollout episodes.
                if cf_done < 256 and x_r.shape[1] >= 24:
                    t_cut = min(40, x_r.shape[1] - 10)
                    p_mode_tail = (
                        (x_r[:, t_cut:, 7] > 0.5)
                        & (x_r[:, t_cut:, 6] > 0.5)
                        & (x_r[:, t_cut:, 1] >= 0.65)
                        & (_vmr[:, t_cut:] > 0.5)
                    )
                    if bool(torch.any(p_mode_tail).item()):
                        x_cf = x_r.clone()
                        x_cf[:, t_cut:, 1] = torch.where(
                            p_mode_tail,
                            torch.clamp(x_r[:, t_cut:, 1] - 0.30, min=0.20),
                            x_r[:, t_cut:, 1],
                        )
                        roll_cf = model.rollout_autoregressive(
                            x_cf,
                            dt_s=dt_s,
                            prefix_steps=prefix_steps,
                            mask_scale_inputs=True,
                            puck_log_g0=g0_r,
                        )
                        cf_mask_np = p_mode_tail.cpu().numpy()
                        cf_p_m = roll_cf.pressure_bar[:, :, t_cut:].mean(dim=0).cpu().numpy()
                        cf_qb_m = roll_cf.beverage_flow_g_s[:, :, t_cut:].mean(dim=0).cpu().numpy()
                        cf_dp_list.append((cf_p_m - rp_m[:, t_cut:])[cf_mask_np])
                        cf_dq_list.append((cf_qb_m - roll_qb_m[:, t_cut:])[cf_mask_np])
                    cf_done += take

                for loc_i in range(take):
                    ep = ep_slice[loc_i]
                    seq = ep.sequence
                    l_r = min(lengths[loc_i], self.config.max_episode_steps)
                    p0 = min(prefix_steps, max(0, l_r - 1))
                    if l_r > p0:
                        p_true = seq.pressure_bar[1 : l_r + 1][p0:]
                        qp_true = seq.pump_flow_ml_s[1 : l_r + 1][p0:]
                        p_pred = rp_m[loc_i, p0:l_r]
                        p_sd = rp_tot_std[loc_i, p0:l_r]
                        roll_p_sq.append((p_pred - p_true) ** 2)
                        roll_qp_sq.append((rqp_m[loc_i, p0:l_r] - qp_true) ** 2)
                        roll_p_ci95_hw_list.append(1.96 * p_sd)
                        roll_p_cov_hits += int(np.sum(np.abs(p_pred - p_true) <= 1.96 * p_sd))
                        roll_p_cov_total += int(len(p_true))
                        if ep.has_scale_telemetry:
                            obs_r = ep.scale_observed_mask[1 : l_r + 1] == 1
                            if np.any(obs_r):
                                roll_w_abs.append(np.abs(rw_m[loc_i, :l_r][obs_r] - seq.weight_g[1 : l_r + 1][obs_r]))
                                last_r = int(np.flatnonzero(obs_r)[-1])
                                roll_term_abs.append(
                                    abs(float(rw_m[loc_i, last_r]) - float(seq.weight_g[1 : l_r + 1][last_r]))
                                )
                rollout_done += take

            for loc_i, ep in enumerate(ep_slice):
                l_ep = lengths[loc_i]
                seq = ep.sequence
                p_pred = p_mean_b[loc_i, :l_ep]
                qp_pred = qp_mean_b[loc_i, :l_ep]
                qb_pred = qb_mean_b[loc_i, :l_ep]
                fw_pred = fw_mean_b[loc_i, :l_ep]

                for arr in (p_pred, qp_pred, qb_pred, fw_pred):
                    non_finite += int(np.sum(~np.isfinite(arr)))

                p_true = seq.pressure_bar[1:]
                qp_true = seq.pump_flow_ml_s[1:]
                p_err = np.abs(p_pred - p_true)
                p_sq_err.append(p_err * p_err)
                q_pump_sq_err.append((qp_pred - qp_true) ** 2)

                if p_epi_b is not None and p_ale_var_b is not None:
                    pe = p_epi_b[loc_i, :l_ep]
                    p_tot_std = np.sqrt(pe * pe + p_ale_var_b[loc_i, :l_ep]) * cal_1s
                    p_epi_list.append(pe)
                    p_abs_err_list.append(p_err)
                    p_ci95_hw_list.append(1.96 * p_tot_std)
                    p_cov_hits += int(np.sum(p_err <= 1.96 * p_tot_std))
                    p_cov_total += int(l_ep)

                if ep.has_scale_telemetry:
                    scale_count += 1
                    obs = ep.scale_observed_mask[1:] == 1
                    if np.any(obs):
                        fused_flow_sq_err.append((qb_pred[obs] - seq.beverage_flow_g_s[1:][obs]) ** 2)
                        fused_w_abs_err.append(np.abs(fw_pred[obs] - seq.weight_g[1:][obs]))

                        vqb_p = virt_qb_map[loc_i]
                        viw_p = virt_iw_map[loc_i]
                        non_finite += int(np.sum(~np.isfinite(viw_p)))
                        virt_flow_sq_err.append((vqb_p[obs] - seq.beverage_flow_g_s[1:][obs]) ** 2)
                        w_err = np.abs(viw_p[obs] - seq.weight_g[1:][obs])
                        virt_w_abs_err.append(w_err)

                        if loc_i in virt_iw_epi_map:
                            w_epi_list.append(virt_iw_epi_map[loc_i][obs])
                            w_sd = virt_iw_tot_std_map[loc_i][obs]
                            w_cov_hits += int(np.sum(w_err <= 1.96 * w_sd))
                            w_cov_total += int(np.sum(obs))

                        last_obs_idx = int(np.flatnonzero(obs)[-1])
                        actual_final_w = float(seq.weight_g[1:][last_obs_idx])
                        virt_term_abs_err.append(abs(float(viw_p[last_obs_idx]) - actual_final_w))
                        if ep.estimated_beverage_flow_g_s is not None:
                            fw_integ = float(
                                np.sum(ep.estimated_beverage_flow_g_s[1 : last_obs_idx + 2]) * ep.dt_s
                            )
                            fw_baseline_term_abs_err.append(abs(fw_integ - actual_final_w))
                else:
                    no_scale_count += 1

        epi_corr: float | None = None
        if p_epi_list and p_abs_err_list:
            all_epi = np.concatenate(p_epi_list).astype(np.float64)
            all_err = np.concatenate(p_abs_err_list).astype(np.float64)
            if np.std(all_epi) > 1e-8 and np.std(all_err) > 1e-8:
                epi_corr = float(np.corrcoef(all_epi, all_err)[0, 1])

        return HydraulicWorldModelEvalMetrics(
            episode_count=len(episodes),
            scale_episode_count=scale_count,
            no_scale_episode_count=no_scale_count,
            pressure_rmse_bar=float(np.sqrt(np.mean(np.concatenate(p_sq_err)))),
            pump_flow_rmse_ml_s=float(np.sqrt(np.mean(np.concatenate(q_pump_sq_err)))),
            scale_fused_flow_rmse_g_s=(
                float(np.sqrt(np.mean(np.concatenate(fused_flow_sq_err)))) if fused_flow_sq_err else None
            ),
            scale_fused_weight_mae_g=(
                float(np.mean(np.concatenate(fused_w_abs_err))) if fused_w_abs_err else None
            ),
            virtual_scale_flow_rmse_g_s=(
                float(np.sqrt(np.mean(np.concatenate(virt_flow_sq_err)))) if virt_flow_sq_err else None
            ),
            virtual_scale_weight_mae_g=(
                float(np.mean(np.concatenate(virt_w_abs_err))) if virt_w_abs_err else None
            ),
            virtual_scale_terminal_mae_g=(
                float(np.mean(virt_term_abs_err)) if virt_term_abs_err else None
            ),
            firmware_baseline_terminal_mae_g=(
                float(np.mean(fw_baseline_term_abs_err)) if fw_baseline_term_abs_err else None
            ),
            non_finite_count=non_finite,
            ensemble_size=ens_k,
            rollout_pressure_rmse_bar=(
                float(np.sqrt(np.mean(np.concatenate(roll_p_sq)))) if roll_p_sq else None
            ),
            rollout_pump_flow_rmse_ml_s=(
                float(np.sqrt(np.mean(np.concatenate(roll_qp_sq)))) if roll_qp_sq else None
            ),
            rollout_virtual_weight_mae_g=(
                float(np.mean(np.concatenate(roll_w_abs))) if roll_w_abs else None
            ),
            rollout_virtual_terminal_mae_g=(
                float(np.mean(roll_term_abs)) if roll_term_abs else None
            ),
            pressure_epistemic_std_bar=(
                float(np.mean(np.concatenate(p_epi_list))) if p_epi_list else None
            ),
            virtual_scale_epistemic_std_g=(
                float(np.mean(np.concatenate(w_epi_list))) if w_epi_list else None
            ),
            pressure_interval_95_coverage=(
                float(p_cov_hits / p_cov_total) if p_cov_total > 0 else None
            ),
            pressure_ci95_half_width_bar=(
                float(np.mean(np.concatenate(p_ci95_hw_list))) if p_ci95_hw_list else None
            ),
            virtual_scale_interval_95_coverage=(
                float(w_cov_hits / w_cov_total) if w_cov_total > 0 else None
            ),
            rollout_pressure_95_coverage=(
                float(roll_p_cov_hits / roll_p_cov_total) if roll_p_cov_total > 0 else None
            ),
            rollout_pressure_ci95_half_width_bar=(
                float(np.mean(np.concatenate(roll_p_ci95_hw_list))) if roll_p_ci95_hw_list else None
            ),
            epistemic_error_correlation=epi_corr,
            counterfactual_pressure_drop_bar=(
                float(np.mean(np.concatenate(cf_dp_list))) if cf_dp_list else None
            ),
            counterfactual_bev_flow_delta_g_s=(
                float(np.mean(np.concatenate(cf_dq_list))) if cf_dq_list else None
            ),
        )


def export_world_model_checkpoint(
    model: HydraulicWorldModel,
    config: HydraulicWorldModelConfig,
    *,
    train_loss_history: Sequence[float] = (),
) -> dict[str, Any]:
    """Serialize model parameters to a pickle-free, zero-trust JSON-safe dictionary.

    Uses v1 JSON list format for `MaskedHydraulicGRUWorldModel` (backward-compatible) and compact
    v2 base64 little-endian float32 encoding for `VectorizedHydraulicGRUEnsemble` (loads K=100 in ms).
    """
    is_ens = isinstance(model, VectorizedHydraulicGRUEnsemble)
    weights: dict[str, Any] = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("anchor_"):
            continue
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype="<f4")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"cannot export non-finite parameter {name}")
        if is_ens:
            weights[name] = {
                "shape": list(arr.shape),
                "dtype": "float32",
                "b64": base64.b64encode(arr.tobytes()).decode("ascii"),
            }
        else:
            weights[name] = {
                "shape": list(arr.shape),
                "values": arr.reshape(-1).tolist(),
            }
    return {
        "format": CHECKPOINT_FORMAT_V2 if is_ens else CHECKPOINT_FORMAT,
        "input_dim": WORLD_MODEL_STEP_INPUT_DIM,
        "config": config.to_dict(),
        "train_loss_history": [float(v) for v in train_loss_history],
        "weights": weights,
    }


def load_world_model_checkpoint(
    checkpoint: dict[str, Any],
    *,
    device: str = "cpu",
) -> tuple[HydraulicWorldModel, HydraulicWorldModelConfig]:
    """Zero-trust loader reconstructing a v1 or v2 world model from a validated JSON-safe checkpoint."""
    if not isinstance(checkpoint, dict):
        raise ValueError("checkpoint must be a dictionary")
    fmt = checkpoint.get("format")
    if fmt not in {CHECKPOINT_FORMAT, CHECKPOINT_FORMAT_V2}:
        raise ValueError(f"unsupported checkpoint format: {fmt!r}")
    if int(checkpoint.get("input_dim", -1)) != WORLD_MODEL_STEP_INPUT_DIM:
        raise ValueError("checkpoint input_dim mismatch")

    raw_weights = checkpoint.get("weights")
    if not isinstance(raw_weights, dict):
        raise ValueError("checkpoint missing weights mapping")

    config = HydraulicWorldModelConfig.from_dict(checkpoint.get("config", {}))
    if fmt == CHECKPOINT_FORMAT_V2:
        head_entry = raw_weights.get("head_bias")
        head_dim = (
            int(head_entry["shape"][-1])
            if isinstance(head_entry, dict) and isinstance(head_entry.get("shape"), list) and head_entry["shape"]
            else (10 if config.dual_limit_physics else 9)
        )
        has_puck_net = "puck_w1_weight" in raw_weights
        puck_b1_entry = raw_weights.get("puck_b1")
        puck_hidden_dim = (
            int(puck_b1_entry["shape"][-1])
            if (
                has_puck_net
                and isinstance(puck_b1_entry, dict)
                and isinstance(puck_b1_entry.get("shape"), list)
                and puck_b1_entry["shape"]
            )
            else config.puck_hidden_dim
        )
        has_poroelastic = "puck_comp_raw" in raw_weights
        model: HydraulicWorldModel = VectorizedHydraulicGRUEnsemble(
            ensemble_size=config.ensemble_size,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dual_limit_physics=(head_dim == 10),
            causal_puck_permeability=has_puck_net,
            puck_hidden_dim=puck_hidden_dim,
            poroelastic_flow_physics=has_poroelastic,
        )
    else:
        model = MaskedHydraulicGRUWorldModel(
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
        )

    expected = {k: v for k, v in model.state_dict().items() if not k.startswith("anchor_")}
    if set(raw_weights.keys()) != set(expected.keys()):
        raise ValueError("checkpoint parameter keys do not match model architecture")

    loaded_state: dict[str, torch.Tensor] = {}
    for name, ref_tensor in expected.items():
        entry = raw_weights[name]
        if not isinstance(entry, dict):
            raise ValueError(f"invalid weight entry for {name}")
        shape = tuple(int(dim) for dim in entry.get("shape", ()))
        if shape != tuple(ref_tensor.shape):
            raise ValueError(f"shape mismatch for {name}: expected {tuple(ref_tensor.shape)}, got {shape}")

        if fmt == CHECKPOINT_FORMAT_V2:
            if entry.get("dtype") != "float32" or not isinstance(entry.get("b64"), str):
                raise ValueError(f"invalid v2 float32 base64 payload for {name}")
            try:
                raw_bytes = base64.b64decode(entry["b64"].encode("ascii"), validate=True)
            except Exception as exc:
                raise ValueError(f"corrupt base64 payload for {name}") from exc
            if len(raw_bytes) != ref_tensor.numel() * 4:
                raise ValueError(f"byte length mismatch for {name}")
            arr = np.frombuffer(raw_bytes, dtype="<f4").astype(np.float32, copy=True)
        else:
            arr = np.asarray(entry.get("values", ()), dtype=np.float32)

        if arr.size != ref_tensor.numel() or not np.all(np.isfinite(arr)):
            raise ValueError(f"invalid or non-finite values for {name}")
        if name in {"cal_1step_p_scale", "cal_rollout_p_scale"} and float(arr.reshape(-1)[0]) <= 0.0:
            raise ValueError(f"calibration scale {name} must be strictly positive")
        loaded_state[name] = torch.from_numpy(arr.reshape(shape))

    model.load_state_dict(loaded_state, strict=True)
    if isinstance(model, VectorizedHydraulicGRUEnsemble):
        model.refresh_prior_anchors()
    target_device = resolve_torch_device(device)
    model.to(target_device)
    model.eval()
    return model, config
