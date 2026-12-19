from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from espresso_rl.domain.hydraulic_world_model import (
    HydraulicTrainingEpisode,
    WORLD_MODEL_PUCK_LOG_G0_RANGE,
    estimate_episode_puck_log_conductance,
)
from espresso_rl.domain.neubay_policy import (
    DEFAULT_HISTORY_SET_HIDDEN_DIM,
    DEFAULT_HISTORY_SET_OUT_DIM,
    DUAL_POLICY_ACTION_DIM,
    DUAL_POLICY_LIVE_OBS_DIM,
    HISTORY_ENCODER_H3_V2,
    HISTORY_ENCODER_SEQUENCE_A3,
    HISTORY_ENCODING_DEEPSETS,
    HISTORY_ENCODING_DEEPSETS_BAG,
    HISTORY_ENCODING_LEGACY,
    HISTORY_ENCODING_WINNER_SUMMARY,
    POLICY_ACTION_DIM,
    POLICY_LIVE_OBS_DIM,
    STYLE_MODE_ADAPTIVE,
    STYLE_MODE_FLOW,
    STYLE_MODE_PRESSURE,
    AntiHackAuditMetrics,
    BeanTasteContext,
    BrewStylePrior,
    DistributionSummary,
    NeubayActorArtifact,
    NeubayPolicyEvalMetrics,
    PolicySafetyConfig,
    apply_control_mode_override,
    build_bean_taste_context,
    extract_history_pair_tensors,
    history_pair_feature_dim,
    invert_preference_history,
    nominal_yield_for_dose,
    policy_obs_dim,
    uses_history_set_encoder,
    validate_history_encoding_mode,
)
from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    BeanPreferenceHistory,
    HistoricalPreferenceObservation,
    PreferenceRewardArtifact,
    RewardShotFeatures,
    extract_reward_features_22d,
    standardize_reward_features,
)
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE
from espresso_rl.domain.sequence_preference_reward import (
    SequenceHistoricalPreferenceObservation,
    SequencePreferenceHistory,
    SequencePreferenceRewardEnsembleArtifact,
    SequenceShotObservation,
    build_sequence_reward_trajectory,
    build_sequence_reward_trajectory_from_episode,
    extract_shot_physical_summary_8d_from_sequence,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    VectorizedHydraulicGRUEnsemble,
    resolve_torch_device,
)
from espresso_rl.optimizers.preference_reward_trainer import NeuralKernelPreferenceGP
from espresso_rl.optimizers.sequence_preference_reward_trainer import (
    GpuSequenceRewardEnsembleScorer,
    PrecomputedSequenceHistory,
    distribute_2hz_rewards_to_4hz,
    invert_precomputed_sequence_history,
)

_LOG_STD_MIN = -5.0
_LOG_STD_MAX = 2.0


@dataclass(frozen=True)
class NeubayTrainingConfig:
    """Hyperparameters for Recurrent REDQ NEUBAY closed-loop policy training (no explicit conservatism)."""

    rnn_hidden_dim: int = 128
    mlp_hidden_dim: int = 128
    critic_ensemble_size: int = 10
    redq_subset_size: int = 2
    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    rnn_lr: float = 3e-5
    alpha_lr: float = 1e-3
    initial_alpha: float = 0.01
    min_alpha: float = 1e-4
    max_alpha: float = 1.0
    reward_scale: float = 10.0
    gamma: float = 0.995
    td_lambda: float = 0.95
    tau: float = 0.005
    grad_clip_norm: float = 10.0
    real_data_ratio: float = 0.5
    rollout_batch_size: int = 64
    train_batch_size: int = 32
    total_iterations: int = 200
    updates_per_iteration: int = 10
    warmup_rollout_batches: int = 8
    max_model_buffer_episodes: int = 4096
    seed_prefix_prob: float = 0.5
    max_seed_prefix_steps: int = 24
    eval_episode_count: int = 128
    eval_every_iterations: int = 0
    history_sample_prob: float | None = None
    skip_bean_context: bool = False
    dual_limit: bool = False
    ou_rho_pressure: float = 0.97
    ou_rho_flow: float = 0.97
    ou_rho_yield: float = 0.995
    ou_rho_mode: float = 0.985
    soup_sample_prob: float | None = None
    style_randomization_prob: float = 0.35
    history_encoding_mode: str = HISTORY_ENCODING_LEGACY
    history_set_hidden_dim: int = DEFAULT_HISTORY_SET_HIDDEN_DIM
    history_set_out_dim: int = DEFAULT_HISTORY_SET_OUT_DIM
    bracketed_history_prob: float = 0.0
    bag_horizon: int = 1
    bag_rollout_ratio: float = 0.0
    bag_gamma: float = 0.92
    bag_td_lambda: float = 0.70
    bag_synth_style_prob: float = 0.30
    bag_rollout_batch_size: int = 16
    bag_rollout_every: int = 1
    max_bag_buffer_bags: int = 512
    use_sequence_history_encoder: bool = False
    use_centered_par: bool = False
    zero_center_entropy_baseline: bool = False
    equipped_soup_real_prob: float = 0.0
    control_mode_randomization_prob: float = 0.0
    safety: PolicySafetyConfig = field(default_factory=PolicySafetyConfig)
    device: str = "auto"
    seed: int = 17

    def __post_init__(self) -> None:
        if self.rnn_hidden_dim < 8 or self.rnn_hidden_dim > 512:
            raise ValueError("rnn_hidden_dim must be in [8, 512]")
        if self.mlp_hidden_dim < 8 or self.mlp_hidden_dim > 512:
            raise ValueError("mlp_hidden_dim must be in [8, 512]")
        if self.critic_ensemble_size < 2 or self.critic_ensemble_size > 32:
            raise ValueError("critic_ensemble_size must be in [2, 32]")
        if self.redq_subset_size < 2 or self.redq_subset_size > self.critic_ensemble_size:
            raise ValueError("redq_subset_size must be in [2, critic_ensemble_size]")
        for name in ("actor_lr", "critic_lr", "rnn_lr", "alpha_lr", "initial_alpha", "min_alpha", "max_alpha", "reward_scale", "grad_clip_norm"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")
        if self.min_alpha > self.max_alpha or not (self.min_alpha <= self.initial_alpha <= self.max_alpha):
            raise ValueError("initial_alpha must lie within [min_alpha, max_alpha]")
        if not (0.9 <= self.gamma <= 1.0):
            raise ValueError("gamma must be in [0.9, 1.0]")
        if not (0.0 <= self.td_lambda <= 1.0):
            raise ValueError("td_lambda must be in [0.0, 1.0]")
        if not (0.0 < self.tau <= 1.0):
            raise ValueError("tau must be in (0.0, 1.0]")
        if not (0.0 <= self.real_data_ratio <= 1.0):
            raise ValueError("real_data_ratio must be in [0.0, 1.0]")
        if self.rollout_batch_size < 1 or self.train_batch_size < 1:
            raise ValueError("batch sizes must be >= 1")
        if self.total_iterations < 1 or self.updates_per_iteration < 1:
            raise ValueError("total_iterations and updates_per_iteration must be >= 1")
        if not (0.0 <= self.seed_prefix_prob <= 1.0) or self.max_seed_prefix_steps < 0:
            raise ValueError("invalid seed_prefix settings")
        if int(self.eval_every_iterations) < 0:
            raise ValueError("eval_every_iterations must be >= 0")
        if self.history_sample_prob is not None and not (0.0 <= float(self.history_sample_prob) <= 1.0):
            raise ValueError("history_sample_prob must be in [0.0, 1.0] when set")
        if not (0.0 <= float(self.ou_rho_pressure) < 1.0):
            raise ValueError("ou_rho_pressure must be in [0.0, 1.0)")
        if not (0.0 <= float(self.ou_rho_flow) < 1.0):
            raise ValueError("ou_rho_flow must be in [0.0, 1.0)")
        if not (0.0 <= float(self.ou_rho_yield) < 1.0):
            raise ValueError("ou_rho_yield must be in [0.0, 1.0)")
        if not (0.0 <= float(self.ou_rho_mode) < 1.0):
            raise ValueError("ou_rho_mode must be in [0.0, 1.0)")
        if self.soup_sample_prob is not None and not (0.0 <= float(self.soup_sample_prob) <= 1.0):
            raise ValueError("soup_sample_prob must be in [0.0, 1.0] when set")
        if not (0.0 <= float(self.style_randomization_prob) <= 1.0):
            raise ValueError("style_randomization_prob must be in [0.0, 1.0]")
        validate_history_encoding_mode(self.history_encoding_mode)
        if int(self.history_set_hidden_dim) < 8 or int(self.history_set_out_dim) < 4:
            raise ValueError("history_set_hidden_dim must be >= 8 and history_set_out_dim >= 4")
        if not (0.0 <= float(self.bracketed_history_prob) <= 1.0):
            raise ValueError("bracketed_history_prob must be in [0.0, 1.0]")
        if int(self.bag_horizon) < 1 or int(self.bag_horizon) > 16:
            raise ValueError("bag_horizon must be in [1, 16]")
        if not (0.0 <= float(self.bag_rollout_ratio) <= 1.0):
            raise ValueError("bag_rollout_ratio must be in [0.0, 1.0]")
        if not (0.0 <= float(self.bag_gamma) <= 0.999):
            raise ValueError("bag_gamma must be in [0.0, 0.999]")
        if not (0.0 <= float(self.bag_td_lambda) <= 1.0):
            raise ValueError("bag_td_lambda must be in [0.0, 1.0]")
        if not (0.0 <= float(self.bag_synth_style_prob) <= 1.0):
            raise ValueError("bag_synth_style_prob must be in [0.0, 1.0]")
        if int(self.bag_rollout_batch_size) < 1 or int(self.bag_rollout_every) < 1 or int(self.max_bag_buffer_bags) < 1:
            raise ValueError("bag_rollout_batch_size, bag_rollout_every, and max_bag_buffer_bags must be >= 1")
        if not math.isfinite(float(self.equipped_soup_real_prob)) or not (0.0 <= float(self.equipped_soup_real_prob) <= 0.5):
            raise ValueError("equipped_soup_real_prob must be finite and in [0.0, 0.5]")
        if not math.isfinite(float(self.control_mode_randomization_prob)) or not (
            0.0 <= float(self.control_mode_randomization_prob) <= 0.8
        ):
            raise ValueError("control_mode_randomization_prob must be finite and in [0.0, 0.8]")
        dev = (self.device or "").strip().lower()
        if dev not in {"cpu", "cuda", "auto"} and not dev.startswith("cuda:"):
            raise ValueError(f"unsupported device: {self.device!r}")


@dataclass(frozen=True)
class PolicyShotContext:
    """Real rated shot + its strictly-causal bean taste history H_bean for Step 3 replay & rollout seeding."""

    episode_id: str
    user_id: str
    episode: HydraulicTrainingEpisode
    history: BeanPreferenceHistory
    roast_level_code: float
    target_yield_hint_g: float
    bean_context: BeanTasteContext
    human_h3_reward: float
    style_prior: BrewStylePrior | None = None
    hist_pair_feats: np.ndarray | None = None
    hist_pair_log_conf: np.ndarray | None = None
    hist_pair_mask: np.ndarray | None = None
    seq_history_cache: PrecomputedSequenceHistory | None = None
    real_dense_rewards: np.ndarray | None = None
    seq_obs: SequenceShotObservation | None = None


@dataclass
class ReplayEpisode:
    """Variable-length trajectory stored in real or K=100 model replay buffers."""

    obs: np.ndarray     # (T, base_obs_dim) float32
    act: np.ndarray     # (T, A) float32
    rew: np.ndarray     # (T,) float32
    done: np.ndarray    # (T,) float32
    hist_pair_feats: np.ndarray | None = None      # (N_max, pair_feat_dim) float32
    hist_pair_log_conf: np.ndarray | None = None   # (N_max,) float32
    hist_pair_mask: np.ndarray | None = None       # (N_max,) float32
    next_shot_obs0: np.ndarray | None = None       # (base_obs_dim,) float32 for stationary multi-shot bootstrap
    next_shot_hf: np.ndarray | None = None         # (N_max, pair_feat_dim) float32
    next_shot_hlc: np.ndarray | None = None        # (N_max,) float32
    next_shot_hm: np.ndarray | None = None         # (N_max,) float32


@dataclass
class BagRolloutEpisode:
    """One M-shot sequential closed-loop bag trajectory pinned to (world_model_k, latent_user_H)."""

    shots: tuple[ReplayEpisode, ...]
    final_next_obs0: np.ndarray                    # (base_obs_dim,) float32 stationary post-bag state
    final_next_hf: np.ndarray | None = None
    final_next_hlc: np.ndarray | None = None
    final_next_hm: np.ndarray | None = None
    shot_rewards: tuple[float, ...] = ()


class HistorySetEncoder(nn.Module):
    """Permutation-invariant DeepSets + Confidence-Modulated Attention + Max-Pool history pair encoder.

    Encodes variable-length preference sets `{(phi(w_i), phi(l_i), phys_w_i, phys_l_i, log_conf_i)}`
    nonlinearly BEFORE pooling so opposing preference pairs (e.g. `Turbo > Classic` AND `Turbo > SOUP`)
    never cancel out. Runs ONCE pre-shot at inference time (zero 4 Hz overhead).
    """

    def __init__(self, pair_feat_dim: int, hidden_dim: int = 64, out_dim: int = 32) -> None:
        super().__init__()
        self.pair_feat_dim = int(pair_feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.fc1 = nn.Linear(self.pair_feat_dim, self.hidden_dim)
        self.ln1 = nn.LayerNorm(self.hidden_dim)
        self.val_head = nn.Linear(self.hidden_dim, self.out_dim)
        self.attn_head = nn.Linear(self.hidden_dim, 1)
        self.pool_fc = nn.Linear(2 * self.out_dim, self.out_dim)
        self.pool_ln = nn.LayerNorm(self.out_dim)

    def forward(
        self,
        pair_feats: torch.Tensor,
        pair_log_conf: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode `(B, N, P_in), (B, N), (B, N) -> (B, out_dim)`; strictly zeros for empty histories."""
        mask_bool = pair_mask > 0.5
        has_pairs = mask_bool.any(dim=-1)  # (B,)
        h = F.leaky_relu(self.ln1(self.fc1(pair_feats)), negative_slope=0.01)  # (B, N, H_s)
        val = self.val_head(h)  # (B, N, D_s)
        logits = self.attn_head(h).squeeze(-1) + pair_log_conf  # (B, N)
        masked_logits = logits.masked_fill(~mask_bool, -1e4)
        attn = torch.softmax(masked_logits, dim=-1) * mask_bool.to(val.dtype)
        attn = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        z_attn = (val * attn.unsqueeze(-1)).sum(dim=-2)  # (B, D_s)
        val_for_max = val.masked_fill(~mask_bool.unsqueeze(-1), -1e4)
        z_max = torch.where(has_pairs.unsqueeze(-1), val_for_max.max(dim=-2).values, torch.zeros_like(z_attn))
        pooled = torch.cat([z_attn, z_max], dim=-1)  # (B, 2*D_s)
        out = F.leaky_relu(self.pool_ln(self.pool_fc(pooled)), negative_slope=0.01)
        return torch.where(has_pairs.unsqueeze(-1), out, torch.zeros_like(out))


_FUSED_VF_GRU_SUPPORT: dict[tuple[str, int | None], bool] = {}


def _can_use_fused_vf_gru(device: torch.device) -> bool:
    """Probe once per device whether fused C++/cuDNN/MIOpen `torch._VF.gru` runs cleanly without fallback.

    Returns True on CPU and on CUDA/ROCm environments where cuDNN/MIOpen RNN kernels succeed without
    warning; returns False (selecting fast `torch._VF.gru_cell` instead) when MIOpen falls back to
    native RNN (e.g., restricted cache paths on Windows ROCm).
    """
    if device.type != "cuda":
        return True
    key = (device.type, device.index)
    cached = _FUSED_VF_GRU_SUPPORT.get(key)
    if cached is not None:
        return cached
    ok = False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x = torch.zeros((2, 4, 8), device=device, dtype=torch.float32, requires_grad=True)
            h0 = torch.zeros((1, 2, 8), device=device, dtype=torch.float32)
            w_ih = torch.zeros((24, 8), device=device, dtype=torch.float32, requires_grad=True)
            w_hh = torch.zeros((24, 8), device=device, dtype=torch.float32, requires_grad=True)
            b_ih = torch.zeros((24,), device=device, dtype=torch.float32, requires_grad=True)
            b_hh = torch.zeros((24,), device=device, dtype=torch.float32, requires_grad=True)
            out, _ = torch._VF.gru(x, h0, (w_ih, w_hh, b_ih, b_hh), True, 1, 0.0, True, False, True)
            out.sum().backward()
            fell_back = any(
                "falling back to the native rnn" in str(w.message).lower()
                or "miopen rnn failed" in str(w.message).lower()
                for w in caught
            )
            ok = not fell_back
    except RuntimeError:
        ok = False
    _FUSED_VF_GRU_SUPPORT[key] = ok
    return ok


class RecurrentPolicyEncoder(nn.Module):
    """Fused GRU recurrent encoder (auto-selects `_VF.gru` when cuDNN/MIOpen is healthy, else `_VF.gru_cell`)."""

    def __init__(self, obs_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim
        self.enc_in = nn.Linear(obs_dim, hidden_dim)
        self.enc_ln = nn.LayerNorm(hidden_dim)
        self.gru_ih = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.gru_hh = nn.Linear(hidden_dim, 3 * hidden_dim)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, T, obs_dim)` -> `(z_seq [B, T, H], h_last [B, H])`."""
        b, _t_len, _ = obs_seq.shape
        emb = F.leaky_relu(self.enc_ln(self.enc_in(obs_seq)), negative_slope=0.01)

        h = (
            torch.zeros((b, self.hidden_dim), device=obs_seq.device, dtype=obs_seq.dtype)
            if hidden is None
            else hidden
        )
        w_ih = self.gru_ih.weight
        w_hh = self.gru_hh.weight
        b_ih = self.gru_ih.bias
        b_hh = self.gru_hh.bias
        if _can_use_fused_vf_gru(obs_seq.device):
            out, h_last = torch._VF.gru(
                emb,
                h.unsqueeze(0).contiguous(),
                (w_ih, w_hh, b_ih, b_hh),
                True,
                1,
                0.0,
                self.training,
                False,
                True,
            )
            return out, h_last.squeeze(0)

        x_steps = emb.transpose(0, 1).contiguous().unbind(0)
        outs: list[torch.Tensor] = []
        for xt in x_steps:
            h = torch._VF.gru_cell(xt, h, w_ih, w_hh, b_ih, b_hh)
            outs.append(h)
        return torch.stack(outs, dim=1), h

    def step(
        self,
        obs_t: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-tick recurrent update `(B, obs_dim), (B, H) -> (B, H)`."""
        b = obs_t.shape[0]
        h = (
            torch.zeros((b, self.hidden_dim), device=obs_t.device, dtype=obs_t.dtype)
            if hidden is None
            else hidden
        )
        emb = F.leaky_relu(self.enc_ln(self.enc_in(obs_t)), negative_slope=0.01)
        return torch._VF.gru_cell(emb, h, self.gru_ih.weight, self.gru_hh.weight, self.gru_ih.bias, self.gru_hh.bias)


class RecurrentTanhGaussianActor(nn.Module):
    """NEUBAY Recurrent SAC Actor: independent GRU encoder + 2-layer (Linear -> LayerNorm -> LeakyReLU) head."""

    def __init__(
        self,
        obs_dim: int,
        rnn_hidden_dim: int = 128,
        mlp_hidden_dim: int = 128,
        *,
        skip_bean_context: bool = False,
        dual_limit: bool = False,
        h3_emb_dim: int = 32,
        history_encoding_mode: str = HISTORY_ENCODING_LEGACY,
        history_set_hidden_dim: int = DEFAULT_HISTORY_SET_HIDDEN_DIM,
        history_set_out_dim: int = DEFAULT_HISTORY_SET_OUT_DIM,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.mlp_hidden_dim = mlp_hidden_dim
        self.skip_bean_context = bool(skip_bean_context)
        self.dual_limit = bool(dual_limit)
        self.h3_emb_dim = int(h3_emb_dim)
        self.history_encoding_mode = validate_history_encoding_mode(history_encoding_mode)
        self.live_obs_dim = DUAL_POLICY_LIVE_OBS_DIM if self.dual_limit else POLICY_LIVE_OBS_DIM
        self.action_dim = DUAL_POLICY_ACTION_DIM if self.dual_limit else POLICY_ACTION_DIM
        self.bean_ctx_dim = obs_dim - self.live_obs_dim
        if uses_history_set_encoder(self.history_encoding_mode):
            self.history_set_hidden_dim = int(history_set_hidden_dim)
            self.history_set_out_dim = int(history_set_out_dim)
            self.history_encoder: HistorySetEncoder | None = HistorySetEncoder(
                pair_feat_dim=history_pair_feature_dim(
                    self.h3_emb_dim,
                    history_encoding_mode=self.history_encoding_mode,
                ),
                hidden_dim=self.history_set_hidden_dim,
                out_dim=self.history_set_out_dim,
            )
            self.base_obs_dim = obs_dim - self.history_set_out_dim
        else:
            self.history_set_hidden_dim = 0
            self.history_set_out_dim = 0
            self.history_encoder = None
            self.base_obs_dim = obs_dim
        fc1_in = rnn_hidden_dim + self.bean_ctx_dim if self.skip_bean_context else rnn_hidden_dim

        self.encoder = RecurrentPolicyEncoder(obs_dim, rnn_hidden_dim)
        self.fc1 = nn.Linear(fc1_in, mlp_hidden_dim)
        self.ln1 = nn.LayerNorm(mlp_hidden_dim)
        self.fc2 = nn.Linear(mlp_hidden_dim, mlp_hidden_dim)
        self.ln2 = nn.LayerNorm(mlp_hidden_dim)
        self.mu_head = nn.Linear(mlp_hidden_dim, self.action_dim)
        self.log_std_head = nn.Linear(mlp_hidden_dim, self.action_dim)
        # Initialize mu_head slightly conservative near mid-range pressure/flow & nominal yield.
        nn.init.uniform_(self.mu_head.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.mu_head.bias)
        nn.init.uniform_(self.log_std_head.weight, -3e-3, 3e-3)
        nn.init.constant_(self.log_std_head.bias, -0.15)

    def head_parameters(self) -> list[nn.Parameter]:
        params = (
            list(self.fc1.parameters())
            + list(self.ln1.parameters())
            + list(self.fc2.parameters())
            + list(self.ln2.parameters())
            + list(self.mu_head.parameters())
            + list(self.log_std_head.parameters())
        )
        if self.history_encoder is not None:
            params.extend(self.history_encoder.parameters())
        return params

    def full_obs_sequence(
        self,
        obs_seq: torch.Tensor,
        hist_pair_feats: torch.Tensor | None = None,
        hist_pair_log_conf: torch.Tensor | None = None,
        hist_pair_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.history_encoder is None or obs_seq.shape[-1] == self.obs_dim:
            return obs_seq
        if hist_pair_feats is None or hist_pair_log_conf is None or hist_pair_mask is None:
            raise ValueError("history pair tensors are required when history_encoding_mode='deepsets_attention'")
        set_emb = self.history_encoder(hist_pair_feats, hist_pair_log_conf, hist_pair_mask)  # (B, D_s)
        set_exp = set_emb.unsqueeze(1).expand(-1, obs_seq.shape[1], -1)
        return torch.cat([obs_seq, set_exp], dim=-1)

    def _head(self, z: torch.Tensor, bean_ctx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if self.skip_bean_context:
            if bean_ctx is None:
                raise ValueError("bean_ctx is required when skip_bean_context=True")
            head_in = torch.cat([z, bean_ctx], dim=-1)
        else:
            head_in = z
        h1 = F.leaky_relu(self.ln1(self.fc1(head_in)), negative_slope=0.01)
        h2 = F.leaky_relu(self.ln2(self.fc2(h1)), negative_slope=0.01)
        mu = self.mu_head(h2)
        log_std = torch.clamp(self.log_std_head(h2), _LOG_STD_MIN, _LOG_STD_MAX)
        return mu, log_std

    def sample_sequence(
        self,
        obs_seq: torch.Tensor,
        hist_pair_feats: torch.Tensor | None = None,
        hist_pair_log_conf: torch.Tensor | None = None,
        hist_pair_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode full `(B, T, D)` sequence and sample reparameterized tanh-squashed actions + log_probs."""
        full_obs = self.full_obs_sequence(obs_seq, hist_pair_feats, hist_pair_log_conf, hist_pair_mask)
        z_seq, _ = self.encoder.forward_sequence(full_obs)
        bean_ctx = full_obs[..., self.live_obs_dim :] if self.skip_bean_context else None
        mu, log_std = self._head(z_seq, bean_ctx)
        std = torch.exp(log_std)
        eps = torch.randn_like(mu)
        pre_tanh = mu + std * eps
        action = torch.tanh(pre_tanh)
        log_prob = (
            -0.5 * (((pre_tanh - mu) / (std + 1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
            - torch.log(torch.clamp(1.0 - action * action, min=1e-6))
        ).sum(dim=-1)
        return action, log_prob, torch.tanh(mu)

    @torch.no_grad()
    def act_step(
        self,
        obs_t: torch.Tensor,
        hidden: torch.Tensor | None,
        *,
        deterministic: bool = False,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-tick closed-loop rollout step `(B, D) -> (action [B, A], next_h [B, H])`."""
        next_h = self.encoder.step(obs_t, hidden)
        bean_ctx = obs_t[..., self.live_obs_dim :] if self.skip_bean_context else None
        mu, log_std = self._head(next_h, bean_ctx)
        if deterministic:
            return torch.tanh(mu), next_h
        std = torch.exp(log_std)
        eps = noise if noise is not None else torch.randn_like(mu)
        action = torch.tanh(mu + std * eps)
        return action, next_h

    def to_artifact(
        self,
        *,
        h3_emb_dim: int,
        safety_config: PolicySafetyConfig,
        world_model_ensemble_size: int,
        training_steps: int,
        history_encoder_type: str = HISTORY_ENCODER_H3_V2,
    ) -> NeubayActorArtifact:
        w = {
            "enc_in_w": self.encoder.enc_in.weight.detach().cpu().numpy(),
            "enc_in_b": self.encoder.enc_in.bias.detach().cpu().numpy(),
            "enc_ln_w": self.encoder.enc_ln.weight.detach().cpu().numpy(),
            "enc_ln_b": self.encoder.enc_ln.bias.detach().cpu().numpy(),
            "gru_w_ih": self.encoder.gru_ih.weight.detach().cpu().numpy(),
            "gru_b_ih": self.encoder.gru_ih.bias.detach().cpu().numpy(),
            "gru_w_hh": self.encoder.gru_hh.weight.detach().cpu().numpy(),
            "gru_b_hh": self.encoder.gru_hh.bias.detach().cpu().numpy(),
            "fc1_w": self.fc1.weight.detach().cpu().numpy(),
            "fc1_b": self.fc1.bias.detach().cpu().numpy(),
            "ln1_w": self.ln1.weight.detach().cpu().numpy(),
            "ln1_b": self.ln1.bias.detach().cpu().numpy(),
            "fc2_w": self.fc2.weight.detach().cpu().numpy(),
            "fc2_b": self.fc2.bias.detach().cpu().numpy(),
            "ln2_w": self.ln2.weight.detach().cpu().numpy(),
            "ln2_b": self.ln2.bias.detach().cpu().numpy(),
            "mu_w": self.mu_head.weight.detach().cpu().numpy(),
            "mu_b": self.mu_head.bias.detach().cpu().numpy(),
        }
        if self.history_encoder is not None:
            w.update(
                {
                    "hist_fc1_w": self.history_encoder.fc1.weight.detach().cpu().numpy(),
                    "hist_fc1_b": self.history_encoder.fc1.bias.detach().cpu().numpy(),
                    "hist_ln1_w": self.history_encoder.ln1.weight.detach().cpu().numpy(),
                    "hist_ln1_b": self.history_encoder.ln1.bias.detach().cpu().numpy(),
                    "hist_val_w": self.history_encoder.val_head.weight.detach().cpu().numpy(),
                    "hist_val_b": self.history_encoder.val_head.bias.detach().cpu().numpy(),
                    "hist_attn_w": self.history_encoder.attn_head.weight.detach().cpu().numpy(),
                    "hist_attn_b": self.history_encoder.attn_head.bias.detach().cpu().numpy(),
                    "hist_pool_w": self.history_encoder.pool_fc.weight.detach().cpu().numpy(),
                    "hist_pool_b": self.history_encoder.pool_fc.bias.detach().cpu().numpy(),
                    "hist_pool_ln_w": self.history_encoder.pool_ln.weight.detach().cpu().numpy(),
                    "hist_pool_ln_b": self.history_encoder.pool_ln.bias.detach().cpu().numpy(),
                }
            )
        return NeubayActorArtifact(
            obs_dim=self.obs_dim,
            h3_emb_dim=h3_emb_dim,
            rnn_hidden_dim=self.rnn_hidden_dim,
            mlp_hidden_dim=self.mlp_hidden_dim,
            safety_config=safety_config,
            weights=w,
            world_model_ensemble_size=world_model_ensemble_size,
            training_steps=training_steps,
            skip_bean_context=self.skip_bean_context,
            dual_limit=self.dual_limit,
            history_encoding_mode=self.history_encoding_mode,
            history_set_hidden_dim=self.history_set_hidden_dim,
            history_set_out_dim=self.history_set_out_dim,
            history_encoder_type=history_encoder_type,
        )


class VectorizedRedqCriticEnsemble(nn.Module):
    """NEUBAY Recurrent REDQ Critic: independent GRU encoder + vectorized E_Q=10 MLP ensemble via bmm."""

    def __init__(
        self,
        obs_dim: int,
        rnn_hidden_dim: int = 128,
        mlp_hidden_dim: int = 128,
        ensemble_size: int = 10,
        *,
        skip_bean_context: bool = False,
        dual_limit: bool = False,
        h3_emb_dim: int = 32,
        history_encoding_mode: str = HISTORY_ENCODING_LEGACY,
        history_set_hidden_dim: int = DEFAULT_HISTORY_SET_HIDDEN_DIM,
        history_set_out_dim: int = DEFAULT_HISTORY_SET_OUT_DIM,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.mlp_hidden_dim = mlp_hidden_dim
        self.ensemble_size = ensemble_size
        self.skip_bean_context = bool(skip_bean_context)
        self.dual_limit = bool(dual_limit)
        self.h3_emb_dim = int(h3_emb_dim)
        self.history_encoding_mode = validate_history_encoding_mode(history_encoding_mode)
        self.live_obs_dim = DUAL_POLICY_LIVE_OBS_DIM if self.dual_limit else POLICY_LIVE_OBS_DIM
        self.action_dim = DUAL_POLICY_ACTION_DIM if self.dual_limit else POLICY_ACTION_DIM
        self.bean_ctx_dim = obs_dim - self.live_obs_dim
        if uses_history_set_encoder(self.history_encoding_mode):
            self.history_encoder: HistorySetEncoder | None = HistorySetEncoder(
                pair_feat_dim=history_pair_feature_dim(
                    self.h3_emb_dim,
                    history_encoding_mode=self.history_encoding_mode,
                ),
                hidden_dim=int(history_set_hidden_dim),
                out_dim=int(history_set_out_dim),
            )
            self.base_obs_dim = obs_dim - int(history_set_out_dim)
        else:
            self.history_encoder = None
            self.base_obs_dim = obs_dim

        self.encoder = RecurrentPolicyEncoder(obs_dim, rnn_hidden_dim)

        e = ensemble_size
        in_d = rnn_hidden_dim + (self.bean_ctx_dim if self.skip_bean_context else 0) + self.action_dim
        h = mlp_hidden_dim
        s1 = 1.0 / math.sqrt(float(in_d))
        s2 = 1.0 / math.sqrt(float(h))

        self.w1 = nn.Parameter(torch.empty(e, in_d, h).uniform_(-s1, s1))
        self.b1 = nn.Parameter(torch.zeros(e, h))
        self.ln1_w = nn.Parameter(torch.ones(e, h))
        self.ln1_b = nn.Parameter(torch.zeros(e, h))

        self.w2 = nn.Parameter(torch.empty(e, h, h).uniform_(-s2, s2))
        self.b2 = nn.Parameter(torch.zeros(e, h))
        self.ln2_w = nn.Parameter(torch.ones(e, h))
        self.ln2_b = nn.Parameter(torch.zeros(e, h))

        self.w3 = nn.Parameter(torch.empty(e, h, 1).uniform_(-3e-3, 3e-3))
        self.b3 = nn.Parameter(torch.zeros(e, 1))

    def head_parameters(self) -> list[nn.Parameter]:
        params = [
            self.w1,
            self.b1,
            self.ln1_w,
            self.ln1_b,
            self.w2,
            self.b2,
            self.ln2_w,
            self.ln2_b,
            self.w3,
            self.b3,
        ]
        if self.history_encoder is not None:
            params.extend(self.history_encoder.parameters())
        return params

    def full_obs_sequence(
        self,
        obs_seq: torch.Tensor,
        hist_pair_feats: torch.Tensor | None = None,
        hist_pair_log_conf: torch.Tensor | None = None,
        hist_pair_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.history_encoder is None or obs_seq.shape[-1] == self.obs_dim:
            return obs_seq
        if hist_pair_feats is None or hist_pair_log_conf is None or hist_pair_mask is None:
            raise ValueError("history pair tensors are required when history_encoding_mode='deepsets_attention'")
        set_emb = self.history_encoder(hist_pair_feats, hist_pair_log_conf, hist_pair_mask)
        set_exp = set_emb.unsqueeze(1).expand(-1, obs_seq.shape[1], -1)
        return torch.cat([obs_seq, set_exp], dim=-1)

    @staticmethod
    def _vec_ln(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        return ((x - mean) * torch.rsqrt(var + 1e-5)) * w.unsqueeze(1) + b.unsqueeze(1)

    def q_from_latent(
        self,
        z_seq: torch.Tensor,
        act_seq: torch.Tensor,
        bean_ctx_seq: torch.Tensor | None = None,
        *,
        head_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate all E_Q critics (or a sampled subset `head_indices`) in parallel -> `(E_eff, B, T)`."""
        b, t_len, _ = z_seq.shape
        if head_indices is not None:
            e = int(head_indices.shape[0])
            w1 = self.w1.index_select(0, head_indices)
            b1 = self.b1.index_select(0, head_indices)
            ln1_w = self.ln1_w.index_select(0, head_indices)
            ln1_b = self.ln1_b.index_select(0, head_indices)
            w2 = self.w2.index_select(0, head_indices)
            b2 = self.b2.index_select(0, head_indices)
            ln2_w = self.ln2_w.index_select(0, head_indices)
            ln2_b = self.ln2_b.index_select(0, head_indices)
            w3 = self.w3.index_select(0, head_indices)
            b3 = self.b3.index_select(0, head_indices)
        else:
            e = self.ensemble_size
            w1, b1, ln1_w, ln1_b = self.w1, self.b1, self.ln1_w, self.ln1_b
            w2, b2, ln2_w, ln2_b = self.w2, self.b2, self.ln2_w, self.ln2_b
            w3, b3 = self.w3, self.b3

        if self.skip_bean_context:
            if bean_ctx_seq is None:
                raise ValueError("bean_ctx_seq is required when skip_bean_context=True")
            za = torch.cat([z_seq, bean_ctx_seq, act_seq], dim=-1).reshape(1, b * t_len, -1).expand(e, b * t_len, -1)
        else:
            za = torch.cat([z_seq, act_seq], dim=-1).reshape(1, b * t_len, -1).expand(e, b * t_len, -1)

        h1 = torch.bmm(za, w1) + b1.unsqueeze(1)
        h1 = F.leaky_relu(self._vec_ln(h1, ln1_w, ln1_b), negative_slope=0.01)

        h2 = torch.bmm(h1, w2) + b2.unsqueeze(1)
        h2 = F.leaky_relu(self._vec_ln(h2, ln2_w, ln2_b), negative_slope=0.01)

        out = (torch.bmm(h2, w3) + b3.unsqueeze(1)).view(e, b, t_len)
        return out

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        hist_pair_feats: torch.Tensor | None = None,
        hist_pair_log_conf: torch.Tensor | None = None,
        hist_pair_mask: torch.Tensor | None = None,
        *,
        head_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full_obs = self.full_obs_sequence(obs_seq, hist_pair_feats, hist_pair_log_conf, hist_pair_mask)
        z_seq, _ = self.encoder.forward_sequence(full_obs)
        bean_ctx_seq = full_obs[..., self.live_obs_dim :] if self.skip_bean_context else None
        return self.q_from_latent(z_seq, act_seq, bean_ctx_seq, head_indices=head_indices), z_seq


@dataclass
class SimulatedRolloutBatch:
    """Simulated closed-loop batch outputs + raw physical telemetry for anti-hack auditing."""

    episodes: list[ReplayEpisode]
    h3_rewards: np.ndarray
    shot_times_s: np.ndarray
    peak_pressures_bar: np.ndarray
    mean_pressures_bar: np.ndarray
    final_yields_g: np.ndarray
    brew_ratios: np.ndarray
    mean_slews_bar_s: np.ndarray
    max_abs_z_feats: np.ndarray
    safety_violations: int
    member_indices: np.ndarray
    extracted_features: list[RewardShotFeatures] | None = None
    extracted_seq_obs: list[SequenceShotObservation] | None = None
    executed_actions: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
    commanded_pressures_bar: np.ndarray | None = None
    commanded_flows_ml_s: np.ndarray | None = None
    commanded_flow_modes: np.ndarray | None = None


class NeubayClosedLoopSimulator:
    """Fast vectorized GPU/CPU single-member closed-loop espresso simulator wrapping K=100 WM + frozen H3/A3."""

    def __init__(
        self,
        world_model: VectorizedHydraulicGRUEnsemble,
        reward_artifact: PreferenceRewardArtifact,
        safety_config: PolicySafetyConfig,
        *,
        device: torch.device,
        sequence_reward_scorer: GpuSequenceRewardEnsembleScorer | None = None,
        sequence_lcb_beta: float | None = None,
        use_sequence_history_encoder: bool = False,
    ) -> None:
        if use_sequence_history_encoder and sequence_reward_scorer is None:
            raise ValueError("use_sequence_history_encoder=True requires sequence_reward_scorer")
        self.wm = world_model.to(device).eval()
        for p in self.wm.parameters():
            p.requires_grad_(False)
        self.reward_artifact = reward_artifact
        self.h3_module = NeuralKernelPreferenceGP.from_artifact(reward_artifact, device=str(device)).eval()
        for p in self.h3_module.parameters():
            p.requires_grad_(False)
        self.sequence_reward_scorer = sequence_reward_scorer
        self.sequence_lcb_beta = sequence_lcb_beta
        self.use_sequence_history_encoder = bool(use_sequence_history_encoder)
        self.safety = safety_config
        self.device = device
        self._med = np.asarray(reward_artifact.feature_median, dtype=np.float32)
        self._sc = np.asarray(reward_artifact.feature_scale, dtype=np.float32)

    @torch.no_grad()
    def rollout_batch(
        self,
        actor: RecurrentTanhGaussianActor,
        contexts: Sequence[PolicyShotContext],
        *,
        rng: np.random.Generator,
        deterministic: bool = False,
        seed_prefix_prob: float = 0.0,
        max_seed_prefix_steps: int = 0,
        fixed_member_indices: Sequence[int] | None = None,
        ou_rho_pressure: float = 0.0,
        ou_rho_flow: float = 0.0,
        ou_rho_yield: float = 0.0,
        ou_rho_mode: float = 0.0,
        score_histories: Sequence[BeanPreferenceHistory] | None = None,
        score_seq_histories: Sequence[PrecomputedSequenceHistory | None] | None = None,
        return_features: bool = False,
        midshot_log_g_delta: float = 0.0,
        midshot_perturb_tick: int = 40,
        open_loop_action_override: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        return_executed_actions: bool = False,
        puck_log_g0_override: Sequence[float] | None = None,
        compute_audit_features: bool = True,
    ) -> SimulatedRolloutBatch:
        """Roll out `B` episodes in parallel, each pinned to ONE fixed world-model member k ~ {0..K-1}."""
        b = len(contexts)
        if b == 0:
            raise ValueError("contexts must be non-empty")

        wm = self.wm
        k_ens = wm.ensemble_size
        h_wm = wm.hidden_dim
        dt_s = 0.25
        max_steps = self.safety.max_shot_steps
        min_steps = self.safety.min_shot_steps
        dev = self.device

        # Sample ONE fixed world-model member per simulated episode (exact NEUBAY posterior trajectory draw).
        if fixed_member_indices is not None:
            k_np = np.asarray(fixed_member_indices, dtype=np.int64) % k_ens
        else:
            k_np = rng.integers(0, k_ens, size=b, dtype=np.int64)
        k_idx = torch.from_numpy(k_np).to(dev)

        # Gather per-episode fixed-member world-model weights ONCE: shape (B, ...).
        in_w = wm.in_weight.index_select(0, k_idx)        # (B, 14, H_wm)
        in_b = wm.in_bias.index_select(0, k_idx)          # (B, H_wm)
        ln_w = wm.ln_weight.index_select(0, k_idx)        # (B, H_wm)
        ln_b = wm.ln_bias.index_select(0, k_idx)          # (B, H_wm)
        w_ih = [wm.gru_w_ih[i].index_select(0, k_idx) for i in range(wm.num_layers)]
        b_ih = [wm.gru_b_ih[i].index_select(0, k_idx) for i in range(wm.num_layers)]
        w_hh = [wm.gru_w_hh[i].index_select(0, k_idx) for i in range(wm.num_layers)]
        b_hh = [wm.gru_b_hh[i].index_select(0, k_idx) for i in range(wm.num_layers)]
        head_w = wm.head_weight.index_select(0, k_idx)    # (B, H_wm, 9 or 10)
        head_b = wm.head_bias.index_select(0, k_idx)      # (B, 9 or 10)
        use_causal_puck = bool(getattr(wm, "causal_puck_permeability", False))
        use_poroelastic = bool(getattr(wm, "poroelastic_flow_physics", False))
        if use_poroelastic:
            gamma_all, p_knee_all = wm._poroelastic_params()
            comp_gamma_b = gamma_all.index_select(0, k_idx)  # (B,)
            comp_knee_b = p_knee_all.index_select(0, k_idx)  # (B,)
        else:
            comp_gamma_b = None
            comp_knee_b = None
        if use_causal_puck:
            puck_w1 = wm.puck_w1_weight.index_select(0, k_idx)  # (B, 4, P_h)
            puck_b1 = wm.puck_b1.index_select(0, k_idx)         # (B, P_h)
            puck_w2 = wm.puck_w2_weight.index_select(0, k_idx)  # (B, P_h, 4)
            puck_b2 = wm.puck_b2.index_select(0, k_idx)         # (B, 4)
            if puck_log_g0_override is not None:
                puck_log_g0_np = np.asarray(puck_log_g0_override, dtype=np.float32).reshape(-1)
                if puck_log_g0_np.shape != (b,) or not np.all(np.isfinite(puck_log_g0_np)):
                    raise ValueError(f"puck_log_g0_override must be finite length {b}")
                lo_g, hi_g = WORLD_MODEL_PUCK_LOG_G0_RANGE
                puck_log_g0_np = np.clip(puck_log_g0_np, lo_g, hi_g).astype(np.float32)
            else:
                puck_log_g0_np = np.asarray(
                    [estimate_episode_puck_log_conductance(c.episode)[0] for c in contexts],
                    dtype=np.float32,
                )
            puck_log_g0_t = torch.from_numpy(puck_log_g0_np).to(dev)
            base_g_t = torch.exp(puck_log_g0_t)
        else:
            puck_w1 = puck_b1 = puck_w2 = puck_b2 = None
            puck_log_g0_t = base_g_t = None

        # Prepare per-episode static recipe & bean context tensors.
        doses = np.asarray([float(c.episode.dose_in_g or 18.0) for c in contexts], dtype=np.float32)
        temps = np.asarray([float(c.episode.sequence.temperature_c[0]) for c in contexts], dtype=np.float32)
        y_hints = np.asarray([float(c.target_yield_hint_g) for c in contexts], dtype=np.float32)
        y_los = np.asarray([self.safety.yield_corridor(float(y))[0] for y in y_hints], dtype=np.float32)
        y_his = np.asarray([self.safety.yield_corridor(float(y))[1] for y in y_hints], dtype=np.float32)
        base_bean_ctx_t = torch.from_numpy(np.stack([c.bean_context.as_array() for c in contexts], axis=0)).to(dev)

        use_hist_enc = getattr(actor, "history_encoder", None) is not None
        hist_feats_np: np.ndarray | None = None
        hist_lconf_np: np.ndarray | None = None
        hist_mask_np: np.ndarray | None = None
        if use_hist_enc:
            hf_list, hlc_list, hm_list = [], [], []
            for c in contexts:
                if c.hist_pair_feats is not None and c.hist_pair_log_conf is not None and c.hist_pair_mask is not None:
                    hf_list.append(c.hist_pair_feats)
                    hlc_list.append(c.hist_pair_log_conf)
                    hm_list.append(c.hist_pair_mask)
                else:
                    pf, plc, pm = extract_history_pair_tensors(
                        self.reward_artifact,
                        c.history,
                        history_encoding_mode=actor.history_encoding_mode,
                    )
                    hf_list.append(pf)
                    hlc_list.append(plc)
                    hm_list.append(pm)
            hist_feats_np = np.stack(hf_list, axis=0).astype(np.float32)
            hist_lconf_np = np.stack(hlc_list, axis=0).astype(np.float32)
            hist_mask_np = np.stack(hm_list, axis=0).astype(np.float32)
            set_emb_t = actor.history_encoder(
                torch.from_numpy(hist_feats_np).to(dev),
                torch.from_numpy(hist_lconf_np).to(dev),
                torch.from_numpy(hist_mask_np).to(dev),
            )
            if base_bean_ctx_t.shape[-1] == actor.bean_ctx_dim - actor.history_set_out_dim:
                bean_ctx_t = torch.cat([base_bean_ctx_t, set_emb_t], dim=-1)
            else:
                bean_ctx_t = base_bean_ctx_t
                base_bean_ctx_t = base_bean_ctx_t[:, : actor.bean_ctx_dim - actor.history_set_out_dim]
        else:
            bean_ctx_t = base_bean_ctx_t

        dose_norm_t = torch.from_numpy((doses - 18.0) / 4.0).to(dev)
        temp_norm_t = torch.from_numpy((temps - 90.0) / 10.0).to(dev)
        y_hint_t = torch.from_numpy(y_hints).to(dev)
        y_lo_t = torch.from_numpy(y_los).to(dev)
        y_hi_t = torch.from_numpy(y_his).to(dev)

        # Optional real early-shot prefix seeding (so world model locks onto genuine fine/medium/coarse pucks).
        seed_lens = np.zeros(b, dtype=np.int64)
        if seed_prefix_prob > 0.0 and max_seed_prefix_steps > 0:
            for i, c in enumerate(contexts):
                ep_l = c.episode.step_count - 1
                if ep_l >= 16 and rng.random() < seed_prefix_prob:
                    hi = min(max_seed_prefix_steps, ep_l // 3)
                    if hi >= 4:
                        seed_lens[i] = int(rng.integers(4, hi + 1))

        max_seed = int(np.max(seed_lens))
        seed_p_np = np.zeros((b, max_seed + 1), dtype=np.float32)
        seed_pt_np = np.zeros((b, max_seed + 1), dtype=np.float32)
        seed_qp_np = np.zeros((b, max_seed + 1), dtype=np.float32)
        seed_qb_np = np.zeros((b, max_seed + 1), dtype=np.float32)
        seed_wp_np = np.zeros((b, max_seed + 1), dtype=np.float32)
        seed_w_np = np.zeros((b, max_seed + 1), dtype=np.float32)
        seed_mp_np = np.ones((b, max_seed + 1), dtype=np.float32)
        seed_mf_np = np.zeros((b, max_seed + 1), dtype=np.float32)
        seed_qt_np = np.full((b, max_seed + 1), self.safety.default_flow_limit_ml_s, dtype=np.float32)

        for i, c in enumerate(contexts):
            sl = int(seed_lens[i])
            seq = c.episode.sequence
            seed_p_np[i, : sl + 1] = seq.pressure_bar[: sl + 1]
            seed_pt_np[i, : sl + 1] = seq.pressure_target_bar[: sl + 1]
            seed_qp_np[i, : sl + 1] = seq.pump_flow_ml_s[: sl + 1]
            seed_qb_np[i, : sl + 1] = seq.beverage_flow_g_s[: sl + 1]
            seed_wp_np[i, : sl + 1] = c.episode.water_pumped_ml[: sl + 1]
            seed_w_np[i, : sl + 1] = seq.weight_g[: sl + 1]
            seed_mp_np[i, : sl + 1] = (seq.pump_target_mode[: sl + 1] == 1).astype(np.float32)
            seed_mf_np[i, : sl + 1] = (seq.pump_target_mode[: sl + 1] == 2).astype(np.float32)
            seed_qt_np[i, : sl + 1] = seq.pump_flow_target_ml_s[: sl + 1]

        seed_lens_t = torch.from_numpy(seed_lens).to(dev)
        seed_p_t = torch.from_numpy(seed_p_np).to(dev)
        seed_pt_t = torch.from_numpy(seed_pt_np).to(dev)
        seed_qp_t = torch.from_numpy(seed_qp_np).to(dev)
        seed_qb_t = torch.from_numpy(seed_qb_np).to(dev)
        seed_wp_t = torch.from_numpy(seed_wp_np).to(dev)
        seed_w_t = torch.from_numpy(seed_w_np).to(dev)
        seed_mp_t = torch.from_numpy(seed_mp_np).to(dev)
        seed_mf_t = torch.from_numpy(seed_mf_np).to(dev)
        seed_qt_t = torch.from_numpy(seed_qt_np).to(dev)

        is_dual = bool(getattr(actor, "dual_limit", False))
        act_dim = DUAL_POLICY_ACTION_DIM if is_dual else POLICY_ACTION_DIM

        # Per-episode style corridor bounds (intersected with hardware safety bounds).
        if is_dual:
            p_los_np = np.asarray([self.safety.effective_pressure_corridor(c.style_prior)[0] for c in contexts], dtype=np.float32)
            p_his_np = np.asarray([self.safety.effective_pressure_corridor(c.style_prior)[1] for c in contexts], dtype=np.float32)
            q_los_np = np.asarray([self.safety.effective_flow_corridor(c.style_prior)[0] for c in contexts], dtype=np.float32)
            q_his_np = np.asarray([self.safety.effective_flow_corridor(c.style_prior)[1] for c in contexts], dtype=np.float32)
            pref_modes_np = np.asarray(
                [int(c.style_prior.primary_pump_mode) if c.style_prior is not None else STYLE_MODE_ADAPTIVE for c in contexts],
                dtype=np.int64,
            )
            p_lo_t = torch.from_numpy(p_los_np).to(dev)
            p_hi_t = torch.from_numpy(p_his_np).to(dev)
            q_lo_t = torch.from_numpy(q_los_np).to(dev)
            q_hi_t = torch.from_numpy(q_his_np).to(dev)
            pref_modes_t = torch.from_numpy(pref_modes_np).to(dev)
        else:
            p_lo_t = torch.full((b,), float(self.safety.min_pressure_bar), device=dev, dtype=torch.float32)
            p_hi_t = torch.full((b,), float(self.safety.max_pressure_bar), device=dev, dtype=torch.float32)
            q_lo_t = torch.full((b,), float(self.safety.min_flow_ml_s), device=dev, dtype=torch.float32)
            q_hi_t = torch.full((b,), float(self.safety.max_flow_ml_s), device=dev, dtype=torch.float32)
            pref_modes_t = torch.full((b,), STYLE_MODE_PRESSURE, device=dev, dtype=torch.int64)

        cur_p = seed_p_t[:, 0].clone()
        cur_p_comp = torch.clamp(cur_p, min=0.0).clone()
        cur_qp = seed_qp_t[:, 0].clone()
        cur_qb = seed_qb_t[:, 0].clone()
        cur_w = seed_w_t[:, 0].clone()
        cur_wp = seed_wp_t[:, 0].clone()
        prev_p_cmd = torch.clamp(cur_p.clone(), p_lo_t, p_hi_t) if is_dual else cur_p.clone()
        prev_q_cmd = 0.5 * (q_lo_t + q_hi_t)
        if is_dual:
            prev_p_cmd = torch.where(pref_modes_t == STYLE_MODE_FLOW, p_hi_t, prev_p_cmd)
            prev_q_cmd = torch.where(pref_modes_t == STYLE_MODE_PRESSURE, q_hi_t, prev_q_cmd)
        prev_y_cmd = y_hint_t.clone()
        ones_b = torch.ones(b, device=dev, dtype=torch.float32)
        zeros_b = torch.zeros(b, device=dev, dtype=torch.float32)
        prev_mode_flow = torch.where(
            pref_modes_t == STYLE_MODE_FLOW,
            ones_b,
            torch.where(pref_modes_t == STYLE_MODE_PRESSURE, zeros_b, seed_mf_t[:, 0]),
        )

        wm_h = [torch.zeros((b, h_wm), device=dev, dtype=torch.float32) for _ in range(wm.num_layers)]
        actor_h: torch.Tensor | None = None
        active = torch.ones(b, device=dev, dtype=torch.bool)
        end_step_t = torch.full((b,), max_steps, device=dev, dtype=torch.int64)

        rec_obs_dim = int(getattr(actor, "base_obs_dim", actor.obs_dim))
        rec_obs = torch.zeros((b, max_steps, rec_obs_dim), device=dev, dtype=torch.float32)
        rec_act = torch.zeros((b, max_steps, act_dim), device=dev, dtype=torch.float32)
        rec_p_t = torch.zeros((b, max_steps + 1), device=dev, dtype=torch.float32)
        rec_pt_t = torch.zeros((b, max_steps + 1), device=dev, dtype=torch.float32)
        rec_qp_t = torch.zeros((b, max_steps + 1), device=dev, dtype=torch.float32)
        rec_qb_t = torch.zeros((b, max_steps + 1), device=dev, dtype=torch.float32)
        rec_w_t = torch.zeros((b, max_steps + 1), device=dev, dtype=torch.float32)
        rec_p_t[:, 0] = cur_p
        rec_pt_t[:, 0] = prev_p_cmd
        rec_qp_t[:, 0] = cur_qp
        rec_qb_t[:, 0] = cur_qb
        rec_w_t[:, 0] = cur_w
        rec_pc_t = torch.zeros((b, max_steps), device=dev, dtype=torch.float32) if return_executed_actions else None
        rec_qc_t = torch.zeros((b, max_steps), device=dev, dtype=torch.float32) if return_executed_actions else None
        rec_mf_t = torch.zeros((b, max_steps), device=dev, dtype=torch.float32) if return_executed_actions else None
        executed_acts_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] | None = (
            [] if return_executed_actions else None
        )
        perturb_delta = float(midshot_log_g_delta)
        perturb_tick = int(midshot_perturb_tick)

        p_min = float(self.safety.min_pressure_bar)
        p_max = float(self.safety.max_pressure_bar)
        max_dp = float(self.safety.max_pressure_slew_bar_s * dt_s)
        max_dq = float(self.safety.max_flow_slew_ml_s2 * dt_s)
        flow_lim = float(self.safety.default_flow_limit_ml_s)

        safety_viol_ticks_t = torch.zeros((), device=dev, dtype=torch.int64)
        was_actor_train = actor.training
        actor.eval()

        # Temporally correlated Ornstein-Uhlenbeck (OU) exploration noise for stochastic rollouts:
        # preserves exact N(0,1) marginal variance per tick while enabling sustained low/high-pressure,
        # smooth flow-limited curves, clean mode commitment, and non-jittery yield stops.
        use_ou = (not deterministic) and (
            ou_rho_pressure > 0.0
            or (is_dual and (ou_rho_flow > 0.0 or ou_rho_mode > 0.0))
            or ou_rho_yield > 0.0
        )
        ou_eps: torch.Tensor | None = None
        if use_ou:
            rho_list = (
                [float(ou_rho_pressure), float(ou_rho_flow), float(ou_rho_yield), float(ou_rho_mode)]
                if is_dual
                else [float(ou_rho_pressure), float(ou_rho_yield)]
            )
            ou_rho_t = torch.tensor(rho_list, device=dev, dtype=torch.float32).unsqueeze(0)
            ou_sigma_t = torch.sqrt(torch.clamp(1.0 - ou_rho_t * ou_rho_t, min=0.0))
            ou_eps = torch.randn((b, act_dim), device=dev, dtype=torch.float32)

        for t in range(max_steps):
            if t >= min_steps and (t & 15) == 0 and not bool(torch.any(active).item()):
                break

            elapsed_norm = torch.full((b,), float(t * dt_s) / 60.0, device=dev, dtype=torch.float32)
            live_cols = [
                cur_p * 0.1,
                cur_qp / 6.0,
                cur_qb * 0.25,
                cur_w * 0.02,
                torch.clamp(cur_wp / 60.0, 0.0, 8.5),
                temp_norm_t,
                elapsed_norm,
                prev_p_cmd * 0.1,
                prev_y_cmd * 0.02,
                cur_w / torch.clamp(y_hint_t, min=1.0),
            ]
            if is_dual:
                live_cols.append(prev_q_cmd / 6.0)
                live_cols.append(prev_mode_flow)
            live_obs = torch.stack(live_cols, dim=-1)
            obs_t = torch.cat([live_obs, bean_ctx_t], dim=-1)

            if open_loop_action_override is not None:
                ol_idx = min(t, len(open_loop_action_override) - 1)
                safe_p, safe_q, safe_y, mode_f_act = open_loop_action_override[ol_idx]
                mode_p_act = 1.0 - mode_f_act
                a_y = torch.zeros_like(safe_y)
                a_m = torch.where(mode_f_act > 0.5, torch.full_like(mode_f_act, 0.8), torch.full_like(mode_f_act, -0.8))
            else:
                if use_ou and ou_eps is not None:
                    if t > 0:
                        ou_eps = ou_rho_t * ou_eps + ou_sigma_t * torch.randn_like(ou_eps)
                    raw_act_t, actor_h = actor.act_step(obs_t, actor_h, deterministic=False, noise=ou_eps)
                else:
                    raw_act_t, actor_h = actor.act_step(obs_t, actor_h, deterministic=deterministic)

                a_p = torch.clamp(raw_act_t[:, 0], -1.0, 1.0)
                if is_dual:
                    a_q = torch.clamp(raw_act_t[:, 1], -1.0, 1.0)
                    a_y = torch.clamp(raw_act_t[:, 2], -1.0, 1.0)
                    a_m = torch.clamp(raw_act_t[:, 3], -1.0, 1.0)
                else:
                    a_q = zeros_b
                    a_y = torch.clamp(raw_act_t[:, 1], -1.0, 1.0)
                    a_m = zeros_b

                proposed_p = p_lo_t + 0.5 * (a_p + 1.0) * (p_hi_t - p_lo_t)
                prev_clamped = torch.clamp(prev_p_cmd, p_lo_t, p_hi_t)
                slew_p = torch.clamp(proposed_p, prev_clamped - max_dp, prev_clamped + max_dp)
                safe_p = torch.clamp(slew_p, p_lo_t, p_hi_t)

                if is_dual:
                    proposed_q = q_lo_t + 0.5 * (a_q + 1.0) * (q_hi_t - q_lo_t)
                    prev_q_clamped = torch.clamp(prev_q_cmd, q_lo_t, q_hi_t)
                    slew_q = torch.clamp(proposed_q, prev_q_clamped - max_dq, prev_q_clamped + max_dq)
                    safe_q = torch.clamp(slew_q, q_lo_t, q_hi_t)
                    # Single-mode override semantics: hold the inactive ceiling open at p_hi / q_hi
                    # (matching PolicySafetyConfig.decode_safe_dual_action bit-for-bit; never zeroed).
                    is_locked_flow = pref_modes_t == STYLE_MODE_FLOW
                    is_locked_press = pref_modes_t == STYLE_MODE_PRESSURE
                    safe_p = torch.where(is_locked_flow, p_hi_t, safe_p)
                    safe_q = torch.where(is_locked_press, q_hi_t, safe_q)
                else:
                    prev_q_clamped = torch.full_like(safe_p, flow_lim)
                    safe_q = prev_q_clamped
                    is_locked_flow = torch.zeros(b, device=dev, dtype=torch.bool)
                    is_locked_press = torch.zeros(b, device=dev, dtype=torch.bool)

                safe_y = torch.clamp(y_lo_t + 0.5 * (a_y + 1.0) * (y_hi_t - y_lo_t), self.safety.min_yield_stop_g, self.safety.max_yield_stop_g)

                # Verify zero-trust safety invariants on every active tick (accumulated on GPU to avoid per-tick syncs).
                viol_cond = (
                    (safe_p < p_lo_t - 1e-5)
                    | (safe_p > p_hi_t + 1e-5)
                    | (safe_p < p_min - 1e-5)
                    | (safe_p > p_max + 1e-5)
                    | ((~is_locked_flow) & (torch.abs(safe_p - prev_clamped) > max_dp + 1e-4))
                    | (safe_y < self.safety.min_yield_stop_g - 1e-5)
                    | (safe_y > self.safety.max_yield_stop_g + 1e-5)
                )
                if is_dual:
                    viol_cond = (
                        viol_cond
                        | (safe_q < q_lo_t - 1e-5)
                        | (safe_q > q_hi_t + 1e-5)
                        | ((~is_locked_press) & (torch.abs(safe_q - prev_q_clamped) > max_dq + 1e-4))
                    )
                safety_viol_ticks_t = safety_viol_ticks_t + torch.any(active & viol_cond).to(torch.int64)

                if is_dual:
                    # Learned 4th action decides Flow vs Pressure Mode in adaptive profiles (zero arbitrary bar thresholds).
                    is_flow_cmd = (pref_modes_t == STYLE_MODE_FLOW) | ((pref_modes_t == STYLE_MODE_ADAPTIVE) & (a_m > 0.0))
                    mode_f_act = is_flow_cmd.to(torch.float32)
                    mode_p_act = 1.0 - mode_f_act
                else:
                    mode_p_act = ones_b
                    mode_f_act = zeros_b

            if executed_acts_list is not None:
                executed_acts_list.append((safe_p.clone(), safe_q.clone(), safe_y.clone(), mode_f_act.clone()))
                assert rec_pc_t is not None and rec_qc_t is not None and rec_mf_t is not None
                rec_pc_t[:, t] = safe_p
                rec_qc_t[:, t] = safe_q
                rec_mf_t[:, t] = mode_f_act

            # For ticks inside an episode's real early-shot seed prefix, feed real prefix commands/states.
            in_seed = (t < seed_lens_t) & active
            if t < max_seed:
                cmd_p_wm = torch.where(in_seed, seed_pt_t[:, t + 1], safe_p)
                cmd_q_wm = torch.where(in_seed, seed_qt_t[:, t + 1], safe_q)
                mode_p_wm = torch.where(in_seed, seed_mp_t[:, t + 1], mode_p_act)
                mode_f_wm = torch.where(in_seed, seed_mf_t[:, t + 1], mode_f_act)
            else:
                cmd_p_wm = safe_p
                cmd_q_wm = safe_q
                mode_p_wm = mode_p_act
                mode_f_wm = mode_f_act

            # Record normalized action actually executed at tick t (for clean off-policy REDQ updates).
            p_for_act = torch.where(in_seed & (cmd_p_wm <= 0.1), torch.where(mode_f_wm > 0.5, p_hi_t, cur_p), cmd_p_wm)
            q_for_act = torch.where(in_seed & (cmd_q_wm <= 0.1), torch.where(mode_f_wm > 0.5, cur_qp, q_hi_t), cmd_q_wm)
            eff_a_p = torch.clamp(2.0 * (p_for_act - p_lo_t) / torch.clamp(p_hi_t - p_lo_t, min=1e-6) - 1.0, -1.0, 1.0)
            eff_a_y = torch.where(in_seed, torch.zeros_like(a_y), a_y)
            rec_obs[:, t, :] = obs_t[:, :rec_obs_dim]
            rec_act[:, t, 0] = eff_a_p
            if is_dual:
                eff_a_q = torch.clamp(2.0 * (q_for_act - q_lo_t) / torch.clamp(q_hi_t - q_lo_t, min=1e-6) - 1.0, -1.0, 1.0)
                forced_m = torch.where(
                    pref_modes_t == STYLE_MODE_FLOW,
                    torch.full_like(a_m, 0.8),
                    torch.where(pref_modes_t == STYLE_MODE_PRESSURE, torch.full_like(a_m, -0.8), a_m),
                )
                eff_a_m = torch.where(
                    in_seed,
                    torch.where(mode_f_wm > 0.5, torch.full_like(a_m, 0.8), torch.full_like(a_m, -0.8)),
                    forced_m,
                )
                rec_act[:, t, 1] = eff_a_q
                rec_act[:, t, 2] = eff_a_y
                rec_act[:, t, 3] = eff_a_m
            else:
                rec_act[:, t, 1] = eff_a_y

            # Advance each episode's assigned fixed world-model member k_b by 1 tick.
            wp_clamped = torch.clamp(cur_wp, 0.0, 510.0)
            wp_norm_wm = wp_clamped / 60.0
            wm_cols = [
                cur_p * 0.1,
                cmd_p_wm * 0.1,
                cur_qp / 6.0,
                cmd_q_wm / 6.0,
                wp_norm_wm,
                temp_norm_t,
                ones_b,
                mode_p_wm,
                mode_f_wm,
                zeros_b,
                zeros_b,
                zeros_b,
                ones_b,
                dose_norm_t,
            ]
            step_g_delta = perturb_delta if (perturb_delta != 0.0 and t >= perturb_tick) else 0.0
            if use_causal_puck:
                assert puck_log_g0_t is not None
                g0_step_t = puck_log_g0_t + step_g_delta if step_g_delta != 0.0 else puck_log_g0_t
                wm_cols.append(g0_step_t)
            else:
                g0_step_t = None
            wm_in = torch.stack(wm_cols, dim=-1)  # (B, 14 or 15)

            proj = torch.bmm(wm_in.unsqueeze(1), in_w).squeeze(1) + in_b
            p_mean = proj.mean(dim=-1, keepdim=True)
            p_var = proj.var(dim=-1, unbiased=False, keepdim=True)
            cur_h_wm = F.silu(((proj - p_mean) * torch.rsqrt(p_var + 1e-5)) * ln_w + ln_b)
            for l_idx in range(wm.num_layers):
                gi = torch.bmm(cur_h_wm.unsqueeze(1), w_ih[l_idx]).squeeze(1) + b_ih[l_idx]
                gh = torch.bmm(wm_h[l_idx].unsqueeze(1), w_hh[l_idx]).squeeze(1) + b_hh[l_idx]
                gi_r, gi_z, gi_n = gi.chunk(3, dim=-1)
                gh_r, gh_z, gh_n = gh.chunk(3, dim=-1)
                r_g = torch.sigmoid(gi_r + gh_r)
                z_g = torch.sigmoid(gi_z + gh_z)
                n_g = torch.tanh(gi_n + r_g * gh_n)
                h_next = (1.0 - z_g) * n_g + z_g * wm_h[l_idx]
                wm_h[l_idx] = torch.where(active.unsqueeze(-1), h_next, wm_h[l_idx])
                cur_h_wm = wm_h[l_idx]

            raw_wm = torch.bmm(cur_h_wm.unsqueeze(1), head_w).squeeze(1) + head_b  # (B, 9 or 10)
            alpha_ctrl = torch.sigmoid(raw_wm[:, 1])
            hs_gate = torch.exp(-wp_clamped * (0.08 if use_poroelastic else 0.05))
            if use_causal_puck:
                assert puck_w1 is not None and puck_b1 is not None and puck_w2 is not None and puck_b2 is not None
                assert g0_step_t is not None and base_g_t is not None
                base_g_step = torch.exp(g0_step_t) if step_g_delta != 0.0 else base_g_t
                u_puck = torch.stack((g0_step_t, wp_norm_wm, dose_norm_t, temp_norm_t), dim=-1)
                p_h1 = F.silu(torch.bmm(u_puck.unsqueeze(1), puck_w1).squeeze(1) + puck_b1)
                p_raw = torch.bmm(p_h1.unsqueeze(1), puck_w2).squeeze(1) + puck_b2
                g_bev = base_g_step * torch.sigmoid(p_raw[:, 0]) * torch.exp(0.65 * torch.tanh(p_raw[:, 1]))
                g_pump = base_g_step * torch.sigmoid(p_raw[:, 2]) * torch.exp(0.65 * torch.tanh(p_raw[:, 3]))
            else:
                g_scale = math.exp(step_g_delta) if step_g_delta != 0.0 else 1.0
                g_pump = F.softplus(raw_wm[:, 2]) * g_scale
                g_bev = F.softplus(raw_wm[:, 3]) * g_scale
            q_fill = F.softplus(raw_wm[:, 7]) * hs_gate
            sat_gate = 1.0 - hs_gate
            if use_poroelastic:
                assert comp_gamma_b is not None and comp_knee_b is not None
                if t > 0:
                    cur_p_comp = torch.where(active, torch.maximum(0.992 * cur_p_comp, torch.clamp(cur_p, min=0.0)), cur_p_comp)
                else:
                    cur_p_comp = torch.clamp(cur_p, min=0.0)
                comp_factor = torch.exp(-comp_gamma_b * F.softplus(cur_p_comp - comp_knee_b))
                g_pump_eff = g_pump * comp_factor
                g_bev_eff = g_bev * comp_factor

                has_q_cap = (cmd_q_wm > 0.1).to(raw_wm.dtype)
                has_p_cap_bool = cmd_p_wm > 0.1
                has_p_cap = has_p_cap_bool.to(raw_wm.dtype)
                q_puck_req = torch.clamp(cmd_q_wm - q_fill * 0.8, min=0.0)
                y_q = torch.clamp(q_puck_req / torch.clamp(g_pump_eff, min=0.15), min=0.0, max=6.0)
                p_eq_q = torch.clamp(0.5 * (y_q * y_q + y_q * torch.sqrt(y_q * y_q + 4.0)), 0.0, 15.0)

                pm_ctrl = mode_p_wm * torch.clamp(has_p_cap + has_q_cap, 0.0, 1.0)
                fm_ctrl = mode_f_wm
                active_ctrl = torch.clamp(pm_ctrl + fm_ctrl, 0.0, 1.0)

                q_cap_sat = has_q_cap * sat_gate
                p_tgt_pm_with_p = (1.0 - q_cap_sat) * cmd_p_wm + q_cap_sat * torch.minimum(cmd_p_wm, p_eq_q)
                p_flow_raw = sat_gate * p_eq_q
                p_tgt_pm = torch.where(has_p_cap_bool, p_tgt_pm_with_p, p_flow_raw)
                p_tgt_fm = torch.where(has_p_cap_bool, torch.minimum(p_flow_raw, cmd_p_wm), p_flow_raw)

                raw_p_tanh = torch.tanh(raw_wm[:, 0])
                p_tgt_fm_biased = torch.clamp(p_tgt_fm + 2.5 * raw_p_tanh, 0.0, 15.0)
                p_step_pm = alpha_ctrl * (p_tgt_pm - cur_p) + 0.65 * raw_p_tanh
                p_step_fm = (0.08 + 0.65 * alpha_ctrl) * (p_tgt_fm_biased - cur_p)
                p_free = torch.clamp(
                    cur_p + pm_ctrl * p_step_pm + fm_ctrl * p_step_fm + (1.0 - active_ctrl) * (2.0 * raw_p_tanh),
                    0.0,
                    15.0,
                )
                ceil_gate = active_ctrl * has_p_cap
                p_ceil = torch.maximum(cur_p, cmd_p_wm + 0.35)
                next_p = torch.clamp(
                    p_free - ceil_gate * F.softplus((p_free - p_ceil) * 3.0) * (1.0 / 3.0),
                    0.0,
                    15.0,
                )

                p_drive = next_p * torch.rsqrt(next_p + 1.0)
                q_darcy_pump = g_pump_eff * p_drive + q_fill
                q_darcy_pump = torch.clamp(
                    q_darcy_pump - has_q_cap * F.softplus((q_darcy_pump - cmd_q_wm) * 2.0) * 0.5,
                    0.0,
                    15.0,
                )
                alpha_q = 0.25 + 0.60 * torch.sigmoid(raw_wm[:, 1] + 1.0)
                q_target_eff = torch.clamp(cmd_q_wm + 0.35 * torch.tanh(raw_wm[:, 8]), 0.0, 15.0)
                q_flow_track = cur_qp + alpha_q * (q_target_eff - cur_qp)
                p_ceil_drive = (cmd_p_wm + 0.5) * torch.rsqrt(cmd_p_wm + 1.5)
                q_max_pceil = g_pump_eff * p_ceil_drive + q_fill + 0.15
                q_flow_ctrl = torch.clamp(
                    q_flow_track - (has_p_cap * sat_gate) * F.softplus((q_flow_track - q_max_pceil) * 2.5) * 0.4,
                    0.0,
                    15.0,
                )
                next_qp = (1.0 - mode_f_wm) * q_darcy_pump + mode_f_wm * q_flow_ctrl

                non_p_mode = 1.0 - mode_p_wm
                c_pass = torch.sigmoid(raw_wm[:, 9] - 1.5)
                raw_qb = torch.clamp(g_bev_eff * p_drive + non_p_mode * (c_pass * sat_gate * next_qp), 0.0, 15.0)
                q_darcy_only = torch.clamp(torch.clamp(g_pump_eff * p_drive, 0.0, 15.0), min=0.05)
                q_p_for_puck = torch.clamp(next_qp - q_fill * 0.5, min=0.0)
                cap_scale = torch.clamp(q_p_for_puck / q_darcy_only, 0.0, 1.0)
                pm_cap_gate = mode_p_wm * has_q_cap * sat_gate
                pm_scale = (1.0 - pm_cap_gate) + pm_cap_gate * cap_scale
                dp_neg = torch.clamp(cur_p - next_p, min=0.0)
                sat_max_qb = next_qp * 1.10 + 0.15 * dp_neg + 0.05
                next_qb = torch.minimum(raw_qb * pm_scale, sat_max_qb)
            else:
                q_flow_ctrl = torch.clamp(cur_qp + alpha_ctrl * (cmd_q_wm - cur_qp) + raw_wm[:, 8] * 1.5, 0.0, 15.0)
                if wm.dual_limit_physics:
                    has_q_cap = (cmd_q_wm > 0.1).to(raw_wm.dtype)
                    has_p_cap = (cmd_p_wm > 0.1).to(raw_wm.dtype)
                    # Saturated Darcy flow-cap equilibrium pressure P_eq where g_pump * phi(P_eq) == Q_cap
                    y_cap = torch.clamp((cmd_q_wm + 0.25) / torch.clamp(g_pump, min=0.05), min=0.0, max=6.0)
                    p_eq_cap = torch.clamp(0.5 * (y_cap * y_cap + y_cap * torch.sqrt(y_cap * y_cap + 4.0)), 0.0, 15.0)
                    p_cap_eff = (1.0 - has_q_cap * sat_gate) * cmd_p_wm + (
                        has_q_cap * sat_gate
                    ) * torch.minimum(cmd_p_wm, p_eq_cap)
                    p_free = torch.clamp(cur_p + (alpha_ctrl * mode_p_wm) * (p_cap_eff - cur_p) + raw_wm[:, 0] * 2.0, 0.0, 15.0)
                    next_p = torch.clamp(
                        p_free - (mode_f_wm * has_p_cap) * F.softplus((p_free - cmd_p_wm) * 2.0) * 0.5,
                        0.0,
                        15.0,
                    )
                else:
                    next_p = torch.clamp(cur_p + (alpha_ctrl * mode_p_wm) * (cmd_p_wm - cur_p) + raw_wm[:, 0] * 2.0, 0.0, 15.0)
                p_drive = next_p * torch.rsqrt(next_p + 1.0)
                q_darcy_pump = g_pump * p_drive + q_fill
                if wm.dual_limit_physics:
                    has_q_cap = (cmd_q_wm > 0.1).to(raw_wm.dtype)
                    q_darcy_pump = torch.clamp(
                        q_darcy_pump - has_q_cap * F.softplus((q_darcy_pump - cmd_q_wm) * 2.0) * 0.5,
                        0.0,
                        15.0,
                    )
                else:
                    q_darcy_pump = torch.clamp(q_darcy_pump, 0.0, 15.0)
                next_qp = (1.0 - mode_f_wm) * q_darcy_pump + mode_f_wm * q_flow_ctrl
                if wm.dual_limit_physics:
                    non_p_mode = 1.0 - mode_p_wm
                    c_pass = torch.sigmoid(raw_wm[:, 9] - 1.5)
                    raw_qb = torch.clamp(g_bev * p_drive + non_p_mode * (c_pass * sat_gate * next_qp), 0.0, 15.0)
                    # Incompressible mass continuity: scale Darcy beverage flow when Pressure-Mode flow cap throttles
                    # pump flow, and cap saturated Q_bev <= 1.10 * Q_pump + transient decompression vent.
                    q_darcy_only = torch.clamp(torch.clamp(g_pump * p_drive, 0.0, 15.0), min=0.05)
                    q_p_for_puck = torch.clamp(next_qp - q_fill * 0.5, min=0.0)
                    cap_scale = torch.clamp(q_p_for_puck / q_darcy_only, 0.0, 1.0)
                    pm_cap_gate = mode_p_wm * has_q_cap * sat_gate
                    pm_scale = (1.0 - pm_cap_gate) + pm_cap_gate * cap_scale
                    dp_neg = torch.clamp(cur_p - next_p, min=0.0)
                    sat_max_qb = next_qp * 1.10 + 0.15 * dp_neg + 0.05
                    next_qb = torch.minimum(raw_qb * pm_scale, sat_max_qb)
                else:
                    next_qb = g_bev * p_drive
                    if use_causal_puck:
                        next_qb = torch.clamp(next_qb, 0.0, 15.0)
            next_w = cur_w + next_qb * dt_s
            next_wp = cur_wp + next_qp * dt_s

            if t < max_seed:
                next_p = torch.where(in_seed, seed_p_t[:, t + 1], next_p)
                next_qp = torch.where(in_seed, seed_qp_t[:, t + 1], next_qp)
                next_qb = torch.where(in_seed, seed_qb_t[:, t + 1], next_qb)
                next_w = torch.where(in_seed, seed_w_t[:, t + 1], next_w)
                next_wp = torch.where(in_seed, seed_wp_t[:, t + 1], next_wp)

            cur_p = torch.where(active, next_p, cur_p)
            cur_qp = torch.where(active, next_qp, cur_qp)
            cur_qb = torch.where(active, next_qb, cur_qb)
            cur_w = torch.where(active, next_w, cur_w)
            cur_wp = torch.where(active, next_wp, cur_wp)
            prev_p_cmd = torch.where(active, p_for_act, prev_p_cmd)
            prev_q_cmd = torch.where(active, q_for_act, prev_q_cmd)
            prev_y_cmd = torch.where(active, safe_y, prev_y_cmd)
            prev_mode_flow = torch.where(active, mode_f_wm, prev_mode_flow)

            rec_p_t[:, t + 1] = cur_p
            rec_pt_t[:, t + 1] = cmd_p_wm
            rec_qp_t[:, t + 1] = cur_qp
            rec_qb_t[:, t + 1] = cur_qb
            rec_w_t[:, t + 1] = cur_w

            # Check adaptive yield-stop or max-time termination (only after seed prefix & min_steps).
            hit_stop = active & (~in_seed) & (
                (((t + 1) >= min_steps) & (cur_w >= safe_y))
                | ((t + 1) >= max_steps)
            )
            end_step_t = torch.where(hit_stop, torch.full_like(end_step_t, t + 1), end_step_t)
            active = active & (~hit_stop)

        actor.train(was_actor_train)

        # Single bulk GPU->CPU transfer after rollout finishes.
        rec_p = rec_p_t.cpu().numpy()
        rec_pt = rec_pt_t.cpu().numpy()
        rec_qp = rec_qp_t.cpu().numpy()
        rec_qb = rec_qb_t.cpu().numpy()
        rec_w = rec_w_t.cpu().numpy()
        end_step = end_step_t.cpu().numpy()
        safety_violations = int(safety_viol_ticks_t.item())

        # Extract 22D physics+conductance features, score with frozen H3, and collect anti-hack stats.
        obs_np = rec_obs.cpu().numpy()
        act_np = rec_act.cpu().numpy()
        episodes: list[ReplayEpisode] = []
        rewards_np = np.zeros(b, dtype=np.float32)
        shot_times = np.zeros(b, dtype=np.float32)
        peak_ps = np.zeros(b, dtype=np.float32)
        mean_ps = np.zeros(b, dtype=np.float32)
        final_ws = np.zeros(b, dtype=np.float32)
        ratios = np.zeros(b, dtype=np.float32)
        mean_slews = np.zeros(b, dtype=np.float32)
        max_zs = np.zeros(b, dtype=np.float32)
        extracted_feats: list[RewardShotFeatures] | None = [] if return_features else None

        use_seq_rm = self.sequence_reward_scorer is not None
        need_h3_feats = bool((not use_seq_rm) or return_features or compute_audit_features)
        seq_obs_batch: list[SequenceShotObservation] = []
        seq_hist_batch: list[PrecomputedSequenceHistory | None] = []
        t_lens_batch: list[int] = []

        for i, c in enumerate(contexts):
            t_len = int(max(2, min(end_step[i], max_steps)))
            t_lens_batch.append(t_len)
            n_pts = t_len + 1
            p_arr = rec_p[i, :n_pts]
            pt_arr = rec_pt[i, :n_pts]
            qb_arr = rec_qb[i, :n_pts]
            w_arr = rec_w[i, :n_pts]
            temp_arr = np.full(n_pts, float(temps[i]), dtype=np.float64)
            valve_arr = np.ones(n_pts, dtype=np.uint8)
            dose_i = float(doses[i])

            if need_h3_feats:
                elapsed = np.arange(n_pts, dtype=np.float64) * dt_s
                feat22 = extract_reward_features_22d(
                    elapsed_s=elapsed,
                    pressure_bar=p_arr,
                    pressure_target_bar=pt_arr,
                    beverage_flow_gs=qb_arr,
                    weight_g=w_arr,
                    temperature_c=temp_arr,
                    valve_open=valve_arr,
                    dose_g=dose_i,
                    beverage_out_g=float(w_arr[-1]),
                    shot_time_s=float(elapsed[-1]),
                    roast_level_code=c.roast_level_code,
                )
                if extracted_feats is not None:
                    extracted_feats.append(feat22)
                z_vec = standardize_reward_features(feat22.as_array()[None, :], self._med, self._sc)[0]
                max_zs[i] = float(np.max(np.abs(z_vec)))
            else:
                feat22 = None

            if use_seq_rm:
                assert self.sequence_reward_scorer is not None
                fv = self.sequence_reward_scorer.feature_version
                sim_obs = build_sequence_reward_trajectory(
                    pressure_bar=p_arr,
                    beverage_flow_gs=qb_arr,
                    weight_g=w_arr,
                    temperature_c=temp_arr,
                    valve_open=valve_arr > 0,
                    dose_g=dose_i,
                    roast_level_code=c.roast_level_code,
                    dt_in_s=dt_s,
                    pump_flow_ml_s=rec_qp[i, :n_pts] if fv == 2 else None,
                    feature_version=fv,
                )
                seq_obs_batch.append(sim_obs)
                seq_hist_batch.append(score_seq_histories[i] if score_seq_histories is not None else c.seq_history_cache)
            else:
                assert feat22 is not None
                score_h = score_histories[i] if score_histories is not None else c.history
                r_val = float(self.reward_artifact.score(feat22, score_h))
                rew_arr = np.zeros(t_len, dtype=np.float32)
                done_arr = np.zeros(t_len, dtype=np.float32)
                rew_arr[-1] = r_val
                done_arr[-1] = 1.0
                episodes.append(
                    ReplayEpisode(
                        obs=obs_np[i, :t_len].copy(),
                        act=act_np[i, :t_len].copy(),
                        rew=rew_arr,
                        done=done_arr,
                        hist_pair_feats=hist_feats_np[i].copy() if hist_feats_np is not None else None,
                        hist_pair_log_conf=hist_lconf_np[i].copy() if hist_lconf_np is not None else None,
                        hist_pair_mask=hist_mask_np[i].copy() if hist_mask_np is not None else None,
                    )
                )
                rewards_np[i] = r_val

            shot_times[i] = float(t_len) * dt_s
            peak_ps[i] = float(np.max(p_arr))
            mean_ps[i] = float(np.mean(p_arr))
            final_ws[i] = float(w_arr[-1])
            ratios[i] = float(w_arr[-1]) / max(dose_i, 1e-3)
            mean_slews[i] = float(np.mean(np.abs(np.diff(pt_arr)) / dt_s)) if len(pt_arr) >= 2 else 0.0

        if use_seq_rm:
            assert self.sequence_reward_scorer is not None
            curve_list, term_bonuses, _mu, _sd, lcb_arr = self.sequence_reward_scorer.score_batch_steps_lcb(
                seq_obs_batch,
                seq_hist_batch,
                lcb_beta=self.sequence_lcb_beta,
            )
            for i in range(b):
                t_len = t_lens_batch[i]
                rew_arr = distribute_2hz_rewards_to_4hz(curve_list[i], float(term_bonuses[i]), t_len)
                done_arr = np.zeros(t_len, dtype=np.float32)
                done_arr[-1] = 1.0
                episodes.append(
                    ReplayEpisode(
                        obs=obs_np[i, :t_len].copy(),
                        act=act_np[i, :t_len].copy(),
                        rew=rew_arr,
                        done=done_arr,
                        hist_pair_feats=hist_feats_np[i].copy() if hist_feats_np is not None else None,
                        hist_pair_log_conf=hist_lconf_np[i].copy() if hist_lconf_np is not None else None,
                        hist_pair_mask=hist_mask_np[i].copy() if hist_mask_np is not None else None,
                    )
                )
                rewards_np[i] = float(lcb_arr[i])

        return SimulatedRolloutBatch(
            episodes=episodes,
            h3_rewards=rewards_np,
            shot_times_s=shot_times,
            peak_pressures_bar=peak_ps,
            mean_pressures_bar=mean_ps,
            final_yields_g=final_ws,
            brew_ratios=ratios,
            mean_slews_bar_s=mean_slews,
            max_abs_z_feats=max_zs,
            safety_violations=safety_violations,
            member_indices=k_np,
            extracted_features=extracted_feats,
            extracted_seq_obs=seq_obs_batch if (return_features and use_seq_rm) else None,
            executed_actions=executed_acts_list,
            commanded_pressures_bar=rec_pc_t.cpu().numpy() if rec_pc_t is not None else None,
            commanded_flows_ml_s=rec_qc_t.cpu().numpy() if rec_qc_t is not None else None,
            commanded_flow_modes=rec_mf_t.cpu().numpy() if rec_mf_t is not None else None,
        )

    @torch.no_grad()
    def rollout_bag_batch(
        self,
        actor: RecurrentTanhGaussianActor,
        bag_seeds: Sequence[PolicyShotContext],
        *,
        bag_horizon: int,
        rng: np.random.Generator,
        deterministic: bool = False,
        fixed_member_indices: Sequence[int] | None = None,
        ou_rho_pressure: float = 0.0,
        ou_rho_flow: float = 0.0,
        ou_rho_yield: float = 0.0,
        ou_rho_mode: float = 0.0,
    ) -> list[BagRolloutEpisode]:
        """Roll out `B` sequential M-shot bags, each pinned to ONE (world-model k, latent user H_true).

        The actor only ever observes its own growing online history H_m (comparisons + tried shots),
        while rewards & Bradley-Terry feedback come from the bag's hidden training user H_true.
        """
        n_bags = len(bag_seeds)
        if n_bags == 0:
            raise ValueError("bag_seeds must be non-empty")
        if int(bag_horizon) < 2:
            raise ValueError("bag_horizon must be >= 2 for rollout_bag_batch")

        k_ens = self.wm.ensemble_size
        if fixed_member_indices is not None:
            k_bags = np.asarray(fixed_member_indices, dtype=np.int64) % k_ens
        else:
            k_bags = rng.integers(0, k_ens, size=n_bags, dtype=np.int64)

        true_hists = [c.history for c in bag_seeds]
        h_mode = actor.history_encoding_mode
        is_dual = bool(actor.dual_limit)
        use_set = uses_history_set_encoder(h_mode)
        use_seq_enc = self.use_sequence_history_encoder and self.sequence_reward_scorer is not None
        max_hist = self.sequence_reward_scorer.max_hist if use_seq_enc and self.sequence_reward_scorer is not None else self.reward_artifact.max_history_pairs

        online_pairs: list[list[HistoricalPreferenceObservation]] = [[] for _ in range(n_bags)]
        online_feats: list[list[RewardShotFeatures]] = [[] for _ in range(n_bags)]
        online_seq_embs: list[list[np.ndarray]] = [[] for _ in range(n_bags)]   # each item (K_R, E)
        online_seq_phys: list[list[np.ndarray]] = [[] for _ in range(n_bags)]   # each item (8,)
        online_seq_wp: list[list[int]] = [[] for _ in range(n_bags)]
        online_seq_lp: list[list[int]] = [[] for _ in range(n_bags)]
        online_seq_conf: list[list[float]] = [[] for _ in range(n_bags)]
        inc_seq_idx: list[int | None] = [None] * n_bags
        inc_f: list[RewardShotFeatures | None] = [None] * n_bags
        inc_s = np.full(n_bags, -1e9, dtype=np.float64)
        bag_shots: list[list[ReplayEpisode]] = [[] for _ in range(n_bags)]
        bag_rews: list[list[float]] = [[] for _ in range(n_bags)]

        def _build_bag_seq_cache(bag_i: int) -> PrecomputedSequenceHistory:
            assert self.sequence_reward_scorer is not None
            if not online_seq_embs[bag_i]:
                return self.sequence_reward_scorer.empty_history
            emb_tab = np.stack(online_seq_embs[bag_i], axis=1)  # (K_R, N_i, E)
            phys_tab = np.stack(online_seq_phys[bag_i], axis=0)  # (N_i, 8)
            return self.sequence_reward_scorer.build_history_from_emb_table(
                emb_tab,
                winner_indices=online_seq_wp[bag_i][-max_hist:],
                loser_indices=online_seq_lp[bag_i][-max_hist:],
                confidences=online_seq_conf[bag_i][-max_hist:],
                prior_indices=list(range(len(online_seq_embs[bag_i]))),
                phys_table=phys_tab,
            )

        for _m in range(int(bag_horizon)):
            step_ctxs: list[PolicyShotContext] = []
            for i, seed_c in enumerate(bag_seeds):
                cur_h = BeanPreferenceHistory(
                    comparisons=tuple(online_pairs[i][-max_hist:]),
                    prior_shot_features=tuple(online_feats[i]),
                )
                dose_g = float(seed_c.episode.dose_in_g or 18.0)
                sp = seed_c.style_prior if (not is_dual or seed_c.style_prior is not None) else BrewStylePrior.open_adaptive()
                if use_seq_enc:
                    assert self.sequence_reward_scorer is not None
                    cur_sh = _build_bag_seq_cache(i)
                    b_ctx, hf, hlc, hm = self.sequence_reward_scorer.build_actor_history_inputs(
                        cur_sh,
                        dose_in_g=dose_g,
                        target_yield_hint_g=seed_c.target_yield_hint_g,
                        roast_level_code=seed_c.roast_level_code,
                        style_prior=sp if is_dual else None,
                        history_encoding_mode=h_mode,
                    )
                else:
                    cur_sh = None
                    b_ctx = build_bean_taste_context(
                        self.reward_artifact,
                        cur_h,
                        dose_in_g=dose_g,
                        target_yield_hint_g=seed_c.target_yield_hint_g,
                        roast_level_code=seed_c.roast_level_code,
                        style_prior=sp if is_dual else None,
                        history_encoding_mode=h_mode,
                    )
                    hf = hlc = hm = None
                    if use_set:
                        hf, hlc, hm = extract_history_pair_tensors(
                            self.reward_artifact,
                            cur_h,
                            history_encoding_mode=h_mode,
                        )
                step_ctxs.append(
                    PolicyShotContext(
                        episode_id=seed_c.episode_id,
                        user_id=seed_c.user_id,
                        episode=seed_c.episode,
                        history=cur_h,
                        roast_level_code=seed_c.roast_level_code,
                        target_yield_hint_g=seed_c.target_yield_hint_g,
                        bean_context=b_ctx,
                        human_h3_reward=seed_c.human_h3_reward,
                        style_prior=seed_c.style_prior,
                        hist_pair_feats=hf,
                        hist_pair_log_conf=hlc,
                        hist_pair_mask=hm,
                        seq_history_cache=cur_sh,
                    )
                )

            rb = self.rollout_batch(
                actor,
                step_ctxs,
                rng=rng,
                deterministic=deterministic,
                seed_prefix_prob=0.0,
                max_seed_prefix_steps=0,
                fixed_member_indices=k_bags.tolist(),
                ou_rho_pressure=ou_rho_pressure,
                ou_rho_flow=ou_rho_flow,
                ou_rho_yield=ou_rho_yield,
                ou_rho_mode=ou_rho_mode,
                score_histories=true_hists,
                score_seq_histories=[c.seq_history_cache for c in bag_seeds] if self.sequence_reward_scorer is not None else None,
                return_features=True,
            )
            assert rb.extracted_features is not None
            step_embs: np.ndarray | None = None
            if use_seq_enc:
                assert self.sequence_reward_scorer is not None and rb.extracted_seq_obs is not None
                step_embs = self.sequence_reward_scorer.encode_observations_base_embs(rb.extracted_seq_obs)
            for i in range(n_bags):
                r_i = float(rb.h3_rewards[i])
                feat_i = rb.extracted_features[i]
                bag_shots[i].append(rb.episodes[i])
                bag_rews[i].append(r_i)
                online_feats[i].append(feat_i)
                cur_seq_pos = len(online_seq_embs[i])
                if use_seq_enc and step_embs is not None and rb.extracted_seq_obs is not None:
                    online_seq_embs[i].append(step_embs[:, i, :].copy())
                    online_seq_phys[i].append(extract_shot_physical_summary_8d_from_sequence(rb.extracted_seq_obs[i]))
                if inc_f[i] is None:
                    inc_f[i] = feat_i
                    inc_s[i] = r_i
                    inc_seq_idx[i] = cur_seq_pos
                else:
                    delta = r_i - inc_s[i]
                    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, delta))))
                    new_wins = bool(rng.random() < prob)
                    wf = feat_i if new_wins else inc_f[i]
                    lf = inc_f[i] if new_wins else feat_i
                    online_pairs[i].append(HistoricalPreferenceObservation(wf, lf, confidence=1.0))
                    if use_seq_enc and inc_seq_idx[i] is not None:
                        w_pos = cur_seq_pos if new_wins else inc_seq_idx[i]
                        l_pos = inc_seq_idx[i] if new_wins else cur_seq_pos
                        online_seq_wp[i].append(w_pos)
                        online_seq_lp[i].append(l_pos)
                        online_seq_conf[i].append(1.0)
                    if new_wins:
                        inc_f[i] = feat_i
                        inc_s[i] = r_i
                        inc_seq_idx[i] = cur_seq_pos

        out_bags: list[BagRolloutEpisode] = []
        for i, seed_c in enumerate(bag_seeds):
            final_h = BeanPreferenceHistory(
                comparisons=tuple(online_pairs[i][-max_hist:]),
                prior_shot_features=tuple(online_feats[i]),
            )
            final_sh = _build_bag_seq_cache(i) if use_seq_enc else None
            obs0, hf, hlc, hm = build_initial_shot_state(
                seed_c,
                final_h,
                reward_artifact=self.reward_artifact,
                safety=self.safety,
                dual_limit=is_dual,
                history_encoding_mode=h_mode,
                seq_scorer=self.sequence_reward_scorer if use_seq_enc else None,
                seq_history_cache=final_sh,
            )
            out_bags.append(
                BagRolloutEpisode(
                    shots=tuple(bag_shots[i]),
                    final_next_obs0=obs0,
                    final_next_hf=hf,
                    final_next_hlc=hlc,
                    final_next_hm=hm,
                    shot_rewards=tuple(bag_rews[i]),
                )
            )
        return out_bags


def build_real_replay_episode(
    ctx: PolicyShotContext,
    safety: PolicySafetyConfig,
    *,
    dual_limit: bool = False,
    reward_artifact: PreferenceRewardArtifact | None = None,
) -> ReplayEpisode:
    """Convert one real logged hydraulic shot + bean context into a NEUBAY ReplayEpisode."""
    ep = ctx.episode
    seq = ep.sequence
    t_len = min(ep.step_count - 1, safety.max_shot_steps)
    dt_s = float(ep.dt_s)
    y_hint = float(ctx.target_yield_hint_g)
    actual_yield = float(ep.terminal_yield_g) if ep.terminal_yield_g is not None else float(seq.weight_g[t_len])
    b_ctx = ctx.bean_context.as_array()
    live_dim = DUAL_POLICY_LIVE_OBS_DIM if dual_limit else POLICY_LIVE_OBS_DIM
    act_dim = DUAL_POLICY_ACTION_DIM if dual_limit else POLICY_ACTION_DIM
    obs_dim = live_dim + len(b_ctx)

    obs = np.zeros((t_len, obs_dim), dtype=np.float32)
    act = np.zeros((t_len, act_dim), dtype=np.float32)
    rew = np.zeros(t_len, dtype=np.float32)
    done = np.zeros(t_len, dtype=np.float32)

    p_lo, p_hi = safety.effective_pressure_corridor(ctx.style_prior)
    q_lo, q_hi = safety.effective_flow_corridor(ctx.style_prior)
    pref_mode = int(ctx.style_prior.primary_pump_mode) if (dual_limit and ctx.style_prior is not None) else STYLE_MODE_ADAPTIVE
    if pref_mode == STYLE_MODE_FLOW:
        prev_mode_flow = 1.0
    elif pref_mode == STYLE_MODE_PRESSURE:
        prev_mode_flow = 0.0
    else:
        prev_mode_flow = 1.0 if int(seq.pump_target_mode[0]) == PUMP_TARGET_MODE_FLOW else 0.0
    prev_p_cmd = float(p_hi) if pref_mode == STYLE_MODE_FLOW else float(seq.pressure_bar[0])
    q0_raw = float(seq.pump_flow_target_ml_s[0])
    if pref_mode == STYLE_MODE_PRESSURE:
        prev_q_cmd = float(q_hi)
    elif 0.1 < q0_raw <= 10.0:
        prev_q_cmd = float(np.clip(q0_raw, q_lo, q_hi))
    elif prev_mode_flow > 0.5:
        prev_q_cmd = float(np.clip(seq.pump_flow_ml_s[0], q_lo, q_hi))
    else:
        prev_q_cmd = float(q_hi)
    y_stop_ref = float(np.clip(actual_yield, safety.min_yield_stop_g, safety.max_yield_stop_g))

    for t in range(t_len):
        live_vec = [
            float(seq.pressure_bar[t]) / 10.0,
            float(seq.pump_flow_ml_s[t]) / 6.0,
            float(seq.beverage_flow_g_s[t]) / 4.0,
            float(seq.weight_g[t]) / 50.0,
            float(ep.water_pumped_ml[t]) / 60.0,
            (float(seq.temperature_c[t]) - 90.0) / 10.0,
            float(t * dt_s) / 60.0,
            prev_p_cmd / 10.0,
            y_stop_ref / 50.0,
            float(seq.weight_g[t]) / max(y_hint, 1.0),
        ]
        if dual_limit:
            live_vec.append(prev_q_cmd / 6.0)
            live_vec.append(prev_mode_flow)
        obs[t, :live_dim] = np.asarray(live_vec, dtype=np.float32)
        obs[t, live_dim:] = b_ctx
        is_flow_t1 = (
            True
            if pref_mode == STYLE_MODE_FLOW
            else (False if pref_mode == STYLE_MODE_PRESSURE else (int(seq.pump_target_mode[t + 1]) == PUMP_TARGET_MODE_FLOW))
        )
        p_raw = float(seq.pressure_target_bar[t + 1])
        q_raw = float(seq.pump_flow_target_ml_s[t + 1])
        if dual_limit:
            if is_flow_t1:
                # In Flow Mode, pressure_target <= 0.1 (or locked Flow-Only mode) holds ceiling at p_hi.
                q_cmd = q_raw if (0.1 < q_raw <= 10.0) else float(np.clip(seq.pump_flow_ml_s[t + 1], q_lo, q_hi))
                p_cmd = float(p_hi) if pref_mode == STYLE_MODE_FLOW else (p_raw if p_raw > 0.1 else float(p_hi))
            else:
                # In Pressure Mode, flow_target <= 0.1 (or locked Pressure-Only mode) holds ceiling at q_hi.
                p_cmd = p_raw if p_raw > 0.1 else float(seq.pressure_bar[t + 1])
                q_cmd = float(q_hi) if pref_mode == STYLE_MODE_PRESSURE else (q_raw if (0.1 < q_raw <= 10.0) else float(q_hi))
            act[t] = safety.encode_dual_action_from_physical(
                pressure_cap_bar=p_cmd,
                flow_cap_ml_s=q_cmd,
                yield_stop_g=y_stop_ref,
                target_yield_hint_g=y_hint,
                pump_target_mode=PUMP_TARGET_MODE_FLOW if is_flow_t1 else PUMP_TARGET_MODE_PRESSURE,
                style_prior=ctx.style_prior,
            )
            prev_p_cmd = float(np.clip(p_cmd, p_lo, p_hi))
            prev_q_cmd = float(np.clip(q_cmd, q_lo, q_hi))
            prev_mode_flow = 1.0 if is_flow_t1 else 0.0
        else:
            p_cmd = p_raw if p_raw > 0.1 else float(seq.pressure_bar[t + 1])
            act[t] = safety.encode_action_from_physical(
                pressure_target_bar=p_cmd,
                yield_stop_g=y_stop_ref,
                target_yield_hint_g=y_hint,
            )
            prev_p_cmd = p_cmd

    if ctx.real_dense_rewards is not None and len(ctx.real_dense_rewards) >= t_len:
        rew[:] = ctx.real_dense_rewards[:t_len]
        if len(ctx.real_dense_rewards) > t_len:
            rew[-1] += float(np.sum(ctx.real_dense_rewards[t_len:]))
    else:
        rew[-1] = float(ctx.human_h3_reward)
    done[-1] = 1.0
    hf = ctx.hist_pair_feats
    hlc = ctx.hist_pair_log_conf
    hm = ctx.hist_pair_mask
    if (
        hf is None
        and uses_history_set_encoder(ctx.bean_context.history_encoding_mode)
        and reward_artifact is not None
    ):
        hf, hlc, hm = extract_history_pair_tensors(
            reward_artifact,
            ctx.history,
            history_encoding_mode=ctx.bean_context.history_encoding_mode,
        )
    return ReplayEpisode(
        obs=obs,
        act=act,
        rew=rew,
        done=done,
        hist_pair_feats=hf.copy() if hf is not None else None,
        hist_pair_log_conf=hlc.copy() if hlc is not None else None,
        hist_pair_mask=hm.copy() if hm is not None else None,
    )


def compute_human_audit(
    contexts: Sequence[PolicyShotContext],
    reward_artifact: PreferenceRewardArtifact,
) -> AntiHackAuditMetrics:
    """Compute baseline real-human shot realism statistics for side-by-side anti-hack comparison."""
    med = np.asarray(reward_artifact.feature_median, dtype=np.float32)
    sc = np.asarray(reward_artifact.feature_scale, dtype=np.float32)
    times, peak_ps, mean_ps, yields, ratios, slews, max_zs = [], [], [], [], [], [], []
    for c in contexts:
        ep = c.episode
        seq = ep.sequence
        dt_s = float(ep.dt_s)
        n = ep.step_count
        elapsed = np.arange(n, dtype=np.float64) * dt_s
        p = seq.pressure_bar
        pt = np.where(seq.pressure_target_bar > 0.1, seq.pressure_target_bar, p)
        w_end = float(ep.terminal_yield_g) if ep.terminal_yield_g is not None else float(np.max(seq.weight_g))
        dose = float(ep.dose_in_g or 18.0)
        feat22 = extract_reward_features_22d(
            elapsed_s=elapsed,
            pressure_bar=p,
            pressure_target_bar=seq.pressure_target_bar,
            beverage_flow_gs=seq.beverage_flow_g_s,
            weight_g=seq.weight_g,
            temperature_c=seq.temperature_c,
            valve_open=seq.valve_open,
            dose_g=dose,
            beverage_out_g=w_end,
            shot_time_s=float(elapsed[-1]),
            roast_level_code=c.roast_level_code,
        )
        z = standardize_reward_features(feat22.as_array()[None, :], med, sc)[0]
        times.append(float(elapsed[-1]))
        peak_ps.append(float(np.max(p)))
        mean_ps.append(float(np.mean(p)))
        yields.append(w_end)
        ratios.append(w_end / max(dose, 1e-3))
        slews.append(float(np.mean(np.abs(np.diff(pt)) / dt_s)) if len(pt) >= 2 else 0.0)
        max_zs.append(float(np.max(np.abs(z))))
    return AntiHackAuditMetrics(
        shot_time_s=DistributionSummary.from_values(times),
        peak_pressure_bar=DistributionSummary.from_values(peak_ps),
        mean_pressure_bar=DistributionSummary.from_values(mean_ps),
        final_yield_g=DistributionSummary.from_values(yields),
        brew_ratio=DistributionSummary.from_values(ratios),
        mean_slew_bar_s=DistributionSummary.from_values(slews),
        max_abs_z_feat=DistributionSummary.from_values(max_zs),
        safety_violations=0,
    )


def _collate_replay_episodes(
    episodes: Sequence[ReplayEpisode],
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    b = len(episodes)
    t_max = max(ep.obs.shape[0] for ep in episodes)
    obs_dim = episodes[0].obs.shape[1]
    act_dim = episodes[0].act.shape[1]
    obs = np.zeros((b, t_max, obs_dim), dtype=np.float32)
    act = np.zeros((b, t_max, act_dim), dtype=np.float32)
    rew = np.zeros((b, t_max), dtype=np.float32)
    done = np.zeros((b, t_max), dtype=np.float32)
    mask = np.zeros((b, t_max), dtype=np.float32)
    for i, ep in enumerate(episodes):
        l = ep.obs.shape[0]
        obs[i, :l] = ep.obs
        act[i, :l] = ep.act
        rew[i, :l] = ep.rew
        done[i, :l] = ep.done
        mask[i, :l] = 1.0
    has_hist = episodes[0].hist_pair_feats is not None
    if has_hist:
        hf = np.stack([ep.hist_pair_feats for ep in episodes], axis=0).astype(np.float32)  # type: ignore[arg-type]
        hlc = np.stack([ep.hist_pair_log_conf for ep in episodes], axis=0).astype(np.float32)  # type: ignore[arg-type]
        hm = np.stack([ep.hist_pair_mask for ep in episodes], axis=0).astype(np.float32)  # type: ignore[arg-type]
        hf_t: torch.Tensor | None = torch.from_numpy(hf).to(device)
        hlc_t: torch.Tensor | None = torch.from_numpy(hlc).to(device)
        hm_t: torch.Tensor | None = torch.from_numpy(hm).to(device)
    else:
        hf_t = hlc_t = hm_t = None
    return (
        torch.from_numpy(obs).to(device),
        torch.from_numpy(act).to(device),
        torch.from_numpy(rew).to(device),
        torch.from_numpy(done).to(device),
        torch.from_numpy(mask).to(device),
        hf_t,
        hlc_t,
        hm_t,
    )


def build_initial_shot_state(
    ctx: PolicyShotContext,
    history: BeanPreferenceHistory,
    *,
    reward_artifact: PreferenceRewardArtifact,
    safety: PolicySafetyConfig,
    dual_limit: bool,
    history_encoding_mode: str,
    seq_scorer: GpuSequenceRewardEnsembleScorer | None = None,
    seq_history_cache: PrecomputedSequenceHistory | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Build exact t=0 base observation + optional pair tensors for a fresh shot under `history`."""
    ep = ctx.episode
    seq = ep.sequence
    dose_g = float(ep.dose_in_g or 18.0)
    y_hint = float(ctx.target_yield_hint_g)
    sp = (ctx.style_prior if ctx.style_prior is not None else BrewStylePrior.open_adaptive()) if dual_limit else None
    if seq_scorer is not None:
        b_ctx, hf, hlc, hm = seq_scorer.build_actor_history_inputs(
            seq_history_cache,
            dose_in_g=dose_g,
            target_yield_hint_g=y_hint,
            roast_level_code=ctx.roast_level_code,
            style_prior=sp,
            history_encoding_mode=history_encoding_mode,
        )
    else:
        b_ctx = build_bean_taste_context(
            reward_artifact,
            history,
            dose_in_g=dose_g,
            target_yield_hint_g=y_hint,
            roast_level_code=ctx.roast_level_code,
            style_prior=sp,
            history_encoding_mode=history_encoding_mode,
        )
        hf = hlc = hm = None
        if uses_history_set_encoder(history_encoding_mode):
            hf, hlc, hm = extract_history_pair_tensors(
                reward_artifact,
                history,
                history_encoding_mode=history_encoding_mode,
            )
    p0 = float(seq.pressure_bar[0])
    qp0 = float(seq.pump_flow_ml_s[0])
    qb0 = float(seq.beverage_flow_g_s[0])
    w0 = float(seq.weight_g[0])
    wp0 = float(np.clip(float(ep.water_pumped_ml[0]), 0.0, 510.0))
    temp_norm = (float(seq.temperature_c[0]) - 90.0) / 10.0

    if dual_limit:
        p_lo, p_hi = safety.effective_pressure_corridor(ctx.style_prior)
        q_lo, q_hi = safety.effective_flow_corridor(ctx.style_prior)
        pref_mode = int(ctx.style_prior.primary_pump_mode) if ctx.style_prior is not None else STYLE_MODE_ADAPTIVE
        prev_p = float(p_hi) if pref_mode == STYLE_MODE_FLOW else float(np.clip(p0, p_lo, p_hi))
        prev_q = float(q_hi) if pref_mode == STYLE_MODE_PRESSURE else (0.5 * (q_lo + q_hi))
        if pref_mode == STYLE_MODE_FLOW:
            prev_mf = 1.0
        elif pref_mode == STYLE_MODE_PRESSURE:
            prev_mf = 0.0
        else:
            prev_mf = 1.0 if int(seq.pump_target_mode[0]) == PUMP_TARGET_MODE_FLOW else 0.0
        live_list = [
            p0 * 0.1,
            qp0 / 6.0,
            qb0 * 0.25,
            w0 * 0.02,
            min(max(wp0 / 60.0, 0.0), 8.5),
            temp_norm,
            0.0,
            prev_p * 0.1,
            y_hint * 0.02,
            w0 / max(y_hint, 1.0),
            prev_q / 6.0,
            prev_mf,
        ]
    else:
        live_list = [
            p0 * 0.1,
            qp0 / 6.0,
            qb0 * 0.25,
            w0 * 0.02,
            min(max(wp0 / 60.0, 0.0), 8.5),
            temp_norm,
            0.0,
            p0 * 0.1,
            y_hint * 0.02,
            w0 / max(y_hint, 1.0),
        ]
    obs0 = np.concatenate([np.asarray(live_list, dtype=np.float32), b_ctx.as_array()], axis=0)
    return obs0, hf, hlc, hm


def advance_stationary_sequence_history(
    seq_history: PrecomputedSequenceHistory | None,
    realized_obs: SequenceShotObservation,
    *,
    seq_scorer: GpuSequenceRewardEnsembleScorer,
    rng: np.random.Generator,
    new_wins: bool | None = None,
) -> PrecomputedSequenceHistory:
    """Advance an observable `PrecomputedSequenceHistory` by one realized trajectory for stationary bag bootstrapping."""
    h = seq_scorer.empty_history if seq_history is None else seq_history
    new_emb = seq_scorer.encode_observations_base_embs([realized_obs])[:, 0, :]  # (K_R, E)
    new_phys = extract_shot_physical_summary_8d_from_sequence(realized_obs)      # (8,)
    old_tried = h.tried_phys if (h.tried_phys is not None and h.tried_phys.shape[0] > 0) else np.zeros((0, 8), dtype=np.float32)
    next_tried = np.concatenate([old_tried, new_phys[None, :]], axis=0)[-max(seq_scorer.max_hist * 2, 12) :]

    n_old = int(h.n_pairs)
    if n_old == 0 and old_tried.shape[0] == 0:
        return PrecomputedSequenceHistory(
            e_mean=new_emb.astype(np.float32),
            has_hist=0.0,
            e_hw=h.e_hw.copy(),
            e_hl=h.e_hl.copy(),
            hc=h.hc.copy(),
            hm=h.hm.copy(),
            n_pairs=0,
            w_phys=np.zeros((0, 8), dtype=np.float32),
            l_phys=np.zeros((0, 8), dtype=np.float32),
            tried_phys=next_tried.astype(np.float32),
        )

    if n_old > 0:
        inc_emb = h.e_hw[:, n_old - 1, :]
        inc_phys = h.w_phys[n_old - 1] if (h.w_phys is not None and h.w_phys.shape[0] >= n_old) else old_tried[-1]
    else:
        inc_emb = h.e_mean
        inc_phys = old_tried[-1]

    if new_wins is None:
        new_wins = bool(rng.random() < 0.5)
    w_emb_new = new_emb if new_wins else inc_emb
    l_emb_new = inc_emb if new_wins else new_emb
    w_phys_new = new_phys if new_wins else inc_phys
    l_phys_new = inc_phys if new_wins else new_phys

    max_h = seq_scorer.max_hist
    keep_w = [h.e_hw[:, j, :] for j in range(n_old)] + [w_emb_new]
    keep_l = [h.e_hl[:, j, :] for j in range(n_old)] + [l_emb_new]
    keep_c = [float(h.hc[j]) for j in range(n_old)] + [1.0]
    keep_wp = ([h.w_phys[j] for j in range(n_old)] if h.w_phys is not None else []) + [w_phys_new]
    keep_lp = ([h.l_phys[j] for j in range(n_old)] if h.l_phys is not None else []) + [l_phys_new]
    if len(keep_c) > max_h:
        keep_w = keep_w[-max_h:]
        keep_l = keep_l[-max_h:]
        keep_c = keep_c[-max_h:]
        keep_wp = keep_wp[-max_h:]
        keep_lp = keep_lp[-max_h:]

    n_new = len(keep_c)
    e_hw = np.zeros_like(h.e_hw)
    e_hl = np.zeros_like(h.e_hl)
    hc = np.zeros_like(h.hc)
    hm = np.zeros_like(h.hm)
    for j in range(n_new):
        e_hw[:, j, :] = keep_w[j]
        e_hl[:, j, :] = keep_l[j]
        hc[j] = keep_c[j]
        hm[j] = 1.0
    n_prev_shots = max(1, old_tried.shape[0])
    e_mean = ((h.e_mean * float(n_prev_shots)) + new_emb) / float(n_prev_shots + 1)
    return PrecomputedSequenceHistory(
        e_mean=e_mean.astype(np.float32),
        has_hist=1.0,
        e_hw=e_hw,
        e_hl=e_hl,
        hc=hc,
        hm=hm,
        n_pairs=n_new,
        w_phys=np.stack(keep_wp, axis=0).astype(np.float32),
        l_phys=np.stack(keep_lp, axis=0).astype(np.float32),
        tried_phys=next_tried.astype(np.float32),
    )


def advance_stationary_history(
    history: BeanPreferenceHistory,
    realized_feat: RewardShotFeatures,
    *,
    reward_artifact: PreferenceRewardArtifact,
    rng: np.random.Generator,
) -> BeanPreferenceHistory:
    """Advance an observable bag history by one realized shot for Bellman-consistent stationary bootstrapping."""
    max_hist = reward_artifact.max_history_pairs
    prior_list = list(history.prior_shot_features)
    comp_list = list(history.comparisons)
    if not comp_list and not prior_list:
        # Cold Shot 1 -> Uncompared Shot 2 anchor state (exact match to online bag loop).
        return BeanPreferenceHistory(comparisons=(), prior_shot_features=(realized_feat,))

    if comp_list:
        inc_feat = comp_list[-1].winner_features
    else:
        inc_feat = prior_list[-1]
    # `compare_probability` already applies calibrated temperature scaling (`score = score_raw / T`).
    prob = float(reward_artifact.compare_probability(realized_feat, inc_feat, history))
    new_wins = bool(rng.random() < prob)
    wf = realized_feat if new_wins else inc_feat
    lf = inc_feat if new_wins else realized_feat
    comp_list.append(HistoricalPreferenceObservation(wf, lf, confidence=1.0))
    prior_list.append(realized_feat)
    return BeanPreferenceHistory(
        comparisons=tuple(comp_list[-max_hist:]),
        prior_shot_features=tuple(prior_list[-max(max_hist * 2, 12) :]),
    )


def extract_context_real_features(ctx: PolicyShotContext) -> RewardShotFeatures:
    """Extract 22D physics+conductance features from a real `PolicyShotContext.episode`."""
    ep = ctx.episode
    seq = ep.sequence
    n = ep.step_count
    dt_s = float(ep.dt_s)
    elapsed = np.arange(n, dtype=np.float64) * dt_s
    w_end = float(ep.terminal_yield_g) if ep.terminal_yield_g is not None else float(np.max(seq.weight_g))
    dose = float(ep.dose_in_g or 18.0)
    return extract_reward_features_22d(
        elapsed_s=elapsed,
        pressure_bar=seq.pressure_bar,
        pressure_target_bar=seq.pressure_target_bar,
        beverage_flow_gs=seq.beverage_flow_g_s,
        weight_g=seq.weight_g,
        temperature_c=seq.temperature_c,
        valve_open=seq.valve_open,
        dose_g=dose,
        beverage_out_g=w_end,
        shot_time_s=float(elapsed[-1]),
        roast_level_code=ctx.roast_level_code,
    )


def compute_redq_td_lambda_targets(
    rew: torch.Tensor,        # (B, T)
    done: torch.Tensor,       # (B, T)
    v_next: torch.Tensor,     # (B, T) bootstrapped V(s_{t+1}) = min_M Q_targ(s_{t+1}, a') - alpha * log_pi
    *,
    gamma: float,
    td_lambda: float,
    terminal_bootstrap: torch.Tensor | None = None,  # (B, T) cross-shot value added at done==1 tick
) -> torch.Tensor:
    """Compute exact backward REDQ TD(lambda) targets over padded episode sequences `(B, T)`.

    Uses a single vectorized upper-triangular segment-masked batched GEMM (`24x` faster on GPU
    than the scalar reverse Python loop, with exact parity on arbitrary multi-done sequences).
    """
    _b, t_len = rew.shape
    not_done = 1.0 - done
    base = rew + gamma * not_done * ((1.0 - td_lambda) * v_next)
    if terminal_bootstrap is not None:
        base = base + done * terminal_bootstrap
    gl = float(gamma) * float(td_lambda)
    if t_len <= 1 or gl == 0.0:
        return base
    # Segment index increments strictly AFTER each done==1 tick so transitions never cross episode boundaries.
    seg_id = torch.cumsum(done, dim=1) - done
    same_seg = (seg_id.unsqueeze(2) == seg_id.unsqueeze(1)).to(rew.dtype)
    idx = torch.arange(t_len, device=rew.device)
    diff = idx.unsqueeze(0) - idx.unsqueeze(1)  # (T, T): j - i
    w = torch.where(
        diff >= 0,
        torch.pow(torch.tensor(gl, device=rew.device, dtype=rew.dtype), diff.clamp_min(0)),
        torch.zeros(1, device=rew.device, dtype=rew.dtype),
    )
    return torch.bmm(same_seg * w.unsqueeze(0), base.unsqueeze(-1)).squeeze(-1)


_CANONICAL_LOCKED_STYLE_PRESETS = (
    BrewStylePrior.soup(),
    BrewStylePrior.modern_turbo(),
    BrewStylePrior.classic_9bar(),
    BrewStylePrior.ristretto(),
)


def sample_training_style_prior(
    ctx: PolicyShotContext,
    rng: np.random.Generator,
    *,
    cold_randomization_prob: float = 0.50,
    warm_randomization_prob: float = 0.20,
    continuous_corridor_prob: float = 0.50,
) -> tuple[BrewStylePrior | None, bool]:
    """Sample a physically consistent Starting Profile corridor for Dual-Limit training rollouts.

    Returns `(style_prior_or_None, override_yield_hint)`:
      - Cold Beans (`hist == 0`): randomly sample canonical presets or continuous corridors across the
        full feasible espresso space (`[0.5..10.5 bar] x [0.4..8.0 mL/s] x [1.3x..4.5x]`).
      - Warm Beans (`hist >= 1`): mostly preserve `Open Adaptive`, and when sampling a restricted
        corridor ONLY select presets or continuous envelopes containing the bean's winning pressures.
    """
    is_warm = bool(ctx.history.comparisons)
    if not is_warm:
        if rng.random() >= cold_randomization_prob:
            return None, False
        if rng.random() >= continuous_corridor_prob:
            sp = _CANONICAL_LOCKED_STYLE_PRESETS[int(rng.integers(0, len(_CANONICAL_LOCKED_STYLE_PRESETS)))]
            return sp, True
        min_p = float(rng.uniform(0.5, 2.5))
        max_p = float(rng.uniform(max(min_p + 1.5, 2.0), 10.5))
        min_q = float(rng.uniform(0.4, 2.0))
        max_q = float(rng.uniform(max(min_q + 1.0, 2.0), 8.0))
        ratio = float(rng.uniform(1.3, 4.5))
        mode = int(rng.choice((STYLE_MODE_ADAPTIVE, STYLE_MODE_PRESSURE, STYLE_MODE_FLOW)))
        return (
            BrewStylePrior(
                "rand_cold",
                min_pressure_bar=min_p,
                max_pressure_bar=max_p,
                min_flow_ml_s=min_q,
                max_flow_ml_s=max_q,
                default_brew_ratio=ratio,
                primary_pump_mode=mode,
            ),
            True,
        )

    if rng.random() >= warm_randomization_prob:
        return None, False
    win_peaks = [float(obs.winner_features.values[9]) for obs in ctx.history.comparisons]
    win_ratios = [float(obs.winner_features.values[0]) for obs in ctx.history.comparisons]
    med_p = float(np.clip(np.median(win_peaks), 0.5, 10.5))
    med_r = float(np.clip(np.median(win_ratios), 1.2, 4.5))
    consistent: list[BrewStylePrior] = []
    for sp in _CANONICAL_LOCKED_STYLE_PRESETS:
        if sp.style_id == "soup_low_pressure" and med_p <= 3.5:
            consistent.append(sp)
        elif sp.style_id == "modern_turbo" and 3.5 < med_p <= 6.5:
            consistent.append(sp)
        elif sp.style_id == "classic_9bar" and med_p >= 6.5:
            consistent.append(sp)
        elif sp.style_id == "ristretto" and med_p >= 6.0 and med_r <= 2.0:
            consistent.append(sp)
    if consistent and rng.random() >= continuous_corridor_prob:
        return consistent[int(rng.integers(0, len(consistent)))], False
    min_p_hi = min(2.5, max(0.5, med_p - 0.5))
    min_p = float(rng.uniform(0.5, min_p_hi)) if min_p_hi > 0.5 + 1e-6 else 0.5
    max_p_lo = min(10.5, max(min_p + 1.5, med_p + 0.5))
    max_p = float(rng.uniform(max_p_lo, 10.5)) if max_p_lo < 10.5 - 1e-6 else 10.5
    min_q = float(rng.uniform(0.4, 2.0))
    max_q = float(rng.uniform(max(min_q + 1.0, 2.5), 8.0))
    ratio = float(np.clip(med_r * float(rng.uniform(0.85, 1.15)), 1.2, 4.5))
    return (
        BrewStylePrior(
            "rand_warm",
            min_pressure_bar=min_p,
            max_pressure_bar=max_p,
            min_flow_ml_s=min_q,
            max_flow_ml_s=max_q,
            default_brew_ratio=ratio,
            primary_pump_mode=STYLE_MODE_ADAPTIVE,
        ),
        False,
    )


def build_training_style_pools(
    train_contexts: Sequence[PolicyShotContext],
) -> dict[str, list[tuple[PolicyShotContext, RewardShotFeatures]]]:
    """Partition strictly-training contexts into physical espresso style pools for bracketed rollout synthesis."""
    pools: dict[str, list[tuple[PolicyShotContext, RewardShotFeatures]]] = {
        "soup": [],
        "turbo": [],
        "mid": [],
        "classic": [],
        "ristretto": [],
        "all": [],
    }
    for c in train_contexts:
        ep = c.episode
        seq = ep.sequence
        n = ep.step_count
        if n < 8:
            continue
        dt_s = float(ep.dt_s)
        elapsed = np.arange(n, dtype=np.float64) * dt_s
        w_end = float(ep.terminal_yield_g) if ep.terminal_yield_g is not None else float(np.max(seq.weight_g))
        dose = float(ep.dose_in_g or 18.0)
        try:
            f22 = extract_reward_features_22d(
                elapsed_s=elapsed,
                pressure_bar=seq.pressure_bar,
                pressure_target_bar=seq.pressure_target_bar,
                beverage_flow_gs=seq.beverage_flow_g_s,
                weight_g=seq.weight_g,
                temperature_c=seq.temperature_c,
                valve_open=seq.valve_open,
                dose_g=dose,
                beverage_out_g=w_end,
                shot_time_s=float(elapsed[-1]),
                roast_level_code=c.roast_level_code,
            )
        except ValueError:
            continue
        item = (c, f22)
        pools["all"].append(item)
        ratio = float(f22.values[0])
        peak_p = float(f22.values[9])
        if peak_p <= 3.5 and ratio >= 2.4:
            pools["soup"].append(item)
        elif 3.8 <= peak_p <= 6.7 and 2.0 <= ratio <= 3.3:
            pools["turbo"].append(item)
        elif 6.7 < peak_p <= 8.3:
            pools["mid"].append(item)
        elif peak_p >= 8.5 and 1.65 <= ratio <= 2.4:
            pools["classic"].append(item)
        if peak_p >= 6.0 and ratio <= 1.65:
            pools["ristretto"].append(item)
    return pools


_BRACKET_TARGET_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("turbo", 0.30),
    ("mid", 0.20),
    ("soup", 0.20),
    ("classic", 0.15),
    ("ristretto", 0.15),
)


def sample_bracketed_training_context(
    style_pools: dict[str, list[tuple[PolicyShotContext, RewardShotFeatures]]],
    *,
    reward_artifact: PreferenceRewardArtifact,
    safety: PolicySafetyConfig,
    rng: np.random.Generator,
    dual_limit: bool,
    history_encoding_mode: str,
    sequence_reward_scorer: GpuSequenceRewardEnsembleScorer | None = None,
    use_sequence_history_encoder: bool = False,
) -> PolicyShotContext | None:
    """Synthesize one leak-free train-only bracketed/cross-style context in Open Adaptive mode.

    Draws winners and both-sided contrasting losers strictly from `train_contexts` style pools so
    the Actor experiences peaked interior optima (e.g. Modern Turbo preferred over BOTH Classic and SOUP)
    as well as 1-pair soft-seed histories, scored purely by the frozen H3 reward model.
    """
    avail = [(name, w) for name, w in _BRACKET_TARGET_WEIGHTS if len(style_pools.get(name, ())) >= 2]
    if len(avail) < 2:
        return None
    names = [n for n, _ in avail]
    weights = np.asarray([w for _, w in avail], dtype=np.float64)
    weights = weights / np.sum(weights)
    target = str(rng.choice(names, p=weights))
    win_pool = style_pools[target]

    # Pick contrasting loser pools (both higher & lower pressure for interior styles!).
    if target == "turbo":
        hi_losers = style_pools["classic"] or style_pools["mid"]
        lo_losers = style_pools["soup"]
    elif target == "mid":
        hi_losers = style_pools["classic"]
        lo_losers = style_pools["soup"] or style_pools["turbo"]
    elif target == "soup":
        hi_losers = style_pools["classic"] or style_pools["mid"]
        lo_losers = style_pools["turbo"] or hi_losers
    elif target == "classic":
        hi_losers = style_pools["soup"] or style_pools["turbo"]
        lo_losers = style_pools["turbo"] or hi_losers
    else:  # ristretto
        hi_losers = style_pools["soup"] or style_pools["turbo"]
        lo_losers = style_pools["turbo"] or style_pools["classic"] or hi_losers

    if not hi_losers and not lo_losers:
        return None
    if not hi_losers:
        hi_losers = lo_losers
    if not lo_losers:
        lo_losers = hi_losers

    # 70% multi-pair two-sided bracket (n=2..6), 30% single-sided / soft-seed (n=1..4).
    two_sided = bool(rng.random() < 0.70)
    n_pairs = int(rng.integers(2, 7)) if two_sided else int(rng.integers(1, 5))
    one_side_pool = hi_losers if rng.random() < 0.65 else lo_losers

    obs_list: list[HistoricalPreferenceObservation] = []
    prior_feats: list[RewardShotFeatures] = []
    seq_obs_list: list[SequenceHistoricalPreferenceObservation] = []
    seq_prior_obs: list[SequenceShotObservation] = []
    for k in range(n_pairs):
        w_ctx, w_feat = win_pool[int(rng.integers(0, len(win_pool)))]
        if two_sided:
            l_pool = hi_losers if (k % 2 == 0) else lo_losers
        else:
            l_pool = one_side_pool
        l_ctx, l_feat = l_pool[int(rng.integers(0, len(l_pool)))]
        conf = float(rng.uniform(0.4, 1.3))
        obs_list.append(HistoricalPreferenceObservation(w_feat, l_feat, confidence=conf))
        prior_feats.append(w_feat)
        prior_feats.append(l_feat)
        if sequence_reward_scorer is not None:
            fv_pair = sequence_reward_scorer.feature_version
            wo = w_ctx.seq_obs if (w_ctx.seq_obs is not None and w_ctx.seq_obs.feature_version == fv_pair) else build_sequence_reward_trajectory_from_episode(w_ctx.episode, roast_level_code=w_ctx.roast_level_code, feature_version=fv_pair)
            lo = l_ctx.seq_obs if (l_ctx.seq_obs is not None and l_ctx.seq_obs.feature_version == fv_pair) else build_sequence_reward_trajectory_from_episode(l_ctx.episode, roast_level_code=l_ctx.roast_level_code, feature_version=fv_pair)
            seq_obs_list.append(SequenceHistoricalPreferenceObservation(wo, lo, confidence=conf))
            seq_prior_obs.append(wo)
            seq_prior_obs.append(lo)

    synth_hist = BeanPreferenceHistory(comparisons=tuple(obs_list), prior_shot_features=tuple(prior_feats))
    seq_hist_cache = (
        sequence_reward_scorer.precompute_history(
            SequencePreferenceHistory(comparisons=tuple(seq_obs_list), prior_shot_observations=tuple(seq_prior_obs))
        )
        if sequence_reward_scorer is not None and seq_obs_list
        else None
    )

    # 75% matching-style training puck (physically compatible grind), 25% any random training puck.
    all_pool = style_pools["all"]
    if rng.random() < 0.75:
        base_ctx = win_pool[int(rng.integers(0, len(win_pool)))][0]
    else:
        base_ctx = all_pool[int(rng.integers(0, len(all_pool)))][0]

    dose_g = float(base_ctx.episode.dose_in_g or 18.0)
    y_hint = nominal_yield_for_dose(
        dose_g,
        min_yield_g=safety.min_yield_stop_g,
        max_yield_g=safety.max_yield_stop_g,
    )
    sp = BrewStylePrior.open_adaptive() if dual_limit else None
    if use_sequence_history_encoder and sequence_reward_scorer is not None:
        b_ctx, hf, hlc, hm = sequence_reward_scorer.build_actor_history_inputs(
            seq_hist_cache,
            dose_in_g=dose_g,
            target_yield_hint_g=y_hint,
            roast_level_code=base_ctx.roast_level_code,
            style_prior=sp,
            history_encoding_mode=history_encoding_mode,
        )
    else:
        b_ctx = build_bean_taste_context(
            reward_artifact,
            synth_hist,
            dose_in_g=dose_g,
            target_yield_hint_g=y_hint,
            roast_level_code=base_ctx.roast_level_code,
            style_prior=sp,
            history_encoding_mode=history_encoding_mode,
        )
        hf = hlc = hm = None
        if uses_history_set_encoder(history_encoding_mode):
            hf, hlc, hm = extract_history_pair_tensors(
                reward_artifact,
                synth_hist,
                history_encoding_mode=history_encoding_mode,
            )
    return PolicyShotContext(
        episode_id=f"bracket_{target}_{base_ctx.episode_id}",
        user_id=base_ctx.user_id,
        episode=base_ctx.episode,
        history=synth_hist,
        roast_level_code=base_ctx.roast_level_code,
        target_yield_hint_g=y_hint,
        bean_context=b_ctx,
        human_h3_reward=base_ctx.human_h3_reward,
        style_prior=sp,
        hist_pair_feats=hf,
        hist_pair_log_conf=hlc,
        hist_pair_mask=hm,
        seq_history_cache=seq_hist_cache,
        seq_obs=base_ctx.seq_obs,
    )


def centered_par_reward(margin: float) -> float:
    """Zero-centered Preference-Anchored Reward: 2 * sigmoid(margin) - 1 = tanh(margin / 2) in (-1, +1)."""
    m = float(margin)
    if not math.isfinite(m):
        raise ValueError(f"PAR margin must be finite, got {margin!r}")
    return float(math.tanh(0.5 * m))


def compute_observable_par_references(train_contexts: Sequence[PolicyShotContext]) -> dict[str, float]:
    """Compute leak-free, 100% bean-context-observable PAR reference scores from training contexts only."""
    if not train_contexts:
        raise ValueError("train_contexts must be non-empty")
    all_vals = [float(c.human_h3_reward) for c in train_contexts]
    cold_vals = [float(c.human_h3_reward) for c in train_contexts if c.bean_context.history_pair_count == 0]
    warm_vals = [float(c.human_h3_reward) for c in train_contexts if c.bean_context.history_pair_count > 0]
    base_cold = float(np.mean(cold_vals)) if cold_vals else float(np.mean(all_vals))
    base_warm = float(np.mean(warm_vals)) if warm_vals else base_cold

    cold_soup: list[float] = []
    warm_soup: list[float] = []
    cold_turbo: list[float] = []
    cold_classic: list[float] = []
    cold_rist: list[float] = []
    cold_long: list[float] = []
    for c in train_contexts:
        seq = c.episode.sequence
        pk = float(np.max(seq.pressure_bar))
        dose = max(float(c.episode.dose_in_g or 18.0), 1.0)
        y_end = float(c.episode.terminal_yield_g or np.max(seq.weight_g))
        ratio = y_end / dose
        r = float(c.human_h3_reward)
        is_warm = c.bean_context.history_pair_count > 0
        if pk <= 3.5:
            (warm_soup if is_warm else cold_soup).append(r)
        elif not is_warm:
            if 4.0 <= pk <= 6.5 and ratio >= 2.2:
                cold_turbo.append(r)
            elif pk >= 7.5 and 1.7 <= ratio <= 2.4:
                cold_classic.append(r)
            if ratio <= 1.65:
                cold_rist.append(r)
            elif ratio >= 3.0:
                cold_long.append(r)

    soup_cold_ref = float(np.mean(cold_soup)) if cold_soup else base_cold
    soup_warm_ref = float(np.mean(warm_soup)) if warm_soup else (soup_cold_ref + max(0.0, base_warm - base_cold))
    return {
        "open_adaptive": base_cold,
        "warm_open": base_warm,
        "soup_low_pressure": soup_cold_ref,
        "warm_soup": soup_warm_ref,
        "modern_turbo": float(np.mean(cold_turbo)) if cold_turbo else base_cold,
        "classic_9bar": float(np.mean(cold_classic)) if cold_classic else base_cold,
        "ristretto": float(np.mean(cold_rist)) if cold_rist else base_cold,
        "long_allonge": float(np.mean(cold_long)) if cold_long else base_cold,
    }


def resolve_observable_par_ref(ctx: PolicyShotContext, ref_table: dict[str, float]) -> float:
    """Resolve the deterministic, observable PAR reference score from `(style_prior, has_hist)`."""
    sp = ctx.style_prior
    is_warm = ctx.bean_context.history_pair_count > 0
    if sp is not None and sp.style_id != "open_adaptive":
        if sp.style_id == "soup_low_pressure":
            return float(ref_table["warm_soup"] if is_warm else ref_table["soup_low_pressure"])
        if sp.style_id in ref_table:
            return float(ref_table[sp.style_id])
        if sp.max_pressure_bar <= 3.8:
            return float(ref_table["warm_soup"] if is_warm else ref_table["soup_low_pressure"])
        if sp.max_pressure_bar <= 6.8:
            return float(ref_table["modern_turbo"])
        if sp.default_brew_ratio <= 1.65:
            return float(ref_table["ristretto"])
        if sp.default_brew_ratio >= 3.0:
            return float(ref_table["long_allonge"])
        return float(ref_table["classic_9bar"])
    return float(ref_table["warm_open"] if is_warm else ref_table["open_adaptive"])


def apply_terminal_centered_par(
    episode: ReplayEpisode,
    *,
    terminal_score: float,
    r_ref: float,
) -> ReplayEpisode:
    """Replace an episode's reward trajectory with pure terminal centered PAR in (-1, +1)."""
    t_len = int(episode.obs.shape[0])
    rew = np.zeros(t_len, dtype=np.float32)
    if t_len > 0:
        rew[-1] = float(centered_par_reward(float(terminal_score) - float(r_ref)))
    episode.rew = rew
    return episode


def _project_dual_mode_actions(obs: torch.Tensor, act: torch.Tensor, live_dim: int) -> torch.Tensor:
    """Project Dual-Limit actor actions onto the active subspace for single-mode Pressure/Flow episodes.

    Matches `PolicySafetyConfig.decode_safe_dual_action` & `NeubayClosedLoopSimulator`:
    - `mode_flag < 0.25` (Pressure-Only): `a_q = +1.0` (`q_hi` open), `a_m = -0.8`; preserves gradients on `a_p, a_y`.
    - `mode_flag > 0.75` (Flow-Only): `a_p = +1.0` (`p_hi` open), `a_m = +0.8`; preserves gradients on `a_q, a_y`.
    - Adaptive (`0.25 <= mode_flag <= 0.75`): leaves all 4 action channels untouched.
    """
    mode_flag = obs[..., live_dim + 7]
    is_press = mode_flag < 0.25
    is_flow = mode_flag > 0.75
    a_p = torch.where(is_flow, torch.ones_like(act[..., 0]), act[..., 0])
    a_q = torch.where(is_press, torch.ones_like(act[..., 1]), act[..., 1])
    a_y = act[..., 2]
    a_m = torch.where(
        is_flow,
        torch.full_like(act[..., 3], 0.8),
        torch.where(is_press, torch.full_like(act[..., 3], -0.8), act[..., 3]),
    )
    return torch.stack((a_p, a_q, a_y, a_m), dim=-1)


class NeubayActorCriticTrainer:
    """Recurrent REDQ NEUBAY Actor-Critic trainer across all K=100 world models + frozen H3 reward."""

    def __init__(self, config: NeubayTrainingConfig | None = None) -> None:
        self.config = config or NeubayTrainingConfig()
        self.eval_history: list[tuple[int, int, NeubayPolicyEvalMetrics]] = []

    def train_and_evaluate(
        self,
        *,
        world_model: VectorizedHydraulicGRUEnsemble,
        reward_artifact: PreferenceRewardArtifact,
        train_contexts: Sequence[PolicyShotContext],
        eval_contexts: Sequence[PolicyShotContext],
        sequence_reward_ensemble: SequencePreferenceRewardEnsembleArtifact | None = None,
        sequence_lcb_beta: float | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> tuple[NeubayActorArtifact, NeubayPolicyEvalMetrics]:
        if not train_contexts or not eval_contexts:
            raise ValueError("train_contexts and eval_contexts must both be non-empty")

        self.eval_history = []
        cfg = self.config
        device = resolve_torch_device(cfg.device)
        torch.manual_seed(cfg.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)
        rng = np.random.default_rng(cfg.seed)

        if cfg.use_sequence_history_encoder and sequence_reward_ensemble is None:
            raise ValueError("NeubayTrainingConfig.use_sequence_history_encoder=True requires sequence_reward_ensemble")
        hist_emb_dim = sequence_reward_ensemble.emb_dim if (cfg.use_sequence_history_encoder and sequence_reward_ensemble is not None) else reward_artifact.emb_dim
        obs_dim = policy_obs_dim(
            hist_emb_dim,
            dual_limit=cfg.dual_limit,
            history_encoding_mode=cfg.history_encoding_mode,
            history_set_out_dim=cfg.history_set_out_dim,
        )
        act_dim = DUAL_POLICY_ACTION_DIM if cfg.dual_limit else POLICY_ACTION_DIM
        live_dim = DUAL_POLICY_LIVE_OBS_DIM if cfg.dual_limit else POLICY_LIVE_OBS_DIM
        actor = RecurrentTanhGaussianActor(
            obs_dim=obs_dim,
            rnn_hidden_dim=cfg.rnn_hidden_dim,
            mlp_hidden_dim=cfg.mlp_hidden_dim,
            skip_bean_context=cfg.skip_bean_context,
            dual_limit=cfg.dual_limit,
            h3_emb_dim=hist_emb_dim,
            history_encoding_mode=cfg.history_encoding_mode,
            history_set_hidden_dim=cfg.history_set_hidden_dim,
            history_set_out_dim=cfg.history_set_out_dim,
        ).to(device)
        critic = VectorizedRedqCriticEnsemble(
            obs_dim=obs_dim,
            rnn_hidden_dim=cfg.rnn_hidden_dim,
            mlp_hidden_dim=cfg.mlp_hidden_dim,
            ensemble_size=cfg.critic_ensemble_size,
            skip_bean_context=cfg.skip_bean_context,
            dual_limit=cfg.dual_limit,
            h3_emb_dim=hist_emb_dim,
            history_encoding_mode=cfg.history_encoding_mode,
            history_set_hidden_dim=cfg.history_set_hidden_dim,
            history_set_out_dim=cfg.history_set_out_dim,
        ).to(device)
        target_critic = copy.deepcopy(critic).to(device)
        for p in target_critic.parameters():
            p.requires_grad_(False)

        actor_opt = torch.optim.AdamW(
            [
                {"params": actor.encoder.parameters(), "lr": cfg.rnn_lr},
                {"params": actor.head_parameters(), "lr": cfg.actor_lr},
            ],
            weight_decay=1e-4,
        )
        total_grad_steps = cfg.total_iterations * cfg.updates_per_iteration
        actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=max(1, total_grad_steps), eta_min=0.0)

        critic_opt = torch.optim.AdamW(
            [
                {"params": critic.encoder.parameters(), "lr": cfg.rnn_lr},
                {"params": critic.head_parameters(), "lr": cfg.critic_lr},
            ],
            weight_decay=1e-4,
        )

        target_entropy = -float(act_dim)
        log_alpha = torch.tensor(math.log(cfg.initial_alpha), dtype=torch.float32, device=device, requires_grad=True)
        alpha_opt = torch.optim.Adam([log_alpha], lr=cfg.alpha_lr)

        seq_scorer = (
            GpuSequenceRewardEnsembleScorer(sequence_reward_ensemble, device=device)
            if sequence_reward_ensemble is not None
            else None
        )
        simulator = NeubayClosedLoopSimulator(
            world_model=world_model,
            reward_artifact=reward_artifact,
            safety_config=cfg.safety,
            device=device,
            sequence_reward_scorer=seq_scorer,
            sequence_lcb_beta=sequence_lcb_beta,
            use_sequence_history_encoder=cfg.use_sequence_history_encoder,
        )

        par_refs = compute_observable_par_references(train_contexts) if cfg.use_centered_par else None
        ent_shift = target_entropy if cfg.zero_center_entropy_baseline else 0.0

        # Populate real logged episode replay buffer (ratio kappa in NEUBAY).
        real_contexts: list[PolicyShotContext] = list(train_contexts)
        real_buffer: list[ReplayEpisode] = []
        for c in train_contexts:
            ep = build_real_replay_episode(
                c,
                cfg.safety,
                dual_limit=cfg.dual_limit,
                reward_artifact=reward_artifact,
            )
            if par_refs is not None:
                apply_terminal_centered_par(ep, terminal_score=c.human_h3_reward, r_ref=resolve_observable_par_ref(c, par_refs))
            real_buffer.append(ep)

        # Optional Balanced Equipped-SOUP real replay tagging (gives Dual-Limit actors clean real Flow-Mode SOUP coverage).
        soup_real_idxs_list: list[int] = []
        if cfg.dual_limit and float(cfg.equipped_soup_real_prob) > 0.0:
            sp_soup = BrewStylePrior.soup()
            for c in train_contexts:
                seq = c.episode.sequence
                pk_p = float(np.max(seq.pressure_bar))
                fm_frac = float(np.mean(seq.pump_target_mode == PUMP_TARGET_MODE_FLOW))
                dose_g = float(c.episode.dose_in_g or 18.0)
                y_end = float(c.episode.terminal_yield_g or np.max(seq.weight_g))
                if pk_p <= 3.5 and (y_end / max(dose_g, 1.0)) >= 2.2 and fm_frac >= 0.40:
                    y_h = sp_soup.suggested_yield_g(
                        dose_g,
                        min_yield_g=cfg.safety.min_yield_stop_g,
                        max_yield_g=cfg.safety.max_yield_stop_g,
                    )
                    if cfg.use_sequence_history_encoder and seq_scorer is not None:
                        b_ctx_s, hf_s, hlc_s, hm_s = seq_scorer.build_actor_history_inputs(
                            c.seq_history_cache,
                            dose_in_g=dose_g,
                            target_yield_hint_g=y_h,
                            roast_level_code=c.roast_level_code,
                            style_prior=sp_soup,
                            history_encoding_mode=cfg.history_encoding_mode,
                        )
                    else:
                        b_ctx_s = build_bean_taste_context(
                            reward_artifact,
                            c.history,
                            dose_in_g=dose_g,
                            target_yield_hint_g=y_h,
                            roast_level_code=c.roast_level_code,
                            style_prior=sp_soup,
                            history_encoding_mode=cfg.history_encoding_mode,
                        )
                        hf_s, hlc_s, hm_s = c.hist_pair_feats, c.hist_pair_log_conf, c.hist_pair_mask
                    c_soup = PolicyShotContext(
                        episode_id=c.episode_id,
                        user_id=c.user_id,
                        episode=c.episode,
                        history=c.history,
                        roast_level_code=c.roast_level_code,
                        target_yield_hint_g=y_h,
                        bean_context=b_ctx_s,
                        human_h3_reward=c.human_h3_reward,
                        style_prior=sp_soup,
                        hist_pair_feats=hf_s,
                        hist_pair_log_conf=hlc_s,
                        hist_pair_mask=hm_s,
                        seq_history_cache=c.seq_history_cache,
                        real_dense_rewards=c.real_dense_rewards,
                        seq_obs=c.seq_obs,
                    )
                    ep_s = build_real_replay_episode(
                        c_soup,
                        cfg.safety,
                        dual_limit=cfg.dual_limit,
                        reward_artifact=reward_artifact,
                    )
                    if par_refs is not None:
                        apply_terminal_centered_par(
                            ep_s,
                            terminal_score=c.human_h3_reward,
                            r_ref=resolve_observable_par_ref(c_soup, par_refs),
                        )
                    soup_real_idxs_list.append(len(real_buffer))
                    real_contexts.append(c_soup)
                    real_buffer.append(ep_s)
        soup_real_indices = np.asarray(soup_real_idxs_list, dtype=np.int64)

        # Optional 3-Mode Contextual Control Mode real replay tagging:
        # Tags genuine Pressure-Mode (fm_frac <= 0.05) and Flow-Mode (fm_frac >= 0.70) real shots
        # with STYLE_MODE_PRESSURE / STYLE_MODE_FLOW so both real and imagined batches cover all 3 modes cleanly.
        press_real_idxs_list: list[int] = []
        flow_real_idxs_list: list[int] = []
        if cfg.dual_limit and float(cfg.control_mode_randomization_prob) > 0.0:
            sp_press_open = apply_control_mode_override(BrewStylePrior.open_adaptive(), STYLE_MODE_PRESSURE)
            sp_flow_open = apply_control_mode_override(BrewStylePrior.open_adaptive(), STYLE_MODE_FLOW)
            for c in train_contexts:
                seq = c.episode.sequence
                fm_frac = float(np.mean(seq.pump_target_mode == PUMP_TARGET_MODE_FLOW))
                if fm_frac <= 0.05:
                    sp_tag = sp_press_open
                    target_list = press_real_idxs_list
                elif fm_frac >= 0.70:
                    sp_tag = sp_flow_open
                    target_list = flow_real_idxs_list
                else:
                    continue
                dose_g = float(c.episode.dose_in_g or 18.0)
                y_h = float(c.target_yield_hint_g)
                if cfg.use_sequence_history_encoder and seq_scorer is not None:
                    b_ctx_m, hf_m, hlc_m, hm_m = seq_scorer.build_actor_history_inputs(
                        c.seq_history_cache,
                        dose_in_g=dose_g,
                        target_yield_hint_g=y_h,
                        roast_level_code=c.roast_level_code,
                        style_prior=sp_tag,
                        history_encoding_mode=cfg.history_encoding_mode,
                    )
                else:
                    b_ctx_m = build_bean_taste_context(
                        reward_artifact,
                        c.history,
                        dose_in_g=dose_g,
                        target_yield_hint_g=y_h,
                        roast_level_code=c.roast_level_code,
                        style_prior=sp_tag,
                        history_encoding_mode=cfg.history_encoding_mode,
                    )
                    hf_m, hlc_m, hm_m = c.hist_pair_feats, c.hist_pair_log_conf, c.hist_pair_mask
                c_mode = PolicyShotContext(
                    episode_id=c.episode_id,
                    user_id=c.user_id,
                    episode=c.episode,
                    history=c.history,
                    roast_level_code=c.roast_level_code,
                    target_yield_hint_g=y_h,
                    bean_context=b_ctx_m,
                    human_h3_reward=c.human_h3_reward,
                    style_prior=sp_tag,
                    hist_pair_feats=hf_m,
                    hist_pair_log_conf=hlc_m,
                    hist_pair_mask=hm_m,
                    seq_history_cache=c.seq_history_cache,
                    real_dense_rewards=c.real_dense_rewards,
                    seq_obs=c.seq_obs,
                )
                ep_m = build_real_replay_episode(
                    c_mode,
                    cfg.safety,
                    dual_limit=cfg.dual_limit,
                    reward_artifact=reward_artifact,
                )
                if par_refs is not None:
                    apply_terminal_centered_par(
                        ep_m,
                        terminal_score=c.human_h3_reward,
                        r_ref=resolve_observable_par_ref(c_mode, par_refs),
                    )
                target_list.append(len(real_buffer))
                real_contexts.append(c_mode)
                real_buffer.append(ep_m)
        press_real_indices = np.asarray(press_real_idxs_list, dtype=np.int64)
        flow_real_indices = np.asarray(flow_real_idxs_list, dtype=np.int64)

        use_multi_shot_bags = int(cfg.bag_horizon) > 1 and float(cfg.bag_rollout_ratio) > 0.0
        style_pools = (
            build_training_style_pools(train_contexts)
            if (float(cfg.bracketed_history_prob) > 0.0 or (use_multi_shot_bags and float(cfg.bag_synth_style_prob) > 0.0))
            else None
        )
        bag_seed_pool = [c for c in train_contexts if c.bean_context.history_pair_count >= 2]
        if not bag_seed_pool:
            bag_seed_pool = [c for c in train_contexts if c.bean_context.history_pair_count >= 1]
        if not bag_seed_pool:
            bag_seed_pool = list(train_contexts)
        bag_buffer: list[BagRolloutEpisode] = []

        def _ensure_real_next_state(idx: int) -> ReplayEpisode:
            ep = real_buffer[idx]
            if ep.next_shot_obs0 is None:
                c = real_contexts[idx]
                if cfg.use_sequence_history_encoder and seq_scorer is not None:
                    fv_real = seq_scorer.feature_version
                    real_obs = c.seq_obs if (c.seq_obs is not None and c.seq_obs.feature_version == fv_real) else build_sequence_reward_trajectory_from_episode(c.episode, roast_level_code=c.roast_level_code, feature_version=fv_real)
                    next_sh = advance_stationary_sequence_history(
                        c.seq_history_cache,
                        real_obs,
                        seq_scorer=seq_scorer,
                        rng=rng,
                    )
                    obs0, hf0, hlc0, hm0 = build_initial_shot_state(
                        c,
                        c.history,
                        reward_artifact=reward_artifact,
                        safety=cfg.safety,
                        dual_limit=cfg.dual_limit,
                        history_encoding_mode=cfg.history_encoding_mode,
                        seq_scorer=seq_scorer,
                        seq_history_cache=next_sh,
                    )
                else:
                    feat = extract_context_real_features(c)
                    next_h = advance_stationary_history(
                        c.history,
                        feat,
                        reward_artifact=reward_artifact,
                        rng=rng,
                    )
                    obs0, hf0, hlc0, hm0 = build_initial_shot_state(
                        c,
                        next_h,
                        reward_artifact=reward_artifact,
                        safety=cfg.safety,
                        dual_limit=cfg.dual_limit,
                        history_encoding_mode=cfg.history_encoding_mode,
                    )
                ep.next_shot_obs0 = obs0
                ep.next_shot_hf = hf0
                ep.next_shot_hlc = hlc0
                ep.next_shot_hm = hm0
            return ep

        def _attach_single_rollout_next_states(
            rb: SimulatedRolloutBatch,
            ctxs: Sequence[PolicyShotContext],
        ) -> list[ReplayEpisode]:
            assert rb.extracted_features is not None
            for idx_e, (ep, c, feat) in enumerate(zip(rb.episodes, ctxs, rb.extracted_features)):
                if cfg.use_sequence_history_encoder and seq_scorer is not None and rb.extracted_seq_obs is not None:
                    next_sh = advance_stationary_sequence_history(
                        c.seq_history_cache,
                        rb.extracted_seq_obs[idx_e],
                        seq_scorer=seq_scorer,
                        rng=rng,
                    )
                    obs0, hf0, hlc0, hm0 = build_initial_shot_state(
                        c,
                        c.history,
                        reward_artifact=reward_artifact,
                        safety=cfg.safety,
                        dual_limit=cfg.dual_limit,
                        history_encoding_mode=cfg.history_encoding_mode,
                        seq_scorer=seq_scorer,
                        seq_history_cache=next_sh,
                    )
                else:
                    next_h = advance_stationary_history(
                        c.history,
                        feat,
                        reward_artifact=reward_artifact,
                        rng=rng,
                    )
                    obs0, hf0, hlc0, hm0 = build_initial_shot_state(
                        c,
                        next_h,
                        reward_artifact=reward_artifact,
                        safety=cfg.safety,
                        dual_limit=cfg.dual_limit,
                        history_encoding_mode=cfg.history_encoding_mode,
                    )
                ep.next_shot_obs0 = obs0
                ep.next_shot_hf = hf0
                ep.next_shot_hlc = hlc0
                ep.next_shot_hm = hm0
            return rb.episodes

        def _sample_bag_seeds(n_bags: int) -> list[PolicyShotContext]:
            seeds: list[PolicyShotContext] = []
            for _ in range(n_bags):
                if style_pools is not None and float(cfg.bag_synth_style_prob) > 0.0 and rng.random() < float(cfg.bag_synth_style_prob):
                    synth = sample_bracketed_training_context(
                        style_pools,
                        reward_artifact=reward_artifact,
                        safety=cfg.safety,
                        rng=rng,
                        dual_limit=cfg.dual_limit,
                        history_encoding_mode=cfg.history_encoding_mode,
                        sequence_reward_scorer=seq_scorer,
                        use_sequence_history_encoder=cfg.use_sequence_history_encoder,
                    )
                    if synth is not None:
                        seeds.append(synth)
                        continue
                seeds.append(bag_seed_pool[int(rng.integers(0, len(bag_seed_pool)))])
            return seeds

        @torch.no_grad()
        def _eval_single_tick_target_v(
            obs0_list: Sequence[np.ndarray],
            hf_list: Sequence[np.ndarray | None],
            hlc_list: Sequence[np.ndarray | None],
            hm_list: Sequence[np.ndarray | None],
            sub_idx: torch.Tensor,
            alpha_val: torch.Tensor,
        ) -> torch.Tensor:
            obs0_t = torch.from_numpy(np.stack(obs0_list, axis=0).astype(np.float32)).to(device).unsqueeze(1)
            if hf_list[0] is not None:
                hf0_t: torch.Tensor | None = torch.from_numpy(np.stack(hf_list, axis=0).astype(np.float32)).to(device)  # type: ignore[arg-type]
                hlc0_t: torch.Tensor | None = torch.from_numpy(np.stack(hlc_list, axis=0).astype(np.float32)).to(device)  # type: ignore[arg-type]
                hm0_t: torch.Tensor | None = torch.from_numpy(np.stack(hm_list, axis=0).astype(np.float32)).to(device)  # type: ignore[arg-type]
            else:
                hf0_t = hlc0_t = hm0_t = None
            pi_a0, pi_lp0, _ = actor.sample_sequence(obs0_t, hf0_t, hlc0_t, hm0_t)
            pi_a0_eff = _project_dual_mode_actions(obs0_t, pi_a0, live_dim) if cfg.dual_limit else pi_a0
            q0_all, _ = target_critic.forward_sequence(obs0_t, pi_a0_eff, hf0_t, hlc0_t, hm0_t)
            q0_min = q0_all.index_select(0, sub_idx).min(dim=0).values[:, 0]
            return q0_min - alpha_val * (pi_lp0[:, 0] + ent_shift)
        warm_train_indices = np.asarray(
            [i for i, c in enumerate(train_contexts) if c.bean_context.history_pair_count > 0],
            dtype=np.int64,
        )
        cold_train_indices = np.asarray(
            [i for i, c in enumerate(train_contexts) if c.bean_context.history_pair_count == 0],
            dtype=np.int64,
        )
        soup_train_indices = np.asarray(
            [i for i, c in enumerate(train_contexts) if float(np.max(c.episode.sequence.pressure_bar)) <= 3.8],
            dtype=np.int64,
        )
        use_balanced_hist = (
            cfg.history_sample_prob is not None
            and len(warm_train_indices) > 0
            and len(cold_train_indices) > 0
        )
        use_soup_boost = (
            cfg.soup_sample_prob is not None
            and float(cfg.soup_sample_prob) > 0.0
            and len(soup_train_indices) > 0
        )
        model_buffer: list[ReplayEpisode] = []

        def _sample_train_indices(n: int) -> np.ndarray:
            n_soup = int(round(n * float(cfg.soup_sample_prob))) if use_soup_boost else 0
            n_soup = min(max(0, n_soup), n)
            n_rem = n - n_soup
            parts: list[np.ndarray] = []
            if n_soup > 0:
                parts.append(soup_train_indices[rng.integers(0, len(soup_train_indices), size=n_soup)])
            if n_rem > 0:
                if not use_balanced_hist:
                    parts.append(rng.integers(0, len(train_contexts), size=n_rem))
                else:
                    n_warm = min(max(0, int(round(n_rem * float(cfg.history_sample_prob)))), n_rem)
                    n_cold = n_rem - n_warm
                    if n_warm > 0:
                        parts.append(warm_train_indices[rng.integers(0, len(warm_train_indices), size=n_warm)])
                    if n_cold > 0:
                        parts.append(cold_train_indices[rng.integers(0, len(cold_train_indices), size=n_cold)])
            out = np.concatenate(parts, axis=0)
            rng.shuffle(out)
            return out

        def _sample_real_batch_indices(n: int) -> np.ndarray:
            parts_r: list[np.ndarray] = []
            rem = n
            if len(soup_real_indices) > 0 and float(cfg.equipped_soup_real_prob) > 0.0 and rem > 0:
                n_eq = min(max(1, int(round(n * float(cfg.equipped_soup_real_prob)))), rem)
                parts_r.append(soup_real_indices[rng.integers(0, len(soup_real_indices), size=n_eq)])
                rem -= n_eq
            mode_p = float(cfg.control_mode_randomization_prob)
            if cfg.dual_limit and mode_p > 0.0 and rem > 0:
                max_mode_budget = max(0, min(rem, int(round(n * min(0.35, 0.5 * mode_p)))))
                if max_mode_budget > 0:
                    has_p = len(press_real_indices) > 0
                    has_f = len(flow_real_indices) > 0
                    if has_p and has_f:
                        n_pm = max_mode_budget // 2
                        n_fm = max_mode_budget - n_pm
                    elif has_p:
                        n_pm, n_fm = max_mode_budget, 0
                    elif has_f:
                        n_pm, n_fm = 0, max_mode_budget
                    else:
                        n_pm = n_fm = 0
                    if n_pm > 0:
                        parts_r.append(press_real_indices[rng.integers(0, len(press_real_indices), size=n_pm)])
                        rem -= n_pm
                    if n_fm > 0:
                        parts_r.append(flow_real_indices[rng.integers(0, len(flow_real_indices), size=n_fm)])
                        rem -= n_fm
            if not parts_r:
                return _sample_train_indices(n)
            if rem > 0:
                parts_r.append(_sample_train_indices(rem))
            out_r = np.concatenate(parts_r, axis=0)
            rng.shuffle(out_r)
            return out_r

        def _equip_style_prior(c: PolicyShotContext, sp: BrewStylePrior, *, override_y: bool) -> PolicyShotContext:
            dose_g = float(c.episode.dose_in_g or 18.0)
            y_hint = (
                sp.suggested_yield_g(
                    dose_g,
                    min_yield_g=cfg.safety.min_yield_stop_g,
                    max_yield_g=cfg.safety.max_yield_stop_g,
                )
                if override_y
                else float(c.target_yield_hint_g)
            )
            if cfg.use_sequence_history_encoder and seq_scorer is not None:
                b_ctx, hf_s, hlc_s, hm_s = seq_scorer.build_actor_history_inputs(
                    c.seq_history_cache,
                    dose_in_g=dose_g,
                    target_yield_hint_g=y_hint,
                    roast_level_code=c.roast_level_code,
                    style_prior=sp,
                    history_encoding_mode=cfg.history_encoding_mode,
                )
            else:
                b_ctx = build_bean_taste_context(
                    reward_artifact,
                    c.history,
                    dose_in_g=dose_g,
                    target_yield_hint_g=y_hint,
                    roast_level_code=c.roast_level_code,
                    style_prior=sp,
                    history_encoding_mode=cfg.history_encoding_mode,
                )
                hf_s, hlc_s, hm_s = c.hist_pair_feats, c.hist_pair_log_conf, c.hist_pair_mask
            return PolicyShotContext(
                episode_id=c.episode_id,
                user_id=c.user_id,
                episode=c.episode,
                history=c.history,
                roast_level_code=c.roast_level_code,
                target_yield_hint_g=y_hint,
                bean_context=b_ctx,
                human_h3_reward=c.human_h3_reward,
                style_prior=sp,
                hist_pair_feats=hf_s,
                hist_pair_log_conf=hlc_s,
                hist_pair_mask=hm_s,
                seq_history_cache=c.seq_history_cache,
                real_dense_rewards=c.real_dense_rewards,
                seq_obs=c.seq_obs,
            )

        def _sample_contexts(n: int) -> list[PolicyShotContext]:
            idxs = _sample_train_indices(n)
            sampled = [train_contexts[int(i)] for i in idxs]
            if not cfg.dual_limit and float(cfg.bracketed_history_prob) <= 0.0:
                return sampled
            # Condition imagined rollouts across canonical presets + continuous valid corridors
            # (+ optional leak-free train-only bracketed interior-style histories):
            # Cold Beans explore all styles freely; Warm Beans stay mostly Open Adaptive and only
            # receive corridors physically consistent with their winning shots.
            out_ctxs: list[PolicyShotContext] = []
            cold_p = float(cfg.style_randomization_prob) if cfg.dual_limit else 0.0
            warm_p = 0.4 * cold_p
            brack_p = float(cfg.bracketed_history_prob)
            balance_soup = cfg.dual_limit and float(cfg.equipped_soup_real_prob) > 0.0
            mode_rand_p = float(cfg.control_mode_randomization_prob) if cfg.dual_limit else 0.0

            def _maybe_randomize_control_mode(ctx_in: PolicyShotContext) -> PolicyShotContext:
                if mode_rand_p <= 0.0:
                    return ctx_in
                sp_cur = ctx_in.style_prior if ctx_in.style_prior is not None else BrewStylePrior.open_adaptive()
                if sp_cur.primary_pump_mode != STYLE_MODE_ADAPTIVE:
                    return ctx_in
                if rng.random() >= mode_rand_p:
                    return ctx_in
                forced_mode = STYLE_MODE_PRESSURE if (rng.random() < 0.5) else STYLE_MODE_FLOW
                return _equip_style_prior(
                    ctx_in,
                    apply_control_mode_override(sp_cur, forced_mode),
                    override_y=False,
                )

            for c in sampled:
                if style_pools is not None and brack_p > 0.0 and rng.random() < brack_p:
                    synth = sample_bracketed_training_context(
                        style_pools,
                        reward_artifact=reward_artifact,
                        safety=cfg.safety,
                        rng=rng,
                        dual_limit=cfg.dual_limit,
                        history_encoding_mode=cfg.history_encoding_mode,
                        sequence_reward_scorer=seq_scorer,
                        use_sequence_history_encoder=cfg.use_sequence_history_encoder,
                    )
                    if synth is not None:
                        if balance_soup and synth.episode_id.startswith("bracket_soup_") and rng.random() < 0.40:
                            synth = _equip_style_prior(synth, BrewStylePrior.soup(), override_y=True)
                        else:
                            synth = _maybe_randomize_control_mode(synth)
                        out_ctxs.append(synth)
                        continue
                if not cfg.dual_limit or cold_p <= 0.0:
                    out_ctxs.append(_maybe_randomize_control_mode(c))
                    continue
                if balance_soup and float(np.max(c.episode.sequence.pressure_bar)) <= 3.5 and rng.random() < 0.45:
                    sp, override_y = BrewStylePrior.soup(), True
                else:
                    sp, override_y = sample_training_style_prior(
                        c,
                        rng,
                        cold_randomization_prob=cold_p,
                        warm_randomization_prob=warm_p,
                        continuous_corridor_prob=0.50,
                    )
                if sp is not None:
                    out_ctxs.append(_maybe_randomize_control_mode(_equip_style_prior(c, sp, override_y=override_y)))
                else:
                    out_ctxs.append(_maybe_randomize_control_mode(c))
            return out_ctxs

        def _shape_rollout_batch(rb: SimulatedRolloutBatch, ctxs: Sequence[PolicyShotContext]) -> list[ReplayEpisode]:
            if par_refs is not None:
                for ep, c, r_term in zip(rb.episodes, ctxs, rb.h3_rewards):
                    apply_terminal_centered_par(
                        ep,
                        terminal_score=float(r_term),
                        r_ref=resolve_observable_par_ref(c, par_refs),
                    )
            return rb.episodes

        def _shape_bag_batch(bags_in: list[BagRolloutEpisode], seeds: Sequence[PolicyShotContext]) -> list[BagRolloutEpisode]:
            if par_refs is not None:
                for bg, seed_c in zip(bags_in, seeds):
                    for s_i, (ep, r_term) in enumerate(zip(bg.shots, bg.shot_rewards)):
                        r_ref_s = float(par_refs["warm_open"] if s_i > 0 else resolve_observable_par_ref(seed_c, par_refs))
                        apply_terminal_centered_par(ep, terminal_score=float(r_term), r_ref=r_ref_s)
            return bags_in

        # Precompute fixed unseen-user evaluation subset & human baseline audit once.
        eval_sub = list(eval_contexts)
        if len(eval_sub) > cfg.eval_episode_count:
            eval_idxs = np.linspace(0, len(eval_sub) - 1, num=cfg.eval_episode_count, dtype=np.int64)
            eval_sub = [eval_sub[int(i)] for i in eval_idxs]
        human_audit = compute_human_audit(eval_sub, reward_artifact)

        # Warm-up model replay buffer with initial K=100 rollouts (single-shot + optional multi-shot bags).
        if use_multi_shot_bags:
            n_warm_bags = max(2, cfg.warmup_rollout_batches // 2)
            for _ in range(n_warm_bags):
                b_seeds = _sample_bag_seeds(cfg.bag_rollout_batch_size)
                fresh_bags = simulator.rollout_bag_batch(
                    actor,
                    b_seeds,
                    bag_horizon=cfg.bag_horizon,
                    rng=rng,
                    deterministic=False,
                    ou_rho_pressure=cfg.ou_rho_pressure,
                    ou_rho_flow=cfg.ou_rho_flow,
                    ou_rho_yield=cfg.ou_rho_yield,
                    ou_rho_mode=cfg.ou_rho_mode,
                )
                bag_buffer.extend(_shape_bag_batch(fresh_bags, b_seeds))
            if len(bag_buffer) > cfg.max_bag_buffer_bags:
                bag_buffer = bag_buffer[-cfg.max_bag_buffer_bags :]
            n_warm_single = max(1, cfg.warmup_rollout_batches // 2) if cfg.bag_rollout_ratio < 1.0 else 0
            for _ in range(n_warm_single):
                s_ctxs = _sample_contexts(max(8, int(round(cfg.rollout_batch_size * (1.0 - cfg.bag_rollout_ratio)))))
                rb = simulator.rollout_batch(
                    actor,
                    s_ctxs,
                    rng=rng,
                    deterministic=False,
                    seed_prefix_prob=cfg.seed_prefix_prob,
                    max_seed_prefix_steps=cfg.max_seed_prefix_steps,
                    ou_rho_pressure=cfg.ou_rho_pressure,
                    ou_rho_flow=cfg.ou_rho_flow,
                    ou_rho_yield=cfg.ou_rho_yield,
                    ou_rho_mode=cfg.ou_rho_mode,
                    return_features=True,
                )
                _shape_rollout_batch(rb, s_ctxs)
                model_buffer.extend(_attach_single_rollout_next_states(rb, s_ctxs))
            if len(model_buffer) > cfg.max_model_buffer_episodes:
                model_buffer = model_buffer[-cfg.max_model_buffer_episodes :]
        else:
            for _ in range(cfg.warmup_rollout_batches):
                w_ctxs = _sample_contexts(cfg.rollout_batch_size)
                rb = simulator.rollout_batch(
                    actor,
                    w_ctxs,
                    rng=rng,
                    deterministic=False,
                    seed_prefix_prob=cfg.seed_prefix_prob,
                    max_seed_prefix_steps=cfg.max_seed_prefix_steps,
                    ou_rho_pressure=cfg.ou_rho_pressure,
                    ou_rho_flow=cfg.ou_rho_flow,
                    ou_rho_yield=cfg.ou_rho_yield,
                    ou_rho_mode=cfg.ou_rho_mode,
                    compute_audit_features=False,
                )
                model_buffer.extend(_shape_rollout_batch(rb, w_ctxs))
            if len(model_buffer) > cfg.max_model_buffer_episodes:
                model_buffer = model_buffer[-cfg.max_model_buffer_episodes :]

        critic_params = list(critic.parameters())
        target_critic_params = list(target_critic.parameters())
        actor_params = list(actor.parameters())
        grad_steps = 0
        last_fresh_bags: list[BagRolloutEpisode] = []
        last_roll_batch: SimulatedRolloutBatch | None = None
        for it in range(1, cfg.total_iterations + 1):
            is_log_iter = bool(
                progress_callback is not None
                and (it == 1 or it == cfg.total_iterations or it % max(1, cfg.total_iterations // 10) == 0)
            )
            # 1. Collect fresh closed-loop single-member K=100 simulated episodes (single-shot and/or sequential bags).
            fresh_bags_iter: list[BagRolloutEpisode] = []
            roll_batch: SimulatedRolloutBatch | None = None
            if use_multi_shot_bags:
                should_roll_bags = (it == 1) or ((it - 1) % int(cfg.bag_rollout_every) == 0)
                if should_roll_bags:
                    b_seeds = _sample_bag_seeds(cfg.bag_rollout_batch_size)
                    fresh_bags_iter = _shape_bag_batch(
                        simulator.rollout_bag_batch(
                            actor,
                            b_seeds,
                            bag_horizon=cfg.bag_horizon,
                            rng=rng,
                            deterministic=False,
                            ou_rho_pressure=cfg.ou_rho_pressure,
                            ou_rho_flow=cfg.ou_rho_flow,
                            ou_rho_yield=cfg.ou_rho_yield,
                            ou_rho_mode=cfg.ou_rho_mode,
                        ),
                        b_seeds,
                    )
                    last_fresh_bags = fresh_bags_iter
                    bag_buffer.extend(fresh_bags_iter)
                    if len(bag_buffer) > cfg.max_bag_buffer_bags:
                        bag_buffer = bag_buffer[-cfg.max_bag_buffer_bags :]
                    if cfg.bag_rollout_ratio < 1.0:
                        s_ctxs = _sample_contexts(
                            max(8, int(round(cfg.rollout_batch_size * int(cfg.bag_rollout_every) * (1.0 - cfg.bag_rollout_ratio))))
                        )
                        roll_batch = simulator.rollout_batch(
                            actor,
                            s_ctxs,
                            rng=rng,
                            deterministic=False,
                            seed_prefix_prob=cfg.seed_prefix_prob,
                            max_seed_prefix_steps=cfg.max_seed_prefix_steps,
                            ou_rho_pressure=cfg.ou_rho_pressure,
                            ou_rho_flow=cfg.ou_rho_flow,
                            ou_rho_yield=cfg.ou_rho_yield,
                            ou_rho_mode=cfg.ou_rho_mode,
                            return_features=True,
                        )
                        last_roll_batch = roll_batch
                        _shape_rollout_batch(roll_batch, s_ctxs)
                        model_buffer.extend(_attach_single_rollout_next_states(roll_batch, s_ctxs))
                        if len(model_buffer) > cfg.max_model_buffer_episodes:
                            model_buffer = model_buffer[-cfg.max_model_buffer_episodes :]
            else:
                r_ctxs = _sample_contexts(cfg.rollout_batch_size)
                roll_batch = simulator.rollout_batch(
                    actor,
                    r_ctxs,
                    rng=rng,
                    deterministic=False,
                    seed_prefix_prob=cfg.seed_prefix_prob,
                    max_seed_prefix_steps=cfg.max_seed_prefix_steps,
                    ou_rho_pressure=cfg.ou_rho_pressure,
                    ou_rho_flow=cfg.ou_rho_flow,
                    ou_rho_yield=cfg.ou_rho_yield,
                    ou_rho_mode=cfg.ou_rho_mode,
                    compute_audit_features=is_log_iter,
                )
                model_buffer.extend(_shape_rollout_batch(roll_batch, r_ctxs))
                if len(model_buffer) > cfg.max_model_buffer_episodes:
                    model_buffer = model_buffer[-cfg.max_model_buffer_episodes :]

            c_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
            a_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)

            # Pre-draw & gently length-bucket single-shot mini-batches across the iteration's updates so
            # short shots aren't padded to 240 ticks (preserving exact marginal real/model distributions!).
            pre_batches: list[list[ReplayEpisode]] | None = None
            u_cnt = int(cfg.updates_per_iteration)
            if not (use_multi_shot_bags and bag_buffer) and u_cnt > 1:
                n_real = min(max(0, int(round(cfg.train_batch_size * cfg.real_data_ratio))), cfg.train_batch_size)
                n_model = cfg.train_batch_size - n_real
                real_pool = (
                    [real_buffer[int(i)] for i in _sample_real_batch_indices(n_real * u_cnt)]
                    if (n_real > 0 and real_buffer)
                    else []
                )
                model_pool = (
                    [model_buffer[int(i)] for i in rng.integers(0, len(model_buffer), size=n_model * u_cnt)]
                    if (n_model > 0 and model_buffer)
                    else []
                )
                if real_pool:
                    r_lens = np.asarray([ep.obs.shape[0] for ep in real_pool], dtype=np.float32) + rng.normal(
                        0.0, 12.0, size=len(real_pool)
                    )
                    real_pool = [real_pool[int(i)] for i in np.argsort(r_lens)]
                if model_pool:
                    m_lens = np.asarray([ep.obs.shape[0] for ep in model_pool], dtype=np.float32) + rng.normal(
                        0.0, 12.0, size=len(model_pool)
                    )
                    model_pool = [model_pool[int(i)] for i in np.argsort(m_lens)]
                chunk_order = rng.permutation(u_cnt)
                pre_batches = []
                for u_idx in chunk_order:
                    u_i = int(u_idx)
                    b_eps: list[ReplayEpisode] = []
                    if real_pool:
                        b_eps.extend(real_pool[u_i * n_real : (u_i + 1) * n_real])
                    if model_pool:
                        b_eps.extend(model_pool[u_i * n_model : (u_i + 1) * n_model])
                    pre_batches.append(b_eps)

            # 2. Run REDQ + TD(lambda) off-policy recurrent updates over mixed real/model (+ multi-shot bag) batches.
            actor.train()
            critic.train()
            for u_step in range(u_cnt):
                sampled_bags: list[BagRolloutEpisode] = []
                other_eps: list[ReplayEpisode] = []
                batch_eps: list[ReplayEpisode] = []

                if pre_batches is not None:
                    batch_eps = pre_batches[u_step]
                elif use_multi_shot_bags and bag_buffer:
                    m_hor = int(cfg.bag_horizon)
                    n_real = min(max(0, int(round(cfg.train_batch_size * cfg.real_data_ratio))), cfg.train_batch_size)
                    n_model_budget = max(0, cfg.train_batch_size - n_real)
                    n_bags_draw = max(1, int(round(n_model_budget * float(cfg.bag_rollout_ratio))) // m_hor)
                    max_bags_fit = max(1, cfg.train_batch_size // m_hor)
                    n_bags_draw = min(n_bags_draw, max_bags_fit)
                    n_bag_eps = n_bags_draw * m_hor
                    rem = max(0, cfg.train_batch_size - n_bag_eps)
                    n_real = min(n_real, rem)
                    n_single = max(0, rem - n_real)

                    b_idxs = rng.integers(0, len(bag_buffer), size=n_bags_draw)
                    sampled_bags = [bag_buffer[int(i)] for i in b_idxs]
                    for bg in sampled_bags:
                        batch_eps.extend(bg.shots)
                    if n_real > 0 and real_buffer:
                        r_idxs = _sample_real_batch_indices(n_real)
                        other_eps.extend(_ensure_real_next_state(int(i)) for i in r_idxs)
                    if n_single > 0 and model_buffer:
                        m_idxs = rng.integers(0, len(model_buffer), size=n_single)
                        other_eps.extend(model_buffer[int(i)] for i in m_idxs)
                    batch_eps.extend(other_eps)
                else:
                    n_real = int(round(cfg.train_batch_size * cfg.real_data_ratio))
                    n_real = min(max(0, n_real), cfg.train_batch_size)
                    n_model = cfg.train_batch_size - n_real
                    if n_real > 0 and real_buffer:
                        r_idxs = _sample_real_batch_indices(n_real)
                        batch_eps.extend(real_buffer[int(i)] for i in r_idxs)
                    if n_model > 0 and model_buffer:
                        m_idxs = rng.integers(0, len(model_buffer), size=n_model)
                        batch_eps.extend(model_buffer[int(i)] for i in m_idxs)
                if not batch_eps:
                    continue

                obs_b, act_b, rew_b, done_b, mask_b, hf_b, hlc_b, hm_b = _collate_replay_episodes(batch_eps, device)
                denom = mask_b.sum().clamp_min(1.0)
                alpha_val = torch.exp(log_alpha).detach()

                # Single actor sequence forward pass per update: detached for REDQ TD targets, kept live for actor loss.
                pi_act, pi_lp, _ = actor.sample_sequence(obs_b, hf_b, hlc_b, hm_b)
                pi_act_eff = _project_dual_mode_actions(obs_b, pi_act, live_dim) if cfg.dual_limit else pi_act

                # Compute REDQ in-target min across M=2 random target critics + TD(lambda) targets.
                with torch.no_grad():
                    sub_idx = torch.randperm(cfg.critic_ensemble_size, device=device)[: cfg.redq_subset_size]
                    q_sub_all, _ = target_critic.forward_sequence(
                        obs_b, pi_act_eff.detach(), hf_b, hlc_b, hm_b, head_indices=sub_idx
                    )  # (M, B, T)
                    q_sub_min = q_sub_all.min(dim=0).values  # (B, T)
                    v_all = q_sub_min - alpha_val * (pi_lp.detach() + ent_shift)  # (B, T)
                    v_next = torch.zeros_like(v_all)
                    v_next[:, :-1] = v_all[:, 1:]

                    if sampled_bags:
                        m_hor = int(cfg.bag_horizon)
                        n_bags_draw = len(sampled_bags)
                        n_bag_eps = n_bags_draw * m_hor
                        # Single batched 1-tick stationary next-state value eval for post-bag + real/single episodes!
                        obs0_all = [bg.final_next_obs0 for bg in sampled_bags] + [
                            ep.next_shot_obs0 for ep in other_eps if ep.next_shot_obs0 is not None
                        ]
                        hf0_all = [bg.final_next_hf for bg in sampled_bags] + [
                            ep.next_shot_hf for ep in other_eps if ep.next_shot_obs0 is not None
                        ]
                        hlc0_all = [bg.final_next_hlc for bg in sampled_bags] + [
                            ep.next_shot_hlc for ep in other_eps if ep.next_shot_obs0 is not None
                        ]
                        hm0_all = [bg.final_next_hm for bg in sampled_bags] + [
                            ep.next_shot_hm for ep in other_eps if ep.next_shot_obs0 is not None
                        ]
                        v_boot_all = _eval_single_tick_target_v(obs0_all, hf0_all, hlc0_all, hm0_all, sub_idx, alpha_val)
                        v_post_bag = v_boot_all[:n_bags_draw]
                        v_other_next = v_boot_all[n_bags_draw:]

                        td_targets = torch.zeros_like(rew_b)
                        g_bag_next = v_post_bag
                        for m_step in range(m_hor - 1, -1, -1):
                            idx_m = [b_i * m_hor + m_step for b_i in range(n_bags_draw)]
                            if m_step == m_hor - 1:
                                next_v_m = v_post_bag
                            else:
                                idx_next = [b_i * m_hor + (m_step + 1) for b_i in range(n_bags_draw)]
                                v0_next = v_all[idx_next, 0]
                                next_v_m = (1.0 - float(cfg.bag_td_lambda)) * v0_next + float(cfg.bag_td_lambda) * g_bag_next
                            term_boot_m = (float(cfg.bag_gamma) * next_v_m).unsqueeze(1).expand_as(rew_b[idx_m])
                            td_m = compute_redq_td_lambda_targets(
                                rew_b[idx_m] * float(cfg.reward_scale),
                                done_b[idx_m],
                                v_next[idx_m],
                                gamma=cfg.gamma,
                                td_lambda=cfg.td_lambda,
                                terminal_bootstrap=term_boot_m,
                            )
                            td_targets[idx_m] = td_m
                            g_bag_next = td_m[:, 0] - alpha_val * (pi_lp.detach()[idx_m, 0] + ent_shift)

                        if other_eps:
                            term_boot_o = (float(cfg.bag_gamma) * v_other_next).unsqueeze(1).expand_as(rew_b[n_bag_eps:])
                            td_targets[n_bag_eps:] = compute_redq_td_lambda_targets(
                                rew_b[n_bag_eps:] * float(cfg.reward_scale),
                                done_b[n_bag_eps:],
                                v_next[n_bag_eps:],
                                gamma=cfg.gamma,
                                td_lambda=cfg.td_lambda,
                                terminal_bootstrap=term_boot_o,
                            )
                    else:
                        td_targets = compute_redq_td_lambda_targets(
                            rew_b * float(cfg.reward_scale),
                            done_b,
                            v_next,
                            gamma=cfg.gamma,
                            td_lambda=cfg.td_lambda,
                        )

                # Critic update across all E_Q=10 heads (independent critic history encoder).
                critic_opt.zero_grad(set_to_none=True)
                critic_full_obs = critic.full_obs_sequence(obs_b, hf_b, hlc_b, hm_b)
                q_pred_all, z_critic = critic.forward_sequence(critic_full_obs, act_b)  # (E_Q, B, T)
                td_exp = td_targets.unsqueeze(0).expand_as(q_pred_all)
                m_exp = mask_b.unsqueeze(0).expand_as(q_pred_all)
                critic_loss = (F.mse_loss(q_pred_all, td_exp, reduction="none") * m_exp).sum() / (
                    denom * float(cfg.critic_ensemble_size)
                )
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(critic_params, cfg.grad_clip_norm)
                critic_opt.step()

                # Actor update: maximize mean Q across ALL E_Q=10 critics - alpha * log_pi (critic encoders detached).
                actor_opt.zero_grad(set_to_none=True)
                for p in critic_params:
                    p.requires_grad_(False)
                bean_ctx_b = critic_full_obs[..., live_dim:].detach() if cfg.skip_bean_context else None
                q_pi_mean = critic.q_from_latent(z_critic.detach(), pi_act_eff, bean_ctx_b).mean(dim=0)  # (B, T)
                actor_loss = ((alpha_val * pi_lp - q_pi_mean) * mask_b).sum() / denom
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, cfg.grad_clip_norm)
                actor_opt.step()
                actor_sched.step()
                for p in critic_params:
                    p.requires_grad_(True)

                # Auto-tuned SAC entropy coefficient alpha update.
                alpha_opt.zero_grad(set_to_none=True)
                alpha_loss = -(log_alpha * ((pi_lp.detach() + target_entropy) * mask_b)).sum() / denom
                alpha_loss.backward()
                alpha_opt.step()
                with torch.no_grad():
                    log_alpha.clamp_(math.log(cfg.min_alpha), math.log(cfg.max_alpha))

                # Soft Polyak target critic update (single fused foreach kernel launch).
                with torch.no_grad():
                    torch._foreach_lerp_(target_critic_params, critic_params, cfg.tau)

                c_loss_gpu = c_loss_gpu + critic_loss.detach()
                a_loss_gpu = a_loss_gpu + actor_loss.detach()
                grad_steps += 1

            c_loss_acc = float(c_loss_gpu.item())
            a_loss_acc = float(a_loss_gpu.item())
            if not math.isfinite(c_loss_acc):
                raise RuntimeError("non-finite REDQ critic loss encountered")
            if not math.isfinite(a_loss_acc):
                raise RuntimeError("non-finite REDQ actor loss encountered")

            if is_log_iter:
                disp_bags = fresh_bags_iter or last_fresh_bags
                disp_roll = roll_batch if roll_batch is not None else last_roll_batch
                if disp_bags:
                    s1_mean = float(np.mean([bg.shot_rewards[0] for bg in disp_bags]))
                    s2_mean = float(np.mean([bg.shot_rewards[min(1, len(bg.shot_rewards) - 1)] for bg in disp_bags]))
                    late_mean = float(np.mean([np.mean(bg.shot_rewards[len(bg.shot_rewards) // 2 :]) for bg in disp_bags]))
                    bag_str = f" bag_s1={s1_mean:+.3f} s2={s2_mean:+.3f} late={late_mean:+.3f} (lift={late_mean - s1_mean:+.3f})"
                else:
                    bag_str = ""
                if disp_roll is not None:
                    sim_str = (
                        f"sim_h3={float(np.mean(disp_roll.h3_rewards)):+.3f} "
                        f"t={float(np.mean(disp_roll.shot_times_s)):.1f}s "
                        f"P={float(np.mean(disp_roll.mean_pressures_bar)):.2f}b "
                        f"W={float(np.mean(disp_roll.final_yields_g)):.1f}g"
                    )
                else:
                    sim_str = ""
                progress_callback(
                    f"[iter {it:3d}/{cfg.total_iterations}] steps={grad_steps:4d} "
                    f"{sim_str}{bag_str} "
                    f"c_loss={c_loss_acc / cfg.updates_per_iteration:.4f} "
                    f"a_loss={a_loss_acc / cfg.updates_per_iteration:+.4f} "
                    f"alpha={float(torch.exp(log_alpha).item()):.3f}"
                )

            if cfg.eval_every_iterations > 0 and it < cfg.total_iterations and (it % cfg.eval_every_iterations == 0):
                snap = self._evaluate_actor(
                    actor=actor,
                    simulator=simulator,
                    eval_sub=eval_sub,
                    human_audit=human_audit,
                    world_model_ensemble_size=world_model.ensemble_size,
                    device=device,
                    eval_seed=cfg.seed + 777,
                )
                self.eval_history.append((it, grad_steps, snap))
                if progress_callback is not None:
                    aa = snap.actor_audit
                    progress_callback(
                        f"  [EVAL iter={it:3d} steps={grad_steps:5d}] "
                        f"H3={snap.mean_h3_reward_actor:+.4f} (gain={snap.mean_h3_reward_gain:+.4f}, win={100*snap.actor_win_rate_vs_human:.1f}%) | "
                        f"cold={snap.cold_h3_reward_gain:+.4f}/{100*snap.cold_win_rate_vs_human:.1f}% "
                        f"warm={snap.warm_h3_reward_gain:+.4f}/{100*snap.warm_win_rate_vs_human:.1f}% | "
                        f"pers_step={snap.history_personalization_action_l1:.4f} pers_roll={snap.rollout_personalization_action_l1:.4f} | "
                        f"t={aa.shot_time_s.mean:.1f}s pkP={aa.peak_pressure_bar.mean:.2f}b "
                        f"slew={aa.mean_slew_bar_s.mean:.2f} maxZ={aa.max_abs_z_feat.mean:.2f} viol={aa.safety_violations}"
                    )

        # 3. Deterministic offline evaluation on unseen users from t_0 = 0 + Anti-Hack Audit!
        metrics = self._evaluate_actor(
            actor=actor,
            simulator=simulator,
            eval_sub=eval_sub,
            human_audit=human_audit,
            world_model_ensemble_size=world_model.ensemble_size,
            device=device,
            eval_seed=cfg.seed + 777,
        )
        self.eval_history.append((cfg.total_iterations, grad_steps, metrics))
        artifact = actor.to_artifact(
            h3_emb_dim=hist_emb_dim,
            safety_config=cfg.safety,
            world_model_ensemble_size=world_model.ensemble_size,
            training_steps=grad_steps,
            history_encoder_type=HISTORY_ENCODER_SEQUENCE_A3 if cfg.use_sequence_history_encoder else HISTORY_ENCODER_H3_V2,
        )
        return artifact, metrics

    def _evaluate_actor(
        self,
        *,
        actor: RecurrentTanhGaussianActor,
        simulator: NeubayClosedLoopSimulator,
        eval_sub: Sequence[PolicyShotContext],
        human_audit: AntiHackAuditMetrics,
        world_model_ensemble_size: int,
        device: torch.device,
        eval_seed: int,
    ) -> NeubayPolicyEvalMetrics:
        eval_roll = simulator.rollout_batch(
            actor,
            eval_sub,
            rng=np.random.default_rng(eval_seed),
            deterministic=True,
            seed_prefix_prob=0.0,
            max_seed_prefix_steps=0,
        )
        human_rewards = np.asarray([c.human_h3_reward for c in eval_sub], dtype=np.float64)
        actor_rewards = eval_roll.h3_rewards.astype(np.float64)
        cvar_k = max(1, int(math.ceil(0.10 * len(actor_rewards))))
        actor_cvar10 = float(np.mean(np.sort(actor_rewards)[:cvar_k]))

        hist_counts = np.asarray([c.bean_context.history_pair_count for c in eval_sub], dtype=np.int64)
        cold_mask = hist_counts == 0
        warm_mask = hist_counts > 0
        cold_n = int(np.sum(cold_mask))
        warm_n = int(np.sum(warm_mask))
        cold_gain = float(np.mean(actor_rewards[cold_mask] - human_rewards[cold_mask])) if cold_n > 0 else 0.0
        cold_win = float(np.mean(actor_rewards[cold_mask] > human_rewards[cold_mask])) if cold_n > 0 else 0.0
        warm_gain = float(np.mean(actor_rewards[warm_mask] - human_rewards[warm_mask])) if warm_n > 0 else 0.0
        warm_win = float(np.mean(actor_rewards[warm_mask] > human_rewards[warm_mask])) if warm_n > 0 else 0.0

        actor_audit = AntiHackAuditMetrics(
            shot_time_s=DistributionSummary.from_values(eval_roll.shot_times_s),
            peak_pressure_bar=DistributionSummary.from_values(eval_roll.peak_pressures_bar),
            mean_pressure_bar=DistributionSummary.from_values(eval_roll.mean_pressures_bar),
            final_yield_g=DistributionSummary.from_values(eval_roll.final_yields_g),
            brew_ratio=DistributionSummary.from_values(eval_roll.brew_ratios),
            mean_slew_bar_s=DistributionSummary.from_values(eval_roll.mean_slews_bar_s),
            max_abs_z_feat=DistributionSummary.from_values(eval_roll.max_abs_z_feats),
            safety_violations=eval_roll.safety_violations,
        )

        # History-personalization checks: single-step + full closed-loop trajectory L1 when H_bean flips sign!
        pers_l1 = self._measure_history_personalization(
            actor,
            eval_sub[: min(32, len(eval_sub))],
            device,
            reward_artifact=simulator.reward_artifact,
            seq_scorer=simulator.sequence_reward_scorer if simulator.use_sequence_history_encoder else None,
        )
        roll_pers_l1 = self._measure_rollout_personalization(actor, simulator, eval_sub, eval_seed + 222)

        return NeubayPolicyEvalMetrics(
            eval_episodes=len(eval_sub),
            unseen_user_count=len({c.user_id for c in eval_sub}),
            world_model_ensemble_size=world_model_ensemble_size,
            mean_h3_reward_human=float(np.mean(human_rewards)),
            mean_h3_reward_actor=float(np.mean(actor_rewards)),
            mean_h3_reward_gain=float(np.mean(actor_rewards - human_rewards)),
            actor_win_rate_vs_human=float(np.mean(actor_rewards > human_rewards)),
            actor_cvar10_reward=actor_cvar10,
            history_personalization_action_l1=pers_l1,
            rollout_personalization_action_l1=roll_pers_l1,
            cold_eval_episodes=cold_n,
            cold_h3_reward_gain=cold_gain,
            cold_win_rate_vs_human=cold_win,
            warm_eval_episodes=warm_n,
            warm_h3_reward_gain=warm_gain,
            warm_win_rate_vs_human=warm_win,
            human_audit=human_audit,
            actor_audit=actor_audit,
        )

    @torch.no_grad()
    def _measure_rollout_personalization(
        self,
        actor: RecurrentTanhGaussianActor,
        simulator: NeubayClosedLoopSimulator,
        contexts: Sequence[PolicyShotContext],
        seed: int,
    ) -> float:
        """Compare full closed-loop Actor action trajectories under +H_bean vs flipped -H_bean on identical world models."""
        warm_ctxs = [c for c in contexts if c.bean_context.history_pair_count > 0][:32]
        if not warm_ctxs:
            return 0.0
        flipped_ctxs: list[PolicyShotContext] = []
        for c in warm_ctxs:
            mode = c.bean_context.history_encoding_mode
            if simulator.use_sequence_history_encoder and simulator.sequence_reward_scorer is not None and c.seq_history_cache is not None:
                inv_sh = invert_precomputed_sequence_history(c.seq_history_cache)
                dose_g = float(c.episode.dose_in_g or 18.0)
                b_neg, hf, hlc, hm = simulator.sequence_reward_scorer.build_actor_history_inputs(
                    inv_sh,
                    dose_in_g=dose_g,
                    target_yield_hint_g=c.target_yield_hint_g,
                    roast_level_code=c.roast_level_code,
                    style_prior=c.style_prior,
                    history_encoding_mode=mode,
                )
                flipped_ctxs.append(
                    PolicyShotContext(
                        episode_id=c.episode_id,
                        user_id=c.user_id,
                        episode=c.episode,
                        history=c.history,
                        roast_level_code=c.roast_level_code,
                        target_yield_hint_g=c.target_yield_hint_g,
                        bean_context=b_neg,
                        human_h3_reward=c.human_h3_reward,
                        style_prior=c.style_prior,
                        hist_pair_feats=hf,
                        hist_pair_log_conf=hlc,
                        hist_pair_mask=hm,
                        seq_history_cache=c.seq_history_cache,
                        real_dense_rewards=c.real_dense_rewards,
                        seq_obs=c.seq_obs,
                    )
                )
            elif mode == HISTORY_ENCODING_LEGACY:
                vec_neg = c.bean_context.as_array().copy()
                emb_d = c.bean_context.emb_dim
                meta_d = c.bean_context.meta_dim
                vec_neg[meta_d + emb_d :] = -vec_neg[meta_d + emb_d :]
                flipped_ctxs.append(
                    PolicyShotContext(
                        episode_id=c.episode_id,
                        user_id=c.user_id,
                        episode=c.episode,
                        history=c.history,
                        roast_level_code=c.roast_level_code,
                        target_yield_hint_g=c.target_yield_hint_g,
                        bean_context=BeanTasteContext(
                            vector=tuple(float(v) for v in vec_neg),
                            emb_dim=emb_d,
                            history_pair_count=c.bean_context.history_pair_count,
                            has_style_prior=c.bean_context.has_style_prior,
                        ),
                        human_h3_reward=c.human_h3_reward,
                        style_prior=c.style_prior,
                        seq_history_cache=c.seq_history_cache,
                        real_dense_rewards=c.real_dense_rewards,
                        seq_obs=c.seq_obs,
                    )
                )
            else:
                inv_h = invert_preference_history(c.history)
                dose_g = float(c.episode.dose_in_g or 18.0)
                b_neg = build_bean_taste_context(
                    simulator.reward_artifact,
                    inv_h,
                    dose_in_g=dose_g,
                    target_yield_hint_g=c.target_yield_hint_g,
                    roast_level_code=c.roast_level_code,
                    style_prior=c.style_prior,
                    history_encoding_mode=mode,
                )
                hf = hlc = hm = None
                if uses_history_set_encoder(mode):
                    hf, hlc, hm = extract_history_pair_tensors(
                        simulator.reward_artifact,
                        inv_h,
                        history_encoding_mode=mode,
                    )
                flipped_ctxs.append(
                    PolicyShotContext(
                        episode_id=c.episode_id,
                        user_id=c.user_id,
                        episode=c.episode,
                        history=c.history,
                        roast_level_code=c.roast_level_code,
                        target_yield_hint_g=c.target_yield_hint_g,
                        bean_context=b_neg,
                        human_h3_reward=c.human_h3_reward,
                        style_prior=c.style_prior,
                        hist_pair_feats=hf,
                        hist_pair_log_conf=hlc,
                        hist_pair_mask=hm,
                        seq_history_cache=c.seq_history_cache,
                        real_dense_rewards=c.real_dense_rewards,
                        seq_obs=c.seq_obs,
                    )
                )
        r_pos = simulator.rollout_batch(
            actor,
            warm_ctxs,
            rng=np.random.default_rng(seed),
            deterministic=True,
            seed_prefix_prob=0.0,
            max_seed_prefix_steps=0,
        )
        r_neg = simulator.rollout_batch(
            actor,
            flipped_ctxs,
            rng=np.random.default_rng(seed),
            deterministic=True,
            seed_prefix_prob=0.0,
            max_seed_prefix_steps=0,
        )
        diffs: list[float] = []
        for ep_p, ep_n in zip(r_pos.episodes, r_neg.episodes):
            t_min = min(ep_p.act.shape[0], ep_n.act.shape[0])
            if t_min > 0:
                diffs.append(float(np.mean(np.abs(ep_p.act[:t_min] - ep_n.act[:t_min]))))
        return float(np.mean(diffs)) if diffs else 0.0

    @torch.no_grad()
    def _measure_history_personalization(
        self,
        actor: RecurrentTanhGaussianActor,
        contexts: Sequence[PolicyShotContext],
        device: torch.device,
        *,
        reward_artifact: PreferenceRewardArtifact | None = None,
        seq_scorer: GpuSequenceRewardEnsembleScorer | None = None,
    ) -> float:
        """Compare Actor action curves on identical starting telemetry under opposite H_bean taste directions."""
        if not contexts:
            return 0.0
        actor.eval()
        diffs: list[float] = []
        for c in contexts:
            if c.bean_context.history_pair_count == 0:
                continue
            mode = c.bean_context.history_encoding_mode
            vec_pos = c.bean_context.as_array().copy()
            if seq_scorer is not None and c.seq_history_cache is not None:
                inv_sh = invert_precomputed_sequence_history(c.seq_history_cache)
                dose_g = float(c.episode.dose_in_g or 18.0)
                b_neg_obj, pf_n, plc_n, pm_n = seq_scorer.build_actor_history_inputs(
                    inv_sh,
                    dose_in_g=dose_g,
                    target_yield_hint_g=c.target_yield_hint_g,
                    roast_level_code=c.roast_level_code,
                    style_prior=c.style_prior,
                    history_encoding_mode=mode,
                )
                vec_neg = b_neg_obj.as_array()
                if actor.history_encoder is not None:
                    pf_p, plc_p, pm_p = c.hist_pair_feats, c.hist_pair_log_conf, c.hist_pair_mask
                    assert pf_p is not None and plc_p is not None and pm_p is not None
                    assert pf_n is not None and plc_n is not None and pm_n is not None
                    se_p = actor.history_encoder(
                        torch.from_numpy(pf_p[None, ...]).to(device),
                        torch.from_numpy(plc_p[None, ...]).to(device),
                        torch.from_numpy(pm_p[None, ...]).to(device),
                    ).squeeze(0).cpu().numpy()
                    se_n = actor.history_encoder(
                        torch.from_numpy(pf_n[None, ...]).to(device),
                        torch.from_numpy(plc_n[None, ...]).to(device),
                        torch.from_numpy(pm_n[None, ...]).to(device),
                    ).squeeze(0).cpu().numpy()
                    vec_pos = np.concatenate([vec_pos, se_p], axis=0)
                    vec_neg = np.concatenate([vec_neg, se_n], axis=0)
            elif mode == HISTORY_ENCODING_LEGACY:
                vec_neg = vec_pos.copy()
                emb_d = c.bean_context.emb_dim
                meta_d = c.bean_context.meta_dim
                vec_neg[meta_d + emb_d :] = -vec_neg[meta_d + emb_d :]
            else:
                assert reward_artifact is not None
                inv_h = invert_preference_history(c.history)
                dose_g = float(c.episode.dose_in_g or 18.0)
                vec_neg = build_bean_taste_context(
                    reward_artifact,
                    inv_h,
                    dose_in_g=dose_g,
                    target_yield_hint_g=c.target_yield_hint_g,
                    roast_level_code=c.roast_level_code,
                    style_prior=c.style_prior,
                    history_encoding_mode=mode,
                ).as_array()
                if actor.history_encoder is not None:
                    pf_p, plc_p, pm_p = (
                        (c.hist_pair_feats, c.hist_pair_log_conf, c.hist_pair_mask)
                        if (c.hist_pair_feats is not None and c.hist_pair_log_conf is not None and c.hist_pair_mask is not None)
                        else extract_history_pair_tensors(reward_artifact, c.history, history_encoding_mode=mode)
                    )
                    pf_n, plc_n, pm_n = extract_history_pair_tensors(reward_artifact, inv_h, history_encoding_mode=mode)
                    se_p = actor.history_encoder(
                        torch.from_numpy(pf_p[None, ...]).to(device),
                        torch.from_numpy(plc_p[None, ...]).to(device),
                        torch.from_numpy(pm_p[None, ...]).to(device),
                    ).squeeze(0).cpu().numpy()
                    se_n = actor.history_encoder(
                        torch.from_numpy(pf_n[None, ...]).to(device),
                        torch.from_numpy(plc_n[None, ...]).to(device),
                        torch.from_numpy(pm_n[None, ...]).to(device),
                    ).squeeze(0).cpu().numpy()
                    vec_pos = np.concatenate([vec_pos, se_p], axis=0)
                    vec_neg = np.concatenate([vec_neg, se_n], axis=0)

            live_list = [0.6, 0.35, 0.45, 0.35, 0.5, 0.3, 0.25, 0.65, 0.72, 0.45]
            if actor.dual_limit:
                live_list.append(0.50)  # 3.0 ml/s prev flow cap
                live_list.append(0.0)   # prev pump mode (pressure)
            live = np.asarray(live_list, dtype=np.float32)
            obs_pos = torch.from_numpy(np.concatenate([live, vec_pos])[None, :]).to(device)
            obs_neg = torch.from_numpy(np.concatenate([live, vec_neg])[None, :]).to(device)
            a_pos, _ = actor.act_step(obs_pos, None, deterministic=True)
            a_neg, _ = actor.act_step(obs_neg, None, deterministic=True)
            diffs.append(float(torch.abs(a_pos - a_neg).mean().item()))
        return float(np.mean(diffs)) if diffs else 0.0
