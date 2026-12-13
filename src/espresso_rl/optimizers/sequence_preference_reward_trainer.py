"""PyTorch trainer for the Extraction-Physics Per-Step Sequence RbRL Preference Reward Ensemble (`A3`).

Lives in the optimizers layer (depends on domain only; never imports adapters).
Trains strictly-disjoint unseen-user k-fold models on matched 2 Hz hydraulic trajectories with:
  - Parallel 2-layer Per-Step MLP (`10 -> H -> H -> 1`) with 100% live gradients on queries & history
  - Length-invariant mass-weighted extraction integral + bounded terminal cup-balance MLP
  - Zero-mean centering regularizer (`1e-3 * mean(r_step)^2`) + mild temporal smoothness regularizer
  - Causal bandwidth-smoothing augmentation (50% of shots) for sim-to-real invariance
  - Training-only permeability grind-nuisance head dropped cleanly at export
  - Exports the CV+ `K_R`-member ensemble (`SequencePreferenceRewardEnsembleArtifact`) for conservative
    LCB (`mean - beta * std`) dense per-step RL credit assignment.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from espresso_rl.domain.hydraulic_world_model import HydraulicTrainingEpisode
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODING_DEEPSETS,
    HISTORY_ENCODING_DEEPSETS_H3_ONLY,
    HISTORY_ENCODING_LEGACY,
    HISTORY_PHYS_SUMMARY_DIM,
    BeanTasteContext,
    BrewStylePrior,
    build_bean_taste_context_from_embeddings,
    extract_history_pair_tensors_from_embeddings,
    uses_history_set_encoder,
)
from espresso_rl.domain.preference_reward import (
    BeanPreferencePair,
    PreferenceRewardEvalMetrics,
    RatedPreferenceShot,
)
from espresso_rl.domain.sequence_preference_reward import (
    SEQ_REWARD_ENCODER_MLP,
    SEQ_REWARD_ENCODER_TCN,
    SEQ_REWARD_FORMAT,
    SEQ_REWARD_IN_DIM,
    SEQ_REWARD_MAX_LEN,
    SEQ_REWARD_NUIS_DIM,
    SEQ_REWARD_STEP_BOUND,
    SEQ_REWARD_SUPPORTED_ENCODERS,
    SEQ_REWARD_TCN_DILATION2,
    SEQ_REWARD_TCN_KERNEL_SIZE,
    SEQ_REWARD_TERM_BOUND,
    SEQ_REWARD_TERM_DIM,
    SEQ_REWARD_V2_FORMAT,
    SEQ_REWARD_V2_IN_DIM,
    SEQ_REWARD_V2_TERM_DIM,
    SequencePreferenceHistory,
    SequencePreferenceRewardArtifact,
    SequencePreferenceRewardEnsembleArtifact,
    SequenceShotObservation,
    build_sequence_reward_trajectory_from_episode,
    extract_shot_physical_summary_8d_from_sequence,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import resolve_torch_device


@dataclass(frozen=True)
class SequencePreferenceRewardConfig:
    """Hyperparameters for the Sequence RbRL Preference Reward Ensemble (`mlp` v1 or `tcn` v2)."""

    encoder_type: str = SEQ_REWARD_ENCODER_MLP
    step_hidden_dim: int = 32
    emb_dim: int = 32
    phi_hidden_dim: int = 64
    dropout: float = 0.15
    max_history_pairs: int = 10
    epochs: int = 35
    batch_size: int = 256
    learning_rate: float = 3e-3
    weight_decay: float = 3e-2
    cv_folds: int = 5
    user_cap_pairs: float = 25.0
    smooth_reg_weight: float = 0.01
    step_zero_mean_weight: float = 1e-3
    default_lcb_beta: float = 0.75
    use_smoothing_aug: bool = True
    pump_flow_gain_aug_range: float = 0.15
    use_nuisance_head: bool = True
    use_hist_grind_weight: bool = True
    device: str = "auto"
    seed: int = 17

    def __post_init__(self) -> None:
        if self.encoder_type not in SEQ_REWARD_SUPPORTED_ENCODERS:
            raise ValueError(f"encoder_type must be in {SEQ_REWARD_SUPPORTED_ENCODERS}, got {self.encoder_type!r}")
        if not (4 <= self.step_hidden_dim <= 256):
            raise ValueError("step_hidden_dim must be in [4, 256]")
        if not (4 <= self.emb_dim <= 128):
            raise ValueError("emb_dim must be in [4, 128]")
        if not (4 <= self.phi_hidden_dim <= 256):
            raise ValueError("phi_hidden_dim must be in [4, 256]")
        if not (0.0 <= self.dropout < 0.8):
            raise ValueError("dropout must be in [0.0, 0.8)")
        if not (1 <= self.max_history_pairs <= 100):
            raise ValueError("max_history_pairs must be in [1, 100]")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be >= 1")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ValueError("invalid learning_rate or weight_decay")
        if self.cv_folds < 2 or self.cv_folds > 10:
            raise ValueError("cv_folds must be in [2, 10]")
        if self.user_cap_pairs <= 0.0:
            raise ValueError("user_cap_pairs must be > 0")
        if not (0.0 <= self.default_lcb_beta <= 5.0):
            raise ValueError("default_lcb_beta must be in [0.0, 5.0]")
        if not (0.0 <= self.pump_flow_gain_aug_range <= 0.5):
            raise ValueError("pump_flow_gain_aug_range must be in [0.0, 0.5]")

    @property
    def feature_version(self) -> int:
        return 2 if self.encoder_type == SEQ_REWARD_ENCODER_TCN else 1


class PurePerStepRbRLMLP(nn.Module):
    """Exact PyTorch counterpart to `SequencePreferenceRewardArtifact` (`v1 MLP-10D` or `v2 Causal-TCN-13D`)."""

    def __init__(
        self,
        *,
        step_hidden_dim: int = 32,
        emb_dim: int = 32,
        phi_hidden_dim: int = 64,
        dropout: float = 0.15,
        max_history_pairs: int = 10,
        encoder_type: str = SEQ_REWARD_ENCODER_MLP,
    ) -> None:
        super().__init__()
        if encoder_type not in SEQ_REWARD_SUPPORTED_ENCODERS:
            raise ValueError(f"unsupported encoder_type: {encoder_type!r}")
        self.encoder_type = str(encoder_type)
        self.is_tcn = self.encoder_type == SEQ_REWARD_ENCODER_TCN
        self.in_dim = SEQ_REWARD_V2_IN_DIM if self.is_tcn else SEQ_REWARD_IN_DIM
        self.term_dim = SEQ_REWARD_V2_TERM_DIM if self.is_tcn else SEQ_REWARD_TERM_DIM
        self.tcn_kernel_size = SEQ_REWARD_TCN_KERNEL_SIZE if self.is_tcn else 1
        self.tcn_dilation2 = SEQ_REWARD_TCN_DILATION2 if self.is_tcn else 1
        self.step_hidden_dim = int(step_hidden_dim)
        self.emb_dim = int(emb_dim)
        self.phi_hidden_dim = int(phi_hidden_dim)
        self.max_history_pairs = int(max_history_pairs)
        self.drop = nn.Dropout(dropout)

        h = self.step_hidden_dim
        e = self.emb_dim
        p_h = self.phi_hidden_dim
        sum_dim = 2 * h + self.term_dim

        if self.is_tcn:
            self.step_skip: nn.Linear | None = nn.Linear(self.in_dim, h)
            self.step_fc1 = nn.Linear(self.tcn_kernel_size * self.in_dim, h)
            self.step_ln1 = nn.LayerNorm(h)
            self.step_fc2 = nn.Linear(self.tcn_kernel_size * h, h)
            self.step_ln2 = nn.LayerNorm(h)
        else:
            self.step_skip = None
            self.step_fc1 = nn.Linear(self.in_dim, h)
            self.step_ln1 = nn.LayerNorm(h)
            self.step_fc2 = nn.Linear(h, h)
            self.step_ln2 = nn.LayerNorm(h)
        self.step_rew = nn.Linear(h, 1)

        self.term_fc1 = nn.Linear(sum_dim, h)
        self.term_ln = nn.LayerNorm(h)
        self.term_fc2 = nn.Linear(h, 1)

        self.base_fc = nn.Linear(sum_dim, e)
        self.base_ln = nn.LayerNorm(e)
        self.phi_fc1 = nn.Linear(2 * e, p_h)
        self.phi_ln = nn.LayerNorm(p_h)
        self.phi_fc2 = nn.Linear(p_h, e)

        self.log_ls = nn.Parameter(torch.tensor(0.0))
        self.raw_kw = nn.Parameter(torch.tensor(0.0))
        self.raw_ps = nn.Parameter(torch.tensor(0.0))
        self.raw_decay = nn.Parameter(torch.tensor(0.0))
        self.raw_hist_grind_w = nn.Parameter(torch.tensor(0.0))

        # Training-only permeability nuisance head (dropped at export).
        self.r_grind_w1 = nn.Linear(SEQ_REWARD_NUIS_DIM, 16)
        self.r_grind_w2 = nn.Linear(16, 1)
        self.w_du = nn.Parameter(torch.tensor(0.0))
        self.w_ddose = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.r_grind_w2.weight)
        nn.init.zeros_(self.r_grind_w2.bias)

    def encode_trajectories(
        self,
        seq: torch.Tensor,      # (B, T, in_dim)
        mass: torch.Tensor,     # (B, T)
        lengths: torch.Tensor,  # (B,)
        term: torch.Tensor,     # (B, term_dim)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode padded 2 Hz batch -> `(r_curve [B], r_term [B], base_emb [B, E], r_step [B, T])`."""
        _b, t_len, _ = seq.shape
        if self.is_tcn:
            assert self.step_skip is not None
            k_sz = self.tcn_kernel_size
            dil2 = self.tcn_dilation2
            pad1 = seq[:, :1, :].expand(-1, k_sz - 1, -1)
            x1 = torch.cat([pad1, seq], dim=1)
            w1 = torch.cat([x1[:, i : i + t_len, :] for i in range(k_sz)], dim=-1)
            h1 = self.drop(F.silu(self.step_ln1(self.step_fc1(w1) + self.step_skip(seq))))

            pad2 = h1[:, :1, :].expand(-1, (k_sz - 1) * dil2, -1)
            x2 = torch.cat([pad2, h1], dim=1)
            w2 = torch.cat([x2[:, i * dil2 : i * dil2 + t_len, :] for i in range(k_sz)], dim=-1)
            h2 = self.drop(F.silu(self.step_ln2(self.step_fc2(w2) + h1)))  # (B, T, H)
        else:
            h1 = self.drop(F.silu(self.step_ln1(self.step_fc1(seq))))
            h2 = self.drop(F.silu(self.step_ln2(self.step_fc2(h1))))  # (B, T, H)

        t_idx = torch.arange(t_len, device=seq.device).unsqueeze(0)
        valid = (t_idx < lengths.unsqueeze(1)).to(seq.dtype)
        m_valid = mass * valid
        m_norm = m_valid / m_valid.sum(dim=1, keepdim=True).clamp_min(1e-5)

        r_step_raw = self.step_rew(h2).squeeze(-1)
        r_step = float(SEQ_REWARD_STEP_BOUND) * torch.tanh(r_step_raw / float(SEQ_REWARD_STEP_BOUND))
        r_curve = (r_step * m_norm).sum(dim=1)

        h_mass = (h2 * m_norm.unsqueeze(-1)).sum(dim=1)
        h_masked = h2.masked_fill(valid.unsqueeze(-1) < 0.5, -1e4)
        h_max = h_masked.max(dim=1).values
        summary = torch.cat([h_mass, h_max, term], dim=-1)

        th = self.drop(F.silu(self.term_ln(self.term_fc1(summary))))
        r_term_raw = self.term_fc2(th).squeeze(-1)
        r_term = float(SEQ_REWARD_TERM_BOUND) * torch.tanh(r_term_raw / float(SEQ_REWARD_TERM_BOUND))
        base_emb = F.silu(self.base_ln(self.base_fc(summary)))
        return r_curve, r_term, base_emb, r_step

    def phi(self, base_emb: torch.Tensor, rel_emb: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([base_emb, rel_emb], dim=-1)
        return self.phi_fc2(self.drop(F.silu(self.phi_ln(self.phi_fc1(inp)))))

    def score_from_emb(
        self,
        g_q: torch.Tensor,
        e_q: torch.Tensor,
        e_mean: torch.Tensor,
        has_hist: torch.Tensor,
        e_hw: torch.Tensor,
        e_hl: torch.Tensor,
        hc: torch.Tensor,
        hm: torch.Tensor,
        hg: torch.Tensor,
        *,
        use_hist_grind_w: bool = True,
    ) -> torch.Tensor:
        rel_q = torch.where(has_hist.unsqueeze(-1) > 0.5, e_q - e_mean, torch.zeros_like(e_q))
        q_emb = self.phi(e_q, rel_q)

        b, n_h, e_d = e_hw.shape
        w_emb = self.phi(
            e_hw.reshape(b * n_h, e_d),
            (e_hw - e_mean.unsqueeze(1)).reshape(b * n_h, e_d),
        ).view(b, n_h, e_d)
        l_emb = self.phi(
            e_hl.reshape(b * n_h, e_d),
            (e_hl - e_mean.unsqueeze(1)).reshape(b * n_h, e_d),
        ).view(b, n_h, e_d)

        ls2 = torch.exp(2.0 * torch.clamp(self.log_ls, -1.5, 2.5))
        kw_mat = torch.exp(-((q_emb.unsqueeze(1) - w_emb) ** 2).mean(dim=-1) / ls2)
        kl_mat = torch.exp(-((q_emb.unsqueeze(1) - l_emb) ** 2).mean(dim=-1) / ls2)

        wg = torch.sigmoid(self.raw_hist_grind_w) if use_hist_grind_w else 1.0
        eff_c = hc * hm * (1.0 - hg + hg * wg)
        s_loc = ((kw_mat + kl_mat) * eff_c).sum(dim=-1)
        d_loc = ((kw_mat - kl_mat) * eff_c).sum(dim=-1)
        ps = F.softplus(self.raw_ps) + 0.1
        decay = torch.sigmoid(self.raw_decay)
        kw = F.softplus(self.raw_kw) + 0.1
        denom = s_loc + ps
        return (1.0 - decay * (s_loc / denom)) * g_q + kw * (d_loc / denom)

    def nuisance_diff(
        self,
        na: torch.Tensor,
        nb: torch.Tensor,
        gchg: torch.Tensor,
        du: torch.Tensor,
        ddose: torch.Tensor,
    ) -> torch.Tensor:
        ra = self.r_grind_w2(F.silu(self.r_grind_w1(na))).squeeze(-1)
        rb = self.r_grind_w2(F.silu(self.r_grind_w1(nb))).squeeze(-1)
        return gchg * ((ra - rb) + self.w_du * du + self.w_ddose * ddose)

    def to_artifact(self, *, temperature: float) -> SequencePreferenceRewardArtifact:
        """Export pickle-free domain artifact (training-only grind nuisance head cleanly dropped)."""
        with torch.no_grad():
            kw = float((F.softplus(self.raw_kw) + 0.1).item())
            ps = float((F.softplus(self.raw_ps) + 0.1).item())
            decay = float(torch.sigmoid(self.raw_decay).item())
            return SequencePreferenceRewardArtifact(
                step_fc1_weight=tuple(tuple(float(v) for v in row) for row in self.step_fc1.weight.cpu().tolist()),
                step_fc1_bias=tuple(float(v) for v in self.step_fc1.bias.cpu().tolist()),
                step_ln1_weight=tuple(float(v) for v in self.step_ln1.weight.cpu().tolist()),
                step_ln1_bias=tuple(float(v) for v in self.step_ln1.bias.cpu().tolist()),
                step_fc2_weight=tuple(tuple(float(v) for v in row) for row in self.step_fc2.weight.cpu().tolist()),
                step_fc2_bias=tuple(float(v) for v in self.step_fc2.bias.cpu().tolist()),
                step_ln2_weight=tuple(float(v) for v in self.step_ln2.weight.cpu().tolist()),
                step_ln2_bias=tuple(float(v) for v in self.step_ln2.bias.cpu().tolist()),
                step_rew_weight=tuple(float(v) for v in self.step_rew.weight[0].cpu().tolist()),
                step_rew_bias=float(self.step_rew.bias[0].item()),
                term_fc1_weight=tuple(tuple(float(v) for v in row) for row in self.term_fc1.weight.cpu().tolist()),
                term_fc1_bias=tuple(float(v) for v in self.term_fc1.bias.cpu().tolist()),
                term_ln_weight=tuple(float(v) for v in self.term_ln.weight.cpu().tolist()),
                term_ln_bias=tuple(float(v) for v in self.term_ln.bias.cpu().tolist()),
                term_fc2_weight=tuple(float(v) for v in self.term_fc2.weight[0].cpu().tolist()),
                term_fc2_bias=float(self.term_fc2.bias[0].item()),
                base_fc_weight=tuple(tuple(float(v) for v in row) for row in self.base_fc.weight.cpu().tolist()),
                base_fc_bias=tuple(float(v) for v in self.base_fc.bias.cpu().tolist()),
                base_ln_weight=tuple(float(v) for v in self.base_ln.weight.cpu().tolist()),
                base_ln_bias=tuple(float(v) for v in self.base_ln.bias.cpu().tolist()),
                phi_fc1_weight=tuple(tuple(float(v) for v in row) for row in self.phi_fc1.weight.cpu().tolist()),
                phi_fc1_bias=tuple(float(v) for v in self.phi_fc1.bias.cpu().tolist()),
                phi_ln_weight=tuple(float(v) for v in self.phi_ln.weight.cpu().tolist()),
                phi_ln_bias=tuple(float(v) for v in self.phi_ln.bias.cpu().tolist()),
                phi_fc2_weight=tuple(tuple(float(v) for v in row) for row in self.phi_fc2.weight.cpu().tolist()),
                phi_fc2_bias=tuple(float(v) for v in self.phi_fc2.bias.cpu().tolist()),
                log_lengthscale=float(self.log_ls.item()),
                kernel_weight=kw,
                temperature=float(temperature),
                prior_strength=ps,
                local_prior_decay=decay,
                max_history_pairs=self.max_history_pairs,
                format=SEQ_REWARD_V2_FORMAT if self.is_tcn else SEQ_REWARD_FORMAT,
                encoder_type=self.encoder_type,
                in_dim=self.in_dim,
                term_dim=self.term_dim,
                step_skip_weight=(
                    tuple(tuple(float(v) for v in row) for row in self.step_skip.weight.cpu().tolist())
                    if self.step_skip is not None
                    else None
                ),
                step_skip_bias=(
                    tuple(float(v) for v in self.step_skip.bias.cpu().tolist())
                    if self.step_skip is not None
                    else None
                ),
                tcn_kernel_size=self.tcn_kernel_size,
                tcn_dilation2=self.tcn_dilation2,
            )


class CausalTcnRbRLModel(PurePerStepRbRLMLP):
    """Convenience constructor for the v2 Pure-GEMM 2-Layer Dilated Causal TCN (`13D + term_11d`)."""

    def __init__(
        self,
        *,
        step_hidden_dim: int = 32,
        emb_dim: int = 32,
        phi_hidden_dim: int = 64,
        dropout: float = 0.18,
        max_history_pairs: int = 10,
    ) -> None:
        super().__init__(
            step_hidden_dim=step_hidden_dim,
            emb_dim=emb_dim,
            phi_hidden_dim=phi_hidden_dim,
            dropout=dropout,
            max_history_pairs=max_history_pairs,
            encoder_type=SEQ_REWARD_ENCODER_TCN,
        )


def _inv_softplus(val: float) -> float:
    x = max(val - 0.1, 1e-5)
    return math.log(math.expm1(x)) if x < 20.0 else x


def _inv_sigmoid(val: float) -> float:
    p = min(max(val, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def sequence_reward_model_from_artifact(
    artifact: SequencePreferenceRewardArtifact,
    *,
    device: torch.device | str = "cpu",
) -> PurePerStepRbRLMLP:
    """Load a `SequencePreferenceRewardArtifact` (`v1 MLP` or `v2 TCN`) back into PyTorch (eval mode)."""
    dev = resolve_torch_device(str(device)) if isinstance(device, str) else device
    m = PurePerStepRbRLMLP(
        step_hidden_dim=artifact.step_hidden_dim,
        emb_dim=artifact.emb_dim,
        phi_hidden_dim=artifact.phi_hidden_dim,
        dropout=0.0,
        max_history_pairs=artifact.max_history_pairs,
        encoder_type=artifact.encoder_type,
    ).to(dev)
    with torch.no_grad():
        if m.step_skip is not None:
            assert artifact.step_skip_weight is not None and artifact.step_skip_bias is not None
            m.step_skip.weight.copy_(torch.tensor(artifact.step_skip_weight, dtype=torch.float32, device=dev))
            m.step_skip.bias.copy_(torch.tensor(artifact.step_skip_bias, dtype=torch.float32, device=dev))
        m.step_fc1.weight.copy_(torch.tensor(artifact.step_fc1_weight, dtype=torch.float32, device=dev))
        m.step_fc1.bias.copy_(torch.tensor(artifact.step_fc1_bias, dtype=torch.float32, device=dev))
        m.step_ln1.weight.copy_(torch.tensor(artifact.step_ln1_weight, dtype=torch.float32, device=dev))
        m.step_ln1.bias.copy_(torch.tensor(artifact.step_ln1_bias, dtype=torch.float32, device=dev))
        m.step_fc2.weight.copy_(torch.tensor(artifact.step_fc2_weight, dtype=torch.float32, device=dev))
        m.step_fc2.bias.copy_(torch.tensor(artifact.step_fc2_bias, dtype=torch.float32, device=dev))
        m.step_ln2.weight.copy_(torch.tensor(artifact.step_ln2_weight, dtype=torch.float32, device=dev))
        m.step_ln2.bias.copy_(torch.tensor(artifact.step_ln2_bias, dtype=torch.float32, device=dev))
        m.step_rew.weight[0].copy_(torch.tensor(artifact.step_rew_weight, dtype=torch.float32, device=dev))
        m.step_rew.bias[0].fill_(float(artifact.step_rew_bias))
        m.term_fc1.weight.copy_(torch.tensor(artifact.term_fc1_weight, dtype=torch.float32, device=dev))
        m.term_fc1.bias.copy_(torch.tensor(artifact.term_fc1_bias, dtype=torch.float32, device=dev))
        m.term_ln.weight.copy_(torch.tensor(artifact.term_ln_weight, dtype=torch.float32, device=dev))
        m.term_ln.bias.copy_(torch.tensor(artifact.term_ln_bias, dtype=torch.float32, device=dev))
        m.term_fc2.weight[0].copy_(torch.tensor(artifact.term_fc2_weight, dtype=torch.float32, device=dev))
        m.term_fc2.bias[0].fill_(float(artifact.term_fc2_bias))
        m.base_fc.weight.copy_(torch.tensor(artifact.base_fc_weight, dtype=torch.float32, device=dev))
        m.base_fc.bias.copy_(torch.tensor(artifact.base_fc_bias, dtype=torch.float32, device=dev))
        m.base_ln.weight.copy_(torch.tensor(artifact.base_ln_weight, dtype=torch.float32, device=dev))
        m.base_ln.bias.copy_(torch.tensor(artifact.base_ln_bias, dtype=torch.float32, device=dev))
        m.phi_fc1.weight.copy_(torch.tensor(artifact.phi_fc1_weight, dtype=torch.float32, device=dev))
        m.phi_fc1.bias.copy_(torch.tensor(artifact.phi_fc1_bias, dtype=torch.float32, device=dev))
        m.phi_ln.weight.copy_(torch.tensor(artifact.phi_ln_weight, dtype=torch.float32, device=dev))
        m.phi_ln.bias.copy_(torch.tensor(artifact.phi_ln_bias, dtype=torch.float32, device=dev))
        m.phi_fc2.weight.copy_(torch.tensor(artifact.phi_fc2_weight, dtype=torch.float32, device=dev))
        m.phi_fc2.bias.copy_(torch.tensor(artifact.phi_fc2_bias, dtype=torch.float32, device=dev))
        m.log_ls.fill_(float(artifact.log_lengthscale))
        m.raw_kw.fill_(_inv_softplus(float(artifact.kernel_weight)))
        m.raw_ps.fill_(_inv_softplus(float(artifact.prior_strength)))
        m.raw_decay.fill_(_inv_sigmoid(float(artifact.local_prior_decay)))
    m.eval()
    return m


@dataclass(frozen=True)
class StrictCausalSequenceDataset:
    """Matched 2 Hz trajectory arrays + strictly-disjoint causal preference queries."""

    shot_ids: tuple[str, ...]
    seq: np.ndarray          # (N, T_max, 10)
    mass: np.ndarray         # (N, T_max)
    lengths: np.ndarray      # (N,)
    term: np.ndarray         # (N, 8)
    nuis: np.ndarray         # (N, 3)
    raw_22: np.ndarray       # (N, 22) for cross-profile / same-profile slice auditing
    q_a: np.ndarray
    q_b: np.ndarray
    q_y: np.ndarray
    q_z: np.ndarray
    q_w: np.ndarray
    q_u: np.ndarray
    q_hlen: np.ndarray
    q_gchg: np.ndarray
    q_du_ab: np.ndarray
    q_ddose_ab: np.ndarray
    h_w: np.ndarray
    h_l: np.ndarray
    h_c: np.ndarray
    h_m: np.ndarray
    h_gchg: np.ndarray
    ps_idx: np.ndarray
    ps_mask: np.ndarray
    user_count: int


def build_strict_causal_sequence_dataset(
    *,
    episodes: Sequence[HydraulicTrainingEpisode],
    rated_shots: Sequence[RatedPreferenceShot],
    preference_pairs: Sequence[BeanPreferencePair],
    max_history_pairs: int = 10,
    user_cap_pairs: float = 25.0,
    feature_version: int = 1,
    seed: int = 17,
) -> StrictCausalSequenceDataset:
    """Join canonical hydraulic episodes + rated shots + strict causal same-bean comparisons."""
    fv = int(feature_version)
    if fv not in (1, 2):
        raise ValueError(f"feature_version must be 1 or 2, got {feature_version!r}")
    in_dim = SEQ_REWARD_V2_IN_DIM if fv == 2 else SEQ_REWARD_IN_DIM
    term_dim = SEQ_REWARD_V2_TERM_DIM if fv == 2 else SEQ_REWARD_TERM_DIM

    ep_by_id: dict[str, HydraulicTrainingEpisode] = {}
    for ep in episodes:
        if ep.step_count < 8:
            continue
        prev = ep_by_id.get(ep.episode_id)
        if prev is None or ep.trust_weight > prev.trust_weight:
            ep_by_id[ep.episode_id] = ep

    shot_by_id: dict[str, RatedPreferenceShot] = {}
    for s in rated_shots:
        if s.excluded or s.shot_id not in ep_by_id:
            continue
        prev = shot_by_id.get(s.shot_id)
        if prev is None or s.trust_weight > prev.trust_weight:
            shot_by_id[s.shot_id] = s

    ordered_ids = sorted(shot_by_id.keys())
    if not ordered_ids:
        raise ValueError("no matched rated hydraulic episodes found")

    sid_to_idx = {sid: i for i, sid in enumerate(ordered_ids)}
    n_shots = len(ordered_ids)
    seq_all = np.zeros((n_shots, SEQ_REWARD_MAX_LEN, in_dim), dtype=np.float32)
    mass_all = np.zeros((n_shots, SEQ_REWARD_MAX_LEN), dtype=np.float32)
    len_all = np.zeros(n_shots, dtype=np.int64)
    term_all = np.zeros((n_shots, term_dim), dtype=np.float32)
    nuis_all = np.zeros((n_shots, SEQ_REWARD_NUIS_DIM), dtype=np.float32)
    raw_22 = np.zeros((n_shots, 22), dtype=np.float32)

    for i, sid in enumerate(ordered_ids):
        rs = shot_by_id[sid]
        ep = ep_by_id[sid]
        f22 = rs.features.as_array()
        raw_22[i] = f22
        obs = build_sequence_reward_trajectory_from_episode(
            ep, roast_level_code=float(f22[21]), feature_version=fv
        )
        n2 = obs.step_count
        seq_all[i, :n2] = obs.seq
        mass_all[i, :n2] = obs.mass
        len_all[i] = n2
        term_all[i] = obs.term
        nuis_all[i] = obs.nuis

    dedup: dict[str, BeanPreferencePair] = {}
    for p in preference_pairs:
        if p.label == 0:
            continue
        if p.new_shot_id not in sid_to_idx or p.anchor_shot_id not in sid_to_idx:
            continue
        prev = dedup.get(p.pair_id)
        if prev is None or p.trust_weight > prev.trust_weight:
            dedup[p.pair_id] = p

    if not dedup:
        raise ValueError("no decisive preference pairs matched to hydraulic episodes")

    users_sorted = sorted(set(p.user_id for p in dedup.values()))
    u_to_idx = {u: i for i, u in enumerate(users_sorted)}

    by_bean: dict[tuple[str, str], list[BeanPreferencePair]] = defaultdict(list)
    for pid in sorted(dedup.keys()):
        p = dedup[pid]
        by_bean[(p.user_id, p.bean_session_key)].append(p)

    rng = np.random.default_rng(seed)
    q_a, q_b, q_y, q_z, q_tw, q_u, q_hlen = [], [], [], [], [], [], []
    q_gchg, q_du_ab, q_ddose_ab = [], [], []
    h_w_l, h_l_l, h_c_l, h_m_l, h_gchg_l = [], [], [], [], []
    prior_lists: list[list[int]] = []

    for bk in sorted(by_bean.keys()):
        grp = sorted(by_bean[bk], key=lambda p: (p.timestamp, p.new_shot_id, p.anchor_shot_id, p.pair_id))
        for pos, cur in enumerate(grp):
            cn, ca, cts = sid_to_idx[cur.new_shot_id], sid_to_idx[cur.anchor_shot_id], cur.timestamp
            past: list[BeanPreferencePair] = []
            ps_set: set[int] = set()
            for prev in grp[:pos]:
                if prev.timestamp >= cts:
                    continue
                pn, pa = sid_to_idx[prev.new_shot_id], sid_to_idx[prev.anchor_shot_id]
                if pn in (cn, ca) or pa in (cn, ca):
                    continue
                past.append(prev)
                ps_set.add(pn)
                ps_set.add(pa)

            recent = past[-max_history_pairs:]
            flip = bool(rng.random() < 0.5)
            ia = ca if flip else cn
            ib = cn if flip else ca
            raw_y = 1.0 if cur.label == 1 else 0.0
            y = (1.0 - raw_y) if flip else raw_y
            sign_ab = -1.0 if flip else 1.0

            q_a.append(ia)
            q_b.append(ib)
            q_y.append(y)
            q_z.append(float(cur.z_margin))
            q_tw.append(float(cur.trust_weight))
            q_u.append(u_to_idx[cur.user_id])
            q_hlen.append(len(recent))
            q_gchg.append(1.0 if cur.grind_changed else 0.0)
            q_du_ab.append(sign_ab * float(cur.delta_u_grind))
            q_ddose_ab.append(sign_ab * float(cur.delta_dose_g))

            hw = np.zeros(max_history_pairs, dtype=np.int64)
            hl = np.zeros(max_history_pairs, dtype=np.int64)
            hc = np.zeros(max_history_pairs, dtype=np.float32)
            hm = np.zeros(max_history_pairs, dtype=np.float32)
            hg = np.zeros(max_history_pairs, dtype=np.float32)
            for j, pp in enumerate(recent):
                ws = sid_to_idx[pp.new_shot_id if pp.label == 1 else pp.anchor_shot_id]
                ls = sid_to_idx[pp.anchor_shot_id if pp.label == 1 else pp.new_shot_id]
                hw[j] = ws
                hl[j] = ls
                hc[j] = min(1.5, max(0.1, float(pp.z_margin) / 1.5))
                hm[j] = 1.0
                hg[j] = 1.0 if pp.grind_changed else 0.0
            h_w_l.append(hw)
            h_l_l.append(hl)
            h_c_l.append(hc)
            h_m_l.append(hm)
            h_gchg_l.append(hg)
            prior_lists.append(sorted(ps_set))

    q_u_arr = np.asarray(q_u, dtype=np.int64)
    q_tw_arr = np.asarray(q_tw, dtype=np.float32)
    q_z_arr = np.asarray(q_z, dtype=np.float32)
    u_counts: dict[int, int] = defaultdict(int)
    for u in q_u_arr.tolist():
        u_counts[u] += 1
    pair_w = np.asarray(
        [
            q_tw_arr[i] * min(1.5, max(0.25, q_z_arr[i] / 1.2)) * min(1.0, user_cap_pairs / max(1, u_counts[int(q_u_arr[i])]))
            for i in range(len(q_u_arr))
        ],
        dtype=np.float32,
    )
    pair_w = pair_w / max(float(pair_w.mean()), 1e-6)

    max_ps = 20
    ps_idx = np.zeros((len(q_a), max_ps), dtype=np.int64)
    ps_mask = np.zeros((len(q_a), max_ps), dtype=np.float32)
    for i, plist in enumerate(prior_lists):
        if plist:
            sub = plist[-max_ps:]
            ps_idx[i, : len(sub)] = sub
            ps_mask[i, : len(sub)] = 1.0

    return StrictCausalSequenceDataset(
        shot_ids=tuple(ordered_ids),
        seq=seq_all,
        mass=mass_all,
        lengths=len_all,
        term=term_all,
        nuis=nuis_all,
        raw_22=raw_22,
        q_a=np.asarray(q_a, dtype=np.int64),
        q_b=np.asarray(q_b, dtype=np.int64),
        q_y=np.asarray(q_y, dtype=np.float32),
        q_z=q_z_arr,
        q_w=pair_w,
        q_u=q_u_arr,
        q_hlen=np.asarray(q_hlen, dtype=np.int64),
        q_gchg=np.asarray(q_gchg, dtype=np.float32),
        q_du_ab=np.asarray(q_du_ab, dtype=np.float32),
        q_ddose_ab=np.asarray(q_ddose_ab, dtype=np.float32),
        h_w=np.stack(h_w_l, axis=0),
        h_l=np.stack(h_l_l, axis=0),
        h_c=np.stack(h_c_l, axis=0),
        h_m=np.stack(h_m_l, axis=0),
        h_gchg=np.stack(h_gchg_l, axis=0),
        ps_idx=ps_idx,
        ps_mask=ps_mask,
        user_count=len(users_sorted),
    )


def _apply_causal_smoothing_aug(
    seq: torch.Tensor,
    rng_torch: torch.Generator,
    *,
    term: torch.Tensor | None = None,
    pump_flow_gain_aug_range: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply causal 3-tap bandwidth smoothing (50%) or mild sensor jitter (50%), plus consistent Q_pump gain aug."""
    b = seq.shape[0]
    do_sm = (torch.rand((b, 1, 1), generator=rng_torch, device=seq.device) < 0.50).to(seq.dtype)
    x = seq.clone()
    has_qp = seq.shape[-1] >= SEQ_REWARD_V2_IN_DIM
    ch = (0, 1, 3, 4, 5, 6, 10, 11, 12) if has_qp else (0, 1, 3, 4, 5, 6)
    sub = x[:, :, ch]
    pad = F.pad(sub.transpose(1, 2), (2, 0), mode="replicate")
    sm = (0.2 * pad[:, :, :-2] + 0.3 * pad[:, :, 1:-1] + 0.5 * pad[:, :, 2:]).transpose(1, 2)
    noise = torch.randn(sub.shape, generator=rng_torch, device=seq.device, dtype=seq.dtype) * 0.015
    x[:, :, ch] = do_sm * sm + (1.0 - do_sm) * (sub + noise)
    t_out = term
    if has_qp and pump_flow_gain_aug_range > 0.0:
        r = float(pump_flow_gain_aug_range)
        gain = (1.0 - r) + (2.0 * r) * torch.rand((b, 1), generator=rng_torch, device=seq.device, dtype=seq.dtype)
        qp_new = torch.clamp(x[:, :, 10] * gain, 0.0, 10.0 / 6.0)
        x[:, :, 10] = qp_new
        x[:, :, 11] = torch.clamp(x[:, :, 11] * gain, -2.0, 2.0)
        qb_est = x[:, :, 1] * 4.0
        x[:, :, 12] = torch.clamp((qp_new * 6.0 - qb_est) / 4.0, -0.5, 2.5)
        if term is not None and term.shape[-1] >= SEQ_REWARD_V2_TERM_DIM:
            t_out = term.clone()
            t_out[:, 10] = torch.clamp(t_out[:, 10] * gain.squeeze(-1), 0.0, 10.0 / 6.0)
    return x, t_out


def _calibrate_temperature(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best_t, best_nll = 1.0, 1e9
    for t in np.exp(np.linspace(math.log(0.25), math.log(8.0), 120)):
        z = np.clip(logits / t, -30.0, 30.0)
        nll = float(np.mean(np.logaddexp(0.0, z) - y * z))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t, best_nll


def _compute_oof_metrics(
    ds: StrictCausalSequenceDataset,
    oof_logits: np.ndarray,
    temperature: float,
    calibrated_nll: float,
) -> PreferenceRewardEvalMetrics:
    y = ds.q_y
    z = ds.q_z
    hlen = ds.q_hlen
    fa = ds.raw_22[ds.q_a]
    fb = ds.raw_22[ds.q_b]
    dp_pk = np.abs(fa[:, 9] - fb[:, 9])
    dp_mn = np.abs(fa[:, 10] - fb[:, 10])
    dp_dec = np.abs(fa[:, 11] - fb[:, 11])
    same_prof = (dp_pk < 0.5) & (dp_mn < 0.5)
    cross_prof = (dp_pk >= 1.0) | (dp_mn >= 0.75) | (dp_dec >= 1.0)

    def _acc(mask: np.ndarray) -> float | None:
        if not bool(np.any(mask)):
            return None
        return float(np.mean((oof_logits[mask] > 0.0) == (y[mask] > 0.5)))

    def _nll(mask: np.ndarray) -> float | None:
        if not bool(np.any(mask)):
            return None
        sc = np.clip(oof_logits[mask] / temperature, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, sc) - y[mask] * sc))

    m_z12 = z >= 1.2
    m_z20 = z >= 2.0
    m_hc = (z >= 1.5) & cross_prof
    m_h0 = hlen == 0
    m_h1 = hlen >= 1
    m_h3 = hlen >= 3
    m_h5 = hlen >= 5
    m_ch3 = cross_prof & m_h3

    return PreferenceRewardEvalMetrics(
        total_queries=len(y),
        unseen_user_count=ds.user_count,
        overall_accuracy=float(np.mean((oof_logits > 0.0) == (y > 0.5))),
        z12_accuracy=_acc(m_z12),
        z20_accuracy=_acc(m_z20),
        high_contrast_accuracy=_acc(m_hc),
        calibrated_nll=calibrated_nll,
        temperature=temperature,
        hist0_count=int(m_h0.sum()),
        hist0_accuracy=_acc(m_h0),
        hist1_count=int(m_h1.sum()),
        hist1_accuracy=_acc(m_h1),
        hist3_count=int(m_h3.sum()),
        hist3_accuracy=_acc(m_h3),
        hist5_count=int(m_h5.sum()),
        hist5_accuracy=_acc(m_h5),
        hist5_z20_accuracy=_acc(m_h5 & m_z20),
        hist5_nll=_nll(m_h5),
        same_profile_count=int(same_prof.sum()),
        same_profile_accuracy=_acc(same_prof),
        cross_profile_count=int(cross_prof.sum()),
        cross_profile_accuracy=_acc(cross_prof),
        cross_profile_z20_accuracy=_acc(cross_prof & m_z20),
        cross_profile_nll=_nll(cross_prof),
        cross_profile_hist3_count=int(m_ch3.sum()),
        cross_profile_hist3_accuracy=_acc(m_ch3),
        cross_profile_hist3_z20_accuracy=_acc(m_ch3 & m_z20),
    )


class SequencePreferenceRewardTrainer:
    """Trains a strictly-disjoint unseen-user CV+ `K_R`-member Sequence RbRL reward ensemble."""

    def __init__(self, config: SequencePreferenceRewardConfig | None = None) -> None:
        self.config = config or SequencePreferenceRewardConfig()

    def _fit_one_fold(
        self,
        ds: StrictCausalSequenceDataset,
        tensors: dict[str, torch.Tensor],
        tr_q: np.ndarray,
        va_q: np.ndarray,
        *,
        fold_seed: int,
        device: torch.device,
    ) -> tuple[PurePerStepRbRLMLP, np.ndarray]:
        cfg = self.config
        torch.manual_seed(fold_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(fold_seed)
        np_rng = np.random.default_rng(fold_seed)
        g_torch = torch.Generator(device=device)
        g_torch.manual_seed(fold_seed + 99)

        model = PurePerStepRbRLMLP(
            step_hidden_dim=cfg.step_hidden_dim,
            emb_dim=cfg.emb_dim,
            phi_hidden_dim=cfg.phi_hidden_dim,
            dropout=cfg.dropout,
            max_history_pairs=cfg.max_history_pairs,
            encoder_type=cfg.encoder_type,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, cfg.epochs), eta_min=cfg.learning_rate * 0.06
        )

        seq_g = tensors["seq"]
        mass_g = tensors["mass"]
        len_g = tensors["len"]
        term_g = tensors["term"]
        nuis_g = tensors["nuis"]
        qa_g, qb_g, qy_g, qw_g = tensors["qa"], tensors["qb"], tensors["qy"], tensors["qw"]
        gchg_g, du_g, dd_g = tensors["gchg"], tensors["du"], tensors["dd"]
        hw_g, hl_g, hc_g, hm_g, hg_g = tensors["hw"], tensors["hl"], tensors["hc"], tensors["hm"], tensors["hg"]
        psi_g, psm_g = tensors["psi"], tensors["psm"]

        for _ep in range(cfg.epochs):
            model.train()
            perm = np_rng.permutation(tr_q)
            for s in range(0, len(perm), cfg.batch_size):
                b_idx = torch.from_numpy(perm[s : s + cfg.batch_size]).to(device)
                ia, ib = qa_g[b_idx], qb_g[b_idx]
                hw, hl, psi = hw_g[b_idx], hl_g[b_idx], psi_g[b_idx]

                # Deduplicate ALL unique shots in batch (queries + history + priors) -> 100% live gradients!
                all_ids = torch.cat([ia, ib, hw.reshape(-1), hl.reshape(-1), psi.reshape(-1)], dim=0)
                uniq_s, inv = torch.unique(all_ids, return_inverse=True)
                ml = int(len_g[uniq_s].max().item())
                seq_u = seq_g[uniq_s, :ml]
                term_u = term_g[uniq_s]
                if cfg.use_smoothing_aug:
                    seq_u, term_u_aug = _apply_causal_smoothing_aug(
                        seq_u,
                        g_torch,
                        term=term_u,
                        pump_flow_gain_aug_range=cfg.pump_flow_gain_aug_range if cfg.feature_version == 2 else 0.0,
                    )
                    assert term_u_aug is not None
                    term_u = term_u_aug

                rc_u, rt_u, e_u, r_step_u = model.encode_trajectories(
                    seq_u, mass_g[uniq_s, :ml], len_g[uniq_s], term_u
                )
                g_u = rc_u + rt_u

                b_cur = len(b_idx)
                n_h = hw.shape[1]
                n_p = psi.shape[1]
                c0 = 0
                inv_a = inv[c0 : c0 + b_cur]; c0 += b_cur
                inv_b = inv[c0 : c0 + b_cur]; c0 += b_cur
                inv_hw = inv[c0 : c0 + b_cur * n_h].view(b_cur, n_h); c0 += b_cur * n_h
                inv_hl = inv[c0 : c0 + b_cur * n_h].view(b_cur, n_h); c0 += b_cur * n_h
                inv_ps = inv[c0 : c0 + b_cur * n_p].view(b_cur, n_p)

                pm = psm_g[b_idx]
                p_sum = pm.sum(dim=1)
                has_h = (p_sum > 0.5).to(torch.float32)
                e_mean = (e_u[inv_ps] * pm.unsqueeze(-1)).sum(dim=1) / p_sum.clamp_min(1.0).unsqueeze(-1)

                sa = model.score_from_emb(
                    g_u[inv_a], e_u[inv_a], e_mean, has_h, e_u[inv_hw], e_u[inv_hl],
                    hc_g[b_idx], hm_g[b_idx], hg_g[b_idx], use_hist_grind_w=cfg.use_hist_grind_weight,
                )
                sb = model.score_from_emb(
                    g_u[inv_b], e_u[inv_b], e_mean, has_h, e_u[inv_hw], e_u[inv_hl],
                    hc_g[b_idx], hm_g[b_idx], hg_g[b_idx], use_hist_grind_w=cfg.use_hist_grind_weight,
                )
                logits = sa - sb
                if cfg.use_nuisance_head:
                    logits = logits + model.nuisance_diff(nuis_g[ia], nuis_g[ib], gchg_g[b_idx], du_g[b_idx], dd_g[b_idx])

                bce = (F.binary_cross_entropy_with_logits(logits, qy_g[b_idx], reduction="none") * qw_g[b_idx]).mean()
                # Mild temporal smoothness + zero-mean per-step centering for clean RL credit assignment!
                loss = bce
                if cfg.smooth_reg_weight > 0.0 and r_step_u.shape[1] > 1:
                    loss = loss + float(cfg.smooth_reg_weight) * ((r_step_u[:, 1:] - r_step_u[:, :-1]) ** 2).mean()
                if cfg.step_zero_mean_weight > 0.0:
                    t_idx = torch.arange(ml, device=device).unsqueeze(0)
                    v_u = (t_idx < len_g[uniq_s].unsqueeze(1)).to(r_step_u.dtype)
                    mean_r_step = (r_step_u * v_u).sum() / v_u.sum().clamp_min(1.0)
                    loss = loss + float(cfg.step_zero_mean_weight) * (mean_r_step ** 2)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()

        model.eval()
        va_logits = np.zeros(len(va_q), dtype=np.float64)
        with torch.no_grad():
            n_shots = len(ds.shot_ids)
            g_all = torch.empty(n_shots, device=device)
            e_all = torch.empty((n_shots, cfg.emb_dim), device=device)
            for s in range(0, n_shots, 1024):
                e = min(n_shots, s + 1024)
                ml = int(len_g[s:e].max().item())
                rc, rt, be, _ = model.encode_trajectories(seq_g[s:e, :ml], mass_g[s:e, :ml], len_g[s:e], term_g[s:e])
                g_all[s:e] = rc + rt
                e_all[s:e] = be
            for s in range(0, len(va_q), 1024):
                b_idx = torch.from_numpy(va_q[s : s + 1024]).to(device)
                ia, ib = qa_g[b_idx], qb_g[b_idx]
                pm = psm_g[b_idx]
                p_sum = pm.sum(dim=1)
                has_h = (p_sum > 0.5).to(torch.float32)
                e_mean = (e_all[psi_g[b_idx]] * pm.unsqueeze(-1)).sum(dim=1) / p_sum.clamp_min(1.0).unsqueeze(-1)
                sa = model.score_from_emb(
                    g_all[ia], e_all[ia], e_mean, has_h, e_all[hw_g[b_idx]], e_all[hl_g[b_idx]],
                    hc_g[b_idx], hm_g[b_idx], hg_g[b_idx], use_hist_grind_w=False,
                )
                sb = model.score_from_emb(
                    g_all[ib], e_all[ib], e_mean, has_h, e_all[hw_g[b_idx]], e_all[hl_g[b_idx]],
                    hc_g[b_idx], hm_g[b_idx], hg_g[b_idx], use_hist_grind_w=False,
                )
                va_logits[s : s + 1024] = (sa - sb).cpu().numpy()
        return model, va_logits

    def train_and_evaluate(
        self,
        *,
        episodes: Sequence[HydraulicTrainingEpisode],
        rated_shots: Sequence[RatedPreferenceShot],
        preference_pairs: Sequence[BeanPreferencePair],
        progress_callback: Callable[[str], None] | None = None,
    ) -> tuple[SequencePreferenceRewardEnsembleArtifact, PreferenceRewardEvalMetrics]:
        cfg = self.config
        device = resolve_torch_device(cfg.device)
        ds = build_strict_causal_sequence_dataset(
            episodes=episodes,
            rated_shots=rated_shots,
            preference_pairs=preference_pairs,
            max_history_pairs=cfg.max_history_pairs,
            user_cap_pairs=cfg.user_cap_pairs,
            feature_version=cfg.feature_version,
            seed=cfg.seed,
        )

        unique_users = sorted(set(ds.q_u.tolist()))
        n_folds = min(cfg.cv_folds, max(2, len(unique_users)))
        rng = np.random.default_rng(cfg.seed)
        perm_u = rng.permutation(unique_users)
        u_to_fold = {int(u): idx % n_folds for idx, u in enumerate(perm_u)}
        q_folds = np.asarray([u_to_fold[int(u)] for u in ds.q_u], dtype=np.int64)

        tensors = {
            "seq": torch.from_numpy(ds.seq).to(device),
            "mass": torch.from_numpy(ds.mass).to(device),
            "len": torch.from_numpy(ds.lengths).to(device),
            "term": torch.from_numpy(ds.term).to(device),
            "nuis": torch.from_numpy(ds.nuis).to(device),
            "qa": torch.from_numpy(ds.q_a).to(device),
            "qb": torch.from_numpy(ds.q_b).to(device),
            "qy": torch.from_numpy(ds.q_y).to(device),
            "qw": torch.from_numpy(ds.q_w).to(device),
            "gchg": torch.from_numpy(ds.q_gchg).to(device),
            "du": torch.from_numpy(ds.q_du_ab).to(device),
            "dd": torch.from_numpy(ds.q_ddose_ab).to(device),
            "hw": torch.from_numpy(ds.h_w).to(device),
            "hl": torch.from_numpy(ds.h_l).to(device),
            "hc": torch.from_numpy(ds.h_c).to(device),
            "hm": torch.from_numpy(ds.h_m).to(device),
            "hg": torch.from_numpy(ds.h_gchg).to(device),
            "psi": torch.from_numpy(ds.ps_idx).to(device),
            "psm": torch.from_numpy(ds.ps_mask).to(device),
        }

        oof_logits = np.zeros(len(ds.q_y), dtype=np.float64)
        fold_models: list[PurePerStepRbRLMLP] = []
        for f in range(n_folds):
            tr_q = np.flatnonzero(q_folds != f)
            va_q = np.flatnonzero(q_folds == f)
            if len(tr_q) == 0 or len(va_q) == 0:
                continue
            m_f, vl = self._fit_one_fold(ds, tensors, tr_q, va_q, fold_seed=cfg.seed + f, device=device)
            oof_logits[va_q] = vl
            fold_models.append(m_f)
            if progress_callback is not None:
                acc_f = 100.0 * float(np.mean((vl > 0.0) == (ds.q_y[va_q] > 0.5)))
                u_f = len(set(ds.q_u[va_q].tolist()))
                progress_callback(f"[seq-rm cv fold {f + 1}/{n_folds}] unseen_users={u_f} queries={len(va_q)} acc={acc_f:.1f}%")

        temperature, cal_nll = _calibrate_temperature(oof_logits, ds.q_y)
        metrics = _compute_oof_metrics(ds, oof_logits, temperature, cal_nll)

        # Pick the representative member closest to the ensemble centroid on a deterministic shot subsample.
        sub_n = min(256, len(ds.shot_ids))
        sub_idx = np.linspace(0, len(ds.shot_ids) - 1, num=sub_n, dtype=np.int64)
        sub_t = torch.from_numpy(sub_idx).to(device)
        ml_sub = int(tensors["len"][sub_t].max().item())
        member_scores = []
        with torch.no_grad():
            for m in fold_models:
                m.eval()
                rc, rt, _, _ = m.encode_trajectories(
                    tensors["seq"][sub_t, :ml_sub], tensors["mass"][sub_t, :ml_sub], tensors["len"][sub_t], tensors["term"][sub_t]
                )
                member_scores.append(((rc + rt) / temperature).cpu().numpy())
        score_mat = np.stack(member_scores, axis=0)  # (K_R, sub_n)
        centroid = np.mean(score_mat, axis=0, keepdims=True)
        dists = np.mean((score_mat - centroid) ** 2, axis=1)
        rep_idx = int(np.argmin(dists))

        artifacts = tuple(m.to_artifact(temperature=temperature) for m in fold_models)
        ensemble = SequencePreferenceRewardEnsembleArtifact(
            members=artifacts,
            representative_index=rep_idx,
            default_lcb_beta=cfg.default_lcb_beta,
        )
        return ensemble, metrics


@dataclass(frozen=True)
class PrecomputedSequenceHistory:
    """Pre-encoded `K_R`-member trajectory embeddings & 8D physical summaries for one bean preference history."""

    e_mean: np.ndarray                 # (K_R, E) float32
    has_hist: float                    # 0.0 or 1.0
    e_hw: np.ndarray                   # (K_R, M, E) float32
    e_hl: np.ndarray                   # (K_R, M, E) float32
    hc: np.ndarray                     # (M,) float32
    hm: np.ndarray                     # (M,) float32
    n_pairs: int = 0
    w_phys: np.ndarray | None = None      # (n_pairs, 8) float32
    l_phys: np.ndarray | None = None      # (n_pairs, 8) float32
    tried_phys: np.ndarray | None = None  # (N_prior, 8) float32


def invert_precomputed_sequence_history(hist: PrecomputedSequenceHistory) -> PrecomputedSequenceHistory:
    """Invert every preference pair `(winner <-> loser)` in a `PrecomputedSequenceHistory`."""
    return PrecomputedSequenceHistory(
        e_mean=hist.e_mean,
        has_hist=hist.has_hist,
        e_hw=hist.e_hl,
        e_hl=hist.e_hw,
        hc=hist.hc,
        hm=hist.hm,
        n_pairs=hist.n_pairs,
        w_phys=hist.l_phys,
        l_phys=hist.w_phys,
        tried_phys=hist.tried_phys,
    )


def distribute_2hz_rewards_to_4hz(
    curve_steps_2hz: np.ndarray,
    terminal_bonus: float,
    t_len_4hz: int,
) -> np.ndarray:
    """Map dense 2 Hz per-step extraction rewards + terminal bonus onto 4 Hz RL ticks identically.

    Guarantees exact telescopic identity: `sum(rew_4hz) == sum(curve_steps_2hz) + terminal_bonus`.
    """
    t4 = max(1, int(t_len_4hz))
    rew = np.zeros(t4, dtype=np.float32)
    n2 = len(curve_steps_2hz)
    if n2 > 0:
        for k in range(n2):
            val = float(curve_steps_2hz[k])
            i0 = 2 * k
            i1 = i0 + 1
            if i1 < t4:
                rew[i0] += 0.5 * val
                rew[i1] += 0.5 * val
            elif i0 < t4:
                rew[i0] += val
            else:
                rew[-1] += val
    rew[-1] += float(terminal_bonus)
    return rew


class GpuSequenceRewardEnsembleScorer:
    """Fast GPU-batched scorer mirroring `SequencePreferenceRewardEnsembleArtifact.score_steps_lcb`."""

    def __init__(
        self,
        ensemble: SequencePreferenceRewardEnsembleArtifact,
        *,
        device: torch.device | str = "auto",
    ) -> None:
        self.ensemble = ensemble
        self.device = resolve_torch_device(str(device)) if isinstance(device, str) else device
        self.k_ens = ensemble.ensemble_size
        self.emb_dim = ensemble.emb_dim
        self.in_dim = ensemble.in_dim
        self.term_dim = ensemble.term_dim
        self.feature_version = ensemble.feature_version
        self.max_hist = ensemble.max_history_pairs
        self.rep_index = ensemble.representative_index
        self.rep_artifact = ensemble.representative_member
        self.models = [sequence_reward_model_from_artifact(m, device=self.device) for m in ensemble.members]
        self.temps = [float(m.temperature) for m in ensemble.members]
        self._empty_hist_cache = PrecomputedSequenceHistory(
            e_mean=np.zeros((self.k_ens, self.emb_dim), dtype=np.float32),
            has_hist=0.0,
            e_hw=np.zeros((self.k_ens, self.max_hist, self.emb_dim), dtype=np.float32),
            e_hl=np.zeros((self.k_ens, self.max_hist, self.emb_dim), dtype=np.float32),
            hc=np.zeros((self.max_hist,), dtype=np.float32),
            hm=np.zeros((self.max_hist,), dtype=np.float32),
            n_pairs=0,
            w_phys=np.zeros((0, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float32),
            l_phys=np.zeros((0, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float32),
            tried_phys=np.zeros((0, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float32),
        )

    @property
    def empty_history(self) -> PrecomputedSequenceHistory:
        return self._empty_hist_cache

    @torch.no_grad()
    def encode_observations_base_embs(
        self,
        obs_list: Sequence[SequenceShotObservation],
        *,
        chunk_size: int = 1024,
    ) -> np.ndarray:
        """Return `(K_R, N, E)` float32 base trajectory embeddings for a list of observations."""
        n = len(obs_list)
        out = np.zeros((self.k_ens, n, self.emb_dim), dtype=np.float32)
        if n == 0:
            return out
        for s in range(0, n, chunk_size):
            chunk = obs_list[s : s + chunk_size]
            b = len(chunk)
            ml = max(o.step_count for o in chunk)
            seq_a = np.zeros((b, ml, self.in_dim), dtype=np.float32)
            mass_a = np.zeros((b, ml), dtype=np.float32)
            len_a = np.zeros(b, dtype=np.int64)
            term_a = np.zeros((b, self.term_dim), dtype=np.float32)
            for i, o in enumerate(chunk):
                L = o.step_count
                seq_a[i, :L] = o.seq
                mass_a[i, :L] = o.mass
                len_a[i] = L
                term_a[i] = o.term
            sq_t = torch.from_numpy(seq_a).to(self.device)
            mw_t = torch.from_numpy(mass_a).to(self.device)
            ln_t = torch.from_numpy(len_a).to(self.device)
            tm_t = torch.from_numpy(term_a).to(self.device)
            for k_i, m in enumerate(self.models):
                _rc, _rt, be, _rs = m.encode_trajectories(sq_t, mw_t, ln_t, tm_t)
                out[k_i, s : s + b] = be.cpu().numpy()
        return out

    def build_history_from_emb_table(
        self,
        emb_table: np.ndarray,  # (K_R, N, E)
        *,
        winner_indices: Sequence[int],
        loser_indices: Sequence[int],
        confidences: Sequence[float],
        prior_indices: Sequence[int] = (),
        phys_table: np.ndarray | None = None,  # (N, 8) optional
    ) -> PrecomputedSequenceHistory:
        tried_phys: np.ndarray | None = None
        if phys_table is not None:
            if prior_indices:
                tried_phys = phys_table[np.asarray(prior_indices, dtype=np.int64)].astype(np.float32, copy=True)
            else:
                tried_phys = np.zeros((0, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float32)

        if not winner_indices:
            if not prior_indices:
                return self._empty_hist_cache
            p_arr = np.asarray(prior_indices, dtype=np.int64)
            e_mean = emb_table[:, p_arr, :].mean(axis=1).astype(np.float32)
            return PrecomputedSequenceHistory(
                e_mean=e_mean,
                has_hist=0.0,
                e_hw=np.zeros((self.k_ens, self.max_hist, self.emb_dim), dtype=np.float32),
                e_hl=np.zeros((self.k_ens, self.max_hist, self.emb_dim), dtype=np.float32),
                hc=np.zeros((self.max_hist,), dtype=np.float32),
                hm=np.zeros((self.max_hist,), dtype=np.float32),
                n_pairs=0,
                w_phys=np.zeros((0, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float32),
                l_phys=np.zeros((0, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float32),
                tried_phys=tried_phys,
            )

        n_p = min(len(winner_indices), self.max_hist)
        w_idx = list(winner_indices)[-n_p:]
        l_idx = list(loser_indices)[-n_p:]
        c_arr = list(confidences)[-n_p:]

        e_hw = np.zeros((self.k_ens, self.max_hist, self.emb_dim), dtype=np.float32)
        e_hl = np.zeros((self.k_ens, self.max_hist, self.emb_dim), dtype=np.float32)
        hc = np.zeros((self.max_hist,), dtype=np.float32)
        hm = np.zeros((self.max_hist,), dtype=np.float32)
        for j in range(n_p):
            e_hw[:, j, :] = emb_table[:, int(w_idx[j]), :]
            e_hl[:, j, :] = emb_table[:, int(l_idx[j]), :]
            hc[j] = float(c_arr[j])
            hm[j] = 1.0
        if prior_indices:
            p_arr = np.asarray(prior_indices, dtype=np.int64)
            e_mean = emb_table[:, p_arr, :].mean(axis=1).astype(np.float32)
        else:
            both = np.asarray(w_idx + l_idx, dtype=np.int64)
            e_mean = emb_table[:, both, :].mean(axis=1).astype(np.float32)

        w_phys: np.ndarray | None = None
        l_phys: np.ndarray | None = None
        if phys_table is not None:
            w_phys = phys_table[np.asarray(w_idx, dtype=np.int64)].astype(np.float32, copy=True)
            l_phys = phys_table[np.asarray(l_idx, dtype=np.int64)].astype(np.float32, copy=True)
            if tried_phys is None or tried_phys.shape[0] == 0:
                inter = np.empty((2 * n_p, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float32)
                inter[0::2] = w_phys
                inter[1::2] = l_phys
                tried_phys = inter
        return PrecomputedSequenceHistory(
            e_mean=e_mean,
            has_hist=1.0,
            e_hw=e_hw,
            e_hl=e_hl,
            hc=hc,
            hm=hm,
            n_pairs=n_p,
            w_phys=w_phys,
            l_phys=l_phys,
            tried_phys=tried_phys,
        )

    def precompute_history(self, history: SequencePreferenceHistory | None) -> PrecomputedSequenceHistory:
        if history is None or (not history.comparisons and not history.prior_shot_observations):
            return self._empty_hist_cache
        recent = history.comparisons[-self.max_hist :]
        obs_pool: list[SequenceShotObservation] = []
        w_i, l_i, confs = [], [], []
        for c in recent:
            w_i.append(len(obs_pool))
            obs_pool.append(c.winner_obs)
            l_i.append(len(obs_pool))
            obs_pool.append(c.loser_obs)
            confs.append(float(c.confidence))
        p_i = []
        for po in history.prior_shot_observations:
            p_i.append(len(obs_pool))
            obs_pool.append(po)
        embs = self.encode_observations_base_embs(obs_pool)
        phys = np.stack([extract_shot_physical_summary_8d_from_sequence(o) for o in obs_pool], axis=0)
        return self.build_history_from_emb_table(
            embs,
            winner_indices=w_i,
            loser_indices=l_i,
            confidences=confs,
            prior_indices=p_i,
            phys_table=phys,
        )

    def build_actor_history_inputs(
        self,
        history: PrecomputedSequenceHistory | None,
        *,
        dose_in_g: float,
        target_yield_hint_g: float,
        roast_level_code: float = 0.0,
        style_prior: BrewStylePrior | None = None,
        history_encoding_mode: str = HISTORY_ENCODING_DEEPSETS,
    ) -> tuple[BeanTasteContext, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Fast `A3.representative_member` Actor `BeanTasteContext` + DeepSets tensors from precomputed embeddings."""
        h = self._empty_hist_cache if history is None else history
        n = int(h.n_pairs)
        if n > 0:
            e_m = h.e_mean[self.rep_index]
            w_emb = self.rep_artifact.encode_phi_from_base(h.e_hw[self.rep_index, :n], e_m)
            l_emb = self.rep_artifact.encode_phi_from_base(h.e_hl[self.rep_index, :n], e_m)
            confs = h.hc[:n]
            need_phys = history_encoding_mode not in (HISTORY_ENCODING_LEGACY, HISTORY_ENCODING_DEEPSETS_H3_ONLY)
            if need_phys and (h.w_phys is None or h.l_phys is None):
                raise ValueError("PrecomputedSequenceHistory missing w_phys/l_phys for A3 actor history encoding")
            w_phys = h.w_phys[:n] if h.w_phys is not None else None
            l_phys = h.l_phys[:n] if h.l_phys is not None else None
        else:
            w_emb = np.zeros((0, self.emb_dim), dtype=np.float32)
            l_emb = np.zeros((0, self.emb_dim), dtype=np.float32)
            confs = np.zeros((0,), dtype=np.float32)
            w_phys = np.zeros((0, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float32)
            l_phys = np.zeros((0, HISTORY_PHYS_SUMMARY_DIM), dtype=np.float32)

        b_ctx = build_bean_taste_context_from_embeddings(
            w_emb,
            l_emb,
            confs,
            emb_dim=self.emb_dim,
            dose_in_g=dose_in_g,
            target_yield_hint_g=target_yield_hint_g,
            roast_level_code=roast_level_code,
            style_prior=style_prior,
            history_encoding_mode=history_encoding_mode,
            w_phys=w_phys,
            l_phys=l_phys,
            tried_phys=h.tried_phys,
        )
        hf = hlc = hm = None
        if uses_history_set_encoder(history_encoding_mode):
            hf, hlc, hm = extract_history_pair_tensors_from_embeddings(
                w_emb,
                l_emb,
                confs,
                emb_dim=self.emb_dim,
                max_pairs=self.max_hist,
                w_phys=w_phys,
                l_phys=l_phys,
                history_encoding_mode=history_encoding_mode,
            )
        return b_ctx, hf, hlc, hm

    @torch.no_grad()
    def score_batch_steps_lcb(
        self,
        obs_list: Sequence[SequenceShotObservation],
        histories: Sequence[PrecomputedSequenceHistory | None],
        *,
        lcb_beta: float | None = None,
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Batch-score trajectories across all `K_R` ensemble members on GPU.

        Returns `(curve_steps_2hz_list, terminal_bonuses, mean_scores, std_scores, lcb_scores)`
        where for each shot `i`: `sum(curve_steps_2hz_list[i]) + terminal_bonuses[i] == lcb_scores[i]`.
        """
        b = len(obs_list)
        if b == 0:
            z = np.zeros(0, dtype=np.float64)
            return [], z, z, z, z
        beta = self.ensemble.default_lcb_beta if lcb_beta is None else float(lcb_beta)

        ml = max(o.step_count for o in obs_list)
        seq_a = np.zeros((b, ml, self.in_dim), dtype=np.float32)
        mass_a = np.zeros((b, ml), dtype=np.float32)
        len_a = np.zeros(b, dtype=np.int64)
        term_a = np.zeros((b, self.term_dim), dtype=np.float32)
        for i, o in enumerate(obs_list):
            L = o.step_count
            seq_a[i, :L] = o.seq
            mass_a[i, :L] = o.mass
            len_a[i] = L
            term_a[i] = o.term

        h_res = [self._empty_hist_cache if h is None else h for h in histories]
        em_a = np.stack([h.e_mean for h in h_res], axis=1)      # (K_R, B, E)
        hh_a = np.asarray([h.has_hist for h in h_res], dtype=np.float32)
        ehw_a = np.stack([h.e_hw for h in h_res], axis=1)       # (K_R, B, M, E)
        ehl_a = np.stack([h.e_hl for h in h_res], axis=1)       # (K_R, B, M, E)
        hc_a = np.stack([h.hc for h in h_res], axis=0)          # (B, M)
        hm_a = np.stack([h.hm for h in h_res], axis=0)          # (B, M)

        sq_t = torch.from_numpy(seq_a).to(self.device)
        mw_t = torch.from_numpy(mass_a).to(self.device)
        ln_t = torch.from_numpy(len_a).to(self.device)
        tm_t = torch.from_numpy(term_a).to(self.device)
        hh_t = torch.from_numpy(hh_a).to(self.device)
        hc_t = torch.from_numpy(hc_a).to(self.device)
        hm_t = torch.from_numpy(hm_a).to(self.device)
        hg_t = torch.zeros_like(hm_t)

        t_idx = torch.arange(ml, device=self.device).unsqueeze(0)
        valid = (t_idx < ln_t.unsqueeze(1)).to(torch.float32)
        m_valid = mw_t * valid
        m_norm = m_valid / m_valid.sum(dim=1, keepdim=True).clamp_min(1e-5)  # (B, ml)

        member_totals = np.zeros((self.k_ens, b), dtype=np.float64)
        mean_curve_steps = np.zeros((b, ml), dtype=np.float64)
        mean_term_bonus = np.zeros(b, dtype=np.float64)

        for k_i, m in enumerate(self.models):
            inv_t = 1.0 / self.temps[k_i]
            rc, rt, eq, r_step = m.encode_trajectories(sq_t, mw_t, ln_t, tm_t)
            em_k = torch.from_numpy(em_a[k_i]).to(self.device)
            ehw_k = torch.from_numpy(ehw_a[k_i]).to(self.device)
            ehl_k = torch.from_numpy(ehl_a[k_i]).to(self.device)

            rel_q = torch.where(hh_t.unsqueeze(-1) > 0.5, eq - em_k, torch.zeros_like(eq))
            q_phi = m.phi(eq, rel_q)
            n_h = ehw_k.shape[1]
            e_d = self.emb_dim
            w_phi = m.phi(ehw_k.reshape(b * n_h, e_d), (ehw_k - em_k.unsqueeze(1)).reshape(b * n_h, e_d)).view(b, n_h, e_d)
            l_phi = m.phi(ehl_k.reshape(b * n_h, e_d), (ehl_k - em_k.unsqueeze(1)).reshape(b * n_h, e_d)).view(b, n_h, e_d)

            ls2 = torch.exp(2.0 * torch.clamp(m.log_ls, -1.5, 2.5))
            kw_mat = torch.exp(-((q_phi.unsqueeze(1) - w_phi) ** 2).mean(dim=-1) / ls2)
            kl_mat = torch.exp(-((q_phi.unsqueeze(1) - l_phi) ** 2).mean(dim=-1) / ls2)
            eff_c = hc_t * hm_t
            s_loc = ((kw_mat + kl_mat) * eff_c).sum(dim=-1)
            d_loc = ((kw_mat - kl_mat) * eff_c).sum(dim=-1)
            ps = F.softplus(m.raw_ps) + 0.1
            decay = torch.sigmoid(m.raw_decay)
            kw = F.softplus(m.raw_kw) + 0.1
            denom = s_loc + ps
            prior_scale = 1.0 - decay * (s_loc / denom)
            local_term = kw * (d_loc / denom)

            step_contrib = (prior_scale.unsqueeze(1) * m_norm * r_step * inv_t).cpu().numpy()
            term_contrib = ((prior_scale * rt + local_term) * inv_t).cpu().numpy()
            total_k = ((prior_scale * (rc + rt) + local_term) * inv_t).cpu().numpy()

            member_totals[k_i] = total_k
            mean_curve_steps += step_contrib / float(self.k_ens)
            mean_term_bonus += term_contrib / float(self.k_ens)

        mean_scores = np.mean(member_totals, axis=0)
        std_scores = np.std(member_totals, axis=0)
        lcb_scores = mean_scores - beta * std_scores
        terminal_bonuses = mean_term_bonus - beta * std_scores
        curve_list = [mean_curve_steps[i, : int(len_a[i])].copy() for i in range(b)]
        return curve_list, terminal_bonuses, mean_scores, std_scores, lcb_scores
