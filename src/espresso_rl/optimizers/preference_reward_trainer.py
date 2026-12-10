from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from espresso_rl.domain.preference_reward import (
    REWARD_FEATURE_DIM,
    REWARD_FEATURE_NAMES,
    BeanPreferencePair,
    PreferenceRewardArtifact,
    PreferenceRewardEvalMetrics,
    RatedPreferenceShot,
    compute_robust_feature_stats,
    standardize_reward_features,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import resolve_torch_device


NUISANCE_MODE_NONE = "none"
NUISANCE_MODE_PERMEABILITY = "permeability"
NUISANCE_MODE_FULL_HYDRAULIC = "full_hydraulic"
VALID_NUISANCE_MODES = (
    NUISANCE_MODE_NONE,
    NUISANCE_MODE_PERMEABILITY,
    NUISANCE_MODE_FULL_HYDRAULIC,
)
_PERMEABILITY_NUISANCE_INDICES: tuple[int, ...] = (1, 14, 15)  # dose_g, mean_conductance, peak_conductance
_FULL_HYDRAULIC_NUISANCE_INDICES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 14, 15)


def nuisance_indices_for_mode(mode: str) -> tuple[int, ...]:
    parsed = str(mode).strip().lower()
    if parsed == NUISANCE_MODE_NONE:
        return ()
    if parsed == NUISANCE_MODE_PERMEABILITY:
        return _PERMEABILITY_NUISANCE_INDICES
    if parsed == NUISANCE_MODE_FULL_HYDRAULIC:
        return _FULL_HYDRAULIC_NUISANCE_INDICES
    raise ValueError(f"unsupported nuisance_mode {mode!r}; expected one of {VALID_NUISANCE_MODES}")


@dataclass(frozen=True)
class PreferenceRewardConfig:
    """Hyperparameters for H3 History-Conditioned Neural-Kernel Preference GP training."""

    hidden_dim: int = 64
    emb_dim: int = 32
    dropout: float = 0.15
    max_history_pairs: int = 10
    epochs: int = 60
    batch_size: int = 512
    learning_rate: float = 3e-3
    weight_decay: float = 3e-2
    cv_folds: int = 5
    user_cap_pairs: float = 25.0
    masked_feature_names: tuple[str, ...] = ("pressure_tracking_error_bar",)
    use_local_override: bool = True
    use_interaction_prior: bool = True
    interaction_hidden_dim: int = 32
    nuisance_mode: str = NUISANCE_MODE_PERMEABILITY
    use_hist_grind_weight: bool = True
    device: str = "auto"
    seed: int = 17

    def __post_init__(self) -> None:
        if self.hidden_dim < 8 or self.hidden_dim > 256:
            raise ValueError("hidden_dim must be in [8, 256]")
        if self.emb_dim < 4 or self.emb_dim > 128:
            raise ValueError("emb_dim must be in [4, 128]")
        if self.interaction_hidden_dim < 4 or self.interaction_hidden_dim > 256:
            raise ValueError("interaction_hidden_dim must be in [4, 256]")
        nuisance_indices_for_mode(self.nuisance_mode)
        if not math.isfinite(self.dropout) or not (0.0 <= self.dropout <= 0.5):
            raise ValueError("dropout must be in [0.0, 0.5]")
        if self.max_history_pairs < 1 or self.max_history_pairs > 50:
            raise ValueError("max_history_pairs must be in [1, 50]")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not math.isfinite(self.learning_rate) or not (0.0 < self.learning_rate <= 1.0):
            raise ValueError("learning_rate must be in (0, 1]")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("weight_decay must be finite and >= 0")
        if self.cv_folds < 2 or self.cv_folds > 10:
            raise ValueError("cv_folds must be in [2, 10]")
        if not math.isfinite(self.user_cap_pairs) or self.user_cap_pairs <= 0.0:
            raise ValueError("user_cap_pairs must be > 0")
        for fname in self.masked_feature_names:
            if fname not in REWARD_FEATURE_NAMES:
                raise ValueError(f"unknown masked_feature_name: {fname!r}")
        dev = (self.device or "").strip().lower()
        if dev not in {"cpu", "cuda", "auto"} and not dev.startswith("cuda:"):
            raise ValueError(f"unsupported device: {self.device!r}")


class NeuralKernelPreferenceGP(nn.Module):
    """H3: History-Conditioned Neural-Kernel Preference GP reward model R_psi(tau | H_bean).

    Combines a universal quality prior `g_psi(x, x - x_mean_bean)` (diagonal quadratic + optional
    compact nonlinear residual interaction MLP `g_int(x)`) with a learned isotropic RBF kernel vote
    over the bean's prior winning vs. losing shots in metric space `phi_psi`.

    During offline training, an optional strictly-antisymmetric grind/dose nuisance head absorbs
    grind-change variance on pairs where grind moved, then is dropped cleanly at artifact export so
    the deployed reward `S_actor` stays pure and deconfounded.
    """

    def __init__(
        self,
        feature_dim: int = REWARD_FEATURE_DIM,
        hidden_dim: int = 64,
        emb_dim: int = 32,
        dropout: float = 0.15,
        masked_feature_indices: Sequence[int] = (),
        use_local_override: bool = True,
        use_interaction_prior: bool = False,
        interaction_hidden_dim: int = 32,
        nuisance_mode: str = NUISANCE_MODE_NONE,
        use_hist_grind_weight: bool = False,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.emb_dim = emb_dim
        self.use_local_override = bool(use_local_override)
        self.use_interaction_prior = bool(use_interaction_prior)
        self.interaction_hidden_dim = int(interaction_hidden_dim)
        self.nuisance_indices = nuisance_indices_for_mode(nuisance_mode)
        self.use_nuisance = len(self.nuisance_indices) > 0
        self.use_hist_grind_weight = bool(use_hist_grind_weight)
        mask = torch.ones(feature_dim, dtype=torch.float32)
        for idx in masked_feature_indices:
            if not (0 <= int(idx) < feature_dim):
                raise ValueError(f"masked feature index out of range: {idx}")
            mask[int(idx)] = 0.0
        self.register_buffer("feature_mask", mask)
        self.g_lin = nn.Parameter(torch.zeros(feature_dim))
        self.g_quad = nn.Parameter(torch.zeros(feature_dim))
        self.g_rel_quad = nn.Parameter(torch.zeros(feature_dim))
        if self.use_interaction_prior:
            self.g_int: nn.Sequential | None = nn.Sequential(
                nn.Linear(feature_dim, self.interaction_hidden_dim),
                nn.LayerNorm(self.interaction_hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(self.interaction_hidden_dim, 1),
            )
            # Zero-init output layer so training starts cleanly from the diagonal quadratic prior.
            nn.init.zeros_(self.g_int[-1].weight)
            nn.init.zeros_(self.g_int[-1].bias)
        else:
            self.g_int = None

        if self.use_nuisance:
            nd = len(self.nuisance_indices)
            self.register_buffer("nuis_idx_t", torch.tensor(self.nuisance_indices, dtype=torch.long))
            self.r_grind: nn.Sequential | None = nn.Sequential(
                nn.Linear(nd, 16),
                nn.LayerNorm(16),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(16, 1),
            )
            self.w_du = nn.Parameter(torch.tensor(0.0))
            self.w_ddose = nn.Parameter(torch.tensor(0.0))
        else:
            self.r_grind = None
            self.w_du = None
            self.w_ddose = None

        self.phi = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.log_lengthscale = nn.Parameter(torch.tensor(0.5))
        self.kernel_weight = nn.Parameter(torch.tensor(1.0))
        self.raw_prior_strength = nn.Parameter(torch.tensor(0.0))
        self.raw_local_prior_decay = nn.Parameter(torch.tensor(0.0))
        self.raw_hist_grind_w = nn.Parameter(torch.tensor(0.0))

    def effective_prior_strength(self) -> torch.Tensor:
        return F.softplus(self.raw_prior_strength) + 0.05

    def effective_local_prior_decay(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_local_prior_decay)

    def effective_hist_grind_weight(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_hist_grind_w)

    def _prior_score(self, x_m: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        g_val = (
            (x_m * self.g_lin).sum(dim=-1)
            + ((x_m * x_m) * self.g_quad).sum(dim=-1)
            + ((rel * rel) * self.g_rel_quad).sum(dim=-1)
        )
        if self.g_int is not None:
            g_val = g_val + self.g_int(x_m).squeeze(-1)
        return g_val

    def _combine_prior_and_local(
        self,
        g_val: torch.Tensor,
        q_emb: torch.Tensor,
        w_emb: torch.Tensor,
        l_emb: torch.Tensor,
        h_conf: torch.Tensor,
        h_mask: torch.Tensor,
        h_gchg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ls2 = torch.exp(2.0 * torch.clamp(self.log_lengthscale, -1.5, 2.5))
        d2_w = ((q_emb.unsqueeze(1) - w_emb) ** 2).mean(dim=-1) / ls2
        d2_l = ((q_emb.unsqueeze(1) - l_emb) ** 2).mean(dim=-1) / ls2
        k_w = torch.exp(-d2_w)
        k_l = torch.exp(-d2_l)
        w_m = h_conf * h_mask
        if self.use_hist_grind_weight and h_gchg is not None:
            wg = self.effective_hist_grind_weight()
            w_m = w_m * (1.0 - h_gchg + h_gchg * wg)
        if not self.use_local_override:
            vote = ((k_w - k_l) * w_m).sum(dim=-1) / (h_mask.sum(dim=-1) + 2.0)
            return g_val + self.kernel_weight * vote
        s_loc = ((k_w + k_l) * w_m).sum(dim=-1)
        d_loc = ((k_w - k_l) * w_m).sum(dim=-1)
        lam = self.effective_prior_strength()
        beta = self.effective_local_prior_decay()
        denom = s_loc + lam
        alpha_loc = s_loc / denom
        vote = d_loc / denom
        return (1.0 - beta * alpha_loc) * g_val + self.kernel_weight * vote

    def score_batch(
        self,
        x: torch.Tensor,
        x_mean_h: torch.Tensor,
        has_h: torch.Tensor,
        h_win: torch.Tensor,
        h_lose: torch.Tensor,
        h_conf: torch.Tensor,
        h_mask: torch.Tensor,
        h_gchg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute unscaled history-conditioned reward R_psi(x | H_bean) for a batch (B, D)."""
        fm = self.feature_mask.view(1, -1)
        x_m = x * fm
        xm_m = x_mean_h * fm
        rel = (x_m - xm_m) * has_h.unsqueeze(-1)
        g_val = self._prior_score(x_m, rel)
        b, l_len, d = h_win.shape
        hw_m = h_win * self.feature_mask.view(1, 1, -1)
        hl_m = h_lose * self.feature_mask.view(1, 1, -1)
        xm_exp = xm_m.unsqueeze(1).expand(b, l_len, d)
        hh_exp = has_h.view(b, 1, 1)
        q_emb = self.phi(torch.cat([x_m, rel], dim=-1))
        w_emb = self.phi(torch.cat([hw_m, (hw_m - xm_exp) * hh_exp], dim=-1))
        l_emb = self.phi(torch.cat([hl_m, (hl_m - xm_exp) * hh_exp], dim=-1))
        return self._combine_prior_and_local(g_val, q_emb, w_emb, l_emb, h_conf, h_mask, h_gchg)

    def forward_logits(
        self,
        xa: torch.Tensor,
        xb: torch.Tensor,
        x_mean_h: torch.Tensor,
        has_h: torch.Tensor,
        h_win: torch.Tensor,
        h_lose: torch.Tensor,
        h_conf: torch.Tensor,
        h_mask: torch.Tensor,
        *,
        h_gchg: torch.Tensor | None = None,
        gchg_q: torch.Tensor | None = None,
        du_ab: torch.Tensor | None = None,
        ddose_ab: torch.Tensor | None = None,
        include_nuisance: bool = False,
    ) -> torch.Tensor:
        fm = self.feature_mask.view(1, -1)
        xa_m = xa * fm
        xb_m = xb * fm
        xm_m = x_mean_h * fm
        rel_a = (xa_m - xm_m) * has_h.unsqueeze(-1)
        rel_b = (xb_m - xm_m) * has_h.unsqueeze(-1)
        ga = self._prior_score(xa_m, rel_a)
        gb = self._prior_score(xb_m, rel_b)

        b, l_len, d = h_win.shape
        hw_m = h_win * self.feature_mask.view(1, 1, -1)
        hl_m = h_lose * self.feature_mask.view(1, 1, -1)
        xm_exp = xm_m.unsqueeze(1).expand(b, l_len, d)
        hh_exp = has_h.view(b, 1, 1)
        ea = self.phi(torch.cat([xa_m, rel_a], dim=-1))
        eb = self.phi(torch.cat([xb_m, rel_b], dim=-1))
        ew = self.phi(torch.cat([hw_m, (hw_m - xm_exp) * hh_exp], dim=-1))
        el = self.phi(torch.cat([hl_m, (hl_m - xm_exp) * hh_exp], dim=-1))

        sa = self._combine_prior_and_local(ga, ea, ew, el, h_conf, h_mask, h_gchg)
        sb = self._combine_prior_and_local(gb, eb, ew, el, h_conf, h_mask, h_gchg)
        logit = sa - sb
        if (
            include_nuisance
            and self.use_nuisance
            and self.r_grind is not None
            and self.w_du is not None
            and self.w_ddose is not None
            and gchg_q is not None
            and du_ab is not None
            and ddose_ab is not None
        ):
            ha = xa_m.index_select(-1, self.nuis_idx_t)
            hb = xb_m.index_select(-1, self.nuis_idx_t)
            nuis_diff = self.r_grind(ha).squeeze(-1) - self.r_grind(hb).squeeze(-1)
            logit = logit + gchg_q * (nuis_diff + self.w_du * du_ab) + self.w_ddose * ddose_ab
        return logit

    def to_artifact(
        self,
        *,
        feature_median: np.ndarray,
        feature_scale: np.ndarray,
        temperature: float,
        max_history_pairs: int,
        training_shot_count: int,
        training_pair_count: int,
        training_user_count: int,
    ) -> PreferenceRewardArtifact:
        fc1 = self.phi[0]
        ln = self.phi[1]
        fc2 = self.phi[4]
        assert isinstance(fc1, nn.Linear) and isinstance(ln, nn.LayerNorm) and isinstance(fc2, nn.Linear)
        mask_np = self.feature_mask.detach().cpu().numpy().astype(np.float64)
        mask_2d = np.concatenate([mask_np, mask_np], axis=0)[None, :]
        g_lin_exp = self.g_lin.detach().cpu().numpy().astype(np.float64) * mask_np
        g_quad_exp = self.g_quad.detach().cpu().numpy().astype(np.float64) * mask_np
        g_rel_exp = self.g_rel_quad.detach().cpu().numpy().astype(np.float64) * mask_np
        fc1_w_exp = fc1.weight.detach().cpu().numpy().astype(np.float64) * mask_2d

        g_int_fc1_w = g_int_fc1_b = g_int_ln_w = g_int_ln_b = g_int_fc2_w = None
        g_int_fc2_b: float | None = None
        if self.g_int is not None:
            ifc1 = self.g_int[0]
            iln = self.g_int[1]
            ifc2 = self.g_int[4]
            assert isinstance(ifc1, nn.Linear) and isinstance(iln, nn.LayerNorm) and isinstance(ifc2, nn.Linear)
            iw1_exp = ifc1.weight.detach().cpu().numpy().astype(np.float64) * mask_np[None, :]
            g_int_fc1_w = tuple(tuple(float(x) for x in row) for row in iw1_exp)
            g_int_fc1_b = tuple(float(v) for v in ifc1.bias.detach().cpu().numpy())
            g_int_ln_w = tuple(float(v) for v in iln.weight.detach().cpu().numpy())
            g_int_ln_b = tuple(float(v) for v in iln.bias.detach().cpu().numpy())
            g_int_fc2_w = tuple(float(v) for v in ifc2.weight.detach().cpu().numpy().reshape(-1))
            g_int_fc2_b = float(ifc2.bias.detach().cpu().numpy().reshape(-1)[0])

        return PreferenceRewardArtifact(
            feature_median=tuple(float(v) for v in np.asarray(feature_median, dtype=np.float64)),
            feature_scale=tuple(float(v) for v in np.asarray(feature_scale, dtype=np.float64)),
            g_lin=tuple(float(v) for v in g_lin_exp),
            g_quad=tuple(float(v) for v in g_quad_exp),
            g_rel_quad=tuple(float(v) for v in g_rel_exp),
            phi_fc1_weight=tuple(tuple(float(x) for x in row) for row in fc1_w_exp),
            phi_fc1_bias=tuple(float(v) for v in fc1.bias.detach().cpu().numpy()),
            phi_ln_weight=tuple(float(v) for v in ln.weight.detach().cpu().numpy()),
            phi_ln_bias=tuple(float(v) for v in ln.bias.detach().cpu().numpy()),
            phi_fc2_weight=tuple(tuple(float(x) for x in row) for row in fc2.weight.detach().cpu().numpy()),
            phi_fc2_bias=tuple(float(v) for v in fc2.bias.detach().cpu().numpy()),
            log_lengthscale=float(self.log_lengthscale.detach().cpu().item()),
            kernel_weight=float(self.kernel_weight.detach().cpu().item()),
            temperature=float(temperature),
            max_history_pairs=int(max_history_pairs),
            training_shot_count=int(training_shot_count),
            training_pair_count=int(training_pair_count),
            training_user_count=int(training_user_count),
            use_local_override=bool(self.use_local_override),
            prior_strength=float(self.effective_prior_strength().detach().cpu().item()),
            local_prior_decay=float(self.effective_local_prior_decay().detach().cpu().item()),
            g_int_fc1_weight=g_int_fc1_w,
            g_int_fc1_bias=g_int_fc1_b,
            g_int_ln_weight=g_int_ln_w,
            g_int_ln_bias=g_int_ln_b,
            g_int_fc2_weight=g_int_fc2_w,
            g_int_fc2_bias=g_int_fc2_b,
        )

    @classmethod
    def from_artifact(
        cls,
        artifact: PreferenceRewardArtifact,
        *,
        device: str = "cpu",
    ) -> "NeuralKernelPreferenceGP":
        model = cls(
            feature_dim=REWARD_FEATURE_DIM,
            hidden_dim=artifact.hidden_dim,
            emb_dim=artifact.emb_dim,
            dropout=0.0,
            use_local_override=artifact.use_local_override,
            use_interaction_prior=artifact.has_interaction_prior,
            interaction_hidden_dim=max(4, artifact.interaction_hidden_dim) if artifact.has_interaction_prior else 32,
            nuisance_mode=NUISANCE_MODE_NONE,
            use_hist_grind_weight=False,
        )
        fc1 = model.phi[0]
        ln = model.phi[1]
        fc2 = model.phi[4]
        assert isinstance(fc1, nn.Linear) and isinstance(ln, nn.LayerNorm) and isinstance(fc2, nn.Linear)
        with torch.no_grad():
            model.g_lin.copy_(torch.tensor(artifact.g_lin, dtype=torch.float32))
            model.g_quad.copy_(torch.tensor(artifact.g_quad, dtype=torch.float32))
            model.g_rel_quad.copy_(torch.tensor(artifact.g_rel_quad, dtype=torch.float32))
            fc1.weight.copy_(torch.tensor(artifact.phi_fc1_weight, dtype=torch.float32))
            fc1.bias.copy_(torch.tensor(artifact.phi_fc1_bias, dtype=torch.float32))
            ln.weight.copy_(torch.tensor(artifact.phi_ln_weight, dtype=torch.float32))
            ln.bias.copy_(torch.tensor(artifact.phi_ln_bias, dtype=torch.float32))
            fc2.weight.copy_(torch.tensor(artifact.phi_fc2_weight, dtype=torch.float32))
            fc2.bias.copy_(torch.tensor(artifact.phi_fc2_bias, dtype=torch.float32))
            if model.g_int is not None and artifact.has_interaction_prior:
                ifc1 = model.g_int[0]
                iln = model.g_int[1]
                ifc2 = model.g_int[4]
                assert isinstance(ifc1, nn.Linear) and isinstance(iln, nn.LayerNorm) and isinstance(ifc2, nn.Linear)
                ifc1.weight.copy_(torch.tensor(artifact.g_int_fc1_weight, dtype=torch.float32))
                ifc1.bias.copy_(torch.tensor(artifact.g_int_fc1_bias, dtype=torch.float32))
                iln.weight.copy_(torch.tensor(artifact.g_int_ln_weight, dtype=torch.float32))
                iln.bias.copy_(torch.tensor(artifact.g_int_ln_bias, dtype=torch.float32))
                ifc2.weight.copy_(torch.tensor(artifact.g_int_fc2_weight, dtype=torch.float32).view(1, -1))
                ifc2.bias.fill_(float(artifact.g_int_fc2_bias or 0.0))
            model.log_lengthscale.fill_(artifact.log_lengthscale)
            model.kernel_weight.fill_(artifact.kernel_weight)
            sp_target = max(float(artifact.prior_strength) - 0.05, 1e-5)
            raw_ps = math.log(math.expm1(sp_target)) if sp_target < 30.0 else sp_target
            model.raw_prior_strength.fill_(raw_ps)
            beta_c = min(max(float(artifact.local_prior_decay), 1e-6), 1.0 - 1e-6)
            model.raw_local_prior_decay.fill_(math.log(beta_c / (1.0 - beta_c)))
        model.to(resolve_torch_device(device))
        model.eval()
        return model


@dataclass(frozen=True)
class StrictCausalDataset:
    """Strictly causal, zero-shot-overlap preference queries indexed into a raw 22D shot matrix."""

    raw_features: np.ndarray            # (S, 22) float32
    shot_user_idx: np.ndarray           # (S,) int64
    user_ids: tuple[str, ...]
    query_a_idx: np.ndarray             # (Q,) int64
    query_b_idx: np.ndarray             # (Q,) int64
    query_y: np.ndarray                 # (Q,) float32 in {0.0, 1.0}
    query_z_margin: np.ndarray          # (Q,) float32
    query_trust: np.ndarray             # (Q,) float32
    query_user_idx: np.ndarray          # (Q,) int64
    query_hist_len: np.ndarray          # (Q,) int32
    hist_win_idx: np.ndarray            # (Q, L) int64 (-1 where masked)
    hist_lose_idx: np.ndarray           # (Q, L) int64 (-1 where masked)
    hist_conf: np.ndarray               # (Q, L) float32
    hist_mask: np.ndarray               # (Q, L) float32
    prior_shot_indices: tuple[tuple[int, ...], ...]
    query_grind_obs: np.ndarray | None = None    # (Q,) uint8
    query_grind_changed: np.ndarray | None = None  # (Q,) uint8
    query_du_ab: np.ndarray | None = None        # (Q,) float32 (a - b)
    query_ddose_ab: np.ndarray | None = None     # (Q,) float32 (a - b)
    hist_grind_changed: np.ndarray | None = None # (Q, L) float32 (0=same, 1=changed, 0.5=unknown)


def build_strict_causal_dataset(
    shots: Sequence[RatedPreferenceShot],
    pairs: Sequence[BeanPreferencePair],
    *,
    max_history_pairs: int = 10,
    seed: int = 17,
) -> StrictCausalDataset:
    """Build strictly causal, zero-shot-overlap pairwise preference queries.

    Zero-trust invariants enforced:
    - Shots marked `excluded=True` are dropped and never appear as queries or history.
    - Ties (`label == 0`) and pairs referencing missing/excluded shots are dropped.
    - For every query `(cur_new, cur_anc)`, history `H` contains ONLY strictly earlier pairs
      (`prev.timestamp < cur.timestamp`) on the same `(user_id, bean_session_key)` whose shots
      have ZERO overlap with `{cur_new, cur_anc}` (eliminating anchor-lookup leakage).
    """
    valid_shots: dict[str, RatedPreferenceShot] = {}
    for s in shots:
        if s.excluded:
            continue
        existing = valid_shots.get(s.shot_id)
        if existing is None or s.trust_weight > existing.trust_weight:
            valid_shots[s.shot_id] = s

    if not valid_shots:
        raise ValueError("no valid non-excluded shots available")

    ordered_shot_ids = sorted(valid_shots.keys())
    shot_id_to_idx = {sid: i for i, sid in enumerate(ordered_shot_ids)}
    raw_features = np.stack([valid_shots[sid].features.as_array() for sid in ordered_shot_ids], axis=0).astype(np.float32)

    users_sorted = sorted({valid_shots[sid].user_id for sid in ordered_shot_ids})
    user_to_idx = {u: i for i, u in enumerate(users_sorted)}
    shot_user_idx = np.asarray([user_to_idx[valid_shots[sid].user_id] for sid in ordered_shot_ids], dtype=np.int64)

    # Deduplicate decisive pairs keeping highest trust_weight.
    dedup_pairs: dict[str, BeanPreferencePair] = {}
    for p in pairs:
        if p.label == 0:
            continue
        if p.new_shot_id not in shot_id_to_idx or p.anchor_shot_id not in shot_id_to_idx:
            continue
        existing_p = dedup_pairs.get(p.pair_id)
        if existing_p is None or p.trust_weight > existing_p.trust_weight:
            dedup_pairs[p.pair_id] = p

    if not dedup_pairs:
        raise ValueError("no valid decisive preference pairs available")

    by_bean: dict[tuple[str, str], list[BeanPreferencePair]] = defaultdict(list)
    for pid in sorted(dedup_pairs.keys()):
        p = dedup_pairs[pid]
        by_bean[(p.user_id, p.bean_session_key)].append(p)

    rng = np.random.default_rng(seed)
    q_a: list[int] = []
    q_b: list[int] = []
    q_y: list[float] = []
    q_z: list[float] = []
    q_tw: list[float] = []
    q_u: list[int] = []
    q_hlen: list[int] = []
    q_gobs: list[int] = []
    q_gchg: list[int] = []
    q_du_ab: list[float] = []
    q_ddose_ab: list[float] = []
    h_w_list: list[np.ndarray] = []
    h_l_list: list[np.ndarray] = []
    h_c_list: list[np.ndarray] = []
    h_m_list: list[np.ndarray] = []
    h_g_list: list[np.ndarray] = []
    prior_shots_all: list[tuple[int, ...]] = []

    for bean_key in sorted(by_bean.keys()):
        grp = sorted(
            by_bean[bean_key],
            key=lambda p: (p.timestamp, p.new_shot_id, p.anchor_shot_id, p.pair_id),
        )
        for pos, cur in enumerate(grp):
            cur_new = shot_id_to_idx[cur.new_shot_id]
            cur_anc = shot_id_to_idx[cur.anchor_shot_id]
            cur_ts = cur.timestamp

            past_pairs: list[BeanPreferencePair] = []
            past_shots_set: set[int] = set()
            for prev in grp[:pos]:
                if prev.timestamp >= cur_ts:
                    continue
                pn = shot_id_to_idx[prev.new_shot_id]
                pa = shot_id_to_idx[prev.anchor_shot_id]
                if pn in (cur_new, cur_anc) or pa in (cur_new, cur_anc):
                    continue
                past_pairs.append(prev)
                past_shots_set.add(pn)
                past_shots_set.add(pa)

            recent = past_pairs[-max_history_pairs:]
            flip = bool(rng.random() < 0.5)
            ia = cur_anc if flip else cur_new
            ib = cur_new if flip else cur_anc
            raw_y = 1.0 if cur.label == 1 else 0.0
            y_val = (1.0 - raw_y) if flip else raw_y
            du_ab = (-cur.delta_u_grind if flip else cur.delta_u_grind) if cur.grind_observed else 0.0
            dd_ab = -cur.delta_dose_g if flip else cur.delta_dose_g

            hw = np.full(max_history_pairs, -1, dtype=np.int64)
            hl = np.full(max_history_pairs, -1, dtype=np.int64)
            hc = np.zeros(max_history_pairs, dtype=np.float32)
            hm = np.zeros(max_history_pairs, dtype=np.float32)
            hg = np.zeros(max_history_pairs, dtype=np.float32)
            for k_idx, prev in enumerate(recent):
                pn = shot_id_to_idx[prev.new_shot_id]
                pa = shot_id_to_idx[prev.anchor_shot_id]
                hw[k_idx] = pn if prev.label == 1 else pa
                hl[k_idx] = pa if prev.label == 1 else pn
                hc[k_idx] = min(1.5, float(prev.z_margin) / 1.5)
                hm[k_idx] = 1.0
                hg[k_idx] = (1.0 if prev.grind_changed else 0.0) if prev.grind_observed else 0.5

            q_a.append(ia)
            q_b.append(ib)
            q_y.append(y_val)
            q_z.append(float(cur.z_margin))
            q_tw.append(float(cur.trust_weight))
            q_u.append(user_to_idx[cur.user_id])
            q_hlen.append(len(recent))
            q_gobs.append(1 if cur.grind_observed else 0)
            q_gchg.append(1 if cur.grind_changed else 0)
            q_du_ab.append(float(du_ab))
            q_ddose_ab.append(float(dd_ab))
            h_w_list.append(hw)
            h_l_list.append(hl)
            h_c_list.append(hc)
            h_m_list.append(hm)
            h_g_list.append(hg)
            prior_shots_all.append(tuple(sorted(past_shots_set)))

    return StrictCausalDataset(
        raw_features=raw_features,
        shot_user_idx=shot_user_idx,
        user_ids=tuple(users_sorted),
        query_a_idx=np.asarray(q_a, dtype=np.int64),
        query_b_idx=np.asarray(q_b, dtype=np.int64),
        query_y=np.asarray(q_y, dtype=np.float32),
        query_z_margin=np.asarray(q_z, dtype=np.float32),
        query_trust=np.asarray(q_tw, dtype=np.float32),
        query_user_idx=np.asarray(q_u, dtype=np.int64),
        query_hist_len=np.asarray(q_hlen, dtype=np.int32),
        hist_win_idx=np.stack(h_w_list, axis=0),
        hist_lose_idx=np.stack(h_l_list, axis=0),
        hist_conf=np.stack(h_c_list, axis=0),
        hist_mask=np.stack(h_m_list, axis=0),
        prior_shot_indices=tuple(prior_shots_all),
        query_grind_obs=np.asarray(q_gobs, dtype=np.uint8),
        query_grind_changed=np.asarray(q_gchg, dtype=np.uint8),
        query_du_ab=np.asarray(q_du_ab, dtype=np.float32),
        query_ddose_ab=np.asarray(q_ddose_ab, dtype=np.float32),
        hist_grind_changed=np.stack(h_g_list, axis=0),
    )


def _calibrate_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    best_t, best_nll = 1.0, float("inf")
    for t in np.geomspace(0.25, 6.0, 48):
        p = 1.0 / (1.0 + np.exp(-np.clip(logits / t, -20.0, 20.0)))
        nll = float(-np.mean(y_true * np.log(p + 1e-6) + (1.0 - y_true) * np.log(1.0 - p + 1e-6)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def _build_standardized_query_tensors(
    dataset: StrictCausalDataset,
    x_std: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    q_n = len(indices)
    l_len = dataset.hist_win_idx.shape[1]
    d = REWARD_FEATURE_DIM

    xa = x_std[dataset.query_a_idx[indices]]
    xb = x_std[dataset.query_b_idx[indices]]
    y = dataset.query_y[indices]

    x_mean = np.zeros((q_n, d), dtype=np.float32)
    has_h = np.zeros((q_n,), dtype=np.float32)
    h_win = np.zeros((q_n, l_len, d), dtype=np.float32)
    h_lose = np.zeros((q_n, l_len, d), dtype=np.float32)
    h_conf = dataset.hist_conf[indices]
    h_mask = dataset.hist_mask[indices]
    if dataset.hist_grind_changed is not None:
        h_gchg = dataset.hist_grind_changed[indices]
    else:
        h_gchg = np.full((q_n, l_len), 0.5, dtype=np.float32)
    if dataset.query_grind_obs is not None and dataset.query_grind_changed is not None:
        gchg_q = (dataset.query_grind_obs[indices] * dataset.query_grind_changed[indices]).astype(np.float32)
    else:
        gchg_q = np.zeros((q_n,), dtype=np.float32)
    du_ab = (
        dataset.query_du_ab[indices].astype(np.float32)
        if dataset.query_du_ab is not None
        else np.zeros((q_n,), dtype=np.float32)
    )
    ddose_ab = (
        np.clip(dataset.query_ddose_ab[indices] / 2.0, -3.0, 3.0).astype(np.float32)
        if dataset.query_ddose_ab is not None
        else np.zeros((q_n,), dtype=np.float32)
    )

    for loc, q_idx in enumerate(indices):
        ps = dataset.prior_shot_indices[int(q_idx)]
        if ps:
            x_mean[loc] = np.mean(x_std[list(ps)], axis=0)
            has_h[loc] = 1.0
        hw_i = dataset.hist_win_idx[int(q_idx)]
        hl_i = dataset.hist_lose_idx[int(q_idx)]
        valid = hw_i >= 0
        if np.any(valid):
            h_win[loc, valid] = x_std[hw_i[valid]]
            h_lose[loc, valid] = x_std[hl_i[valid]]

    return (
        torch.from_numpy(xa).to(device),
        torch.from_numpy(xb).to(device),
        torch.from_numpy(y).to(device),
        torch.from_numpy(x_mean).to(device),
        torch.from_numpy(has_h).to(device),
        torch.from_numpy(h_win).to(device),
        torch.from_numpy(h_lose).to(device),
        torch.from_numpy(h_conf).to(device),
        torch.from_numpy(h_mask).to(device),
        torch.from_numpy(h_gchg).to(device),
        torch.from_numpy(gchg_q).to(device),
        torch.from_numpy(du_ab).to(device),
        torch.from_numpy(ddose_ab).to(device),
    )


def _compute_sample_weights(dataset: StrictCausalDataset, indices: np.ndarray, user_cap_pairs: float) -> np.ndarray:
    u_slice = dataset.query_user_idx[indices]
    counts = Counter(u_slice.tolist())
    user_w = np.asarray([min(1.0, user_cap_pairs / max(counts[int(u)], 1)) for u in u_slice], dtype=np.float32)
    z_w = np.clip(dataset.query_z_margin[indices] / 1.5, 0.35, 1.5).astype(np.float32)
    trust_w = dataset.query_trust[indices].astype(np.float32)
    return (user_w * z_w * trust_w).astype(np.float32)


class PreferenceRewardTrainer:
    """Offline trainer & unseen-user cross-validator for the H3 Preference Reward Model."""

    def __init__(self, config: PreferenceRewardConfig | None = None) -> None:
        self.config = config or PreferenceRewardConfig()

    def _fit_single(
        self,
        dataset: StrictCausalDataset,
        x_std: np.ndarray,
        train_indices: np.ndarray,
        *,
        device: torch.device,
        seed: int,
    ) -> NeuralKernelPreferenceGP:
        cfg = self.config
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        xa, xb, y, xm, hh, hw, hl, hc, hm, hg, gq, du, dd = _build_standardized_query_tensors(
            dataset, x_std, train_indices, device
        )
        w = torch.from_numpy(_compute_sample_weights(dataset, train_indices, cfg.user_cap_pairs)).to(device)

        masked_idx = tuple(REWARD_FEATURE_NAMES.index(name) for name in cfg.masked_feature_names)
        model = NeuralKernelPreferenceGP(
            feature_dim=REWARD_FEATURE_DIM,
            hidden_dim=cfg.hidden_dim,
            emb_dim=cfg.emb_dim,
            dropout=cfg.dropout,
            masked_feature_indices=masked_idx,
            use_local_override=cfg.use_local_override,
            use_interaction_prior=cfg.use_interaction_prior,
            interaction_hidden_dim=cfg.interaction_hidden_dim,
            nuisance_mode=cfg.nuisance_mode,
            use_hist_grind_weight=cfg.use_hist_grind_weight,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

        n = len(train_indices)
        bsz = max(1, min(cfg.batch_size, n))
        model.train()
        for _ep in range(cfg.epochs):
            perm = torch.randperm(n, device=device)
            for s in range(0, n, bsz):
                b = perm[s : s + bsz]
                opt.zero_grad(set_to_none=True)
                logits = model.forward_logits(
                    xa[b],
                    xb[b],
                    xm[b],
                    hh[b],
                    hw[b],
                    hl[b],
                    hc[b],
                    hm[b],
                    h_gchg=hg[b],
                    gchg_q=gq[b],
                    du_ab=du[b],
                    ddose_ab=dd[b],
                    include_nuisance=True,
                )
                wb = w[b]
                loss = (F.binary_cross_entropy_with_logits(logits, y[b], reduction="none") * wb).sum() / wb.sum().clamp_min(1e-6)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite H3 preference reward training loss encountered")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

        model.eval()
        return model

    def train_and_evaluate(
        self,
        shots: Sequence[RatedPreferenceShot],
        pairs: Sequence[BeanPreferencePair],
        *,
        progress_callback: Callable[[str], None] | None = None,
    ) -> tuple[PreferenceRewardArtifact, PreferenceRewardEvalMetrics]:
        cfg = self.config
        device = resolve_torch_device(cfg.device)
        dataset = build_strict_causal_dataset(
            shots,
            pairs,
            max_history_pairs=cfg.max_history_pairs,
            seed=cfg.seed,
        )

        q_total = len(dataset.query_y)
        unique_users = sorted(set(dataset.query_user_idx.tolist()))
        n_users = len(unique_users)
        eff_folds = min(cfg.cv_folds, n_users)

        rng = np.random.default_rng(cfg.seed)
        oof_logits = np.zeros(q_total, dtype=np.float64)

        if eff_folds >= 2:
            perm_u = rng.permutation(unique_users)
            u_to_fold = {int(u): idx % eff_folds for idx, u in enumerate(perm_u)}
            q_folds = np.asarray([u_to_fold[int(u)] for u in dataset.query_user_idx], dtype=np.int64)

            for f in range(eff_folds):
                tr_q = np.flatnonzero(q_folds != f)
                va_q = np.flatnonzero(q_folds == f)
                if len(tr_q) == 0 or len(va_q) == 0:
                    continue
                tr_users = set(dataset.query_user_idx[tr_q].tolist())
                tr_shot_mask = np.isin(dataset.shot_user_idx, list(tr_users))
                med_f, sc_f = compute_robust_feature_stats(dataset.raw_features[tr_shot_mask])
                x_std_f = standardize_reward_features(dataset.raw_features, med_f, sc_f)

                model_f = self._fit_single(dataset, x_std_f, tr_q, device=device, seed=cfg.seed + f)
                xa_v, xb_v, _y_v, xm_v, hh_v, hw_v, hl_v, hc_v, hm_v, _hg_v, _gq_v, _du_v, _dd_v = (
                    _build_standardized_query_tensors(dataset, x_std_f, va_q, device)
                )
                with torch.no_grad():
                    preds: list[np.ndarray] = []
                    for s in range(0, len(va_q), 1024):
                        e = s + 1024
                        # Evaluate the exported actor-time reward S_actor (include_nuisance=False, no runtime grind flag).
                        preds.append(
                            model_f.forward_logits(
                                xa_v[s:e],
                                xb_v[s:e],
                                xm_v[s:e],
                                hh_v[s:e],
                                hw_v[s:e],
                                hl_v[s:e],
                                hc_v[s:e],
                                hm_v[s:e],
                                include_nuisance=False,
                            )
                            .cpu()
                            .numpy()
                        )
                    oof_logits[va_q] = np.concatenate(preds)
                if progress_callback is not None:
                    fold_acc = float(np.mean((oof_logits[va_q] > 0.0) == (dataset.query_y[va_q] > 0.5)))
                    progress_callback(f"[cv fold {f + 1}/{eff_folds}] unseen_users={len(set(dataset.query_user_idx[va_q].tolist()))} queries={len(va_q)} acc={100.0 * fold_acc:.1f}%")
        else:
            # Degenerate single-user fallback (e.g. tiny synthetic test): fit on all pairs.
            med_all_tmp, sc_all_tmp = compute_robust_feature_stats(dataset.raw_features)
            x_std_tmp = standardize_reward_features(dataset.raw_features, med_all_tmp, sc_all_tmp)
            all_q = np.arange(q_total, dtype=np.int64)
            model_tmp = self._fit_single(dataset, x_std_tmp, all_q, device=device, seed=cfg.seed)
            xa_v, xb_v, _y_v, xm_v, hh_v, hw_v, hl_v, hc_v, hm_v, _hg_v, _gq_v, _du_v, _dd_v = (
                _build_standardized_query_tensors(dataset, x_std_tmp, all_q, device)
            )
            with torch.no_grad():
                oof_logits = model_tmp.forward_logits(
                    xa_v, xb_v, xm_v, hh_v, hw_v, hl_v, hc_v, hm_v, include_nuisance=False
                ).cpu().numpy()

        temperature = _calibrate_temperature(oof_logits, dataset.query_y)
        cal_logits = oof_logits / temperature

        # Compute global standardized distance for high-contrast metric reporting.
        med_all, sc_all = compute_robust_feature_stats(dataset.raw_features)
        x_std_all = standardize_reward_features(dataset.raw_features, med_all, sc_all)
        dn = np.linalg.norm(x_std_all[dataset.query_a_idx] - x_std_all[dataset.query_b_idx], axis=-1)
        med_dn = float(np.median(dn))

        def _nll(mask: np.ndarray) -> float | None:
            if not np.any(mask):
                return None
            p = 1.0 / (1.0 + np.exp(-np.clip(cal_logits[mask], -20.0, 20.0)))
            y_m = dataset.query_y[mask]
            return float(-np.mean(y_m * np.log(p + 1e-6) + (1.0 - y_m) * np.log(1.0 - p + 1e-6)))

        def _acc(mask: np.ndarray) -> float | None:
            if not np.any(mask):
                return None
            return float(np.mean((cal_logits[mask] > 0.0) == (dataset.query_y[mask] > 0.5)))

        all_mask = np.ones(q_total, dtype=bool)
        zm = dataset.query_z_margin
        hlen = dataset.query_hist_len
        m_h0 = hlen == 0
        m_h1 = hlen >= 1
        m_h3 = hlen >= 3
        m_h5 = hlen >= 5

        # Cross-profile vs same-profile OOF slices (indices: 9=peak_P, 10=mean_P, 11=decline_P).
        fa_raw = dataset.raw_features[dataset.query_a_idx]
        fb_raw = dataset.raw_features[dataset.query_b_idx]
        dp_pk = np.abs(fa_raw[:, 9] - fb_raw[:, 9])
        dp_mn = np.abs(fa_raw[:, 10] - fb_raw[:, 10])
        dp_dec = np.abs(fa_raw[:, 11] - fb_raw[:, 11])
        m_same_prof = (dp_pk < 0.5) & (dp_mn < 0.5)
        m_cross_prof = (dp_pk >= 1.0) | (dp_mn >= 0.75) | (dp_dec >= 1.0)
        m_cross_h3 = m_cross_prof & m_h3

        metrics = PreferenceRewardEvalMetrics(
            total_queries=q_total,
            unseen_user_count=n_users,
            overall_accuracy=float(_acc(all_mask) or 0.0),
            z12_accuracy=_acc(zm >= 1.2),
            z20_accuracy=_acc(zm >= 2.0),
            high_contrast_accuracy=_acc((zm >= 1.5) & (dn >= med_dn)),
            calibrated_nll=float(_nll(all_mask) or 0.0),
            temperature=temperature,
            hist0_count=int(np.sum(m_h0)),
            hist0_accuracy=_acc(m_h0),
            hist1_count=int(np.sum(m_h1)),
            hist1_accuracy=_acc(m_h1),
            hist3_count=int(np.sum(m_h3)),
            hist3_accuracy=_acc(m_h3),
            hist5_count=int(np.sum(m_h5)),
            hist5_accuracy=_acc(m_h5),
            hist5_z20_accuracy=_acc(m_h5 & (zm >= 2.0)),
            hist5_nll=_nll(m_h5),
            same_profile_count=int(np.sum(m_same_prof)),
            same_profile_accuracy=_acc(m_same_prof),
            cross_profile_count=int(np.sum(m_cross_prof)),
            cross_profile_accuracy=_acc(m_cross_prof),
            cross_profile_z20_accuracy=_acc(m_cross_prof & (zm >= 2.0)),
            cross_profile_nll=_nll(m_cross_prof),
            cross_profile_hist3_count=int(np.sum(m_cross_h3)),
            cross_profile_hist3_accuracy=_acc(m_cross_h3),
            cross_profile_hist3_z20_accuracy=_acc(m_cross_h3 & (zm >= 2.0)),
        )

        # Fit final production H3 artifact across all valid shots & pairs.
        if progress_callback is not None:
            progress_callback(f"[final] fitting H3 artifact on {len(dataset.raw_features)} shots / {q_total} pairs / {n_users} users...")
        final_model = self._fit_single(
            dataset,
            x_std_all,
            np.arange(q_total, dtype=np.int64),
            device=device,
            seed=cfg.seed + 100,
        )
        artifact = final_model.to_artifact(
            feature_median=med_all,
            feature_scale=sc_all,
            temperature=temperature,
            max_history_pairs=cfg.max_history_pairs,
            training_shot_count=len(dataset.raw_features),
            training_pair_count=q_total,
            training_user_count=n_users,
        )
        return artifact, metrics
