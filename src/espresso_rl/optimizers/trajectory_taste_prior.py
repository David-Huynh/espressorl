from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr

from espresso_rl.domain.trajectory_prior import (
    DEFAULT_LOCAL_DECAY_COMPARISONS,
    ETP1_MAX_GOAL_BUCKETS,
    MAX_ABS_LINEAR_WEIGHT,
    MAX_ABS_QUAD_WEIGHT,
    MAX_PRIOR_SCALE,
    STANDARDIZED_FEATURE_CLIP,
    TRAJECTORY_FEATURE_DIM,
    CommunityPreferencePair,
    CommunityTrajectoryShot,
    GoalPriorBucket,
    PriorCrossValidationReport,
    TrajectoryTastePriorArtifact,
    taste_goal_bucket_hash,
)

MAX_COMMUNITY_PAIR_WEIGHT = 0.25


@dataclass(frozen=True)
class TrajectoryPriorTrainingConfig:
    """Zero-trust offline J_taste training & cross-validation gate configuration."""

    sigma_pref: float = 0.25
    jnd_gamma: float = 0.20
    l2_linear: float = 1.5
    l2_quad: float = 3.0
    max_positive_quad: float = 0.25  # Encourage concave sweet-spots; prevent unbounded upward explosions
    min_comparisons: int = 20
    min_distinct_installs: int = 3
    min_custom_bucket_comparisons: int = 12
    min_custom_bucket_installs: int = 2
    max_install_weight_share: float = 0.25
    min_cv_skill_gain_nats: float = 0.015
    min_cv_accuracy: float = 0.54
    max_prior_scale: float = MAX_PRIOR_SCALE
    decay_comparisons: float = DEFAULT_LOCAL_DECAY_COMPARISONS
    max_lbfgs_iters: int = 120


def _standardize_features(
    raw_matrix: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    z = (raw_matrix - mean[None, :]) / scale[None, :]
    return np.clip(z, -STANDARDIZED_FEATURE_CLIP, STANDARDIZED_FEATURE_CLIP)


def _compute_robust_stats(raw_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.median(raw_matrix, axis=0)
    q75 = np.percentile(raw_matrix, 75, axis=0)
    q25 = np.percentile(raw_matrix, 25, axis=0)
    iqr = (q75 - q25) / 1.349
    std = np.std(raw_matrix, axis=0)
    scale = np.where(iqr > 1e-3, iqr, np.where(std > 1e-3, std, 1.0))
    scale = np.maximum(scale, 0.05)
    return med.astype(np.float64), scale.astype(np.float64)


def _cap_install_weights(
    install_ids: Sequence[str],
    raw_weights: np.ndarray,
    max_share: float,
) -> np.ndarray:
    """Cap any single install's aggregate weight share to prevent spam/dominance."""
    w = np.clip(np.asarray(raw_weights, dtype=np.float64), 0.0, MAX_COMMUNITY_PAIR_WEIGHT).copy()
    if len(w) == 0 or float(np.sum(w)) <= 0.0:
        return w
    unique_installs = sorted(set(install_ids))
    if len(unique_installs) <= 1 or max_share >= 1.0:
        return w
    effective_cap = max(max_share, 1.0 / len(unique_installs))
    for _ in range(8):
        total = float(np.sum(w))
        if total <= 0.0:
            break
        changed = False
        for inst in unique_installs:
            mask = np.asarray([iid == inst for iid in install_ids], dtype=bool)
            inst_sum = float(np.sum(w[mask]))
            limit = effective_cap * total
            if inst_sum > limit + 1e-12:
                w[mask] *= limit / inst_sum
                changed = True
        if not changed:
            break
    # Re-scale to keep average weight near original mean so regularization strength is stable.
    mean_raw = float(np.mean(np.clip(raw_weights, 0.0, MAX_COMMUNITY_PAIR_WEIGHT)))
    mean_capped = float(np.mean(w))
    if mean_capped > 1e-12 and mean_raw > 1e-12:
        w *= mean_raw / mean_capped
    return w


def _jnd_nll_and_grad(
    theta: np.ndarray,
    diff_lin: np.ndarray,
    diff_quad: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    cfg: TrajectoryPriorTrainingConfig,
) -> tuple[float, np.ndarray]:
    """Exact trichotomous JND-Probit pairwise negative log-likelihood + L2 penalty & gradient.

    Labels: 0 = new_better, 1 = tie, 2 = anchor_better.
    """
    d = TRAJECTORY_FEATURE_DIM
    w_lin = theta[:d]
    w_quad = theta[d:]

    delta = diff_lin @ w_lin + diff_quad @ w_quad
    inv_sig = 1.0 / max(cfg.sigma_pref, 1e-4)
    gamma = max(cfg.jnd_gamma, 1e-4)

    a = (delta - gamma) * inv_sig
    b = (-delta - gamma) * inv_sig

    nll = 0.0
    d_nll_d_delta = np.zeros_like(delta)

    inv_sqrt_2pi = 0.39894228040143267794
    for c in range(len(labels)):
        wt = float(weights[c])
        if wt <= 0.0:
            continue
        lbl = int(labels[c])
        if lbl == 0:  # NEW_BETTER: Phi(a)
            lp = float(log_ndtr(a[c]))
            p = max(math.exp(lp), 1e-15)
            pdf = inv_sqrt_2pi * math.exp(-0.5 * a[c] * a[c])
            nll -= wt * lp
            d_nll_d_delta[c] = -wt * (pdf / p) * inv_sig
        elif lbl == 2:  # ANCHOR_BETTER: Phi(b)
            lp = float(log_ndtr(b[c]))
            p = max(math.exp(lp), 1e-15)
            pdf = inv_sqrt_2pi * math.exp(-0.5 * b[c] * b[c])
            nll -= wt * lp
            d_nll_d_delta[c] = wt * (pdf / p) * inv_sig
        else:  # TIE: Phi((gamma - delta)/sig) - Phi((-gamma - delta)/sig) = 1 - Phi(a) - Phi(b)
            pa = float(ndtr(a[c]))
            pb = float(ndtr(b[c]))
            p_tie = max(1.0 - pa - pb, 1e-12)
            pdf_a = inv_sqrt_2pi * math.exp(-0.5 * a[c] * a[c])
            pdf_b = inv_sqrt_2pi * math.exp(-0.5 * b[c] * b[c])
            nll -= wt * math.log(p_tie)
            d_p_d_delta = (-pdf_a + pdf_b) * inv_sig
            d_nll_d_delta[c] = -wt * (d_p_d_delta / p_tie)

    reg = 0.5 * cfg.l2_linear * float(np.dot(w_lin, w_lin)) + 0.5 * cfg.l2_quad * float(np.dot(w_quad, w_quad))
    grad_lin = diff_lin.T @ d_nll_d_delta + cfg.l2_linear * w_lin
    grad_quad = diff_quad.T @ d_nll_d_delta + cfg.l2_quad * w_quad
    return float(nll + reg), np.concatenate([grad_lin, grad_quad])


def _pair_log_loss_and_acc(
    theta: np.ndarray,
    diff_lin: np.ndarray,
    diff_quad: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    cfg: TrajectoryPriorTrainingConfig,
) -> tuple[float, float]:
    d = TRAJECTORY_FEATURE_DIM
    delta = diff_lin @ theta[:d] + diff_quad @ theta[d:]
    inv_sig = 1.0 / max(cfg.sigma_pref, 1e-4)
    gamma = max(cfg.jnd_gamma, 1e-4)
    total_w = 0.0
    total_loss = 0.0
    decisive_w = 0.0
    decisive_correct = 0.0
    for c in range(len(labels)):
        wt = float(weights[c])
        if wt <= 0.0:
            continue
        lbl = int(labels[c])
        a = (delta[c] - gamma) * inv_sig
        b = (-delta[c] - gamma) * inv_sig
        if lbl == 0:
            loss = -float(log_ndtr(a))
            decisive_w += wt
            if delta[c] > 0.0:
                decisive_correct += wt
        elif lbl == 2:
            loss = -float(log_ndtr(b))
            decisive_w += wt
            if delta[c] < 0.0:
                decisive_correct += wt
        else:
            p_tie = max(1.0 - float(ndtr(a)) - float(ndtr(b)), 1e-12)
            loss = -math.log(p_tie)
        total_loss += wt * loss
        total_w += wt
    mean_loss = total_loss / max(total_w, 1e-12)
    acc = (decisive_correct / decisive_w) if decisive_w > 1e-12 else 0.5
    return mean_loss, acc


def fit_jnd_trajectory_weights(
    z_new: np.ndarray,
    z_anchor: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    cfg: TrajectoryPriorTrainingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit bounded (linear_w, quad_w) via L-BFGS-B on exact JND-Probit pairwise likelihood."""
    d = TRAJECTORY_FEATURE_DIM
    diff_lin = z_new - z_anchor
    diff_quad = (z_new * z_new) - (z_anchor * z_anchor)
    x0 = np.zeros(2 * d, dtype=np.float64)
    bounds = [(-MAX_ABS_LINEAR_WEIGHT, MAX_ABS_LINEAR_WEIGHT)] * d + [
        (-MAX_ABS_QUAD_WEIGHT, min(cfg.max_positive_quad, MAX_ABS_QUAD_WEIGHT))
    ] * d
    res = minimize(
        _jnd_nll_and_grad,
        x0,
        args=(diff_lin, diff_quad, labels, weights, cfg),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": cfg.max_lbfgs_iters, "ftol": 1e-9},
    )
    theta = np.asarray(res.x, dtype=np.float64)
    if not np.all(np.isfinite(theta)):
        return np.zeros(d, dtype=np.float64), np.zeros(d, dtype=np.float64)
    return theta[:d].copy(), theta[d:].copy()


def _label_to_int(label: str) -> int:
    if label == "new_better":
        return 0
    if label == "anchor_better":
        return 2
    return 1


def _build_pair_arrays(
    pairs: Sequence[CommunityPreferencePair],
    shots_by_id: dict[str, CommunityTrajectoryShot],
    cfg: TrajectoryPriorTrainingConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    x_new_list: list[np.ndarray] = []
    x_anc_list: list[np.ndarray] = []
    labels_list: list[int] = []
    weights_list: list[float] = []
    installs_list: list[str] = []
    profiles_list: list[str] = []

    for pair in pairs:
        if pair.new_shot_id == pair.anchor_shot_id:
            continue
        new_shot = shots_by_id.get(pair.new_shot_id)
        anc_shot = shots_by_id.get(pair.anchor_shot_id)
        if new_shot is None or anc_shot is None:
            continue
        if new_shot.excluded or anc_shot.excluded:
            continue
        if new_shot.install_id != pair.install_id or anc_shot.install_id != pair.install_id:
            continue
        w = min(float(pair.trust_weight), float(new_shot.trust_weight), float(anc_shot.trust_weight), MAX_COMMUNITY_PAIR_WEIGHT)
        if not math.isfinite(w) or w <= 0.0:
            continue
        x_new_list.append(new_shot.features.as_array())
        x_anc_list.append(anc_shot.features.as_array())
        labels_list.append(_label_to_int(pair.label))
        weights_list.append(w)
        installs_list.append(pair.install_id)
        profiles_list.append(new_shot.profile_id or "unknown")

    if not x_new_list:
        empty = np.zeros((0, TRAJECTORY_FEATURE_DIM), dtype=np.float64)
        return empty, empty, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64), [], []

    raw_w = np.asarray(weights_list, dtype=np.float64)
    capped_w = _cap_install_weights(installs_list, raw_w, cfg.max_install_weight_share)
    return (
        np.vstack(x_new_list),
        np.vstack(x_anc_list),
        np.asarray(labels_list, dtype=np.int64),
        capped_w,
        installs_list,
        profiles_list,
    )


def _group_cv_evaluate(
    x_new: np.ndarray,
    x_anc: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    groups: Sequence[str],
    cfg: TrajectoryPriorTrainingConfig,
) -> tuple[float, float, float]:
    """Leave-one-group-out CV returning (mean_cv_loss, null_loss, pairwise_accuracy)."""
    unique_groups = sorted(set(groups))
    if len(unique_groups) < 2:
        zero_theta = np.zeros(2 * TRAJECTORY_FEATURE_DIM, dtype=np.float64)
        null_loss, _ = _pair_log_loss_and_acc(
            zero_theta,
            np.zeros_like(x_new),
            np.zeros_like(x_new),
            labels,
            weights,
            cfg,
        )
        return null_loss, null_loss, 0.5

    total_w = 0.0
    total_cv_loss = 0.0
    total_null_loss = 0.0
    decisive_w = 0.0
    decisive_ok = 0.0
    zero_theta = np.zeros(2 * TRAJECTORY_FEATURE_DIM, dtype=np.float64)

    for g in unique_groups:
        val_mask = np.asarray([grp == g for grp in groups], dtype=bool)
        tr_mask = ~val_mask
        if int(np.sum(tr_mask)) < 2 or int(np.sum(val_mask)) < 1:
            continue
        tr_all = np.vstack([x_new[tr_mask], x_anc[tr_mask]])
        mean, scale = _compute_robust_stats(tr_all)
        z_new_tr = _standardize_features(x_new[tr_mask], mean, scale)
        z_anc_tr = _standardize_features(x_anc[tr_mask], mean, scale)
        w_lin, w_quad = fit_jnd_trajectory_weights(z_new_tr, z_anc_tr, labels[tr_mask], weights[tr_mask], cfg)
        theta = np.concatenate([w_lin, w_quad])

        z_new_va = _standardize_features(x_new[val_mask], mean, scale)
        z_anc_va = _standardize_features(x_anc[val_mask], mean, scale)
        d_lin_va = z_new_va - z_anc_va
        d_quad_va = (z_new_va * z_new_va) - (z_anc_va * z_anc_va)
        fold_w = float(np.sum(weights[val_mask]))
        fold_loss, fold_acc = _pair_log_loss_and_acc(theta, d_lin_va, d_quad_va, labels[val_mask], weights[val_mask], cfg)
        null_loss, _ = _pair_log_loss_and_acc(zero_theta, d_lin_va, d_quad_va, labels[val_mask], weights[val_mask], cfg)

        total_cv_loss += fold_w * fold_loss
        total_null_loss += fold_w * null_loss
        total_w += fold_w

        fold_dec_w = float(np.sum(weights[val_mask][labels[val_mask] != 1]))
        decisive_w += fold_dec_w
        decisive_ok += fold_dec_w * fold_acc

    if total_w <= 1e-12:
        return 1.0, 1.0, 0.5
    return (
        total_cv_loss / total_w,
        total_null_loss / total_w,
        (decisive_ok / decisive_w) if decisive_w > 1e-12 else 0.5,
    )


def train_trajectory_taste_prior(
    shots: Sequence[CommunityTrajectoryShot],
    comparisons: Sequence[CommunityPreferencePair],
    *,
    created_at: int,
    config: TrajectoryPriorTrainingConfig = TrajectoryPriorTrainingConfig(),
) -> TrajectoryTastePriorArtifact:
    """Train and cross-validate a profile-agnostic J_taste trajectory prior artifact.

    Enforces strict zero-trust gates:
    - Excludes shots marked excluded or mismatched install ownership.
    - Caps per-install contribution share.
    - Requires leave-one-install-out CV skill improvement over neutral null before approval.
    - Returns a safe neutral (approved=False, prior_scale=0.0) artifact if the gate fails.
    """
    shots_by_id = {s.shot_id: s for s in shots if not s.excluded}
    x_new, x_anc, labels, weights, installs, profiles = _build_pair_arrays(comparisons, shots_by_id, config)
    total_pairs = len(labels)
    distinct_installs = len(set(installs))
    distinct_profiles = len(set(profiles))

    reasons: list[str] = []
    if total_pairs < config.min_comparisons:
        reasons.append(f"insufficient_comparisons:{total_pairs}<{config.min_comparisons}")
    if distinct_installs < config.min_distinct_installs:
        reasons.append(f"insufficient_installs:{distinct_installs}<{config.min_distinct_installs}")

    if total_pairs == 0:
        report = PriorCrossValidationReport(
            approved=False,
            rejection_reasons=tuple(reasons or ["no_valid_pairs"]),
            total_comparisons=0,
            distinct_installs=0,
            distinct_profiles=0,
            mean_cv_log_loss=0.0,
            null_log_loss=0.0,
            skill_gain_nats=0.0,
            pairwise_accuracy=0.5,
            cross_profile_accuracy=None,
        )
        return TrajectoryTastePriorArtifact(
            created_at=created_at,
            approved=False,
            decay_comparisons=config.decay_comparisons,
            feature_mean=tuple(0.0 for _ in range(TRAJECTORY_FEATURE_DIM)),
            feature_scale=tuple(1.0 for _ in range(TRAJECTORY_FEATURE_DIM)),
            buckets=(),
            validation_report=report,
        )

    cv_loss, null_loss, cv_acc = _group_cv_evaluate(x_new, x_anc, labels, weights, installs, config)
    skill_gain = null_loss - cv_loss
    cross_profile_acc: float | None = None
    if distinct_profiles >= 2:
        _, _, cross_profile_acc = _group_cv_evaluate(x_new, x_anc, labels, weights, profiles, config)

    if skill_gain < config.min_cv_skill_gain_nats:
        reasons.append(f"cv_skill_gain_below_threshold:{skill_gain:.4f}<{config.min_cv_skill_gain_nats:.4f}")
    if cv_acc < config.min_cv_accuracy:
        reasons.append(f"cv_accuracy_below_threshold:{cv_acc:.4f}<{config.min_cv_accuracy:.4f}")

    approved = len(reasons) == 0
    report = PriorCrossValidationReport(
        approved=approved,
        rejection_reasons=tuple(reasons),
        total_comparisons=total_pairs,
        distinct_installs=distinct_installs,
        distinct_profiles=distinct_profiles,
        mean_cv_log_loss=cv_loss,
        null_log_loss=null_loss,
        skill_gain_nats=skill_gain,
        pairwise_accuracy=cv_acc,
        cross_profile_accuracy=cross_profile_acc,
    )

    all_x = np.vstack([x_new, x_anc])
    feat_mean, feat_scale = _compute_robust_stats(all_x)

    if not approved:
        return TrajectoryTastePriorArtifact(
            created_at=created_at,
            approved=False,
            decay_comparisons=config.decay_comparisons,
            feature_mean=tuple(float(v) for v in feat_mean),
            feature_scale=tuple(float(v) for v in feat_scale),
            buckets=(),
            validation_report=report,
        )

    # Fit global / balanced bucket (goal_hash == 0) + qualifying custom taste goal buckets.
    # Confidence & prior_scale are smoothly shrunk by CV skill gain and sample size.
    conf_global = float(np.clip((skill_gain / 0.15) * (1.0 - math.exp(-total_pairs / 40.0)), 0.10, 1.0))
    scale_global = float(np.clip(config.max_prior_scale * conf_global, 0.05, config.max_prior_scale))

    z_new_all = _standardize_features(x_new, feat_mean, feat_scale)
    z_anc_all = _standardize_features(x_anc, feat_mean, feat_scale)
    w_lin_g, w_quad_g = fit_jnd_trajectory_weights(z_new_all, z_anc_all, labels, weights, config)

    buckets: list[GoalPriorBucket] = [
        GoalPriorBucket(
            goal_hash=0,
            goal_summary="Balanced",
            linear_weights=tuple(float(v) for v in w_lin_g),
            quad_weights=tuple(float(v) for v in w_quad_g),
            prior_scale=scale_global,
            confidence=conf_global,
            comparison_count=total_pairs,
            install_count=distinct_installs,
        )
    ]

    # Partition custom taste goals cleanly (never mixing distinct goals into one bucket).
    custom_groups: dict[int, list[CommunityPreferencePair]] = {}
    custom_summaries: dict[int, str] = {}
    for pair in comparisons:
        gh = taste_goal_bucket_hash(pair.taste_goal)
        if gh == 0:
            continue
        custom_groups.setdefault(gh, []).append(pair)
        custom_summaries[gh] = pair.taste_goal.summary

    ranked_custom = sorted(custom_groups.items(), key=lambda item: len(item[1]), reverse=True)
    for gh, group_pairs in ranked_custom:
        if len(buckets) >= ETP1_MAX_GOAL_BUCKETS:
            break
        gx_new, gx_anc, g_lbl, g_w, g_inst, _ = _build_pair_arrays(group_pairs, shots_by_id, config)
        n_g = len(g_lbl)
        n_inst = len(set(g_inst))
        if n_g < config.min_custom_bucket_comparisons or n_inst < config.min_custom_bucket_installs:
            continue
        g_cv_loss, g_null_loss, g_cv_acc = _group_cv_evaluate(gx_new, gx_anc, g_lbl, g_w, g_inst, config)
        g_skill = g_null_loss - g_cv_loss
        if g_skill < config.min_cv_skill_gain_nats or g_cv_acc < config.min_cv_accuracy:
            continue
        gz_new = _standardize_features(gx_new, feat_mean, feat_scale)
        gz_anc = _standardize_features(gx_anc, feat_mean, feat_scale)
        gw_lin, gw_quad = fit_jnd_trajectory_weights(gz_new, gz_anc, g_lbl, g_w, config)
        g_conf = float(np.clip((g_skill / 0.15) * (1.0 - math.exp(-n_g / 30.0)), 0.10, 1.0))
        g_scale = float(np.clip(config.max_prior_scale * g_conf, 0.05, config.max_prior_scale))
        buckets.append(
            GoalPriorBucket(
                goal_hash=gh,
                goal_summary=custom_summaries[gh],
                linear_weights=tuple(float(v) for v in gw_lin),
                quad_weights=tuple(float(v) for v in gw_quad),
                prior_scale=g_scale,
                confidence=g_conf,
                comparison_count=n_g,
                install_count=n_inst,
            )
        )

    return TrajectoryTastePriorArtifact(
        created_at=created_at,
        approved=True,
        decay_comparisons=config.decay_comparisons,
        feature_mean=tuple(float(v) for v in feat_mean),
        feature_scale=tuple(float(v) for v in feat_scale),
        buckets=tuple(buckets),
        validation_report=report,
    )
