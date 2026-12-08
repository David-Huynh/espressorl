from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from espresso_rl.domain.hydraulic_world_model import HydraulicTrainingEpisode
from espresso_rl.domain.neubay_policy import (
    HISTORY_ENCODING_DEEPSETS,
    HISTORY_ENCODING_LEGACY,
    BrewStylePrior,
    NeubayActorArtifact,
    NeubayPolicyEvalMetrics,
    build_bean_taste_context,
    extract_history_pair_tensors,
    nominal_yield_for_dose,
    uses_history_set_encoder,
    validate_history_encoding_mode,
)
from espresso_rl.domain.preference_reward import (
    BeanPreferenceHistory,
    BeanPreferencePair,
    HistoricalPreferenceObservation,
    PreferenceRewardArtifact,
    RatedPreferenceShot,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    VectorizedHydraulicGRUEnsemble,
    load_world_model_checkpoint,
)
from espresso_rl.optimizers.neubay_actor_critic import (
    NeubayActorCriticTrainer,
    NeubayTrainingConfig,
    PolicyShotContext,
)
from espresso_rl.ports.hydraulic_world_model import (
    HydraulicEpisodeSource,
    HydraulicWorldModelStore,
)
from espresso_rl.ports.neubay_policy import NeubayPolicyStore
from espresso_rl.ports.preference_reward import (
    PreferenceRewardSource,
    PreferenceRewardStore,
)


@dataclass(frozen=True)
class NeubayPolicyTrainingReport:
    """Result summary for an offline Step 3 NEUBAY closed-loop policy training run."""

    total_matched_contexts: int
    train_context_count: int
    eval_context_count: int
    train_user_count: int
    eval_user_count: int
    artifact: NeubayActorArtifact
    metrics: NeubayPolicyEvalMetrics
    artifact_saved: bool


def _stable_user_bucket(user_id: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:neubay_user:{user_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def build_policy_shot_contexts(
    *,
    episodes: Sequence[HydraulicTrainingEpisode],
    rated_shots: Sequence[RatedPreferenceShot],
    preference_pairs: Sequence[BeanPreferencePair],
    reward_artifact: PreferenceRewardArtifact,
    actor_owns_yield: bool = False,
    dual_limit: bool = False,
    history_encoding_mode: str = HISTORY_ENCODING_LEGACY,
    max_contexts: int | None = None,
    seed: int = 17,
) -> list[PolicyShotContext]:
    """Join canonical 4 Hz hydraulic episodes with strictly-causal bean histories H_bean."""
    h_mode = validate_history_encoding_mode(history_encoding_mode)
    ep_by_id: dict[str, HydraulicTrainingEpisode] = {}
    for ep in episodes:
        if not ep.has_scale_telemetry or ep.step_count < 16:
            continue
        existing = ep_by_id.get(ep.episode_id)
        if existing is None or ep.trust_weight > existing.trust_weight:
            ep_by_id[ep.episode_id] = ep

    shot_by_id: dict[str, RatedPreferenceShot] = {}
    for s in rated_shots:
        if s.excluded:
            continue
        existing_s = shot_by_id.get(s.shot_id)
        if existing_s is None or s.trust_weight > existing_s.trust_weight:
            shot_by_id[s.shot_id] = s

    pairs_by_bean: dict[tuple[str, str], list[BeanPreferencePair]] = defaultdict(list)
    for p in preference_pairs:
        if p.label == 0:
            continue
        if p.new_shot_id in shot_by_id and p.anchor_shot_id in shot_by_id:
            pairs_by_bean[(p.user_id, p.bean_session_key)].append(p)
    for k in pairs_by_bean:
        pairs_by_bean[k].sort(key=lambda p: (p.timestamp, p.new_shot_id, p.anchor_shot_id, p.pair_id))

    matched_ids = sorted(set(ep_by_id.keys()) & set(shot_by_id.keys()))
    if max_contexts is not None and len(matched_ids) > max_contexts:
        matched_ids = sorted(
            matched_ids,
            key=lambda sid: (_stable_user_bucket(sid, seed), sid),
        )[:max_contexts]

    contexts: list[PolicyShotContext] = []
    max_hist = reward_artifact.max_history_pairs

    for sid in matched_ids:
        ep = ep_by_id[sid]
        rs = shot_by_id[sid]
        bean_pairs = pairs_by_bean.get((rs.user_id, rs.bean_session_key), ())

        # Strictly causal prior comparisons on this bean session (never referencing current shot `sid`).
        past_obs: list[HistoricalPreferenceObservation] = []
        prior_shot_ids: list[str] = []
        seen_prior: set[str] = set()
        for p in bean_pairs:
            if p.timestamp >= rs.timestamp:
                continue
            if p.new_shot_id == sid or p.anchor_shot_id == sid:
                continue
            w_sid = p.new_shot_id if p.label == 1 else p.anchor_shot_id
            l_sid = p.anchor_shot_id if p.label == 1 else p.new_shot_id
            conf = min(1.5, max(0.1, float(p.z_margin) / 1.5))
            past_obs.append(
                HistoricalPreferenceObservation(
                    winner_features=shot_by_id[w_sid].features,
                    loser_features=shot_by_id[l_sid].features,
                    confidence=conf,
                )
            )
            for psid in (w_sid, l_sid):
                if psid not in seen_prior:
                    seen_prior.add(psid)
                    prior_shot_ids.append(psid)

        recent_obs = tuple(past_obs[-max_hist:])
        prior_feats = tuple(shot_by_id[psid].features for psid in prior_shot_ids)
        history = BeanPreferenceHistory(comparisons=recent_obs, prior_shot_features=prior_feats)

        dose_g = float(ep.dose_in_g) if ep.dose_in_g is not None else float(rs.features.values[1])
        actual_yield = float(ep.terminal_yield_g) if ep.terminal_yield_g is not None else float(np.max(ep.sequence.weight_g))
        max_y = 85.0 if dual_limit else 75.0
        if actor_owns_yield:
            # 2D [grind, dose] CPBO mode: leak-free dose-anchored 1:2 nominal scale reference; Actor owns yield completely.
            y_hint = nominal_yield_for_dose(dose_g, max_yield_g=max_y)
        elif prior_shot_ids:
            prior_yields = [shot_by_id[psid].features.values[0] * shot_by_id[psid].features.values[1] for psid in prior_shot_ids]
            y_hint = float(np.clip(np.median(prior_yields), 15.0, max_y))
        else:
            y_hint = float(np.clip(actual_yield, 15.0, max_y))

        roast_norm = float(rs.features.values[-1])
        roast_code = roast_norm * 2.0 + 3.0 if abs(roast_norm) > 1e-6 else 0.0
        # Unconstrained historical shots default to Open Adaptive (no heuristic corridor lock-in);
        # equipped starting profiles are explicitly trained via style_randomization_prob and audited directly.
        style_prior = BrewStylePrior.open_adaptive() if dual_limit else None

        bean_ctx = build_bean_taste_context(
            reward_artifact,
            history,
            dose_in_g=dose_g,
            target_yield_hint_g=y_hint,
            roast_level_code=roast_code,
            style_prior=style_prior,
            history_encoding_mode=h_mode,
        )
        hf = hlc = hm = None
        if uses_history_set_encoder(h_mode):
            hf, hlc, hm = extract_history_pair_tensors(reward_artifact, history, history_encoding_mode=h_mode)
        human_r = float(reward_artifact.score(rs.features, history))
        contexts.append(
            PolicyShotContext(
                episode_id=sid,
                user_id=rs.user_id,
                episode=ep,
                history=history,
                roast_level_code=roast_code,
                target_yield_hint_g=y_hint,
                bean_context=bean_ctx,
                human_h3_reward=human_r,
                style_prior=style_prior,
                hist_pair_feats=hf,
                hist_pair_log_conf=hlc,
                hist_pair_mask=hm,
            )
        )
    return contexts


def split_contexts_by_user(
    contexts: Sequence[PolicyShotContext],
    *,
    eval_user_fraction: float = 0.15,
    seed: int = 17,
) -> tuple[list[PolicyShotContext], list[PolicyShotContext]]:
    if not contexts:
        raise ValueError("contexts must be non-empty")
    if not (0.0 < eval_user_fraction < 0.8):
        raise ValueError("eval_user_fraction must be in (0.0, 0.8)")

    users = sorted({c.user_id for c in contexts})
    if len(users) < 2:
        return list(contexts), list(contexts)

    ordered = sorted(users, key=lambda u: (_stable_user_bucket(u, seed), u))
    n_eval = max(1, min(len(ordered) - 1, int(round(len(ordered) * eval_user_fraction))))
    eval_users = set(ordered[:n_eval])
    train_ctxs = [c for c in contexts if c.user_id not in eval_users]
    eval_ctxs = [c for c in contexts if c.user_id in eval_users]
    return train_ctxs, eval_ctxs


class NeubayPolicyTrainingService:
    """Application use case orchestrating Step 3 Recurrent REDQ NEUBAY closed-loop policy training."""

    def __init__(
        self,
        *,
        hydraulic_source: HydraulicEpisodeSource,
        preference_source: PreferenceRewardSource,
        world_model_store: HydraulicWorldModelStore,
        reward_store: PreferenceRewardStore,
        policy_store: NeubayPolicyStore | None = None,
        config: NeubayTrainingConfig | None = None,
        actor_owns_yield: bool = False,
        eval_user_fraction: float = 0.15,
        max_contexts: int | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._hydraulic_source = hydraulic_source
        self._preference_source = preference_source
        self._world_model_store = world_model_store
        self._reward_store = reward_store
        self._policy_store = policy_store
        self._config = config or NeubayTrainingConfig()
        self._actor_owns_yield = bool(actor_owns_yield)
        self._eval_user_fraction = eval_user_fraction
        self._max_contexts = max_contexts
        self._progress_callback = progress_callback

    def run(self) -> NeubayPolicyTrainingReport:
        raw_wm = self._world_model_store.load_checkpoint()
        if raw_wm is None:
            raise ValueError("world model checkpoint not found in configured store")
        wm, _wm_cfg = load_world_model_checkpoint(raw_wm, device=self._config.device)
        if not isinstance(wm, VectorizedHydraulicGRUEnsemble):
            raise ValueError("NEUBAY policy training requires a VectorizedHydraulicGRUEnsemble (v2) world model")

        reward_art = self._reward_store.load_artifact()
        if reward_art is None:
            raise ValueError("H3 preference reward artifact not found in configured store")

        episodes = self._hydraulic_source.list_episodes()
        rated_shots = self._preference_source.load_rated_shots()
        pref_pairs = self._preference_source.load_preference_pairs()

        contexts = build_policy_shot_contexts(
            episodes=episodes,
            rated_shots=rated_shots,
            preference_pairs=pref_pairs,
            reward_artifact=reward_art,
            actor_owns_yield=self._actor_owns_yield,
            dual_limit=self._config.dual_limit,
            history_encoding_mode=self._config.history_encoding_mode,
            max_contexts=self._max_contexts,
            seed=self._config.seed,
        )
        if not contexts:
            raise ValueError("no matching rated hydraulic episodes found to build NEUBAY policy contexts")

        train_ctxs, eval_ctxs = split_contexts_by_user(
            contexts,
            eval_user_fraction=self._eval_user_fraction,
            seed=self._config.seed,
        )

        trainer = NeubayActorCriticTrainer(self._config)
        artifact, metrics = trainer.train_and_evaluate(
            world_model=wm,
            reward_artifact=reward_art,
            train_contexts=train_ctxs,
            eval_contexts=eval_ctxs,
            progress_callback=self._progress_callback,
        )

        saved = False
        if self._policy_store is not None:
            self._policy_store.save_artifact(artifact, metrics)
            saved = True

        return NeubayPolicyTrainingReport(
            total_matched_contexts=len(contexts),
            train_context_count=len(train_ctxs),
            eval_context_count=len(eval_ctxs),
            train_user_count=len({c.user_id for c in train_ctxs}),
            eval_user_count=len({c.user_id for c in eval_ctxs}),
            artifact=artifact,
            metrics=metrics,
            artifact_saved=saved,
        )
