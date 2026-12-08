from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Sequence

from espresso_rl.domain.hydraulic_world_model import (
    HydraulicTrainingEpisode,
    HydraulicWorldModelEvalMetrics,
)
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    HydraulicWorldModelConfig,
    HydraulicWorldModelTrainer,
    export_world_model_checkpoint,
)
from espresso_rl.ports.hydraulic_world_model import (
    HydraulicEpisodeSource,
    HydraulicWorldModelStore,
)


@dataclass(frozen=True)
class HydraulicTrainingReport:
    """Result summary for an offline hydraulic world-model training run."""

    total_episodes_loaded: int
    train_episode_count: int
    val_episode_count: int
    train_scale_count: int
    val_scale_count: int
    initial_train_loss: float
    final_train_loss: float
    train_metrics: HydraulicWorldModelEvalMetrics
    val_metrics: HydraulicWorldModelEvalMetrics
    checkpoint_saved: bool
    test_episode_count: int = 0
    test_scale_count: int = 0
    test_metrics: HydraulicWorldModelEvalMetrics | None = None


def _stable_group_bucket(group_key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{group_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def split_episodes_group_stratified(
    episodes: Sequence[HydraulicTrainingEpisode],
    *,
    val_fraction: float = 0.2,
    seed: int = 17,
) -> tuple[list[HydraulicTrainingEpisode], list[HydraulicTrainingEpisode]]:
    """Deterministically split episodes by group key without context leakage.

    Splits scale-bearing groups and no-scale groups independently so both train
    and validation splits retain scale-connected shots whenever >= 2 scale groups
    exist.
    """
    if not episodes:
        raise ValueError("episodes must be non-empty")
    if not (0.0 < val_fraction < 0.8):
        raise ValueError("val_fraction must be in (0.0, 0.8)")

    # Deduplicate while preserving deterministic ordering by episode_id.
    deduped: dict[str, HydraulicTrainingEpisode] = {}
    for ep in episodes:
        existing = deduped.get(ep.episode_id)
        if existing is None or ep.trust_weight > existing.trust_weight:
            deduped[ep.episode_id] = ep

    groups: dict[str, list[HydraulicTrainingEpisode]] = {}
    for ep_id in sorted(deduped.keys()):
        ep = deduped[ep_id]
        groups.setdefault(ep.effective_group_key, []).append(ep)

    scale_groups = [
        (key, items) for key, items in groups.items() if any(ep.has_scale_telemetry for ep in items)
    ]
    no_scale_groups = [
        (key, items) for key, items in groups.items() if not any(ep.has_scale_telemetry for ep in items)
    ]

    train_eps: list[HydraulicTrainingEpisode] = []
    val_eps: list[HydraulicTrainingEpisode] = []

    for bucket_groups in (scale_groups, no_scale_groups):
        if not bucket_groups:
            continue
        ordered = sorted(bucket_groups, key=lambda pair: (_stable_group_bucket(pair[0], seed), pair[0]))
        if len(ordered) == 1:
            # Cannot split a single group without leaking it; keep in train.
            train_eps.extend(ordered[0][1])
            continue
        val_group_count = max(1, int(round(len(ordered) * val_fraction)))
        val_group_count = min(val_group_count, len(ordered) - 1)
        for idx, (_key, items) in enumerate(ordered):
            if idx < val_group_count:
                val_eps.extend(items)
            else:
                train_eps.extend(items)

    # Fallback if every episode fell into a single context group.
    if not val_eps:
        val_eps = list(train_eps)
    return train_eps, val_eps


def split_episodes_train_val_test(
    episodes: Sequence[HydraulicTrainingEpisode],
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 17,
) -> tuple[list[HydraulicTrainingEpisode], list[HydraulicTrainingEpisode], list[HydraulicTrainingEpisode]]:
    """Deterministically split episodes into disjoint group-stratified `(train, val, test)` sets.

    The frozen `test` split takes the first hash-sorted groups and is never touched by early
    stopping or NEUBAY ensemble pool pruning, enabling unbiased apples-to-apples comparisons.
    """
    if test_fraction == 0.0:
        tr, va = split_episodes_group_stratified(episodes, val_fraction=val_fraction, seed=seed)
        return tr, va, []
    if not episodes:
        raise ValueError("episodes must be non-empty")
    if not (0.0 < val_fraction < 0.8) or not (0.0 < test_fraction < 0.8) or (val_fraction + test_fraction) >= 0.8:
        raise ValueError("val_fraction and test_fraction must be > 0 with val_fraction + test_fraction < 0.8")

    deduped: dict[str, HydraulicTrainingEpisode] = {}
    for ep in episodes:
        existing = deduped.get(ep.episode_id)
        if existing is None or ep.trust_weight > existing.trust_weight:
            deduped[ep.episode_id] = ep

    groups: dict[str, list[HydraulicTrainingEpisode]] = {}
    for ep_id in sorted(deduped.keys()):
        ep = deduped[ep_id]
        groups.setdefault(ep.effective_group_key, []).append(ep)

    scale_groups = [
        (key, items) for key, items in groups.items() if any(ep.has_scale_telemetry for ep in items)
    ]
    no_scale_groups = [
        (key, items) for key, items in groups.items() if not any(ep.has_scale_telemetry for ep in items)
    ]

    train_eps: list[HydraulicTrainingEpisode] = []
    val_eps: list[HydraulicTrainingEpisode] = []
    test_eps: list[HydraulicTrainingEpisode] = []

    for bucket_groups in (scale_groups, no_scale_groups):
        if not bucket_groups:
            continue
        ordered = sorted(bucket_groups, key=lambda pair: (_stable_group_bucket(pair[0], seed), pair[0]))
        n_g = len(ordered)
        if n_g == 1:
            train_eps.extend(ordered[0][1])
            continue
        if n_g == 2:
            val_eps.extend(ordered[0][1])
            train_eps.extend(ordered[1][1])
            continue

        test_n = max(1, int(round(n_g * test_fraction)))
        val_n = max(1, int(round(n_g * val_fraction)))
        while test_n + val_n >= n_g:
            if test_n >= val_n and test_n > 1:
                test_n -= 1
            elif val_n > 1:
                val_n -= 1
            else:
                break

        for idx, (_key, items) in enumerate(ordered):
            if idx < test_n:
                test_eps.extend(items)
            elif idx < test_n + val_n:
                val_eps.extend(items)
            else:
                train_eps.extend(items)

    if not val_eps:
        val_eps = list(train_eps)
    return train_eps, val_eps, test_eps


class HydraulicWorldModelTrainingService:
    """Application use case orchestrating episode ingestion, training, evaluation, and saving."""

    def __init__(
        self,
        *,
        sources: Sequence[HydraulicEpisodeSource],
        store: HydraulicWorldModelStore | None = None,
        config: HydraulicWorldModelConfig | None = None,
        val_fraction: float = 0.2,
        test_fraction: float = 0.0,
        max_episodes: int | None = None,
        progress_callback: Callable[[int, int, float], None] | None = None,
    ) -> None:
        if not sources:
            raise ValueError("at least one HydraulicEpisodeSource is required")
        if max_episodes is not None and max_episodes < 2:
            raise ValueError("max_episodes must be >= 2 when specified")
        if not (0.0 <= test_fraction < 0.8):
            raise ValueError("test_fraction must be in [0.0, 0.8)")
        self._sources = list(sources)
        self._store = store
        self._config = config or HydraulicWorldModelConfig()
        self._val_fraction = val_fraction
        self._test_fraction = test_fraction
        self._max_episodes = max_episodes
        self._progress_callback = progress_callback

    def run(self) -> HydraulicTrainingReport:
        episodes: list[HydraulicTrainingEpisode] = []
        for source in self._sources:
            episodes.extend(source.list_episodes())
        if not episodes:
            raise ValueError("no valid hydraulic episodes available from configured sources")

        if self._max_episodes is not None and len(episodes) > self._max_episodes:
            # Deterministic hash-ordered subsampling across episodes (preserving group diversity).
            episodes = sorted(
                episodes,
                key=lambda ep: (_stable_group_bucket(ep.episode_id, self._config.seed), ep.episode_id),
            )[: self._max_episodes]

        train_eps, val_eps, test_eps = split_episodes_train_val_test(
            episodes,
            val_fraction=self._val_fraction,
            test_fraction=self._test_fraction,
            seed=self._config.seed,
        )

        trainer = HydraulicWorldModelTrainer(self._config)
        model, loss_history = trainer.train(
            train_eps,
            val_episodes=val_eps,
            progress_callback=self._progress_callback,
        )
        train_metrics = trainer.evaluate(model, train_eps)
        val_metrics = trainer.evaluate(model, val_eps)
        test_metrics = trainer.evaluate(model, test_eps) if test_eps else None

        checkpoint_saved = False
        if self._store is not None:
            checkpoint = export_world_model_checkpoint(
                model,
                self._config,
                train_loss_history=loss_history,
            )
            self._store.save_checkpoint(checkpoint, test_metrics if test_metrics is not None else val_metrics)
            checkpoint_saved = True

        return HydraulicTrainingReport(
            total_episodes_loaded=len({ep.episode_id for ep in episodes}),
            train_episode_count=len(train_eps),
            val_episode_count=len(val_eps),
            train_scale_count=sum(1 for ep in train_eps if ep.has_scale_telemetry),
            val_scale_count=sum(1 for ep in val_eps if ep.has_scale_telemetry),
            initial_train_loss=float(loss_history[0]),
            final_train_loss=float(loss_history[-1]),
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            checkpoint_saved=checkpoint_saved,
            test_episode_count=len(test_eps),
            test_scale_count=sum(1 for ep in test_eps if ep.has_scale_telemetry),
            test_metrics=test_metrics,
        )
