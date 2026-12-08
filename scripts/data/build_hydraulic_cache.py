"""Build a pickle-free, SHA-256-verified packed ragged binary cache of hydraulic training episodes.

Lives in the adapter/CLI layer outside the hexagonal core.
Reads raw GaggiMate, Gaggiuino/SproFiler, and Visualizer JSON exports once, validates every episode
through the canonical zero-trust parsers, deduplicates overlapping shots (preserving highest trust
weight so local data always overrides community data), and writes a contiguous ragged `.npz` +
`.manifest.json` pair for < 1 s ML training startup.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

from espresso_rl.adapters.gaggimate_shot_export import GaggiMateExportEpisodeSource
from espresso_rl.adapters.gaggiuino_shot_export import GaggiuinoExportEpisodeSource
from espresso_rl.adapters.packed_hydraulic_cache import build_packed_hydraulic_cache
from espresso_rl.adapters.visualizer_shot_export import VisualizerExportEpisodeSource
from espresso_rl.domain.hydraulic_world_model import HydraulicTrainingEpisode
from espresso_rl.ports.hydraulic_world_model import HydraulicEpisodeSource


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pack validated hydraulic training episodes into a fast ragged binary `.npz` cache."
    )
    parser.add_argument("--gaggimate-exports", type=Path, action="append", default=[])
    parser.add_argument("--local-gaggimate-exports", type=Path, action="append", default=[])
    parser.add_argument("--gaggiuino-exports", type=Path, action="append", default=[])
    parser.add_argument("--local-gaggiuino-exports", type=Path, action="append", default=[])
    parser.add_argument("--visualizer-exports", type=Path, action="append", default=[])
    parser.add_argument(
        "--community-trust-weight",
        type=float,
        default=0.25,
        help="Trust weight in (0, 1] for external community sources (default: 0.25).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/cache/hydraulic_corpus_v1.npz"),
        help="Output `.npz` cache path (manifest written alongside as `.manifest.json`).",
    )
    parser.add_argument(
        "--compress",
        action="store_true",
        help="Use ZIP_DEFLATED compression (smaller on disk, slightly slower load).",
    )
    args = parser.parse_args(argv)

    sources: list[tuple[str, HydraulicEpisodeSource]] = []
    if args.gaggimate_exports:
        sources.append(
            (
                "gaggimate_external",
                GaggiMateExportEpisodeSource(
                    args.gaggimate_exports,
                    trust_weight=args.community_trust_weight,
                    source_adapter="gaggimate_export_v8_external",
                ),
            )
        )
    if args.local_gaggimate_exports:
        sources.append(
            (
                "gaggimate_local",
                GaggiMateExportEpisodeSource(
                    args.local_gaggimate_exports,
                    trust_weight=1.0,
                    source_adapter="gaggimate_export_v8_local",
                ),
            )
        )
    if args.gaggiuino_exports:
        sources.append(
            (
                "gaggiuino_external",
                GaggiuinoExportEpisodeSource(
                    args.gaggiuino_exports,
                    trust_weight=args.community_trust_weight,
                    source_adapter="gaggiuino_export_external",
                ),
            )
        )
    if args.local_gaggiuino_exports:
        sources.append(
            (
                "gaggiuino_local",
                GaggiuinoExportEpisodeSource(
                    args.local_gaggiuino_exports,
                    trust_weight=1.0,
                    source_adapter="gaggiuino_export_local",
                ),
            )
        )
    if args.visualizer_exports:
        sources.append(
            (
                "visualizer_external",
                VisualizerExportEpisodeSource(
                    args.visualizer_exports,
                    trust_weight=args.community_trust_weight,
                    source_adapter="visualizer_export_external",
                ),
            )
        )

    if not sources:
        parser.error(
            "provide at least one of --gaggimate-exports, --local-gaggimate-exports, "
            "--gaggiuino-exports, --local-gaggiuino-exports, or --visualizer-exports"
        )

    t0 = time.perf_counter()
    episodes: list[HydraulicTrainingEpisode] = []
    for label, src in sources:
        ts = time.perf_counter()
        loaded = list(src.list_episodes())
        rejected = getattr(src, "rejected_count", 0)
        print(
            f"[source:{label}] loaded={len(loaded)} rejected={rejected} ({time.perf_counter() - ts:.1f}s)",
            flush=True,
        )
        episodes.extend(loaded)

    summary = build_packed_hydraulic_cache(episodes, args.out, compress=args.compress)
    elapsed = time.perf_counter() - t0
    print(
        f"Built packed hydraulic cache: {summary.cache_path} "
        f"({summary.npz_bytes / 1e6:.1f} MB, {summary.episode_count} unique episodes, "
        f"{summary.scale_episode_count} with scale, {summary.duplicates_dropped} duplicates dropped, "
        f"{summary.total_steps:,} steps, sha256={summary.npz_sha256[:12]}..., {elapsed:.1f}s)",
        flush=True,
    )
    print(f"Source breakdown: {summary.source_counts}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
