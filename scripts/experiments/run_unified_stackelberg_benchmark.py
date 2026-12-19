"""CLI runner for the 6-Journey 12-Shot Unified Stackelberg Closed-Loop GPU Benchmark.

Loads deployed EspressoRL artifacts via adapters and invokes the pure optimizers-layer
`run_unified_stackelberg_benchmark(...)`, saving JSON and Markdown reports to `data/models/`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from espresso_rl.adapters.file_neubay_policy_store import FileNeubayPolicyStore
from espresso_rl.adapters.file_sequence_preference_reward_store import FileSequencePreferenceRewardStore
from espresso_rl.adapters.gaggimate_shot_export import FileHydraulicWorldModelStore
from espresso_rl.adapters.packed_hydraulic_cache import PackedHydraulicCacheSource
from espresso_rl.adapters.visualizer_preference_reward_source import (
    FilePreferenceRewardStore,
    PackedPreferenceRewardSource,
)
from espresso_rl.application.neubay_policy_training import (
    build_policy_shot_contexts,
    split_contexts_by_user,
)
from espresso_rl.domain.neubay_policy import HISTORY_ENCODING_DEEPSETS
from espresso_rl.domain.stackelberg_follower_value import FollowerValueSurfaceArtifact
from espresso_rl.optimizers.hydraulic_world_model_trainer import load_world_model_checkpoint
from espresso_rl.optimizers.unified_stackelberg_benchmark import (
    render_unified_benchmark_markdown,
    run_unified_stackelberg_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 6-journey Unified Stackelberg closed-loop GPU benchmark.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--n-bags", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--control-mode", type=str, default=None, choices=("adaptive", "pressure_only", "flow_only"))
    parser.add_argument("--output-stem", type=str, default="unified_stackelberg_benchmark_v1")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = args.root.resolve()
    models_dir = root / "data" / "models"
    cache_dir = root / "data" / "cache"

    wm_ckpt = FileHydraulicWorldModelStore(models_dir / "hydraulic_world_model_k100_v3.json").load_checkpoint()
    wm, _ = load_world_model_checkpoint(wm_ckpt, device=args.device)
    h3_art = FilePreferenceRewardStore(models_dir / "preference_reward_h3_v2.json").load_artifact()
    seq_art = FileSequencePreferenceRewardStore(models_dir / "sequence_reward_tcn_v10_k5.json").load_ensemble()
    v10_art = FileNeubayPolicyStore(models_dir / "neubay_actor_v10.json").load_artifact()
    fv_art = FollowerValueSurfaceArtifact.from_dict(
        json.loads((models_dir / "follower_value_v10.json").read_text(encoding="utf-8"))
    )
    if h3_art is None or seq_art is None or v10_art is None:
        raise RuntimeError("Missing required deployed model artifacts under data/models/")

    episodes = PackedHydraulicCacheSource(cache_dir / "hydraulic_corpus_v1.npz", verify_checksum=False).list_episodes()
    psrc = PackedPreferenceRewardSource(cache_dir / "rated_preference_corpus_v2.npz", verify_checksum=False)
    ctxs = build_policy_shot_contexts(
        episodes=episodes,
        rated_shots=psrc.load_rated_shots(),
        preference_pairs=psrc.load_preference_pairs(),
        reward_artifact=h3_art,
        actor_owns_yield=True,
        dual_limit=True,
        history_encoding_mode=HISTORY_ENCODING_DEEPSETS,
        sequence_reward_ensemble=seq_art,
        use_sequence_history_encoder=True,
        device=args.device,
        seed=17,
    )
    _, eval_ctxs = split_contexts_by_user(ctxs, eval_user_fraction=0.15, seed=17)

    report = run_unified_stackelberg_benchmark(
        world_model=wm,
        actor_artifact=v10_art,
        seq_reward=seq_art,
        h3_reward=h3_art,
        follower_value=fv_art,
        eval_contexts=eval_ctxs,
        n_bags_per_journey=args.n_bags,
        horizon=args.horizon,
        control_mode_override=None if args.control_mode in (None, "adaptive") else args.control_mode,
        device=args.device,
        seed=args.seed,
        verbose=args.verbose,
    )
    elapsed_s = time.perf_counter() - t0
    report["elapsed_s"] = round(elapsed_s, 2)

    md_text = render_unified_benchmark_markdown(report)
    json_path = models_dir / f"{args.output_stem}.json"
    md_path = models_dir / f"{args.output_stem}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    print(f"\nCompleted in {elapsed_s:.1f}s -> saved {json_path} and {md_path}\n")
    print(md_text)


if __name__ == "__main__":
    main()
