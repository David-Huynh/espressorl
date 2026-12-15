"""Run the Stackelberg Outer-Loop 8-Shot Bag Benchmark on our real v10 models.

Pipeline:
  1. Distills `V^{pi*}(log_g0, dose, style)` (`data/models/follower_value_v10.json`) by rolling out
     the frozen 3-mode `neubay_actor_v10.json` inside `hydraulic_world_model_k100_v3.json` scored
     by `sequence_reward_tcn_v10_k5.json` on GPU (or loads cached artifact if `--reuse-follower-value`).
  2. Trains Candidate B (`MetaRLOuterPolicyArtifact`, `data/models/meta_rl_outer_v1.json`) via PPO+GAE
     over randomized 8-shot bags across all 5 stress regimes (strictly disjoint seeds from eval!).
  3. Runs identical frozen unseen 8-shot bags across all 5 stress regimes through:
       - Baseline: 2D `StackelbergPriorMeanOptimizer` Darcy-fallback ablation (`follower_value=None`)
       - Candidate A: Time-Aware Robust Kalman + `V^{pi*}` Prior-Mean + Local Residual Preference GP
       - Candidate B: Time-Aware Robust Kalman + Frozen-Follower Meta-RL Outer GRU
  4. Saves the markdown benchmark report + JSON summary.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import torch

from espresso_rl.adapters.file_neubay_policy_store import FileNeubayPolicyStore
from espresso_rl.adapters.gaggimate_shot_export import FileHydraulicWorldModelStore
from espresso_rl.adapters.visualizer_preference_reward_source import FilePreferenceRewardStore
from espresso_rl.domain.sequence_preference_reward import SequencePreferenceRewardEnsembleArtifact
from espresso_rl.domain.stackelberg_follower_value import FollowerValueSurfaceArtifact
from espresso_rl.optimizers.stackelberg_outer_benchmark import (
    FollowerValueDistillationResult,
    MetaRLOuterPolicyArtifact,
    compute_style_optima_table,
    distill_follower_value_surface,
    generate_bag_scenarios,
    render_stackelberg_benchmark_markdown,
    run_stackelberg_bag_benchmark,
    train_meta_rl_outer_policy,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Distill v10 V^{pi*} and run 8-shot Stackelberg outer-loop benchmark.")
    parser.add_argument("--world-model", type=Path, default=Path("data/models/hydraulic_world_model_k100_v3.json"))
    parser.add_argument("--actor", type=Path, default=Path("data/models/neubay_actor_v10.json"))
    parser.add_argument("--h3-reward", type=Path, default=Path("data/models/preference_reward_h3_v2.json"))
    parser.add_argument("--seq-reward", type=Path, default=Path("data/models/sequence_reward_tcn_v10_k5.json"))
    parser.add_argument("--follower-value-out", type=Path, default=Path("data/models/follower_value_v10.json"))
    parser.add_argument("--meta-rl-out", type=Path, default=Path("data/models/meta_rl_outer_v1.json"))
    parser.add_argument("--report-out", type=Path, default=Path("data/models/stackelberg_outer_benchmark_v1.md"))
    parser.add_argument("--reuse-follower-value", action="store_true")
    parser.add_argument("--reuse-meta-rl", action="store_true")
    parser.add_argument("--distill-points", type=int, default=2000)
    parser.add_argument("--rollouts-per-point", type=int, default=4)
    parser.add_argument("--meta-rl-iters", type=int, default=300)
    parser.add_argument("--meta-rl-bags-per-iter", type=int, default=25)
    parser.add_argument("--eval-bags-per-regime", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    if args.reuse_follower_value and args.follower_value_out.is_file():
        fv = FollowerValueSurfaceArtifact.from_dict(json.loads(args.follower_value_out.read_text(encoding="utf-8")))
        meta = fv.metadata
        distill = FollowerValueDistillationResult(
            artifact=fv,
            num_points=int(meta.get("num_points", 0)),
            rollouts_per_point=int(meta.get("rollouts_per_point", 0)),
            val_reward_r2=float(meta.get("val_reward_r2", 0.0)),
            val_reward_mae=float(meta.get("val_reward_mae", 0.0)),
            val_timeout_brier=float(meta.get("val_timeout_brier", 0.0)),
            val_duration_mae_s=float(meta.get("val_duration_mae_s", 0.0)),
            numpy_torch_max_diff=0.0,
            style_optima=compute_style_optima_table(fv),
        )
        print(f"Loaded cached follower value surface from {args.follower_value_out}", flush=True)
    else:
        print(f"Distilling V^{{pi*}} on {args.device} ({args.distill_points} pts x {args.rollouts_per_point} rollouts)...", flush=True)
        wm_ckpt = FileHydraulicWorldModelStore(args.world_model).load_checkpoint()
        actor = FileNeubayPolicyStore(args.actor).load_artifact()
        h3 = FilePreferenceRewardStore(args.h3_reward).load_artifact()
        if wm_ckpt is None or actor is None or h3 is None:
            raise FileNotFoundError("Missing required world-model, actor, or H3 reward artifact")
        seq_ens = SequencePreferenceRewardEnsembleArtifact.from_dict(
            json.loads(args.seq_reward.read_text(encoding="utf-8"))
        )
        distill = distill_follower_value_surface(
            world_model_checkpoint=wm_ckpt,
            actor=actor,
            h3_reward=h3,
            seq_reward=seq_ens,
            device=args.device,
            num_points=args.distill_points,
            rollouts_per_point=args.rollouts_per_point,
            seed=args.seed,
        )
        args.follower_value_out.parent.mkdir(parents=True, exist_ok=True)
        args.follower_value_out.write_text(json.dumps(distill.artifact.to_dict()), encoding="utf-8")
        print(
            f"Distilled V^{{pi*}} in {time.perf_counter() - t0:.1f}s: "
            f"val_R2={distill.val_reward_r2:.4f}, MAE={distill.val_reward_mae:.4f}, "
            f"timeout_brier={distill.val_timeout_brier:.4f}, parity={distill.numpy_torch_max_diff:.2e}",
            flush=True,
        )

    t1 = time.perf_counter()
    if args.reuse_meta_rl and args.meta_rl_out.is_file():
        meta_policy = MetaRLOuterPolicyArtifact.from_dict(json.loads(args.meta_rl_out.read_text(encoding="utf-8")))
        mm = meta_policy.metadata
        meta_metrics = {
            "first_mean_neg_regret": float(mm.get("first_mean_neg_regret", 0.0)),
            "best_mean_neg_regret": float(mm.get("best_mean_neg_regret", 0.0)),
            "last_mean_neg_regret": float(mm.get("last_mean_neg_regret", 0.0)),
            "numpy_torch_max_diff": 0.0,
        }
        print(f"Loaded cached Meta-RL outer policy from {args.meta_rl_out}", flush=True)
    else:
        print(
            f"Training Candidate B (Meta-RL Outer GRU: {args.meta_rl_iters} iters x {args.meta_rl_bags_per_iter} bags)...",
            flush=True,
        )
        meta_policy, meta_metrics = train_meta_rl_outer_policy(
            follower_value=distill.artifact,
            hidden_dim=48,
            iterations=args.meta_rl_iters,
            bags_per_iter=args.meta_rl_bags_per_iter,
            horizon=args.horizon,
            seed=args.seed + 1000,
        )
        args.meta_rl_out.parent.mkdir(parents=True, exist_ok=True)
        args.meta_rl_out.write_text(json.dumps(meta_policy.to_dict()), encoding="utf-8")
        print(
            f"Trained Meta-RL Outer Policy in {time.perf_counter() - t1:.1f}s: "
            f"neg_regret {meta_metrics['first_mean_neg_regret']:+.4f} -> {meta_metrics['best_mean_neg_regret']:+.4f} "
            f"(parity={meta_metrics['numpy_torch_max_diff']:.2e})",
            flush=True,
        )

    t2 = time.perf_counter()
    eval_scenarios = generate_bag_scenarios(
        num_per_regime=args.eval_bags_per_regime,
        seed=99999 + args.seed,  # strictly disjoint from training!
        shots_per_bag=args.horizon,
        follower_value=distill.artifact,
    )
    print(f"Benchmarking {len(eval_scenarios)} unseen bags x 3 controllers (horizon={args.horizon})...", flush=True)
    _, summary = run_stackelberg_bag_benchmark(
        scenarios=eval_scenarios,
        follower_value=distill.artifact,
        meta_rl_policy=meta_policy,
        horizon=args.horizon,
        include_baseline_cpbo=True,
    )
    print(f"Benchmark completed in {time.perf_counter() - t2:.1f}s.", flush=True)

    md = render_stackelberg_benchmark_markdown(
        distill=distill,
        meta_train_metrics=meta_metrics,
        summary=summary,
    )
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(md, encoding="utf-8")
    json_out = args.report_out.with_suffix(".json")
    json_out.write_text(
        json.dumps(
            {
                "distillation": {
                    "val_reward_r2": distill.val_reward_r2,
                    "val_reward_mae": distill.val_reward_mae,
                    "val_timeout_brier": distill.val_timeout_brier,
                    "val_duration_mae_s": distill.val_duration_mae_s,
                    "numpy_torch_max_diff": distill.numpy_torch_max_diff,
                    "style_optima": distill.style_optima,
                },
                "meta_rl_train": meta_metrics,
                "benchmark": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
