"""Offline CLI to train & cross-validate the H3 History-Conditioned Preference Reward Model.

Lives outside the hexagonal core (adapter/CLI layer).
Reads rated Visualizer exports (and/or a packed SHA-256 rated preference `.npz` cache), runs
leakage-free strictly-disjoint unseen-user k-fold CV, calibrates temperature, and exports a
compact pickle-free `espresso_rl_preference_reward_h3_v1` JSON artifact.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

from espresso_rl.adapters.visualizer_preference_reward_source import (
    FilePreferenceRewardStore,
    PackedPreferenceRewardSource,
    VisualizerPreferenceRewardSource,
    build_packed_preference_cache,
)
from espresso_rl.application.preference_reward_training import (
    PreferenceRewardTrainingReport,
    PreferenceRewardTrainingService,
)
from espresso_rl.optimizers.preference_reward_trainer import PreferenceRewardConfig
from espresso_rl.ports.preference_reward import PreferenceRewardSource


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{100.0 * val:.1f}%"


def format_reward_report(report: PreferenceRewardTrainingReport) -> str:
    m = report.metrics
    lines = [
        "# H3 History-Conditioned Neural-Kernel Preference GP Report",
        "",
        f"- Loaded corpus: **{report.total_shots_loaded}** rated shots / **{report.total_pairs_loaded}** decisive pairs across **{m.unseen_user_count}** users",
        f"- Strictly-disjoint causal queries evaluated: **{m.total_queries}** (zero shot overlap with history `H`)",
        f"- Calibrated temperature: `{m.temperature:.3f}` | Overall calibrated NLL: **`{m.calibrated_nll:.4f}`**",
        f"- Artifact saved: `{report.artifact_saved}` (hidden={report.artifact.hidden_dim}, emb={report.artifact.emb_dim}, max_hist={report.artifact.max_history_pairs})",
        "",
        "| Slice | Queries | Overall Acc | `z >= 1.2` Acc | `z >= 2.0` Acc | High-Contrast Acc | Calibrated NLL |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **ALL unseen-user OOF** | {m.total_queries} | **{_fmt_pct(m.overall_accuracy)}** | {_fmt_pct(m.z12_accuracy)} | **{_fmt_pct(m.z20_accuracy)}** | **{_fmt_pct(m.high_contrast_accuracy)}** | **`{m.calibrated_nll:.4f}`** |",
        f"| `hist == 0` (cold bean) | {m.hist0_count} | {_fmt_pct(m.hist0_accuracy)} | — | — | — | — |",
        f"| `hist >= 1` prior pairs | {m.hist1_count} | {_fmt_pct(m.hist1_accuracy)} | — | — | — | — |",
        f"| `hist >= 3` prior pairs | {m.hist3_count} | {_fmt_pct(m.hist3_accuracy)} | — | — | — | — |",
        f"| **`hist >= 5` prior pairs** | {m.hist5_count} | **{_fmt_pct(m.hist5_accuracy)}** | — | **{_fmt_pct(m.hist5_z20_accuracy)}** | — | `{m.hist5_nll:.4f}` |" if m.hist5_nll is not None else f"| `hist >= 5` prior pairs | {m.hist5_count} | {_fmt_pct(m.hist5_accuracy)} | — | {_fmt_pct(m.hist5_z20_accuracy)} | — | n/a |",
        f"| Same-Profile Pairs (Peak & Mean Pressure Diff < 0.5 bar) | {m.same_profile_count} | {_fmt_pct(m.same_profile_accuracy)} | — | — | — | — |",
        f"| **Cross-Profile Pairs (Peak Diff >= 1.0 bar or Mean Diff >= 0.75 bar)** | {m.cross_profile_count} | **{_fmt_pct(m.cross_profile_accuracy)}** | — | **{_fmt_pct(m.cross_profile_z20_accuracy)}** | — | `{m.cross_profile_nll:.4f}` |" if m.cross_profile_nll is not None else f"| Cross-Profile Pairs | {m.cross_profile_count} | {_fmt_pct(m.cross_profile_accuracy)} | — | {_fmt_pct(m.cross_profile_z20_accuracy)} | — | n/a |",
        f"| **Cross-Profile Pairs (At Least 3 Prior Preferences)** | {m.cross_profile_hist3_count} | **{_fmt_pct(m.cross_profile_hist3_accuracy)}** | — | **{_fmt_pct(m.cross_profile_hist3_z20_accuracy)}** | — | — |",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and cross-validate the H3 History-Conditioned Preference Reward Model."
    )
    parser.add_argument(
        "--visualizer-rated",
        type=Path,
        action="append",
        default=[],
        help="File or directory of rated Visualizer.coffee shot JSON/JSONL files.",
    )
    parser.add_argument(
        "--packed-cache",
        type=Path,
        default=None,
        help="Optional packed SHA-256 rated preference `.npz` cache (loads in < 0.2s).",
    )
    parser.add_argument(
        "--save-cache",
        type=Path,
        default=None,
        help="Optional output `.npz` path to write a packed rated preference cache after parsing JSONs.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/models/preference_reward_h3.json"),
        help="Output path for the pickle-free H3 JSON artifact.",
    )
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--interaction-hidden-dim", type=int, default=32)
    parser.add_argument("--no-interaction-prior", action="store_true", help="Disable compact nonlinear interaction prior g_int(x) (legacy H3-v1).")
    parser.add_argument(
        "--nuisance-mode",
        type=str,
        default="permeability",
        choices=("none", "permeability", "full_hydraulic"),
        help="Training-only grind-nuisance head dropped at export (default: permeability).",
    )
    parser.add_argument("--no-hist-grind-weight", action="store_true", help="Disable learned down-weighting of grind-changed history pairs during training.")
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--max-history-pairs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=3e-2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--user-cap-pairs", type=float, default=25.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--run-audit", action="store_true", help="Run full parity/antisymmetry/gate audit after training.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    sources: list[PreferenceRewardSource] = []
    if args.packed_cache is not None:
        sources.append(PackedPreferenceRewardSource(args.packed_cache))
    if args.visualizer_rated:
        vis_src = VisualizerPreferenceRewardSource(args.visualizer_rated)
        if args.save_cache is not None:
            shots = vis_src.load_rated_shots()
            pairs = vis_src.load_preference_pairs()
            summary = build_packed_preference_cache(shots, pairs, args.save_cache)
            if args.verbose:
                print(
                    f"[cache] wrote {summary.cache_path} ({summary.npz_bytes / 1e6:.2f} MB, "
                    f"{summary.shot_count} shots, {summary.decisive_pair_count} decisive pairs / "
                    f"{summary.user_count} users, sha256={summary.npz_sha256[:12]}...)",
                    flush=True,
                )
        sources.append(vis_src)

    if not sources:
        parser.error("provide at least one of --packed-cache or --visualizer-rated")

    config = PreferenceRewardConfig(
        hidden_dim=args.hidden_dim,
        emb_dim=args.emb_dim,
        dropout=args.dropout,
        max_history_pairs=args.max_history_pairs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        cv_folds=args.cv_folds,
        user_cap_pairs=args.user_cap_pairs,
        use_interaction_prior=not args.no_interaction_prior,
        interaction_hidden_dim=args.interaction_hidden_dim,
        nuisance_mode=args.nuisance_mode,
        use_hist_grind_weight=not args.no_hist_grind_weight,
        device=args.device,
        seed=args.seed,
    )
    store = FilePreferenceRewardStore(args.out)

    def _log(msg: str) -> None:
        if args.verbose:
            print(msg, flush=True)

    service = PreferenceRewardTrainingService(
        sources=sources,
        store=store,
        config=config,
        progress_callback=_log if args.verbose else None,
    )
    report = service.run()
    print(format_reward_report(report))
    if args.run_audit:
        import json as _json
        from espresso_rl.domain.model_audit import format_preference_reward_audit_markdown
        from espresso_rl.optimizers.model_auditor import audit_preference_reward

        t_ld = time.perf_counter()
        reloaded = store.load_artifact()
        ld_ms = (time.perf_counter() - t_ld) * 1000.0
        assert reloaded is not None
        all_rated_shots = [s for src in sources for s in src.load_rated_shots()]
        all_pref_pairs = [p for src in sources for p in src.load_preference_pairs()]
        audit_rep = audit_preference_reward(
            reloaded,
            oof_metrics=report.metrics,
            rated_shots=all_rated_shots,
            preference_pairs=all_pref_pairs,
            artifact_bytes=args.out.stat().st_size if args.out.is_file() else 0,
            load_ms=ld_ms,
        )
        md = format_preference_reward_audit_markdown(audit_rep)
        args.out.with_suffix(".audit.json").write_text(_json.dumps(audit_rep.to_dict(), indent=2), encoding="utf-8")
        args.out.with_suffix(".audit.md").write_text(md + "\n", encoding="utf-8")
        print("\n" + md)
    if args.verbose:
        print(f"\nElapsed: {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
