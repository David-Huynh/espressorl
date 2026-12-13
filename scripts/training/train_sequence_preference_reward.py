"""Offline CLI to train & audit the K_R-member Extraction-Physics Sequence RbRL Preference Reward Ensemble (`A3`).

Lives outside the hexagonal core (adapter/CLI layer).
Wires packed hydraulic + rated preference caches, runs strictly-disjoint unseen-user k-fold CV,
and exports a pickle-free `espresso_rl_sequence_reward_ensemble_v1` JSON artifact + full Taste Sanity Audit.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

from espresso_rl.adapters.file_sequence_preference_reward_store import FileSequencePreferenceRewardStore
from espresso_rl.adapters.packed_hydraulic_cache import PackedHydraulicCacheSource
from espresso_rl.adapters.visualizer_preference_reward_source import PackedPreferenceRewardSource
from espresso_rl.application.sequence_preference_reward_training import SequencePreferenceRewardTrainingService
from espresso_rl.domain.model_audit import format_sequence_reward_audit_markdown
from espresso_rl.optimizers.model_auditor import audit_sequence_preference_reward
from espresso_rl.optimizers.sequence_preference_reward_trainer import SequencePreferenceRewardConfig


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and audit the K_R-member Extraction-Physics Sequence RbRL Preference Reward Ensemble."
    )
    parser.add_argument("--hydraulic-cache", type=Path, required=True, help="Packed hydraulic corpus `.npz` path.")
    parser.add_argument("--rated-cache", type=Path, required=True, help="Packed rated preference corpus `.npz` path.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/models/sequence_reward_rbrl_k5.json"),
        help="Output path for the pickle-free Sequence RbRL ensemble JSON artifact.",
    )
    parser.add_argument(
        "--encoder-type",
        type=str,
        choices=("mlp", "tcn"),
        default="tcn",
        help="Sequence step encoder architecture: 'tcn' (v2 Causal-TCN-13D + term_11d) or 'mlp' (legacy v1 10D + term_8d).",
    )
    parser.add_argument("--step-hidden-dim", type=int, default=32)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--phi-hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.18)
    parser.add_argument("--max-history-pairs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--pump-flow-gain-aug", type=float, default=0.15)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--user-cap-pairs", type=float, default=25.0)
    parser.add_argument("--lcb-beta", type=float, default=0.75)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--run-audit", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    hyd_src = PackedHydraulicCacheSource(args.hydraulic_cache, verify_checksum=True)
    pref_src = PackedPreferenceRewardSource(args.rated_cache, verify_checksum=True)
    store = FileSequencePreferenceRewardStore(args.out)

    cfg = SequencePreferenceRewardConfig(
        encoder_type=args.encoder_type,
        step_hidden_dim=args.step_hidden_dim,
        emb_dim=args.emb_dim,
        phi_hidden_dim=args.phi_hidden_dim,
        dropout=args.dropout,
        max_history_pairs=args.max_history_pairs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        cv_folds=args.cv_folds,
        user_cap_pairs=args.user_cap_pairs,
        default_lcb_beta=args.lcb_beta,
        pump_flow_gain_aug_range=args.pump_flow_gain_aug,
        device=args.device,
        seed=args.seed,
    )

    def _log(msg: str) -> None:
        if args.verbose:
            print(msg, flush=True)

    service = SequencePreferenceRewardTrainingService(
        hydraulic_sources=[hyd_src],
        preference_sources=[pref_src],
        store=store,
        config=cfg,
        progress_callback=_log if args.verbose else None,
    )
    report = service.run()
    m = report.metrics
    print(
        f"# Sequence RbRL Ensemble K_R={report.ensemble.ensemble_size} Trained "
        f"(rep={report.ensemble.representative_index}, T={m.temperature:.3f})\n"
        f"- Unseen-user OOF ({m.total_queries} queries / {m.unseen_user_count} users): "
        f"ALL={100.0 * m.overall_accuracy:.2f}% | z>=2={100.0 * (m.z20_accuracy or 0.0):.2f}% | "
        f"NLL={m.calibrated_nll:.4f} | Cold={100.0 * (m.hist0_accuracy or 0.0):.2f}% | "
        f"H>=5={100.0 * (m.hist5_accuracy or 0.0):.2f}% | Cross+H3={100.0 * (m.cross_profile_hist3_accuracy or 0.0):.2f}%",
        flush=True,
    )
    if args.run_audit:
        t_ld = time.perf_counter()
        reloaded = store.load_ensemble()
        ld_ms = (time.perf_counter() - t_ld) * 1000.0
        assert reloaded is not None
        all_eps = hyd_src.list_episodes()
        all_shots = pref_src.load_rated_shots()
        all_pairs = pref_src.load_preference_pairs()
        audit_rep = audit_sequence_preference_reward(
            reloaded,
            oof_metrics=report.metrics,
            episodes=all_eps,
            rated_shots=all_shots,
            preference_pairs=all_pairs,
            lcb_beta=args.lcb_beta,
            device=args.device,
            artifact_bytes=args.out.stat().st_size if args.out.is_file() else 0,
            load_ms=ld_ms,
        )
        md = format_sequence_reward_audit_markdown(audit_rep)
        args.out.with_suffix(".audit.json").write_text(json.dumps(audit_rep.to_dict(), indent=2), encoding="utf-8")
        args.out.with_suffix(".audit.md").write_text(md + "\n", encoding="utf-8")
        print("\n" + md, flush=True)
    if args.verbose:
        print(f"\nElapsed: {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
