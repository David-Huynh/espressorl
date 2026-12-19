"""Offline CLI to train and evaluate the masked hydraulic + predictive-weight world model.

Lives outside the hexagonal core (adapter/CLI layer).
Accepts local or opt-in/consented GaggiMate v8 shot export JSON/JSONL files and/or
EspressoRL replay JSON snapshots, trains with explicit `weight_observed` modality
dropout, and reports both scale-fused and virtual-scale (predictive weight) metrics.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from espresso_rl.adapters.gaggimate_shot_export import (
    FileHydraulicWorldModelStore,
    GaggiMateExportEpisodeSource,
    ReplayShotEpisodeAdapter,
)
from espresso_rl.adapters.gaggiuino_shot_export import GaggiuinoExportEpisodeSource
from espresso_rl.adapters.packed_hydraulic_cache import PackedHydraulicCacheSource
from espresso_rl.adapters.visualizer_shot_export import VisualizerExportEpisodeSource
from espresso_rl.application.hydraulic_world_model_training import (
    HydraulicTrainingReport,
    HydraulicWorldModelTrainingService,
)
from espresso_rl.domain.hydraulic_world_model import HydraulicWorldModelEvalMetrics
from espresso_rl.optimizers.hydraulic_world_model_trainer import HydraulicWorldModelConfig
from espresso_rl.ports.hydraulic_world_model import HydraulicEpisodeSource


def _fmt_opt(value: float | None, unit: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}{unit}"


def format_training_report(report: HydraulicTrainingReport) -> str:
    def _row(label: str, m: HydraulicWorldModelEvalMetrics) -> str:
        return (
            f"| `{label}` | {m.episode_count} ({m.scale_episode_count} scale / {m.no_scale_episode_count} no-scale) | "
            f"{m.pressure_rmse_bar:.3f} | {m.pump_flow_rmse_ml_s:.3f} | "
            f"{_fmt_opt(m.scale_fused_weight_mae_g)} | {_fmt_opt(m.virtual_scale_weight_mae_g)} | "
            f"{_fmt_opt(m.virtual_scale_terminal_mae_g)} | {_fmt_opt(m.firmware_baseline_terminal_mae_g)} | "
            f"{m.non_finite_count} |"
        )

    test_note = (
        f", test={report.test_episode_count} [{report.test_scale_count} scale]"
        if report.test_metrics is not None
        else ""
    )
    lines = [
        "# Hydraulic World Model & Predictive Weight Training Report",
        "",
        f"- Loaded episodes: **{report.total_episodes_loaded}** "
        f"(train={report.train_episode_count} [{report.train_scale_count} scale], "
        f"val={report.val_episode_count} [{report.val_scale_count} scale]{test_note})",
        f"- Ensemble size: **K={report.val_metrics.ensemble_size}**",
        f"- Train loss: `{report.initial_train_loss:.4f}` -> `{report.final_train_loss:.4f}`",
        f"- Checkpoint saved: `{report.checkpoint_saved}`",
        "",
        "| Split | Episodes | P RMSE (bar) | Pump Flow RMSE (ml/s) | Fused Weight MAE (g) | Virtual-Scale Weight MAE (g) | Virtual-Scale End MAE (g) | Firmware `pf` End MAE (g) | NaNs |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        _row("train", report.train_metrics),
        _row("val", report.val_metrics),
    ]
    if report.test_metrics is not None:
        lines.append(_row("test", report.test_metrics))
    if report.val_metrics.ensemble_size > 1:
        def _ens_row(label: str, m: HydraulicWorldModelEvalMetrics) -> str:
            cov_p = "n/a" if m.pressure_interval_95_coverage is None else f"{100.0 * m.pressure_interval_95_coverage:.1f}%"
            ci_1 = "n/a" if m.pressure_ci95_half_width_bar is None else f"+/-{m.pressure_ci95_half_width_bar:.2f}b"
            cov_r = "n/a" if m.rollout_pressure_95_coverage is None else f"{100.0 * m.rollout_pressure_95_coverage:.1f}%"
            ci_r = "n/a" if m.rollout_pressure_ci95_half_width_bar is None else f"+/-{m.rollout_pressure_ci95_half_width_bar:.2f}b"
            cf_str = (
                "n/a"
                if m.counterfactual_pressure_drop_bar is None or m.counterfactual_bev_flow_delta_g_s is None
                else f"{m.counterfactual_pressure_drop_bar:+.2f}b / {m.counterfactual_bev_flow_delta_g_s:+.2f}g/s"
            )
            return (
                f"| `{label}` | {_fmt_opt(m.rollout_pressure_rmse_bar)} | {_fmt_opt(m.rollout_pump_flow_rmse_ml_s)} | "
                f"{_fmt_opt(m.rollout_virtual_weight_mae_g)} | {_fmt_opt(m.rollout_virtual_terminal_mae_g)} | "
                f"{cov_p} ({ci_1}) | {cov_r} ({ci_r}) | {_fmt_opt(m.epistemic_error_correlation)} | {cf_str} |"
            )

        lines.extend(
            [
                "",
                "## NEUBAY Ensemble Autoregressive Rollout & Posterior Calibration",
                "",
                "| Split | Rollout P RMSE (bar) | Rollout Pump RMSE (ml/s) | Rollout Weight MAE (g) | Rollout End MAE (g) | 1-Step P 95% Cov (CI) | Rollout P 95% Cov (CI) | Epi-Err Corr | CF (-3b dP / dQ_bev) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                _ens_row("train", report.train_metrics),
                _ens_row("val", report.val_metrics),
            ]
        )
        if report.test_metrics is not None:
            lines.append(_ens_row("test", report.test_metrics))
    return "\n".join(lines)


def _load_replay_source(path: Path, trust_weight: float) -> HydraulicEpisodeSource:
    # Local import keeps replay CLI helper optional.
    import json
    from espresso_rl.domain.hydraulic_control import HydraulicReplayShot
    from espresso_rl.domain.models import FixedCadenceShotSequence

    class _JsonReplaySource:
        def list_replay_shots(self) -> list[HydraulicReplayShot]:
            rows = json.loads(path.read_text(encoding="utf-8"))
            shots: list[HydraulicReplayShot] = []
            for row in rows:
                raw_seq = row.get("fixed_cadence_sequence")
                if not raw_seq:
                    continue
                try:
                    seq = FixedCadenceShotSequence.from_dict(raw_seq)
                    grind = row.get("relative_grind_steps_from_reference")
                    shots.append(
                        HydraulicReplayShot(
                            shot_id=str(row["shot_id"]),
                            timestamp=int(row["timestamp"]),
                            bean_context_id=str(row.get("bean_context_id") or "unknown_bean"),
                            grinder_context_id=str(row.get("grinder_context_id") or "unknown_grinder"),
                            profile_id=str(row.get("profile_id") or "unknown_profile"),
                            profile_label=str(row.get("profile_label") or row.get("profile_id") or "unknown"),
                            relative_grind_steps=0.0 if grind is None else float(grind),
                            dose_in_g=float(row.get("dose_in_g") or 18.0),
                            target_yield_g=float(row.get("target_yield_g") or 36.0),
                            beverage_out_g=float(row.get("beverage_out_g") or 0.0),
                            shot_end_state=str(row.get("shot_end_state") or "finished"),
                            sequence=seq,
                        )
                    )
                except ValueError:
                    continue
            return shots

    return ReplayShotEpisodeAdapter(_JsonReplaySource(), trust_weight=trust_weight)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train the masked hydraulic + predictive-weight world model on local/consented shot exports."
    )
    parser.add_argument(
        "--gaggimate-exports",
        type=Path,
        action="append",
        default=[],
        help="File or directory of external/consented GaggiMate v8 JSON/JSONL shot exports (low trust weight).",
    )
    parser.add_argument(
        "--local-gaggimate-exports",
        type=Path,
        action="append",
        default=[],
        help="File or directory of your own local GaggiMate v8 JSON/JSONL shot exports (trust_weight=1.0).",
    )
    parser.add_argument(
        "--gaggiuino-exports",
        type=Path,
        action="append",
        default=[],
        help="File or directory of external Gaggiuino shot JSON/JSONL exports (low trust weight).",
    )
    parser.add_argument(
        "--local-gaggiuino-exports",
        type=Path,
        action="append",
        default=[],
        help="File or directory of your own local Gaggiuino shot JSON/JSONL exports (trust_weight=1.0).",
    )
    parser.add_argument(
        "--visualizer-exports",
        type=Path,
        action="append",
        default=[],
        help="File or directory of Visualizer.coffee / Decent downloaded shot JSON/JSONL exports (low trust weight).",
    )
    parser.add_argument(
        "--packed-cache",
        type=Path,
        action="append",
        default=[],
        help="Path to a packed ragged `.npz` hydraulic cache built by `scripts/build_hydraulic_cache.py`.",
    )
    parser.add_argument(
        "--replay-json",
        type=Path,
        default=None,
        help="Optional EspressoRL fixed-cadence replay JSON snapshot (trust_weight=1.0).",
    )
    parser.add_argument(
        "--community-trust-weight",
        type=float,
        default=0.25,
        help="Trust weight in (0, 1] assigned to external --gaggimate-exports (default: 0.25).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/models/hydraulic_world_model.json"),
        help="Output path for the pickle-free JSON checkpoint (metrics written alongside).",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--num-layers", type=int, default=1, choices=(1, 2))
    parser.add_argument("--ensemble-size", type=int, default=1, help="NEUBAY ensemble size K (e.g. 100 on GPU; default 1).")
    parser.add_argument(
        "--ensemble-pool-size",
        type=int,
        default=None,
        help="Optional initial NEUBAY pool size M >= K to prune down to top K by val rollout error (e.g. 128 -> 100).",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="NEUBAY/MOBILE early-stopping patience on val rollout error (0 disables; e.g. 5).",
    )
    parser.add_argument(
        "--early-stopping-min-rel-delta",
        type=float,
        default=0.01,
        help="Minimum relative val rollout improvement required to reset early-stopping patience (default: 0.01).",
    )
    parser.add_argument("--prior-anchor-weight", type=float, default=1e-3, help="Anchored-MAP prior L2 weight around init.")
    parser.add_argument("--no-bootstrap", action="store_true", help="Disable per-member Poisson bootstrap weights.")
    parser.add_argument("--aleatoric-nll-weight", type=float, default=0.15, help="Weight on Huberized heteroscedastic NLL.")
    parser.add_argument("--rollout-prefix-steps", type=int, default=12, help="Prefix steps (4 Hz) for autoregressive rollout eval.")
    parser.add_argument(
        "--scheduled-sampling-prob",
        type=float,
        default=0.75,
        help="Peak probability of pushforward autoregressive rollout batches during ensemble training (default: 0.75).",
    )
    parser.add_argument("--max-episode-steps", type=int, default=240, help="Max ticks per episode in padded training batches.")
    parser.add_argument(
        "--low-pressure-loss-boost",
        type=float,
        default=3.0,
        help="Regime-stratified loss multiplier for low-pressure SOUP shots (<= 3.5 bar; default: 3.0).",
    )
    parser.add_argument("--legacy-single-limit", action="store_true", help="Disable dual-limit + mass-continuity physics head.")
    parser.add_argument(
        "--legacy-uncausal-puck",
        action="store_true",
        help="Disable causal G_0-pinned puck-permeability sub-network (legacy v1 behavior).",
    )
    parser.add_argument(
        "--legacy-no-poroelastic-flow",
        action="store_true",
        help="Disable v4 poroelastic compaction & Flow-Mode Darcy backpressure physics (legacy v3 behavior).",
    )
    parser.add_argument(
        "--puck-hidden-dim",
        type=int,
        default=16,
        help="Hidden width of the causal G_0-pinned puck-permeability MLP (default: 16).",
    )
    parser.add_argument("--device", type=str, default="auto", help="Torch device: auto, cuda, or cpu (default: auto).")
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional deterministic episode subsample cap.")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--modality-dropout", type=float, default=0.5)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.15,
        help="Frozen unseen-group test split fraction untouched by early stopping / pool pruning (default: 0.15; 0 disables).",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--run-audit", action="store_true", help="Run full horizon-ladder / regime / CPU-parity audit after training.")
    parser.add_argument("--verbose", action="store_true", help="Print per-epoch training progress.")
    args = parser.parse_args(argv)

    sources: list[HydraulicEpisodeSource] = []
    if args.gaggimate_exports:
        sources.append(
            GaggiMateExportEpisodeSource(
                args.gaggimate_exports,
                trust_weight=args.community_trust_weight,
                source_adapter="gaggimate_export_v8_external",
            )
        )
    if args.local_gaggimate_exports:
        sources.append(
            GaggiMateExportEpisodeSource(
                args.local_gaggimate_exports,
                trust_weight=1.0,
                source_adapter="gaggimate_export_v8_local",
            )
        )
    if args.gaggiuino_exports:
        sources.append(
            GaggiuinoExportEpisodeSource(
                args.gaggiuino_exports,
                trust_weight=args.community_trust_weight,
                source_adapter="gaggiuino_export_external",
            )
        )
    if args.local_gaggiuino_exports:
        sources.append(
            GaggiuinoExportEpisodeSource(
                args.local_gaggiuino_exports,
                trust_weight=1.0,
                source_adapter="gaggiuino_export_local",
            )
        )
    if args.visualizer_exports:
        sources.append(
            VisualizerExportEpisodeSource(
                args.visualizer_exports,
                trust_weight=args.community_trust_weight,
                source_adapter="visualizer_export_external",
            )
        )
    if args.packed_cache:
        for cache_path in args.packed_cache:
            sources.append(PackedHydraulicCacheSource(cache_path))
    if args.replay_json is not None:
        sources.append(_load_replay_source(args.replay_json, trust_weight=1.0))

    if not sources:
        parser.error(
            "provide at least one of --packed-cache, --gaggimate-exports, --local-gaggimate-exports, "
            "--gaggiuino-exports, --local-gaggiuino-exports, --visualizer-exports, or --replay-json"
        )

    config = HydraulicWorldModelConfig(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        ensemble_size=args.ensemble_size,
        ensemble_pool_size=args.ensemble_pool_size,
        epochs=args.epochs,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_rel_delta=args.early_stopping_min_rel_delta,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        prior_anchor_weight=args.prior_anchor_weight,
        use_bootstrap=not args.no_bootstrap,
        aleatoric_nll_weight=args.aleatoric_nll_weight,
        scale_modality_dropout_prob=args.modality_dropout,
        rollout_prefix_steps=args.rollout_prefix_steps,
        scheduled_sampling_prob=args.scheduled_sampling_prob,
        max_episode_steps=args.max_episode_steps,
        dual_limit_physics=not args.legacy_single_limit,
        causal_puck_permeability=not args.legacy_uncausal_puck,
        poroelastic_flow_physics=not args.legacy_no_poroelastic_flow,
        puck_hidden_dim=args.puck_hidden_dim,
        low_pressure_loss_boost=args.low_pressure_loss_boost,
        device=args.device,
        seed=args.seed,
    )
    store = FileHydraulicWorldModelStore(args.out)

    def _on_epoch(ep_idx: int, total_ep: int, loss_val: float) -> None:
        if args.verbose and (ep_idx == 1 or ep_idx == total_ep or ep_idx % max(1, total_ep // 10) == 0):
            print(f"[epoch {ep_idx:3d}/{total_ep}] mean_member_loss={loss_val:.4f}", flush=True)

    service = HydraulicWorldModelTrainingService(
        sources=sources,
        store=store,
        config=config,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        max_episodes=args.max_episodes,
        progress_callback=_on_epoch if args.verbose else None,
    )
    report = service.run()
    print(format_training_report(report))
    if args.run_audit and args.ensemble_size > 1:
        import json as _json
        import time as _time
        from espresso_rl.application.hydraulic_world_model_training import split_episodes_train_val_test
        from espresso_rl.domain.model_audit import format_world_model_audit_markdown
        from espresso_rl.optimizers.hydraulic_world_model_trainer import (
            VectorizedHydraulicGRUEnsemble,
            load_world_model_checkpoint,
        )
        from espresso_rl.optimizers.model_auditor import audit_world_model

        t_ld = _time.perf_counter()
        raw_ckpt = store.load_checkpoint()
        assert raw_ckpt is not None
        wm_m, wm_cfg = load_world_model_checkpoint(raw_ckpt, device=args.device)
        ld_ms = (_time.perf_counter() - t_ld) * 1000.0
        if isinstance(wm_m, VectorizedHydraulicGRUEnsemble):
            all_eps = [ep for src in sources for ep in src.list_episodes()]
            _tr_e, val_e, test_e = split_episodes_train_val_test(
                all_eps,
                val_fraction=args.val_fraction,
                test_fraction=args.test_fraction,
                seed=args.seed,
            )
            eval_e = test_e if test_e else val_e
            audit_rep = audit_world_model(
                wm_m,
                eval_e,
                artifact_bytes=args.out.stat().st_size if args.out.is_file() else 0,
                load_ms=ld_ms,
                prefix_steps=wm_cfg.rollout_prefix_steps,
                device=args.device,
            )
            md = format_world_model_audit_markdown(audit_rep)
            args.out.with_suffix(".audit.json").write_text(_json.dumps(audit_rep.to_dict(), indent=2), encoding="utf-8")
            args.out.with_suffix(".audit.md").write_text(md + "\n", encoding="utf-8")
            print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
