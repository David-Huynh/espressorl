"""Offline CLI to train & audit the Step 3 Closed-Loop Recurrent REDQ NEUBAY Actor-Critic.

Lives outside the hexagonal core (adapter/CLI layer).
Wires the frozen K=100 NEUBAY Hydraulic World Model + frozen H3 Preference Reward Model +
packed real shot/history caches, trains a recurrent REDQ policy across all K=100 models
(zero explicit conservatism penalties; hard hardware safety clamping on every tick), and
prints the full unseen-user reward gain + Anti-Hack Sanity Table.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

from espresso_rl.adapters.file_neubay_policy_store import FileNeubayPolicyStore
from espresso_rl.adapters.file_sequence_preference_reward_store import (
    FileSequencePreferenceRewardStore,
)
from espresso_rl.adapters.gaggimate_shot_export import FileHydraulicWorldModelStore
from espresso_rl.adapters.packed_hydraulic_cache import PackedHydraulicCacheSource
from espresso_rl.adapters.visualizer_preference_reward_source import (
    FilePreferenceRewardStore,
    PackedPreferenceRewardSource,
)
from espresso_rl.application.neubay_policy_training import (
    NeubayPolicyTrainingReport,
    NeubayPolicyTrainingService,
)
from espresso_rl.domain.neubay_policy import DistributionSummary, PolicySafetyConfig
from espresso_rl.optimizers.neubay_actor_critic import NeubayTrainingConfig


def _fmt_dist(d: DistributionSummary, unit: str = "") -> str:
    return f"{d.mean:.2f}{unit} ({d.p05:.1f} / {d.p50:.1f} / {d.p95:.1f})"


def format_neubay_policy_report(report: NeubayPolicyTrainingReport) -> str:
    m = report.metrics
    ha = m.human_audit
    aa = m.actor_audit
    lines = [
        "# Step 3 Closed-Loop Recurrent REDQ NEUBAY Policy Report",
        "",
        f"- Matched rated hydraulic contexts: **{report.total_matched_contexts}** "
        f"(train={report.train_context_count} [{report.train_user_count} users], "
        f"eval={report.eval_context_count} [{report.eval_user_count} unseen users])",
        f"- World model ensemble: **K={m.world_model_ensemble_size}** (all K models active; zero explicit conservatism)",
        f"- Unseen-user H3 taste reward (`n={m.eval_episodes}`): Human `{m.mean_h3_reward_human:+.4f}` -> "
        f"**Actor `{m.mean_h3_reward_actor:+.4f}`** (gain **`{m.mean_h3_reward_gain:+.4f}`**, "
        f"win rate **`{100.0 * m.actor_win_rate_vs_human:.1f}%`**, CVaR-10% `{m.actor_cvar10_reward:+.4f}`)",
        f"- Unseen-user slice breakdown: Cold `hist==0` (`n={m.cold_eval_episodes}`): gain `{m.cold_h3_reward_gain:+.4f}` / win `{100.0 * m.cold_win_rate_vs_human:.1f}%` | "
        f"Warm `hist>=1` (`n={m.warm_eval_episodes}`): gain `{m.warm_h3_reward_gain:+.4f}` / win `{100.0 * m.warm_win_rate_vs_human:.1f}%`",
        f"- History personalization action shift (opposite `H_bean`): single-step L1 `{m.history_personalization_action_l1:.4f}` | full-rollout L1 `{m.rollout_personalization_action_l1:.4f}`",
        f"- Artifact saved: `{report.artifact_saved}` (`training_steps={report.artifact.training_steps}`)",
        "",
        "## Anti-Hack Sanity Audit (Mean & p05 / p50 / p95 — Frozen Unseen Users)",
        "",
        "| Metric | Real Human Shots | Closed-Loop NEUBAY Actor |",
        "| :--- | ---: | ---: |",
        f"| `shot_time_s` | {_fmt_dist(ha.shot_time_s, 's')} | {_fmt_dist(aa.shot_time_s, 's')} |",
        f"| `peak_pressure_bar` | {_fmt_dist(ha.peak_pressure_bar, 'b')} | {_fmt_dist(aa.peak_pressure_bar, 'b')} |",
        f"| `mean_pressure_bar` | {_fmt_dist(ha.mean_pressure_bar, 'b')} | {_fmt_dist(aa.mean_pressure_bar, 'b')} |",
        f"| `final_yield_g` | {_fmt_dist(ha.final_yield_g, 'g')} | {_fmt_dist(aa.final_yield_g, 'g')} |",
        f"| `brew_ratio` | {_fmt_dist(ha.brew_ratio, 'x')} | {_fmt_dist(aa.brew_ratio, 'x')} |",
        f"| `mean_slew_bar_s` | {_fmt_dist(ha.mean_slew_bar_s, 'b/s')} | {_fmt_dist(aa.mean_slew_bar_s, 'b/s')} |",
        f"| `max |z_feat|` (H3 manifold) | {_fmt_dist(ha.max_abs_z_feat, 's')} | {_fmt_dist(aa.max_abs_z_feat, 's')} |",
        f"| `safety_violations` | {ha.safety_violations} | **{aa.safety_violations}** |",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train and audit the Step 3 Closed-Loop Recurrent REDQ NEUBAY Actor-Critic."
    )
    parser.add_argument("--hydraulic-cache", type=Path, required=True, help="Packed hydraulic corpus `.npz` path.")
    parser.add_argument("--rated-cache", type=Path, required=True, help="Packed rated preference corpus `.npz` path.")
    parser.add_argument("--world-model", type=Path, required=True, help="Trained K=100 world-model `.json` checkpoint.")
    parser.add_argument("--reward-model", type=Path, required=True, help="Trained H3 preference reward `.json` artifact.")
    parser.add_argument(
        "--sequence-reward-model",
        type=Path,
        default=None,
        help="Optional trained A3 K_R Sequence RbRL preference reward `.json` ensemble for dense per-step LCB rewards.",
    )
    parser.add_argument(
        "--sequence-lcb-beta",
        type=float,
        default=None,
        help="Optional LCB uncertainty penalty override (mean - beta * std) for --sequence-reward-model.",
    )
    parser.add_argument(
        "--use-sequence-history-encoder",
        action="store_true",
        help="Encode the Actor's bean taste history using A3's representative trajectory encoder instead of H3-v2.",
    )
    parser.add_argument(
        "--centered-par",
        action="store_true",
        help="Use zero-centered terminal Preference-Anchored Reward tanh((R - R_ref)/2) with observable bean-context R_ref.",
    )
    parser.add_argument(
        "--zero-center-entropy",
        action="store_true",
        help="Zero-center the SAC target entropy baseline (-alpha * (log_pi + target_entropy)) to eliminate variable-horizon duration bias.",
    )
    parser.add_argument(
        "--equipped-soup-real-prob",
        type=float,
        default=0.0,
        help="Fraction of real replay batches drawn from Equipped-SOUP tagged Flow-Mode SOUP shots [0.0, 0.5] (also balances synthetic SOUP conditioning).",
    )
    parser.add_argument(
        "--control-mode-randomization-prob",
        type=float,
        default=0.0,
        help="Fraction of Dual-Limit Adaptive rollouts (and pure real shots) randomized into Pressure-Only / Flow-Only action-corridor constraints [0.0, 0.8].",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/models/neubay_actor_v1.json"),
        help="Output path for the pickle-free NEUBAY actor JSON artifact.",
    )
    parser.add_argument("--rnn-hidden-dim", type=int, default=128)
    parser.add_argument("--mlp-hidden-dim", type=int, default=128)
    parser.add_argument("--critic-ensemble-size", type=int, default=10)
    parser.add_argument("--redq-subset-size", type=int, default=2)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--critic-lr", type=float, default=1e-4)
    parser.add_argument("--rnn-lr", type=float, default=3e-5)
    parser.add_argument("--alpha-lr", type=float, default=1e-3)
    parser.add_argument("--initial-alpha", type=float, default=0.01)
    parser.add_argument("--reward-scale", type=float, default=10.0)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--real-data-ratio", type=float, default=0.5)
    parser.add_argument("--td-lambda", type=float, default=0.95)
    parser.add_argument("--rollout-batch-size", type=int, default=64)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--updates-per-iter", type=int, default=10)
    parser.add_argument("--warmup-batches", type=int, default=8)
    parser.add_argument("--max-contexts", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--history-sample-prob", type=float, default=None)
    parser.add_argument("--skip-bean-context", action="store_true", help="Skip-connect static BeanTasteContext directly into Actor & Critic MLP heads.")
    parser.add_argument("--dual-limit", action="store_true", help="Enable 4D Dual-Limit [pressure_cap, flow_cap, yield_stop, pump_mode] + BrewStylePrior conditioning.")
    parser.add_argument("--soup-sample-prob", type=float, default=None, help="Optional fraction of training samples drawn from low-pressure SOUP shots.")
    parser.add_argument("--style-randomization-prob", type=float, default=0.35, help="Fraction of Dual-Limit imagined rollouts randomized across BrewStylePrior presets.")
    parser.add_argument(
        "--history-encoding-mode",
        type=str,
        default="legacy_mean_diff",
        choices=("legacy_mean_diff", "winner_summary", "deepsets_attention", "deepsets_h3_only", "deepsets_bag"),
        help="Preference history encoder: legacy_mean_diff (v5), winner_summary (v6a), deepsets_attention (v6b/c), deepsets_h3_only (v6.1), or deepsets_bag (v7 multi-shot).",
    )
    parser.add_argument(
        "--bracketed-history-prob",
        type=float,
        default=0.0,
        help="Fraction of imagined K=100 rollouts using train-only bracketed interior-style histories.",
    )
    parser.add_argument("--bag-horizon", type=int, default=1, help="Multi-shot bag horizon M (>1 enables True Multi-Shot Bag NEUBAY).")
    parser.add_argument("--bag-rollout-ratio", type=float, default=0.0, help="Fraction of model rollouts allocated to sequential multi-shot bags.")
    parser.add_argument("--bag-gamma", type=float, default=0.92, help="Shot-to-shot discount factor across shots in the same bag.")
    parser.add_argument("--bag-td-lambda", type=float, default=0.70, help="Cross-shot TD(lambda) trace factor for multi-shot bag credit assignment.")
    parser.add_argument("--bag-synth-style-prob", type=float, default=0.30, help="Fraction of bag rollouts using train-only synthetic style targets.")
    parser.add_argument("--bag-rollout-batch-size", type=int, default=16, help="Number of parallel M-shot bags rolled out per rollout cycle.")
    parser.add_argument("--bag-rollout-every", type=int, default=1, help="Roll out fresh multi-shot bags every N iterations (amortizes GPU launch overhead).")
    parser.add_argument("--max-bag-buffer-bags", type=int, default=512, help="Rolling capacity of sequential bag replay buffer.")
    parser.add_argument("--actor-owns-yield", action="store_true", help="2D [grind, dose] CPBO mode: Actor owns yield across [1.0x, 4.0x] dose with zero external yield hint.")
    parser.add_argument("--min-yield-mult", type=float, default=None, help="Override PolicySafetyConfig.min_yield_ratio_mult (e.g. 0.65 for -35%%).")
    parser.add_argument("--max-yield-mult", type=float, default=None, help="Override PolicySafetyConfig.max_yield_ratio_mult (e.g. 1.45 for +45%%).")
    parser.add_argument("--ou-rho-pressure", type=float, default=0.97, help="OU temporal correlation for rollout pressure exploration [0, 1).")
    parser.add_argument("--ou-rho-flow", type=float, default=0.97, help="OU temporal correlation for rollout flow-cap exploration [0, 1).")
    parser.add_argument("--ou-rho-yield", type=float, default=0.995, help="OU temporal correlation for rollout yield-stop exploration [0, 1).")
    parser.add_argument("--ou-rho-mode", type=float, default=0.985, help="OU temporal correlation for rollout pump-mode exploration [0, 1).")
    parser.add_argument("--eval-user-fraction", type=float, default=0.15)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--run-audit", action="store_true", help="Run full causal/SOUP-style/6-shot-bag/CPU-parity audit after training.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    if args.actor_owns_yield:
        base_safety = PolicySafetyConfig.for_actor_owned_yield()
    else:
        base_safety = PolicySafetyConfig()
    safety_cfg = PolicySafetyConfig(
        min_pressure_bar=0.5 if args.dual_limit else base_safety.min_pressure_bar,
        max_yield_stop_g=85.0 if args.dual_limit else base_safety.max_yield_stop_g,
        max_flow_ml_s=8.0 if args.dual_limit else base_safety.max_flow_ml_s,
        min_yield_ratio_mult=args.min_yield_mult if args.min_yield_mult is not None else base_safety.min_yield_ratio_mult,
        max_yield_ratio_mult=args.max_yield_mult if args.max_yield_mult is not None else base_safety.max_yield_ratio_mult,
    )
    cfg = NeubayTrainingConfig(
        rnn_hidden_dim=args.rnn_hidden_dim,
        mlp_hidden_dim=args.mlp_hidden_dim,
        critic_ensemble_size=args.critic_ensemble_size,
        redq_subset_size=args.redq_subset_size,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        rnn_lr=args.rnn_lr,
        alpha_lr=args.alpha_lr,
        initial_alpha=args.initial_alpha,
        reward_scale=args.reward_scale,
        gamma=args.gamma,
        real_data_ratio=args.real_data_ratio,
        td_lambda=args.td_lambda,
        rollout_batch_size=args.rollout_batch_size,
        train_batch_size=args.train_batch_size,
        total_iterations=args.iterations,
        updates_per_iteration=args.updates_per_iter,
        warmup_rollout_batches=args.warmup_batches,
        eval_episode_count=args.eval_episodes,
        eval_every_iterations=args.eval_every,
        history_sample_prob=args.history_sample_prob,
        skip_bean_context=args.skip_bean_context,
        dual_limit=args.dual_limit,
        ou_rho_pressure=args.ou_rho_pressure,
        ou_rho_flow=args.ou_rho_flow,
        ou_rho_yield=args.ou_rho_yield,
        ou_rho_mode=args.ou_rho_mode,
        soup_sample_prob=args.soup_sample_prob,
        style_randomization_prob=args.style_randomization_prob,
        history_encoding_mode=args.history_encoding_mode,
        bracketed_history_prob=args.bracketed_history_prob,
        bag_horizon=args.bag_horizon,
        bag_rollout_ratio=args.bag_rollout_ratio,
        bag_gamma=args.bag_gamma,
        bag_td_lambda=args.bag_td_lambda,
        bag_synth_style_prob=args.bag_synth_style_prob,
        bag_rollout_batch_size=args.bag_rollout_batch_size,
        bag_rollout_every=args.bag_rollout_every,
        max_bag_buffer_bags=args.max_bag_buffer_bags,
        use_sequence_history_encoder=args.use_sequence_history_encoder,
        use_centered_par=args.centered_par,
        zero_center_entropy_baseline=args.zero_center_entropy,
        equipped_soup_real_prob=args.equipped_soup_real_prob,
        control_mode_randomization_prob=args.control_mode_randomization_prob,
        safety=safety_cfg,
        device=args.device,
        seed=args.seed,
    )

    def _log(msg: str) -> None:
        if args.verbose:
            print(msg, flush=True)

    seq_store = (
        FileSequencePreferenceRewardStore(args.sequence_reward_model)
        if args.sequence_reward_model is not None
        else None
    )
    service = NeubayPolicyTrainingService(
        hydraulic_source=PackedHydraulicCacheSource(args.hydraulic_cache, verify_checksum=True),
        preference_source=PackedPreferenceRewardSource(args.rated_cache, verify_checksum=True),
        world_model_store=FileHydraulicWorldModelStore(args.world_model),
        reward_store=FilePreferenceRewardStore(args.reward_model),
        policy_store=FileNeubayPolicyStore(args.out),
        sequence_reward_store=seq_store,
        sequence_lcb_beta=args.sequence_lcb_beta,
        config=cfg,
        actor_owns_yield=args.actor_owns_yield,
        eval_user_fraction=args.eval_user_fraction,
        max_contexts=args.max_contexts,
        progress_callback=_log if args.verbose else None,
    )
    report = service.run()
    print(format_neubay_policy_report(report))
    if args.run_audit:
        import json as _json
        from espresso_rl.application.neubay_policy_training import (
            build_policy_shot_contexts,
            split_contexts_by_user,
        )
        from espresso_rl.domain.model_audit import format_neubay_policy_audit_markdown
        from espresso_rl.optimizers.hydraulic_world_model_trainer import (
            VectorizedHydraulicGRUEnsemble,
            load_world_model_checkpoint,
        )
        from espresso_rl.optimizers.model_auditor import audit_neubay_policy

        t_ld = time.perf_counter()
        pol_art = FileNeubayPolicyStore(args.out).load_artifact()
        ld_ms = (time.perf_counter() - t_ld) * 1000.0
        raw_wm = FileHydraulicWorldModelStore(args.world_model).load_checkpoint()
        rew_art = FilePreferenceRewardStore(args.reward_model).load_artifact()
        seq_ens = seq_store.load_ensemble() if seq_store is not None else None
        assert pol_art is not None and raw_wm is not None and rew_art is not None
        wm_m, _ = load_world_model_checkpoint(raw_wm, device=args.device)
        assert isinstance(wm_m, VectorizedHydraulicGRUEnsemble)
        eps_all = PackedHydraulicCacheSource(args.hydraulic_cache, verify_checksum=False).list_episodes()
        pref_src = PackedPreferenceRewardSource(args.rated_cache, verify_checksum=False)
        r_shots = pref_src.load_rated_shots()
        r_pairs = pref_src.load_preference_pairs()
        ctxs = build_policy_shot_contexts(
            episodes=eps_all,
            rated_shots=r_shots,
            preference_pairs=r_pairs,
            reward_artifact=rew_art,
            actor_owns_yield=args.actor_owns_yield,
            dual_limit=args.dual_limit,
            history_encoding_mode=pol_art.history_encoding_mode,
            sequence_reward_ensemble=seq_ens,
            sequence_lcb_beta=args.sequence_lcb_beta,
            use_sequence_history_encoder=args.use_sequence_history_encoder,
            device=args.device,
            seed=args.seed,
        )
        tr_c, eval_c = split_contexts_by_user(ctxs, eval_user_fraction=args.eval_user_fraction, seed=args.seed)
        audit_rep = audit_neubay_policy(
            pol_art,
            wm_m,
            rew_art,
            eval_c,
            rated_shots=r_shots,
            preference_pairs=r_pairs,
            episodes=eps_all,
            sequence_reward_ensemble=seq_ens,
            sequence_lcb_beta=args.sequence_lcb_beta,
            reference_contexts=tr_c,
            eval_episodes=args.eval_episodes,
            artifact_bytes=args.out.stat().st_size if args.out.is_file() else 0,
            load_ms=ld_ms,
            device=args.device,
            seed=args.seed,
        )
        md = format_neubay_policy_audit_markdown(audit_rep)
        args.out.with_suffix(".audit.json").write_text(_json.dumps(audit_rep.to_dict(), indent=2), encoding="utf-8")
        args.out.with_suffix(".audit.md").write_text(md + "\n", encoding="utf-8")
        print("\n" + md)
    if args.verbose:
        print(f"\nElapsed: {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
