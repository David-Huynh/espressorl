"""Productionized Model Audit & Release-Gate CLI for EspressoRL.

Audits any combination of:
  1. K-member NEUBAY Hydraulic World Model (`--world-model`)
  2. H3 History-Conditioned Preference Reward Model (`--reward-model`)
  3. Step 3 Closed-Loop Recurrent REDQ NEUBAY Policy (`--policy`)

Writes `<artifact>.audit.json` and `<artifact>.audit.md` alongside each audited model,
prints the full human-readable scorecard, and returns non-zero when `--strict-gates` is
passed and any release gate fails.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

from espresso_rl.adapters.file_neubay_policy_store import FileNeubayPolicyStore
from espresso_rl.adapters.file_sequence_preference_reward_store import FileSequencePreferenceRewardStore
from espresso_rl.adapters.gaggimate_shot_export import FileHydraulicWorldModelStore
from espresso_rl.adapters.packed_hydraulic_cache import PackedHydraulicCacheSource
from espresso_rl.adapters.visualizer_preference_reward_source import (
    FilePreferenceRewardStore,
    PackedPreferenceRewardSource,
)
from espresso_rl.application.hydraulic_world_model_training import split_episodes_train_val_test
from espresso_rl.application.neubay_policy_training import (
    build_policy_shot_contexts,
    split_contexts_by_user,
)
from espresso_rl.domain.model_audit import (
    format_neubay_policy_audit_markdown,
    format_preference_reward_audit_markdown,
    format_sequence_reward_audit_markdown,
    format_unified_stackelberg_audit_markdown,
    format_world_model_audit_markdown,
)
from espresso_rl.domain.neubay_policy import HISTORY_ENCODER_SEQUENCE_A3
from espresso_rl.domain.preference_reward import PreferenceRewardEvalMetrics
from espresso_rl.domain.stackelberg_follower_value import FollowerValueSurfaceArtifact
from espresso_rl.optimizers.hydraulic_world_model_trainer import (
    VectorizedHydraulicGRUEnsemble,
    load_world_model_checkpoint,
)
from espresso_rl.optimizers.model_auditor import (
    audit_neubay_policy,
    audit_preference_reward,
    audit_sequence_preference_reward,
    audit_unified_stackelberg,
    audit_world_model,
)
from espresso_rl.optimizers.preference_reward_trainer import PreferenceRewardConfig


def _write_audit_artifacts(model_path: Path, payload: dict, markdown: str) -> None:
    json_path = model_path.with_suffix(".audit.json")
    md_path = model_path.with_suffix(".audit.md")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(markdown + "\n", encoding="utf-8")


def _load_saved_h3_metrics(reward_path: Path) -> PreferenceRewardEvalMetrics | None:
    mpath = reward_path.with_suffix(".metrics.json")
    if not mpath.is_file():
        return None
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    return PreferenceRewardEvalMetrics(
        total_queries=int(raw["total_queries"]),
        unseen_user_count=int(raw["unseen_user_count"]),
        overall_accuracy=float(raw["overall_accuracy"]),
        z12_accuracy=raw.get("z12_accuracy"),
        z20_accuracy=raw.get("z20_accuracy"),
        high_contrast_accuracy=raw.get("high_contrast_accuracy"),
        calibrated_nll=float(raw["calibrated_nll"]),
        temperature=float(raw["temperature"]),
        hist0_count=int(raw.get("hist0_count", 0)),
        hist0_accuracy=raw.get("hist0_accuracy"),
        hist1_count=int(raw.get("hist1_count", 0)),
        hist1_accuracy=raw.get("hist1_accuracy"),
        hist3_count=int(raw.get("hist3_count", 0)),
        hist3_accuracy=raw.get("hist3_accuracy"),
        hist5_count=int(raw.get("hist5_count", 0)),
        hist5_accuracy=raw.get("hist5_accuracy"),
        hist5_z20_accuracy=raw.get("hist5_z20_accuracy"),
        hist5_nll=raw.get("hist5_nll"),
        same_profile_count=int(raw.get("same_profile_count", 0)),
        same_profile_accuracy=raw.get("same_profile_accuracy"),
        cross_profile_count=int(raw.get("cross_profile_count", 0)),
        cross_profile_accuracy=raw.get("cross_profile_accuracy"),
        cross_profile_z20_accuracy=raw.get("cross_profile_z20_accuracy"),
        cross_profile_nll=raw.get("cross_profile_nll"),
        cross_profile_hist3_count=int(raw.get("cross_profile_hist3_count", 0)),
        cross_profile_hist3_accuracy=raw.get("cross_profile_hist3_accuracy"),
        cross_profile_hist3_z20_accuracy=raw.get("cross_profile_hist3_z20_accuracy"),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run production audits and release gates on EspressoRL models.")
    parser.add_argument("--hydraulic-cache", type=Path, default=Path("data/cache/hydraulic_corpus_v1.npz"))
    parser.add_argument("--rated-cache", type=Path, default=Path("data/cache/rated_preference_corpus_v2.npz"))
    parser.add_argument("--world-model", type=Path, default=None, help="Audit this K-member world model JSON.")
    parser.add_argument("--reward-model", type=Path, default=None, help="Audit this H3 preference reward JSON.")
    parser.add_argument("--sequence-reward", type=Path, default=None, help="Audit this A3 Sequence RbRL reward ensemble JSON (also used as primary or cross-family judge for policy audits).")
    parser.add_argument("--policy", type=Path, default=None, help="Audit this Step 3 NEUBAY Actor JSON.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Audit default production world-model, H3 reward-model, A3 sequence-reward, and policy paths.",
    )
    parser.add_argument("--run-h3-cv", action="store_true", help="Re-run leak-free 5-fold H3 unseen-user CV during audit.")
    parser.add_argument("--wm-max-episodes", type=int, default=512)
    parser.add_argument("--policy-eval-episodes", type=int, default=256)
    parser.add_argument("--policy-bags", type=int, default=48)
    parser.add_argument("--actor-owns-yield", action="store_true", help="Evaluate policy contexts using dose-anchored nominal yield.")
    parser.add_argument("--sequence-lcb-beta", type=float, default=None, help="Optional LCB beta override for A3 scoring.")
    parser.add_argument("--skip-disturbance", action="store_true", help="Skip mid-shot channeling/choke disturbance rejection audit.")
    parser.add_argument("--skip-manifold", action="store_true", help="Skip 4-signal L2-Cond base_emb latent manifold & mass-conservation audit.")
    parser.add_argument("--unified-benchmark", action="store_true", help="Run the 7-journey zero-history bidirectional Unified Stackelberg closed-loop audit.")
    parser.add_argument("--unified-modes", type=str, default="adaptive", help="Comma-separated pump modes for --unified-benchmark (e.g. adaptive or adaptive,pressure_only,flow_only).")
    parser.add_argument("--unified-bags", type=int, default=12, help="Number of bags per journey for --unified-benchmark.")
    parser.add_argument("--follower-value", type=Path, default=None, help="Path to follower_value_v10.json for --unified-benchmark.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--strict-gates", action="store_true", help="Exit with code 2 if any release gate fails.")
    parser.add_argument("--no-verify-checksum", action="store_true", help="Skip SHA-256 verification for faster repeat audits.")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    wm_path = args.world_model
    rew_path = args.reward_model
    seq_rew_path = args.sequence_reward
    pol_path = args.policy
    def _first_existing(paths: Sequence[Path]) -> Path:
        for p in paths:
            if p.is_file():
                return p
        return paths[0]

    if args.all:
        wm_path = wm_path or _first_existing(
            (
                repo_root / "data/models/hydraulic_world_model_k100_v4.json",
                repo_root / "data/models/hydraulic_world_model_k100_v3.json",
                repo_root / "data/models/hydraulic_world_model_k100_v2.json",
            )
        )
        rew_path = rew_path or (repo_root / "data/models/preference_reward_h3_v2.json")
        seq_rew_path = seq_rew_path or _first_existing(
            (
                repo_root / "data/models/sequence_reward_tcn_v10_k5.json",
                repo_root / "data/models/sequence_reward_rbrl_k5.json",
            )
        )
        pol_path = pol_path or _first_existing(
            (
                repo_root / "data/models/neubay_actor_v11.json",
                repo_root / "data/models/neubay_actor_v10.json",
                repo_root / "data/models/neubay_actor_v9_single.json",
            )
        )

    if wm_path is None and rew_path is None and seq_rew_path is None and pol_path is None and not args.unified_benchmark:
        parser.error("specify at least one of --world-model, --reward-model, --sequence-reward, --policy, --unified-benchmark, or --all")

    verify_sha = not args.no_verify_checksum
    all_passed = True

    episodes_cache = None
    rated_cache_tuple = None

    def _get_episodes():
        nonlocal episodes_cache
        if episodes_cache is None:
            episodes_cache = PackedHydraulicCacheSource(args.hydraulic_cache, verify_checksum=verify_sha).list_episodes()
        return episodes_cache

    def _get_rated():
        nonlocal rated_cache_tuple
        if rated_cache_tuple is None:
            src = PackedPreferenceRewardSource(args.rated_cache, verify_checksum=verify_sha)
            rated_cache_tuple = (src.load_rated_shots(), src.load_preference_pairs())
        return rated_cache_tuple

    loaded_wm = None
    if wm_path is not None:
        t0 = time.perf_counter()
        raw_wm = FileHydraulicWorldModelStore(wm_path).load_checkpoint()
        if raw_wm is None:
            raise FileNotFoundError(f"world model not found: {wm_path}")
        loaded_wm, wm_cfg = load_world_model_checkpoint(raw_wm, device=args.device)
        load_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(loaded_wm, VectorizedHydraulicGRUEnsemble):
            raise ValueError("world model audit requires a v2 VectorizedHydraulicGRUEnsemble")
        eps = _get_episodes()
        _tr, _va, test_eps = split_episodes_train_val_test(eps, val_fraction=0.15, test_fraction=0.15, seed=args.seed)
        eval_eps = test_eps if test_eps else _va
        wm_report = audit_world_model(
            loaded_wm,
            eval_eps,
            artifact_bytes=wm_path.stat().st_size,
            load_ms=load_ms,
            prefix_steps=wm_cfg.rollout_prefix_steps,
            max_eval_episodes=args.wm_max_episodes,
            device=args.device,
        )
        md = format_world_model_audit_markdown(wm_report)
        _write_audit_artifacts(wm_path, wm_report.to_dict(), md)
        print(md)
        print()
        all_passed = all_passed and wm_report.all_gates_passed

    loaded_rew = None
    if rew_path is not None:
        t0 = time.perf_counter()
        loaded_rew = FilePreferenceRewardStore(rew_path).load_artifact()
        load_ms = (time.perf_counter() - t0) * 1000.0
        if loaded_rew is None:
            raise FileNotFoundError(f"reward artifact not found: {rew_path}")
        saved_m = None if args.run_h3_cv else _load_saved_h3_metrics(rew_path)
        r_shots, r_pairs = (
            _get_rated() if (args.run_h3_cv or args.rated_cache.is_file()) else (None, None)
        )
        rew_report = audit_preference_reward(
            loaded_rew,
            oof_metrics=saved_m,
            rated_shots=r_shots,
            preference_pairs=r_pairs,
            run_cv=args.run_h3_cv,
            cv_config=PreferenceRewardConfig(device=args.device, seed=args.seed),
            artifact_bytes=rew_path.stat().st_size,
            load_ms=load_ms,
        )
        md = format_preference_reward_audit_markdown(rew_report)
        _write_audit_artifacts(rew_path, rew_report.to_dict(), md)
        print(md)
        print()
        all_passed = all_passed and rew_report.all_gates_passed

    loaded_seq_rew = None
    if seq_rew_path is not None:
        t0 = time.perf_counter()
        loaded_seq_rew = FileSequencePreferenceRewardStore(seq_rew_path).load_ensemble()
        load_ms = (time.perf_counter() - t0) * 1000.0
        if loaded_seq_rew is None:
            raise FileNotFoundError(f"sequence reward artifact not found: {seq_rew_path}")
        saved_sm = _load_saved_h3_metrics(seq_rew_path)
        eps_s = _get_episodes() if args.hydraulic_cache.is_file() else None
        r_shots_s, r_pairs_s = _get_rated() if args.rated_cache.is_file() else (None, None)
        seq_report = audit_sequence_preference_reward(
            loaded_seq_rew,
            oof_metrics=saved_sm,
            episodes=eps_s,
            rated_shots=r_shots_s,
            preference_pairs=r_pairs_s,
            lcb_beta=args.sequence_lcb_beta,
            device=args.device,
            artifact_bytes=seq_rew_path.stat().st_size,
            load_ms=load_ms,
        )
        md = format_sequence_reward_audit_markdown(seq_report)
        _write_audit_artifacts(seq_rew_path, seq_report.to_dict(), md)
        print(md)
        print()
        all_passed = all_passed and seq_report.all_gates_passed

    loaded_pol_art = None
    eval_ctxs_cache = None
    if pol_path is not None:
        # Policy audit requires world model and H3 reward model (default to standard production paths if not passed).
        wm_for_pol_path = wm_path or _first_existing(
            (
                repo_root / "data/models/hydraulic_world_model_k100_v4.json",
                repo_root / "data/models/hydraulic_world_model_k100_v3.json",
                repo_root / "data/models/hydraulic_world_model_k100_v2.json",
            )
        )
        rew_for_pol_path = rew_path or (repo_root / "data/models/preference_reward_h3_v2.json")
        if loaded_wm is None:
            raw_wm = FileHydraulicWorldModelStore(wm_for_pol_path).load_checkpoint()
            if raw_wm is None:
                raise FileNotFoundError(f"world model not found: {wm_for_pol_path}")
            loaded_wm, _ = load_world_model_checkpoint(raw_wm, device=args.device)
            if not isinstance(loaded_wm, VectorizedHydraulicGRUEnsemble):
                raise ValueError("policy audit requires a v2 VectorizedHydraulicGRUEnsemble")
        if loaded_rew is None:
            loaded_rew = FilePreferenceRewardStore(rew_for_pol_path).load_artifact()
            if loaded_rew is None:
                raise FileNotFoundError(f"reward artifact not found: {rew_for_pol_path}")

        t0 = time.perf_counter()
        pol_art = FileNeubayPolicyStore(pol_path).load_artifact()
        load_ms = (time.perf_counter() - t0) * 1000.0
        if pol_art is None:
            raise FileNotFoundError(f"policy artifact not found: {pol_path}")
        loaded_pol_art = pol_art

        use_seq_enc = pol_art.history_encoder_type == HISTORY_ENCODER_SEQUENCE_A3
        if loaded_seq_rew is None and use_seq_enc:
            for cand in (
                repo_root / "data/models/sequence_reward_tcn_v10_k5.json",
                repo_root / "data/models/sequence_reward_rbrl_k5.json",
            ):
                if cand.is_file():
                    loaded_seq_rew = FileSequencePreferenceRewardStore(cand).load_ensemble()
                    break
        primary_seq_ens = loaded_seq_rew if use_seq_enc else None
        cross_seq_ens = loaded_seq_rew if not use_seq_enc else None

        eps = _get_episodes()
        r_shots, r_pairs = _get_rated()
        contexts = build_policy_shot_contexts(
            episodes=eps,
            rated_shots=r_shots,
            preference_pairs=r_pairs,
            reward_artifact=loaded_rew,
            actor_owns_yield=args.actor_owns_yield,
            dual_limit=pol_art.dual_limit,
            history_encoding_mode=pol_art.history_encoding_mode,
            sequence_reward_ensemble=primary_seq_ens,
            sequence_lcb_beta=args.sequence_lcb_beta,
            use_sequence_history_encoder=use_seq_enc,
            device=args.device,
            seed=args.seed,
        )
        tr_ctxs, eval_ctxs = split_contexts_by_user(contexts, eval_user_fraction=0.15, seed=args.seed)
        eval_ctxs_cache = eval_ctxs
        pol_report = audit_neubay_policy(
            pol_art,
            loaded_wm,
            loaded_rew,
            eval_ctxs,
            rated_shots=r_shots,
            preference_pairs=r_pairs,
            episodes=eps,
            sequence_reward_ensemble=primary_seq_ens,
            cross_family_sequence_reward=cross_seq_ens,
            sequence_lcb_beta=args.sequence_lcb_beta,
            reference_contexts=tr_ctxs,
            run_disturbance_audit=not args.skip_disturbance,
            run_latent_manifold_audit=not args.skip_manifold,
            eval_episodes=args.policy_eval_episodes,
            bag_count=args.policy_bags,
            artifact_bytes=pol_path.stat().st_size,
            load_ms=load_ms,
            device=args.device,
            seed=args.seed,
        )
        md = format_neubay_policy_audit_markdown(pol_report)
        _write_audit_artifacts(pol_path, pol_report.to_dict(), md)
        print(md)
        print()
        all_passed = all_passed and pol_report.all_gates_passed

    if args.unified_benchmark:
        wm_u_path = wm_path or _first_existing(
            (
                repo_root / "data/models/hydraulic_world_model_k100_v4.json",
                repo_root / "data/models/hydraulic_world_model_k100_v3.json",
                repo_root / "data/models/hydraulic_world_model_k100_v2.json",
            )
        )
        rew_u_path = rew_path or (repo_root / "data/models/preference_reward_h3_v2.json")
        seq_u_path = seq_rew_path or _first_existing(
            (
                repo_root / "data/models/sequence_reward_tcn_v10_k5.json",
                repo_root / "data/models/sequence_reward_rbrl_k5.json",
            )
        )
        pol_u_path = pol_path or _first_existing(
            (
                repo_root / "data/models/neubay_actor_v11.json",
                repo_root / "data/models/neubay_actor_v10.json",
                repo_root / "data/models/neubay_actor_v9_single.json",
            )
        )
        fv_u_path = args.follower_value or _first_existing(
            (
                repo_root / "data/models/follower_value_v11.json",
                repo_root / "data/models/follower_value_v10.json",
            )
        )
        if loaded_wm is None:
            raw_wm = FileHydraulicWorldModelStore(wm_u_path).load_checkpoint()
            if raw_wm is None:
                raise FileNotFoundError(f"world model not found: {wm_u_path}")
            loaded_wm, _ = load_world_model_checkpoint(raw_wm, device=args.device)
            if not isinstance(loaded_wm, VectorizedHydraulicGRUEnsemble):
                raise ValueError("unified benchmark audit requires a v2 VectorizedHydraulicGRUEnsemble")
        if loaded_rew is None:
            loaded_rew = FilePreferenceRewardStore(rew_u_path).load_artifact()
            if loaded_rew is None:
                raise FileNotFoundError(f"reward artifact not found: {rew_u_path}")
        if loaded_seq_rew is None:
            loaded_seq_rew = FileSequencePreferenceRewardStore(seq_u_path).load_ensemble()
            if loaded_seq_rew is None:
                raise FileNotFoundError(f"sequence reward artifact not found: {seq_u_path}")
        if loaded_pol_art is None:
            loaded_pol_art = FileNeubayPolicyStore(pol_u_path).load_artifact()
            if loaded_pol_art is None:
                raise FileNotFoundError(f"policy artifact not found: {pol_u_path}")
        if not fv_u_path.is_file():
            raise FileNotFoundError(f"follower value surface not found: {fv_u_path}")
        fv_art = FollowerValueSurfaceArtifact.from_dict(json.loads(fv_u_path.read_text(encoding="utf-8")))
        if eval_ctxs_cache is None:
            eps_u = _get_episodes()
            r_shots_u, r_pairs_u = _get_rated()
            ctxs_u = build_policy_shot_contexts(
                episodes=eps_u,
                rated_shots=r_shots_u,
                preference_pairs=r_pairs_u,
                reward_artifact=loaded_rew,
                actor_owns_yield=True,
                dual_limit=loaded_pol_art.dual_limit,
                history_encoding_mode=loaded_pol_art.history_encoding_mode,
                sequence_reward_ensemble=loaded_seq_rew,
                use_sequence_history_encoder=True,
                device=args.device,
                seed=args.seed,
            )
            _, eval_ctxs_cache = split_contexts_by_user(ctxs_u, eval_user_fraction=0.15, seed=args.seed)
        modes_list = tuple(m.strip() for m in str(args.unified_modes).split(",") if m.strip())
        uni_report = audit_unified_stackelberg(
            world_model=loaded_wm,
            actor_artifact=loaded_pol_art,
            seq_reward=loaded_seq_rew,
            h3_reward=loaded_rew,
            follower_value=fv_art,
            eval_contexts=eval_ctxs_cache,
            control_modes=modes_list,
            n_bags_per_journey=args.unified_bags,
            device=args.device,
            seed=23,
            verbose=True,
        )
        uni_md = format_unified_stackelberg_audit_markdown(uni_report)
        _write_audit_artifacts(fv_u_path, uni_report.to_dict(), uni_md)
        print(uni_md)
        print()
        all_passed = all_passed and uni_report.all_gates_passed

    if args.strict_gates and not all_passed:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
