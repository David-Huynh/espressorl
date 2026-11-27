"""Offline CLI to train, validate, and export compact ETP1 J_taste trajectory priors.

Lives outside the hexagonal core (adapter/CLI layer).
Reads either a local JSON snapshot (--json) or read-only Postgres via ESPRESSORL_POSTGRES_DSN (--postgres).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from espresso_rl.application.trajectory_prior_pipeline import (
    CommunityTrajectoryPriorPipeline,
    build_trajectory_prior_golden_fixture,
)
from espresso_rl.domain.taste_goal import TasteGoal
from espresso_rl.domain.trajectory_prior import (
    CommunityPreferencePair,
    CommunityTrajectoryShot,
    TrajectoryTastePriorArtifact,
    decode_etp1,
    encode_etp1,
    extract_trajectory_features_from_shot_payload,
)
from espresso_rl.optimizers.trajectory_taste_prior import TrajectoryPriorTrainingConfig


class _JsonSnapshotSource:
    def __init__(self, path: Path) -> None:
        self._data = json.loads(path.read_text(encoding="utf-8"))

    def load_validated_shots(self) -> list[CommunityTrajectoryShot]:
        out: list[CommunityTrajectoryShot] = []
        for row in self._data.get("shots", []):
            payload = row.get("payload_json", row)
            feat = extract_trajectory_features_from_shot_payload(payload)
            if feat is None:
                continue
            out.append(
                CommunityTrajectoryShot(
                    shot_id=str(row.get("shot_id") or payload.get("shot_id", "")),
                    install_id=str(row.get("install_id") or payload.get("install_id", "")),
                    profile_id=str(payload.get("profile_id") or payload.get("profile_label") or "unknown"),
                    taste_goal=TasteGoal.from_dict(payload.get("taste_goal")),
                    features=feat,
                    trust_weight=float(row.get("trust_weight", 0.25)),
                    excluded=bool(payload.get("exclude_from_local_optimization", False)),
                )
            )
        return out

    def load_validated_comparisons(self) -> list[CommunityPreferencePair]:
        out: list[CommunityPreferencePair] = []
        for row in self._data.get("comparisons", []):
            payload = row.get("payload_json", row)
            out.append(
                CommunityPreferencePair(
                    comparison_id=str(row.get("comparison_id") or payload.get("comparison_id", "")),
                    install_id=str(row.get("install_id") or payload.get("install_id", "")),
                    new_shot_id=str(payload.get("new_shot_id", "")),
                    anchor_shot_id=str(payload.get("anchor_shot_id", "")),
                    label=str(payload.get("label", "tie")),
                    taste_goal=TasteGoal.from_dict(payload.get("taste_goal")),
                    trust_weight=float(row.get("trust_weight", 0.25)),
                )
            )
        return out


class _PostgresCommunitySource:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def load_validated_shots(self) -> list[CommunityTrajectoryShot]:
        import psycopg

        out: list[CommunityTrajectoryShot] = []
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT install_id, shot_id, payload_json, trust_weight
                    FROM community_validated_shots
                    ORDER BY created_at ASC
                    """
                )
                for install_id, shot_id, payload, trust_weight in cur.fetchall():
                    if isinstance(payload, str):
                        payload = json.loads(payload)
                    feat = extract_trajectory_features_from_shot_payload(payload)
                    if feat is None:
                        continue
                    out.append(
                        CommunityTrajectoryShot(
                            shot_id=str(shot_id),
                            install_id=str(install_id),
                            profile_id=str(payload.get("profile_id") or payload.get("profile_label") or "unknown"),
                            taste_goal=TasteGoal.from_dict(payload.get("taste_goal")),
                            features=feat,
                            trust_weight=float(trust_weight),
                            excluded=bool(payload.get("exclude_from_local_optimization", False)),
                        )
                    )
        return out

    def load_validated_comparisons(self) -> list[CommunityPreferencePair]:
        import psycopg

        out: list[CommunityPreferencePair] = []
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT install_id, comparison_id, payload_json, trust_weight
                    FROM community_comparisons
                    ORDER BY created_at ASC
                    """
                )
                for install_id, comp_id, payload, trust_weight in cur.fetchall():
                    if isinstance(payload, str):
                        payload = json.loads(payload)
                    out.append(
                        CommunityPreferencePair(
                            comparison_id=str(comp_id),
                            install_id=str(install_id),
                            new_shot_id=str(payload.get("new_shot_id", "")),
                            anchor_shot_id=str(payload.get("anchor_shot_id", "")),
                            label=str(payload.get("label", "tie")),
                            taste_goal=TasteGoal.from_dict(payload.get("taste_goal")),
                            trust_weight=float(trust_weight),
                        )
                    )
        return out


class _FilePriorStore:
    def __init__(
        self,
        bin_path: Path,
        json_path: Path | None = None,
        signing_private_seed: bytes | None = None,
    ) -> None:
        self._bin_path = bin_path
        self._json_path = json_path
        self._signing_private_seed = signing_private_seed

    def save_artifact(self, artifact: TrajectoryTastePriorArtifact) -> None:
        self._bin_path.parent.mkdir(parents=True, exist_ok=True)
        self._bin_path.write_bytes(
            encode_etp1(artifact, signing_private_seed=self._signing_private_seed)
        )
        if self._json_path is not None:
            self._json_path.parent.mkdir(parents=True, exist_ok=True)
            self._json_path.write_text(json.dumps(artifact.to_dict(), indent=2), encoding="utf-8")

    def load_artifact(self) -> TrajectoryTastePriorArtifact | None:
        if not self._bin_path.exists():
            return None
        return decode_etp1(self._bin_path.read_bytes())


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and export compact ETP1 J_taste trajectory priors.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--json", type=Path, help="Local JSON snapshot of validated shots & comparisons")
    src.add_argument("--postgres", action="store_true", help="Read community tables via ESPRESSORL_POSTGRES_DSN")
    parser.add_argument("--out-bin", type=Path, default=Path("prior.bin"), help="Output ETP1 binary path")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON inspection report path")
    parser.add_argument("--export-golden", type=Path, default=None, help="Optional golden fixture JSON output")
    parser.add_argument("--min-comparisons", type=int, default=20)
    parser.add_argument("--min-installs", type=int, default=3)
    parser.add_argument("--save-unapproved", action="store_true")
    parser.add_argument(
        "--signing-seed-env",
        default="ESPRESSORL_PRIOR_SIGNING_SEED_HEX",
        help="Environment variable holding optional 64-hex Ed25519 signing seed",
    )
    args = parser.parse_args()

    if args.postgres:
        dsn = os.environ.get("ESPRESSORL_POSTGRES_DSN", "").strip()
        if not dsn:
            raise SystemExit("ESPRESSORL_POSTGRES_DSN environment variable is required for --postgres")
        source: Any = _PostgresCommunitySource(dsn)
    else:
        source = _JsonSnapshotSource(args.json)

    signing_seed_hex = os.environ.get(args.signing_seed_env, "").strip()
    signing_seed = bytes.fromhex(signing_seed_hex) if signing_seed_hex else None

    cfg = TrajectoryPriorTrainingConfig(
        min_comparisons=args.min_comparisons,
        min_distinct_installs=args.min_installs,
    )
    store = _FilePriorStore(args.out_bin, args.out_json, signing_private_seed=signing_seed)
    pipeline = CommunityTrajectoryPriorPipeline(
        source=source,
        store=store,
        config=cfg,
        signing_private_seed=signing_seed,
    )
    result = pipeline.run(save_unapproved=args.save_unapproved)

    if args.export_golden is not None:
        fixture = build_trajectory_prior_golden_fixture(result.artifact, signing_private_seed=signing_seed)
        args.export_golden.parent.mkdir(parents=True, exist_ok=True)
        args.export_golden.write_text(json.dumps(fixture, indent=2), encoding="utf-8")

    report = result.artifact.validation_report
    print(
        json.dumps(
            {
                "approved": result.artifact.approved,
                "persisted": result.persisted,
                "etp1_bytes": len(result.etp1_bytes),
                "sha256": result.sha256,
                "buckets": len(result.artifact.buckets),
                "validation": None if report is None else report.to_dict(),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
