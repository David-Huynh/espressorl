from __future__ import annotations

import base64
import hashlib
import time
from dataclasses import dataclass
from typing import Any

from espresso_rl.domain.ed25519 import public_key_from_seed
from espresso_rl.domain.taste_goal import TasteGoal
from espresso_rl.domain.trajectory_prior import (
    TrajectoryFeatures,
    TrajectoryTastePriorArtifact,
    artifact_sha256,
    encode_etp1,
    evaluate_trajectory_prior,
    extract_trajectory_features,
    taste_goal_bucket_hash,
)
from espresso_rl.optimizers.trajectory_taste_prior import (
    TrajectoryPriorTrainingConfig,
    train_trajectory_taste_prior,
)
from espresso_rl.ports.trajectory_prior import (
    CommunityTrajectorySource,
    TrajectoryPriorStore,
)


@dataclass(frozen=True)
class TrajectoryPriorBuildResult:
    artifact: TrajectoryTastePriorArtifact
    etp1_bytes: bytes
    sha256: str
    persisted: bool


class CommunityTrajectoryPriorPipeline:
    """Application use case: train, validate, and export compact ETP1 J_taste priors."""

    def __init__(
        self,
        source: CommunityTrajectorySource,
        store: TrajectoryPriorStore | None = None,
        config: TrajectoryPriorTrainingConfig = TrajectoryPriorTrainingConfig(),
        signing_private_seed: bytes | None = None,
    ) -> None:
        self._source = source
        self._store = store
        self._config = config
        self._signing_private_seed = signing_private_seed

    def run(
        self,
        *,
        created_at: int | None = None,
        save_unapproved: bool = False,
    ) -> TrajectoryPriorBuildResult:
        shots = self._source.load_validated_shots()
        comparisons = self._source.load_validated_comparisons()
        ts = int(time.time()) if created_at is None else int(created_at)
        artifact = train_trajectory_taste_prior(
            shots,
            comparisons,
            created_at=ts,
            config=self._config,
        )
        raw_bytes = encode_etp1(artifact, signing_private_seed=self._signing_private_seed)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        persisted = False
        if self._store is not None and (artifact.approved or save_unapproved):
            self._store.save_artifact(artifact)
            persisted = True
        return TrajectoryPriorBuildResult(
            artifact=artifact,
            etp1_bytes=raw_bytes,
            sha256=digest,
            persisted=persisted,
        )


def build_trajectory_prior_golden_fixture(
    artifact: TrajectoryTastePriorArtifact,
    *,
    signing_private_seed: bytes | None = None,
) -> dict[str, Any]:
    """Export deterministic, identifier-free Python->C++ parity fixture for EspressoRLCore."""
    # Two canonical synthetic trajectories (lever decline vs. fast channeling turbo)
    # for exact 14D extraction + ETP1 prior scoring parity checks in C++.
    t_lever = [0.25 * i for i in range(41)]
    p_lever = [1.5 if i < 6 else max(4.0, 9.0 - 0.14 * (i - 6)) for i in range(41)]
    q_lever = [0.0 if i < 6 else max(0.9, 1.8 - 0.02 * (i - 6)) for i in range(41)]
    w_lever: list[float] = []
    acc = 0.0
    for q in q_lever:
        acc += q * 0.25
        w_lever.append(round(acc, 4))
    temp_lever = [93.0 for _ in range(41)]

    t_chan = [0.25 * i for i in range(25)]
    p_chan = [2.0 if i < 4 else 9.0 for i in range(25)]
    q_chan = [0.0 if i < 4 else (1.4 if i < 12 else (3.6 + 0.5 * ((-1) ** i))) for i in range(25)]
    w_chan: list[float] = []
    acc = 0.0
    for q in q_chan:
        acc += q * 0.25
        w_chan.append(round(acc, 4))
    temp_chan = [93.5 for _ in range(25)]

    f_lever: TrajectoryFeatures = extract_trajectory_features(
        elapsed_s=t_lever,
        pressure_bar=p_lever,
        beverage_flow_gs=q_lever,
        weight_g=w_lever,
        temperature_c=temp_lever,
        dose_g=18.0,
        beverage_out_g=w_lever[-1],
        shot_time_s=t_lever[-1],
    )
    f_chan: TrajectoryFeatures = extract_trajectory_features(
        elapsed_s=t_chan,
        pressure_bar=p_chan,
        beverage_flow_gs=q_chan,
        weight_g=w_chan,
        temperature_c=temp_chan,
        dose_g=18.0,
        beverage_out_g=w_chan[-1],
        shot_time_s=t_chan[-1],
    )

    custom_goal = TasteGoal.custom({"sweet": "high", "bitter": "low"})
    custom_hash = taste_goal_bucket_hash(custom_goal)
    etp1_bytes = encode_etp1(artifact)
    signed_etp1_bytes = (
        encode_etp1(artifact, signing_private_seed=signing_private_seed)
        if signing_private_seed is not None
        else None
    )
    signing_pub_hex = (
        public_key_from_seed(signing_private_seed).hex()
        if signing_private_seed is not None
        else None
    )

    return {
        "schema_version": 1,
        "etp1_base64": base64.b64encode(etp1_bytes).decode("ascii"),
        "etp1_byte_length": len(etp1_bytes),
        "etp1_sha256": artifact_sha256(artifact),
        "signed_etp1_base64": (
            base64.b64encode(signed_etp1_bytes).decode("ascii")
            if signed_etp1_bytes is not None
            else None
        ),
        "signed_etp1_byte_length": len(signed_etp1_bytes) if signed_etp1_bytes is not None else None,
        "signing_public_key_hex": signing_pub_hex,
        "custom_goal_fingerprint": custom_goal.fingerprint,
        "custom_goal_hash": custom_hash,
        "trajectories": {
            "lever_sweet_spot": {
                "dose_g": 18.0,
                "elapsed_s": t_lever,
                "pressure_bar": p_lever,
                "beverage_flow_gs": q_lever,
                "weight_g": w_lever,
                "temperature_c": temp_lever,
                "expected_features": list(f_lever.values),
                "expected_score_balanced_n0": evaluate_trajectory_prior(
                    artifact, f_lever, goal_hash=0, local_comparison_count=0
                ),
                "expected_score_balanced_n4": evaluate_trajectory_prior(
                    artifact, f_lever, goal_hash=0, local_comparison_count=4
                ),
                "expected_score_custom_n0": evaluate_trajectory_prior(
                    artifact, f_lever, goal_hash=custom_hash, local_comparison_count=0
                ),
            },
            "channeled_fast": {
                "dose_g": 18.0,
                "elapsed_s": t_chan,
                "pressure_bar": p_chan,
                "beverage_flow_gs": q_chan,
                "weight_g": w_chan,
                "temperature_c": temp_chan,
                "expected_features": list(f_chan.values),
                "expected_score_balanced_n0": evaluate_trajectory_prior(
                    artifact, f_chan, goal_hash=0, local_comparison_count=0
                ),
                "expected_score_balanced_n4": evaluate_trajectory_prior(
                    artifact, f_chan, goal_hash=0, local_comparison_count=4
                ),
                "expected_score_custom_n0": evaluate_trajectory_prior(
                    artifact, f_chan, goal_hash=custom_hash, local_comparison_count=0
                ),
            },
        },
        "artifact": artifact.to_dict(),
    }
