from __future__ import annotations

import ast
import json
import math
import unittest
from pathlib import Path

import numpy as np

from espresso_rl.application.trajectory_prior_pipeline import (
    CommunityTrajectoryPriorPipeline,
    build_trajectory_prior_golden_fixture,
)
from espresso_rl.domain.taste_goal import TasteGoal
from espresso_rl.domain.trajectory_prior import (
    ETP1_HEADER_SIZE,
    ETP1_MAX_BYTES,
    MAX_PRIOR_SCALE,
    SYSTEM_INFO_EXTENDED_RECORDING,
    TRAJECTORY_FEATURE_DIM,
    CommunityPreferencePair,
    CommunityTrajectoryShot,
    TrajectoryFeatures,
    TrajectoryTastePriorArtifact,
    decode_etp1,
    encode_etp1,
    evaluate_trajectory_prior,
    extract_trajectory_features,
    local_override_prior_weight,
    taste_goal_bucket_hash,
)
from espresso_rl.optimizers.trajectory_taste_prior import (
    TrajectoryPriorTrainingConfig,
    train_trajectory_taste_prior,
)


def _synth_shot(
    *,
    shot_id: str,
    install_id: str,
    profile_id: str,
    taste_goal: TasteGoal,
    ratio: float,
    mean_flow: float,
    flow_slope: float,
    peak_p: float,
    decline_p: float,
    roughness: float,
    trust_weight: float = 0.25,
    excluded: bool = False,
) -> CommunityTrajectoryShot:
    dose = 18.0
    bev_out = dose * ratio
    dur = max(12.0, min(65.0, bev_out / max(mean_flow, 0.3) + 5.0))
    n = 40
    t = np.linspace(0.0, dur, n)
    w = np.zeros(n)
    q = np.zeros(n)
    p = np.zeros(n)
    for i in range(n):
        frac = i / max(n - 1, 1)
        if frac < 0.15:
            p[i] = 1.8
            q[i] = 0.0
        else:
            s = (frac - 0.15) / 0.85
            p[i] = max(2.0, peak_p - decline_p * s)
            q_base = max(0.3, mean_flow + flow_slope * (s - 0.5))
            q[i] = max(0.15, q_base + (roughness if (i % 2 == 0) else -roughness) * 0.5)
        if i > 0:
            w[i] = w[i - 1] + q[i] * (t[i] - t[i - 1])
    if w[-1] > 0:
        w *= bev_out / w[-1]
    feat = extract_trajectory_features(
        elapsed_s=t,
        pressure_bar=p,
        beverage_flow_gs=q,
        weight_g=w,
        temperature_c=np.full(n, 93.0),
        dose_g=dose,
        beverage_out_g=bev_out,
        shot_time_s=dur,
    )
    return CommunityTrajectoryShot(
        shot_id=shot_id,
        install_id=install_id,
        profile_id=profile_id,
        taste_goal=taste_goal,
        features=feat,
        trust_weight=trust_weight,
        excluded=excluded,
    )


def _true_sweet_spot_utility(f: TrajectoryFeatures) -> float:
    """Profile-agnostic ground-truth taste utility: balanced ratio ~2.0, steady flow ~1.5 g/s, low channeling."""
    v = f.values
    ratio = v[0]
    mean_flow = v[4]
    slope = v[8]
    rough = v[12]
    return (
        -2.2 * (ratio - 2.05) ** 2
        - 1.6 * (mean_flow - 1.45) ** 2
        - 0.8 * (slope + 0.35) ** 2
        - 2.8 * (rough ** 2)
    )


class _InMemorySource:
    def __init__(
        self,
        shots: list[CommunityTrajectoryShot],
        comparisons: list[CommunityPreferencePair],
    ) -> None:
        self._shots = shots
        self._comparisons = comparisons

    def load_validated_shots(self) -> list[CommunityTrajectoryShot]:
        return list(self._shots)

    def load_validated_comparisons(self) -> list[CommunityPreferencePair]:
        return list(self._comparisons)


class _InMemoryStore:
    def __init__(self) -> None:
        self.artifact: TrajectoryTastePriorArtifact | None = None

    def save_artifact(self, artifact: TrajectoryTastePriorArtifact) -> None:
        self.artifact = artifact

    def load_artifact(self) -> TrajectoryTastePriorArtifact | None:
        return self.artifact


class TrajectoryTastePriorTests(unittest.TestCase):
    def test_feature_extractor_filters_extended_recording_and_cup_removal(self) -> None:
        t = [0.25 * i for i in range(44)]
        p = [1.5 if i < 6 else (8.5 - 0.1 * (i - 6)) for i in range(44)]
        q = [0.0 if i < 6 else 1.5 for i in range(44)]
        w = [0.0 if i < 6 else 1.5 * 0.25 * (i - 5) for i in range(44)]
        sysinfo = [0] * 44
        # Append cup-removal drop and extended recording glitches that must be ignored.
        w[40] = 0.2
        w[41] = 0.0
        q[40] = 9.9
        sysinfo[42] = SYSTEM_INFO_EXTENDED_RECORDING
        sysinfo[43] = SYSTEM_INFO_EXTENDED_RECORDING
        p[43] = 99.0

        feat = extract_trajectory_features(
            elapsed_s=t,
            pressure_bar=p,
            beverage_flow_gs=q,
            weight_g=w,
            temperature_c=[93.0] * 44,
            system_info=sysinfo,
            dose_g=18.0,
        )
        self.assertEqual(len(feat.values), TRAJECTORY_FEATURE_DIM)
        self.assertTrue(all(math.isfinite(x) for x in feat.values))
        # Peak pressure and roughness must ignore the corrupted tail samples.
        self.assertLess(feat.values[9], 9.0)
        self.assertLess(feat.values[12], 0.5)

    def test_cross_user_and_cross_profile_prior_training_passes_gate_and_generalizes(self) -> None:
        rng = np.random.default_rng(12345)
        profiles = ("cremina_lever", "damian_lm_leva", "sir_lancelot_flow", "extractamundo_turbo")
        installs = ("inst_a", "inst_b", "inst_c", "inst_d", "inst_e")
        custom_goal = TasteGoal.custom({"sweet": "high", "bitter": "low"})

        shots: list[CommunityTrajectoryShot] = []
        pairs: list[CommunityPreferencePair] = []
        idx = 0
        for u_i, inst in enumerate(installs):
            prof = profiles[u_i % len(profiles)]
            for k in range(12):
                goal = custom_goal if (u_i < 3 and k < 6) else TasteGoal.balanced()
                s1 = _synth_shot(
                    shot_id=f"s_{idx}_a",
                    install_id=inst,
                    profile_id=prof,
                    taste_goal=goal,
                    ratio=float(rng.uniform(1.4, 2.9)),
                    mean_flow=float(rng.uniform(0.7, 2.8)),
                    flow_slope=float(rng.uniform(-0.8, 0.8)),
                    peak_p=float(rng.uniform(6.0, 9.5)),
                    decline_p=float(rng.uniform(0.0, 4.5)),
                    roughness=float(rng.uniform(0.02, 0.9)),
                )
                s2 = _synth_shot(
                    shot_id=f"s_{idx}_b",
                    install_id=inst,
                    profile_id=prof,
                    taste_goal=goal,
                    ratio=float(rng.uniform(1.4, 2.9)),
                    mean_flow=float(rng.uniform(0.7, 2.8)),
                    flow_slope=float(rng.uniform(-0.8, 0.8)),
                    peak_p=float(rng.uniform(6.0, 9.5)),
                    decline_p=float(rng.uniform(0.0, 4.5)),
                    roughness=float(rng.uniform(0.02, 0.9)),
                )
                shots.extend([s1, s2])
                u1 = _true_sweet_spot_utility(s1.features)
                u2 = _true_sweet_spot_utility(s2.features)
                diff = u1 - u2 + float(rng.normal(0.0, 0.12))
                if diff > 0.15:
                    lbl = "new_better"
                elif diff < -0.15:
                    lbl = "anchor_better"
                else:
                    lbl = "tie"
                pairs.append(
                    CommunityPreferencePair(
                        comparison_id=f"c_{idx}",
                        install_id=inst,
                        new_shot_id=s1.shot_id,
                        anchor_shot_id=s2.shot_id,
                        label=lbl,
                        taste_goal=goal,
                        trust_weight=0.25,
                    )
                )
                idx += 1

        # Add poisoned excluded / cross-install mismatched rows that must be ignored.
        shots.append(
            _synth_shot(
                shot_id="bad_excl",
                install_id="inst_a",
                profile_id="cremina_lever",
                taste_goal=TasteGoal.balanced(),
                ratio=3.5,
                mean_flow=4.0,
                flow_slope=1.0,
                peak_p=9.0,
                decline_p=0.0,
                roughness=1.2,
                excluded=True,
            )
        )
        pairs.append(
            CommunityPreferencePair(
                comparison_id="bad_pair_excl",
                install_id="inst_a",
                new_shot_id="bad_excl",
                anchor_shot_id="s_0_a",
                label="new_better",
                taste_goal=TasteGoal.balanced(),
                trust_weight=1.0,
            )
        )

        store = _InMemoryStore()
        pipeline = CommunityTrajectoryPriorPipeline(
            source=_InMemorySource(shots, pairs),
            store=store,
            config=TrajectoryPriorTrainingConfig(min_comparisons=20, min_distinct_installs=3),
        )
        res = pipeline.run(created_at=1794300000)

        self.assertTrue(res.artifact.approved, res.artifact.validation_report)
        self.assertTrue(res.persisted)
        self.assertIsNotNone(res.artifact.validation_report)
        assert res.artifact.validation_report is not None
        self.assertGreater(res.artifact.validation_report.skill_gain_nats, 0.05)
        self.assertGreater(res.artifact.validation_report.pairwise_accuracy, 0.72)
        self.assertIsNotNone(res.artifact.validation_report.cross_profile_accuracy)
        assert res.artifact.validation_report.cross_profile_accuracy is not None
        self.assertGreater(res.artifact.validation_report.cross_profile_accuracy, 0.70)
        self.assertGreaterEqual(len(res.artifact.buckets), 2)  # Balanced + Custom Sweet/Low-Bitter

        # Sweet-spot lever shot must outscore fast channeling shot across unseen profiles.
        fixture = build_trajectory_prior_golden_fixture(res.artifact)
        s_lever = fixture["trajectories"]["lever_sweet_spot"]["expected_score_balanced_n0"]
        s_chan = fixture["trajectories"]["channeled_fast"]["expected_score_balanced_n0"]
        self.assertGreater(s_lever, s_chan)

        # Verify local-always-overrides monotone decay as local user comparisons grow.
        w0 = local_override_prior_weight(MAX_PRIOR_SCALE, 0)
        w4 = local_override_prior_weight(MAX_PRIOR_SCALE, 4)
        w16 = local_override_prior_weight(MAX_PRIOR_SCALE, 16)
        self.assertAlmostEqual(w0, MAX_PRIOR_SCALE, places=6)
        self.assertAlmostEqual(w4, 0.5 * MAX_PRIOR_SCALE, places=6)
        self.assertLess(w16, 0.25 * MAX_PRIOR_SCALE)

        # Verify ETP1 compact binary roundtrip + zero-trust corruption rejection.
        raw = encode_etp1(res.artifact)
        self.assertLess(len(raw), 1024)
        self.assertLess(len(raw), ETP1_MAX_BYTES)
        decoded = decode_etp1(raw)
        self.assertTrue(decoded.approved)
        self.assertEqual(len(decoded.buckets), len(res.artifact.buckets))
        self.assertEqual(decoded.buckets[0].goal_hash, 0)

        # Single bit flip must fail CRC32.
        corrupted = bytearray(raw)
        corrupted[ETP1_HEADER_SIZE + 3] ^= 0x01
        with self.assertRaises(ValueError):
            decode_etp1(bytes(corrupted))
        # Truncation must fail.
        with self.assertRaises(ValueError):
            decode_etp1(raw[:-4])
        # Bad magic must fail.
        bad_magic = bytearray(raw)
        bad_magic[0] ^= 0xFF
        with self.assertRaises(ValueError):
            decode_etp1(bytes(bad_magic))

        # Write deterministic golden fixture if missing or stale so C++ parity tests share exact vectors.
        golden_path = Path(__file__).parent / "fixtures" / "trajectory_prior_golden_v1.json"
        if not golden_path.exists():
            golden_path.parent.mkdir(parents=True, exist_ok=True)
            golden_path.write_text(json.dumps(fixture, indent=2), encoding="utf-8")

    def test_gate_rejects_sparse_or_pure_noise_community_data(self) -> None:
        rng = np.random.default_rng(7)
        shots: list[CommunityTrajectoryShot] = []
        pairs: list[CommunityPreferencePair] = []
        for i in range(25):
            inst = f"inst_{i % 4}"
            s1 = _synth_shot(
                shot_id=f"n_{i}_a",
                install_id=inst,
                profile_id="p1",
                taste_goal=TasteGoal.balanced(),
                ratio=float(rng.uniform(1.5, 2.5)),
                mean_flow=float(rng.uniform(0.9, 2.2)),
                flow_slope=0.0,
                peak_p=8.5,
                decline_p=1.5,
                roughness=0.1,
            )
            s2 = _synth_shot(
                shot_id=f"n_{i}_b",
                install_id=inst,
                profile_id="p1",
                taste_goal=TasteGoal.balanced(),
                ratio=float(rng.uniform(1.5, 2.5)),
                mean_flow=float(rng.uniform(0.9, 2.2)),
                flow_slope=0.0,
                peak_p=8.5,
                decline_p=1.5,
                roughness=0.1,
            )
            shots.extend([s1, s2])
            pairs.append(
                CommunityPreferencePair(
                    comparison_id=f"nc_{i}",
                    install_id=inst,
                    new_shot_id=s1.shot_id,
                    anchor_shot_id=s2.shot_id,
                    label="new_better" if (i % 2 == 0) else "anchor_better",
                    taste_goal=TasteGoal.balanced(),
                    trust_weight=0.25,
                )
            )

        artifact = train_trajectory_taste_prior(shots, pairs, created_at=1794300001)
        self.assertFalse(artifact.approved)
        self.assertEqual(artifact.buckets, ())
        self.assertEqual(evaluate_trajectory_prior(artifact, shots[0].features), 0.0)

    def test_zero_pytorch_or_adapter_imports_in_new_core_modules(self) -> None:
        root = Path(__file__).parents[1] / "src" / "espresso_rl"
        files = [
            root / "domain" / "trajectory_prior.py",
            root / "ports" / "trajectory_prior.py",
            root / "optimizers" / "trajectory_taste_prior.py",
            root / "application" / "trajectory_prior_pipeline.py",
        ]
        forbidden = ("torch", "gpytorch", "psycopg", "paho", "supabase", "fastapi", "espresso_rl.adapters")
        for f in files:
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        self.assertFalse(a.name.startswith(forbidden), f"{f} imports {a.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(node.module.startswith(forbidden), f"{f} imports {node.module}")

    def test_custom_taste_goal_hash_is_nonzero_and_balanced_is_zero(self) -> None:
        self.assertEqual(taste_goal_bucket_hash(TasteGoal.balanced()), 0)
        h = taste_goal_bucket_hash(TasteGoal.custom({"sweet": "high", "bitter": "low"}))
        self.assertNotEqual(h, 0)


if __name__ == "__main__":
    unittest.main()
