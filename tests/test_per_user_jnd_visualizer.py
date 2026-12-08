from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from espresso_rl.adapters.visualizer_preference_reward_source import VisualizerPreferenceRewardSource
from espresso_rl.domain.esp32_binary_codec import decode_h3_bin, encode_h3_bin
from espresso_rl.domain.per_user_jnd import (
    MAX_DERIVED_PAIR_TRUST_WEIGHT,
    PerUserJndConfig,
    RatedShotObservation,
    derive_per_user_jnd_pairs,
    fit_per_user_jnd_calibrations,
)
from espresso_rl.optimizers.preference_reward_trainer import (
    PreferenceRewardConfig,
    PreferenceRewardTrainer,
)
from test_gaggiuino_and_visualizer_adapters import _make_visualizer_download_export


class PerUserJndAndVisualizerPreferenceTests(unittest.TestCase):
    def test_detects_10pt_and_5pt_users_and_avoids_cross_bean_variance_inflation(self) -> None:
        obs = [
            # 10-point rater (6 vs 8 on same bean -> normalized 60 vs 80 = clear win!)
            RatedShotObservation("s_10a", "u_10pt", "roaster|bean_a", "Classic", 1_700_000_000, 6.0),
            RatedShotObservation("s_10b", "u_10pt", "roaster|bean_a", "Classic", 1_700_003_600, 8.0),
            # 5-point rater (3 vs 5 -> normalized 60 vs 100 = clear win!)
            RatedShotObservation("s_5a", "u_5pt", "roaster|bean_b", "Classic", 1_700_000_000, 3.0),
            RatedShotObservation("s_5b", "u_5pt", "roaster|bean_b", "Classic", 1_700_003_600, 5.0),
            # Narrow-band 0..100 rater with a second lower-scoring bean (75, 75):
            # within-bean variance must NOT be inflated by the 75-vs-100 cross-bean gap!
            RatedShotObservation("s_na1", "u_narrow", "lib|moonlight", "Straight", 1_700_000_000, 100.0),
            RatedShotObservation("s_na2", "u_narrow", "lib|moonlight", "Straight", 1_700_001_000, 96.0),
            RatedShotObservation("s_na3", "u_narrow", "lib|moonlight", "Straight", 1_700_002_000, 100.0),
            RatedShotObservation("s_na4", "u_narrow", "lib|moonlight", "Straight", 1_700_003_000, 97.0),
            RatedShotObservation("s_na5", "u_narrow", "lib|moonlight", "Straight", 1_700_004_000, 94.0),
            RatedShotObservation("s_nb1", "u_narrow", "lib|decaf", "Straight", 1_700_005_000, 75.0),
            RatedShotObservation("s_nb2", "u_narrow", "lib|decaf", "Straight", 1_700_006_000, 75.0),
            # Wide-band 0..100 rater (91, 94, 78, 86) -> larger JND than u_narrow
            RatedShotObservation("s_w1", "u_wide", "core|blendo", "La Pavoni", 1_700_000_000, 91.0),
            RatedShotObservation("s_w2", "u_wide", "core|blendo", "La Pavoni", 1_700_001_000, 94.0),
            RatedShotObservation("s_w3", "u_wide", "core|blendo", "La Pavoni", 1_700_002_000, 78.0),
            RatedShotObservation("s_w4", "u_wide", "core|blendo", "La Pavoni", 1_700_003_000, 86.0),
            # 5-pt step rounder (80, 85, 85, 85)
            RatedShotObservation("s_r1", "u_round5", "amaya|saul", "Adaptive", 1_700_000_000, 80.0),
            RatedShotObservation("s_r2", "u_round5", "amaya|saul", "Adaptive", 1_700_001_000, 85.0),
            RatedShotObservation("s_r3", "u_round5", "amaya|saul", "Adaptive", 1_700_002_000, 85.0),
        ]

        cals = fit_per_user_jnd_calibrations(obs, PerUserJndConfig())
        self.assertEqual(cals["u_10pt"].detected_scale_max, 10.0)
        self.assertEqual(cals["u_10pt"].scale_multiplier, 10.0)
        self.assertEqual(cals["u_5pt"].detected_scale_max, 5.0)
        self.assertEqual(cals["u_5pt"].scale_multiplier, 20.0)
        self.assertEqual(cals["u_round5"].detected_step_granularity, 5.0)
        # Narrow-band user's within-bean std must be much tighter than wide-band user's.
        self.assertLess(cals["u_narrow"].shrunk_sigma, cals["u_wide"].shrunk_sigma)
        self.assertLess(cals["u_narrow"].jnd_win_delta, cals["u_wide"].jnd_win_delta)

        res = derive_per_user_jnd_pairs(obs, PerUserJndConfig())
        by_pair = {(p.anchor_shot_id, p.new_shot_id): p for p in res.pairs}
        # 10-pt user (6 -> 8) and 5-pt user (3 -> 5) both produce clear new_better!
        self.assertEqual(by_pair[("s_10a", "s_10b")].label, "new_better")
        self.assertEqual(by_pair[("s_5a", "s_5b")].label, "new_better")
        # Narrow user: 100 -> 96 (delta=-4) is anchor_better; decaf 75 -> 75 is tie.
        self.assertEqual(by_pair[("s_na1", "s_na2")].label, "anchor_better")
        self.assertEqual(by_pair[("s_nb1", "s_nb2")].label, "tie")
        # Wide user: 91 -> 94 (delta=+3) is skipped in gray zone, whereas 94 -> 78 is anchor_better!
        self.assertNotIn(("s_w1", "s_w2"), by_pair)
        self.assertEqual(by_pair[("s_w2", "s_w3")].label, "anchor_better")
        # 5-pt rounder: 80 -> 85 is new_better, 85 -> 85 is tie.
        self.assertEqual(by_pair[("s_r1", "s_r2")].label, "new_better")
        self.assertEqual(by_pair[("s_r2", "s_r3")].label, "tie")
        # Every derived pair strictly stays within low-trust community cap.
        for pair in res.pairs:
            self.assertGreater(pair.trust_weight, 0.0)
            self.assertLessEqual(pair.trust_weight, MAX_DERIVED_PAIR_TRUST_WEIGHT)

    def test_guards_against_milk_confounders_time_gaps_and_invalid_inputs(self) -> None:
        obs = [
            # Milk vs straight espresso on same bean MUST be skipped!
            RatedShotObservation("m1", "u1", "lib|blend", "Flow profile for milky drinks", 1_700_000_000, 100.0),
            RatedShotObservation("m2", "u1", "lib|blend", "Flow profile for straight espresso", 1_700_001_000, 92.0),
            # >21 days apart on same bean MUST be skipped!
            RatedShotObservation("t1", "u2", "roast|eth", "Classic", 1_700_000_000, 70.0),
            RatedShotObservation("t2", "u2", "roast|eth", "Classic", 1_700_000_000 + 30 * 86_400, 90.0),
        ]
        res = derive_per_user_jnd_pairs(obs, PerUserJndConfig(max_pair_gap_days=21.0))
        self.assertEqual(len(res.pairs), 0)
        self.assertEqual(res.skipped_drink_style, 1)
        self.assertEqual(res.skipped_time_gap, 1)

        # Duplicate shot_ids must not inflate calibration shot count or within-bean df.
        dup_obs = [
            RatedShotObservation("dup1", "u_dup", "roast|b", "Classic", 1_700_000_000, 80.0),
            RatedShotObservation("dup1", "u_dup", "roast|b", "Classic", 1_700_000_000, 80.0),
            RatedShotObservation("dup2", "u_dup", "roast|b", "Classic", 1_700_001_000, 90.0),
        ]
        dup_cals = fit_per_user_jnd_calibrations(dup_obs)
        self.assertEqual(dup_cals["u_dup"].rated_shot_count, 2)
        self.assertEqual(dup_cals["u_dup"].within_bean_df, 1)

        # Two separate >21-day bags of the SAME bean name must each receive their own pair budget!
        bag_split_obs = [
            RatedShotObservation("jan1", "u_bag", "onyx|geom", "Classic", 1_700_000_000, 70.0),
            RatedShotObservation("jan2", "u_bag", "onyx|geom", "Classic", 1_700_003_600, 90.0),
            RatedShotObservation("nov1", "u_bag", "onyx|geom", "Classic", 1_700_000_000 + 60 * 86_400, 72.0),
            RatedShotObservation("nov2", "u_bag", "onyx|geom", "Classic", 1_700_003_600 + 60 * 86_400, 92.0),
        ]
        bag_res = derive_per_user_jnd_pairs(
            bag_split_obs, PerUserJndConfig(max_pair_gap_days=21.0, max_pairs_per_bean_group=1)
        )
        self.assertEqual(len(bag_res.pairs), 2)
        self.assertEqual(bag_res.skipped_time_gap, 4)  # 2x2 cross-bag pairs skipped!

        with self.assertRaises(ValueError):
            RatedShotObservation("bad", "u1", "b1", "P", 100, 0.0)
        with self.assertRaises(ValueError):
            PerUserJndConfig(base_trust_weight=0.50)

    def test_visualizer_preference_source_plugs_into_h3_trainer_and_produces_binary_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create 4 users pulling shots on their own beans where lower flow / ~1:2.0 conductance
            # consistently beats gushing high-conductance shots (providing genuine learnable signal).
            for u_idx in range(4):
                uid = f"user-{u_idx}"
                for b_idx in range(2):
                    bean = f"bean-{u_idx}-{b_idx}"
                    # Two good balanced shots (conductance ~0.50) and two gushers (conductance ~1.25)
                    specs = [
                        (0.48, 88 if u_idx != 3 else 9.0, 0),
                        (1.25, 62 if u_idx != 3 else 6.0, 3600),
                        (0.52, 86 if u_idx != 3 else 8.8, 7200),
                        (1.30, 60 if u_idx != 3 else 5.8, 10800),
                    ]
                    for s_idx, (cond, rating, dt_sec) in enumerate(specs):
                        sid = f"u{u_idx}-b{b_idx}-s{s_idx}"
                        raw: dict[str, Any] = _make_visualizer_download_export(
                            shot_id=sid,
                            with_scale=True,
                            puck_conductance=cond,
                        )
                        raw["user_id"] = uid
                        raw["bean_brand"] = "TestRoaster"
                        raw["bean_type"] = bean
                        raw["espresso_enjoyment"] = rating
                        raw["clock"] = 1_700_000_000 + dt_sec
                        raw["profile_title"] = "Lever" if (s_idx % 2 == 0) else "Adaptive"
                        (root / f"{sid}.json").write_text(json.dumps(raw), encoding="utf-8")

            # Also add unrated, no-scale, and tea shots to verify strict exclusion.
            unrated = _make_visualizer_download_export(shot_id="unrated-1", with_scale=True)
            unrated["espresso_enjoyment"] = 0
            (root / "unrated.json").write_text(json.dumps(unrated), encoding="utf-8")

            noscale = _make_visualizer_download_export(shot_id="noscale-1", with_scale=False)
            noscale["user_id"] = "user-0"
            noscale["espresso_enjoyment"] = 90
            (root / "noscale.json").write_text(json.dumps(noscale), encoding="utf-8")

            tea = _make_visualizer_download_export(shot_id="tea-1", with_scale=True)
            tea["user_id"] = "user-0"
            tea["profile_title"] = "Tea portafilter/Tisane v2"
            tea["espresso_enjoyment"] = 95
            (root / "tea.json").write_text(json.dumps(tea), encoding="utf-8")

            filter3 = _make_visualizer_download_export(shot_id="filter3-1", with_scale=True)
            filter3["user_id"] = "user-0"
            filter3["profile_title"] = "Visualizer/Filter3 Showroom v2"
            filter3["espresso_enjoyment"] = 90
            (root / "filter3.json").write_text(json.dumps(filter3), encoding="utf-8")

            source = VisualizerPreferenceRewardSource([root])
            shots = source.load_rated_shots()
            pairs = source.load_preference_pairs()
            self.assertEqual(len(shots), 32)
            self.assertGreaterEqual(len(pairs), 20)
            self.assertEqual(source.rejected_count, 4)
            # User 3 used 1..10 scale -> must be detected automatically!
            assert source.last_jnd_result is not None
            self.assertEqual(source.last_jnd_result.calibrations["vis_user-3"].detected_scale_max, 10.0)

            trainer = PreferenceRewardTrainer(
                PreferenceRewardConfig(
                    hidden_dim=16,
                    emb_dim=8,
                    epochs=3,
                    cv_folds=2,
                    device="cpu",
                    seed=7,
                )
            )
            artifact, metrics = trainer.train_and_evaluate(shots, pairs)
            self.assertGreaterEqual(metrics.total_queries, 1)
            decoded = decode_h3_bin(encode_h3_bin(artifact))
            self.assertEqual(decoded.emb_dim, artifact.emb_dim)
            self.assertEqual(decoded.use_local_override, artifact.use_local_override)


if __name__ == "__main__":
    unittest.main()
