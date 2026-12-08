from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Mapping

from espresso_rl.adapters.visualizer_shot_export import VisualizerExportEpisodeSource
from test_gaggiuino_and_visualizer_adapters import _make_visualizer_download_export

SCRIPTS_DIR = Path(__file__).parents[1] / "scripts" / "data"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fetch_visualizer_shots as fetcher_cli  # noqa: E402


class FetchVisualizerShotsTests(unittest.TestCase):
    def test_resumable_pagination_retry_after_and_safe_ids(self) -> None:
        shots_by_id = {
            "shot-a1": _make_visualizer_download_export(shot_id="shot-a1", with_scale=True),
            "shot-b2": _make_visualizer_download_export(shot_id="shot-b2", with_scale=False),
            "shot-c3": _make_visualizer_download_export(shot_id="shot-c3", with_scale=True),
        }
        calls: list[str] = []
        sleeps: list[float] = []
        rate_limited_once = {"done": False}

        def fake_fetch(url: str, _headers: Mapping[str, str], _timeout: float) -> fetcher_cli.HttpResponse:
            calls.append(url)
            if "/api/shots?" in url and "page=1" in url:
                body = {
                    "data": [
                        {"id": "shot-a1", "clock": 100},
                        {"id": "../traversal_attack", "clock": 101},
                        {"id": "shot-b2", "clock": 102},
                    ],
                    "paging": {"count": 4, "page": 1, "items": 3, "pages": 2},
                }
                return fetcher_cli.HttpResponse(200, json.dumps(body).encode("utf-8"), {})
            if "/api/shots?" in url and "page=2" in url:
                body = {
                    "data": [{"id": "shot-c3", "clock": 103}],
                    "paging": {"count": 4, "page": 2, "items": 3, "pages": 2},
                }
                return fetcher_cli.HttpResponse(200, json.dumps(body).encode("utf-8"), {})
            if url.endswith("/api/shots/shot-b2/download") and not rate_limited_once["done"]:
                rate_limited_once["done"] = True
                return fetcher_cli.HttpResponse(429, b"rate limited", {"retry-after": "3"})
            for sid, payload in shots_by_id.items():
                if url.endswith(f"/api/shots/{sid}/download"):
                    return fetcher_cli.HttpResponse(200, json.dumps(payload).encode("utf-8"), {})
            return fetcher_cli.HttpResponse(404, b"not found", {})

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "visualizer_shots"

            # First run: download 2 shots -> gets shot-a1, rejects ../traversal_attack, retries 429 on shot-b2.
            s1 = fetcher_cli.fetch_visualizer_shots(
                out_dir=out_dir,
                limit=2,
                per_page=3,
                delay_s=0.5,
                fetcher=fake_fetch,
                sleep_fn=sleeps.append,
                progress_every=1,
            )
            self.assertEqual(s1.downloaded, 2)
            self.assertEqual(s1.failed, 1)  # traversal ID rejected
            self.assertEqual(s1.valid_scale, 1)
            self.assertEqual(s1.valid_no_scale, 1)
            self.assertIn(3.0, sleeps)  # honored Retry-After: 3
            self.assertTrue((out_dir / "shot-a1.json").exists())
            self.assertTrue((out_dir / "shot-b2.json").exists())
            self.assertFalse((out_dir / "shot-c3.json").exists())

            # Second run: resumes directly at page 2 (never re-queries page 1) and fetches shot-c3.
            calls.clear()
            s2 = fetcher_cli.fetch_visualizer_shots(
                out_dir=out_dir,
                limit=5,
                per_page=3,
                delay_s=0.5,
                fetcher=fake_fetch,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(s2.downloaded, 1)
            self.assertEqual(s2.skipped_existing, 0)
            self.assertEqual(s2.valid_scale, 1)
            self.assertTrue((out_dir / "shot-c3.json").exists())
            self.assertFalse(any("page=1" in u for u in calls))
            self.assertFalse(any("shot-a1/download" in u for u in calls))
            self.assertFalse(any("shot-b2/download" in u for u in calls))

            # Third run with reset_state=True: re-scans from page 1 and skips all 3 existing files without re-downloading.
            calls.clear()
            s3 = fetcher_cli.fetch_visualizer_shots(
                out_dir=out_dir,
                limit=5,
                per_page=3,
                delay_s=0.5,
                reset_state=True,
                fetcher=fake_fetch,
                sleep_fn=sleeps.append,
            )
            self.assertEqual(s3.downloaded, 0)
            self.assertEqual(s3.skipped_existing, 3)
            self.assertFalse(any("/download" in u for u in calls))

            # Downloaded directory (including hidden .fetch_state) loads cleanly with 0 rejections!
            src = VisualizerExportEpisodeSource([out_dir], trust_weight=0.25)
            episodes = src.list_episodes()
            self.assertEqual(len(episodes), 3)
            self.assertEqual(src.rejected_count, 0)

    def test_countless_pagination_when_pages_is_none(self) -> None:
        shots_by_id = {
            "shot-p1a": _make_visualizer_download_export(shot_id="shot-p1a", with_scale=True),
            "shot-p1b": _make_visualizer_download_export(shot_id="shot-p1b", with_scale=True),
            "shot-p2a": _make_visualizer_download_export(shot_id="shot-p2a", with_scale=True),
        }

        def fake_fetch(url: str, _headers: Mapping[str, str], _timeout: float) -> fetcher_cli.HttpResponse:
            if "/api/shots?" in url and "page=1" in url:
                body = {
                    "data": [{"id": "shot-p1a"}, {"id": "shot-p1b"}],
                    "paging": {"count": None, "page": 1, "limit": 2, "pages": None},
                }
                return fetcher_cli.HttpResponse(200, json.dumps(body).encode("utf-8"), {})
            if "/api/shots?" in url and "page=2" in url:
                body = {
                    "data": [{"id": "shot-p2a"}],
                    "paging": {"count": None, "page": 2, "limit": 2, "pages": None},
                }
                return fetcher_cli.HttpResponse(200, json.dumps(body).encode("utf-8"), {})
            for sid, payload in shots_by_id.items():
                if url.endswith(f"/api/shots/{sid}/download"):
                    return fetcher_cli.HttpResponse(200, json.dumps(payload).encode("utf-8"), {})
            return fetcher_cli.HttpResponse(404, b"not found", {})

        with tempfile.TemporaryDirectory() as tmp:
            summary = fetcher_cli.fetch_visualizer_shots(
                out_dir=Path(tmp),
                limit=10,
                per_page=2,
                delay_s=0.25,
                fetcher=fake_fetch,
                sleep_fn=lambda _s: None,
            )
            self.assertEqual(summary.downloaded, 3)
            self.assertEqual(summary.last_page, 3)

    def test_persistent_429_stops_cleanly_without_marking_shots_permanently_failed(self) -> None:
        def fake_fetch(url: str, _headers: Mapping[str, str], _timeout: float) -> fetcher_cli.HttpResponse:
            if "/api/shots?" in url:
                body = {
                    "data": [{"id": "shot-r1"}, {"id": "shot-r2"}, {"id": "shot-r3"}],
                    "paging": {"count": None, "page": 1, "limit": 3, "pages": None},
                }
                return fetcher_cli.HttpResponse(200, json.dumps(body).encode("utf-8"), {})
            return fetcher_cli.HttpResponse(429, b"rate limited", {})

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = fetcher_cli.fetch_visualizer_shots(
                out_dir=out_dir,
                limit=5,
                per_page=3,
                delay_s=0.25,
                max_retries=1,
                max_consecutive_rate_limits=2,
                fetcher=fake_fetch,
                sleep_fn=lambda _s: None,
            )
            self.assertEqual(summary.downloaded, 0)
            self.assertEqual(summary.failed, 0)
            self.assertEqual(summary.last_page, 1)
            state = json.loads((out_dir / ".fetch_state").read_text(encoding="utf-8"))
            self.assertEqual(state["next_page"], 1)
            self.assertEqual(state["failed_ids"], [])

    def test_rated_prior_only_prefilters_reuses_local_validates_scale_and_checks_auth(self) -> None:
        def _rated_export(shot_id: str, *, with_scale: bool = True, enjoyment: int = 85, profile: str = "Adaptive") -> dict:
            raw = _make_visualizer_download_export(shot_id=shot_id, with_scale=with_scale)
            raw["user_id"] = "user-abc"
            raw["bean_brand"] = "TestRoaster"
            raw["bean_type"] = "TestBean"
            raw["espresso_enjoyment"] = enjoyment
            raw["profile_title"] = profile
            return raw

        reused_payload = _rated_export("shot-reused", with_scale=True, enjoyment=90)
        fresh_good_payload = _rated_export("shot-good", with_scale=True, enjoyment=82)
        fake_scale_payload = _rated_export("shot-noscale", with_scale=False, enjoyment=88)
        fake_scale_payload["drink_weight"] = 38.0  # listing claims weight, but telemetry has no scale!

        calls: list[tuple[str, Mapping[str, str]]] = []

        def fake_fetch(url: str, headers: Mapping[str, str], _timeout: float) -> fetcher_cli.HttpResponse:
            calls.append((url, dict(headers)))
            if "/api/shots?" in url:
                has_auth = "Authorization" in headers
                body = {
                    "user_id": "premium-user-9999" if has_auth else None,
                    "data": [
                        # Should be prefiltered BEFORE /download:
                        {"id": "skip-unrated", "espresso_enjoyment": 0, "user_id": "u1", "bean_brand": "A", "bean_type": "B", "bean_weight": 18, "drink_weight": 36, "profile_title": "Classic"},
                        {"id": "skip-unknown-bean", "espresso_enjoyment": 85, "user_id": "u1", "bean_brand": "Unknown roaster", "bean_type": "Unknown bean", "bean_weight": 18, "drink_weight": 36, "profile_title": "Classic"},
                        {"id": "skip-no-dose", "espresso_enjoyment": 85, "user_id": "u1", "bean_brand": "A", "bean_type": "B", "bean_weight": 0, "drink_weight": 36, "profile_title": "Classic"},
                        {"id": "skip-filter3", "espresso_enjoyment": 90, "user_id": "u1", "bean_brand": "A", "bean_type": "B", "bean_weight": 22, "drink_weight": 350, "profile_title": "Visualizer/Filter3 Showroom v2"},
                        # Should be copied from reuse_dir with ZERO /download HTTP calls:
                        {"id": "shot-reused", "espresso_enjoyment": 90, "user_id": "user-abc", "bean_brand": "TestRoaster", "bean_type": "TestBean", "bean_weight": 18, "drink_weight": 36, "profile_title": "Adaptive"},
                        # Passes prefilter, downloaded, rejected post-filter (no scale telemetry):
                        {"id": "shot-noscale", "espresso_enjoyment": 88, "user_id": "user-abc", "bean_brand": "TestRoaster", "bean_type": "TestBean", "bean_weight": 18, "drink_weight": 38, "profile_title": "Adaptive"},
                        # Passes prefilter + post-filter -> saved!
                        {"id": "shot-good", "espresso_enjoyment": 82, "user_id": "user-abc", "bean_brand": "TestRoaster", "bean_type": "TestBean", "bean_weight": 18, "drink_weight": 36, "profile_title": "Adaptive"},
                    ],
                    "paging": {"count": None, "page": 1, "limit": 100, "pages": None},
                }
                return fetcher_cli.HttpResponse(200, json.dumps(body).encode("utf-8"), {})
            if url.endswith("/api/shots/shot-good/download"):
                return fetcher_cli.HttpResponse(200, json.dumps(fresh_good_payload).encode("utf-8"), {})
            if url.endswith("/api/shots/shot-noscale/download"):
                return fetcher_cli.HttpResponse(200, json.dumps(fake_scale_payload).encode("utf-8"), {})
            return fetcher_cli.HttpResponse(404, b"not found", {})

        with tempfile.TemporaryDirectory() as tmp:
            reuse_dir = Path(tmp) / "bulk"
            out_dir = Path(tmp) / "rated"
            reuse_dir.mkdir(parents=True)
            (reuse_dir / "shot-reused.json").write_text(json.dumps(reused_payload), encoding="utf-8")

            # Missing credentials must fail loudly when require_auth=True.
            with self.assertRaises(RuntimeError):
                fetcher_cli.fetch_visualizer_shots(
                    out_dir=out_dir,
                    limit=10,
                    rated_prior_only=True,
                    require_auth=True,
                    env={},
                    fetcher=fake_fetch,
                    sleep_fn=lambda _s: None,
                )

            # Invalid enjoyment bounds rejected.
            with self.assertRaises(ValueError):
                fetcher_cli.fetch_visualizer_shots(
                    out_dir=out_dir,
                    limit=10,
                    min_enjoyment=80,
                    max_enjoyment=50,
                    fetcher=fake_fetch,
                    sleep_fn=lambda _s: None,
                )

            # Authenticated run with reuse_dirs + rated_prior_only=True.
            summary = fetcher_cli.fetch_visualizer_shots(
                out_dir=out_dir,
                limit=10,
                rated_prior_only=True,
                reuse_dirs=[reuse_dir],
                require_auth=True,
                env={"VISUALIZER_EMAIL": "a@example.com", "VISUALIZER_PASSWORD": "secret"},
                fetcher=fake_fetch,
                sleep_fn=lambda _s: None,
            )
            self.assertEqual(summary.authenticated_user_id, "premium-user-9999")
            self.assertEqual(summary.skipped_prefilter, 4)
            self.assertEqual(summary.copied_from_reuse, 1)
            self.assertEqual(summary.rejected_postfilter, 1)
            self.assertEqual(summary.downloaded, 1)
            self.assertTrue((out_dir / "shot-reused.json").exists())
            self.assertTrue((out_dir / "shot-good.json").exists())
            self.assertFalse((out_dir / "shot-noscale.json").exists())

            # Confirm server-side filter params were sent and skipped/reused shots never hit /download.
            list_urls = [u for u, _h in calls if "/api/shots?" in u]
            self.assertEqual(len(list_urls), 1)
            self.assertIn("min_enjoyment=1", list_urls[0])
            self.assertIn("full=true", list_urls[0])
            dl_urls = [u for u, _h in calls if "/download" in u]
            self.assertEqual(len(dl_urls), 2)  # only shot-noscale and shot-good!
            self.assertFalse(any("shot-reused" in u for u in dl_urls))
            self.assertFalse(any("skip-" in u for u in dl_urls))

            # Offline seed_rated_shots_from_dir copies only valid rated scale shots.
            seed_out = Path(tmp) / "seeded"
            (reuse_dir / "shot-noscale.json").write_text(json.dumps(fake_scale_payload), encoding="utf-8")
            (reuse_dir / "shot-filter3.json").write_text(
                json.dumps(_rated_export("shot-filter3", profile="Visualizer/Filter3 Showroom v2")),
                encoding="utf-8",
            )
            stats = fetcher_cli.seed_rated_shots_from_dir(source_dirs=[reuse_dir], out_dir=seed_out)
            self.assertEqual(stats["copied"], 1)
            self.assertEqual(stats["rejected"], 2)
            self.assertTrue((seed_out / "shot-reused.json").exists())

    def test_diverse_users_discovers_selects_intact_contrasting_bags_and_skips_saturated_or_flat_users(self) -> None:
        def _entry(sid: str, uid: str, bean: str, enjoyment: int, clock: int, profile: str = "Adaptive") -> dict:
            return {
                "id": sid,
                "user_id": uid,
                "bean_brand": "Roaster",
                "bean_type": bean,
                "bean_weight": 18.0,
                "drink_weight": 36.0,
                "espresso_enjoyment": enjoyment,
                "clock": clock,
                "profile_title": profile,
            }

        def _full_shot(sid: str, uid: str, bean: str, enjoyment: int, clock: int) -> dict:
            raw = _make_visualizer_download_export(shot_id=sid, with_scale=True)
            raw["user_id"] = uid
            raw["bean_brand"] = "Roaster"
            raw["bean_type"] = bean
            raw["espresso_enjoyment"] = enjoyment
            raw["clock"] = clock
            raw["profile_title"] = "Adaptive"
            return raw

        # Build shots for 3 users:
        # - user-saturated: already has >= 2 files in out_dir -> MUST NEVER be queried!
        # - user-flat: has 5 shots on one bean all rated 90 (zero variance) -> inspected, 0 downloads!
        # - user-rich: has 1 intact contrasting bag (4 shots: 70, 80, 88, 92) + 1 orphan 2-shot bag -> ONLY the 4-shot intact bag downloaded when min_shots_per_bag=4!
        base_ts = 1_700_000_000
        user_rich_entries = [
            _entry(f"rich-b1-{i}", "user-rich", "Ethiopia", rating, base_ts + i * 3600)
            for i, rating in enumerate([70, 80, 88, 92])
        ] + [
            _entry("rich-orphan-0", "user-rich", "Orphan", 75, base_ts + 100),
            _entry("rich-orphan-1", "user-rich", "Orphan", 90, base_ts + 200),
            _entry("rich-old-0", "user-rich", "Ethiopia", 65, base_ts - 40 * 86_400),
            _entry("rich-old-1", "user-rich", "Ethiopia", 85, base_ts - 40 * 86_400 + 3600),
        ]
        user_flat_entries = [
            _entry(f"flat-{i}", "user-flat", "Blend", 90, base_ts + i * 3600) for i in range(5)
        ]
        user_noscale_entries = [
            _entry(f"ns-{i}", "user-noscale", "ManualBean", rating, base_ts + i * 3600)
            for i, rating in enumerate([70, 80, 88, 92, 95])
        ]

        downloads_by_id = {
            f"rich-b1-{i}": _full_shot(f"rich-b1-{i}", "user-rich", "Ethiopia", rating, base_ts + i * 3600)
            for i, rating in enumerate([70, 80, 88, 92])
        }
        for i, rating in enumerate([70, 80, 88, 92, 95]):
            ns_raw = _make_visualizer_download_export(shot_id=f"ns-{i}", with_scale=False)
            ns_raw["user_id"] = "user-noscale"
            ns_raw["bean_brand"] = "Roaster"
            ns_raw["bean_type"] = "ManualBean"
            ns_raw["espresso_enjoyment"] = rating
            ns_raw["drink_weight"] = 36.0
            downloads_by_id[f"ns-{i}"] = ns_raw
        calls: list[str] = []

        def fake_fetch(url: str, headers: Mapping[str, str], _timeout: float) -> fetcher_cli.HttpResponse:
            calls.append(url)
            if "user_id=" not in url and "/api/shots?" in url:
                if "page=300" in url:
                    body = {
                        "user_id": "premium-self" if "Authorization" in headers else None,
                        "data": [
                            _entry("sat-x", "user-saturated", "B", 85, base_ts),
                            _entry("flat-0", "user-flat", "Blend", 90, base_ts),
                            _entry("ns-0", "user-noscale", "ManualBean", 70, base_ts),
                            _entry("rich-b1-0", "user-rich", "Ethiopia", 70, base_ts),
                        ],
                        "paging": {"page": 300, "pages": None},
                    }
                    return fetcher_cli.HttpResponse(200, json.dumps(body).encode("utf-8"), {})
                return fetcher_cli.HttpResponse(200, json.dumps({"user_id": "premium-self", "data": []}).encode("utf-8"), {})
            if "user_id=user-flat" in url:
                return fetcher_cli.HttpResponse(
                    200, json.dumps({"user_id": "premium-self", "data": user_flat_entries}).encode("utf-8"), {}
                )
            if "user_id=user-noscale" in url:
                return fetcher_cli.HttpResponse(
                    200, json.dumps({"user_id": "premium-self", "data": user_noscale_entries}).encode("utf-8"), {}
                )
            if "user_id=user-rich" in url:
                return fetcher_cli.HttpResponse(
                    200, json.dumps({"user_id": "premium-self", "data": user_rich_entries}).encode("utf-8"), {}
                )
            for sid, payload in downloads_by_id.items():
                if url.endswith(f"/api/shots/{sid}/download"):
                    return fetcher_cli.HttpResponse(200, json.dumps(payload).encode("utf-8"), {})
            return fetcher_cli.HttpResponse(404, b"not found", {})

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rated"
            out_dir.mkdir(parents=True)
            for idx in range(2):
                (out_dir / f"sat-existing-{idx}.json").write_text(
                    json.dumps(_full_shot(f"sat-existing-{idx}", "user-saturated", "Old", 85, base_ts)),
                    encoding="utf-8",
                )

            with self.assertRaises(ValueError):
                fetcher_cli.fetch_visualizer_diverse_users(
                    out_dir=out_dir, min_shots_per_bag=1, fetcher=fake_fetch, sleep_fn=lambda _s: None
                )

            summary = fetcher_cli.fetch_visualizer_diverse_users(
                out_dir=out_dir,
                limit=20,
                min_shots_per_bag=4,
                max_shots_per_bag=10,
                max_bags_per_user=2,
                min_existing_user_shots=2,
                discovery_start_page=300,
                discovery_page_stride=25,
                delay_s=0.25,
                full_listing_interval_s=0.0,
                require_auth=True,
                env={"VISUALIZER_EMAIL": "a@example.com", "VISUALIZER_PASSWORD": "secret"},
                fetcher=fake_fetch,
                sleep_fn=lambda _s: None,
            )
            self.assertEqual(summary.authenticated_user_id, "premium-self")
            self.assertEqual(summary.dates_scanned, 1)
            self.assertEqual(summary.last_page, 325)
            self.assertEqual(summary.users_inspected, 3)  # user-flat, user-noscale, user-rich
            self.assertEqual(summary.users_harvested, 1)
            self.assertEqual(summary.bags_harvested, 1)
            self.assertEqual(summary.downloaded, 4)
            # Manual-weight user-noscale must abort after 2 rejected downloads instead of downloading all 5!
            self.assertEqual(summary.rejected_postfilter, 2)
            self.assertEqual(sum(1 for u in calls if "/ns-" in u and "/download" in u), 2)
            self.assertFalse(any("user_id=user-saturated" in u for u in calls))
            self.assertFalse(any("flat-" in u and "/download" in u for u in calls))
            self.assertFalse(any("rich-orphan" in u for u in calls))
            self.assertFalse(any("rich-old" in u for u in calls))
            for i in range(4):
                self.assertTrue((out_dir / f"rich-b1-{i}.json").exists())

            # Resume run advances from page 325 and never re-queries page 300 or already-inspected users.
            calls.clear()
            summary2 = fetcher_cli.fetch_visualizer_diverse_users(
                out_dir=out_dir,
                limit=20,
                min_shots_per_bag=2,
                min_existing_user_shots=2,
                discovery_start_page=300,
                discovery_page_stride=25,
                full_listing_interval_s=0.0,
                env={"VISUALIZER_EMAIL": "a@example.com", "VISUALIZER_PASSWORD": "secret"},
                fetcher=fake_fetch,
                sleep_fn=lambda _s: None,
            )
            self.assertEqual(summary2.downloaded, 0)
            self.assertFalse(any("page=300" in u for u in calls))
            self.assertFalse(any("user_id=user-rich" in u for u in calls))

            # reset_discovery_cursor=True resets back to page 295 with stride 5, skips already-visited page 300,
            # and preserves inspected_users so already-checked users are never re-queried!
            calls.clear()
            summary3 = fetcher_cli.fetch_visualizer_diverse_users(
                out_dir=out_dir,
                limit=20,
                min_shots_per_bag=2,
                min_existing_user_shots=2,
                discovery_start_page=295,
                discovery_page_stride=5,
                reset_discovery_cursor=True,
                full_listing_interval_s=0.0,
                env={"VISUALIZER_EMAIL": "a@example.com", "VISUALIZER_PASSWORD": "secret"},
                fetcher=fake_fetch,
                sleep_fn=lambda _s: None,
            )
            self.assertEqual(summary3.downloaded, 0)
            self.assertTrue(any("page=295" in u for u in calls))
            self.assertFalse(any("page=300" in u for u in calls))
            self.assertFalse(any("user_id=user-rich" in u for u in calls))


if __name__ == "__main__":
    unittest.main()
