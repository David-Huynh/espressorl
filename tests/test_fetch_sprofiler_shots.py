from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError

from espresso_rl.adapters.gaggiuino_shot_export import (
    GaggiuinoExportEpisodeSource,
    parse_gaggiuino_export_payload,
)
from espresso_rl.adapters.sprofiler_shot_export import (
    ORIGIN,
    FetchSummary,
    fetch_sprofiler_shots,
    parse_sprofiler_shot_html,
)
from espresso_rl.domain.hydraulic_world_model import WeightSource, build_episode_tensors

_FIXTURES = Path(__file__).with_name("fixtures")
_LISTING = (_FIXTURES / "sprofiler_listing.html").read_text(encoding="utf-8")
_SHOT = (_FIXTURES / "sprofiler_shot.html").read_text(encoding="utf-8")
_FIRST, _SECOND, _THIRD = (f"00000000-0000-4000-8000-{i:012d}" for i in (1, 2, 3))


class SprofilerShotTests(unittest.TestCase):
    def test_export_loads_as_a_canonical_episode_with_unobserved_weight(self) -> None:
        export, group = parse_sprofiler_shot_html(_SHOT, _FIRST)
        self.assertEqual(export["datapoints"]["timeInShot"][-1], 2200)
        self.assertEqual(export["reported_weight_g"][-1], 1.2)
        self.assertEqual(export["reported_weight_flow_g_s"], [0.0] * 9)
        self.assertEqual(export["source"], "sprofiler_public")
        self.assertRegex(group, r"^contributor-[0-9a-f]{64}$")
        text = json.dumps(export) + group
        for omitted in ("Example contributor", "Example machine label", "Example tasting notes", "000000000011"):
            self.assertNotIn(omitted, text)

        episode = parse_gaggiuino_export_payload(export, context_group_key=group)
        self.assertEqual(episode.step_count, 9)
        self.assertEqual(episode.trust_weight, 0.25)
        self.assertEqual(episode.effective_group_key, group)
        self.assertAlmostEqual(float(episode.sequence.pressure_bar[1]), 1 + 25 / 300, places=5)
        self.assertEqual(float(episode.sequence.pump_flow_ml_s[-1]), 3.0)
        self.assertEqual(float(episode.sequence.temperature_c[-1]), 92.0)
        self.assertEqual(float(episode.sequence.temperature_target_c[-1]), 93.0)
        self.assertEqual(episode.weight_source, WeightSource.ESTIMATED)
        self.assertIsNone(episode.terminal_yield_g)
        self.assertFalse(episode.dose_observed)
        self.assertFalse(episode.sequence.weight_g.any())
        self.assertFalse(build_episode_tensors(episode).scale_target_mask.any())

    def test_missing_optional_weight_series_still_yields_an_episode(self) -> None:
        html = "\n".join(line for line in _SHOT.splitlines() if "line('Shot Weight'" not in line)
        export, _ = parse_sprofiler_shot_html(html, _FIRST)
        self.assertNotIn("reported_weight_g", export)
        self.assertFalse(parse_gaggiuino_export_payload(export).has_scale_telemetry)

    def test_rejects_missing_non_finite_impossible_or_misaligned_telemetry(self) -> None:
        cases = (
            ("'Pump Flow'", "'Unknown'", "missing chart series"),
            ('"y":0.4', '"y":NaN', "invalid point"),
            ('"y":0.4', '"y":true', "invalid point"),
            ('"y":0.4', '"y":90', "pressure out of physical range"),
            ('"x":2200,"y":8', '"x":2300,"y":8', "timestamps do not match"),
            ("93°C", "unknown", "missing shot temperature setting"),
        )
        for before, after, message in cases:
            with self.subTest(after=after), self.assertRaisesRegex(ValueError, message):
                parse_sprofiler_shot_html(_SHOT.replace(before, after, 1), _FIRST)


class SprofilerFetchTests(unittest.TestCase):
    def test_paginates_deduplicates_and_loads_from_the_training_source(self) -> None:
        calls: list[str] = []
        delays: list[float] = []
        rejected: list[tuple[str, str]] = []
        finished_pages: list[int] = []
        responses = {
            f"{ORIGIN}/robots.txt": "User-agent: *\nDisallow:\nCrawl-delay: 2\n",
            f"{ORIGIN}/shots?page=101": _LISTING,
            f"{ORIGIN}/shots?page=102": f'<a href="/shot/{_FIRST}">View</a><a href="/shot/{_THIRD}">View</a>',
            f"{ORIGIN}/shot/{_FIRST}": _SHOT,
            f"{ORIGIN}/shot/{_SECOND}": "<main>Missing chart</main>",
            f"{ORIGIN}/shot/{_THIRD}": _SHOT,
        }

        def fetch(url: str) -> str:
            calls.append(url)
            return responses[url]

        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "shots"
            summary = fetch_sprofiler_shots(
                out_dir,
                limit=2,
                start_page=101,
                fetch_text=fetch,
                sleep_fn=delays.append,
                on_rejected=lambda shot_id, reason: rejected.append((shot_id, reason)),
                on_page_finished=finished_pages.append,
            )
            self.assertEqual(summary, FetchSummary(saved=2, skipped=0, rejected=1, pages=2))
            self.assertEqual(calls, [
                f"{ORIGIN}/robots.txt",
                f"{ORIGIN}/shots?page=101",
                f"{ORIGIN}/shot/{_FIRST}",
                f"{ORIGIN}/shot/{_SECOND}",
                f"{ORIGIN}/shots?page=102",
                f"{ORIGIN}/shot/{_THIRD}",
            ])
            self.assertEqual(delays, [2] * 5)
            self.assertEqual(rejected, [(_SECOND, "expected one public shot chart")])
            self.assertEqual(finished_pages, [101, 102])
            self.assertEqual(sorted(path.stem for path in out_dir.rglob("*.json")), [_FIRST, _THIRD])
            self.assertFalse(list(out_dir.rglob("*.tmp")))
            source = GaggiuinoExportEpisodeSource([out_dir])
            episodes = source.list_episodes()
            self.assertEqual(len(episodes), 2)
            self.assertEqual(source.rejected_count, 0)
            self.assertEqual(episodes[0].effective_group_key, episodes[1].effective_group_key)
            self.assertTrue(all(ep.trust_weight == 0.25 and not ep.has_scale_telemetry for ep in episodes))

            calls.clear()
            finished_pages.clear()
            summary = fetch_sprofiler_shots(
                out_dir,
                start_page=101,
                fetch_text=fetch,
                sleep_fn=delays.append,
                on_page_finished=finished_pages.append,
            )
            self.assertEqual(summary, FetchSummary(saved=0, skipped=2, rejected=1, pages=2))
            self.assertEqual(finished_pages, [101, 102])
            self.assertNotIn(f"{ORIGIN}/shot/{_FIRST}", calls)
            self.assertNotIn(f"{ORIGIN}/shot/{_THIRD}", calls)

    def test_stops_at_rate_limit_and_keeps_completed_exports(self) -> None:
        finished_pages: list[int] = []

        def fetch(url: str) -> str:
            if url.endswith(f"/shot/{_SECOND}"):
                raise HTTPError(url, 429, "Too Many Requests", {"Retry-After": "60"}, None)
            return {
                f"{ORIGIN}/robots.txt": "User-agent: *\nDisallow:\n",
                f"{ORIGIN}/shots": _LISTING,
                f"{ORIGIN}/shot/{_FIRST}": _SHOT,
            }[url]

        with TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            with self.assertRaises(HTTPError) as error:
                fetch_sprofiler_shots(
                    out_dir,
                    fetch_text=fetch,
                    sleep_fn=lambda _: None,
                    on_page_finished=finished_pages.append,
                )
            self.assertEqual(error.exception.code, 429)
            self.assertEqual([p.stem for p in out_dir.rglob("*.json")], [_FIRST])
            self.assertEqual(finished_pages, [])

    def test_limit_mid_page_leaves_page_unfinished(self) -> None:
        finished_pages: list[int] = []
        responses = {
            f"{ORIGIN}/robots.txt": "User-agent: *\nDisallow:\n",
            f"{ORIGIN}/shots": _LISTING,
            f"{ORIGIN}/shot/{_FIRST}": _SHOT,
        }

        with TemporaryDirectory() as tmp:
            summary = fetch_sprofiler_shots(
                Path(tmp),
                limit=1,
                fetch_text=responses.__getitem__,
                sleep_fn=lambda _: None,
                on_page_finished=finished_pages.append,
            )
        self.assertEqual(summary, FetchSummary(saved=1, skipped=0, rejected=0, pages=1))
        self.assertEqual(finished_pages, [])

    def test_robots_denial_prevents_listing_request(self) -> None:
        calls: list[str] = []

        def fetch(url: str) -> str:
            calls.append(url)
            return "User-agent: *\nDisallow: /shots\n"

        with TemporaryDirectory() as tmp, self.assertRaises(PermissionError):
            fetch_sprofiler_shots(Path(tmp), fetch_text=fetch, sleep_fn=lambda _: None)
        self.assertEqual(calls, [f"{ORIGIN}/robots.txt"])
