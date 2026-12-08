"""Collect public SProfiler chart data as offline Gaggiuino-compatible exports."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

from espresso_rl.adapters.gaggiuino_shot_export import parse_gaggiuino_export_payload

ORIGIN = "https://sprofiler.io"
USER_AGENT = "EspressoRL-SProfiler/0.1"
REQUEST_INTERVAL_S = 1.0
_MAX_RESPONSE_BYTES = 2_000_000
_UUID = r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}"
_PUBLIC_LINK = re.compile(rf"(?:{re.escape(ORIGIN)})?/(shot|users)/({_UUID})/?")
_CHART_LINE = re.compile(r"""(?m)^[ \t]*line\(\s*(['"])([^'"\r\n]+)\1\s*,\s*(?=\[)""")
_TEMPERATURE_SETTING = re.compile(
    r"<dt\b[^<>]*>\s*(?:<span\b[^<>]*>\s*</span>\s*)?(?:Target\s+)?Temp(?:erature)?\s*</dt>"
    r"\s*<dd\b[^<>]*>\s*(\d{1,3}(?:\.\d+)?)\s*(?:°|&deg;|&#176;)C\s*</dd>",
    re.IGNORECASE,
)
_REQUIRED_SERIES = {
    "Pressure": "pressure",
    "Target Pressure": "targetPressure",
    "Pump Flow": "pumpFlow",
    "Target Flow": "targetPumpFlow",
    "Temperature (°C)": "temperature",
}
_REPORTED_WEIGHT_SERIES = {"Shot Weight": "reported_weight_g", "Weight Flow": "reported_weight_flow_g_s"}


class _Page(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__()
        self.shot_ids: dict[str, None] = {}
        self.owner_ids: set[str] = set()
        self.chart_scripts: list[str] = []
        self.has_next = False
        self._in_script = False
        self.feed(html)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "a":
            match = _PUBLIC_LINK.fullmatch(attributes.get("href") or "")
            if match:
                resource, identifier = match.groups()
                if resource == "shot":
                    self.shot_ids[identifier] = None
                else:
                    self.owner_ids.add(identifier)
        elif tag == "button" and attributes.get("rel") == "next" and "disabled" not in attributes:
            self.has_next = True
        elif tag == "script":
            self._in_script = "src" not in attributes

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_script and "canvas.shotChart = new Chart" in data and "espressoShotChart" in data:
            self.chart_scripts.append(data)


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max


def _read_chart(script: str) -> dict[str, tuple[list[float], list[float]]]:
    decoder = json.JSONDecoder()
    series: dict[str, tuple[list[float], list[float]]] = {}
    for match in _CHART_LINE.finditer(script):
        label = match[2]
        if label not in _REQUIRED_SERIES and label not in _REPORTED_WEIGHT_SERIES:
            continue
        if label in series:
            raise ValueError(f"duplicate {label} series")
        try:
            points, _ = decoder.raw_decode(script, match.end())
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"invalid JSON points in the {label} series") from exc

        timestamps: list[float] = []
        values: list[float] = []
        for point in points:
            if not isinstance(point, dict) or not all(_is_finite_number(point.get(k)) for k in ("x", "y")):
                raise ValueError(f"invalid point in the {label} series")
            timestamps.append(point["x"])
            values.append(point["y"])
        series[label] = (timestamps, values)
    return series


def parse_sprofiler_shot_html(html: str, shot_id: str) -> tuple[dict[str, Any], str]:
    """Return validated training input and a hashed contributor group for one public shot."""
    if not re.fullmatch(_UUID, shot_id):
        raise ValueError("invalid SProfiler shot ID")
    page = _Page(html)
    if len(page.chart_scripts) != 1:
        raise ValueError("expected one public shot chart")
    series = _read_chart(page.chart_scripts[0])
    missing = [label for label in _REQUIRED_SERIES if label not in series]
    if missing:
        raise ValueError(f"missing chart series: {', '.join(missing)}")

    time_ms = series["Pressure"][0]
    if not time_ms or time_ms[0] < 0 or time_ms[-1] - time_ms[0] < 2_000:
        raise ValueError("expected at least two seconds of shot chart timestamps in milliseconds")
    if any(later <= earlier for earlier, later in zip(time_ms, time_ms[1:])):
        raise ValueError("shot chart timestamps must be strictly increasing")
    temperature = _TEMPERATURE_SETTING.search(html)
    if temperature is None:
        raise ValueError("missing shot temperature setting")

    datapoints = {"timeInShot": time_ms, "targetTemperature": [float(temperature[1])] * len(time_ms)}
    export: dict[str, Any] = {"id": shot_id, "source": "sprofiler_public", "datapoints": datapoints}
    for label, (timestamps, values) in series.items():
        if label in _REQUIRED_SERIES:
            if timestamps != time_ms:
                raise ValueError(f"{label} timestamps do not match the pressure timestamps")
            datapoints[_REQUIRED_SERIES[label]] = values
        elif timestamps == time_ms:
            # Keep the displayed curves available for inspection outside the training channels.
            export[_REPORTED_WEIGHT_SERIES[label]] = values

    parse_gaggiuino_export_payload(export, scaled_by_10=False)
    if len(page.owner_ids) == 1:
        owner_id = next(iter(page.owner_ids))
        group = hashlib.sha256(f"sprofiler:{owner_id}".encode("ascii")).hexdigest()
        return export, f"contributor-{group}"
    return export, "unknown-contributor"


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _fetch_text(url: str) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html, text/plain"})
    with build_opener(_NoRedirects()).open(request, timeout=20) as response:
        body = response.read(_MAX_RESPONSE_BYTES + 1)
    if len(body) > _MAX_RESPONSE_BYTES:
        raise ValueError("SProfiler response exceeds the size limit")
    return body.decode("utf-8")


def _write_export(path: Path, export: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False)
    temp_path = Path(temporary.name)
    try:
        with temporary:
            json.dump(export, temporary, allow_nan=False, separators=(",", ":"))
            temporary.write("\n")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


@dataclass(frozen=True)
class FetchSummary:
    saved: int
    skipped: int
    rejected: int
    pages: int


def fetch_sprofiler_shots(
    out_dir: Path,
    *,
    limit: int = 20,
    max_pages: int = 5,
    start_page: int = 1,
    fetch_text: Callable[[str], str] = _fetch_text,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_rejected: Callable[[str, str], None] | None = None,
    on_page_finished: Callable[[int], None] | None = None,
) -> FetchSummary:
    """Download a bounded sample using sequential public GET requests."""
    if min(limit, max_pages, start_page) < 1:
        raise ValueError("limit, max_pages and start_page must be positive")

    robots = RobotFileParser(f"{ORIGIN}/robots.txt")
    try:
        robots.parse(fetch_text(robots.url).splitlines())
    except HTTPError as exc:
        if exc.code not in {404, 410}:
            raise
        exc.close()
        robots.parse([])
    interval = max(REQUEST_INTERVAL_S, robots.crawl_delay(USER_AGENT) or 0)

    def get_public(url: str) -> str:
        if not robots.can_fetch(USER_AGENT, url):
            raise PermissionError(f"SProfiler robots.txt disallows {url}")
        sleep_fn(interval)
        return fetch_text(url)

    existing = {path.stem for path in out_dir.rglob("*.json") if path.is_file()}
    listed: set[str] = set()
    saved = skipped = rejected = pages = 0
    for page_number in range(start_page, start_page + max_pages):
        query = f"?page={page_number}" if page_number > 1 else ""
        listing = _Page(get_public(f"{ORIGIN}/shots{query}"))
        pages += 1
        if pages == 1 and not listing.shot_ids:
            raise ValueError("no public shot links found on the SProfiler listing")
        shot_ids = [shot_id for shot_id in listing.shot_ids if shot_id not in listed]
        if not shot_ids:
            break
        listed.update(shot_ids)
        for shot_id in shot_ids:
            if saved == limit:
                break
            if shot_id in existing:
                skipped += 1
                continue
            try:
                html = get_public(f"{ORIGIN}/shot/{shot_id}")
                export, group = parse_sprofiler_shot_html(html, shot_id)
            except HTTPError as exc:
                if exc.code not in {404, 410}:
                    raise
                exc.close()
                rejected += 1
                if on_rejected is not None:
                    on_rejected(shot_id, f"public page returned HTTP {exc.code}")
                continue
            except ValueError as exc:
                rejected += 1
                if on_rejected is not None:
                    on_rejected(shot_id, str(exc))
                continue
            _write_export(out_dir / group / f"{shot_id}.json", export)
            saved += 1
        else:
            if on_page_finished is not None:
                on_page_finished(page_number)
        if saved == limit or not listing.has_next:
            break
    return FetchSummary(saved=saved, skipped=skipped, rejected=rejected, pages=pages)
