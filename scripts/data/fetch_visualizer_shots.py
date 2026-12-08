"""Resumable offline CLI to download public shots via Visualizer.coffee's documented REST API.

Lives outside the hexagonal core (adapter/CLI layer).
Saves one validated JSON file per shot into a gitignored directory (default:
`data/visualizer_shots/`), tracks pagination progress in `.fetch_state`, respects
HTTP 429 / Retry-After headers, and skips already-downloaded shot IDs on resume.

Optional authentication via environment variables (never CLI args):
  - VISUALIZER_BEARER_TOKEN  (OAuth 2.0 Bearer token)
  - VISUALIZER_EMAIL + VISUALIZER_PASSWORD  (HTTP Basic Auth)
"""
from __future__ import annotations

import argparse
import base64
import gzip
import http.client
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from espresso_rl.adapters.espresso_shot_filter import is_non_espresso_profile
from espresso_rl.adapters.visualizer_shot_export import parse_visualizer_export_payload

DEFAULT_BASE_URL = "https://visualizer.coffee"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "visualizer_shots"
DEFAULT_RATED_OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "visualizer_rated_shots"
STATE_FILENAME = ".fetch_state"
DIVERSE_STATE_FILENAME = ".diverse_fetch_state"
USER_AGENT = "EspressoRL-VisualizerFetch/0.1"
_SAFE_SHOT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_USER_ID_BYTES_RE = re.compile(rb'"user_id"\s*:\s*"([^"]{1,128})"')
_MIN_DELAY_S = 0.20
_MIN_FULL_LISTING_INTERVAL_S = 6.5
_MIN_DIVERSE_FULL_LISTING_INTERVAL_S = 12.5
_UNKNOWN_BEAN_LABELS = frozenset({"", "unknown", "unknown roaster", "unknown bean", "n/a", "none"})


@dataclass(frozen=True)
class HttpResponse:
    status: int
    body: bytes
    headers: Mapping[str, str]


HttpFetcher = Callable[[str, Mapping[str, str], float], HttpResponse]


class _KeepAliveHttpFetcher:
    """Stdlib HTTP/1.1 keep-alive + gzip client avoiding per-shot TLS handshakes."""

    def __init__(self) -> None:
        self._conn: http.client.HTTPConnection | None = None
        self._host_key: tuple[str, str, int] | None = None
        self._ssl_ctx = ssl.create_default_context()

    def _get_conn(self, scheme: str, host: str, port: int, timeout_s: float) -> http.client.HTTPConnection:
        key = (scheme, host, port)
        if self._conn is not None and self._host_key == key:
            self._conn.timeout = timeout_s
            return self._conn
        self.close()
        if scheme == "https":
            self._conn = http.client.HTTPSConnection(host, port, timeout=timeout_s, context=self._ssl_ctx)
        else:
            self._conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        self._host_key = key
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
            self._host_key = None

    def __call__(self, url: str, headers: Mapping[str, str], timeout_s: float) -> HttpResponse:
        current_url = url
        for _redirect in range(4):
            parsed = urllib.parse.urlsplit(current_url)
            scheme = parsed.scheme.lower()
            host = parsed.hostname or ""
            port = parsed.port or (443 if scheme == "https" else 80)
            path = parsed.path or "/"
            if parsed.query:
                path = f"{path}?{parsed.query}"

            req_headers = dict(headers)
            req_headers.setdefault("Connection", "keep-alive")
            req_headers.setdefault("Accept-Encoding", "gzip")

            resp: http.client.HTTPResponse | None = None
            for attempt in range(2):
                conn = self._get_conn(scheme, host, port, timeout_s)
                try:
                    conn.request("GET", path, headers=req_headers)
                    resp = conn.getresponse()
                    break
                except (
                    http.client.RemoteDisconnected,
                    http.client.BadStatusLine,
                    http.client.CannotSendRequest,
                    ConnectionResetError,
                    BrokenPipeError,
                ):
                    self.close()
                    if attempt == 1:
                        raise

            assert resp is not None
            raw_body = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            status = int(resp.status)

            if resp_headers.get("connection", "").lower() == "close":
                self.close()

            if status in {301, 302, 303, 307, 308} and "location" in resp_headers:
                current_url = urllib.parse.urljoin(current_url, resp_headers["location"])
                continue

            if resp_headers.get("content-encoding", "").lower() == "gzip" and raw_body:
                raw_body = gzip.decompress(raw_body)

            return HttpResponse(status=status, body=raw_body, headers=resp_headers)

        return HttpResponse(status=508, body=b"too many redirects", headers={})


@dataclass(frozen=True)
class FetchSummary:
    downloaded: int
    skipped_existing: int
    failed: int
    valid_scale: int
    valid_no_scale: int
    invalid_telemetry: int
    last_page: int
    out_dir: Path
    copied_from_reuse: int = 0
    skipped_prefilter: int = 0
    rejected_postfilter: int = 0
    authenticated_user_id: str | None = None
    users_inspected: int = 0
    users_harvested: int = 0
    bags_harvested: int = 0
    dates_scanned: int = 0


def _parse_positive_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if val != val or val in (float("inf"), float("-inf")) or val <= 0.0:
        return None
    return val


def _has_real_bean_identity(payload: Mapping[str, Any]) -> bool:
    brand = str(payload.get("bean_brand") or "").strip().lower()
    bean_type = str(payload.get("bean_type") or "").strip().lower()
    return (brand not in _UNKNOWN_BEAN_LABELS) or (bean_type not in _UNKNOWN_BEAN_LABELS)


def _passes_rated_prior_metadata_prefilter(
    entry: Mapping[str, Any],
    *,
    min_enjoyment: int = 1,
    max_enjoyment: int | None = None,
) -> bool:
    """Cheap pre-download filter on `full=true` listing metadata so we never waste /download calls."""
    rating = _parse_positive_float(entry.get("espresso_enjoyment"))
    if rating is None or rating < float(min_enjoyment) or rating > 100.0:
        return False
    if max_enjoyment is not None and rating > float(max_enjoyment):
        return False
    user_id = str(entry.get("user_id") or entry.get("user_guid") or entry.get("user_name") or "").strip()
    if not user_id:
        return False
    if not _has_real_bean_identity(entry):
        return False
    if _parse_positive_float(entry.get("bean_weight")) is None:
        return False
    if _parse_positive_float(entry.get("drink_weight")) is None:
        return False
    profile_title = str(entry.get("profile_title") or "").strip()
    if profile_title and is_non_espresso_profile(profile_title):
        return False
    return True


def _passes_rated_prior_download_validation(
    payload: Mapping[str, Any],
    *,
    min_enjoyment: int = 1,
    max_enjoyment: int | None = None,
) -> bool:
    """Zero-trust validation on full downloaded shot JSON before saving into rated-prior folder."""
    if not _passes_rated_prior_metadata_prefilter(
        payload,
        min_enjoyment=min_enjoyment,
        max_enjoyment=max_enjoyment,
    ):
        return False
    try:
        ep = parse_visualizer_export_payload(payload, trust_weight=0.15, espresso_only=True)
    except ValueError:
        return False
    return bool(ep.has_scale_telemetry and ep.dose_observed and ep.dose_in_g is not None)


def seed_rated_shots_from_dir(
    *,
    source_dirs: Sequence[Path],
    out_dir: Path,
    min_enjoyment: int = 1,
    max_enjoyment: int | None = None,
) -> dict[str, int]:
    """Copy already-downloaded rated valid espresso shots locally with zero API calls."""
    if min_enjoyment < 1 or min_enjoyment > 100:
        raise ValueError("min_enjoyment must be in [1, 100]")
    if max_enjoyment is not None and (max_enjoyment < min_enjoyment or max_enjoyment > 100):
        raise ValueError("max_enjoyment must be in [min_enjoyment, 100]")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scanned = 0
    copied = 0
    skipped_existing = 0
    rejected = 0

    for src_root in source_dirs:
        root = Path(src_root)
        if not root.exists():
            continue
        files = sorted(root.rglob("*.json")) if root.is_dir() else [root]
        for file_path in files:
            if file_path.name == STATE_FILENAME:
                continue
            scanned += 1
            try:
                raw_bytes = file_path.read_bytes()
                payload = json.loads(raw_bytes.decode("utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                rejected += 1
                continue
            if not isinstance(payload, Mapping):
                rejected += 1
                continue
            shot_id = _sanitize_shot_id(payload.get("id") or payload.get("shot_id") or file_path.stem)
            if shot_id is None:
                rejected += 1
                continue
            dest = out_dir / f"{shot_id}.json"
            if dest.exists():
                skipped_existing += 1
                continue
            if not _passes_rated_prior_download_validation(
                payload,
                min_enjoyment=min_enjoyment,
                max_enjoyment=max_enjoyment,
            ):
                rejected += 1
                continue
            _atomic_write_bytes(dest, raw_bytes)
            copied += 1

    return {
        "scanned": scanned,
        "copied": copied,
        "skipped_existing": skipped_existing,
        "rejected": rejected,
    }


def _parse_entry_timestamp_s(entry: Mapping[str, Any]) -> int:
    clock = entry.get("clock")
    if isinstance(clock, (int, float)) and not isinstance(clock, bool) and clock > 0:
        return int(clock)
    st = entry.get("start_time")
    if isinstance(st, str) and st.strip():
        text = st.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            return max(0, int(datetime.fromisoformat(text).timestamp()))
        except ValueError:
            return 0
    return 0


def _extract_entry_bean_key(entry: Mapping[str, Any]) -> str:
    brand = str(entry.get("bean_brand") or "").strip().lower()
    bean_type = str(entry.get("bean_type") or "").strip().lower()
    return f"{brand}|{bean_type}"


def _scan_existing_user_counts(out_dir: Path) -> dict[str, int]:
    """Fast raw-bytes scan of existing shot JSONs in `out_dir` to count shots per user_id."""
    counts: dict[str, int] = {}
    if not out_dir.exists():
        return counts
    for file_path in out_dir.glob("*.json"):
        if file_path.name in {STATE_FILENAME, DIVERSE_STATE_FILENAME}:
            continue
        try:
            raw = file_path.read_bytes()
        except OSError:
            continue
        match = _USER_ID_BYTES_RE.search(raw)
        if match is not None:
            uid = match.group(1).decode("utf-8", errors="ignore").strip()
            if uid:
                counts[uid] = counts.get(uid, 0) + 1
    return counts


def _select_high_contrast_bags(
    entries: Sequence[Mapping[str, Any]],
    *,
    min_enjoyment: int = 1,
    max_enjoyment: int | None = None,
    min_shots_per_bag: int = 4,
    max_shots_per_bag: int = 20,
    max_bags_per_user: int = 3,
    max_gap_days: float = 21.0,
) -> list[list[Mapping[str, Any]]]:
    """Select up to `max_bags_per_user` intact multi-shot dial-in bags with real rating contrast."""
    by_bean: dict[str, list[tuple[int, str, float, Mapping[str, Any]]]] = {}
    seen_ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        shot_id = _sanitize_shot_id(entry.get("id"))
        if shot_id is None or shot_id in seen_ids:
            continue
        if not _passes_rated_prior_metadata_prefilter(
            entry,
            min_enjoyment=min_enjoyment,
            max_enjoyment=max_enjoyment,
        ):
            continue
        rating = _parse_positive_float(entry.get("espresso_enjoyment"))
        if rating is None:
            continue
        seen_ids.add(shot_id)
        ts = _parse_entry_timestamp_s(entry)
        bkey = _extract_entry_bean_key(entry)
        by_bean.setdefault(bkey, []).append((ts, shot_id, rating, entry))

    max_gap_s = max_gap_days * 86_400.0
    scored_bags: list[tuple[tuple[int, int, float], list[Mapping[str, Any]]]] = []

    for bkey in sorted(by_bean.keys()):
        items = sorted(by_bean[bkey], key=lambda row: (row[0], row[1]))
        # Split into contiguous <= 21-day bag sessions so shots inside a bag can form valid JND pairs.
        sessions: list[list[tuple[int, str, float, Mapping[str, Any]]]] = []
        for row in items:
            if not sessions:
                sessions.append([row])
                continue
            prev_ts = sessions[-1][-1][0]
            if prev_ts > 0 and row[0] > 0 and (row[0] - prev_ts) > max_gap_s:
                sessions.append([row])
            else:
                sessions[-1].append(row)

        for sess in sessions:
            if len(sess) < min_shots_per_bag:
                continue
            # Keep an intact contiguous window of up to max_shots_per_bag (most recent window of the bag).
            chosen = sess[-max_shots_per_bag:]
            ratings = [r[2] for r in chosen]
            spread = max(ratings) - min(ratings)
            if spread <= 1e-6:
                continue  # Skip flat zero-variance bags (produce 0 decisive pairs).
            distinct_ratings = len({round(v, 3) for v in ratings})
            score = (distinct_ratings, len(chosen), float(spread))
            scored_bags.append((score, [r[3] for r in chosen]))

    scored_bags.sort(key=lambda item: item[0], reverse=True)
    return [bag for _score, bag in scored_bags[:max_bags_per_user]]


def _load_diverse_state(state_path: Path) -> dict[str, Any]:
    default_state: dict[str, Any] = {
        "next_discovery_page": None,
        "visited_discovery_pages": [],
        "candidate_users": [],
        "inspected_users": [],
        "failed_ids": [],
    }
    if not state_path.exists():
        return default_state
    try:
        parsed = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            raw_page = parsed.get("next_discovery_page")
            next_page = max(1, int(raw_page)) if isinstance(raw_page, int) and raw_page >= 1 else None
            visited = [
                int(v)
                for v in parsed.get("visited_discovery_pages", [])
                if isinstance(v, int) and v >= 1
            ]
            return {
                "next_discovery_page": next_page,
                "visited_discovery_pages": visited,
                "candidate_users": [str(v) for v in parsed.get("candidate_users", []) if isinstance(v, str)],
                "inspected_users": [str(v) for v in parsed.get("inspected_users", []) if isinstance(v, str)],
                "failed_ids": [str(v) for v in parsed.get("failed_ids", []) if isinstance(v, str)],
            }
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return default_state


def fetch_visualizer_diverse_users(
    *,
    out_dir: Path,
    limit: int = 500,
    min_enjoyment: int = 1,
    max_enjoyment: int | None = None,
    min_shots_per_bag: int = 2,
    max_shots_per_bag: int = 20,
    max_bags_per_user: int = 5,
    min_existing_user_shots: int = 25,
    discovery_start_page: int = 300,
    discovery_page_stride: int = 25,
    delay_s: float = 3.1,
    full_listing_interval_s: float = _MIN_DIVERSE_FULL_LISTING_INTERVAL_S,
    timeout_s: float = 20.0,
    max_retries: int = 4,
    max_consecutive_rate_limits: int = 2,
    base_url: str = DEFAULT_BASE_URL,
    reset_state: bool = False,
    reset_discovery_cursor: bool = False,
    retry_failed: bool = False,
    reuse_dirs: Sequence[Path] = (),
    require_auth: bool = False,
    env: Mapping[str, str] | None = None,
    fetcher: HttpFetcher | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_every: int = 0,
) -> FetchSummary:
    """2-stage diverse-user rated shot harvester using Visualizer's documented API:

    Stage 1: Discover new rating users via strided 100-shot `page=` slices (`full=true&min_enjoyment=1`)
             starting past already-pulled recent pages (default page 300, stride 25) to reach 2021-2024 cohorts.
    Stage 2: Query `user_id=<uid>&full=true&min_enjoyment=1` (1 request/user) to pick only intact
             high-contrast bags (>= min_shots_per_bag with non-zero rating spread, ranking longer bags first)
             before spending any `/download` API calls.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if not (1 <= min_enjoyment <= 100):
        raise ValueError("min_enjoyment must be in [1, 100]")
    if max_enjoyment is not None and not (min_enjoyment <= max_enjoyment <= 100):
        raise ValueError("max_enjoyment must be in [min_enjoyment, 100]")
    if min_shots_per_bag < 2:
        raise ValueError("min_shots_per_bag must be >= 2")
    if max_shots_per_bag < min_shots_per_bag:
        raise ValueError("max_shots_per_bag must be >= min_shots_per_bag")
    if max_bags_per_user < 1:
        raise ValueError("max_bags_per_user must be >= 1")
    if discovery_start_page < 1:
        raise ValueError("discovery_start_page must be >= 1")
    if discovery_page_stride < 1:
        raise ValueError("discovery_page_stride must be >= 1")

    effective_delay_s = max(_MIN_DELAY_S, float(delay_s))
    effective_full_interval_s = max(0.0, float(full_listing_interval_s))
    reuse_paths = [Path(p) for p in reuse_dirs if Path(p).exists()]

    owned_client: _KeepAliveHttpFetcher | None = None
    if fetcher is None:
        owned_client = _KeepAliveHttpFetcher()
        active_fetcher: HttpFetcher = owned_client
    else:
        active_fetcher = fetcher

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / DIVERSE_STATE_FILENAME
    state = (
        {
            "next_discovery_page": None,
            "visited_discovery_pages": [],
            "candidate_users": [],
            "inspected_users": [],
            "failed_ids": [],
        }
        if reset_state
        else _load_diverse_state(state_path)
    )
    visited_discovery_pages: set[int] = set(state["visited_discovery_pages"])
    discovery_page: int = (
        discovery_start_page
        if (reset_discovery_cursor or state["next_discovery_page"] is None)
        else max(discovery_start_page, int(state["next_discovery_page"]))
    )
    candidate_users: list[str] = list(state["candidate_users"])
    inspected_users: set[str] = set(state["inspected_users"])
    failed_ids: set[str] = set() if retry_failed else set(state["failed_ids"])

    existing_user_counts = _scan_existing_user_counts(out_dir)
    saturated_users = {uid for uid, cnt in existing_user_counts.items() if cnt >= min_existing_user_shots}

    headers = _build_headers(os.environ if env is None else env)
    if require_auth and "Authorization" not in headers:
        raise RuntimeError(
            "Authentication required (--require-auth), but neither VISUALIZER_BEARER_TOKEN "
            "nor VISUALIZER_EMAIL + VISUALIZER_PASSWORD are set in the environment."
        )
    base = base_url.rstrip("/")

    downloaded = 0
    copied_from_reuse = 0
    skipped_existing = 0
    skipped_prefilter = 0
    rejected_postfilter = 0
    failed = 0
    valid_scale = 0
    users_inspected = 0
    users_harvested = 0
    bags_harvested = 0
    pages_scanned = 0
    consecutive_429 = 0
    rate_limited_stop = False
    discovery_exhausted = False
    authenticated_user_id: str | None = None
    auth_checked = False
    last_full_listing_at: float | None = None
    started_at = time.monotonic()

    def _persist() -> None:
        _save_state(
            state_path,
            {
                "next_discovery_page": discovery_page,
                "visited_discovery_pages": sorted(visited_discovery_pages),
                "candidate_users": candidate_users,
                "inspected_users": sorted(inspected_users),
                "failed_ids": sorted(failed_ids),
            },
        )

    def _full_get(params: Mapping[str, str]) -> tuple[dict[str, Any] | None, int]:
        nonlocal last_full_listing_at, auth_checked, authenticated_user_id
        if last_full_listing_at is not None and effective_full_interval_s > 0.0:
            elapsed_since = time.monotonic() - last_full_listing_at
            if elapsed_since < effective_full_interval_s:
                sleep_fn(effective_full_interval_s - elapsed_since)
        url = f"{base}/api/shots?{urllib.parse.urlencode(params)}"
        last_full_listing_at = time.monotonic()
        payload, status = _fetch_json_with_retries(
            url,
            headers=headers,
            fetcher=active_fetcher,
            sleep_fn=sleep_fn,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
        if payload is not None and not auth_checked:
            auth_checked = True
            raw_uid = payload.get("user_id")
            if isinstance(raw_uid, str) and raw_uid.strip():
                authenticated_user_id = raw_uid.strip()
            if require_auth and authenticated_user_id is None:
                raise RuntimeError(
                    "Visualizer API did not authenticate the provided credentials (response user_id was null). "
                    "Check VISUALIZER_EMAIL/VISUALIZER_PASSWORD or VISUALIZER_BEARER_TOKEN."
                )
            if progress_every > 0:
                if authenticated_user_id is not None:
                    print(
                        f"Visualizer auth confirmed (user={authenticated_user_id[:8]}...; "
                        f"skipping {len(saturated_users)} already-saturated users >= {min_existing_user_shots} shots).",
                        flush=True,
                    )
                else:
                    print(
                        f"Visualizer auth: anonymous (30-day window; skipping {len(saturated_users)} saturated users).",
                        flush=True,
                    )
        return payload, status

    try:
        while downloaded < limit and not rate_limited_stop:
            # Filter queue against inspected and already-saturated users.
            candidate_users = [
                u for u in candidate_users if u not in inspected_users and u not in saturated_users
            ]

            # Stage 1: Discover new users via strided 100-shot pages when queue is empty.
            if not candidate_users:
                if discovery_exhausted:
                    break
                while discovery_page in visited_discovery_pages:
                    discovery_page += discovery_page_stride
                cur_page = discovery_page
                params: dict[str, str] = {
                    "community": "true",
                    "full": "true",
                    "min_enjoyment": str(min_enjoyment),
                    "items": "100",
                    "page": str(cur_page),
                }
                if max_enjoyment is not None and max_enjoyment < 100:
                    params["max_enjoyment"] = str(max_enjoyment)

                listing, status = _full_get(params)
                if listing is None:
                    if status == 429:
                        consecutive_429 += 1
                        _persist()
                        if consecutive_429 >= max_consecutive_rate_limits:
                            print(
                                f"Rate limit active during user discovery on page {cur_page}; progress saved cleanly.",
                                flush=True,
                            )
                            rate_limited_stop = True
                            break
                        continue
                    discovery_exhausted = True
                    _persist()
                    break

                consecutive_429 = 0
                items = listing.get("data")
                if not isinstance(items, list) or not items:
                    discovery_exhausted = True
                    _persist()
                    break

                pages_scanned += 1
                visited_discovery_pages.add(cur_page)
                discovery_page = cur_page + discovery_page_stride

                new_users = 0
                queued_set = set(candidate_users)
                sample_date = ""
                for entry in items:
                    if not isinstance(entry, Mapping):
                        continue
                    if not sample_date and isinstance(entry.get("start_time"), str):
                        sample_date = str(entry["start_time"])[:10]
                    uid = str(entry.get("user_id") or "").strip()
                    if not uid or uid in inspected_users or uid in saturated_users or uid in queued_set:
                        continue
                    candidate_users.append(uid)
                    queued_set.add(uid)
                    new_users += 1
                _persist()
                if progress_every > 0:
                    print(
                        f"[discover] page={cur_page} ({sample_date or 'n/a'}, {len(items)} shots) -> +{new_users} new users "
                        f"(queue={len(candidate_users)}, inspected={users_inspected}, harvested_users={users_harvested})",
                        flush=True,
                    )
                continue

            # Stage 2: Inspect one candidate user's rated shots (1 API call) & harvest intact contrasting bags!
            uid = candidate_users[0]
            user_params: dict[str, str] = {
                "community": "true",
                "full": "true",
                "min_enjoyment": str(min_enjoyment),
                "user_id": uid,
                "items": "100",
                "page": "1",
            }
            if max_enjoyment is not None and max_enjoyment < 100:
                user_params["max_enjoyment"] = str(max_enjoyment)

            user_listing, u_status = _full_get(user_params)
            if user_listing is None:
                if u_status == 429:
                    consecutive_429 += 1
                    _persist()
                    if consecutive_429 >= max_consecutive_rate_limits:
                        print(
                            f"Rate limit active while inspecting user {uid[:8]}...; progress saved cleanly.",
                            flush=True,
                        )
                        rate_limited_stop = True
                        break
                    continue
                candidate_users.pop(0)
                inspected_users.add(uid)
                users_inspected += 1
                _persist()
                continue

            consecutive_429 = 0
            raw_entries = user_listing.get("data")
            entries_list = raw_entries if isinstance(raw_entries, list) else []
            selected_bags = _select_high_contrast_bags(
                entries_list,
                min_enjoyment=min_enjoyment,
                max_enjoyment=max_enjoyment,
                min_shots_per_bag=min_shots_per_bag,
                max_shots_per_bag=max_shots_per_bag,
                max_bags_per_user=max_bags_per_user,
            )

            selected_shots = [entry for bag in selected_bags for entry in bag]
            skipped_prefilter += max(0, len(entries_list) - len(selected_shots))

            if not selected_shots:
                candidate_users.pop(0)
                inspected_users.add(uid)
                users_inspected += 1
                _persist()
                continue

            user_completed = True
            user_got_any = False
            user_consec_rejected = 0
            for entry in selected_shots:
                if downloaded >= limit:
                    user_completed = False
                    break
                if user_consec_rejected >= 2 and not user_got_any:
                    # User likely enters drink_weight manually without Bluetooth scale telemetry; skip remaining bags.
                    break
                shot_id = _sanitize_shot_id(entry.get("id"))
                if shot_id is None:
                    failed += 1
                    continue
                dest = out_dir / f"{shot_id}.json"
                if dest.exists():
                    skipped_existing += 1
                    continue
                if shot_id in failed_ids:
                    continue

                # Check local reuse directories before hitting /download.
                reused_bytes: bytes | None = None
                for reuse_dir in reuse_paths:
                    candidate_file = reuse_dir / f"{shot_id}.json"
                    if candidate_file.is_file():
                        try:
                            reused_bytes = candidate_file.read_bytes()
                            break
                        except OSError:
                            continue

                if reused_bytes is not None:
                    try:
                        payload = json.loads(reused_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        payload = None
                    if isinstance(payload, dict):
                        if not _passes_rated_prior_download_validation(
                            payload,
                            min_enjoyment=min_enjoyment,
                            max_enjoyment=max_enjoyment,
                        ):
                            rejected_postfilter += 1
                            failed_ids.add(shot_id)
                            _persist()
                            continue
                        _atomic_write_bytes(dest, reused_bytes)
                        copied_from_reuse += 1
                        valid_scale += 1
                        user_got_any = True
                        continue

                sleep_fn(effective_delay_s)
                dl_url = f"{base}/api/shots/{urllib.parse.quote(shot_id, safe='')}/download"
                payload, dl_status = _fetch_json_with_retries(
                    dl_url,
                    headers=headers,
                    fetcher=active_fetcher,
                    sleep_fn=sleep_fn,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                )
                if payload is None:
                    if dl_status == 429:
                        consecutive_429 += 1
                        _persist()
                        if consecutive_429 >= max_consecutive_rate_limits:
                            print(
                                f"Visualizer rate limit still active (HTTP 429 x{consecutive_429}); "
                                f"stopping cleanly mid-user {uid[:8]}... Re-run to resume.",
                                flush=True,
                            )
                            user_completed = False
                            rate_limited_stop = True
                            break
                        continue
                    failed += 1
                    failed_ids.add(shot_id)
                    _persist()
                    continue

                consecutive_429 = 0
                if "id" not in payload and "shot_id" not in payload:
                    payload["id"] = shot_id
                if not _passes_rated_prior_download_validation(
                    payload,
                    min_enjoyment=min_enjoyment,
                    max_enjoyment=max_enjoyment,
                ):
                    rejected_postfilter += 1
                    user_consec_rejected += 1
                    failed_ids.add(shot_id)
                    _persist()
                    continue

                user_consec_rejected = 0
                _atomic_write_bytes(dest, json.dumps(payload).encode("utf-8"))
                downloaded += 1
                valid_scale += 1
                user_got_any = True
                _persist()

                if progress_every > 0 and downloaded % progress_every == 0:
                    elapsed = max(time.monotonic() - started_at, 1e-3)
                    rate = downloaded / elapsed
                    eta_s = (limit - downloaded) / max(rate, 1e-3)
                    print(
                        f"[{downloaded}/{limit}] diverse_users={users_harvested + int(user_got_any)} "
                        f"inspected={users_inspected} bags={bags_harvested + len(selected_bags)} "
                        f"({rate:.2f} shots/s, ETA {eta_s/60:.1f}m) reused={copied_from_reuse} "
                        f"rejected={rejected_postfilter} failed={failed}",
                        flush=True,
                    )

            if user_completed:
                candidate_users.pop(0)
                inspected_users.add(uid)
                users_inspected += 1
                if user_got_any:
                    users_harvested += 1
                    bags_harvested += len(selected_bags)
                _persist()
            else:
                break
    finally:
        if owned_client is not None:
            owned_client.close()

    return FetchSummary(
        downloaded=downloaded,
        skipped_existing=skipped_existing,
        failed=failed,
        valid_scale=valid_scale,
        valid_no_scale=0,
        invalid_telemetry=0,
        last_page=discovery_page,
        out_dir=out_dir,
        copied_from_reuse=copied_from_reuse,
        skipped_prefilter=skipped_prefilter,
        rejected_postfilter=rejected_postfilter,
        authenticated_user_id=authenticated_user_id,
        users_inspected=users_inspected,
        users_harvested=users_harvested,
        bags_harvested=bags_harvested,
        dates_scanned=pages_scanned,
    )


def _default_http_fetch(url: str, headers: Mapping[str, str], timeout_s: float) -> HttpResponse:
    req = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return HttpResponse(
                status=int(getattr(resp, "status", 200)),
                body=resp.read(),
                headers={k.lower(): v for k, v in resp.headers.items()},
            )
    except urllib.error.HTTPError as exc:
        body = exc.read() if exc.fp is not None else b""
        hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return HttpResponse(status=int(exc.code), body=body, headers=hdrs)


def _build_headers(env: Mapping[str, str]) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    }
    token = env.get("VISUALIZER_BEARER_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
        return headers

    email = env.get("VISUALIZER_EMAIL", "").strip()
    password = env.get("VISUALIZER_PASSWORD", "").strip()
    if email and password:
        encoded = base64.b64encode(f"{email}:{password}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {encoded}"
    return headers


def _sanitize_shot_id(raw_id: Any) -> str | None:
    if not isinstance(raw_id, str):
        return None
    cleaned = raw_id.strip()
    if not _SAFE_SHOT_ID_RE.match(cleaned):
        return None
    return cleaned


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(data)
    os.replace(tmp_path, path)


def _load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {"next_page": 1, "failed_ids": []}
    try:
        parsed = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            return {
                "next_page": max(1, int(parsed.get("next_page", 1))),
                "failed_ids": [str(v) for v in parsed.get("failed_ids", []) if isinstance(v, str)],
            }
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    return {"next_page": 1, "failed_ids": []}


def _save_state(state_path: Path, state: Mapping[str, Any]) -> None:
    _atomic_write_bytes(state_path, json.dumps(state, indent=2).encode("utf-8"))


def _fetch_json_with_retries(
    url: str,
    *,
    headers: Mapping[str, str],
    fetcher: HttpFetcher,
    sleep_fn: Callable[[float], None],
    timeout_s: float,
    max_retries: int,
    base_backoff_s: float = 2.0,
) -> tuple[dict[str, Any] | None, int]:
    """Return (parsed_json_or_none, last_http_status)."""
    last_status = 0
    for attempt in range(max_retries + 1):
        try:
            resp = fetcher(url, headers, timeout_s)
        except (urllib.error.URLError, TimeoutError, OSError):
            last_status = 0
            if attempt >= max_retries:
                return None, last_status
            sleep_fn(base_backoff_s * (2**attempt))
            continue

        last_status = resp.status
        if resp.status == 200:
            try:
                parsed = json.loads(resp.body.decode("utf-8"))
                return (parsed if isinstance(parsed, dict) else None), last_status
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None, last_status

        if resp.status in {429, 502, 503, 504} and attempt < max_retries:
            retry_after_raw = resp.headers.get("retry-after", "").strip()
            wait_s = base_backoff_s * (2**attempt)
            if retry_after_raw:
                try:
                    wait_s = max(wait_s, float(retry_after_raw))
                except ValueError:
                    pass
            wait_s = min(wait_s, 120.0)
            print(
                f"  [retry] HTTP {resp.status} (attempt {attempt + 1}/{max_retries}), sleeping {wait_s:.1f}s...",
                flush=True,
            )
            sleep_fn(wait_s)
            continue

        # Non-retryable HTTP error (401/403/404/etc.) or retries exhausted.
        return None, last_status
    return None, last_status


def fetch_visualizer_shots(
    *,
    out_dir: Path,
    limit: int = 50,
    per_page: int = 100,
    start_page: int | None = None,
    community: bool = True,
    delay_s: float = 1.0,
    timeout_s: float = 20.0,
    max_retries: int = 4,
    max_consecutive_rate_limits: int = 2,
    base_url: str = DEFAULT_BASE_URL,
    reset_state: bool = False,
    reset_discovery_cursor: bool = False,
    retry_failed: bool = False,
    min_enjoyment: int | None = None,
    max_enjoyment: int | None = None,
    full_listing: bool = False,
    rated_prior_only: bool = False,
    reuse_dirs: Sequence[Path] = (),
    require_auth: bool = False,
    env: Mapping[str, str] | None = None,
    fetcher: HttpFetcher | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_every: int = 0,
) -> FetchSummary:
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if not (1 <= per_page <= 100):
        raise ValueError("per_page must be in [1, 100]")
    if rated_prior_only:
        min_enjoyment = 1 if min_enjoyment is None else max(1, int(min_enjoyment))
        full_listing = True
    if min_enjoyment is not None and not (0 <= min_enjoyment <= 100):
        raise ValueError("min_enjoyment must be in [0, 100]")
    if max_enjoyment is not None:
        if not (1 <= max_enjoyment <= 100):
            raise ValueError("max_enjoyment must be in [1, 100]")
        if min_enjoyment is not None and max_enjoyment < min_enjoyment:
            raise ValueError("max_enjoyment must be >= min_enjoyment")

    effective_delay_s = max(_MIN_DELAY_S, float(delay_s))
    reuse_paths = [Path(p) for p in reuse_dirs if Path(p).exists()]

    owned_client: _KeepAliveHttpFetcher | None = None
    if fetcher is None:
        owned_client = _KeepAliveHttpFetcher()
        active_fetcher: HttpFetcher = owned_client
    else:
        active_fetcher = fetcher

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / STATE_FILENAME
    state = {"next_page": 1, "failed_ids": []} if reset_state else _load_state(state_path)
    failed_ids: set[str] = set() if retry_failed else set(state.get("failed_ids", []))

    page = max(1, start_page if start_page is not None else int(state.get("next_page", 1)))
    headers = _build_headers(os.environ if env is None else env)
    if require_auth and "Authorization" not in headers:
        raise RuntimeError(
            "Authentication required (--require-auth), but neither VISUALIZER_BEARER_TOKEN "
            "nor VISUALIZER_EMAIL + VISUALIZER_PASSWORD are set in the environment."
        )
    base = base_url.rstrip("/")

    downloaded = 0
    copied_from_reuse = 0
    skipped_existing = 0
    skipped_prefilter = 0
    rejected_postfilter = 0
    failed = 0
    valid_scale = 0
    valid_no_scale = 0
    invalid_telemetry = 0
    consecutive_429 = 0
    rate_limited_stop = False
    authenticated_user_id: str | None = None
    auth_checked = False
    last_listing_at: float | None = None
    started_at = time.monotonic()

    try:
        while downloaded < limit and not rate_limited_stop:
            if full_listing and last_listing_at is not None:
                # Respect Visualizer's 10 req/min rate limit on full=true listings.
                since_last = time.monotonic() - last_listing_at
                if since_last < _MIN_FULL_LISTING_INTERVAL_S:
                    sleep_fn(_MIN_FULL_LISTING_INTERVAL_S - since_last)

            params: dict[str, str] = {"page": str(page), "items": str(per_page)}
            if community:
                params["community"] = "true"
            if full_listing:
                params["full"] = "true"
            if min_enjoyment is not None and min_enjoyment > 0:
                params["min_enjoyment"] = str(min_enjoyment)
            if max_enjoyment is not None and max_enjoyment < 100:
                params["max_enjoyment"] = str(max_enjoyment)

            list_url = f"{base}/api/shots?{urllib.parse.urlencode(params)}"
            last_listing_at = time.monotonic()
            listing, list_status = _fetch_json_with_retries(
                list_url,
                headers=headers,
                fetcher=active_fetcher,
                sleep_fn=sleep_fn,
                timeout_s=timeout_s,
                max_retries=max_retries,
            )
            if listing is None:
                if list_status == 429:
                    print(
                        f"Rate limit active on listing page {page}; progress saved cleanly. Wait and re-run to resume.",
                        flush=True,
                    )
                break

            if not auth_checked:
                auth_checked = True
                raw_uid = listing.get("user_id")
                if isinstance(raw_uid, str) and raw_uid.strip():
                    authenticated_user_id = raw_uid.strip()
                if require_auth and authenticated_user_id is None:
                    raise RuntimeError(
                        "Visualizer API did not authenticate the provided credentials (response user_id was null). "
                        "Check VISUALIZER_EMAIL/VISUALIZER_PASSWORD or VISUALIZER_BEARER_TOKEN."
                    )
                if progress_every > 0:
                    if authenticated_user_id is not None:
                        print(
                            f"Visualizer auth confirmed (user={authenticated_user_id[:8]}...; Premium accounts unlock full history).",
                            flush=True,
                        )
                    else:
                        print(
                            "Visualizer auth: anonymous (community search limited to recent ~30 days).",
                            flush=True,
                        )

            items = listing.get("data")
            if not isinstance(items, list) or not items:
                break

            page_completed = True
            for entry in items:
                if downloaded >= limit:
                    page_completed = False
                    break
                if not isinstance(entry, Mapping):
                    continue
                shot_id = _sanitize_shot_id(entry.get("id"))
                if shot_id is None:
                    failed += 1
                    continue

                dest = out_dir / f"{shot_id}.json"
                if dest.exists():
                    skipped_existing += 1
                    continue
                if shot_id in failed_ids:
                    continue

                if rated_prior_only and not _passes_rated_prior_metadata_prefilter(
                    entry,
                    min_enjoyment=min_enjoyment or 1,
                    max_enjoyment=max_enjoyment,
                ):
                    skipped_prefilter += 1
                    continue

                # Check local reuse directories before spending an API /download request.
                reused_bytes: bytes | None = None
                for reuse_dir in reuse_paths:
                    candidate = reuse_dir / f"{shot_id}.json"
                    if candidate.is_file():
                        try:
                            reused_bytes = candidate.read_bytes()
                            break
                        except OSError:
                            continue

                if reused_bytes is not None:
                    try:
                        payload = json.loads(reused_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        payload = None
                    if isinstance(payload, dict):
                        if rated_prior_only and not _passes_rated_prior_download_validation(
                            payload,
                            min_enjoyment=min_enjoyment or 1,
                            max_enjoyment=max_enjoyment,
                        ):
                            rejected_postfilter += 1
                            failed_ids.add(shot_id)
                            _save_state(state_path, {"next_page": page, "failed_ids": sorted(failed_ids)})
                            continue
                        _atomic_write_bytes(dest, reused_bytes)
                        copied_from_reuse += 1
                        if rated_prior_only:
                            valid_scale += 1
                        else:
                            try:
                                ep = parse_visualizer_export_payload(payload, trust_weight=0.25)
                                if ep.has_scale_telemetry:
                                    valid_scale += 1
                                else:
                                    valid_no_scale += 1
                            except ValueError:
                                invalid_telemetry += 1
                        continue

                sleep_fn(effective_delay_s)
                dl_url = f"{base}/api/shots/{urllib.parse.quote(shot_id, safe='')}/download"
                payload, dl_status = _fetch_json_with_retries(
                    dl_url,
                    headers=headers,
                    fetcher=active_fetcher,
                    sleep_fn=sleep_fn,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                )
                if payload is None:
                    if dl_status == 429:
                        consecutive_429 += 1
                        _save_state(state_path, {"next_page": page, "failed_ids": sorted(failed_ids)})
                        if consecutive_429 >= max_consecutive_rate_limits:
                            print(
                                f"Visualizer rate limit still active (HTTP 429 x{consecutive_429}); "
                                f"stopping cleanly at page {page}. Wait and re-run to resume.",
                                flush=True,
                            )
                            page_completed = False
                            rate_limited_stop = True
                            break
                        continue
                    failed += 1
                    failed_ids.add(shot_id)
                    _save_state(state_path, {"next_page": page, "failed_ids": sorted(failed_ids)})
                    continue

                consecutive_429 = 0

                # Preserve the shot ID inside the saved JSON if the download endpoint omits it.
                if "id" not in payload and "shot_id" not in payload:
                    payload["id"] = shot_id

                if rated_prior_only:
                    if not _passes_rated_prior_download_validation(
                        payload,
                        min_enjoyment=min_enjoyment or 1,
                        max_enjoyment=max_enjoyment,
                    ):
                        rejected_postfilter += 1
                        failed_ids.add(shot_id)
                        _save_state(state_path, {"next_page": page, "failed_ids": sorted(failed_ids)})
                        continue
                    _atomic_write_bytes(dest, json.dumps(payload).encode("utf-8"))
                    downloaded += 1
                    valid_scale += 1
                else:
                    _atomic_write_bytes(dest, json.dumps(payload).encode("utf-8"))
                    downloaded += 1
                    try:
                        ep = parse_visualizer_export_payload(payload, trust_weight=0.25)
                        if ep.has_scale_telemetry:
                            valid_scale += 1
                        else:
                            valid_no_scale += 1
                    except ValueError:
                        invalid_telemetry += 1

                _save_state(state_path, {"next_page": page, "failed_ids": sorted(failed_ids)})
                if progress_every > 0 and downloaded % progress_every == 0:
                    elapsed = max(time.monotonic() - started_at, 1e-3)
                    rate = downloaded / elapsed
                    eta_s = (limit - downloaded) / max(rate, 1e-3)
                    print(
                        f"[{downloaded}/{limit}] page={page} ({rate:.2f} shots/s, ETA {eta_s/60:.1f}m) "
                        f"scale={valid_scale} no_scale={valid_no_scale} reused={copied_from_reuse} "
                        f"prefiltered={skipped_prefilter} rejected={rejected_postfilter} "
                        f"invalid={invalid_telemetry} skipped={skipped_existing} failed={failed}",
                        flush=True,
                    )

            paging = listing.get("paging") if isinstance(listing.get("paging"), Mapping) else {}
            raw_total_pages = paging.get("pages")
            total_pages: int | None = int(raw_total_pages) if isinstance(raw_total_pages, int) else None
            if page_completed:
                page += 1
                _save_state(state_path, {"next_page": page, "failed_ids": sorted(failed_ids)})
                if total_pages is not None and page > total_pages:
                    break
                if total_pages is None and len(items) < per_page:
                    break
                sleep_fn(effective_delay_s)
            else:
                break
    finally:
        if owned_client is not None:
            owned_client.close()

    return FetchSummary(
        downloaded=downloaded,
        skipped_existing=skipped_existing,
        failed=failed,
        valid_scale=valid_scale,
        valid_no_scale=valid_no_scale,
        invalid_telemetry=invalid_telemetry,
        last_page=page,
        out_dir=out_dir,
        copied_from_reuse=copied_from_reuse,
        skipped_prefilter=skipped_prefilter,
        rejected_postfilter=rejected_postfilter,
        authenticated_user_id=authenticated_user_id,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Resumable downloader for public shots via Visualizer.coffee's documented REST API."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Gitignored output directory for downloaded shot JSONs (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum number of NEW shots to download in this run (default: 50).",
    )
    parser.add_argument(
        "--per-page",
        type=int,
        default=100,
        help="Shots listed per API page (1..100, default: 100).",
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=None,
        help="Override starting page (otherwise resumes from .fetch_state).",
    )
    parser.add_argument(
        "--my-shots",
        action="store_true",
        help="Fetch your own authenticated shots instead of community=true (requires env auth).",
    )
    parser.add_argument(
        "--delay-s",
        type=float,
        default=1.0,
        help="Polite delay in seconds between requests (min 0.20, default: 1.0).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Retries on HTTP 429 / 5xx with Retry-After backoff (default: 4).",
    )
    parser.add_argument(
        "--reset-state",
        action="store_true",
        help="Reset .fetch_state cursor back to page 1 (existing shot files are still skipped).",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry previously failed shot IDs stored in .fetch_state.",
    )
    parser.add_argument(
        "--min-enjoyment",
        type=int,
        default=None,
        help="Server-side Visualizer filter: minimum espresso_enjoyment (e.g. 1 for rated shots only).",
    )
    parser.add_argument(
        "--max-enjoyment",
        type=int,
        default=None,
        help="Server-side Visualizer filter: maximum espresso_enjoyment (1..100).",
    )
    parser.add_argument(
        "--rated-prior-only",
        action="store_true",
        help=(
            "Filter strictly for ETP1 prior training: sets min_enjoyment>=1, full=true pre-filtering "
            "(rated + user + bean + dose + drink_weight + espresso-only), and validates scale telemetry before saving."
        ),
    )
    parser.add_argument(
        "--reuse-dir",
        type=Path,
        action="append",
        default=[],
        help="Local directory of already-downloaded Visualizer JSONs to reuse before making /download calls.",
    )
    parser.add_argument(
        "--seed-only",
        action="store_true",
        help="Offline mode: copy rated valid shots from --reuse-dir into --out-dir without calling Visualizer API.",
    )
    parser.add_argument(
        "--require-auth",
        action="store_true",
        help=(
            "Fail loudly if Visualizer API credentials (VISUALIZER_EMAIL+VISUALIZER_PASSWORD or "
            "VISUALIZER_BEARER_TOKEN) are missing or rejected, preventing silent 30-day unauthenticated fallback."
        ),
    )
    parser.add_argument(
        "--diverse-users",
        action="store_true",
        help=(
            "2-stage targeted harvest: discover new users via strided 100-shot historical pages, "
            "query user_id=<uid> (1 call/user), and download intact contrasting multi-shot bags."
        ),
    )
    parser.add_argument("--min-shots-per-bag", type=int, default=2, help="Minimum rated shots in a bag session (default: 2).")
    parser.add_argument("--max-shots-per-bag", type=int, default=20, help="Maximum intact shots kept per chosen bag (default: 20).")
    parser.add_argument("--max-bags-per-user", type=int, default=5, help="Maximum high-contrast bags harvested per user (default: 5).")
    parser.add_argument(
        "--min-existing-user-shots",
        type=int,
        default=25,
        help="Skip users who already have >= N shots in --out-dir (default: 25).",
    )
    parser.add_argument(
        "--discovery-start-page",
        type=int,
        default=300,
        help="Starting community page for strided user discovery (default: 300, past already-pulled recent pages).",
    )
    parser.add_argument(
        "--discovery-page-stride",
        type=int,
        default=25,
        help="Page stride between 100-shot discovery slices (default: 25).",
    )
    parser.add_argument(
        "--reset-discovery-cursor",
        action="store_true",
        help="Reset discovery page cursor to --discovery-start-page while keeping inspected_users & visited pages.",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir
    if (args.rated_prior_only or args.diverse_users) and out_dir == DEFAULT_OUT_DIR:
        out_dir = DEFAULT_RATED_OUT_DIR

    if args.seed_only:
        seed_dirs = args.reuse_dir or [DEFAULT_OUT_DIR]
        stats = seed_rated_shots_from_dir(
            source_dirs=seed_dirs,
            out_dir=out_dir,
            min_enjoyment=1 if args.min_enjoyment is None else max(1, args.min_enjoyment),
            max_enjoyment=args.max_enjoyment,
        )
        print(
            f"Seeded {stats['copied']} rated valid shots into {out_dir} "
            f"(scanned={stats['scanned']}, skipped_existing={stats['skipped_existing']}, rejected={stats['rejected']})"
        )
        return 0

    if args.diverse_users:
        summary = fetch_visualizer_diverse_users(
            out_dir=out_dir,
            limit=args.limit,
            min_enjoyment=1 if args.min_enjoyment is None else max(1, args.min_enjoyment),
            max_enjoyment=args.max_enjoyment,
            min_shots_per_bag=args.min_shots_per_bag,
            max_shots_per_bag=args.max_shots_per_bag,
            max_bags_per_user=args.max_bags_per_user,
            min_existing_user_shots=args.min_existing_user_shots,
            discovery_start_page=args.discovery_start_page,
            discovery_page_stride=args.discovery_page_stride,
            delay_s=args.delay_s,
            max_retries=args.max_retries,
            reset_state=args.reset_state,
            reset_discovery_cursor=args.reset_discovery_cursor,
            retry_failed=args.retry_failed,
            reuse_dirs=args.reuse_dir,
            require_auth=args.require_auth,
            progress_every=10,
        )
        auth_label = f"auth_user={summary.authenticated_user_id[:8]}..." if summary.authenticated_user_id else "auth=anonymous"
        print(
            f"Diverse-user harvest: downloaded {summary.downloaded} new shots to {summary.out_dir} "
            f"({auth_label}, users_harvested={summary.users_harvested}, users_inspected={summary.users_inspected}, "
            f"bags_harvested={summary.bags_harvested}, discovery_pages_scanned={summary.dates_scanned}, "
            f"next_discovery_page={summary.last_page}, copied_from_reuse={summary.copied_from_reuse}, "
            f"skipped_existing={summary.skipped_existing}, rejected_postfilter={summary.rejected_postfilter}, "
            f"failed={summary.failed})"
        )
        return 0

    summary = fetch_visualizer_shots(
        out_dir=out_dir,
        limit=args.limit,
        per_page=args.per_page,
        start_page=args.start_page,
        community=not args.my_shots,
        delay_s=args.delay_s,
        max_retries=args.max_retries,
        reset_state=args.reset_state,
        retry_failed=args.retry_failed,
        min_enjoyment=args.min_enjoyment,
        max_enjoyment=args.max_enjoyment,
        rated_prior_only=args.rated_prior_only,
        reuse_dirs=args.reuse_dir,
        require_auth=args.require_auth,
        progress_every=10,
    )
    auth_label = f"auth_user={summary.authenticated_user_id[:8]}..." if summary.authenticated_user_id else "auth=anonymous"
    print(
        f"Downloaded {summary.downloaded} new shots to {summary.out_dir} "
        f"({auth_label}, copied_from_reuse={summary.copied_from_reuse}, "
        f"skipped_existing={summary.skipped_existing}, skipped_prefilter={summary.skipped_prefilter}, "
        f"rejected_postfilter={summary.rejected_postfilter}, failed={summary.failed}, "
        f"valid_scale={summary.valid_scale}, valid_no_scale={summary.valid_no_scale}, "
        f"invalid_telemetry={summary.invalid_telemetry}, next_page={summary.last_page})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
