"""Fetch a small public SProfiler sample for offline world-model testing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence
from urllib.error import HTTPError

from espresso_rl.adapters.sprofiler_shot_export import fetch_sprofiler_shots


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/sprofiler_shots"))
    parser.add_argument("--limit", type=int, default=20, help="Maximum new shots to save (default: 20).")
    parser.add_argument("--max-pages", type=int, default=5, help="Maximum listing pages to read (default: 5).")
    parser.add_argument("--start-page", type=int, default=1, help="Listing page to start from (default: 1).")
    args = parser.parse_args(argv)

    def report_rejected(shot_id: str, reason: str) -> None:
        print(f"Skipped shot {shot_id} ({reason}).", file=sys.stderr)

    def report_page_finished(page: int) -> None:
        print(f"Finished page {page}.", flush=True)

    try:
        summary = fetch_sprofiler_shots(
            args.out_dir,
            limit=args.limit,
            max_pages=args.max_pages,
            start_page=args.start_page,
            on_rejected=report_rejected,
            on_page_finished=report_page_finished,
        )
    except HTTPError as exc:
        try:
            print(f"SProfiler returned HTTP {exc.code} for {exc.url}.", file=sys.stderr)
            if exc.code == 429 and exc.headers and (retry_after := exc.headers.get("Retry-After")):
                print(f"The site returned Retry-After {retry_after}.", file=sys.stderr)
        finally:
            exc.close()
        return 1
    except (OSError, ValueError) as exc:
        print(f"SProfiler download stopped ({exc}).", file=sys.stderr)
        return 1

    print(
        f"Saved {summary.saved} shots to {args.out_dir} "
        f"({summary.skipped} already saved, {summary.rejected} rejected, {summary.pages} listing pages read)."
    )
    return 0 if summary.saved or summary.skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
