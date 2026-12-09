"""Zero-trust JSON adapter implementing `GrinderCatalogPort` from the bundled verified catalog."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

from espresso_rl.domain.grinder_catalog import (
    GrinderCatalogEntry,
    resolve_catalog_entry,
    search_catalog_entries,
)

logger = logging.getLogger(__name__)

BUNDLED_GRINDER_CATALOG_PATH = Path(__file__).resolve().parent.parent / "models" / "grinder_catalog.json"


class JsonGrinderCatalog:
    """Read-only `GrinderCatalogPort` backed by a validated static JSON catalog."""

    def __init__(self, entries: Sequence[GrinderCatalogEntry] = ()) -> None:
        self._entries: tuple[GrinderCatalogEntry, ...] = tuple(entries)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "JsonGrinderCatalog":
        target = Path(path) if path is not None else BUNDLED_GRINDER_CATALOG_PATH
        if not target.exists():
            logger.warning("Grinder catalog file not found at %s; continuing with empty catalog", target)
            return cls(())
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse grinder catalog %s: %s", target, exc)
            return cls(())
        if not isinstance(raw, dict) or raw.get("schema_version") != 1:
            logger.warning("Rejected grinder catalog %s with unsupported schema", target)
            return cls(())
        grinders = raw.get("grinders")
        if not isinstance(grinders, list):
            return cls(())
        validated: list[GrinderCatalogEntry] = []
        seen_ids: set[str] = set()
        for item in grinders:
            if not isinstance(item, dict):
                continue
            try:
                entry = GrinderCatalogEntry.from_dict(item)
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Skipped invalid grinder catalog entry: %s", exc)
                continue
            if entry.grinder_id in seen_ids:
                continue
            seen_ids.add(entry.grinder_id)
            validated.append(entry)
        return cls(validated)

    def list_entries(self) -> Sequence[GrinderCatalogEntry]:
        return self._entries

    def search(self, query: str, *, limit: int = 8) -> list[dict[str, object]]:
        matches = search_catalog_entries(self._entries, query, limit=limit)
        return [entry.to_search_suggestion(matched_alias=alias) for entry, alias, _score in matches]

    def resolve_by_name(self, grinder_name: str | None) -> GrinderCatalogEntry | None:
        return resolve_catalog_entry(self._entries, grinder_name)
