"""Read-only port for canonical grinder & burr physics catalog lookup."""
from __future__ import annotations

from typing import Protocol, Sequence

from espresso_rl.domain.grinder_catalog import GrinderCatalogEntry


class GrinderCatalogPort(Protocol):
    def list_entries(self) -> Sequence[GrinderCatalogEntry]: ...

    def search(self, query: str, *, limit: int = 8) -> list[dict[str, object]]: ...

    def resolve_by_name(self, grinder_name: str | None) -> GrinderCatalogEntry | None: ...
