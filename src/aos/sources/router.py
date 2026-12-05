"""Search router: fan a query across connectors and aggregate (Task 7-8).

The :class:`SourceRouter` decides which connectors run (based on tier flags and
key availability), calls each one, collects successes, records skips/failures,
and de-duplicates results by URL. It never raises for a single connector's
failure -- one dead API must not sink the whole search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .base import Connector, HttpJson, SearchResult, SecretLookup, http_json
from .broad import BROAD_CONNECTORS
from .connectors import COMPLIANT_CONNECTORS


@dataclass
class SearchReport:
    """Aggregated outcome of a routed search."""

    query: str
    results: list[SearchResult] = field(default_factory=list)
    by_source: dict[str, list[SearchResult]] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def sources_queried(self) -> list[str]:
        return list(self.by_source.keys())

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "count": len(self.results),
            "sources_queried": self.sources_queried,
            "skipped": self.skipped,
            "errors": self.errors,
            "results": [r.to_dict() for r in self.results],
        }


class SourceRouter:
    """Route a query across a set of connectors and aggregate the results."""

    def __init__(
        self,
        connectors: list[Connector],
        *,
        secret_lookup: Optional[SecretLookup] = None,
        http: HttpJson = http_json,
        compliant_enabled: bool = True,
        broad_enabled: bool = False,
    ) -> None:
        self.connectors = connectors
        self.secret_lookup = secret_lookup
        self.http = http
        self.compliant_enabled = compliant_enabled
        self.broad_enabled = broad_enabled

    # -- selection --------------------------------------------------------- #

    def _tier_enabled(self, tier: str) -> bool:
        if tier == "broad":
            return self.broad_enabled
        return self.compliant_enabled

    def select(
        self, sources: Optional[list[str]] = None
    ) -> tuple[list[Connector], dict[str, str]]:
        """Return ``(runnable_connectors, skipped)`` for the current config.

        ``sources`` optionally restricts to connectors by name.
        """
        chosen: list[Connector] = []
        skipped: dict[str, str] = {}
        wanted = {s.lower() for s in sources} if sources else None

        for conn in self.connectors:
            if wanted is not None and conn.name not in wanted:
                continue
            if not self._tier_enabled(conn.tier):
                skipped[conn.name] = f"{conn.tier} tier disabled"
                continue
            reason = conn.unavailable_reason(self.secret_lookup)
            if reason:
                skipped[conn.name] = reason
                continue
            chosen.append(conn)
        return chosen, skipped

    # -- search ------------------------------------------------------------ #

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        sources: Optional[list[str]] = None,
    ) -> SearchReport:
        """Query all runnable connectors and aggregate into a report."""
        report = SearchReport(query=query)
        chosen, report.skipped = self.select(sources)

        seen_urls: set[str] = set()
        for conn in chosen:
            try:
                hits = conn.search(
                    query,
                    limit=limit,
                    http=self.http,
                    secret_lookup=self.secret_lookup,
                )
            except Exception as exc:  # noqa: BLE001 - isolate connector failures
                report.errors[conn.name] = repr(exc)
                continue

            kept: list[SearchResult] = []
            for hit in hits:
                key = hit.url or f"{hit.source}:{hit.title}"
                if key in seen_urls:
                    continue
                seen_urls.add(key)
                kept.append(hit)

            report.by_source[conn.name] = kept
            report.results.extend(kept)

        return report


def build_default_router(
    *,
    secret_lookup: Optional[SecretLookup] = None,
    http: HttpJson = http_json,
    compliant_enabled: bool = True,
    broad_enabled: bool = False,
    extra_connectors: Optional[list[Connector]] = None,
) -> SourceRouter:
    """Construct a router with the compliant connectors (+ any extras).

    The broad-tier connectors are always registered but stay dormant unless
    ``broad_enabled`` is set (and browser-use is available).
    """
    connectors: list[Connector] = [cls() for cls in COMPLIANT_CONNECTORS]
    connectors.extend(cls() for cls in BROAD_CONNECTORS)
    if extra_connectors:
        connectors.extend(extra_connectors)
    return SourceRouter(
        connectors,
        secret_lookup=secret_lookup,
        http=http,
        compliant_enabled=compliant_enabled,
        broad_enabled=broad_enabled,
    )
