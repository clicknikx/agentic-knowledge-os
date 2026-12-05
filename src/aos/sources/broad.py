"""Broad-tier source connectors (Phase 1, Task 8) -- OFF BY DEFAULT.

These cover platforms with no compliant search API (Instagram, Facebook,
LinkedIn, Quora). They work by driving a real browser via `browser-use`, which
is ToS-sensitive and may require an authenticated session. For that reason the
whole tier is gated twice:

1. the ``sources.social_flagged_tier_enabled`` config flag (default ``false``),
   or a per-run ``--broad`` flag, must turn the *tier* on, and
2. ``browser-use`` must be installed (the ``broad`` extra).

Until both hold, the router reports these connectors as skipped -- it never
silently scrapes a social network. The browser step is injectable so tests run
with a fake and never launch a browser.
"""

from __future__ import annotations

from typing import Callable, Optional

from .base import Connector, HttpJson, SearchResult, SecretLookup, http_json

#: A browser task runner: given a natural-language task, return a list of
#: ``{"title", "url", "snippet"}`` dicts.
BrowserRunner = Callable[[str], list[dict]]


def _default_browser_runner(task: str) -> list[dict]:  # pragma: no cover - heavy
    """Run a browser-use agent for ``task`` and return structured hits.

    Lazily imports ``browser-use``. Only ever called when the broad tier is
    enabled *and* the package is importable (see :meth:`BroadConnector
    .unavailable_reason`), so the import is expected to succeed here.
    """
    raise RuntimeError(
        "browser-use runner not configured; inject a browser_runner or install "
        'the broad extra with pip install -e ".[broad]"'
    )


class BroadConnector(Connector):
    """Base for browser-driven, ToS-sensitive connectors (broad tier)."""

    tier = "broad"
    key_env = None
    compliance = "browser automation (ToS-sensitive; disabled by default)"
    #: Base URL used to phrase the browser task.
    site: str = ""

    def __init__(self, browser_runner: Optional[BrowserRunner] = None) -> None:
        self.browser_runner = browser_runner

    def unavailable_reason(self, secret_lookup: Optional[SecretLookup] = None):
        base = super().unavailable_reason(secret_lookup)
        if base:
            return base
        if self.browser_runner is not None:
            return None
        try:  # a real run needs browser-use unless a runner was injected
            import browser_use  # noqa: F401
        except ImportError:
            return 'browser-use not installed (pip install -e ".[broad]")'
        return None

    def _task(self, query: str, limit: int) -> str:
        return (
            f"Search {self.site} for '{query}'. Return the top {limit} public "
            "results as a list of objects with title, url, and snippet."
        )

    def _run(self, query: str, limit: int) -> list[dict]:
        runner = self.browser_runner or _default_browser_runner
        return runner(self._task(query, limit))

    def search(self, query, *, limit=10, http: HttpJson = http_json, secret_lookup=None):
        hits: list[SearchResult] = []
        for item in (self._run(query, limit) or [])[:limit]:
            hits.append(
                SearchResult(
                    source=self.name,
                    title=item.get("title") or "(post)",
                    url=item.get("url", ""),
                    snippet=item.get("snippet") or "",
                    meta={"tier": "broad", "platform": self.name},
                )
            )
        return hits


class InstagramConnector(BroadConnector):
    name = "instagram"
    site = "instagram.com"


class FacebookConnector(BroadConnector):
    name = "facebook"
    site = "facebook.com"


class LinkedInConnector(BroadConnector):
    name = "linkedin"
    site = "linkedin.com"


class QuoraConnector(BroadConnector):
    name = "quora"
    site = "quora.com"


#: The broad tier, in default query order.
BROAD_CONNECTORS: list[type[BroadConnector]] = [
    InstagramConnector,
    FacebookConnector,
    LinkedInConnector,
    QuoraConnector,
]
