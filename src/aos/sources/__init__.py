"""Source connectors and the search router (Phase 1, Tasks 7-8).

The compliant tier (Task 7) queries public / official APIs: Hacker News,
GitHub, Reddit, YouTube, Google (SERP), and Product Hunt. The broad tier
(Task 8) is flagged off by default.
"""

from .base import (
    Connector,
    HttpError,
    SearchResult,
    http_json,
)
from .broad import (
    BROAD_CONNECTORS,
    BroadConnector,
    FacebookConnector,
    InstagramConnector,
    LinkedInConnector,
    QuoraConnector,
)
from .connectors import (
    COMPLIANT_CONNECTORS,
    GitHubConnector,
    GoogleSerpConnector,
    HackerNewsConnector,
    ProductHuntConnector,
    RedditConnector,
    YouTubeConnector,
)
from .router import SearchReport, SourceRouter, build_default_router

__all__ = [
    "Connector",
    "HttpError",
    "SearchResult",
    "http_json",
    "COMPLIANT_CONNECTORS",
    "GitHubConnector",
    "GoogleSerpConnector",
    "HackerNewsConnector",
    "ProductHuntConnector",
    "RedditConnector",
    "YouTubeConnector",
    "BROAD_CONNECTORS",
    "BroadConnector",
    "FacebookConnector",
    "InstagramConnector",
    "LinkedInConnector",
    "QuoraConnector",
    "SearchReport",
    "SourceRouter",
    "build_default_router",
]
