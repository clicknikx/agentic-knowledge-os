"""Compliant-tier source connectors (Phase 1, Task 7).

Each connector maps a text query onto a public or official API and normalizes
the response into :class:`~aos.sources.base.SearchResult` objects. Connectors
never import heavy dependencies and take an injectable ``http`` function so they
are testable without the network.

Access model
------------
* **Hacker News** (Algolia) and **GitHub** search work without a key (GitHub is
  rate-limited when anonymous; a ``GITHUB_TOKEN`` raises the limit).
* **Reddit** uses the public JSON endpoints with a descriptive User-Agent.
* **YouTube**, **Google (SERP)**, and **Product Hunt** require an API key /
  token and are skipped by the router when the secret is absent.
"""

from __future__ import annotations

from typing import Optional

from .base import Connector, HttpJson, SearchResult, SecretLookup, http_json


class HackerNewsConnector(Connector):
    """Hacker News stories via the public Algolia search API (keyless)."""

    name = "hackernews"
    tier = "compliant"
    key_env = None
    compliance = "public Algolia HN Search API"

    ENDPOINT = "https://hn.algolia.com/api/v1/search"

    def search(self, query, *, limit=10, http: HttpJson = http_json, secret_lookup=None):
        data = http(
            self.ENDPOINT,
            params={"query": query, "tags": "story", "hitsPerPage": limit},
        )
        results: list[SearchResult] = []
        for hit in (data.get("hits") or [])[:limit]:
            object_id = hit.get("objectID", "")
            url = hit.get("url") or f"https://news.ycombinator.com/item?id={object_id}"
            title = hit.get("title") or hit.get("story_title") or "(untitled)"
            points = hit.get("points") or 0
            comments = hit.get("num_comments") or 0
            results.append(
                SearchResult(
                    source=self.name,
                    title=title,
                    url=url,
                    snippet=f"{points} points, {comments} comments",
                    meta={
                        "points": points,
                        "comments": comments,
                        "author": hit.get("author"),
                        "hn_url": f"https://news.ycombinator.com/item?id={object_id}",
                    },
                )
            )
        return results


class GitHubConnector(Connector):
    """GitHub repository search (keyless; uses GITHUB_TOKEN if configured)."""

    name = "github"
    tier = "compliant"
    key_env = None  # optional token raises the rate limit but isn't required
    compliance = "official GitHub REST search API"

    ENDPOINT = "https://api.github.com/search/repositories"

    def search(self, query, *, limit=10, http: HttpJson = http_json, secret_lookup=None):
        headers = {"Accept": "application/vnd.github+json"}
        token = secret_lookup("GITHUB_TOKEN") if secret_lookup else None
        if token:
            headers["Authorization"] = f"Bearer {token}"

        data = http(
            self.ENDPOINT,
            params={"q": query, "sort": "stars", "order": "desc", "per_page": limit},
            headers=headers,
        )
        results: list[SearchResult] = []
        for item in (data.get("items") or [])[:limit]:
            results.append(
                SearchResult(
                    source=self.name,
                    title=item.get("full_name") or item.get("name") or "(repo)",
                    url=item.get("html_url", ""),
                    snippet=item.get("description") or "",
                    meta={
                        "stars": item.get("stargazers_count"),
                        "language": item.get("language"),
                        "forks": item.get("forks_count"),
                    },
                )
            )
        return results


class RedditConnector(Connector):
    """Reddit post search via the public JSON endpoint (keyless, needs UA)."""

    name = "reddit"
    tier = "compliant"
    key_env = None
    compliance = "public Reddit JSON endpoint (descriptive UA)"

    ENDPOINT = "https://www.reddit.com/search.json"

    def search(self, query, *, limit=10, http: HttpJson = http_json, secret_lookup=None):
        data = http(
            self.ENDPOINT,
            params={"q": query, "limit": limit, "sort": "relevance", "raw_json": 1},
        )
        results: list[SearchResult] = []
        for child in (data.get("data", {}).get("children") or [])[:limit]:
            d = child.get("data", {})
            permalink = d.get("permalink", "")
            results.append(
                SearchResult(
                    source=self.name,
                    title=d.get("title") or "(post)",
                    url=f"https://www.reddit.com{permalink}" if permalink else d.get("url", ""),
                    snippet=f"r/{d.get('subreddit', '?')} - {d.get('score', 0)} upvotes",
                    meta={
                        "subreddit": d.get("subreddit"),
                        "score": d.get("score"),
                        "comments": d.get("num_comments"),
                    },
                )
            )
        return results


class YouTubeConnector(Connector):
    """YouTube video search via the YouTube Data API v3 (requires key)."""

    name = "youtube"
    tier = "compliant"
    key_env = "YOUTUBE_API_KEY"
    compliance = "official YouTube Data API v3"

    ENDPOINT = "https://www.googleapis.com/youtube/v3/search"

    def search(self, query, *, limit=10, http: HttpJson = http_json, secret_lookup=None):
        key = self.api_key(secret_lookup)
        if not key:
            return []
        data = http(
            self.ENDPOINT,
            params={
                "q": query,
                "key": key,
                "part": "snippet",
                "type": "video",
                "maxResults": min(limit, 50),
            },
        )
        results: list[SearchResult] = []
        for item in (data.get("items") or [])[:limit]:
            vid = (item.get("id") or {}).get("videoId")
            sn = item.get("snippet") or {}
            if not vid:
                continue
            results.append(
                SearchResult(
                    source=self.name,
                    title=sn.get("title") or "(video)",
                    url=f"https://www.youtube.com/watch?v={vid}",
                    snippet=sn.get("channelTitle") or "",
                    meta={
                        "channel": sn.get("channelTitle"),
                        "published": sn.get("publishedAt"),
                    },
                )
            )
        return results


class GoogleSerpConnector(Connector):
    """Google web results via SerpAPI (requires SERPAPI_API_KEY)."""

    name = "google"
    tier = "compliant"
    key_env = "SERPAPI_API_KEY"
    compliance = "SerpAPI (licensed Google SERP access)"

    ENDPOINT = "https://serpapi.com/search.json"

    def search(self, query, *, limit=10, http: HttpJson = http_json, secret_lookup=None):
        key = self.api_key(secret_lookup)
        if not key:
            return []
        data = http(
            self.ENDPOINT,
            params={"q": query, "api_key": key, "engine": "google", "num": limit},
        )
        results: list[SearchResult] = []
        for item in (data.get("organic_results") or [])[:limit]:
            results.append(
                SearchResult(
                    source=self.name,
                    title=item.get("title") or "(result)",
                    url=item.get("link", ""),
                    snippet=item.get("snippet") or "",
                    meta={"position": item.get("position")},
                )
            )
        return results


class ProductHuntConnector(Connector):
    """Product Hunt posts via the GraphQL v2 API (requires PRODUCTHUNT_TOKEN).

    The public API has no full-text post search, so this fetches recent popular
    posts and filters client-side on name/tagline. Best-effort by design.
    """

    name = "producthunt"
    tier = "compliant"
    key_env = "PRODUCTHUNT_TOKEN"
    compliance = "official Product Hunt GraphQL API v2"

    ENDPOINT = "https://api.producthunt.com/v2/api/graphql"

    _QUERY = (
        "query($n:Int!){posts(order:VOTES,first:$n){edges{node{"
        "name tagline url votesCount}}}}"
    )

    def search(self, query, *, limit=10, http: HttpJson = http_json, secret_lookup=None):
        token = self.api_key(secret_lookup)
        if not token:
            return []
        data = http(
            self.ENDPOINT,
            method="POST",
            headers={"Authorization": f"Bearer {token}"},
            json_body={"query": self._QUERY, "variables": {"n": max(limit * 4, 20)}},
        )
        edges = (
            data.get("data", {}).get("posts", {}).get("edges", [])
            if isinstance(data, dict)
            else []
        )
        q_lower = query.lower()
        results: list[SearchResult] = []
        for edge in edges:
            node = edge.get("node", {})
            haystack = f"{node.get('name', '')} {node.get('tagline', '')}".lower()
            if q_lower and q_lower not in haystack:
                continue
            results.append(
                SearchResult(
                    source=self.name,
                    title=node.get("name") or "(product)",
                    url=node.get("url", ""),
                    snippet=node.get("tagline") or "",
                    meta={"votes": node.get("votesCount")},
                )
            )
            if len(results) >= limit:
                break
        return results


#: The compliant tier, in default query order.
COMPLIANT_CONNECTORS: list[type[Connector]] = [
    HackerNewsConnector,
    GitHubConnector,
    RedditConnector,
    YouTubeConnector,
    GoogleSerpConnector,
    ProductHuntConnector,
]
