"""Tests for source connectors + search router (Phase 1, Task 7).

No network: every connector takes an injected ``http`` function, and the router
is exercised with fakes.
"""

from __future__ import annotations

import json

from aos import scaffold
from aos.cli import main
from aos.sources import (
    GitHubConnector,
    GoogleSerpConnector,
    HackerNewsConnector,
    ProductHuntConnector,
    RedditConnector,
    SourceRouter,
    YouTubeConnector,
    build_default_router,
)


# --------------------------------------------------------------------------- #
# fake http
# --------------------------------------------------------------------------- #


def make_http(response, recorder=None):
    def _http(url, **kwargs):
        if recorder is not None:
            recorder.append({"url": url, **kwargs})
        return response

    return _http


# --------------------------------------------------------------------------- #
# individual connectors (parsing)
# --------------------------------------------------------------------------- #


def test_hackernews_parses_hits():
    resp = {
        "hits": [
            {"objectID": "1", "title": "Local LLMs", "url": "https://ex.com/1",
             "points": 42, "num_comments": 7, "author": "pg"},
            {"objectID": "2", "title": "No URL story", "points": 3, "num_comments": 0},
        ]
    }
    hits = HackerNewsConnector().search("llm", http=make_http(resp))
    assert hits[0].source == "hackernews"
    assert hits[0].url == "https://ex.com/1"
    assert "42 points" in hits[0].snippet
    # A story without a url falls back to its HN item page.
    assert hits[1].url == "https://news.ycombinator.com/item?id=2"


def test_github_uses_token_when_present():
    recorder = []
    resp = {"items": [{"full_name": "a/b", "html_url": "https://gh/a/b",
                        "description": "d", "stargazers_count": 10}]}
    hits = GitHubConnector().search(
        "agents",
        http=make_http(resp, recorder),
        secret_lookup=lambda k: "ghtok" if k == "GITHUB_TOKEN" else None,
    )
    assert hits[0].url == "https://gh/a/b"
    assert hits[0].meta["stars"] == 10
    # Authorization header carried the token.
    assert recorder[0]["headers"]["Authorization"] == "Bearer ghtok"


def test_reddit_builds_permalink():
    resp = {"data": {"children": [
        {"data": {"title": "T", "permalink": "/r/x/abc", "subreddit": "x", "score": 5}}
    ]}}
    hits = RedditConnector().search("q", http=make_http(resp))
    assert hits[0].url == "https://www.reddit.com/r/x/abc"
    assert "r/x" in hits[0].snippet


def test_youtube_requires_key():
    conn = YouTubeConnector()
    # No key -> empty, http never called.
    assert conn.search("q", http=make_http({}), secret_lookup=lambda k: None) == []
    resp = {"items": [{"id": {"videoId": "vid1"},
                       "snippet": {"title": "V", "channelTitle": "C"}}]}
    hits = conn.search("q", http=make_http(resp), secret_lookup=lambda k: "yt")
    assert hits[0].url == "https://www.youtube.com/watch?v=vid1"


def test_google_serp_requires_key():
    conn = GoogleSerpConnector()
    assert conn.search("q", http=make_http({}), secret_lookup=lambda k: None) == []
    resp = {"organic_results": [{"title": "R", "link": "https://r", "snippet": "s"}]}
    hits = conn.search("q", http=make_http(resp), secret_lookup=lambda k: "serp")
    assert hits[0].url == "https://r"


def test_producthunt_filters_client_side():
    conn = ProductHuntConnector()
    resp = {"data": {"posts": {"edges": [
        {"node": {"name": "Vector DB", "tagline": "fast search", "url": "https://ph/1", "votesCount": 100}},
        {"node": {"name": "Coffee", "tagline": "beans", "url": "https://ph/2", "votesCount": 50}},
    ]}}}
    hits = conn.search("vector", http=make_http(resp), secret_lookup=lambda k: "ph")
    assert len(hits) == 1
    assert hits[0].title == "Vector DB"


# --------------------------------------------------------------------------- #
# router
# --------------------------------------------------------------------------- #


def test_router_skips_keyed_connectors_without_secrets():
    router = build_default_router(secret_lookup=lambda k: None)
    chosen, skipped = router.select()
    names = {c.name for c in chosen}
    # Keyless connectors run; keyed ones are skipped.
    assert {"hackernews", "github", "reddit"} <= names
    assert "youtube" in skipped and "google" in skipped and "producthunt" in skipped


def test_router_respects_compliant_flag():
    router = build_default_router(
        secret_lookup=lambda k: None, compliant_enabled=False
    )
    chosen, skipped = router.select()
    assert chosen == []
    # Compliant connectors report the disabled compliant tier; broad connectors
    # (also registered by build_default_router) report their own tier.
    assert "compliant tier disabled" in skipped["hackernews"]
    assert all("tier disabled" in r for r in skipped.values())


def test_router_aggregates_and_dedupes(monkeypatch):
    # Two connectors return an overlapping URL; it should appear once.
    class C1(HackerNewsConnector):
        name = "c1"

        def search(self, q, **kw):
            from aos.sources.base import SearchResult

            return [SearchResult("c1", "A", "https://dup"), SearchResult("c1", "B", "https://b")]

    class C2(HackerNewsConnector):
        name = "c2"

        def search(self, q, **kw):
            from aos.sources.base import SearchResult

            return [SearchResult("c2", "A2", "https://dup"), SearchResult("c2", "C", "https://c")]

    router = SourceRouter([C1(), C2()])
    report = router.search("x", limit=10)
    urls = [r.url for r in report.results]
    assert urls.count("https://dup") == 1
    assert set(urls) == {"https://dup", "https://b", "https://c"}
    assert set(report.sources_queried) == {"c1", "c2"}


def test_router_isolates_connector_errors():
    class Boom(HackerNewsConnector):
        name = "boom"

        def search(self, q, **kw):
            raise RuntimeError("api down")

    class Ok(HackerNewsConnector):
        name = "ok"

        def search(self, q, **kw):
            from aos.sources.base import SearchResult

            return [SearchResult("ok", "T", "https://ok")]

    router = SourceRouter([Boom(), Ok()])
    report = router.search("x")
    assert "boom" in report.errors
    assert len(report.results) == 1  # Ok still contributed


def test_source_filter_restricts_connectors():
    router = build_default_router(secret_lookup=lambda k: None)
    chosen, _ = router.select(sources=["github"])
    assert [c.name for c in chosen] == ["github"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_search_json_with_injected_router(tmp_path, capsys, monkeypatch):
    scaffold.init_workspace(tmp_path)

    resp = {"hits": [{"objectID": "9", "title": "Result", "url": "https://ok",
                      "points": 1, "num_comments": 0}]}

    import aos.cli as cli

    monkeypatch.setattr(
        cli.sources_mod,
        "build_default_router",
        lambda **kw: SourceRouter([HackerNewsConnector()], http=make_http(resp)),
    )

    rc = main(["search", "local llm", str(tmp_path), "--json", "--source", "hackernews"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "local llm"
    assert payload["results"][0]["url"] == "https://ok"


def test_cli_search_saves_report(tmp_path, capsys, monkeypatch):
    scaffold.init_workspace(tmp_path)
    resp = {"hits": [{"objectID": "9", "title": "Result", "url": "https://ok",
                      "points": 1, "num_comments": 0}]}

    import aos.cli as cli

    monkeypatch.setattr(
        cli.sources_mod,
        "build_default_router",
        lambda **kw: SourceRouter([HackerNewsConnector()], http=make_http(resp)),
    )

    rc = main(["search", "topic", str(tmp_path), "--save", "--source", "hackernews"])
    assert rc == 0
    reports = list((tmp_path / scaffold.AGENT_DIR / "Reports").glob("*.md"))
    assert len(reports) == 1
    assert "Search: topic" in reports[0].read_text(encoding="utf-8")
