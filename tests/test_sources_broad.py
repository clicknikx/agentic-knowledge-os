"""Tests for the broad (flagged) source tier (Phase 1, Task 8).

The broad tier must stay off unless explicitly enabled, and must never launch a
real browser in tests (a fake browser_runner is injected).
"""

from __future__ import annotations

import json

from aos import scaffold
from aos.cli import main
from aos.sources import (
    BROAD_CONNECTORS,
    InstagramConnector,
    QuoraConnector,
    SourceRouter,
    build_default_router,
)


def _fake_runner(results):
    def _run(task):
        _run.tasks.append(task)
        return results

    _run.tasks = []
    return _run


# --------------------------------------------------------------------------- #
# tier gating
# --------------------------------------------------------------------------- #


def test_broad_tier_off_by_default():
    router = build_default_router(secret_lookup=lambda k: None)  # broad_enabled=False
    chosen, skipped = router.select()
    chosen_names = {c.name for c in chosen}
    for cls in BROAD_CONNECTORS:
        assert cls.name not in chosen_names
        assert skipped[cls.name] == "broad tier disabled"


def test_broad_tier_enabled_but_browser_use_missing_is_skipped():
    # Enabling the tier without browser-use installed -> skipped with a reason,
    # never silently run.
    try:
        import browser_use  # noqa: F401

        have_browser_use = True
    except ImportError:
        have_browser_use = False

    router = build_default_router(secret_lookup=lambda k: None, broad_enabled=True)
    _chosen, skipped = router.select(sources=["instagram"])
    if not have_browser_use:
        assert "browser-use not installed" in skipped["instagram"]


def test_broad_connector_available_when_runner_injected():
    conn = InstagramConnector(browser_runner=_fake_runner([]))
    assert conn.unavailable_reason() is None
    assert conn.available() is True


def test_broad_connector_parses_runner_output():
    runner = _fake_runner(
        [
            {"title": "Post A", "url": "https://instagram.com/p/a", "snippet": "hi"},
            {"title": "Post B", "url": "https://instagram.com/p/b"},
        ]
    )
    conn = InstagramConnector(browser_runner=runner)
    hits = conn.search("agents", limit=5)
    assert [h.url for h in hits] == [
        "https://instagram.com/p/a",
        "https://instagram.com/p/b",
    ]
    assert hits[0].meta["tier"] == "broad"
    # The task mentioned the platform + query.
    assert "instagram.com" in runner.tasks[0]
    assert "agents" in runner.tasks[0]


def test_router_runs_broad_when_enabled_with_injected_runner():
    quora = QuoraConnector(
        browser_runner=_fake_runner(
            [{"title": "Q", "url": "https://quora.com/q", "snippet": "s"}]
        )
    )
    router = SourceRouter([quora], broad_enabled=True)
    report = router.search("topic", limit=3)
    assert len(report.results) == 1
    assert report.results[0].source == "quora"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_search_broad_flag_reports_skips(tmp_path, capsys, monkeypatch):
    scaffold.init_workspace(tmp_path)

    import aos.cli as cli
    from aos.sources import HackerNewsConnector

    # Compliant HN with a fake http + broad Instagram with NO runner (so it is
    # skipped for missing browser-use unless installed).
    def fake_build(**kwargs):
        broad_enabled = kwargs.get("broad_enabled", False)
        hn = HackerNewsConnector()

        def hn_http(url, **kw):
            return {"hits": [{"objectID": "1", "title": "T", "url": "https://ok",
                              "points": 1, "num_comments": 0}]}

        return SourceRouter(
            [hn, InstagramConnector()],
            http=hn_http,
            broad_enabled=broad_enabled,
        )

    monkeypatch.setattr(cli.sources_mod, "build_default_router", fake_build)

    rc = main(["search", "q", str(tmp_path), "--broad", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    # HN produced a result; instagram is present either as a result (if
    # browser-use installed, unlikely) or a skip.
    assert payload["results"][0]["url"] == "https://ok"
