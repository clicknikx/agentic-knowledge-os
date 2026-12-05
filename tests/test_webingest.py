"""Tests for web ingestion: HTML -> Markdown -> source note (Phase 1, Task 6).

No network and no crawl4ai: the conversion core is pure and the fetch pipeline
takes an injected fetcher.
"""

from __future__ import annotations

from aos import notes, scaffold, webingest
from aos.cli import main

SAMPLE_HTML = """
<html>
<head><title>Example Article</title><style>.x{color:red}</style></head>
<body>
<script>var tracking = 1;</script>
<h1>Main Heading</h1>
<p>A paragraph with <strong>bold</strong> and <a href="https://ex.com/a">a link</a>.</p>
<h2>Sub</h2>
<ul><li>first</li><li>second</li></ul>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# html -> markdown
# --------------------------------------------------------------------------- #


def test_html_to_markdown_extracts_title_and_structure():
    title, md = webingest.html_to_markdown(SAMPLE_HTML)
    assert title == "Example Article"
    assert "# Main Heading" in md
    assert "## Sub" in md
    assert "**bold**" in md
    assert "[a link](https://ex.com/a)" in md
    assert "- first" in md and "- second" in md


def test_html_to_markdown_drops_script_and_style():
    _title, md = webingest.html_to_markdown(SAMPLE_HTML)
    assert "tracking" not in md
    assert "color:red" not in md


def test_html_entities_are_unescaped():
    _t, md = webingest.html_to_markdown("<p>Tom &amp; Jerry &lt;3</p>")
    assert "Tom & Jerry <3" in md


# --------------------------------------------------------------------------- #
# url helpers
# --------------------------------------------------------------------------- #


def test_domain_of_strips_www():
    assert webingest.domain_of("https://www.Example.com/path?q=1") == "example.com"
    assert webingest.domain_of("https://news.ycombinator.com/") == "news.ycombinator.com"


# --------------------------------------------------------------------------- #
# note building + fetch pipeline (injected fetcher)
# --------------------------------------------------------------------------- #


def _fake_fetcher(url):
    return webingest.FetchResult(
        url=url, title="Fake Page", markdown="# Fake Page\n\nHello world."
    )


def test_build_source_note_tags_and_frontmatter():
    result = _fake_fetcher("https://blog.example.com/post-1")
    note = webingest.build_source_note(result)
    assert note.type == "source"
    assert "source" in note.tags
    # Domain tag is the slugified host (dots -> dashes) so it is Obsidian-valid.
    assert "blog-example-com" in note.tags
    assert note.extra["source"] == "https://blog.example.com/post-1"
    assert "fetched" in note.extra
    # schema-valid
    assert notes.validate_note(note) == []


def test_fetch_writes_source_note_into_sources_dir(tmp_path):
    scaffold.init_workspace(tmp_path)
    note, path = webingest.fetch(
        "https://example.com/hello", tmp_path, fetcher=_fake_fetcher
    )
    assert path is not None
    assert path.parent == tmp_path / scaffold.AGENT_DIR / "Sources"
    text = path.read_text(encoding="utf-8")
    assert notes.validate_document(text) == []
    assert "Hello world." in text


def test_fetch_stdout_does_not_write(tmp_path):
    scaffold.init_workspace(tmp_path)
    note, path = webingest.fetch(
        "https://example.com/x", tmp_path, fetcher=_fake_fetcher, write=False
    )
    assert path is None
    assert note.type == "source"


def test_resolve_fetcher_defaults_to_simple_without_crawl4ai():
    # crawl4ai is not installed in the test env -> auto resolves to simple.
    try:
        import crawl4ai  # noqa: F401

        installed = True
    except ImportError:
        installed = False

    fn = webingest.resolve_fetcher("auto")
    if installed:
        assert fn is webingest.crawl4ai_fetcher
    else:
        assert fn is webingest.simple_fetcher
    # explicit engines always map directly
    assert webingest.resolve_fetcher("simple") is webingest.simple_fetcher
    assert webingest.resolve_fetcher("crawl4ai") is webingest.crawl4ai_fetcher


# --------------------------------------------------------------------------- #
# CLI (monkeypatched fetcher so no network)
# --------------------------------------------------------------------------- #


def test_cli_fetch_stdout(tmp_path, capsys, monkeypatch):
    scaffold.init_workspace(tmp_path)
    monkeypatch.setattr(webingest, "resolve_fetcher", lambda engine: _fake_fetcher)

    rc = main(["fetch", "https://example.com/a", str(tmp_path), "--stdout"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "type: source" in out
    assert "Hello world." in out


def test_cli_fetch_writes(tmp_path, capsys, monkeypatch):
    scaffold.init_workspace(tmp_path)
    monkeypatch.setattr(webingest, "resolve_fetcher", lambda engine: _fake_fetcher)

    rc = main(["fetch", "https://example.com/a", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "wrote source:" in out
    sources = list((tmp_path / scaffold.AGENT_DIR / "Sources").glob("*.md"))
    assert len(sources) == 1
