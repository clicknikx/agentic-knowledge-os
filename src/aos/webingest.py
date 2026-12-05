"""Web ingestion: URL -> clean, tagged Markdown note (Phase 1, Task 6).

`aos fetch <url>` turns a web page into a ``source`` note in the vault. The
pipeline is:

    url --(fetcher)--> (title, html/markdown) --> clean Markdown --> source note

Engines
-------
* ``simple`` -- dependency-free: fetches with :mod:`urllib` and converts HTML to
  Markdown with the small stdlib-only :class:`_HTMLToMarkdown` parser below.
* ``crawl4ai`` -- lazily imports :mod:`crawl4ai` (install via the ``web`` extra)
  for JS-rendered pages and higher-quality extraction.
* ``auto`` (default) -- use crawl4ai if importable, else fall back to ``simple``.

The conversion core (:func:`html_to_markdown`, :func:`build_source_note`) is
pure and injectable, so tests never touch the network or heavy dependencies.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Optional, Union
from urllib.parse import urlparse

from . import notes as notes_mod

PathLike = Union[str, Path]

USER_AGENT = "aos-webingest/0.1 (+https://localhost) Python-urllib"

# --------------------------------------------------------------------------- #
# HTML -> Markdown (stdlib only)
# --------------------------------------------------------------------------- #

_BLOCK_START = {"p", "div", "section", "article", "header", "footer", "ul", "ol"}
# Note: <head> is intentionally NOT skipped so <title> is captured; script /
# style inside it are skipped individually.
_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "nav"}
_HEADINGS = {f"h{i}": i for i in range(1, 7)}


class _HTMLToMarkdown(HTMLParser):
    """A small, forgiving HTML -> Markdown converter for common tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.title: str = ""
        self._skip_depth = 0
        self._in_title = False
        self._in_pre = False
        self._list_stack: list[dict] = []
        self._href: Optional[str] = None
        self._link_buf: Optional[list[str]] = None

    # -- helpers ----------------------------------------------------------- #

    def _emit(self, text: str) -> None:
        if self._link_buf is not None:
            self._link_buf.append(text)
        else:
            self.out.append(text)

    def _newline_block(self) -> None:
        self.out.append("\n\n")

    # -- tag handlers ------------------------------------------------------ #

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        attrd = dict(attrs)

        if tag == "title":
            self._in_title = True
        elif tag in _HEADINGS:
            self._newline_block()
            self.out.append("#" * _HEADINGS[tag] + " ")
        elif tag in _BLOCK_START:
            self._newline_block()
            if tag == "ul":
                self._list_stack.append({"type": "ul"})
            elif tag == "ol":
                self._list_stack.append({"type": "ol", "n": 0})
        elif tag == "li":
            self.out.append("\n")
            if self._list_stack and self._list_stack[-1]["type"] == "ol":
                self._list_stack[-1]["n"] += 1
                indent = "  " * (len(self._list_stack) - 1)
                self.out.append(f"{indent}{self._list_stack[-1]['n']}. ")
            else:
                indent = "  " * (max(len(self._list_stack) - 1, 0))
                self.out.append(f"{indent}- ")
        elif tag == "br":
            self.out.append("\n")
        elif tag == "hr":
            self._newline_block()
            self.out.append("---")
            self._newline_block()
        elif tag in ("strong", "b"):
            self._emit("**")
        elif tag in ("em", "i"):
            self._emit("*")
        elif tag == "code" and not self._in_pre:
            self._emit("`")
        elif tag == "pre":
            self._newline_block()
            self.out.append("```\n")
            self._in_pre = True
        elif tag == "blockquote":
            self._newline_block()
            self.out.append("> ")
        elif tag == "a":
            self._href = attrd.get("href")
            self._link_buf = []
        elif tag == "img":
            alt = attrd.get("alt", "")
            src = attrd.get("src", "")
            if src:
                self._emit(f"![{alt}]({src})")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return

        if tag == "title":
            self._in_title = False
        elif tag in _HEADINGS or tag in _BLOCK_START:
            if tag in ("ul", "ol") and self._list_stack:
                self._list_stack.pop()
            self._newline_block()
        elif tag in ("strong", "b"):
            self._emit("**")
        elif tag in ("em", "i"):
            self._emit("*")
        elif tag == "code" and not self._in_pre:
            self._emit("`")
        elif tag == "pre":
            self._in_pre = False
            self.out.append("\n```")
            self._newline_block()
        elif tag == "a":
            text = "".join(self._link_buf or []).strip()
            self._link_buf = None
            href = self._href
            self._href = None
            if text and href:
                self.out.append(f"[{text}]({href})")
            elif text:
                self.out.append(text)

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self.title += data
            return
        if self._in_pre:
            self.out.append(data)
            return
        text = re.sub(r"\s+", " ", data)
        if text.strip() == "" and (not self.out or self.out[-1].endswith(" ")):
            return
        self._emit(text)

    def markdown(self) -> str:
        return _collapse_blank_lines("".join(self.out))


def _collapse_blank_lines(text: str) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_markdown(source_html: str) -> tuple[str, str]:
    """Convert an HTML document to ``(title, markdown)``."""
    parser = _HTMLToMarkdown()
    parser.feed(source_html)
    parser.close()
    return html.unescape(parser.title).strip(), parser.markdown()


# --------------------------------------------------------------------------- #
# Fetch results + engines
# --------------------------------------------------------------------------- #


@dataclass
class FetchResult:
    """The normalized result of fetching a URL."""

    url: str
    title: str
    markdown: str


Fetcher = Callable[[str], FetchResult]


def simple_fetcher(url: str, *, timeout: float = 20.0) -> FetchResult:
    """Fetch ``url`` with urllib and convert its HTML to Markdown (no deps)."""
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        charset = resp.headers.get_content_charset() or "utf-8"
        raw = resp.read().decode(charset, errors="replace")
    title, markdown = html_to_markdown(raw)
    if not title:
        title = _title_from_url(url)
    return FetchResult(url=url, title=title, markdown=markdown)


def crawl4ai_fetcher(url: str) -> FetchResult:
    """Fetch ``url`` via crawl4ai (lazy import; requires the ``web`` extra)."""
    try:
        import asyncio

        from crawl4ai import AsyncWebCrawler
    except ImportError as exc:  # pragma: no cover - exercised only w/o extra
        raise RuntimeError(
            'crawl4ai not installed; install with pip install -e ".[web]" '
            "or use --engine simple"
        ) from exc

    async def _run() -> FetchResult:
        async with AsyncWebCrawler() as crawler:  # pragma: no cover - network
            result = await crawler.arun(url=url)
            md = getattr(result, "markdown", "") or ""
            title = ""
            meta = getattr(result, "metadata", None) or {}
            if isinstance(meta, dict):
                title = meta.get("title", "")
            return FetchResult(url=url, title=title or _title_from_url(url), markdown=md)

    return asyncio.run(_run())  # pragma: no cover - network


def resolve_fetcher(engine: str) -> Fetcher:
    """Pick a fetcher for ``engine`` ('auto' | 'simple' | 'crawl4ai')."""
    if engine == "simple":
        return simple_fetcher
    if engine == "crawl4ai":
        return crawl4ai_fetcher
    # auto: prefer crawl4ai when importable, else simple.
    try:
        import crawl4ai  # noqa: F401

        return crawl4ai_fetcher
    except ImportError:
        return simple_fetcher


# --------------------------------------------------------------------------- #
# URL helpers + note building
# --------------------------------------------------------------------------- #


def domain_of(url: str) -> str:
    netloc = urlparse(url).netloc.lower()
    return netloc[4:] if netloc.startswith("www.") else netloc


def _title_from_url(url: str) -> str:
    parsed = urlparse(url)
    tail = parsed.path.rstrip("/").rsplit("/", 1)[-1] or parsed.netloc
    return tail.replace("-", " ").replace("_", " ").strip() or url


def _domain_tag(url: str) -> str:
    dom = domain_of(url)
    return notes_mod.slugify(dom) if dom else "web"


def _strip_leading_duplicate_h1(markdown: str, title: str) -> str:
    """Drop a leading ``# <title>`` heading so it isn't duplicated by render()."""
    lines = markdown.splitlines()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        m = re.match(r"^\s{0,3}#\s+(.*\S)\s*$", line)
        if m and m.group(1).strip().lower() == title.strip().lower():
            return "\n".join(lines[i + 1 :]).lstrip("\n")
        break
    return markdown


def build_source_note(
    result: FetchResult,
    *,
    fetched_at: Optional[str] = None,
    extra_tags: Optional[list[str]] = None,
) -> notes_mod.Note:
    """Build a schema-valid ``source`` note from a :class:`FetchResult`."""
    tags = ["source", _domain_tag(result.url)]
    for t in extra_tags or []:
        if t not in tags:
            tags.append(t)

    title = result.title or _title_from_url(result.url)
    body = _strip_leading_duplicate_h1(result.markdown, title)

    return notes_mod.new_note(
        "source",
        title,
        body=body,
        tags=tags,
        created=fetched_at,
        source=result.url,
        fetched=fetched_at or notes_mod.utc_now_iso(),
    )


def fetch(
    url: str,
    root: PathLike,
    *,
    engine: str = "auto",
    fetcher: Optional[Fetcher] = None,
    extra_tags: Optional[list[str]] = None,
    write: bool = True,
    overwrite: bool = False,
) -> tuple[notes_mod.Note, Optional[Path]]:
    """Fetch ``url`` and (optionally) write a ``source`` note into the vault.

    Returns ``(note, path)``; ``path`` is ``None`` when ``write`` is false.
    A custom ``fetcher`` overrides ``engine`` (used by tests).
    """
    fetch_fn = fetcher or resolve_fetcher(engine)
    result = fetch_fn(url)
    note = build_source_note(result, extra_tags=extra_tags)

    if not write:
        return note, None

    filename = notes_mod.slugify(f"{domain_of(url)}-{note.title}") or None
    path = notes_mod.write_note(note, root, filename=filename, overwrite=overwrite)
    return note, path
