"""Idea & project loader: notes -> context objects (Phase 1, Task 5).

This module reads the Markdown notes written by :mod:`aos.notes` back into
structured, in-memory *context objects* that the rest of the system reasons
over. Each :class:`ContextObject` carries the note's frontmatter, body, a short
extracted summary, and a set of keywords.

Keyword extraction has two paths:

* a fast, deterministic, dependency-free heuristic (:func:`extract_keywords`)
  that is the default and needs no model or network, and
* an optional LLM path (:func:`extract_keywords_llm`) that routes through the
  configured head model (e2b) and falls back to the heuristic on any error.

Loading tolerates junk: files without a valid frontmatter ``type`` (READMEs,
stray notes) and anything under ``_templates`` / ``.obsidian`` are skipped.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from . import notes as notes_mod

PathLike = Union[str, Path]

# --------------------------------------------------------------------------- #
# Keyword extraction
# --------------------------------------------------------------------------- #

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*")

#: Common English function words filtered out of keyword candidates.
_STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are aren't as at be
    because been before being below between both but by can can't cannot could
    couldn't did didn't do does doesn't doing don't down during each few for
    from further had hadn't has hasn't have haven't having he he'd he'll he's
    her here here's hers herself him himself his how how's i i'd i'll i'm i've
    if in into is isn't it it's its itself let's me more most mustn't my myself
    no nor not of off on once only or other ought our ours ourselves out over
    own same shan't she she'd she'll she's should shouldn't so some such than
    that that's the their theirs them themselves then there there's these they
    they'd they'll they're they've this those through to too under until up
    very was wasn't we we'd we'll we're we've were weren't what what's when
    when's where where's which while who who's whom why why's with won't would
    wouldn't you you'd you'll you're you've your yours yourself yourselves
    also via using use used just get got make makes making like really quite
    """.split()
)

#: Boilerplate words from the built-in note templates -- filtered so template
#: scaffolding does not dominate a fresh note's keywords.
_TEMPLATE_STOPWORDS: frozenset[str] = frozenset(
    {
        "one-liner",
        "matters",
        "open",
        "questions",
        "next",
        "steps",
        "summary",
        "details",
        "sources",
        "findings",
        "key",
        "title",
        "why",
    }
)

_DEFAULT_STOPWORDS = _STOPWORDS | _TEMPLATE_STOPWORDS


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (letters/digits/apostrophes/hyphens)."""
    return [m.group(0).lower().strip("'-") for m in _WORD_RE.finditer(text or "")]


def extract_keywords(
    text: str,
    *,
    top_k: int = 10,
    min_len: int = 3,
    extra_stopwords: Optional[set[str]] = None,
) -> list[str]:
    """Extract up to ``top_k`` keywords from ``text`` by frequency.

    Deterministic: candidates are ranked by descending frequency, ties broken by
    first appearance. Stopwords, short tokens, and pure numbers are dropped.
    """
    stop = _DEFAULT_STOPWORDS
    if extra_stopwords:
        stop = stop | {w.lower() for w in extra_stopwords}

    counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    for idx, tok in enumerate(tokenize(text)):
        if len(tok) < min_len or tok in stop or tok.isdigit():
            continue
        counts[tok] += 1
        first_seen.setdefault(tok, idx)

    ranked = sorted(counts, key=lambda w: (-counts[w], first_seen[w]))
    return ranked[:top_k]


def extract_keywords_llm(
    text: str,
    router: Any,
    *,
    top_k: int = 10,
) -> list[str]:
    """Extract keywords using the configured head model, via ``router``.

    Best-effort: any failure (no backend, missing ``litellm``, malformed reply)
    falls back to :func:`extract_keywords`. Routes through the router's active
    head, which defaults to the small local e2b model.
    """
    prompt = (
        "Extract the most important keywords or short key phrases from the "
        "note below. Reply with ONLY a comma-separated list, lower-case, no "
        "commentary.\n\n"
        f"NOTE:\n{text.strip()[:4000]}\n"
    )
    try:
        result = router.chat(prompt)
        content = _extract_text(result.response)
        keywords = _parse_keyword_list(content)
        if keywords:
            return keywords[:top_k]
    except Exception:
        pass
    return extract_keywords(text, top_k=top_k)


def _extract_text(response: Any) -> str:
    """Pull the assistant text out of a litellm-style response (best effort)."""
    if isinstance(response, str):
        return response
    try:
        return response["choices"][0]["message"]["content"]  # dict-shaped
    except (KeyError, IndexError, TypeError):
        pass
    try:
        return response.choices[0].message.content  # object-shaped
    except (AttributeError, IndexError):
        return str(response)


def _parse_keyword_list(text: str) -> list[str]:
    raw = re.split(r"[,\n;]+", text or "")
    seen: list[str] = []
    for item in raw:
        kw = item.strip().strip("-*•").strip().lower()
        if kw and kw not in seen:
            seen.append(kw)
    return seen


# --------------------------------------------------------------------------- #
# Summary extraction
# --------------------------------------------------------------------------- #

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")


def extract_summary(body: str, *, max_len: int = 200) -> str:
    """Return a short summary for a note body.

    Prefers the first non-empty line under a ``One-liner``/``Summary`` heading;
    otherwise the first non-heading, non-empty paragraph line. Truncated to
    ``max_len`` characters.
    """
    lines = (body or "").splitlines()

    def _clean(line: str) -> str:
        return line.strip().lstrip("-*>").strip()

    # 1. Look for a One-liner / Summary section.
    for i, line in enumerate(lines):
        m = _HEADING_RE.match(line)
        if m and m.group(1).strip().lower() in ("one-liner", "summary", "one liner"):
            for follow in lines[i + 1 :]:
                if _HEADING_RE.match(follow):
                    break
                if follow.strip():
                    return _truncate(_clean(follow), max_len)
            break

    # 2. First non-heading, non-empty line.
    for line in lines:
        if _HEADING_RE.match(line):
            continue
        if line.strip():
            return _truncate(_clean(line), max_len)

    return ""


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


# --------------------------------------------------------------------------- #
# Context objects
# --------------------------------------------------------------------------- #


@dataclass
class ContextObject:
    """A note loaded into a structured context object."""

    source_path: Path
    type: str
    title: str
    tags: list[str] = field(default_factory=list)
    created: str = ""
    context_hash: str = ""
    body: str = ""
    keywords: list[str] = field(default_factory=list)
    summary: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> Optional[str]:
        return self.extra.get("status")

    def to_dict(self, root: Optional[PathLike] = None) -> dict:
        path_str = str(self.source_path)
        if root is not None:
            try:
                path_str = str(self.source_path.relative_to(Path(root)))
            except ValueError:
                pass
        return {
            "type": self.type,
            "title": self.title,
            "status": self.status,
            "tags": list(self.tags),
            "created": self.created,
            "keywords": list(self.keywords),
            "summary": self.summary,
            "context_hash": self.context_hash,
            "path": path_str,
        }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

_SKIP_PARTS = {"_templates", ".obsidian", "_attachments"}


def load_note(
    path: PathLike,
    *,
    router: Any = None,
    top_k: int = 10,
) -> ContextObject:
    """Parse a single note file into a :class:`ContextObject`.

    When ``router`` is supplied, keywords are extracted via the LLM path
    (falling back to the heuristic on error); otherwise the heuristic is used.
    """
    path = Path(path)
    note = notes_mod.parse(path.read_text(encoding="utf-8"))
    content = f"{note.title}\n\n{note.body}"

    if router is not None:
        keywords = extract_keywords_llm(content, router, top_k=top_k)
    else:
        keywords = extract_keywords(content, top_k=top_k)

    return ContextObject(
        source_path=path,
        type=note.type,
        title=note.title,
        tags=list(note.tags),
        created=note.created,
        context_hash=note.context_hash,
        body=note.body,
        keywords=keywords,
        summary=extract_summary(note.body),
        extra=dict(note.extra),
    )


def _dirs_for_types(root: Path, note_types: Optional[list[str]]) -> set[Path]:
    if note_types is None:
        rels = set(notes_mod.TYPE_DIRS.values())
    else:
        rels = {
            notes_mod.TYPE_DIRS.get(t, notes_mod.DEFAULT_TYPE_DIR) for t in note_types
        }
    return {root / rel for rel in rels}


def load_notes(
    root: PathLike,
    note_types: Optional[list[str]] = None,
    *,
    router: Any = None,
    top_k: int = 10,
) -> list[ContextObject]:
    """Load context objects from the vault, optionally filtered by ``note_types``.

    Files that fail to parse, carry no ``type``, or live under template/config
    folders are silently skipped. Results are sorted by ``created`` descending
    (newest first), then title.
    """
    root = Path(root)
    objects: list[ContextObject] = []
    seen: set[Path] = set()

    for directory in _dirs_for_types(root, note_types):
        if not directory.is_dir():
            continue
        for md in directory.rglob("*.md"):
            if md in seen or _SKIP_PARTS & set(md.parts):
                continue
            seen.add(md)
            try:
                obj = load_note(md, router=router, top_k=top_k)
            except Exception:
                continue
            if not obj.type:
                continue
            if note_types is not None and obj.type not in note_types:
                continue
            objects.append(obj)

    objects.sort(key=lambda o: (o.created, o.title), reverse=True)
    return objects


def load_ideas(root: PathLike, **kw: Any) -> list[ContextObject]:
    """Load all idea notes as context objects."""
    return load_notes(root, ["idea"], **kw)


def load_projects(root: PathLike, **kw: Any) -> list[ContextObject]:
    """Load all project notes as context objects."""
    return load_notes(root, ["project"], **kw)
