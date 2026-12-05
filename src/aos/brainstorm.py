"""Brainstorm extraction (Phase 2, Task 14).

`aos brainstorm <ramble>` turns a stream-of-consciousness memo or transcript
into a clean list of *distinct* idea notes:

    raw text -> sentences -> cluster by shared vocabulary -> dedupe -> idea notes

Clustering is a deterministic, dependency-free union-find over sentences that
share enough keywords, so the same ramble always yields the same ideas -- no
model or network required. Near-duplicate sentences within an idea are dropped.
Each surviving cluster becomes one idea note with a synthesized title.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

from . import loader as loader_mod
from . import notes as notes_mod

PathLike = Union[str, Path]

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_TEXT_EXTS = {".txt", ".srt", ".vtt", ".md"}


# --------------------------------------------------------------------------- #
# Sentence splitting
# --------------------------------------------------------------------------- #


def split_sentences(text: str, *, min_words: int = 3) -> list[str]:
    """Split ``text`` into trimmed sentences, dropping very short fragments."""
    sentences: list[str] = []
    for raw in _SENT_SPLIT.split(text or ""):
        s = raw.strip()
        if not s:
            continue
        if len(s.split()) < min_words:
            continue
        sentences.append(s)
    return sentences


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _connected(kw_a: set, kw_b: set, *, min_shared: int, min_jaccard: float) -> bool:
    shared = kw_a & kw_b
    if not shared:
        return False
    if len(shared) >= min_shared:
        return True
    union = kw_a | kw_b
    jaccard = len(shared) / len(union) if union else 0.0
    return jaccard >= min_jaccard


def cluster_sentences(
    sentences: list[str],
    *,
    top_k: int = 8,
    min_shared: int = 2,
    min_jaccard: float = 0.34,
) -> list[list[int]]:
    """Group sentence indices into clusters by shared keywords (union-find).

    Two sentences join the same cluster when they share ``min_shared`` keywords,
    or their keyword-set Jaccard similarity meets ``min_jaccard``. Order of first
    appearance is preserved across and within clusters.
    """
    kwsets = [set(loader_mod.extract_keywords(s, top_k=top_k)) for s in sentences]
    uf = _UnionFind(len(sentences))

    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            if _connected(
                kwsets[i], kwsets[j], min_shared=min_shared, min_jaccard=min_jaccard
            ):
                uf.union(i, j)

    groups: dict[int, list[int]] = {}
    for idx in range(len(sentences)):
        groups.setdefault(uf.find(idx), []).append(idx)

    # Preserve first-appearance order of clusters.
    ordered = sorted(groups.values(), key=lambda g: g[0])
    return ordered


def _dedupe_sentences(sentences: list[str], *, threshold: float = 0.85) -> list[str]:
    """Drop sentences that are near-duplicates (keyword Jaccard) of earlier ones."""
    kept: list[str] = []
    kept_kw: list[set] = []
    for s in sentences:
        kw = set(loader_mod.extract_keywords(s, top_k=10))
        dup = False
        for prev in kept_kw:
            union = kw | prev
            if union and len(kw & prev) / len(union) >= threshold:
                dup = True
                break
        if not dup:
            kept.append(s)
            kept_kw.append(kw)
    return kept


# --------------------------------------------------------------------------- #
# Idea synthesis
# --------------------------------------------------------------------------- #


@dataclass
class IdeaCluster:
    """A distinct idea extracted from the ramble."""

    title: str
    one_liner: str
    sentences: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "one_liner": self.one_liner,
            "keywords": self.keywords,
            "sentences": self.sentences,
        }


def _synthesize_title(sentences: list[str]) -> tuple[str, list[str]]:
    """Build a Title-Case title + keyword list for a cluster of sentences."""
    counts: Counter[str] = Counter()
    order: dict[str, int] = {}
    for s in sentences:
        for i, kw in enumerate(loader_mod.extract_keywords(s, top_k=8)):
            counts[kw] += 1
            order.setdefault(kw, len(order))
    ranked = sorted(counts, key=lambda w: (-counts[w], order[w]))
    top = ranked[:4]
    if top:
        title = " ".join(w.capitalize() for w in top)
    else:
        title = " ".join(sentences[0].split()[:6]) if sentences else "Untitled idea"
    return title, ranked[:8]


def extract_ideas(
    text: str,
    *,
    min_shared: int = 2,
    min_jaccard: float = 0.34,
    min_words: int = 3,
) -> list[IdeaCluster]:
    """Extract distinct :class:`IdeaCluster` objects from raw ``text``."""
    sentences = split_sentences(text, min_words=min_words)
    if not sentences:
        return []

    clusters = cluster_sentences(
        sentences, min_shared=min_shared, min_jaccard=min_jaccard
    )

    ideas: list[IdeaCluster] = []
    for group in clusters:
        group_sentences = _dedupe_sentences([sentences[i] for i in group])
        title, keywords = _synthesize_title(group_sentences)
        if not keywords and len(group_sentences) == 1 and len(group_sentences[0].split()) < 5:
            continue  # skip trivial keyword-less fragments
        one_liner = max(group_sentences, key=len) if group_sentences else title
        ideas.append(
            IdeaCluster(
                title=title,
                one_liner=one_liner,
                sentences=group_sentences,
                keywords=keywords,
            )
        )

    # Biggest ideas first; ties keep first appearance.
    ideas.sort(key=lambda c: len(c.sentences), reverse=True)
    return ideas


# --------------------------------------------------------------------------- #
# Notes + pipeline
# --------------------------------------------------------------------------- #


def idea_to_note(cluster: IdeaCluster) -> notes_mod.Note:
    """Build a schema-valid ``idea`` note from a cluster."""
    lines = ["## One-liner", "", cluster.one_liner, ""]
    if len(cluster.sentences) > 1:
        lines.append("## Points")
        lines.append("")
        for s in cluster.sentences:
            lines.append(f"- {s}")
        lines.append("")
    body = "\n".join(lines).strip()
    return notes_mod.new_note(
        "idea",
        cluster.title,
        body=body,
        status="raw",
        tags=["brainstorm"],
    )


def _read_source(source: str) -> str:
    """Return raw text for ``source`` (a file path or literal text)."""
    path = Path(source)
    try:
        is_file = path.is_file()
    except OSError:
        is_file = False
    if is_file:
        if path.suffix.lower() in (".srt", ".vtt"):
            from . import media as media_mod

            return media_mod.read_transcript_file(path).text
        return path.read_text(encoding="utf-8-sig", errors="replace")
    return source


def brainstorm(
    source: str,
    root: PathLike,
    *,
    min_shared: int = 2,
    min_jaccard: float = 0.34,
    write: bool = True,
) -> tuple[list[IdeaCluster], list[Path]]:
    """Extract ideas from ``source`` and optionally write idea notes.

    Returns ``(ideas, paths)``; ``paths`` is empty when ``write`` is false.
    """
    text = _read_source(source)
    ideas = extract_ideas(text, min_shared=min_shared, min_jaccard=min_jaccard)

    paths: list[Path] = []
    if write:
        for idea in ideas:
            note = idea_to_note(idea)
            paths.append(notes_mod.write_note(note, root))
    return ideas, paths
