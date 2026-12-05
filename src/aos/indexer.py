"""Semantic indexing + search over the vault (Phase 1, Task 9).

Ties the loader, embedder, and vector store together:

* :func:`chunk_text` splits a note into overlapping, paragraph-aware chunks.
* :func:`index_workspace` loads notes, embeds their chunks, and stores them --
  incrementally, skipping notes whose ``context_hash`` is unchanged.
* :func:`semantic_search` embeds a query and returns the nearest chunks.

The store lives under ``data/lancedb`` by convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from . import loader as loader_mod
from .vectorstore import BaseVectorStore, Record, SearchHit

PathLike = Union[str, Path]

DEFAULT_INDEX_SUBDIR = "data/lancedb"


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #


def chunk_text(
    text: str, *, size: int = 800, overlap: int = 150
) -> list[str]:
    """Split ``text`` into overlapping chunks of roughly ``size`` characters.

    Splits on blank-line paragraph boundaries first, packing paragraphs into
    chunks up to ``size``. Oversized paragraphs are hard-split with ``overlap``
    characters carried between pieces.
    """
    text = (text or "").strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for para in paragraphs:
        if len(para) > size:
            flush()
            start = 0
            while start < len(para):
                chunks.append(para[start : start + size].strip())
                start += max(size - overlap, 1)
            continue
        if not current:
            current = para
        elif len(current) + 2 + len(para) <= size:
            current = f"{current}\n\n{para}"
        else:
            flush()
            current = para
    flush()
    return [c for c in chunks if c]


# --------------------------------------------------------------------------- #
# Indexing
# --------------------------------------------------------------------------- #


@dataclass
class IndexStats:
    """Summary of an :func:`index_workspace` run."""

    notes_seen: int = 0
    notes_indexed: int = 0
    notes_skipped: int = 0
    chunks_added: int = 0
    total_chunks: int = 0
    embedder: str = ""

    def as_dict(self) -> dict:
        return {
            "notes_seen": self.notes_seen,
            "notes_indexed": self.notes_indexed,
            "notes_skipped": self.notes_skipped,
            "chunks_added": self.chunks_added,
            "total_chunks": self.total_chunks,
            "embedder": self.embedder,
        }


def _records_for_note(
    obj: loader_mod.ContextObject,
    embedder: Any,
    *,
    size: int,
    overlap: int,
) -> list[Record]:
    content = f"{obj.title}\n\n{obj.body}".strip()
    chunks = chunk_text(content, size=size, overlap=overlap) or [obj.title]
    vectors = embedder.embed(chunks)
    rel = str(obj.source_path)
    records: list[Record] = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        records.append(
            Record(
                id=f"{obj.context_hash[:12]}-{i}",
                note_path=rel,
                note_title=obj.title,
                note_type=obj.type,
                chunk_index=i,
                text=chunk,
                context_hash=obj.context_hash,
                vector=list(vector),
            )
        )
    return records


def index_workspace(
    root: PathLike,
    embedder: Any,
    store: BaseVectorStore,
    *,
    note_types: Optional[list[str]] = None,
    rebuild: bool = False,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> IndexStats:
    """Index every note under ``root`` into ``store`` using ``embedder``.

    Incremental by default: a note whose ``context_hash`` already matches the
    stored value is skipped. ``rebuild`` clears the store first.
    """
    stats = IndexStats(embedder=getattr(embedder, "model_id", embedder.kind))

    if rebuild:
        store.clear()

    # Probe dimension once and record it on the store.
    probe = embedder.embed(["dimension probe"])[0]
    store.set_embedder(getattr(embedder, "model_id", embedder.kind), len(probe))

    existing = store.note_hashes()
    objects = loader_mod.load_notes(root, note_types)
    stats.notes_seen = len(objects)

    new_records: list[Record] = []
    for obj in objects:
        rel = str(obj.source_path)
        if not rebuild and existing.get(rel) == obj.context_hash:
            stats.notes_skipped += 1
            continue
        if not rebuild and rel in existing:
            store.remove_note(rel)  # content changed -> replace
        records = _records_for_note(
            obj, embedder, size=chunk_size, overlap=chunk_overlap
        )
        new_records.extend(records)
        stats.notes_indexed += 1
        stats.chunks_added += len(records)

    if new_records:
        store.add(new_records)

    stats.total_chunks = store.count()
    return stats


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #


@dataclass
class QueryResult:
    """The outcome of a semantic search."""

    query: str
    hits: list[SearchHit] = field(default_factory=list)

    def to_dict(self, root: Optional[PathLike] = None) -> dict:
        out = []
        for hit in self.hits:
            d = hit.to_dict()
            if root is not None:
                try:
                    d["note_path"] = str(Path(d["note_path"]).relative_to(Path(root)))
                except ValueError:
                    pass
            out.append(d)
        return {"query": self.query, "count": len(out), "hits": out}


def semantic_search(
    query: str,
    embedder: Any,
    store: BaseVectorStore,
    *,
    k: int = 5,
) -> QueryResult:
    """Embed ``query`` and return the ``k`` most similar chunks from ``store``."""
    vector = embedder.embed([query])[0]
    hits = store.search(vector, k=k)
    return QueryResult(query=query, hits=hits)


def index_dir(root: PathLike) -> Path:
    """The conventional on-disk location of the vector index for ``root``."""
    return Path(root) / DEFAULT_INDEX_SUBDIR
