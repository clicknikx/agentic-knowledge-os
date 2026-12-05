"""Vector stores for the semantic index (Phase 1, Task 9).

Two backends behind one interface:

* :class:`JsonVectorStore` -- a pure-Python, dependency-free store that persists
  records (vectors + metadata) to a JSON file and does brute-force cosine
  search. Perfect for a personal vault and always available.
* :class:`LanceDBStore` -- a thin wrapper over `lancedb` (lazy import, the
  ``vector`` extra) for larger corpora.

Both record the embedder id + vector dimension so a query embedded with a
different model is rejected with a clear error instead of returning nonsense.
:func:`resolve_store` returns LanceDB when available and requested, else JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from .embeddings import cosine

PathLike = Union[str, Path]

STORE_VERSION = 1


@dataclass
class Record:
    """One indexed chunk: its text, source note metadata, and vector."""

    id: str
    note_path: str
    note_title: str
    note_type: str
    chunk_index: int
    text: str
    context_hash: str
    vector: list[float] = field(default_factory=list)

    def without_vector(self) -> dict:
        d = asdict(self)
        d.pop("vector", None)
        return d


@dataclass
class SearchHit:
    """A search result: the matching record and its similarity score."""

    record: Record
    score: float

    def to_dict(self) -> dict:
        return {"score": round(self.score, 4), **self.record.without_vector()}


class BaseVectorStore:
    """Shared metadata/validation logic for vector stores."""

    def __init__(self) -> None:
        self.embedder_id: Optional[str] = None
        self.dimension: Optional[int] = None

    def set_embedder(self, embedder_id: str, dimension: int) -> None:
        self.embedder_id = embedder_id
        self.dimension = dimension

    def _check_query(self, vector: list[float]) -> None:
        if self.dimension is not None and len(vector) != self.dimension:
            raise ValueError(
                f"query dimension {len(vector)} != index dimension "
                f"{self.dimension}; re-run `aos index --rebuild` with the same "
                "embedder"
            )


class JsonVectorStore(BaseVectorStore):
    """Brute-force cosine store persisted as a single JSON file."""

    def __init__(self, path: PathLike) -> None:
        super().__init__()
        self.path = Path(path)
        self.records: list[Record] = []
        self._load()

    # -- persistence ------------------------------------------------------- #

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        self.embedder_id = data.get("embedder_id")
        self.dimension = data.get("dimension")
        self.records = [Record(**r) for r in data.get("records", [])]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "store_version": STORE_VERSION,
            "embedder_id": self.embedder_id,
            "dimension": self.dimension,
            "records": [asdict(r) for r in self.records],
        }
        self.path.write_text(json.dumps(payload), encoding="utf-8")

    # -- mutations --------------------------------------------------------- #

    def clear(self) -> None:
        self.records = []
        self.save()

    def add(self, records: list[Record]) -> None:
        self.records.extend(records)
        self.save()

    def remove_note(self, note_path: str) -> int:
        before = len(self.records)
        self.records = [r for r in self.records if r.note_path != note_path]
        removed = before - len(self.records)
        if removed:
            self.save()
        return removed

    # -- queries ----------------------------------------------------------- #

    def count(self) -> int:
        return len(self.records)

    def note_hashes(self) -> dict[str, str]:
        """Map ``note_path -> context_hash`` for incremental indexing."""
        return {r.note_path: r.context_hash for r in self.records}

    def search(self, vector: list[float], k: int = 5) -> list[SearchHit]:
        self._check_query(vector)
        scored = [SearchHit(r, cosine(vector, r.vector)) for r in self.records]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]


class LanceDBStore(BaseVectorStore):  # pragma: no cover - requires lancedb
    """LanceDB-backed store (lazy import; requires the ``vector`` extra)."""

    TABLE = "notes"

    def __init__(self, path: PathLike) -> None:
        super().__init__()
        try:
            import lancedb
        except ImportError as exc:
            raise RuntimeError(
                'lancedb not installed; install with pip install -e ".[vector]" '
                "or use the json store"
            ) from exc
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(self.path))
        self._meta_path = self.path / "_aos_meta.json"
        self._load_meta()

    def _load_meta(self) -> None:
        if self._meta_path.is_file():
            data = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self.embedder_id = data.get("embedder_id")
            self.dimension = data.get("dimension")

    def set_embedder(self, embedder_id: str, dimension: int) -> None:
        super().set_embedder(embedder_id, dimension)
        self._meta_path.write_text(
            json.dumps({"embedder_id": embedder_id, "dimension": dimension}),
            encoding="utf-8",
        )

    def _table(self):
        if self.TABLE in self._db.table_names():
            return self._db.open_table(self.TABLE)
        return None

    def clear(self) -> None:
        if self.TABLE in self._db.table_names():
            self._db.drop_table(self.TABLE)

    def add(self, records: list[Record]) -> None:
        rows = [asdict(r) for r in records]
        table = self._table()
        if table is None:
            self._db.create_table(self.TABLE, data=rows)
        else:
            table.add(rows)

    def remove_note(self, note_path: str) -> int:
        table = self._table()
        if table is None:
            return 0
        safe = note_path.replace("'", "''")
        table.delete(f"note_path = '{safe}'")
        return 0

    def count(self) -> int:
        table = self._table()
        return table.count_rows() if table is not None else 0

    def note_hashes(self) -> dict[str, str]:
        table = self._table()
        if table is None:
            return {}
        rows = table.to_pandas()[["note_path", "context_hash"]].to_dict("records")
        return {r["note_path"]: r["context_hash"] for r in rows}

    def search(self, vector: list[float], k: int = 5) -> list[SearchHit]:
        self._check_query(vector)
        table = self._table()
        if table is None:
            return []
        rows = table.search(vector).limit(k).to_list()
        hits: list[SearchHit] = []
        for row in rows:
            distance = row.pop("_distance", None)
            row.pop("vector", None)
            score = 1.0 / (1.0 + distance) if distance is not None else 0.0
            hits.append(SearchHit(Record(vector=[], **row), score))
        return hits


def resolve_store(path: PathLike, kind: str = "auto") -> BaseVectorStore:
    """Resolve a store by ``kind`` ('auto' | 'json' | 'lancedb').

    ``auto`` uses LanceDB when importable, else the JSON store.
    """
    path = Path(path)
    if kind == "json":
        return JsonVectorStore(path / "index.json")
    if kind == "lancedb":
        return LanceDBStore(path / "lancedb")
    # auto
    try:
        import lancedb  # noqa: F401

        return LanceDBStore(path / "lancedb")  # pragma: no cover
    except ImportError:
        return JsonVectorStore(path / "index.json")
