"""Tests for embeddings + vector store + semantic index (Phase 1, Task 9).

All offline: uses the deterministic HashingEmbedder and the JSON store.
"""

from __future__ import annotations

import json

from aos import indexer, notes, scaffold
from aos.cli import main
from aos.embeddings import HashingEmbedder, OllamaEmbedder, cosine, resolve_embedder
from aos.vectorstore import JsonVectorStore, Record


# --------------------------------------------------------------------------- #
# embeddings
# --------------------------------------------------------------------------- #


def test_hashing_embedder_deterministic_and_normalized():
    emb = HashingEmbedder(dim=64)
    a1 = emb.embed(["vector search database"])[0]
    a2 = emb.embed(["vector search database"])[0]
    assert a1 == a2
    assert len(a1) == 64
    # roughly unit length
    assert abs(sum(x * x for x in a1) - 1.0) < 1e-6


def test_hashing_embedder_similar_texts_closer_than_unrelated():
    emb = HashingEmbedder(dim=256)
    q = emb.embed(["local first vector database for agents"])[0]
    close = emb.embed(["a vector database built for local agents"])[0]
    far = emb.embed(["baking sourdough bread at home"])[0]
    assert cosine(q, close) > cosine(q, far)


def test_cosine_dimension_mismatch_raises():
    import pytest

    with pytest.raises(ValueError):
        cosine([1.0, 0.0], [1.0, 0.0, 0.0])


def test_resolve_embedder_hash_and_auto_fallback():
    assert isinstance(resolve_embedder(kind="hash"), HashingEmbedder)

    # auto with an ollama http that always fails -> falls back to hashing.
    def boom_http(*a, **k):
        raise RuntimeError("no ollama")

    emb = resolve_embedder(kind="auto", http=boom_http)
    assert isinstance(emb, HashingEmbedder)


def test_ollama_embedder_parses_embedding():
    def fake_http(url, **kwargs):
        assert url.endswith("/api/embeddings")
        return {"embedding": [0.1, 0.2, 0.3]}

    emb = OllamaEmbedder(http=fake_http)
    vec = emb.embed(["hello"])[0]
    assert vec == [0.1, 0.2, 0.3]
    assert emb.dimension == 3


# --------------------------------------------------------------------------- #
# vector store
# --------------------------------------------------------------------------- #


def _rec(id_, text, vector, note_path="n.md", ch="a" * 64):
    return Record(
        id=id_,
        note_path=note_path,
        note_title="N",
        note_type="note",
        chunk_index=0,
        text=text,
        context_hash=ch,
        vector=vector,
    )


def test_json_store_roundtrip_and_search(tmp_path):
    store = JsonVectorStore(tmp_path / "index.json")
    store.set_embedder("hash-4", 4)
    store.add([
        _rec("1", "alpha", [1.0, 0.0, 0.0, 0.0]),
        _rec("2", "beta", [0.0, 1.0, 0.0, 0.0]),
    ])
    assert store.count() == 2

    # Reload from disk keeps records + metadata.
    reloaded = JsonVectorStore(tmp_path / "index.json")
    assert reloaded.count() == 2
    assert reloaded.dimension == 4

    hits = reloaded.search([0.9, 0.1, 0.0, 0.0], k=1)
    assert hits[0].record.id == "1"


def test_json_store_dimension_mismatch_raises(tmp_path):
    import pytest

    store = JsonVectorStore(tmp_path / "index.json")
    store.set_embedder("hash-4", 4)
    store.add([_rec("1", "x", [1.0, 0.0, 0.0, 0.0])])
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], k=1)


def test_json_store_remove_note(tmp_path):
    store = JsonVectorStore(tmp_path / "index.json")
    store.add([
        _rec("1", "x", [1.0, 0.0], note_path="a.md"),
        _rec("2", "y", [0.0, 1.0], note_path="b.md"),
    ])
    assert store.remove_note("a.md") == 1
    assert store.count() == 1
    assert store.note_hashes() == {"b.md": "a" * 64}


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #


def test_chunk_text_packs_paragraphs():
    text = "para one." + "\n\n" + "para two." + "\n\n" + "para three."
    chunks = indexer.chunk_text(text, size=25, overlap=5)
    assert len(chunks) >= 2
    assert all(c.strip() for c in chunks)


def test_chunk_text_hard_splits_long_paragraph():
    text = "x" * 2000
    chunks = indexer.chunk_text(text, size=500, overlap=50)
    assert len(chunks) >= 4


def test_chunk_text_empty():
    assert indexer.chunk_text("") == []


# --------------------------------------------------------------------------- #
# indexing + search integration
# --------------------------------------------------------------------------- #


def _seed_vault(tmp_path):
    scaffold.init_workspace(tmp_path)
    notes.write_note(
        notes.new_note(
            "idea",
            "Vector memory for agents",
            body="Give agents durable vector memory using embeddings and LanceDB.",
            status="raw",
        ),
        tmp_path,
    )
    notes.write_note(
        notes.new_note(
            "idea",
            "Sourdough baking notes",
            body="Feed the starter, fold the dough, bake at high heat.",
            status="raw",
        ),
        tmp_path,
    )


def test_index_workspace_and_incremental(tmp_path):
    _seed_vault(tmp_path)
    emb = HashingEmbedder(dim=256)
    store = JsonVectorStore(tmp_path / "data" / "lancedb" / "index.json")

    stats = indexer.index_workspace(tmp_path, emb, store)
    # 2 seeded ideas + the scaffold's auto-generated Master Index note.
    assert stats.notes_seen == 3
    assert stats.notes_indexed == 3
    assert stats.chunks_added >= 3

    # Second run is fully incremental: nothing changed -> all skipped.
    stats2 = indexer.index_workspace(tmp_path, emb, store)
    assert stats2.notes_indexed == 0
    assert stats2.notes_skipped == 3


def test_semantic_search_ranks_relevant_note_first(tmp_path):
    _seed_vault(tmp_path)
    emb = HashingEmbedder(dim=256)
    store = JsonVectorStore(tmp_path / "data" / "lancedb" / "index.json")
    indexer.index_workspace(tmp_path, emb, store)

    result = indexer.semantic_search(
        "vector database embeddings for agents", emb, store, k=2
    )
    assert result.hits
    assert "Vector memory" in result.hits[0].record.note_title


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_index_then_ask(tmp_path, capsys):
    _seed_vault(tmp_path)

    rc = main(["index", str(tmp_path), "--embedder", "hash", "--store", "json"])
    assert rc == 0
    assert "notes indexed" in capsys.readouterr().out

    rc = main([
        "ask", "durable memory for agents", str(tmp_path),
        "--embedder", "hash", "--store", "json", "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] >= 1
    assert "Vector memory" in payload["hits"][0]["note_title"]


def test_cli_ask_empty_index(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    rc = main(["ask", "anything", str(tmp_path), "--embedder", "hash", "--store", "json"])
    assert rc == 1
    assert "index is empty" in capsys.readouterr().out
