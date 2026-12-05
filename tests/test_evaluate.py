"""Tests for the idea-to-intel evaluation engine (Phase 1, Task 11)."""

from __future__ import annotations

import json

from aos import evaluate, indexer, notes, scaffold
from aos.cli import main
from aos.embeddings import HashingEmbedder
from aos.vectorstore import JsonVectorStore


# --------------------------------------------------------------------------- #
# judgment parsing + heuristic judge
# --------------------------------------------------------------------------- #


def test_parse_judgment_extracts_score_and_why():
    assert evaluate._parse_judgment("SCORE: 8 | WHY: strong overlap") == (
        8.0,
        "strong overlap",
    )
    assert evaluate._parse_judgment("score: 3.5 why: meh") == (3.5, "meh")
    assert evaluate._parse_judgment("no structure here") is None
    # Clamped to 0-10.
    assert evaluate._parse_judgment("SCORE: 42 | WHY: x")[0] == 10.0


def test_heuristic_judge_rewards_keyword_overlap():
    cand_related = evaluate.Candidate(
        note_title="Vector database for agents",
        note_path="a.md",
        note_type="idea",
        similarity=0.8,
        snippet="Vector database embeddings power agent memory.",
    )
    cand_unrelated = evaluate.Candidate(
        note_title="Sourdough bread",
        note_path="b.md",
        note_type="idea",
        similarity=0.0,
        snippet="Flour, water, salt, and time.",
    )
    idea = "a vector database that gives agents long-term memory"
    j_related = evaluate.heuristic_judge(idea, cand_related)
    j_unrelated = evaluate.heuristic_judge(idea, cand_unrelated)
    assert j_related.relevance > j_unrelated.relevance
    assert "vector" in j_related.why.lower() or "agent" in j_related.why.lower()


def test_make_llm_judge_parses_router_reply_and_falls_back():
    class GoodRouter:
        def set_head(self, name):
            return None

        def chat(self, prompt):
            class R:
                response = "SCORE: 9 | WHY: directly on point"

            return R()

    cand = evaluate.Candidate("T", "a.md", "idea", 0.5, "snippet")
    judge = evaluate.make_llm_judge(GoodRouter())
    j = judge("idea", cand)
    assert j.relevance == 9.0
    assert "on point" in j.why

    class BoomRouter:
        def set_head(self, name):
            return None

        def chat(self, prompt):
            raise RuntimeError("down")

    judge2 = evaluate.make_llm_judge(BoomRouter())
    j2 = judge2("idea", cand)
    assert j2.model == "heuristic"  # fell back


# --------------------------------------------------------------------------- #
# integration: gather + evaluate over a real index
# --------------------------------------------------------------------------- #


def _seed_and_index(tmp_path):
    scaffold.init_workspace(tmp_path)
    notes.write_note(
        notes.new_note(
            "idea",
            "Durable vector memory for agents",
            body="Store agent memories as embeddings in a vector database for recall.",
            status="raw",
        ),
        tmp_path,
    )
    notes.write_note(
        notes.new_note(
            "idea",
            "Sourdough baking schedule",
            body="Feed starter, fold dough, proof overnight, bake with steam.",
            status="raw",
        ),
        tmp_path,
    )
    emb = HashingEmbedder(dim=256)
    store = JsonVectorStore(tmp_path / "data" / "lancedb" / "index.json")
    indexer.index_workspace(tmp_path, emb, store)
    return emb, store


def test_gather_candidates_groups_by_note(tmp_path):
    emb, store = _seed_and_index(tmp_path)
    cands = evaluate.gather_candidates(
        "vector memory embeddings for agents", emb, store, k=5
    )
    paths = [c.note_path for c in cands]
    assert len(paths) == len(set(paths))  # one candidate per note


def test_evaluate_idea_ranks_relevant_note_first(tmp_path):
    emb, store = _seed_and_index(tmp_path)
    report = evaluate.evaluate_idea(
        "a vector database for durable agent memory", emb, store, k=5
    )
    assert report.items
    assert "vector memory" in report.items[0].candidate.note_title.lower()
    # Combined score ordering is monotonic non-increasing.
    combos = [it.combined for it in report.items]
    assert combos == sorted(combos, reverse=True)


def test_report_markdown_and_dict(tmp_path):
    emb, store = _seed_and_index(tmp_path)
    report = evaluate.evaluate_idea("agent memory", emb, store, k=3)
    md = report.to_markdown(tmp_path)
    assert "What helps this idea" in md
    d = report.to_dict(tmp_path)
    assert d["idea"] == "agent memory"
    assert d["count"] == len(report.items)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_evaluate_json_and_save(tmp_path, capsys):
    _seed_and_index(tmp_path)

    rc = main([
        "evaluate", "durable memory for agents", str(tmp_path),
        "--embedder", "hash", "--store", "json", "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["idea"] == "durable memory for agents"
    assert payload["items"]
    assert payload["judge"] == "heuristic"

    rc = main([
        "evaluate", "durable memory for agents", str(tmp_path),
        "--embedder", "hash", "--store", "json", "--save",
    ])
    assert rc == 0
    reports = list((tmp_path / scaffold.AGENT_DIR / "Reports").glob("*.md"))
    assert any("Evaluation" in p.read_text(encoding="utf-8") for p in reports)


def test_cli_evaluate_requires_index(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    rc = main(["evaluate", "x", str(tmp_path), "--embedder", "hash", "--store", "json"])
    assert rc == 1
    assert "index is empty" in capsys.readouterr().out
