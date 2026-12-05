"""Tests for brainstorm extraction (Phase 2, Task 14)."""

from __future__ import annotations

import json

from aos import brainstorm, notes, scaffold
from aos.cli import main


# A rambling memo mixing three distinct topics (2 sentences each), shuffled.
RAMBLE = (
    "A vector memory for agents would be powerful. "
    "A voice persona like Jarvis sounds fun. "
    "My sourdough bread needs more practice. "
    "The agents could query the vector store quickly. "
    "Each voice persona needs a distinct color. "
    "Baking sourdough bread on the weekends is relaxing. "
)


# --------------------------------------------------------------------------- #
# splitting
# --------------------------------------------------------------------------- #


def test_split_sentences_drops_short_fragments():
    text = "This is a real sentence. um. ok yes. Another proper sentence here."
    out = brainstorm.split_sentences(text, min_words=3)
    assert "This is a real sentence." in out
    assert "Another proper sentence here." in out
    assert "um." not in out


# --------------------------------------------------------------------------- #
# clustering
# --------------------------------------------------------------------------- #


def test_cluster_sentences_groups_by_shared_keywords():
    sentences = brainstorm.split_sentences(RAMBLE)
    clusters = brainstorm.cluster_sentences(sentences, min_shared=2)
    # Three topics -> three clusters, each with two sentences.
    assert len(clusters) == 3
    assert sorted(len(c) for c in clusters) == [2, 2, 2]


def test_extract_ideas_returns_three_distinct_ideas():
    ideas = brainstorm.extract_ideas(RAMBLE)
    assert len(ideas) == 3
    kw_union = {kw for idea in ideas for kw in idea.keywords}
    assert "vector" in kw_union
    assert "persona" in kw_union
    assert "sourdough" in kw_union
    # Each idea's title is non-empty and Title-Cased.
    for idea in ideas:
        assert idea.title and idea.title[0].isupper()
        assert idea.one_liner


def test_dedupe_removes_near_identical_sentences():
    text = (
        "A vector memory for agents would be powerful. "
        "A vector memory for agents is powerful. "  # near-duplicate
        "The agents query the vector store quickly."
    )
    ideas = brainstorm.extract_ideas(text)
    assert len(ideas) == 1
    # The duplicate sentence is dropped (2 unique sentences, not 3).
    assert len(ideas[0].sentences) == 2


# --------------------------------------------------------------------------- #
# notes + pipeline
# --------------------------------------------------------------------------- #


def test_idea_to_note_is_schema_valid():
    ideas = brainstorm.extract_ideas(RAMBLE)
    note = brainstorm.idea_to_note(ideas[0])
    assert note.type == "idea"
    assert note.extra["status"] == "raw"
    assert "brainstorm" in note.tags
    assert notes.validate_note(note) == []


def test_brainstorm_writes_idea_notes(tmp_path):
    scaffold.init_workspace(tmp_path)
    ideas, paths = brainstorm.brainstorm(RAMBLE, tmp_path)
    assert len(ideas) == 3
    assert len(paths) == 3
    for p in paths:
        assert p.parent == tmp_path / scaffold.AGENT_DIR / "Ideas"
        assert notes.validate_document(p.read_text(encoding="utf-8")) == []


def test_brainstorm_reads_from_file(tmp_path):
    scaffold.init_workspace(tmp_path)
    memo = tmp_path / "memo.txt"
    memo.write_text(RAMBLE, encoding="utf-8")
    ideas, _ = brainstorm.brainstorm(str(memo), tmp_path, write=False)
    assert len(ideas) == 3


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_brainstorm_dry_run(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    rc = main(["brainstorm", RAMBLE, str(tmp_path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "3 distinct idea" in out
    assert "dry run" in out
    # Nothing written.
    assert not list((tmp_path / scaffold.AGENT_DIR / "Ideas").glob("*.md"))


def test_cli_brainstorm_writes_and_json(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    rc = main(["brainstorm", RAMBLE, str(tmp_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["count"] == 3
    assert len(payload["written"]) == 3
    assert len(list((tmp_path / scaffold.AGENT_DIR / "Ideas").glob("*.md"))) == 3
