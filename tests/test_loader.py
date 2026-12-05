"""Tests for the idea/project loader + keyword extraction (Phase 1, Task 5)."""

from __future__ import annotations

import json

from aos import loader, notes, scaffold
from aos.cli import main


# --------------------------------------------------------------------------- #
# keyword extraction (heuristic)
# --------------------------------------------------------------------------- #


def test_extract_keywords_ranks_by_frequency_and_drops_stopwords():
    text = (
        "Kafka streams power the pipeline. The pipeline ingests events and the "
        "pipeline scales. Kafka is fast."
    )
    kws = loader.extract_keywords(text, top_k=5)
    # 'pipeline' (x3) then 'kafka' (x2) lead; stopwords like 'the'/'and' excluded.
    assert kws[0] == "pipeline"
    assert "kafka" in kws
    assert "the" not in kws and "and" not in kws


def test_extract_keywords_is_deterministic():
    text = "alpha beta alpha gamma beta alpha delta"
    assert loader.extract_keywords(text, top_k=3) == loader.extract_keywords(
        text, top_k=3
    )
    # alpha(3) > beta(2) > gamma/delta(1, gamma first)
    assert loader.extract_keywords(text, top_k=3) == ["alpha", "beta", "gamma"]


def test_extract_keywords_drops_short_and_numeric():
    kws = loader.extract_keywords("ai ml 2024 42 orchestration orchestration", top_k=5)
    assert "42" not in kws and "2024" not in kws
    assert "ai" not in kws  # length < 3
    assert "orchestration" in kws


def test_llm_keywords_fall_back_to_heuristic_on_error():
    class BoomRouter:
        def chat(self, *_a, **_k):
            raise RuntimeError("no backend")

    text = "vector search vector database embeddings vector"
    kws = loader.extract_keywords_llm(text, BoomRouter(), top_k=3)
    assert kws[0] == "vector"  # heuristic result


def test_llm_keywords_parse_comma_list():
    class FakeRouter:
        def chat(self, *_a, **_k):
            class R:
                response = "local-first, agents, obsidian, PARA"

            return R()

    kws = loader.extract_keywords_llm("whatever", FakeRouter(), top_k=10)
    assert kws == ["local-first", "agents", "obsidian", "para"]


# --------------------------------------------------------------------------- #
# summary extraction
# --------------------------------------------------------------------------- #


def test_summary_prefers_one_liner_section():
    body = "# T\n\n## One-liner\n\nA talkable local second brain.\n\n## Why\n\nx"
    assert loader.extract_summary(body) == "A talkable local second brain."


def test_summary_falls_back_to_first_paragraph():
    body = "## Details\n\nFirst real sentence here.\n\nSecond."
    # First non-heading, non-empty line.
    assert loader.extract_summary(body) == "First real sentence here."


# --------------------------------------------------------------------------- #
# loading context objects
# --------------------------------------------------------------------------- #


def _seed(tmp_path):
    scaffold.init_workspace(tmp_path)
    idea = notes.new_note(
        "idea",
        "Vector memory for agents",
        body="## One-liner\n\nGive agents durable vector memory.\n\nEmbeddings help.",
        status="raw",
    )
    notes.write_note(idea, tmp_path)
    proj = notes.new_note(
        "project", "Ship the router", body="Build the model router."
    )
    notes.write_note(proj, tmp_path)


def test_load_ideas_returns_only_ideas(tmp_path):
    _seed(tmp_path)
    ideas = loader.load_ideas(tmp_path)
    assert len(ideas) == 1
    obj = ideas[0]
    assert obj.type == "idea"
    assert obj.title == "Vector memory for agents"
    assert obj.status == "raw"
    assert obj.summary == "Give agents durable vector memory."
    assert obj.keywords  # non-empty
    assert obj.context_hash


def test_load_projects_returns_only_projects(tmp_path):
    _seed(tmp_path)
    projects = loader.load_projects(tmp_path)
    assert len(projects) == 1
    assert projects[0].type == "project"


def test_loader_skips_templates_and_non_notes(tmp_path):
    _seed(tmp_path)
    # The vault README and _templates/*.md must never load as context objects.
    everything = loader.load_notes(tmp_path)
    titles = {o.title for o in everything}
    assert "Vector memory for agents" in titles
    # Template placeholder titles like "{{title}}" should not appear.
    assert not any("{{" in t for t in titles)


def test_to_dict_uses_relative_path(tmp_path):
    _seed(tmp_path)
    obj = loader.load_ideas(tmp_path)[0]
    d = obj.to_dict(tmp_path)
    assert not d["path"].startswith(str(tmp_path))
    assert d["path"].endswith(".md")
    assert d["type"] == "idea"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_idea_list_table_and_json(tmp_path, capsys):
    _seed(tmp_path)

    assert main(["idea", "list", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Vector memory for agents" in out
    assert "keywords:" in out

    assert main(["idea", "list", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload) == 1
    assert payload[0]["type"] == "idea"
    assert payload[0]["keywords"]


def test_cli_idea_list_empty_vault(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    assert main(["idea", "list", str(tmp_path)]) == 0
    assert "No idea" in capsys.readouterr().out
