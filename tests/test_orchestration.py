"""Tests for state sync, on-demand agents, and orchestration (Task 13)."""

from __future__ import annotations

import json

from aos import agents, orchestrator, scaffold, state
from aos.cli import main
from aos.embeddings import HashingEmbedder
from aos.vectorstore import JsonVectorStore


# --------------------------------------------------------------------------- #
# state
# --------------------------------------------------------------------------- #


def test_state_load_default_and_save_roundtrip(tmp_path):
    scaffold.init_workspace(tmp_path)
    st = state.load_state(tmp_path)
    assert st["agents"] == [] and st["runs"] == []

    state.register_agent(st, {"name": "SCOUT", "role": "researcher"})
    state.record_run(st, {"idea": "x", "candidates": 2})
    state.save_state(tmp_path, st)

    reloaded = state.load_state(tmp_path)
    assert reloaded["agents"][0]["name"] == "SCOUT"
    assert reloaded["runs"][0]["idea"] == "x"
    assert state.state_path(tmp_path).is_file()


def test_register_agent_is_idempotent_by_name():
    st = state.default_state()
    state.register_agent(st, {"name": "A", "role": "one"})
    state.register_agent(st, {"name": "A", "role": "two"})
    assert len(st["agents"]) == 1
    assert st["agents"][0]["role"] == "two"


def test_record_run_keeps_newest_first_and_caps():
    st = state.default_state()
    for i in range(25):
        state.record_run(st, {"idea": f"i{i}"}, keep=20)
    assert len(st["runs"]) == 20
    assert st["runs"][0]["idea"] == "i24"  # newest first


# --------------------------------------------------------------------------- #
# agents
# --------------------------------------------------------------------------- #


def test_new_agent_writes_note_and_registers(tmp_path):
    scaffold.init_workspace(tmp_path)
    note, path, st = agents.new_agent(
        tmp_path, "SCOUT", role="researcher", description="finds things", model="gemma4-12b"
    )
    assert note.type == "agent"
    assert path.parent == tmp_path / scaffold.AGENT_DIR / "Agents"
    # registered in state
    reg = state.find_agent(state.load_state(tmp_path), "SCOUT")
    assert reg is not None
    assert reg["role"] == "researcher"
    assert reg["note_path"].endswith("scout.md")


def test_agent_note_is_schema_valid(tmp_path):
    from aos import notes

    scaffold.init_workspace(tmp_path)
    note, path, _ = agents.new_agent(tmp_path, "EDITH-2", role="analyst")
    assert notes.validate_document(path.read_text(encoding="utf-8")) == []


def test_list_agents(tmp_path):
    scaffold.init_workspace(tmp_path)
    agents.new_agent(tmp_path, "A")
    agents.new_agent(tmp_path, "B")
    names = {a["name"] for a in agents.list_agents(tmp_path)}
    assert names == {"A", "B"}


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #


def test_run_idea_chains_the_loop(tmp_path):
    scaffold.init_workspace(tmp_path)
    emb = HashingEmbedder(dim=256)
    store = JsonVectorStore(tmp_path / "data" / "lancedb" / "index.json")

    result = orchestrator.run_idea(
        tmp_path, "a local-first vector memory for agents", emb, store
    )
    assert result.idea_note_created is True
    assert result.idea_note_path
    assert result.master_path  # master index refreshed
    assert "indexed" in " ".join(result.steps)
    assert "updated ecosystem state" in result.steps

    # State recorded the run.
    st = state.load_state(tmp_path)
    assert st["runs"][0]["idea"] == "a local-first vector memory for agents"
    assert st["stats"]["index_chunks"] >= 1


def test_run_idea_does_not_duplicate_existing_idea_note(tmp_path):
    scaffold.init_workspace(tmp_path)
    emb = HashingEmbedder(dim=256)
    store = JsonVectorStore(tmp_path / "data" / "lancedb" / "index.json")

    orchestrator.run_idea(tmp_path, "dup idea", emb, store)
    second = orchestrator.run_idea(tmp_path, "dup idea", emb, store)
    assert second.idea_note_created is False


# --------------------------------------------------------------------------- #
# CLI: one-command run + new agent appears in search
# --------------------------------------------------------------------------- #


def test_cli_run_one_command_idea_to_report(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    rc = main([
        "run", "durable memory for local agents", str(tmp_path),
        "--embedder", "hash", "--store", "json",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "refreshed master index" in out
    assert (tmp_path / scaffold.AGENT_DIR / "Index" / "VAULT-MASTER-INDEX.md").is_file()


def test_cli_new_agent_then_appears_in_search(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)

    rc = main([
        "new-agent", "SCOUT", str(tmp_path),
        "--role", "researcher",
        "--description", "scouts the web for signals about vector databases",
        "--embedder", "hash", "--store", "json",
    ])
    assert rc == 0
    capsys.readouterr()

    # Registered.
    rc = main(["agent", "list", str(tmp_path), "--json"])
    assert rc == 0
    agents_json = json.loads(capsys.readouterr().out)
    assert any(a["name"] == "SCOUT" for a in agents_json)

    # And discoverable via semantic search (it was auto-indexed).
    rc = main([
        "ask", "who researches vector databases", str(tmp_path),
        "--embedder", "hash", "--store", "json", "--json",
    ])
    assert rc == 0
    hits = json.loads(capsys.readouterr().out)["hits"]
    assert any(h["note_title"] == "SCOUT" for h in hits)


def test_cli_state_show(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    agents.new_agent(tmp_path, "A")
    rc = main(["state", "show", str(tmp_path)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["agents"][0]["name"] == "A"
