"""Tests for the master index + notification callouts (Phase 1, Task 12)."""

from __future__ import annotations

import json

from aos import master_index, notes, scaffold
from aos.cli import main


def _seed(tmp_path):
    scaffold.init_workspace(tmp_path)
    notes.write_note(
        notes.new_note(
            "idea",
            "Vector memory for agents",
            body="Durable agent memory via embeddings and a vector database.",
            status="raw",
        ),
        tmp_path,
    )
    notes.write_note(
        notes.new_note(
            "source",
            "A guide to vector databases and embeddings",
            body="Vector databases store embeddings for fast similarity search by agents.",
            source="https://example.com/vec",
        ),
        tmp_path,
    )


def test_build_master_index_counts_and_notifications(tmp_path):
    _seed(tmp_path)
    index = master_index.build_master_index(tmp_path)
    assert index.total == 2
    assert index.counts.get("idea") == 1
    assert index.counts.get("source") == 1
    assert index.notifications  # newest notes listed
    # The master index itself is never listed.
    assert "master-index" not in index.counts


def test_master_index_has_notification_and_proposal_callouts(tmp_path):
    _seed(tmp_path)
    index = master_index.build_master_index(tmp_path)
    assert "> [!info] Notifications" in index.body
    assert "> [!tip] Integration proposals" in index.body
    assert "## Ideas" in index.body
    assert "## Sources" in index.body


def test_proposals_link_related_idea_and_source(tmp_path):
    _seed(tmp_path)
    index = master_index.build_master_index(tmp_path)
    joined = " ".join(index.proposals)
    # The idea and the source share vector/embeddings/agents vocabulary.
    assert "Link" in joined
    assert "shared:" in joined


def test_refresh_writes_master_file_and_is_schema_valid(tmp_path):
    _seed(tmp_path)
    index, path = master_index.refresh_master_index(tmp_path)
    assert path.name == "VAULT-MASTER-INDEX.md"
    assert path.parent == tmp_path / scaffold.AGENT_DIR / "Index"
    text = path.read_text(encoding="utf-8")
    assert notes.validate_document(text) == []
    assert "Notifications" in text

    # Refreshing again does not list the master index note itself.
    index2, _ = master_index.refresh_master_index(tmp_path)
    assert index2.total == index.total


def test_cli_master_refresh_and_json(tmp_path, capsys):
    _seed(tmp_path)

    assert main(["master", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "refreshed master index" in out
    assert (tmp_path / scaffold.AGENT_DIR / "Index" / "VAULT-MASTER-INDEX.md").is_file()

    assert main(["master", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total"] == 2
    assert payload["notifications"]


def test_cli_master_stdout_does_not_write(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    # Remove any pre-existing generated index; stdout mode must not create one.
    assert main(["master", str(tmp_path), "--stdout"]) == 0
    out = capsys.readouterr().out
    assert "Notifications" in out
    assert not (
        tmp_path / scaffold.AGENT_DIR / "Index" / "VAULT-MASTER-INDEX.md"
    ).exists()
