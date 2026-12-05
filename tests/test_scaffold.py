"""Tests for the workspace scaffolding (Phase 1, Task 1)."""

from __future__ import annotations

import json
from pathlib import Path

from aos import scaffold
from aos.cli import main


def test_manifest_is_nonempty_and_consistent():
    assert scaffold.DIRECTORIES, "directory manifest must not be empty"
    # No duplicate directory entries.
    assert len(scaffold.DIRECTORIES) == len(set(scaffold.DIRECTORIES))
    # Seed files must live inside declared directories.
    declared = set(scaffold.DIRECTORIES)
    for rel in scaffold.static_seed_files():
        parent = str(Path(rel).parent).replace("\\", "/")
        assert parent in declared, f"seed file {rel} has undeclared parent {parent}"


def test_init_creates_every_declared_directory(tmp_path):
    result = scaffold.init_workspace(tmp_path)
    for rel in scaffold.DIRECTORIES:
        assert (tmp_path / rel).is_dir(), f"missing directory: {rel}"
    assert result.existed is False
    assert result.created_dirs, "first init should create directories"


def test_para_layout(tmp_path):
    scaffold.init_workspace(tmp_path)
    vault = tmp_path / scaffold.VAULT_DIR
    for name in (
        "00-Inbox",
        "01-Projects",
        "02-Areas",
        "03-Resources",
        "04-Archive",
        "05-Agent",
    ):
        assert (vault / name).is_dir(), f"missing PARA folder: {name}"


def test_agent_and_persona_layout(tmp_path):
    scaffold.init_workspace(tmp_path)
    agent = tmp_path / scaffold.AGENT_DIR
    for name in ("Reports", "Ideas", "Index", "Sources", "Prompts", "Memory", "Logs"):
        assert (agent / name).is_dir(), f"missing agent folder: {name}"
    for persona in scaffold.PERSONAS:
        note = agent / "Personas" / persona / f"{persona}.md"
        assert note.is_file(), f"missing persona note: {persona}"
        assert persona in note.read_text(encoding="utf-8")


def test_data_and_runtime_dirs(tmp_path):
    scaffold.init_workspace(tmp_path)
    for rel in (
        "data/lancedb",
        "data/models/gguf",
        "data/ingest/raw",
        "data/ingest/processed",
        "data/audio",
        "data/cache",
        "logs",
        "config",
    ):
        assert (tmp_path / rel).is_dir(), f"missing runtime dir: {rel}"


def test_marker_file_is_valid(tmp_path):
    scaffold.init_workspace(tmp_path)
    marker = tmp_path / scaffold.MARKER_FILE
    assert marker.is_file()
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert data["name"] == scaffold.WORKSPACE_NAME
    assert data["structure_version"] == scaffold.STRUCTURE_VERSION
    assert data["personas"] == list(scaffold.PERSONAS)
    assert "created_at" in data
    assert scaffold.is_initialized(tmp_path)


def test_no_missing_paths_after_init(tmp_path):
    scaffold.init_workspace(tmp_path)
    assert scaffold.missing_paths(tmp_path) == []


def test_leaf_dirs_are_never_empty(tmp_path):
    scaffold.init_workspace(tmp_path)
    for rel in scaffold._leaf_dirs(scaffold.DIRECTORIES):
        target = tmp_path / rel
        assert any(target.iterdir()), f"leaf dir left empty: {rel}"


def test_init_is_idempotent(tmp_path):
    scaffold.init_workspace(tmp_path)
    created_at = json.loads(
        (tmp_path / scaffold.MARKER_FILE).read_text(encoding="utf-8")
    )["created_at"]

    second = scaffold.init_workspace(tmp_path)
    assert second.existed is True
    assert second.created_dirs == []
    assert second.created_files == []
    # created_at is preserved across re-runs.
    again = json.loads(
        (tmp_path / scaffold.MARKER_FILE).read_text(encoding="utf-8")
    )["created_at"]
    assert again == created_at
    assert scaffold.missing_paths(tmp_path) == []


def test_force_rewrites_seed_files(tmp_path):
    scaffold.init_workspace(tmp_path)
    readme = tmp_path / scaffold.VAULT_DIR / "README.md"
    readme.write_text("clobbered", encoding="utf-8")

    scaffold.init_workspace(tmp_path, force=True)
    assert readme.read_text(encoding="utf-8") != "clobbered"


def test_cli_init_and_check(tmp_path):
    target = tmp_path / "ws"
    assert main(["init", str(target)]) == 0
    assert (target / scaffold.MARKER_FILE).is_file()
    # Verifying a complete workspace returns success.
    assert main(["init", str(target), "--check"]) == 0


def test_cli_check_reports_missing(tmp_path):
    # A bare, uninitialized directory should fail --check.
    assert main(["init", str(tmp_path / "empty"), "--check"]) == 1


def test_cli_no_command_returns_error():
    assert main([]) == 1
