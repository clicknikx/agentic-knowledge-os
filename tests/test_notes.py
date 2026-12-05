"""Tests for the Markdown/YAML note schema + writer (Phase 1, Task 4)."""

from __future__ import annotations

from aos import notes, scaffold
from aos.cli import main


# --------------------------------------------------------------------------- #
# helpers: slug + hashing
# --------------------------------------------------------------------------- #


def test_slugify_basic():
    assert notes.slugify("Hello, World!") == "hello-world"
    assert notes.slugify("  Multiple   spaces  ") == "multiple-spaces"
    assert notes.slugify("!!!") == "untitled"


def test_context_hash_is_deterministic_and_ignores_created():
    a = notes.new_note("idea", "Same", body="Body", status="raw", created="2020-01-01T00:00:00+00:00")
    b = notes.new_note("idea", "Same", body="Body", status="raw", created="2026-07-14T00:00:00+00:00")
    assert a.context_hash == b.context_hash
    # Whitespace-only differences do not change the hash.
    c = notes.new_note("idea", "Same", body="Body   \n\n", status="raw")
    assert a.context_hash == c.context_hash
    # A real content change does change the hash.
    d = notes.new_note("idea", "Same", body="Different", status="raw")
    assert a.context_hash != d.context_hash
    # Hash is a 64-char hex sha256.
    assert len(a.context_hash) == 64
    assert all(ch in "0123456789abcdef" for ch in a.context_hash)


def test_new_note_stamps_type_tag_and_created():
    note = notes.new_note("idea", "My idea", tags=["ai"], status="raw")
    assert note.tags[0] == "idea"  # type is prepended
    assert "ai" in note.tags
    assert note.created  # non-empty ISO timestamp
    assert note.context_hash


# --------------------------------------------------------------------------- #
# frontmatter (de)serialization
# --------------------------------------------------------------------------- #


def test_dump_and_parse_frontmatter_roundtrip():
    data = {
        "type": "idea",
        "title": "A: tricky title",  # contains a colon -> must be quoted
        "created": "2026-07-14T00:00:00+00:00",
        "tags": ["idea", "ai"],
        "count": 3,
        "flag": True,
        "empty": None,
        "context_hash": "a" * 64,
    }
    text = notes.dump_frontmatter(data)
    parsed = notes.parse_frontmatter(text)
    assert parsed["type"] == "idea"
    assert parsed["title"] == "A: tricky title"
    assert parsed["tags"] == ["idea", "ai"]
    assert parsed["count"] == 3
    assert parsed["flag"] is True
    assert parsed["empty"] is None
    assert parsed["context_hash"] == "a" * 64


def test_empty_list_renders_inline():
    text = notes.dump_frontmatter({"tags": []})
    assert "tags: []" in text
    assert notes.parse_frontmatter(text)["tags"] == []


# --------------------------------------------------------------------------- #
# render / parse full documents
# --------------------------------------------------------------------------- #


def test_render_has_fenced_frontmatter_and_h1():
    note = notes.new_note("note", "Title Here", body="Some body.")
    text = notes.render(note)
    assert text.startswith("---\n")
    assert text.count("---") >= 2
    assert "# Title Here" in text
    assert "Some body." in text


def test_render_parse_roundtrip_recovers_note():
    note = notes.new_note(
        "intel-report", "Report One", body="## Summary\n\nfindings", tags=["x"]
    )
    text = notes.render(note)
    back = notes.parse(text)
    assert back.type == "intel-report"
    assert back.title == "Report One"
    assert back.tags == note.tags
    assert back.context_hash == note.context_hash
    # H1 duplicate of the title is stripped from the recovered body.
    assert not back.body.startswith("# Report One")
    assert "## Summary" in back.body


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #


def test_valid_note_passes_validation():
    note = notes.new_note("idea", "Idea", body="b", status="raw")
    assert notes.validate_note(note) == []


def test_missing_required_key_fails():
    errors = notes.validate({"type": "note"})
    joined = " ".join(errors)
    for key in ("title", "created", "tags", "context_hash"):
        assert key in joined


def test_idea_requires_status():
    note = notes.new_note("idea", "No status")
    errors = notes.validate_note(note)
    assert any("status" in e for e in errors)


def test_bad_created_and_hash_are_reported():
    fm = {
        "type": "note",
        "title": "t",
        "created": "not-a-date",
        "tags": ["note"],
        "context_hash": "tooshort",
    }
    errors = notes.validate(fm)
    assert any("created" in e for e in errors)
    assert any("context_hash" in e for e in errors)


def test_tags_must_be_list_of_strings():
    fm = {
        "type": "note",
        "title": "t",
        "created": notes.utc_now_iso(),
        "tags": "notalist",
        "context_hash": "a" * 64,
    }
    assert any("tags" in e for e in notes.validate(fm))


# --------------------------------------------------------------------------- #
# writing into the vault
# --------------------------------------------------------------------------- #


def test_write_note_routes_by_type(tmp_path):
    scaffold.init_workspace(tmp_path)

    idea = notes.new_note("idea", "An Idea", body="body", status="raw")
    idea_path = notes.write_note(idea, tmp_path)
    assert idea_path.parent == tmp_path / scaffold.AGENT_DIR / "Ideas"

    report = notes.new_note("intel-report", "A Report", body="body")
    report_path = notes.write_note(report, tmp_path)
    assert report_path.parent == tmp_path / scaffold.AGENT_DIR / "Reports"

    generic = notes.new_note("note", "Loose Note", body="body")
    generic_path = notes.write_note(generic, tmp_path)
    assert generic_path.parent == tmp_path / scaffold.VAULT_DIR / "00-Inbox"

    # Written file is itself schema-valid.
    assert notes.validate_document(idea_path.read_text(encoding="utf-8")) == []


def test_write_note_disambiguates_and_refuses_clobber(tmp_path):
    scaffold.init_workspace(tmp_path)
    first = notes.write_note(notes.new_note("note", "Same Title"), tmp_path)
    second = notes.write_note(notes.new_note("note", "Same Title"), tmp_path)
    assert first != second  # -2 suffix

    import pytest

    with pytest.raises(FileExistsError):
        notes.write_note(
            notes.new_note("note", "X"), tmp_path, filename=first.name
        )


def test_write_note_rejects_invalid(tmp_path):
    scaffold.init_workspace(tmp_path)
    import pytest

    with pytest.raises(ValueError):
        notes.write_note(notes.new_note("idea", "No status"), tmp_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_note_new_and_validate(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    rc = main(
        [
            "note",
            "new",
            str(tmp_path),
            "--type",
            "idea",
            "--title",
            "CLI Idea",
            "--status",
            "raw",
            "--body",
            "hello",
            "--tag",
            "cli",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "schema: valid" in out

    note_file = tmp_path / scaffold.AGENT_DIR / "Ideas" / "cli-idea.md"
    assert note_file.is_file()

    rc = main(["note", "validate", str(note_file)])
    assert rc == 0
    assert "VALID" in capsys.readouterr().out
