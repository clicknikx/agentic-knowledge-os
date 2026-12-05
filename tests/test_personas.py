"""Tests for the persona system (Phase 2, Task 15)."""

from __future__ import annotations

import json

from aos import personas, scaffold
from aos.cli import main
from aos.models import default_registry
from aos.models.router import ModelRouter


# --------------------------------------------------------------------------- #
# presets
# --------------------------------------------------------------------------- #


def test_presets_cover_four_personas_with_attributes():
    assert set(personas.PRESETS) == {"JARVIS", "FRIDAY", "EDITH", "KAREN"}
    for spec in personas.PRESETS.values():
        assert spec.role and spec.tone
        assert spec.model in ("head", "heavy", "mid")
        assert spec.voice
        assert spec.color.startswith("#")
    assert personas.DEFAULT_PERSONA == "JARVIS"
    assert personas.PRESETS["JARVIS"].default is True


def test_system_prompt_mentions_name_and_role():
    prompt = personas.PRESETS["EDITH"].system_prompt()
    assert "EDITH" in prompt
    assert "analyst" in prompt.lower()


# --------------------------------------------------------------------------- #
# active persona (state-backed)
# --------------------------------------------------------------------------- #


def test_default_active_is_jarvis(tmp_path):
    scaffold.init_workspace(tmp_path)
    assert personas.get_active_name(tmp_path) == "JARVIS"


def test_use_persona_persists_active(tmp_path):
    scaffold.init_workspace(tmp_path)
    personas.use_persona(tmp_path, "friday")  # case-insensitive
    assert personas.get_active_name(tmp_path) == "FRIDAY"
    # persisted across a fresh read
    assert personas.get_persona(tmp_path).name == "FRIDAY"


def test_get_persona_unknown_raises(tmp_path):
    scaffold.init_workspace(tmp_path)
    import pytest

    with pytest.raises(KeyError):
        personas.get_persona(tmp_path, "cortana")


def test_list_personas_marks_active(tmp_path):
    scaffold.init_workspace(tmp_path)
    personas.use_persona(tmp_path, "KAREN")
    entries = personas.list_personas(tmp_path)
    active = [s.name for s, a in entries if a]
    assert active == ["KAREN"]
    assert len(entries) == 4


# --------------------------------------------------------------------------- #
# note-frontmatter overrides
# --------------------------------------------------------------------------- #


def test_persona_note_override_wins(tmp_path):
    scaffold.init_workspace(tmp_path)
    # The scaffold writes JARVIS.md; append a colour override via a rewrite.
    jarvis = tmp_path / scaffold.AGENT_DIR / "Personas" / "JARVIS" / "JARVIS.md"
    jarvis.write_text(
        "---\npersona: JARVIS\ncolor: \"#111111\"\nvoice: custom_voice\n---\n\n# JARVIS\n",
        encoding="utf-8",
    )
    spec = personas.get_persona(tmp_path, "JARVIS")
    assert spec.color == "#111111"
    assert spec.voice == "custom_voice"
    # Non-overridden fields keep their preset values.
    assert spec.role == personas.PRESETS["JARVIS"].role


# --------------------------------------------------------------------------- #
# chat message construction + router integration
# --------------------------------------------------------------------------- #


def test_persona_messages_has_system_and_user():
    spec = personas.PRESETS["FRIDAY"]
    msgs = personas.persona_messages(spec, "hello")
    assert msgs[0]["role"] == "system" and "FRIDAY" in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": "hello"}


def test_router_uses_persona_model_head():
    # EDITH -> heavy (gemma4-12b). A fake completion records the model used.
    calls = []

    def fake_completion(**kwargs):
        calls.append(kwargs["model"])
        return "ok"

    router = ModelRouter(default_registry(), completion_fn=fake_completion)
    spec = personas.PRESETS["EDITH"]
    router.set_head(spec.model)
    router.complete(personas.persona_messages(spec, "analyze this"), use_fallback=False)
    assert calls == ["ollama/gemma4-12b"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_persona_list_and_use(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)

    assert main(["persona", "list", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "JARVIS" in out and "KAREN" in out

    assert main(["persona", "use", "friday", str(tmp_path)]) == 0
    assert "FRIDAY" in capsys.readouterr().out

    assert main(["persona", "list", str(tmp_path), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    active = [p["name"] for p in data if p["active"]]
    assert active == ["FRIDAY"]


def test_cli_persona_show_named(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    # name is the first positional; path second.
    assert main(["persona", "show", "EDITH", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "EDITH" in out
    assert "system prompt" in out
