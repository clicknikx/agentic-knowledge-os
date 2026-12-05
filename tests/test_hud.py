"""Tests for the visual HUD backend (Phase 2, Task 17)."""

from __future__ import annotations

import pytest

from aos import hud, personas, scaffold


# --------------------------------------------------------------------------- #
# fake router
# --------------------------------------------------------------------------- #


class FakeRouter:
    def __init__(self, reply="Hello there.", fail=False):
        self.reply = reply
        self.fail = fail
        self.head = None

    def set_head(self, name):
        self.head = name

    def complete(self, messages, **kw):
        if self.fail:
            raise RuntimeError("no backend running")

        class R:
            model_id = "ollama/gemma4-e2b"
            response = self.reply

        return R()


# --------------------------------------------------------------------------- #
# pure core
# --------------------------------------------------------------------------- #


def test_personas_payload_has_colors_and_active(tmp_path):
    scaffold.init_workspace(tmp_path)
    personas.use_persona(tmp_path, "KAREN")
    payload = hud.personas_payload(tmp_path)
    assert {p["name"] for p in payload} == {"JARVIS", "FRIDAY", "EDITH", "KAREN"}
    active = [p["name"] for p in payload if p["active"]]
    assert active == ["KAREN"]
    for p in payload:
        assert p["color"].startswith("#")


def test_stream_chunks_reassembles_to_original():
    text = "the quick brown fox jumps over the lazy dog"
    chunks = list(hud.stream_chunks(text, group=2))
    assert "".join(chunks).strip() == text
    assert len(chunks) > 1  # actually chunked


def test_reply_events_sequence_with_fake_router(tmp_path):
    scaffold.init_workspace(tmp_path)
    events = list(
        hud.reply_events(tmp_path, "hi", "JARVIS", FakeRouter(reply="Systems nominal."))
    )
    assert events[0]["type"] == "persona"
    assert events[0]["name"] == "JARVIS"
    assert events[0]["color"].startswith("#")
    assert any(e["type"] == "chunk" for e in events)
    assert events[-1]["type"] == "done"
    assert events[-1]["model"] == "ollama/gemma4-e2b"
    # Reassembled chunks equal the reply.
    body = "".join(e["text"] for e in events if e["type"] == "chunk").strip()
    assert body == "Systems nominal."


def test_reply_events_error_when_router_fails(tmp_path):
    scaffold.init_workspace(tmp_path)
    events = list(hud.reply_events(tmp_path, "hi", "EDITH", FakeRouter(fail=True)))
    assert events[0]["type"] == "persona"
    assert events[-1]["type"] == "error"
    assert "no backend" in events[-1]["message"]


def test_reply_events_sets_persona_model_head(tmp_path):
    scaffold.init_workspace(tmp_path)
    router = FakeRouter()
    list(hud.reply_events(tmp_path, "hi", "EDITH", router))
    assert router.head == "heavy"  # EDITH -> heavy


def test_index_html_has_orb_and_ws():
    assert "id=\"orb\"" in hud.INDEX_HTML
    assert "/ws" in hud.INDEX_HTML
    assert "/api/personas" in hud.INDEX_HTML
    assert "--orb" in hud.INDEX_HTML  # per-persona colour variable


# --------------------------------------------------------------------------- #
# FastAPI app (only when the hud extra is installed)
# --------------------------------------------------------------------------- #


def test_fastapi_app_serves_html_and_personas(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    scaffold.init_workspace(tmp_path)
    app = hud.create_app(tmp_path)
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "id=\"orb\"" in home.text

    personas_resp = client.get("/api/personas")
    assert personas_resp.status_code == 200
    assert any(p["name"] == "JARVIS" for p in personas_resp.json())


def test_fastapi_app_registers_ws_route(tmp_path):
    pytest.importorskip("fastapi")
    scaffold.init_workspace(tmp_path)
    app = hud.create_app(tmp_path)
    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/ws" in paths
    assert "/api/personas" in paths
    # The WebSocket message logic itself is covered by the reply_events tests.
