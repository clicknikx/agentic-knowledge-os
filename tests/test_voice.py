"""Tests for voice I/O: STT + per-persona TTS + full turn (Phase 2, Task 16)."""

from __future__ import annotations

from aos import media, personas, scaffold, voice
from aos.cli import main


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #


def fake_synth(calls):
    def _synth(text, voice_name, out_path):
        calls.append({"text": text, "voice": voice_name, "out": out_path})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"RIFF-fake-wav")
        return out_path

    return _synth


def fake_transcriber(text):
    def _t(path):
        return media.TranscriptResult(source=path, title="q", text=text)

    return _t


class FakeRouter:
    def __init__(self, reply="Understood.", model_id="ollama/gemma4-e2b"):
        self.reply = reply
        self.model_id = model_id
        self.head = None

    def set_head(self, name):
        self.head = name

    def complete(self, messages, **kw):
        class R:
            pass

        r = R()
        r.model_id = self.model_id
        r.litellm_model = self.model_id
        r.response = self.reply
        r.attempts = []
        return r


# --------------------------------------------------------------------------- #
# TTS engine resolution
# --------------------------------------------------------------------------- #


def test_resolve_synth_unknown_engine_raises():
    import pytest

    with pytest.raises(RuntimeError):
        voice.resolve_synth("bogus")


def test_resolve_synth_elevenlabs_requires_key():
    import pytest

    with pytest.raises(RuntimeError):
        voice.resolve_synth("elevenlabs", secret_lookup=lambda k: None)


# --------------------------------------------------------------------------- #
# speak
# --------------------------------------------------------------------------- #


def test_speak_uses_persona_voice_and_writes_audio(tmp_path):
    scaffold.init_workspace(tmp_path)
    personas.use_persona(tmp_path, "EDITH")
    calls = []
    result = voice.speak(
        "Here is the analysis.", tmp_path, synth=fake_synth(calls)
    )
    assert result.persona == "EDITH"
    assert result.voice == personas.PRESETS["EDITH"].voice
    assert result.out_path.is_file()
    # The synth received the persona's voice.
    assert calls[0]["voice"] == personas.PRESETS["EDITH"].voice


def test_speak_explicit_persona_and_out(tmp_path):
    scaffold.init_workspace(tmp_path)
    out = tmp_path / "reply.wav"
    calls = []
    result = voice.speak(
        "hi", tmp_path, persona="FRIDAY", out_path=out, synth=fake_synth(calls)
    )
    assert result.out_path == out
    assert result.persona == "FRIDAY"


# --------------------------------------------------------------------------- #
# STT
# --------------------------------------------------------------------------- #


def test_transcribe_audio_with_injected_transcriber(tmp_path):
    audio = tmp_path / "q.wav"
    audio.write_bytes(b"fake")
    text = voice.transcribe_audio(audio, transcriber=fake_transcriber("what is rag"))
    assert text == "what is rag"


# --------------------------------------------------------------------------- #
# full voice turn
# --------------------------------------------------------------------------- #


def test_voice_turn_chains_stt_router_tts(tmp_path):
    scaffold.init_workspace(tmp_path)
    personas.use_persona(tmp_path, "JARVIS")
    audio = tmp_path / "q.wav"
    audio.write_bytes(b"fake")
    calls = []

    turn = voice.voice_turn(
        audio,
        tmp_path,
        FakeRouter(reply="Vector search finds nearest embeddings."),
        transcriber=fake_transcriber("how does vector search work"),
        synth=fake_synth(calls),
    )
    assert turn.question == "how does vector search work"
    assert turn.reply == "Vector search finds nearest embeddings."
    assert turn.persona == "JARVIS"
    assert turn.audio_out and turn.audio_out.is_file()
    # The reply text was synthesized in JARVIS's voice.
    assert calls[0]["text"] == turn.reply
    assert calls[0]["voice"] == personas.PRESETS["JARVIS"].voice


def test_voice_turn_can_skip_speaking(tmp_path):
    scaffold.init_workspace(tmp_path)
    audio = tmp_path / "q.wav"
    audio.write_bytes(b"fake")
    turn = voice.voice_turn(
        audio,
        tmp_path,
        FakeRouter(),
        transcriber=fake_transcriber("hello"),
        speak_reply=False,
    )
    assert turn.audio_out is None
    assert turn.reply == "Understood."


# --------------------------------------------------------------------------- #
# CLI graceful degradation (no TTS/STT backends installed)
# --------------------------------------------------------------------------- #


def test_cli_speak_without_engine_is_graceful(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    # kokoro is not installed in the test env -> clean error, not a crash.
    try:
        import kokoro  # noqa: F401

        installed = True
    except ImportError:
        installed = False
    rc = main(["speak", "hello world", str(tmp_path), "--engine", "kokoro"])
    if installed:
        assert rc == 0
    else:
        assert rc == 1
        assert "kokoro" in capsys.readouterr().out.lower()


def test_cli_transcribe_missing_file(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    rc = main(["transcribe", str(tmp_path / "nope.wav")])
    assert rc == 1
    assert "no such audio file" in capsys.readouterr().out
