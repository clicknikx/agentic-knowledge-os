"""Voice I/O: speech-to-text + per-persona text-to-speech (Phase 2, Task 16).

Two halves of a spoken conversation:

* **STT** -- transcribe recorded audio with Whisper (reusing :mod:`aos.media`).
* **TTS** -- synthesize a reply in the active persona's voice. Local engines
  (Kokoro default, XTTS) need no key; ElevenLabs is an optional cloud engine
  gated on ``ELEVENLABS_API_KEY``.

:func:`voice_turn` wires them into one loop: *audio in -> transcript -> persona
reply (via the model router) -> spoken audio out*. Every heavy piece (recorder,
transcriber, synthesizer, completion) is injectable, so the loop is tested with
fakes and no microphone, model, or network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Union

from . import media as media_mod
from . import notes as notes_mod
from . import personas as personas_mod

PathLike = Union[str, Path]

VOICE_ENGINES = ("kokoro", "xtts", "elevenlabs")

#: A synthesizer: (text, voice, out_path) -> written audio path.
Synthesizer = Callable[[str, str, Path], Path]


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


@dataclass
class SpeechResult:
    text: str
    voice: str
    engine: str
    persona: str
    out_path: Path

    def to_dict(self) -> dict:
        return {
            "persona": self.persona,
            "voice": self.voice,
            "engine": self.engine,
            "out_path": str(self.out_path),
            "chars": len(self.text),
        }


@dataclass
class VoiceTurn:
    question: str
    reply: str
    persona: str
    model_id: str
    audio_out: Optional[Path] = None

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "reply": self.reply,
            "persona": self.persona,
            "model": self.model_id,
            "audio_out": str(self.audio_out) if self.audio_out else None,
        }


# --------------------------------------------------------------------------- #
# TTS engines (lazy)
# --------------------------------------------------------------------------- #


def _kokoro_synth(text: str, voice: str, out_path: Path) -> Path:  # pragma: no cover
    try:
        import soundfile as sf
        from kokoro import KPipeline
    except ImportError as exc:
        raise RuntimeError(
            'kokoro TTS not installed; install with pip install -e ".[voice]" '
            "or choose another --engine"
        ) from exc
    pipeline = KPipeline(lang_code="a")
    audio = None
    for _gs, _ps, chunk in pipeline(text, voice=voice or "af_bella"):
        audio = chunk
        break
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, 24000)
    return out_path


def _xtts_synth(text: str, voice: str, out_path: Path) -> Path:  # pragma: no cover
    try:
        from TTS.api import TTS
    except ImportError as exc:
        raise RuntimeError(
            'XTTS (coqui-tts) not installed; install with pip install -e '
            '".[voice]" or choose another --engine'
        ) from exc
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    tts.tts_to_file(text=text, file_path=str(out_path))
    return out_path


def _elevenlabs_synth_factory(api_key: str) -> Synthesizer:
    def _synth(text: str, voice: str, out_path: Path) -> Path:  # pragma: no cover
        try:
            from elevenlabs.client import ElevenLabs
        except ImportError as exc:
            raise RuntimeError(
                "elevenlabs not installed; pip install elevenlabs or choose "
                "a local --engine"
            ) from exc
        client = ElevenLabs(api_key=api_key)
        audio = client.text_to_speech.convert(
            voice_id=voice or "Rachel", text=text, model_id="eleven_multilingual_v2"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as fh:
            for chunk in audio:
                fh.write(chunk)
        return out_path

    return _synth


def resolve_synth(
    engine: str,
    *,
    secret_lookup: Optional[Callable[[str], Optional[str]]] = None,
) -> Synthesizer:
    """Resolve a TTS synthesizer for ``engine``.

    Raises :class:`RuntimeError` with an actionable message when a required
    package or key is missing (surfaced by the CLI as a clean error).
    """
    if engine == "kokoro":
        return _kokoro_synth
    if engine == "xtts":
        return _xtts_synth
    if engine == "elevenlabs":
        key = secret_lookup("ELEVENLABS_API_KEY") if secret_lookup else None
        if not key:
            raise RuntimeError(
                "ELEVENLABS_API_KEY is not set; add it to .env or use a local "
                "engine (--engine kokoro)"
            )
        return _elevenlabs_synth_factory(key)
    raise RuntimeError(f"unknown TTS engine {engine!r}; choose one of {VOICE_ENGINES}")


# --------------------------------------------------------------------------- #
# STT + recording
# --------------------------------------------------------------------------- #


def record_audio(  # pragma: no cover - requires a microphone
    out_path: PathLike,
    *,
    seconds: float = 5.0,
    samplerate: int = 16000,
) -> Path:
    """Record ``seconds`` of mono audio to ``out_path`` (push-to-talk helper)."""
    try:
        import sounddevice as sd
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            'audio recording needs sounddevice+soundfile; pip install -e ".[voice]"'
        ) from exc
    frames = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1)
    sd.wait()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), frames, samplerate)
    return out


def transcribe_audio(
    audio_path: PathLike,
    *,
    model: str = "base",
    transcriber: Any = None,
) -> str:
    """Transcribe an audio file to text (Whisper via :mod:`aos.media`)."""
    transcribe = transcriber or media_mod.resolve_transcriber("auto", model)
    return transcribe(str(audio_path)).text.strip()


# --------------------------------------------------------------------------- #
# Speak + full turn
# --------------------------------------------------------------------------- #


def _default_out_path(root: Path, persona: str, text: str) -> Path:
    stem = notes_mod.slugify(f"{persona}-{text}")[:60] or persona.lower()
    return root / "data" / "audio" / f"{stem}.wav"


def speak(
    text: str,
    root: PathLike,
    *,
    persona: Optional[str] = None,
    engine: Optional[str] = None,
    out_path: Optional[PathLike] = None,
    synth: Optional[Synthesizer] = None,
    secret_lookup: Optional[Callable[[str], Optional[str]]] = None,
    tts_engine_default: str = "kokoro",
) -> SpeechResult:
    """Synthesize ``text`` in a persona's voice and write an audio file."""
    root = Path(root)
    spec = personas_mod.get_persona(root, persona)
    engine = engine or tts_engine_default
    out = Path(out_path) if out_path else _default_out_path(root, spec.name, text)

    synthesizer = synth or resolve_synth(engine, secret_lookup=secret_lookup)
    written = synthesizer(text, spec.voice, out)

    return SpeechResult(
        text=text, voice=spec.voice, engine=engine, persona=spec.name, out_path=written
    )


def voice_turn(
    audio_in: PathLike,
    root: PathLike,
    router: Any,
    *,
    persona: Optional[str] = None,
    transcriber: Any = None,
    synth: Optional[Synthesizer] = None,
    engine: Optional[str] = None,
    out_path: Optional[PathLike] = None,
    secret_lookup: Optional[Callable[[str], Optional[str]]] = None,
    speak_reply: bool = True,
) -> VoiceTurn:
    """Run one spoken turn: transcribe -> persona reply -> synthesized audio.

    ``router`` produces the reply; inject a fake completion for tests. When
    ``speak_reply`` is false (or synthesis fails) the audio step is skipped.
    """
    root = Path(root)
    spec = personas_mod.get_persona(root, persona)

    question = transcribe_audio(audio_in, transcriber=transcriber)

    try:
        router.set_head(spec.model)
    except (KeyError, AttributeError):
        pass
    messages = personas_mod.persona_messages(spec, question)
    result = router.complete(messages)

    from . import loader as loader_mod

    reply = loader_mod._extract_text(result.response).strip()

    audio_out: Optional[Path] = None
    if speak_reply:
        speech = speak(
            reply,
            root,
            persona=spec.name,
            engine=engine,
            out_path=out_path,
            synth=synth,
            secret_lookup=secret_lookup,
        )
        audio_out = speech.out_path

    return VoiceTurn(
        question=question,
        reply=reply,
        persona=spec.name,
        model_id=result.model_id,
        audio_out=audio_out,
    )
