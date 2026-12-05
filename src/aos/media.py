"""Media ingestion: audio/video -> transcript note (Phase 1, Task 10).

`aos ingest-video <source>` turns spoken media into a ``transcript`` note. The
pipeline is:

    source --(download?)--> local media --(transcribe)--> transcript note

* URLs are downloaded to audio with `yt-dlp` (lazy import, the ``media`` extra).
* Local audio/video files are transcribed with `faster-whisper` (lazy import).
* Local subtitle/text files (``.srt`` / ``.vtt`` / ``.txt``) are parsed directly
  with no model at all -- a fully offline path that is handy when a transcript
  already exists.

The transcriber and downloader are injectable, so the note-building pipeline is
exercised in tests without a model, a browser, or the network.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union
from urllib.parse import urlparse

from . import notes as notes_mod

PathLike = Union[str, Path]

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac", ".opus"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
TEXT_EXTS = {".txt", ".srt", ".vtt"}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptResult:
    """The normalized result of transcribing (or parsing) a media source."""

    source: str
    title: str
    text: str
    language: str = ""
    duration: float = 0.0
    segments: list[TranscriptSegment] = field(default_factory=list)


Transcriber = Callable[[str], TranscriptResult]
Downloader = Callable[[str, Path], "DownloadResult"]


@dataclass
class DownloadResult:
    path: Path
    title: str


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def is_url(source: str) -> bool:
    return urlparse(source).scheme in ("http", "https")


def _fmt_ts(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# --------------------------------------------------------------------------- #
# Subtitle / text parsing (offline path)
# --------------------------------------------------------------------------- #

_SRT_INDEX_RE = re.compile(r"^\d+$")
_TS_RE = re.compile(r"\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->")


def parse_subtitle_text(raw: str) -> str:
    """Strip cue indices, timestamps, and markup from SRT/VTT text."""
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper() == "WEBVTT" or stripped.startswith(("NOTE", "STYLE")):
            continue
        if _SRT_INDEX_RE.match(stripped) or _TS_RE.search(stripped):
            continue
        lines.append(re.sub(r"<[^>]+>", "", stripped))
    # De-duplicate consecutive identical lines (common in auto-captions).
    out: list[str] = []
    for ln in lines:
        if not out or out[-1] != ln:
            out.append(ln)
    return " ".join(out).strip()


def read_transcript_file(path: PathLike) -> TranscriptResult:
    """Parse a local ``.txt`` / ``.srt`` / ``.vtt`` file into a transcript."""
    p = Path(path)
    # utf-8-sig transparently strips a leading BOM (common on Windows files).
    raw = p.read_text(encoding="utf-8-sig", errors="replace")
    text = raw.strip() if p.suffix.lower() == ".txt" else parse_subtitle_text(raw)
    return TranscriptResult(
        source=str(p),
        title=p.stem.replace("_", " ").replace("-", " ").strip() or p.name,
        text=text,
    )


# --------------------------------------------------------------------------- #
# Real backends (lazy)
# --------------------------------------------------------------------------- #


def faster_whisper_transcriber(model_name: str = "large-v3") -> Transcriber:
    """Return a transcriber backed by faster-whisper (lazy import)."""

    def _transcribe(media_path: str) -> TranscriptResult:  # pragma: no cover
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                'faster-whisper not installed; install with pip install -e '
                '".[media]" or pass a transcript file / injected transcriber'
            ) from exc
        model = WhisperModel(model_name)
        segments, info = model.transcribe(media_path)
        segs: list[TranscriptSegment] = []
        texts: list[str] = []
        for s in segments:
            txt = s.text.strip()
            segs.append(TranscriptSegment(s.start, s.end, txt))
            texts.append(txt)
        return TranscriptResult(
            source=media_path,
            title=Path(media_path).stem,
            text=" ".join(texts).strip(),
            language=getattr(info, "language", "") or "",
            duration=getattr(info, "duration", 0.0) or 0.0,
            segments=segs,
        )

    return _transcribe


def ytdlp_downloader(url: str, dest_dir: Path) -> DownloadResult:  # pragma: no cover
    """Download best audio for ``url`` with yt-dlp (lazy import)."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            'yt-dlp not installed; install with pip install -e ".[media]"'
        ) from exc
    dest_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
        title = info.get("title") or url
    return DownloadResult(path=Path(filename), title=title)


def resolve_transcriber(engine: str = "auto", model: str = "base") -> Transcriber:
    """Resolve a transcriber. Currently only faster-whisper is supported."""
    return faster_whisper_transcriber(model)


# --------------------------------------------------------------------------- #
# Note building + ingest pipeline
# --------------------------------------------------------------------------- #


def render_transcript_body(result: TranscriptResult) -> str:
    """Render a transcript note body (timestamped segments if available)."""
    if result.segments:
        lines = ["## Transcript", ""]
        for seg in result.segments:
            if seg.text:
                lines.append(f"- `[{_fmt_ts(seg.start)}]` {seg.text}")
        return "\n".join(lines).strip()
    return result.text.strip()


def build_transcript_note(
    result: TranscriptResult,
    *,
    extra_tags: Optional[list[str]] = None,
) -> notes_mod.Note:
    """Build a schema-valid ``transcript`` note from a :class:`TranscriptResult`."""
    tags = ["transcript"]
    for t in extra_tags or []:
        if t not in tags:
            tags.append(t)

    extra: dict[str, Any] = {"source": result.source}
    if result.language:
        extra["language"] = result.language
    if result.duration:
        extra["duration_seconds"] = int(result.duration)

    return notes_mod.new_note(
        "transcript",
        result.title or "Transcript",
        body=render_transcript_body(result),
        tags=tags,
        **extra,
    )


def ingest(
    source: str,
    root: PathLike,
    *,
    transcriber: Optional[Transcriber] = None,
    downloader: Optional[Downloader] = None,
    engine: str = "auto",
    model: str = "base",
    extra_tags: Optional[list[str]] = None,
    write: bool = True,
    overwrite: bool = False,
    download_dir: Optional[PathLike] = None,
) -> tuple[notes_mod.Note, Optional[Path]]:
    """Ingest ``source`` (URL, media file, or transcript file) into a note.

    Returns ``(note, path)``; ``path`` is ``None`` when ``write`` is false.
    """
    title_override: Optional[str] = None

    if is_url(source):
        dl = downloader or ytdlp_downloader
        dest = Path(download_dir) if download_dir else Path(root) / "data" / "audio"
        downloaded = dl(source, Path(dest))
        media_path = str(downloaded.path)
        title_override = downloaded.title
        transcribe = transcriber or resolve_transcriber(engine, model)
        result = transcribe(media_path)
        result.source = source
    else:
        path = Path(source)
        if path.suffix.lower() in TEXT_EXTS:
            result = read_transcript_file(path)
        else:
            transcribe = transcriber or resolve_transcriber(engine, model)
            result = transcribe(str(path))

    if title_override:
        result.title = title_override

    note = build_transcript_note(result, extra_tags=extra_tags)

    if not write:
        return note, None

    filename = notes_mod.slugify(note.title) or None
    path = notes_mod.write_note(note, root, filename=filename, overwrite=overwrite)
    return note, path
