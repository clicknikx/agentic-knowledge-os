"""Tests for media ingestion -> transcript note (Phase 1, Task 10).

No model, no network: transcriber/downloader are injected, and the subtitle /
text path is exercised with real files.
"""

from __future__ import annotations

from aos import media, notes, scaffold
from aos.cli import main


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _fake_transcriber(text="hello world from whisper", title="Fake Media"):
    def _t(path):
        return media.TranscriptResult(
            source=path,
            title=title,
            text=text,
            language="en",
            duration=12.0,
            segments=[
                media.TranscriptSegment(0.0, 3.0, "hello world"),
                media.TranscriptSegment(3.0, 12.0, "from whisper"),
            ],
        )

    return _t


def _fake_downloader(path, title="Downloaded Talk"):
    def _d(url, dest):
        return media.DownloadResult(path=path, title=title)

    return _d


# --------------------------------------------------------------------------- #
# url helpers + subtitle parsing
# --------------------------------------------------------------------------- #


def test_is_url():
    assert media.is_url("https://youtu.be/x")
    assert media.is_url("http://example.com/a.mp4")
    assert not media.is_url("C:/videos/a.mp4")
    assert not media.is_url("a.srt")


def test_parse_srt_strips_indices_and_timestamps():
    srt = (
        "1\n"
        "00:00:00,000 --> 00:00:02,000\n"
        "Hello there\n"
        "\n"
        "2\n"
        "00:00:02,000 --> 00:00:04,000\n"
        "General Kenobi\n"
    )
    text = media.parse_subtitle_text(srt)
    assert text == "Hello there General Kenobi"


def test_parse_vtt_dedupes_repeated_caption_lines():
    vtt = (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:01.000\n"
        "rolling caption\n\n"
        "00:00:01.000 --> 00:00:02.000\n"
        "rolling caption\n"
    )
    assert media.parse_subtitle_text(vtt) == "rolling caption"


def test_read_transcript_file_txt(tmp_path):
    f = tmp_path / "my_talk.txt"
    f.write_text("Some spoken words here.", encoding="utf-8")
    result = media.read_transcript_file(f)
    assert result.text == "Some spoken words here."
    assert result.title == "my talk"


def test_read_transcript_file_strips_bom_and_index(tmp_path):
    # A BOM-prefixed SRT (as PowerShell writes) must not leak the BOM or the
    # first cue index into the transcript text.
    f = tmp_path / "bom.srt"
    f.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nHello world\n",
        encoding="utf-8-sig",
    )
    result = media.read_transcript_file(f)
    assert result.text == "Hello world"
    assert "\ufeff" not in result.text


# --------------------------------------------------------------------------- #
# note building
# --------------------------------------------------------------------------- #


def test_build_transcript_note_is_schema_valid_and_timestamped():
    result = _fake_transcriber()("audio.mp3")
    note = media.build_transcript_note(result)
    assert note.type == "transcript"
    assert "transcript" in note.tags
    assert note.extra["language"] == "en"
    assert note.extra["duration_seconds"] == 12
    assert "`[00:00]` hello world" in note.body
    assert notes.validate_note(note) == []


# --------------------------------------------------------------------------- #
# ingest pipeline
# --------------------------------------------------------------------------- #


def test_ingest_url_downloads_then_transcribes(tmp_path):
    scaffold.init_workspace(tmp_path)
    audio = tmp_path / "data" / "audio" / "vid.m4a"
    audio.parent.mkdir(parents=True, exist_ok=True)
    audio.write_bytes(b"fake-audio")

    note, path = media.ingest(
        "https://youtu.be/abc",
        tmp_path,
        transcriber=_fake_transcriber(),
        downloader=_fake_downloader(audio),
    )
    assert path is not None
    assert path.parent == tmp_path / scaffold.AGENT_DIR / "Sources"
    # URL becomes the recorded source; downloader title wins.
    assert note.extra["source"] == "https://youtu.be/abc"
    assert note.title == "Downloaded Talk"
    assert notes.validate_document(path.read_text(encoding="utf-8")) == []


def test_ingest_local_subtitle_file_needs_no_model(tmp_path):
    scaffold.init_workspace(tmp_path)
    srt = tmp_path / "lecture.srt"
    srt.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nKnowledge graphs matter\n",
        encoding="utf-8",
    )
    note, path = media.ingest(str(srt), tmp_path)  # no transcriber injected
    assert "Knowledge graphs matter" in note.body
    assert note.type == "transcript"
    assert path.parent == tmp_path / scaffold.AGENT_DIR / "Sources"


def test_ingest_stdout_does_not_write(tmp_path):
    scaffold.init_workspace(tmp_path)
    note, path = media.ingest(
        "https://x/y",
        tmp_path,
        transcriber=_fake_transcriber(),
        downloader=_fake_downloader(tmp_path / "a.m4a"),
        write=False,
    )
    assert path is None
    assert note.type == "transcript"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_ingest_video_subtitle(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    vtt = tmp_path / "session.vtt"
    vtt.write_text(
        "WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nlocal agents rule\n",
        encoding="utf-8",
    )
    rc = main(["ingest-video", str(vtt), str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "wrote transcript:" in out
    written = list((tmp_path / scaffold.AGENT_DIR / "Sources").glob("*.md"))
    assert written
    assert "local agents rule" in written[0].read_text(encoding="utf-8")


def test_cli_ingest_video_missing_whisper_is_graceful(tmp_path, capsys):
    scaffold.init_workspace(tmp_path)
    fake_media = tmp_path / "clip.mp4"
    fake_media.write_bytes(b"not really a video")
    # No faster-whisper installed in the test env -> a clean error, not a crash.
    try:
        import faster_whisper  # noqa: F401

        installed = True
    except ImportError:
        installed = False
    if installed:
        return  # skip: real backend present
    rc = main(["ingest-video", str(fake_media), str(tmp_path)])
    assert rc == 1
    assert "faster-whisper not installed" in capsys.readouterr().out
