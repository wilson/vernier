"""Tests for media probing, URL validation, ffmpeg helpers, and boundary snapping."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from vernier import media
from vernier.errors import ConfigError, MediaError
from vernier.models import (
    Chapter,
    RawProbeChapter,
    RawProbeFormat,
    Stage1Result,
    WordTiming,
)


def test_extract_source_url_strict_sink() -> None:
    assert (
        media.extract_source_url({"comment": "https://www.youtube.com/watch?v=n8h3YJoUWPw"})
        == "https://www.youtube.com/watch?v=n8h3YJoUWPw"
    )
    assert (
        media.extract_source_url(
            {"PURL": "https://youtu.be/abc123", "comment": "https://other.example/x"}
        )
        == "https://youtu.be/abc123"
    )
    for bad in (
        "Encoded by HandBrake",
        "javascript:alert(1)",
        "https://example.com/with space",
        "https://example.com/paren)break",
        "https://localhost/no-tld",
        "ftp://example.com/video.mp4",
    ):
        assert media.extract_source_url({"comment": bad}) == ""


def test_parsers_and_presets() -> None:
    assert media.parse_google_duration("12.345s") == pytest.approx(12.345)
    assert media.parse_google_duration(None) == 0.0
    with pytest.raises(ValueError):
        media.parse_google_duration("-5s")

    assert media.parse_mmss("03:05.5") == pytest.approx(185.5)
    assert media.parse_mmss("1:02:03") == 3723.0
    assert media.parse_mmss("bad") is None
    assert media.format_timestamp(419) == "6:59"
    assert media.format_timestamp(3723) == "1:02:03"

    assert media.parse_chapter_selection("6,1,3-4", 8) == [1, 3, 4, 6]
    assert media.parse_chapter_selection("all", 3) == [1, 2, 3]
    for bad in ("0", "9", "4-2", "abc", ","):
        with pytest.raises(ConfigError):
            media.parse_chapter_selection(bad, 8)

    assert media.compute_padded_proxy_duration(88.90, 0.5) == pytest.approx(90.0)
    assert media.compute_padded_proxy_duration(88.00, 0.5) == pytest.approx(90.0)
    with pytest.raises(ValueError):
        media.compute_padded_proxy_duration(0.0, 0.5)

    assert (
        media.resolve_visual_settings(
            "auto", fps=None, proxy_fps=None, media_resolution=None, max_height=None
        ).max_height
        == 1080
    )
    assert (
        media.resolve_visual_settings(
            "minimal", fps=None, proxy_fps=None, media_resolution=None, max_height=None
        ).fps
        == 0.25
    )
    assert (
        media.resolve_visual_settings(
            "none", fps=2.0, proxy_fps=None, media_resolution="high", max_height=1080
        ).fps
        is None
    )
    ov = media.resolve_visual_settings(
        "auto", fps=2.0, proxy_fps=1.0, media_resolution="medium", max_height=0
    )
    assert ov.max_height is None
    assert ov.proxy_fps == 2.0


def test_boundary_models_reject_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        RawProbeChapter(start_time=10.0, end_time=10.0)
    with pytest.raises(ValidationError):
        RawProbeChapter(start_time=float("nan"), end_time=5.0)
    with pytest.raises(ValidationError):
        RawProbeFormat(duration=0.0)
    with pytest.raises(ValidationError):
        Chapter(index=1, title="X", start_seconds=5.0, end_seconds=5.0)


def test_snap_chapters_and_slice_partition() -> None:
    chapters = [
        Chapter(index=1, title="Ch1", start_seconds=0.0, end_seconds=419.0),
        Chapter(index=2, title="Ch2", start_seconds=419.0, end_seconds=851.0),
    ]
    # Zero-gap contiguous words partition cleanly without leaking across chapters
    words = [
        WordTiming(word="to", start_seconds=418.6, end_seconds=418.8),
        WordTiming(word="you.", start_seconds=418.8, end_seconds=419.72),
        WordTiming(word="Well,", start_seconds=419.72, end_seconds=420.1),
        WordTiming(word="so", start_seconds=420.1, end_seconds=420.3),
    ]
    snapped = media.snap_chapters_to_words(chapters, words)
    assert snapped[0].end_seconds == pytest.approx(419.72)
    full = Stage1Result(
        chapter_index=0, model="gemini-transcribe-1", full_text="to you. Well, so", words=words
    )
    ch1 = media.slice_stage1_for_chapter(full, snapped[0], is_last_chapter=False)
    ch2 = media.slice_stage1_for_chapter(full, snapped[1], is_last_chapter=True)
    assert [w.word for w in ch1.words] == ["to", "you."]
    assert [w.word for w in ch2.words] == ["Well,", "so"]

    # Gap fallback when no sentence punctuation exists
    words_no_punct = [
        WordTiming(word="alpha", start_seconds=417.0, end_seconds=417.5),
        WordTiming(word="beta", start_seconds=418.8, end_seconds=419.2),
    ]
    assert media.snap_chapters_to_words(chapters, words_no_punct)[0].end_seconds == pytest.approx(
        418.15
    )


def test_check_media_binaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    with pytest.raises(MediaError, match="ffprobe, ffmpeg"):
        media.check_media_binaries(require_ffmpeg=True)

    monkeypatch.setattr(
        media.shutil, "which", lambda name: "/usr/bin/ffprobe" if name == "ffprobe" else None
    )
    media.check_media_binaries(require_ffmpeg=False)
    with pytest.raises(MediaError, match="ffmpeg"):
        media.check_media_binaries(require_ffmpeg=True)


def test_probe_and_extract_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"mp4")

    probe_json = {
        "format": {
            "duration": "125.0",
            "tags": {
                "title": "My Essay",
                "artist": "Host",
                "comment": "https://www.youtube.com/watch?v=NEU1LLmMOqw",
            },
        },
        "streams": [{"codec_type": "audio", "tags": {"language": "rus"}}],
        "chapters": [
            {"start_time": "0.0", "end_time": "60.0", "tags": {"title": "Intro"}},
            {"start_time": "60.0", "end_time": "125.0", "tags": {"title": "Main"}},
        ],
    }
    monkeypatch.setattr(
        media.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, stdout=json.dumps(probe_json), stderr=""
        ),
    )
    manifest = media.probe_video(video)
    assert manifest.source_url == "https://www.youtube.com/watch?v=NEU1LLmMOqw"
    assert manifest.audio_language == "rus"
    assert len(manifest.chapters) == 2

    # Fallback chunking without embedded chapters
    probe_json["chapters"] = []
    monkeypatch.setattr(
        media.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            a[0], 0, stdout=json.dumps(probe_json), stderr=""
        ),
    )
    assert len(media.probe_video(video, fallback_chunk_seconds=60.0).chapters) == 3

    # ffprobe error
    monkeypatch.setattr(
        media.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, stdout="", stderr="bad file"),
    )
    with pytest.raises(MediaError, match="bad file"):
        media.probe_video(video)

    # ffmpeg extraction helpers & padding filters
    cmds: list[list[str]] = []

    def _fake_ffmpeg(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"encoded")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(media.subprocess, "run", _fake_ffmpeg)
    cache = tmp_path / "cache"
    ch = Chapter(index=1, title="Intro", start_seconds=0.0, end_seconds=88.9)

    assert media.extract_full_audio(video, cache, duration_seconds=5600.0).is_file()
    assert "24k" in cmds[-1]
    assert media.extract_chapter_audio(video, ch, cache).is_file()
    assert media.extract_chapter_proxy(
        video, ch, cache, visuals_mode="minimal", proxy_fps=0.5, max_height=720, crf=24
    ).is_file()
    assert "tpad=stop_mode=clone" in cmds[-1][cmds[-1].index("-vf") + 1]
    assert "apad=whole_dur=90.000" in cmds[-1][cmds[-1].index("-af") + 1]

    # Structured FFmpeg invocation ordering: input options before -i, filters and profile after
    inv = media.FfmpegInvocation(
        input_path=Path("/in.mp4"),
        output_path=Path("/out.mp4"),
        input_options=(("-ss", "10.000"),),
        video_filters=("fps=0.5", "scale=-2:720"),
        audio_filters=("apad=whole_dur=30.000",),
        output_options=tuple(media.ProxyVideoProfile(crf=24).to_args()),
    )
    argv = inv.to_argv()
    assert argv.index("-ss") < argv.index("-i") < argv.index("-vf") < argv.index("-c:v")
    assert argv[-1] == "/out.mp4"
    assert media.OpusAudioProfile(bitrate_kbps=32).to_args()[:4] == [
        "-vn",
        "-c:a",
        "libopus",
        "-b:a",
    ]

    # Failure raises MediaError and cleans temp file
    monkeypatch.setattr(
        media.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="ffmpeg failed"),
    )
    with pytest.raises(MediaError, match="ffmpeg failed"):
        media.extract_chapter_proxy(
            video,
            ch,
            cache,
            visuals_mode="minimal",
            proxy_fps=0.5,
            max_height=720,
            crf=24,
            force=True,
        )
