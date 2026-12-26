"""End-to-end pipeline and CLI tests using lightweight stub backends."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from vernier import cli, pipeline
from vernier.backends.base import CitationResolveRequest, RefineRequest, TranscribeRequest
from vernier.models import (
    Chapter,
    ReferenceCandidate,
    ResolvedCitation,
    SpeakerProfile,
    SpeakerRoster,
    Stage1Result,
    Stage2Payload,
    Stage2Result,
    SubtitleCue,
    VideoManifest,
    WordTiming,
)


class _StubTranscriber:
    name = "stub-s1"

    def __init__(self, result: Stage1Result) -> None:
        self.result = result
        self.calls = 0

    def preflight(self) -> None:
        return None

    def transcribe(self, request: TranscribeRequest) -> tuple[Stage1Result, dict[str, Any]]:
        self.calls += 1
        return self.result, {"stub": True}


class _StubRefiner:
    name = "stub-s2"

    def __init__(self) -> None:
        self.seen_rosters: dict[int, SpeakerRoster | None] = {}
        self.seen_subtitles: list[bool] = []
        self.seen_skip_sponsors: list[bool] = []
        self.seen_citations: list[bool] = []
        self.seen_instructions: list[str] = []

    def preflight(self) -> None:
        return None

    def refine(self, request: RefineRequest) -> Stage2Result:
        ch = request.chapter
        self.seen_rosters[ch.index] = request.speaker_roster
        self.seen_subtitles.append(request.include_subtitles)
        self.seen_skip_sponsors.append(request.skip_sponsors)
        self.seen_citations.append(request.extract_citations)
        self.seen_instructions.append(request.extra_instructions)
        cues = (
            [
                SubtitleCue(
                    start_mmss="0:01",
                    end_mmss="0:03",
                    speaker="Alice",
                    text=f"Chapter {ch.index} text.",
                )
            ]
            if request.include_subtitles
            else []
        )
        refs = (
            [
                ReferenceCandidate(
                    key="paper-1",
                    title="Seminal Paper",
                    creator="Smith",
                    year="2020",
                    kind="paper",
                )
            ]
            if request.extract_citations and ch.index == 1
            else []
        )
        prose = (
            f"**Alice:** Chapter {ch.index} text [^paper-1]."
            if refs
            else f"**Alice:** Chapter {ch.index} text."
        )
        return Stage2Result(
            chapter_index=ch.index,
            backend=self.name,
            model="stub-model",
            visuals_mode=request.visuals_mode,
            output_language=request.output_language,
            fps=request.fps,
            media_resolution=request.media_resolution,
            thinking_level=request.thinking_level,
            has_subtitles=request.include_subtitles,
            skip_sponsors=request.skip_sponsors,
            citations_enabled=request.extract_citations,
            extra_instructions=request.extra_instructions,
            payload=Stage2Payload(
                speakers_identified=[
                    SpeakerProfile(name="Alice", role="host", identifying_cues="left"),
                    SpeakerProfile(name="Bob", role="guest", identifying_cues="right"),
                ],
                prose_markdown=prose,
                subtitle_cues=cues,
                references=refs,
            ),
        )


class _StubCitationResolver:
    name = "stub-cite"

    def __init__(self, *, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def preflight(self) -> None:
        return None

    def resolve(self, request: CitationResolveRequest) -> ResolvedCitation:
        self.calls += 1
        if self.fail:
            raise RuntimeError("network down")
        return ResolvedCitation(
            dedup_id=request.dedup_id,
            candidate=request.candidate,
            status="verified",
            url="https://doi.org/10.1000/seminal",
            canonical_title=request.candidate.title,
            source_label="Smith, 2020",
            confidence="high",
        )


def test_help_compact_and_full(capsys: pytest.CaptureFixture[str]) -> None:
    short_help = cli.build_parser(show_all=False).format_help()
    assert short_help.startswith("Two-stage multimodal video transcription and subtitle CLI.")
    assert "usage: vernier [OPTIONS] VIDEO" in short_help
    assert "--citations" in short_help
    assert "--help-all" in short_help
    assert "--fps" not in short_help

    with pytest.raises(SystemExit) as exc:
        cli.main(["--help-all"])
    assert exc.value.code == 0
    full_help = capsys.readouterr().out
    assert "Visual tuning:" in full_help
    assert "--fps" in full_help
    assert "Backends and models:" in full_help
    assert "Pipeline and cache control:" in full_help


def test_resolve_output_paths_sibling_and_overrides(tmp_path: Path) -> None:
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"mp4")

    # Default: sibling .md, review off
    p = pipeline.resolve_output_paths(video, transcript=True, subtitles=False, review=False)
    assert p.markdown == tmp_path / "talk.md"
    assert p.ass is None
    assert p.review is None

    # Both outputs + review enabled
    p2 = pipeline.resolve_output_paths(video, transcript=True, subtitles=True, review=True)
    assert p2.markdown == tmp_path / "talk.md"
    assert p2.ass == tmp_path / "talk.ass"
    assert p2.review == tmp_path / "talk.review.md"

    # Explicit directory override
    out_dir = tmp_path / "dest"
    out_dir.mkdir()
    p3 = pipeline.resolve_output_paths(
        video, transcript=False, subtitles=True, review=False, output_override=out_dir
    )
    assert p3.ass == out_dir / "talk.ass"

    # Explicit single-file override
    custom = tmp_path / "custom_name.ass"
    p4 = pipeline.resolve_output_paths(
        video, transcript=False, subtitles=True, review=True, output_override=custom
    )
    assert p4.ass == custom
    assert p4.review == tmp_path / "custom_name.review.md"

    # Explicit multi-output stem override
    p5 = pipeline.resolve_output_paths(
        video, transcript=True, subtitles=True, review=False, output_override=custom
    )
    assert p5.markdown == tmp_path / "custom_name.md"
    assert p5.ass == tmp_path / "custom_name.ass"


def test_cli_end_to_end_md_then_ass_upgrade_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_cfg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))

    # Missing file returns exit code 2
    assert cli.main([str(tmp_path / "missing.mp4")]) == 2
    assert "Video file not found" in capsys.readouterr().err

    video = tmp_path / "interview.mp4"
    video.write_bytes(b"mp4")
    assert cli.main([str(video), "--fps", "0"]) == 2
    assert cli.main([str(video), "--workers", "0"]) == 2
    assert cli.main([str(video), "--no-transcript", "--no-subtitles"]) == 2

    manifest = VideoManifest(
        source_path=str(video),
        title="Interview",
        artist="Alice & Bob",
        duration_seconds=120.0,
        chapters=[
            Chapter(index=1, title="Ch1", start_seconds=0.0, end_seconds=60.0),
            Chapter(index=2, title="Ch2", start_seconds=60.0, end_seconds=120.0),
        ],
    )
    s1_full = Stage1Result(
        chapter_index=0,
        backend="stub-s1",
        model="stub",
        detected_languages=["en"],
        full_text="Hello there. Next part.",
        words=[
            WordTiming(word="Hello", start_seconds=1.0, end_seconds=1.5),
            WordTiming(word="there.", start_seconds=1.5, end_seconds=2.0),
            WordTiming(word="Next", start_seconds=61.0, end_seconds=61.5),
            WordTiming(word="part.", start_seconds=61.5, end_seconds=62.0),
        ],
    )

    monkeypatch.setattr(pipeline, "check_media_binaries", lambda **kw: None)
    monkeypatch.setattr(pipeline, "probe_video", lambda path, **kw: manifest)

    def _fake_full_audio(v: Path, cache: Path, **kw: Any) -> Path:
        p = cache / "full_audio.ogg"
        p.write_bytes(b"ogg")
        return p

    def _fake_proxy(v: Path, ch: Chapter, cache: Path, **kw: Any) -> Path:
        p = cache / f"ch{ch.index:02d}_proxy.mp4"
        p.write_bytes(b"mp4")
        return p

    monkeypatch.setattr(pipeline, "extract_full_audio", _fake_full_audio)
    monkeypatch.setattr(pipeline, "extract_chapter_proxy", _fake_proxy)

    stub_s1 = _StubTranscriber(s1_full)
    stub_s2 = _StubRefiner()
    stub_cite = _StubCitationResolver()
    monkeypatch.setattr(cli, "create_transcriber", lambda name, cfg: stub_s1)
    monkeypatch.setattr(cli, "create_refiner", lambda name, cfg: stub_s2)
    monkeypatch.setattr(cli, "create_citation_resolver", lambda name, cfg: stub_cite)

    # Dry run does not invoke backends
    assert cli.main([str(video), "--dry-run"]) == 0
    assert stub_s1.calls == 0

    # Default run writes sibling interview.md with verified footnotes, locks roster Ch1 -> Ch2
    assert cli.main([str(video), "--visuals", "minimal"]) == 0
    assert stub_s1.calls == 1
    assert stub_cite.calls == 1
    assert stub_s2.seen_rosters[1] is None
    assert stub_s2.seen_rosters[2] is not None
    assert [sp.name for sp in stub_s2.seen_rosters[2].speakers] == ["Alice", "Bob"]
    md_text = (tmp_path / "interview.md").read_text(encoding="utf-8")
    assert "## Footnotes" in md_text
    assert "[^1]: [Seminal Paper](https://doi.org/10.1000/seminal) — Smith, 2020" in md_text
    assert not (tmp_path / "interview.review.md").exists()
    assert not (tmp_path / "interview.ass").exists()

    # Running with --subtitles --no-transcript disables citations and upgrades Stage 2 for subtitles
    assert (
        cli.main([str(video), "--visuals", "minimal", "--subtitles", "--no-transcript", "--review"])
        == 0
    )
    assert stub_s1.calls == 1  # Stage 1 stayed cached
    assert stub_cite.calls == 1  # Citations disabled automatically in subtitle-only mode
    assert stub_s2.seen_subtitles[-2:] == [True, True]
    assert stub_s2.seen_citations[-2:] == [False, False]
    ass_path = tmp_path / "interview.ass"
    assert ass_path.is_file()
    assert (tmp_path / "interview.review.md").is_file()
    assert "Style: Speaker1,Helvetica," in ass_path.read_text(encoding="utf-8")
    assert stub_s2.seen_skip_sponsors[-2:] == [True, True]

    # Toggling --no-skip-sponsors and --instructions refreshes Stage 2 while keeping Stage 1 cached
    assert (
        cli.main(
            [
                str(video),
                "--visuals",
                "minimal",
                "--no-skip-sponsors",
                "--instructions",
                "Use Oxford commas.",
            ]
        )
        == 0
    )
    assert stub_s1.calls == 1
    assert stub_s2.seen_skip_sponsors[-2:] == [False, False]
    assert stub_s2.seen_instructions[-2:] == ["Use Oxford commas.", "Use Oxford commas."]


def test_cli_stages_audio_only_vocab_speakers_and_chapter_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg_cfg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))

    video = tmp_path / "pod.mp4"
    video.write_bytes(b"mp4")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("# comment\nVernier\n\nGnosticism\n", encoding="utf-8")

    # Missing vocab file fails cleanly with ConfigError exit code 2
    assert cli.main([str(video), "--vocab-file", str(tmp_path / "no_vocab.txt")]) == 2

    manifest = VideoManifest(
        source_path=str(video),
        title="Pod",
        duration_seconds=120.0,
        chapters=[
            Chapter(index=1, title="Part 1", start_seconds=0.0, end_seconds=60.0),
            Chapter(index=2, title="Part 2", start_seconds=60.0, end_seconds=120.0),
        ],
    )
    s1_full = Stage1Result(
        chapter_index=0,
        backend="stub-s1",
        model="stub",
        detected_languages=["en"],
        full_text="One. Two.",
        words=[
            WordTiming(word="One.", start_seconds=1.0, end_seconds=1.5),
            WordTiming(word="Two.", start_seconds=61.0, end_seconds=61.5),
        ],
    )

    monkeypatch.setattr(pipeline, "check_media_binaries", lambda **kw: None)
    monkeypatch.setattr(pipeline, "probe_video", lambda path, **kw: manifest)

    def _fake_audio(v: Path, *args: Any, **kw: Any) -> Path:
        cache = args[-1] if args else kw["cache_dir"]
        p = Path(cache) / f"audio_{len(args)}.ogg"
        p.write_bytes(b"ogg")
        return p

    monkeypatch.setattr(pipeline, "extract_full_audio", _fake_audio)
    monkeypatch.setattr(
        pipeline,
        "extract_chapter_audio",
        lambda v, ch, cache, **kw: (
            (cache / f"ch{ch.index:02d}.ogg").write_bytes(b"ogg"),
            cache / f"ch{ch.index:02d}.ogg",
        )[1],
    )

    seen_vocab: list[list[str]] = []

    class _RecordingTranscriber(_StubTranscriber):
        def transcribe(self, request: TranscribeRequest) -> tuple[Stage1Result, dict[str, Any]]:
            seen_vocab.append(list(request.custom_vocabulary))
            return super().transcribe(request)

    fail_ch2 = True

    class _FlakyRefiner(_StubRefiner):
        def refine(self, request: RefineRequest) -> Stage2Result:
            if fail_ch2 and request.chapter.index == 2:
                raise RuntimeError("transient chapter failure")
            return super().refine(request)

    s1_stub = _RecordingTranscriber(s1_full)
    s2_stub = _FlakyRefiner()
    cite_stub = _StubCitationResolver(fail=True)
    monkeypatch.setattr(cli, "create_transcriber", lambda name, cfg: s1_stub)
    monkeypatch.setattr(cli, "create_refiner", lambda name, cfg: s2_stub)
    monkeypatch.setattr(cli, "create_citation_resolver", lambda name, cfg: cite_stub)

    # Stage 2 before Stage 1 fails cleanly
    assert cli.main([str(video), "--stage", "stage2", "--visuals", "none"]) == 1

    # Stage 1 with vocab file and --review
    assert cli.main([str(video), "--stage", "stage1", "--vocab-file", str(vocab), "--review"]) == 0
    assert seen_vocab == [["Vernier", "Gnosticism"]]
    assert (tmp_path / "pod.review.md").is_file()

    # Prepare audio-only chapters
    assert cli.main([str(video), "--stage", "prepare", "--visuals", "none"]) == 0

    # Stage 2 with locked --speakers and failing ch2 returns 1 and still renders ch1
    assert (
        cli.main([str(video), "--stage", "stage2", "--visuals", "none", "--speakers", "Alice,Bob"])
        == 1
    )
    assert (tmp_path / "pod.md").is_file()
    assert s2_stub.seen_rosters[1] is not None
    assert [sp.name for sp in s2_stub.seen_rosters[1].speakers] == ["Alice", "Bob"]

    # Re-running resumes only failed ch2 and succeeds
    fail_ch2 = False
    assert (
        cli.main([str(video), "--stage", "stage2", "--visuals", "none", "--speakers", "Alice,Bob"])
        == 0
    )
    assert "Chapter 2 text." in (tmp_path / "pod.md").read_text(encoding="utf-8")
