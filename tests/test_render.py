"""Tests for Markdown transcript, optional review log, and ASS subtitle renderers."""

from __future__ import annotations

from pathlib import Path

import pytest

from vernier.config import AssStyleConfig
from vernier.models import (
    Chapter,
    CorrectionEntry,
    OmittedSegment,
    ReferenceCandidate,
    ResolvedCitation,
    SpeakerProfile,
    SpeakerRoster,
    Stage1Result,
    Stage2Payload,
    Stage2Result,
    SubtitleCue,
    UncertaintyEntry,
    VideoManifest,
    VisualAidEntry,
    WordTiming,
)
from vernier.render.ass import (
    format_ass_timestamp,
    hex_to_ass_color,
    render_ass_subtitles,
    sanitize_ass_text,
)
from vernier.render.markdown import render_markdown_transcript, render_review_markdown


def test_ass_color_bgr_conversion_and_timestamp_rounding() -> None:
    # ASS colors are &HAABBGGRR (BGR, not RGB)
    assert hex_to_ass_color("#FFFF55") == "&H0055FFFF"  # Yellow
    assert hex_to_ass_color("#66FF66") == "&H0066FF66"  # Green
    assert hex_to_ass_color("#55FFFF") == "&H00FFFF55"  # Cyan
    assert hex_to_ass_color("#000000", alpha=128) == "&H80000000"
    with pytest.raises(ValueError):
        hex_to_ass_color("yellow")
    with pytest.raises(ValueError):
        hex_to_ass_color("#FFFFFF", alpha=300)

    assert format_ass_timestamp(0.0) == "0:00:00.00"
    assert format_ass_timestamp(83.456) == "0:01:23.46"
    assert format_ass_timestamp(59.999) == "0:01:00.00"  # Carries cleanly, never .100
    assert format_ass_timestamp(3723.5) == "1:02:03.50"

    assert sanitize_ass_text("**Ivan Denisov:** Line one\nLine {two}") == r"Line one\NLine (two)"


def test_render_markdown_review_and_ass_outputs(tmp_path: Path) -> None:
    manifest = VideoManifest(
        source_path="/tmp/kb.mp4",
        title="Армейский гиревой рывок",
        artist="IvanDenisov KettlebellClub",
        audio_language="rus",
        source_url="https://www.youtube.com/watch?v=n8h3YJoUWPw",
        duration_seconds=300.0,
        chapters=[
            Chapter(index=1, title="Знакомство", start_seconds=0.0, end_seconds=90.0),
            Chapter(index=2, title="История", start_seconds=90.0, end_seconds=300.0),
        ],
    )
    roster = SpeakerRoster(
        is_multi_speaker=True,
        speakers=[
            SpeakerProfile(name="Ivan Denisov", role="host", identifying_cues="right"),
            SpeakerProfile(name="Dmitry Shevelev", role="guest", identifying_cues="left"),
        ],
    )
    s1 = Stage1Result(
        chapter_index=0,
        model="gemini-transcribe-1",
        detected_languages=["ru"],
        full_text="Привет",
        words=[WordTiming(word="Привет", start_seconds=1.0, end_seconds=1.4)],
    )
    s2_ch1 = Stage2Result(
        chapter_index=1,
        model="gemini-4-neon",
        visuals_mode="minimal",
        output_language="en",
        fps=0.25,
        media_resolution="low",
        thinking_level="medium",
        has_subtitles=True,
        payload=Stage2Payload(
            translated_video_title="Military Kettlebell Snatch",
            translated_chapter_title="Introducing Dmitry Shevelev",
            speakers_identified=roster.speakers,
            prose_markdown=(
                "> Visual: Studio podcast table.\n\n"
                "**Ivan Denisov:** Welcome, Dmitry.\n\n"
                "**Dmitry Shevelev:** Good evening."
            ),
            corrections=[
                CorrectionEntry(
                    timestamp_mmss="0:03",
                    stage1_text="мял",
                    corrected_text="поднял",
                    evidence="audio",
                    rationale="Clipped first syllable.",
                )
            ],
            visual_aids=[
                VisualAidEntry(
                    timestamp_mmss="0:02",
                    description="Studio podcast table.",
                    why_load_bearing="Sets the scene.",
                ),
                VisualAidEntry(
                    timestamp_mmss="0:04",
                    description="Lower-third title card.",
                    why_load_bearing="Shows credentials.",
                ),
            ],
            uncertainties=[UncertaintyEntry(timestamp_mmss="0:50", excerpt="term", note="mumbled")],
            omitted_segments=[
                OmittedSegment(
                    start_mmss="0:20",
                    end_mmss="0:45",
                    sponsor="Brilliant",
                    reason="Paid promo banner and QR code on screen.",
                )
            ],
            subtitle_cues=[
                SubtitleCue(
                    start_mmss="0:01.0",
                    end_mmss="0:03.5",
                    speaker="Ivan Denisov",
                    text="Welcome, Dmitry.",
                ),
                SubtitleCue(
                    start_mmss="0:04.0",
                    end_mmss="0:06.2",
                    speaker="Dmitry Shevelev",
                    text="Good evening.",
                ),
            ],
        ),
    )

    # Markdown transcript: translated H1 above linked literal title, no boilerplate
    md_path = render_markdown_transcript(manifest, {1: s2_ch1}, roster, tmp_path / "kb.md")
    md_text = md_path.read_text(encoding="utf-8")
    assert md_text.startswith(
        "# Military Kettlebell Snatch\n\n"
        "*[Армейский гиревой рывок](https://www.youtube.com/watch?v=n8h3YJoUWPw)*\n"
    )
    assert "- **Creator:** IvanDenisov KettlebellClub\n" in md_text
    assert "- **Speakers:** Ivan Denisov, Dmitry Shevelev\n" in md_text
    assert "- **Duration:** 5:00\n" in md_text
    assert "## 1. Introducing Dmitry Shevelev (0:00–1:30)" in md_text

    # Same-language linked H1 escapes square brackets cleanly
    mono = VideoManifest(
        source_path="/tmp/en.mp4",
        title="[Live] Frontier AI",
        source_url="https://www.youtube.com/watch?v=NEU1LLmMOqw",
        duration_seconds=60.0,
        chapters=[Chapter(index=1, title="Intro", start_seconds=0.0, end_seconds=60.0)],
    )
    mono_s2 = Stage2Result(
        chapter_index=1,
        model="gemini-4-neon",
        payload=Stage2Payload(prose_markdown="Hello."),
    )
    mono_md = render_markdown_transcript(mono, {1: mono_s2}, None, tmp_path / "en.md").read_text(
        encoding="utf-8"
    )
    assert mono_md.startswith(
        "# [\\[Live\\] Frontier AI](https://www.youtube.com/watch?v=NEU1LLmMOqw)\n"
    )

    # Review log includes only Stage-2-processed chapters when Stage 2 ran
    rev_text = render_review_markdown(
        manifest, s1, {1: s1, 2: s1}, {1: s2_ch1}, roster, tmp_path / "kb.review.md"
    ).read_text(encoding="utf-8")
    assert "## Chapter 1:" in rev_text
    assert "## Chapter 2:" not in rev_text
    assert "| 0:03 | `мял` | `поднял` | **audio** |" in rev_text
    assert "### Omitted Sponsor Segments (1)" in rev_text
    assert "**0:20–0:45 (Brilliant):** Paid promo banner" in rev_text

    # All-sponsor chapter fallback in Markdown emits placeholder blockquote; ASS emits none
    sponsor_only_s2 = Stage2Result(
        chapter_index=1,
        model="gemini-4-neon",
        skip_sponsors=True,
        payload=Stage2Payload(
            prose_markdown="",
            omitted_segments=[
                OmittedSegment(
                    start_mmss="0:00", end_mmss="0:30", sponsor="Brilliant", reason="Ad"
                ),
                OmittedSegment(start_mmss="0:30", end_mmss="0:45", sponsor="Unknown", reason="Ad"),
            ],
        ),
    )
    sponsor_md = render_markdown_transcript(
        mono, {1: sponsor_only_s2}, None, tmp_path / "sponsor.md"
    ).read_text(encoding="utf-8")
    assert "> Sponsor segment omitted: Brilliant." in sponsor_md
    assert "> Sponsor segment omitted." in sponsor_md

    # ASS subtitles: Helvetica, Yellow Speaker1, Green Speaker2, top VisualNote, no inline speaker names
    ass_text = render_ass_subtitles(
        manifest, {1: s2_ch1}, roster, AssStyleConfig(), tmp_path / "kb.ass"
    ).read_text(encoding="utf-8")
    assert "ScriptType: v4.00+" in ass_text
    assert "Style: Speaker1,Helvetica,54,&H0055FFFF," in ass_text
    assert "Style: Speaker2,Helvetica,54,&H0066FF66," in ass_text
    assert "Style: VisualNote,Helvetica,40,&H00E8E8E8," in ass_text
    assert (
        "Dialogue: 0,0:00:01.00,0:00:03.50,Speaker1,Ivan Denisov,0,0,0,,Welcome, Dmitry."
        in ass_text
    )
    assert (
        "Dialogue: 0,0:00:04.00,0:00:06.20,Speaker2,Dmitry Shevelev,0,0,0,,Good evening."
        in ass_text
    )
    assert "**Ivan Denisov:**" not in ass_text
    # First visual note (0:02..0:06.5) trimmed to 0:03.95 so it doesn't collide with note at 0:04
    assert (
        "Dialogue: 1,0:00:02.00,0:00:03.95,VisualNote,Visual,0,0,0,,Visual: Studio podcast table."
        in ass_text
    )
    assert "Sponsor segment omitted" not in ass_text
    assert "Brilliant" not in ass_text

    # Edge cases: no roster + unparseable/empty cues + extra discovered speaker + end-of-chapter visual
    edge_s2 = Stage2Result(
        chapter_index=1,
        model="gemini-4-neon",
        has_subtitles=True,
        payload=Stage2Payload(
            prose_markdown="Solo.",
            subtitle_cues=[
                SubtitleCue(start_mmss="bad", end_mmss="0:02", speaker="A", text="Skip bad ts"),
                SubtitleCue(start_mmss="0:02", end_mmss="0:01", speaker="Guest", text="   "),
                SubtitleCue(start_mmss="0:03", end_mmss="0:01", speaker="Guest", text="Auto end."),
            ],
            visual_aids=[
                VisualAidEntry(timestamp_mmss="bad", description="Skip", why_load_bearing="x"),
                VisualAidEntry(
                    timestamp_mmss="1:29.9", description="Too late", why_load_bearing="x"
                ),
                VisualAidEntry(timestamp_mmss="0:10", description="   ", why_load_bearing="x"),
            ],
        ),
    )
    edge_ass = render_ass_subtitles(
        manifest, {1: edge_s2}, None, AssStyleConfig(), tmp_path / "edge.ass"
    ).read_text(encoding="utf-8")
    assert "Dialogue: 0,0:00:03.00,0:00:05.50,Speaker1,Guest,0,0,0,,Auto end." in edge_ass
    assert "Skip bad ts" not in edge_ass
    assert "Too late" not in edge_ass

    # Empty cues still emits valid default Speaker1 style
    empty_ass = render_ass_subtitles(
        manifest,
        {1: Stage2Result(chapter_index=1, model="m", payload=Stage2Payload(prose_markdown="x"))},
        None,
        AssStyleConfig(),
        tmp_path / "empty.ass",
    ).read_text(encoding="utf-8")
    assert "Style: Speaker1,Helvetica," in empty_ass


def test_markdown_footnotes_deduplication_and_stripping(tmp_path: Path) -> None:
    manifest = VideoManifest(
        source_path="/tmp/doc.mp4",
        title="Documentary",
        duration_seconds=120.0,
        chapters=[
            Chapter(index=1, title="Part 1", start_seconds=0.0, end_seconds=60.0),
            Chapter(index=2, title="Part 2", start_seconds=60.0, end_seconds=120.0),
        ],
    )
    ref_v = ReferenceCandidate(
        key="clip-a", title="Original Interview", creator="Archive", year="1999", kind="video"
    )
    ref_u = ReferenceCandidate(key="unanchored", title="Journal Study", creator="Doe", year="2020")
    ref_bad = ReferenceCandidate(key="missing", title="Ambiguous Clip")

    s2_1 = Stage2Result(
        chapter_index=1,
        model="m",
        payload=Stage2Payload(
            prose_markdown="First mention [^clip-a] and uncertain [^missing].",
            references=[ref_v, ref_u, ref_bad],
        ),
    )
    ref_v_alt = ReferenceCandidate(
        key="clip-dup", title="Slightly Different Title", creator="Archive", year="1999"
    )
    s2_2 = Stage2Result(
        chapter_index=2,
        model="m",
        payload=Stage2Payload(
            prose_markdown="Repeated reference [^clip-dup].",
            references=[ref_v_alt],
        ),
    )
    cites = {
        "d1": ResolvedCitation(
            dedup_id="d1",
            candidate=ref_v,
            status="verified",
            url="https://www.youtube.com/watch?v=abc123",
            canonical_title="Original Interview",
            source_label="Archive, 1999",
            confidence="high",
        ),
        "d1_same_url": ResolvedCitation(
            dedup_id="d1_same_url",
            candidate=ref_v_alt,
            status="verified",
            url="https://youtu.be/abc123?t=42",
            canonical_title="Original Interview (Mirror Label)",
            source_label="Archive, 1999",
            confidence="high",
        ),
        "d2": ResolvedCitation(
            dedup_id="d2",
            candidate=ref_u,
            status="verified",
            url="https://doi.org/10.1000/test",
            canonical_title="Journal Study",
            confidence="high",
        ),
        "d3": ResolvedCitation(
            dedup_id="d3",
            candidate=ref_bad,
            status="omitted",
            confidence="low",
            rationale="ambiguous",
        ),
    }
    key_map = {
        (1, "clip-a"): "d1",
        (2, "clip-dup"): "d1_same_url",
        (1, "unanchored"): "d2",
        (1, "missing"): "d3",
    }

    md = render_markdown_transcript(
        manifest,
        {1: s2_1, 2: s2_2},
        None,
        tmp_path / "doc.md",
        citations=cites,
        reference_key_map=key_map,
    ).read_text(encoding="utf-8")
    assert "First mention [^1] and uncertain." in md
    assert "Repeated reference [^1]." in md
    assert "[^missing]" not in md
    assert "## Footnotes" in md
    assert (
        "[^1]: [Original Interview](https://www.youtube.com/watch?v=abc123) — Archive, 1999" in md
    )
    assert "- [Journal Study](https://doi.org/10.1000/test) — Doe, 2020" in md

    rev = render_review_markdown(
        manifest, None, {}, {1: s2_1}, None, tmp_path / "doc.review.md", citations=cites
    ).read_text(encoding="utf-8")
    assert "## Citation Resolution (3 verified, 1 omitted)" in rev
    assert "**Omitted:** Ambiguous Clip (low) — ambiguous" in rev
