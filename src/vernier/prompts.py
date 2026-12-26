"""Backend-agnostic Markdown-structured prompt construction for Stage 2 and citation lookup."""

from __future__ import annotations

from vernier.media import format_timestamp
from vernier.models import (
    Chapter,
    ReferenceCandidate,
    SpeakerRoster,
    Stage1Result,
    VideoManifest,
    VisualsMode,
)


def _language_section(output_language: str) -> str:
    if output_language.lower() in ("source", "original", "auto"):
        return (
            "## Language\n"
            "- Keep the transcript in the primary spoken language without translating.\n"
            "- Leave `translated_video_title` and `translated_chapter_title` as `null`.\n"
            "- Use standard spelling, diacritics, and italics for foreign terms and titles."
        )

    return (
        f"## Language (`{output_language}`)\n"
        f"- Write `prose_markdown` in natural, idiomatic `{output_language}`.\n"
        f"- If the primary spoken language differs from `{output_language}`: translate all "
        "non-omitted speech faithfully without summarizing; populate `translated_chapter_title` "
        "and `translated_video_title` when those titles are in another language; log only genuine "
        "ASR/factual errors in `corrections`, not routine translations.\n"
        f"- If the primary spoken language is already `{output_language}`: keep intentional "
        "foreign words/phrases verbatim in italics with native diacritics, and leave the "
        "translated title fields `null`."
    )


def _visual_section(visuals_mode: VisualsMode) -> str:
    if visuals_mode == "none":
        return (
            "## Visual Notes\n"
            "- Audio-only mode: emit no `> Visual:` blockquotes and return an empty `visual_aids` list."
        )

    if visuals_mode == "minimal":
        return (
            "## Visual Notes (Minimal)\n"
            "- Use standalone Markdown blockquotes (`> Visual: ...`, blank line before/after, "
            "no bolding) sparingly and mirror each in `visual_aids`.\n"
            "- In Chapter 1, at most one brief opening scene note if helpful; ignore talking-head "
            "camera cuts and static backgrounds thereafter.\n"
            "- Add a note only for genuinely load-bearing visuals (physical demonstrations, "
            "diagrams, screen shares, or on-screen graphics carrying unspoken information). Quote "
            "on-screen text verbatim only when sharp and clearly legible."
        )

    return (
        "## Visual Notes\n"
        "- Insert standalone Markdown blockquotes (`> Visual: ...`, blank line before/after, no "
        "bolding) immediately adjacent to the relevant paragraph, and mirror each in `visual_aids`.\n"
        "- Include a note only when on-screen visuals carry information not spoken aloud "
        "(diagrams, covers, headlines, demonstrations, unnamed figures, visual gags; for "
        "interviews, at most one brief opening scene note). Ignore ambient B-roll and transitions.\n"
        "- Quote on-screen text verbatim only when unmistakably legible; never guess blurry text."
    )


def _sponsor_section(skip_sponsors: bool, *, include_subtitles: bool) -> str:
    if not skip_sponsors:
        return (
            "## Sponsor Segments\n"
            "- Transcribe all spoken content including sponsor reads verbatim and leave "
            "`omitted_segments` empty."
        )

    lines = [
        "## Sponsor Segments",
        "- Omit paid third-party sponsor ad reads (promo URLs/QR codes, paid-promotion overlays, "
        "product B-roll, ad segues). Keep organic discussion of tools, books, or companies "
        "relevant to the topic and brief creator self-plugs (Patreon/Substack); when uncertain, "
        "keep the speech verbatim.",
        "- In `prose_markdown`, replace each omitted ad read in place with a standalone "
        "blockquote `> Sponsor segment omitted: <Sponsor>.` (or `> Sponsor segment omitted.` if "
        "unnamed). Emit no `> Visual:` notes or `visual_aids` for sponsor visuals.",
        "- Record each skipped span in `omitted_segments` with chapter-relative `start_mmss`, "
        "`end_mmss`, `sponsor`, and `reason`.",
    ]
    if include_subtitles:
        lines.append(
            "- In `subtitle_cues`, emit no cues or placeholders during omitted sponsor segments."
        )
    return "\n".join(lines)


def _reference_section(extract_citations: bool) -> str:
    if not extract_citations:
        return ""
    return (
        "## Citations & Reference Extraction\n"
        "- Extract distinct external works cited in this chapter — especially journal articles, "
        "papers, books, and other videos/interviews identified by on-screen title/creator/year "
        "overlays or explicit spoken mentions — into `references`.\n"
        "- Give each entry a short lowercase ASCII `key` (e.g. `kahneman-2011`), exact `title`, "
        "`creator`, `year`, `kind`, and brief `context`. Do not invent URLs.\n"
        "- Place a matching inline Markdown footnote anchor `[^key]` in `prose_markdown` at the "
        "relevant sentence or visual note (never inside `subtitle_cues`)."
    )


def _subtitle_section(include_subtitles: bool, *, skip_sponsors: bool) -> str:
    if not include_subtitles:
        return ""
    scope = "all non-omitted dialogue" if skip_sponsors else "all spoken dialogue"
    return (
        "## Timed Subtitles (`subtitle_cues`)\n"
        f"- Emit chronological cues covering {scope} in the target language, grounded in the "
        "raw audio and Stage 1 word timings.\n"
        "- Keep cues concise (1-2 short lines, roughly 35-84 chars, 1.5-6 s) and split on "
        "speaker changes.\n"
        "- Set `speaker` to the exact roster name; never put speaker names inside `text`."
    )


def build_stage2_prompts(
    manifest: VideoManifest,
    chapter: Chapter,
    stage1: Stage1Result,
    *,
    visuals_mode: VisualsMode,
    output_language: str,
    speaker_roster: SpeakerRoster | None,
    include_subtitles: bool,
    skip_sponsors: bool = True,
    extract_citations: bool = False,
    extra_instructions: str = "",
) -> tuple[str, str]:
    """Build concise Markdown-structured system and user prompts for Stage 2 refinement."""
    has_video = visuals_mode != "none"
    media_desc = (
        "a chapter video clip (frames + raw audio)"
        if has_video
        else "the chapter's raw audio track (audio-only)"
    )
    speech_scope = "all substantive (non-sponsor) speech" if skip_sponsors else "all spoken content"
    modality = "audio and visuals" if has_video else "audio"

    sections = [
        (
            "# Role\n"
            f"You are an editor turning {media_desc} and a verbatim Stage 1 transcript into a "
            "clean, faithful transcript for readers."
        ),
        (
            "## Fidelity & Voice\n"
            f"- Cover 100% of {speech_scope} from start to finish without summarizing, omitting "
            "arguments, or censoring profanity.\n"
            "- Preserve speaker cadence while cleaning up punctuation, paragraph breaks, and ASR "
            "stutters.\n"
            "- Format mathematical expressions and equations using LaTeX (`$...$` inline or "
            "`$$...$$` display) rather than Unicode subscripts/superscripts."
        ),
        _language_section(output_language),
        (
            "## Speakers\n"
            "- Populate `speakers_identified` using real names from metadata, introductions, or "
            "on-screen graphics when known. Use the locked speaker roster verbatim when provided.\n"
            "- Solo monologue (1 speaker): plain prose paragraphs with no speaker prefix.\n"
            "- Multi-speaker (2+ speakers): start new turns with `**Name:** ` only on speaker "
            "change."
        ),
        _visual_section(visuals_mode),
        (
            "## Corrections & Uncertainties\n"
            f"- Cross-check proper nouns, technical terms, numbers, and accented words against "
            f"the raw {modality}; fix errors in `prose_markdown` and log them in `corrections`.\n"
            "- Mark genuinely unresolved words inline as `(? unclear: best guess)` and log them "
            "in `uncertainties`."
        ),
        _sponsor_section(skip_sponsors, include_subtitles=include_subtitles),
    ]

    ref_sec = _reference_section(extract_citations)
    if ref_sec:
        sections.append(ref_sec)

    sub_sec = _subtitle_section(include_subtitles, skip_sponsors=skip_sponsors)
    if sub_sec:
        sections.append(sub_sec)

    cleaned_extra = extra_instructions.strip()
    if cleaned_extra:
        sections.append(f"## Additional Instructions\n{cleaned_extra}")

    system_instruction = "\n\n".join(sections) + "\n"

    ctx_lines = [
        "## Chapter Context",
        f"- **Video:** {manifest.title}",
        f"- **Creator:** {manifest.artist or 'Unknown'}",
        f"- **Chapter:** {chapter.index} of {len(manifest.chapters)} — {chapter.title}",
        f"- **Target output language:** {output_language}",
        (
            f"- **Span:** {format_timestamp(chapter.start_seconds)}–"
            f"{format_timestamp(chapter.end_seconds)} "
            f"(clip duration {format_timestamp(chapter.duration_seconds)}; use clip-local "
            f"timestamps 0:00–{format_timestamp(chapter.duration_seconds)} in JSON fields)"
        ),
    ]
    if manifest.audio_language:
        ctx_lines.append(f"- **Container audio language:** {manifest.audio_language}")
    if stage1.detected_languages:
        ctx_lines.append(
            f"- **Stage 1 detected languages:** {', '.join(stage1.detected_languages)}"
        )

    user_sections = ["\n".join(ctx_lines)]

    if speaker_roster is not None and speaker_roster.speakers:
        roster_lines = ["## Locked Speaker Roster"]
        for sp in speaker_roster.speakers:
            roster_lines.append(f"- **{sp.name}** ({sp.role}): {sp.identifying_cues}")
        if speaker_roster.is_multi_speaker:
            roster_lines.append(
                "Format `prose_markdown` as multi-speaker dialogue (`**Name:** ` on speaker change)."
            )
        else:
            roster_lines.append(
                "Format `prose_markdown` as a solo monologue (no speaker prefixes)."
            )
        user_sections.append("\n".join(roster_lines))

    if manifest.description:
        user_sections.append(f"## Video Description (Context Only)\n{manifest.description[:1800]}")

    stage1_block = "\n".join(stage1.timestamped_lines)
    user_sections.append(f"## Stage 1 Verbatim Transcript (Clip-Local Timestamps)\n{stage1_block}")
    user_sections.append("Return the structured JSON response for this chapter.")

    return system_instruction, "\n\n".join(user_sections) + "\n"


def build_citation_lookup_prompts(
    candidate: ReferenceCandidate,
    *,
    video_title: str,
) -> tuple[str, str]:
    """Build prompts for search-grounded canonical URL lookup of a single ReferenceCandidate."""
    system_instruction = (
        "# Role\n"
        "You resolve a bibliographic or video reference to its single canonical URL using web "
        "search.\n\n"
        "## Rules\n"
        '- Return `confidence: "high"` and the direct canonical URL only when you find an '
        "unambiguous match for the exact work (e.g. original YouTube/Vimeo watch page, DOI, "
        "journal/arXiv/PubMed page, or official publisher page).\n"
        "- Never return search-results URLs (such as Google, YouTube search, or Google Scholar "
        "queries) and never guess or construct URLs from memory.\n"
        "- If you cannot identify the exact source with high confidence, set `confidence` to "
        '`"low"` or `"medium"` and `url` to `null`.'
    )
    details = [
        "## Reference To Resolve",
        f"- **Title:** {candidate.title}",
        f"- **Kind:** {candidate.kind}",
    ]
    if candidate.creator:
        details.append(f"- **Creator / Publication:** {candidate.creator}")
    if candidate.year:
        details.append(f"- **Year:** {candidate.year}")
    if candidate.context:
        details.append(f"- **Context in video:** {candidate.context}")
    details.append(f"- **Source video title:** {video_title}")
    return system_instruction, "\n".join(details) + "\n"
