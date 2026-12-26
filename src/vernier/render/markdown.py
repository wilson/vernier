"""Markdown transcript and audit review renderers."""

from __future__ import annotations

import re
from pathlib import Path

from vernier.citations import normalize_url_key
from vernier.media import format_timestamp, parse_mmss
from vernier.models import (
    Chapter,
    ResolvedCitation,
    SpeakerRoster,
    Stage1Result,
    Stage2Result,
    VideoManifest,
)
from vernier.render import pick_translated_video_title

_FOOTNOTE_ANCHOR_RE = re.compile(r"\[\^([A-Za-z0-9][A-Za-z0-9_-]{0,47})\]")
_SPACE_BEFORE_PUNCT_RE = re.compile(r" +([,.;:!?])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def _format_markdown_link(label: str, url: str) -> str:
    escaped = label.replace("[", r"\[").replace("]", r"\]")
    return f"[{escaped}]({url})"


def _format_dual_timestamp(local_mmss: str, chapter: Chapter) -> str:
    local_sec = parse_mmss(local_mmss)
    if local_sec is None:
        return local_mmss
    abs_ts = format_timestamp(chapter.start_seconds + local_sec)
    if chapter.start_seconds > 0.5:
        return f"{abs_ts} *(ch {format_timestamp(local_sec)})*"
    return abs_ts


def _format_citation_entry(citation: ResolvedCitation) -> str:
    title = (citation.canonical_title or citation.candidate.title).strip()
    link = _format_markdown_link(title, citation.url)
    label = citation.source_label.strip()
    if not label:
        parts = [
            p for p in (citation.candidate.creator.strip(), citation.candidate.year.strip()) if p
        ]
        label = ", ".join(parts)
    return f"{link} — {label}" if label else link


def _rewrite_chapter_footnotes(
    prose: str,
    *,
    chapter_index: int,
    citations: dict[str, ResolvedCitation] | None,
    reference_key_map: dict[tuple[int, str], str] | None,
    number_for_url: dict[str, int],
    ordered_footnotes: list[tuple[int, ResolvedCitation]],
) -> str:
    def _replace(match: re.Match[str]) -> str:
        slug = match.group(1).lower()
        dedup_id = (reference_key_map or {}).get((chapter_index, slug))
        resolved = (citations or {}).get(dedup_id) if dedup_id else None
        if (
            dedup_id is not None
            and resolved is not None
            and resolved.status == "verified"
            and resolved.url
        ):
            url_key = normalize_url_key(resolved.url)
            if url_key not in number_for_url:
                num = len(ordered_footnotes) + 1
                number_for_url[url_key] = num
                ordered_footnotes.append((num, resolved))
            return f"[^{number_for_url[url_key]}]"
        return ""

    rewritten = _FOOTNOTE_ANCHOR_RE.sub(_replace, prose)
    cleaned_lines = [
        _MULTI_SPACE_RE.sub(" ", _SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)).rstrip()
        for line in rewritten.splitlines()
    ]
    return "\n".join(cleaned_lines).strip()


def render_markdown_transcript(
    manifest: VideoManifest,
    stage2_by_ch: dict[int, Stage2Result],
    speaker_roster: SpeakerRoster | None,
    output_path: Path,
    *,
    citations: dict[str, ResolvedCitation] | None = None,
    reference_key_map: dict[tuple[int, str], str] | None = None,
) -> Path:
    """Render a reader-facing Markdown transcript to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = sorted(stage2_by_ch.keys())
    total = len(manifest.chapters)
    translated_title = pick_translated_video_title(manifest, stage2_by_ch)

    linked_original = (
        _format_markdown_link(manifest.title, manifest.source_url)
        if manifest.source_url
        else manifest.title
    )
    if translated_title:
        lines: list[str] = [f"# {translated_title}", "", f"*{linked_original}*", ""]
    else:
        lines = [f"# {linked_original}", ""]

    meta_bits: list[str] = []
    if manifest.artist:
        meta_bits.append(f"- **Creator:** {manifest.artist}")
    if speaker_roster and speaker_roster.is_multi_speaker and speaker_roster.speakers:
        names = ", ".join(sp.name for sp in speaker_roster.speakers)
        meta_bits.append(f"- **Speakers:** {names}")
    meta_bits.append(f"- **Duration:** {format_timestamp(manifest.duration_seconds)}")
    if completed and len(completed) < total:
        ch_list = ", ".join(str(i) for i in completed)
        meta_bits.append(f"- **Chapters included:** {ch_list} of {total}")
    lines.extend(meta_bits)
    lines.append("")

    number_for_url: dict[str, int] = {}
    ordered_footnotes: list[tuple[int, ResolvedCitation]] = []
    seen_chapter_dedups: list[str] = []

    for ch in manifest.chapters:
        s2 = stage2_by_ch.get(ch.index)
        if s2 is None:
            continue
        if reference_key_map:
            for ref in s2.payload.references:
                did = reference_key_map.get((ch.index, ref.key.strip().lower()))
                if did and did not in seen_chapter_dedups:
                    seen_chapter_dedups.append(did)

        display_title = (s2.payload.translated_chapter_title or "").strip() or ch.title
        lines.append(
            f"## {ch.index}. {display_title} "
            f"({format_timestamp(ch.start_seconds)}–{format_timestamp(ch.end_seconds)})"
        )
        lines.append("")
        prose = _rewrite_chapter_footnotes(
            s2.payload.prose_markdown.strip(),
            chapter_index=ch.index,
            citations=citations,
            reference_key_map=reference_key_map,
            number_for_url=number_for_url,
            ordered_footnotes=ordered_footnotes,
        )
        if prose:
            lines.append(prose)
        elif s2.payload.omitted_segments:
            for seg in s2.payload.omitted_segments:
                sponsor = seg.sponsor.strip()
                if sponsor and sponsor.casefold() != "unknown":
                    lines.append(f"> Sponsor segment omitted: {sponsor}.")
                else:
                    lines.append("> Sponsor segment omitted.")
        lines.append("")

    unanchored_verified: list[ResolvedCitation] = []
    seen_unanchored_urls: set[str] = set()
    if citations:
        for did in seen_chapter_dedups:
            cit = citations.get(did)
            if cit is None or cit.status != "verified" or not cit.url:
                continue
            url_key = normalize_url_key(cit.url)
            if url_key in number_for_url or url_key in seen_unanchored_urls:
                continue
            seen_unanchored_urls.add(url_key)
            unanchored_verified.append(cit)

    if ordered_footnotes or unanchored_verified:
        lines.append("## Footnotes")
        lines.append("")
        for num, cit in ordered_footnotes:
            lines.append(f"[^{num}]: {_format_citation_entry(cit)}")
        if ordered_footnotes and unanchored_verified:
            lines.append("")
        for cit in unanchored_verified:
            lines.append(f"- {_format_citation_entry(cit)}")
        lines.append("")

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output_path


def render_review_markdown(
    manifest: VideoManifest,
    full_stage1: Stage1Result | None,
    stage1_by_ch: dict[int, Stage1Result],
    stage2_by_ch: dict[int, Stage2Result],
    speaker_roster: SpeakerRoster | None,
    output_path: Path,
    *,
    citations: dict[str, ResolvedCitation] | None = None,
) -> Path:
    """Render an optional chapter-by-chapter verification and correction audit log."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = len(manifest.chapters)
    translated_title = pick_translated_video_title(manifest, stage2_by_ch)

    if translated_title:
        lines: list[str] = [
            f"# Review Log: {translated_title}",
            "",
            f"*Original title: {manifest.title}*",
            "",
        ]
    else:
        lines = [f"# Review Log: {manifest.title}", ""]

    if full_stage1 is not None:
        langs = ", ".join(full_stage1.detected_languages) or "auto"
        lines.append(
            f"- **Whole-video Stage 1 (`{full_stage1.backend}:{full_stage1.model}`):** "
            f"{len(full_stage1.words):,} word timings · langs={langs} · "
            f"in={full_stage1.usage.prompt_tokens:,} / out={full_stage1.usage.output_tokens:,} tok · "
            f"{full_stage1.usage.elapsed_seconds:.1f}s"
        )
    if speaker_roster and speaker_roster.speakers:
        roster_summary = "; ".join(
            f"{sp.name} ({sp.role}: {sp.identifying_cues})" for sp in speaker_roster.speakers
        )
        lines.append(
            f"- **Locked Speaker Roster (multi={speaker_roster.is_multi_speaker}):** "
            f"{roster_summary}"
        )
    if stage2_by_ch:
        s2_in = sum(s.usage.prompt_tokens for s in stage2_by_ch.values())
        s2_th = sum(s.usage.thoughts_tokens for s in stage2_by_ch.values())
        s2_out = sum(s.usage.output_tokens for s in stage2_by_ch.values())
        s2_corr = sum(len(s.payload.corrections) for s in stage2_by_ch.values())
        s2_vis = sum(len(s.payload.visual_aids) for s in stage2_by_ch.values())
        s2_unc = sum(len(s.payload.uncertainties) for s in stage2_by_ch.values())
        s2_omit = sum(len(s.payload.omitted_segments) for s in stage2_by_ch.values())
        omit_summary = f" · {s2_omit} omitted sponsor(s)" if s2_omit else ""
        lines.append(
            f"- **Stage 2 Totals ({len(stage2_by_ch)}/{total} chapters):** "
            f"in={s2_in:,} / thoughts={s2_th:,} / out={s2_out:,} tok · "
            f"{s2_corr} corrections · {s2_vis} visual aids · {s2_unc} uncertainties{omit_summary}"
        )
    lines.append("")

    chapters_to_report = (
        [ch for ch in manifest.chapters if ch.index in stage2_by_ch]
        if stage2_by_ch
        else [ch for ch in manifest.chapters if ch.index in stage1_by_ch]
    )

    for ch in chapters_to_report:
        s1 = stage1_by_ch.get(ch.index)
        s2 = stage2_by_ch.get(ch.index)
        heading_title = ch.title
        if s2 and s2.payload.translated_chapter_title:
            heading_title = f"{s2.payload.translated_chapter_title} *(orig: {ch.title})*"
        lines.append(
            f"## Chapter {ch.index}: {heading_title} "
            f"({format_timestamp(ch.start_seconds)}–{format_timestamp(ch.end_seconds)})"
        )
        lines.append("")

        if s1 is not None:
            lines.append(f"- **Stage 1 slice:** {len(s1.words):,} words")
        if s2 is not None:
            fps_s = f"fps={s2.fps:g}" if s2.fps is not None else "audio-only"
            lines.append(
                f"- **Stage 2 (`{s2.backend}:{s2.model}`, visuals={s2.visuals_mode}, {fps_s}, "
                f"res={s2.media_resolution}, thinking={s2.thinking_level}, "
                f"out_lang={s2.output_language}):** "
                f"in={s2.usage.prompt_tokens:,} / thoughts={s2.usage.thoughts_tokens:,} / "
                f"out={s2.usage.output_tokens:,} tok · {s2.usage.elapsed_seconds:.1f}s"
            )
        lines.append("")

        if s2 is not None:
            visual_fixes = [c for c in s2.payload.corrections if c.evidence in ("visual", "both")]
            lines.append(
                f"### Corrections ({len(s2.payload.corrections)} total, "
                f"{len(visual_fixes)} visual/both)"
            )
            lines.append("")
            if s2.payload.corrections:
                lines.append("| Time | Stage 1 | Stage 2 | Evidence | Rationale |")
                lines.append("| --- | --- | --- | --- | --- |")
                for c in s2.payload.corrections:
                    ts = _format_dual_timestamp(c.timestamp_mmss, ch)
                    s1_cell = c.stage1_text.replace("|", "\\|")
                    s2_cell = c.corrected_text.replace("|", "\\|")
                    rat_cell = c.rationale.replace("|", "\\|")
                    lines.append(
                        f"| {ts} | `{s1_cell}` | `{s2_cell}` | **{c.evidence}** | {rat_cell} |"
                    )
            else:
                lines.append("_No substantive corrections logged._")
            lines.append("")

            lines.append(f"### Load-Bearing Visual Aids ({len(s2.payload.visual_aids)})")
            lines.append("")
            if s2.payload.visual_aids:
                for va in s2.payload.visual_aids:
                    ts = _format_dual_timestamp(va.timestamp_mmss, ch)
                    lines.append(f"- **{ts}:** {va.description} — _{va.why_load_bearing}_")
            else:
                lines.append("_No load-bearing visual aids noted in this chapter._")
            lines.append("")

            lines.append(f"### Uncertainties ({len(s2.payload.uncertainties)})")
            lines.append("")
            if s2.payload.uncertainties:
                for u in s2.payload.uncertainties:
                    ts = _format_dual_timestamp(u.timestamp_mmss, ch)
                    lines.append(f"- **{ts}:** `{u.excerpt}` — {u.note}")
            else:
                lines.append("_None flagged._")
            lines.append("")

            if s2.payload.omitted_segments:
                lines.append(f"### Omitted Sponsor Segments ({len(s2.payload.omitted_segments)})")
                lines.append("")
                for seg in s2.payload.omitted_segments:
                    start_ts = _format_dual_timestamp(seg.start_mmss, ch)
                    end_ts = _format_dual_timestamp(seg.end_mmss, ch)
                    lines.append(f"- **{start_ts}–{end_ts} ({seg.sponsor}):** {seg.reason}")
                lines.append("")

    if citations:
        verified = [c for c in citations.values() if c.status == "verified" and c.url]
        omitted = [c for c in citations.values() if c.status != "verified" or not c.url]
        lines.append(f"## Citation Resolution ({len(verified)} verified, {len(omitted)} omitted)")
        lines.append("")
        for cit in verified:
            lines.append(f"- **Verified:** {_format_citation_entry(cit)}")
        for cit in omitted:
            lines.append(
                f"- **Omitted:** {cit.candidate.title} ({cit.confidence}) — {cit.rationale}"
            )
        lines.append("")

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output_path
