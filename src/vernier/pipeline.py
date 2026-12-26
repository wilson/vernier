"""Backend-agnostic two-stage transcription pipeline orchestration."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from vernier.backends.base import (
    CitationResolverBackend,
    CitationResolveRequest,
    RefinerBackend,
    RefineRequest,
    TranscriberBackend,
    TranscribeRequest,
)
from vernier.citations import collect_chapter_references
from vernier.config import AssStyleConfig
from vernier.errors import ConfigError, VernierError
from vernier.media import (
    check_media_binaries,
    extract_chapter_audio,
    extract_chapter_proxy,
    extract_full_audio,
    format_timestamp,
    parse_chapter_selection,
    probe_video,
    slice_stage1_for_chapter,
    snap_chapters_to_words,
)
from vernier.models import (
    Chapter,
    CitationCache,
    ResolvedCitation,
    SpeakerProfile,
    SpeakerRoster,
    Stage1Result,
    Stage2Result,
    ThinkingLevel,
    VideoManifest,
    VisualSettings,
    VisualsMode,
)
from vernier.render.ass import render_ass_subtitles
from vernier.render.markdown import render_markdown_transcript, render_review_markdown

StageSelector = Literal["stage1", "prepare", "stage2", "all"]


@dataclass(frozen=True)
class OutputPaths:
    """Resolved destination paths for requested output artifacts."""

    markdown: Path | None = None
    ass: Path | None = None
    review: Path | None = None


@dataclass(frozen=True)
class RunOptions:
    """Fully resolved parameters for a single pipeline execution."""

    video_path: Path
    cache_dir: Path
    output_paths: OutputPaths
    chapters_spec: str = "all"
    chunk_seconds: float = 600.0
    visuals_mode: VisualsMode = "auto"
    visual_settings: VisualSettings = field(default_factory=VisualSettings)
    output_language: str = "en"
    language_codes: list[str] = field(default_factory=list)
    custom_vocabulary: list[str] = field(default_factory=list)
    speaker_names: list[str] = field(default_factory=list)
    thinking_level: ThinkingLevel = "medium"
    skip_sponsors: bool = True
    citations: bool = True
    extra_instructions: str = ""
    workers: int = 4
    stage: StageSelector = "all"
    force_media: bool = False
    force_stage1: bool = False
    force_stage2: bool = False
    dry_run: bool = False
    ass_config: AssStyleConfig = field(default_factory=AssStyleConfig)


def resolve_output_paths(
    video_path: Path,
    *,
    transcript: bool,
    subtitles: bool,
    review: bool,
    output_override: Path | None = None,
) -> OutputPaths:
    """Resolve sibling output file paths from `video_path`, enabled outputs, and `-o`."""
    resolved_video = video_path.expanduser().resolve()
    if output_override is None:
        base = resolved_video.with_suffix("")
        md_path = base.with_suffix(".md") if transcript else None
        ass_path = base.with_suffix(".ass") if subtitles else None
        rev_path = base.with_suffix(".review.md") if review else None
        return OutputPaths(markdown=md_path, ass=ass_path, review=rev_path)

    target = output_override.expanduser().resolve()
    if target.is_dir():
        base = target / resolved_video.stem
        md_path = base.with_suffix(".md") if transcript else None
        ass_path = base.with_suffix(".ass") if subtitles else None
        rev_path = base.with_suffix(".review.md") if review else None
        return OutputPaths(markdown=md_path, ass=ass_path, review=rev_path)

    stem_base = target.with_suffix("") if target.suffix else target
    if transcript != subtitles:
        md_path = target if transcript else None
        ass_path = target if subtitles else None
    else:
        md_path = stem_base.with_suffix(".md") if transcript else None
        ass_path = stem_base.with_suffix(".ass") if subtitles else None
    rev_path = stem_base.with_suffix(".review.md") if review else None
    return OutputPaths(markdown=md_path, ass=ass_path, review=rev_path)


def _prepare_chapter_media(
    options: RunOptions,
    chapters: list[Chapter],
) -> dict[int, Path]:
    media_paths: dict[int, Path] = {}
    if options.visuals_mode == "none":
        print(
            f"\n[prepare] Extracting audio-only slices for {len(chapters)} "
            f"chapter(s) (workers={options.workers})..."
        )
        with ThreadPoolExecutor(max_workers=min(options.workers, len(chapters))) as pool:
            future_map = {
                pool.submit(
                    extract_chapter_audio,
                    options.video_path,
                    ch,
                    options.cache_dir,
                    force=options.force_media,
                ): ch
                for ch in chapters
            }
            for fut in as_completed(future_map):
                ch = future_map[fut]
                path = fut.result()
                media_paths[ch.index] = path
                size_mb = path.stat().st_size / (1024 * 1024)
                print(f"  [ch{ch.index:02d}] {path.name} ({size_mb:.1f} MB) — {ch.title}")
        return media_paths

    vis = options.visual_settings
    if vis.proxy_fps is None or vis.crf is None:
        raise ConfigError("Visual proxy settings require proxy_fps and crf")
    print(
        f"\n[prepare] Extracting {options.visuals_mode} proxies "
        f"(max_h={vis.max_height}, fps={vis.proxy_fps}, crf={vis.crf}) "
        f"for {len(chapters)} chapter(s) (workers={options.workers})..."
    )
    with ThreadPoolExecutor(max_workers=min(options.workers, len(chapters))) as pool:
        future_map = {
            pool.submit(
                extract_chapter_proxy,
                options.video_path,
                ch,
                options.cache_dir,
                visuals_mode=options.visuals_mode,
                proxy_fps=vis.proxy_fps,
                max_height=vis.max_height,
                crf=vis.crf,
                force=options.force_media,
            ): ch
            for ch in chapters
        }
        for fut in as_completed(future_map):
            ch = future_map[fut]
            path = fut.result()
            media_paths[ch.index] = path
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  [ch{ch.index:02d}] {path.name} ({size_mb:.1f} MB) — {ch.title}")
    return media_paths


def _resolve_citations(
    options: RunOptions,
    manifest: VideoManifest,
    stage2_by_ch: dict[int, Stage2Result],
    citation_resolver: CitationResolverBackend | None,
) -> tuple[dict[str, ResolvedCitation], dict[tuple[int, str], str]]:
    unique_refs, key_map = collect_chapter_references(stage2_by_ch)
    if not unique_refs or citation_resolver is None:
        return {}, key_map

    cache_path = options.cache_dir / "citations.json"
    cache = (
        CitationCache.model_validate_json(cache_path.read_text(encoding="utf-8"))
        if cache_path.is_file() and not options.force_stage2
        else CitationCache()
    )
    resolved: dict[str, ResolvedCitation] = {
        did: cache.entries[did] for did in unique_refs if did in cache.entries
    }
    pending = [(did, ref) for did, ref in unique_refs.items() if did not in resolved]

    if pending:
        print(
            f"\n[citations] Resolving {len(pending)} unique reference(s) via "
            f"{citation_resolver.name} (workers={options.workers})..."
        )
        with ThreadPoolExecutor(max_workers=min(options.workers, len(pending))) as pool:
            future_map = {
                pool.submit(
                    citation_resolver.resolve,
                    CitationResolveRequest(
                        dedup_id=did,
                        candidate=ref,
                        video_title=manifest.title,
                    ),
                ): (did, ref)
                for did, ref in pending
            }
            for fut in as_completed(future_map):
                did, ref = future_map[fut]
                try:
                    outcome = fut.result()
                except Exception as exc:
                    print(f"  [cite] {ref.title!r}: lookup failed ({exc})", file=sys.stderr)
                    resolved[did] = ResolvedCitation(
                        dedup_id=did,
                        candidate=ref,
                        status="omitted",
                        confidence="low",
                        rationale=f"lookup error: {exc}",
                    )
                    continue
                resolved[did] = outcome
                cache.entries[did] = outcome

        tmp_cache = cache_path.with_suffix(".tmp.json")
        tmp_cache.write_text(cache.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp_cache.replace(cache_path)

    n_verified = sum(1 for c in resolved.values() if c.status == "verified" and c.url)
    n_omitted = len(resolved) - n_verified
    print(f"  [citations] {n_verified} verified, {n_omitted} omitted ({len(unique_refs)} total)")
    return resolved, key_map


def _render_requested_outputs(
    options: RunOptions,
    manifest: VideoManifest,
    full_stage1: Stage1Result | None,
    stage1_by_ch: dict[int, Stage1Result],
    stage2_by_ch: dict[int, Stage2Result],
    speaker_roster: SpeakerRoster | None,
    *,
    citations: dict[str, ResolvedCitation] | None = None,
    reference_key_map: dict[tuple[int, str], str] | None = None,
) -> None:
    if stage2_by_ch and options.output_paths.markdown is not None:
        md_path = render_markdown_transcript(
            manifest,
            stage2_by_ch,
            speaker_roster,
            options.output_paths.markdown,
            citations=citations,
            reference_key_map=reference_key_map,
        )
        print(f"\nWrote Markdown transcript: {md_path}")
    if stage2_by_ch and options.output_paths.ass is not None:
        ass_path = render_ass_subtitles(
            manifest,
            stage2_by_ch,
            speaker_roster,
            options.ass_config,
            options.output_paths.ass,
        )
        print(f"Wrote ASS subtitles: {ass_path}")
    if (stage1_by_ch or stage2_by_ch) and options.output_paths.review is not None:
        rev_path = render_review_markdown(
            manifest,
            full_stage1,
            stage1_by_ch,
            stage2_by_ch,
            speaker_roster,
            options.output_paths.review,
            citations=citations,
        )
        print(f"Wrote review log: {rev_path}")


def run_pipeline(
    options: RunOptions,
    *,
    transcriber: TranscriberBackend | None,
    refiner: RefinerBackend | None,
    citation_resolver: CitationResolverBackend | None = None,
) -> int:
    """Execute the configured stages using the supplied Stage 1 and Stage 2 backends."""
    if not options.video_path.is_file():
        raise ConfigError(f"Video file not found: {options.video_path}")

    check_media_binaries(require_ffmpeg=not options.dry_run)
    nominal_manifest = probe_video(options.video_path, fallback_chunk_seconds=options.chunk_seconds)
    selected_indices = parse_chapter_selection(
        options.chapters_spec, len(nominal_manifest.chapters)
    )

    print(
        f"Video: {nominal_manifest.title} ({format_timestamp(nominal_manifest.duration_seconds)}, "
        f"{len(nominal_manifest.chapters)} chapters, "
        f"audio_lang={nominal_manifest.audio_language or 'und'})"
    )
    effective_citations = options.citations and (options.output_paths.markdown is not None)
    print(
        f"Settings: visuals={options.visuals_mode} "
        f"(fps={options.visual_settings.fps}, res={options.visual_settings.media_resolution}, "
        f"max_h={options.visual_settings.max_height}) "
        f"out_lang={options.output_language} thinking={options.thinking_level} "
        f"skip_sponsors={options.skip_sponsors} citations={effective_citations}"
    )
    for ch in nominal_manifest.chapters:
        marker = "*" if ch.index in selected_indices else " "
        print(
            f" {marker}[{ch.index:02d}] {ch.title} "
            f"({format_timestamp(ch.start_seconds)}–{format_timestamp(ch.end_seconds)}, "
            f"dur {format_timestamp(ch.duration_seconds)})"
        )

    if options.dry_run:
        return 0

    if options.stage in ("stage1", "all"):
        if transcriber is None:
            raise ConfigError("Stage 1 requires a configured transcriber backend")
        transcriber.preflight()
    if options.stage in ("stage2", "all"):
        if refiner is None:
            raise ConfigError("Stage 2 requires a configured refiner backend")
        refiner.preflight()
        if effective_citations and citation_resolver is not None:
            citation_resolver.preflight()

    cache_dir = options.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "manifest.json").write_text(
        nominal_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    # Stage 1: Whole-video verbatim transcription + sentence-boundary snapping
    full_s1_cache = cache_dir / "stage1_full.json"
    full_s1_raw_cache = cache_dir / "stage1_full_raw.json"
    snapped_manifest_cache = cache_dir / "snapped_manifest.json"
    full_stage1: Stage1Result | None = None

    if full_s1_cache.is_file() and not options.force_stage1:
        full_stage1 = Stage1Result.model_validate_json(full_s1_cache.read_text(encoding="utf-8"))
        if options.stage in ("stage1", "all"):
            print(
                f"\n[stage1] Cached whole-video transcript loaded ({len(full_stage1.words):,} words)."
            )

    if options.stage in ("stage1", "all") and full_stage1 is None:
        assert transcriber is not None
        print("\n[stage1] Extracting full mono Opus audio...")
        full_audio_path = extract_full_audio(
            options.video_path,
            cache_dir,
            duration_seconds=nominal_manifest.duration_seconds,
            force=options.force_media,
        )
        audio_mb = full_audio_path.stat().st_size / (1024 * 1024)
        print(f"  full_audio={full_audio_path.name} ({audio_mb:.1f} MB)")
        print(
            f"[stage1] Running {transcriber.name} on full audio "
            f"(langs={options.language_codes or ['auto']})..."
        )
        full_stage1, raw_dump = transcriber.transcribe(
            TranscribeRequest(
                audio_path=full_audio_path,
                chapter_index=0,
                language_codes=options.language_codes,
                custom_vocabulary=options.custom_vocabulary,
            )
        )
        full_s1_cache.write_text(full_stage1.model_dump_json(indent=2) + "\n", encoding="utf-8")
        full_s1_raw_cache.write_text(
            json.dumps(raw_dump, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"  done in {full_stage1.usage.elapsed_seconds:.1f}s "
            f"({len(full_stage1.words):,} words, langs={full_stage1.detected_languages}, "
            f"{full_stage1.usage.total_tokens:,} tok)"
        )

    if full_stage1 is not None:
        snapped_chapters = snap_chapters_to_words(nominal_manifest.chapters, full_stage1.words)
        active_manifest = nominal_manifest.model_copy(update={"chapters": snapped_chapters})
        snapped_manifest_cache.write_text(
            active_manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        diffs = sum(
            1
            for orig, snap in zip(
                nominal_manifest.chapters[:-1], snapped_chapters[:-1], strict=True
            )
            if abs(orig.end_seconds - snap.end_seconds) > 0.05
        )
        if diffs:
            print(f"\n[boundaries] Snapped {diffs} chapter break(s) to sentence ends.")
    elif snapped_manifest_cache.is_file():
        active_manifest = VideoManifest.model_validate_json(
            snapped_manifest_cache.read_text(encoding="utf-8")
        )
    else:
        active_manifest = nominal_manifest

    include_subtitles = options.output_paths.ass is not None
    stage1_window = 5.0 if include_subtitles else 10.0
    stage1_by_ch: dict[int, Stage1Result] = {}
    if full_stage1 is not None:
        total_ch = len(active_manifest.chapters)
        for ch in active_manifest.chapters:
            stage1_by_ch[ch.index] = slice_stage1_for_chapter(
                full_stage1,
                ch,
                is_last_chapter=(ch.index == total_ch),
                window_seconds=stage1_window,
            )

    if options.stage == "stage1":
        _render_requested_outputs(options, active_manifest, full_stage1, stage1_by_ch, {}, None)
        return 0

    selected_chapters = [ch for ch in active_manifest.chapters if ch.index in selected_indices]
    media_paths = _prepare_chapter_media(options, selected_chapters)

    if options.stage == "prepare":
        print(f"\nMedia prepared in {cache_dir}")
        return 0

    assert refiner is not None

    # Stage 2: Lead chapter speaker-roster lock-in -> parallel refinement
    roster_cache = cache_dir / "speakers.json"
    speaker_roster: SpeakerRoster | None = None
    if options.speaker_names:
        speaker_roster = SpeakerRoster(
            is_multi_speaker=(len(options.speaker_names) >= 2),
            speakers=[
                SpeakerProfile(
                    name=name,
                    role="speaker",
                    identifying_cues="user-supplied speaker name",
                )
                for name in options.speaker_names
            ],
        )
        roster_cache.write_text(speaker_roster.model_dump_json(indent=2) + "\n", encoding="utf-8")
    elif roster_cache.is_file() and not options.force_stage2:
        speaker_roster = SpeakerRoster.model_validate_json(roster_cache.read_text(encoding="utf-8"))

    stage2_by_ch: dict[int, Stage2Result] = {}
    for ch in active_manifest.chapters:
        s2_cache = cache_dir / f"ch{ch.index:02d}_stage2.json"
        if s2_cache.is_file():
            stage2_by_ch[ch.index] = Stage2Result.model_validate_json(
                s2_cache.read_text(encoding="utf-8")
            )

    to_run: list[Chapter] = []
    for ch in selected_chapters:
        if ch.index not in stage1_by_ch:
            raise VernierError(
                f"Stage 1 transcript missing for chapter {ch.index}. "
                "Run with --stage stage1 or --stage all first."
            )
        cached = stage2_by_ch.get(ch.index)
        needs_subtitles = include_subtitles and (cached is None or not cached.has_subtitles)
        sponsor_mismatch = cached is not None and cached.skip_sponsors != options.skip_sponsors
        citations_mismatch = (
            effective_citations and cached is not None and not cached.citations_enabled
        )
        instructions_mismatch = (
            cached is not None and cached.extra_instructions != options.extra_instructions
        )
        if (
            cached is not None
            and not options.force_stage2
            and not needs_subtitles
            and not sponsor_mismatch
            and not citations_mismatch
            and not instructions_mismatch
        ):
            print(f"[ch{ch.index:02d}] Stage 2 cached; skipping.")
            continue
        to_run.append(ch)

    def _make_request(ch: Chapter, roster: SpeakerRoster | None) -> RefineRequest:
        return RefineRequest(
            manifest=active_manifest,
            chapter=ch,
            media_path=media_paths[ch.index],
            stage1=stage1_by_ch[ch.index],
            visuals_mode=options.visuals_mode,
            output_language=options.output_language,
            speaker_roster=roster,
            fps=options.visual_settings.fps,
            media_resolution=options.visual_settings.media_resolution,
            thinking_level=options.thinking_level,
            include_subtitles=include_subtitles,
            skip_sponsors=options.skip_sponsors,
            extract_citations=effective_citations,
            extra_instructions=options.extra_instructions,
        )

    def _save_stage2(ch_idx: int, s2_res: Stage2Result) -> None:
        s2_cache = cache_dir / f"ch{ch_idx:02d}_stage2.json"
        tmp_cache = s2_cache.with_suffix(".tmp.json")
        tmp_cache.write_text(s2_res.model_dump_json(indent=2) + "\n", encoding="utf-8")
        tmp_cache.replace(s2_cache)
        stage2_by_ch[ch_idx] = s2_res
        n_vis = sum(1 for c in s2_res.payload.corrections if c.evidence in ("visual", "both"))
        sub_s = f", {len(s2_res.payload.subtitle_cues)} cues" if s2_res.has_subtitles else ""
        omit_s = (
            f", {len(s2_res.payload.omitted_segments)} sponsor skipped"
            if s2_res.payload.omitted_segments
            else ""
        )
        print(
            f"  [ch{ch_idx:02d}] done in {s2_res.usage.elapsed_seconds:.1f}s "
            f"({len(s2_res.payload.corrections)} fixes [{n_vis} visual/both], "
            f"{len(s2_res.payload.visual_aids)} visual aids{sub_s}{omit_s}, "
            f"in={s2_res.usage.prompt_tokens:,} / th={s2_res.usage.thoughts_tokens:,} / "
            f"out={s2_res.usage.output_tokens:,})"
        )

    errors: list[tuple[int, Exception]] = []

    if to_run and speaker_roster is None:
        lead_ch = to_run[0]
        to_run = to_run[1:]
        print(
            f"\n[stage2] Running lead chapter ch{lead_ch.index:02d} ({lead_ch.title}) "
            "first to lock speaker roster..."
        )
        try:
            lead_res = refiner.refine(_make_request(lead_ch, None))
            _save_stage2(lead_ch.index, lead_res)
            if lead_res.payload.speakers_identified:
                speaker_roster = SpeakerRoster(
                    is_multi_speaker=(len(lead_res.payload.speakers_identified) >= 2),
                    speakers=lead_res.payload.speakers_identified,
                )
                roster_cache.write_text(
                    speaker_roster.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
                names = ", ".join(sp.name for sp in speaker_roster.speakers)
                print(
                    f"  [roster] Locked {len(speaker_roster.speakers)} speaker(s) "
                    f"(multi={speaker_roster.is_multi_speaker}): {names}"
                )
        except Exception as exc:
            errors.append((lead_ch.index, exc))
            print(f"  [ch{lead_ch.index:02d}] FAILED: {exc}", file=sys.stderr)

    if to_run:
        print(
            f"\n[stage2] Running {refiner.name} on {len(to_run)} remaining chapter(s) "
            f"(visuals={options.visuals_mode}, fps={options.visual_settings.fps}, "
            f"res={options.visual_settings.media_resolution}, "
            f"thinking={options.thinking_level}, workers={options.workers})..."
        )
        with ThreadPoolExecutor(max_workers=min(options.workers, len(to_run))) as pool:
            future_map = {
                pool.submit(refiner.refine, _make_request(ch, speaker_roster)): ch for ch in to_run
            }
            for fut in as_completed(future_map):
                ch = future_map[fut]
                try:
                    s2_res = fut.result()
                except Exception as exc:
                    errors.append((ch.index, exc))
                    print(f"  [ch{ch.index:02d}] FAILED: {exc}", file=sys.stderr)
                    continue
                _save_stage2(ch.index, s2_res)

    if errors:
        print(
            f"\nCompleted with {len(errors)} chapter error(s); "
            "re-run the same command to resume failed chapters from cache.",
            file=sys.stderr,
        )

    resolved_citations: dict[str, ResolvedCitation] | None = None
    ref_key_map: dict[tuple[int, str], str] | None = None
    if effective_citations and stage2_by_ch:
        resolved_citations, ref_key_map = _resolve_citations(
            options, active_manifest, stage2_by_ch, citation_resolver
        )

    _render_requested_outputs(
        options,
        active_manifest,
        full_stage1,
        stage1_by_ch,
        stage2_by_ch,
        speaker_roster,
        citations=resolved_citations,
        reference_key_map=ref_key_map,
    )
    return 1 if errors else 0
