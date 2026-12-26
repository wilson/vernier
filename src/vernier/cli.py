"""Command-line interface entrypoint for Vernier."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from vernier.backends import (
    create_citation_resolver,
    create_refiner,
    create_transcriber,
    list_refiners,
    list_transcribers,
)
from vernier.backends.base import RefineBackendConfig, TranscribeBackendConfig
from vernier.config import (
    load_settings,
    video_cache_dir,
)
from vernier.errors import ConfigError, VernierError
from vernier.media import resolve_visual_settings
from vernier.pipeline import RunOptions, resolve_output_paths, run_pipeline


class _VernierArgumentParser(argparse.ArgumentParser):
    """ArgumentParser rendering description cleanly above compact usage while preserving colors."""

    def format_help(self, formatter: argparse.HelpFormatter | None = None) -> str:
        if formatter is None:
            formatter = self._get_formatter()

        formatter.add_text(self.description)
        formatter.add_usage(self.usage, self._actions, self._mutually_exclusive_groups)

        for action_group in self._action_groups:
            formatter.start_section(action_group.title)
            formatter.add_text(action_group.description)
            formatter.add_arguments(action_group._group_actions)
            formatter.end_section()

        formatter.add_text(self.epilog)
        return formatter.format_help()


class _HelpAllAction(argparse.Action):
    """Print complete help including advanced backend, visual, and cache options."""

    def __init__(
        self,
        option_strings: list[str],
        dest: str = argparse.SUPPRESS,
        default: str = argparse.SUPPRESS,
        help: str | None = None,
    ) -> None:
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            default=default,
            nargs=0,
            help=help,
        )

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        build_parser(show_all=True).print_help()
        parser.exit()


def build_parser(*, show_all: bool = False) -> argparse.ArgumentParser:
    """Build the Vernier CLI parser (`show_all=False` shows compact daily-driver help)."""

    def _adv(text: str) -> str:
        return text if show_all else argparse.SUPPRESS

    parser = _VernierArgumentParser(
        prog="vernier",
        usage="%(prog)s [OPTIONS] VIDEO",
        description="Two-stage multimodal video transcription and subtitle CLI.",
        epilog=(
            None
            if show_all
            else "Run 'vernier --help-all' to show visual tuning, backend, and cache options."
        ),
        add_help=False,
    )
    parser.add_argument("video", type=Path, help="Path to input video file.")

    # Common daily-driver flags (alphabetical)
    common = parser.add_argument_group("Common options")
    common.add_argument(
        "--citations",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Resolve cited works into verified Markdown footnotes (default: enabled; "
            "automatically disabled with --no-transcript)."
        ),
    )
    common.add_argument(
        "--instructions",
        default=None,
        metavar="TEXT",
        help="Additional instructions appended to the Stage 2 prompt.",
    )
    common.add_argument(
        "--languages",
        default=None,
        metavar="CODES",
        help="Comma-separated BCP-47 input language hints for Stage 1.",
    )
    common.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        metavar="PATH",
        help="Output file or directory (default: sibling of input video using same basename).",
    )
    common.add_argument(
        "--output-language",
        default=None,
        metavar="LANG",
        help="Target output language for Stage 2: e.g. 'en', 'de', or 'source' (default: en).",
    )
    common.add_argument(
        "--review",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write a chapter-by-chapter verification and audit log (<stem>.review.md).",
    )
    common.add_argument(
        "--skip-sponsors",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Omit paid third-party sponsor ad reads in Stage 2 (default: enabled).",
    )
    common.add_argument(
        "--speakers",
        default="",
        metavar="NAMES",
        help="Comma-separated speaker names to lock across all chapters.",
    )
    common.add_argument(
        "--subtitles",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write Advanced SubStation Alpha (.ass) timed subtitles (default: disabled).",
    )
    common.add_argument(
        "--transcript",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Write a Markdown (.md) transcript (default: enabled).",
    )
    common.add_argument(
        "--visuals",
        choices=("auto", "minimal", "none", "full"),
        default=None,
        help=(
            "Visual density preset (default: auto): 'auto' (1080p, 0.5fps), "
            "'minimal' (720p, 0.25fps), 'none' (audio-only), 'full' (native res)."
        ),
    )

    # Input slicing, configuration, execution, and help (alphabetical)
    execution = parser.add_argument_group("Input, execution, and help")
    execution.add_argument(
        "--chapters",
        default="all",
        metavar="SPEC",
        help="Chapters for Stage 2: e.g. '1', '1,2,17', '1-3', or 'all' (default: all).",
    )
    execution.add_argument(
        "--chunk-seconds",
        type=float,
        default=None,
        metavar="SEC",
        help="Fallback chunk length in seconds when video has no embedded chapters (default: 600).",
    )
    execution.add_argument(
        "--config",
        type=Path,
        default=None,
        metavar="PATH",
        help="TOML settings file (default: $XDG_CONFIG_HOME/vernier/settings.toml).",
    )
    execution.add_argument(
        "--dry-run",
        action="store_true",
        help="Probe video and print chapters without extracting media or calling backends.",
    )
    execution.add_argument("-h", "--help", action="help", help="Show this help message and exit.")
    execution.add_argument(
        "--help-all",
        action=_HelpAllAction,
        help="Show all options including visual tuning, backends, and cache controls.",
    )
    execution.add_argument(
        "--vocab-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="Newline-delimited custom vocabulary file for Stage 1 (max 1000 terms).",
    )
    execution.add_argument(
        "--workers",
        type=int,
        default=None,
        metavar="N",
        help="Max concurrent chapter workers (default: 4).",
    )

    # Advanced groups (hidden in short --help, shown in --help-all; alphabetical per group)
    visual_tuning = parser.add_argument_group("Visual tuning" if show_all else None)
    visual_tuning.add_argument(
        "--fps",
        type=float,
        default=None,
        help=_adv("Override Stage 2 sampled FPS."),
    )
    visual_tuning.add_argument(
        "--max-height",
        type=int,
        default=None,
        metavar="PX",
        help=_adv("Override proxy max vertical height in pixels (0 = uncapped native)."),
    )
    visual_tuning.add_argument(
        "--media-resolution",
        choices=("low", "medium", "high"),
        default=None,
        help=_adv("Override Stage 2 visual token resolution."),
    )
    visual_tuning.add_argument(
        "--proxy-fps",
        type=float,
        default=None,
        help=_adv("Override cached proxy FPS."),
    )

    backend_grp = parser.add_argument_group("Backends and models" if show_all else None)
    backend_grp.add_argument(
        "--project",
        default=None,
        help=_adv(
            "Google Cloud project ID (default: GOOGLE_CLOUD_PROJECT, settings.toml, or ADC)."
        ),
    )
    backend_grp.add_argument(
        "--refine-backend",
        default=None,
        metavar="NAME",
        help=_adv(f"Stage 2 backend plugin (available: {', '.join(list_refiners())})."),
    )
    backend_grp.add_argument(
        "--refine-location",
        default=None,
        metavar="LOC",
        help=_adv("Region/location for Stage 2 backend (default: global)."),
    )
    backend_grp.add_argument(
        "--refine-model",
        default=None,
        metavar="ID",
        help=_adv("Stage 2 model ID (default: gemini-4-neon)."),
    )
    backend_grp.add_argument(
        "--thinking-level",
        choices=("minimal", "low", "medium", "high", "xhigh"),
        default=None,
        help=_adv("Stage 2 reasoning thinking level (default: medium)."),
    )
    backend_grp.add_argument(
        "--transcribe-backend",
        default=None,
        metavar="NAME",
        help=_adv(f"Stage 1 backend plugin (available: {', '.join(list_transcribers())})."),
    )
    backend_grp.add_argument(
        "--transcribe-location",
        default=None,
        metavar="LOC",
        help=_adv("Region/location for Stage 1 backend (default: us)."),
    )
    backend_grp.add_argument(
        "--transcribe-model",
        default=None,
        metavar="ID",
        help=_adv("Stage 1 model ID (default: gemini-transcribe-1)."),
    )

    pipeline_grp = parser.add_argument_group("Pipeline and cache control" if show_all else None)
    pipeline_grp.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=_adv("Override cache directory (default: $XDG_CACHE_HOME/vernier/<video-key>)."),
    )
    pipeline_grp.add_argument(
        "--force-media",
        action="store_true",
        help=_adv("Re-extract audio and video proxies."),
    )
    pipeline_grp.add_argument(
        "--force-stage1",
        action="store_true",
        help=_adv("Re-run Stage 1 even if cached."),
    )
    pipeline_grp.add_argument(
        "--force-stage2",
        action="store_true",
        help=_adv("Re-run Stage 2 and citation lookups even if cached."),
    )
    pipeline_grp.add_argument(
        "--stage",
        choices=("stage1", "prepare", "stage2", "all"),
        default="all",
        help=_adv("Which pipeline stage(s) to run (default: all)."),
    )
    return parser


def _load_vocab(vocab_file: Path | None) -> list[str]:
    if vocab_file is None:
        return []
    resolved = vocab_file.expanduser().resolve()
    if not resolved.is_file():
        raise ConfigError(f"Vocab file not found: {resolved}")
    return [
        line.strip()
        for line in resolved.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _execute(args: argparse.Namespace) -> int:
    settings = load_settings(args.config, explicit=(args.config is not None))

    video_path = args.video.expanduser().resolve()
    if not video_path.is_file():
        raise ConfigError(f"Video file not found: {video_path}")

    fps = args.fps if args.fps is not None else settings.fps
    if fps is not None and (fps <= 0 or fps > 24.0):
        raise ConfigError(f"--fps must be in (0, 24], got {fps}")
    workers = args.workers if args.workers is not None else settings.workers
    if workers < 1:
        raise ConfigError(f"--workers must be >= 1, got {workers}")

    transcript = args.transcript if args.transcript is not None else settings.transcript
    subtitles = args.subtitles if args.subtitles is not None else settings.subtitles
    if not transcript and not subtitles:
        raise ConfigError("At least one of --transcript or --subtitles must be enabled.")
    review = args.review if args.review is not None else settings.review
    skip_sponsors = args.skip_sponsors if args.skip_sponsors is not None else settings.skip_sponsors
    citations = args.citations if args.citations is not None else settings.citations
    extra_instructions = (
        args.instructions if args.instructions is not None else settings.instructions
    )
    visuals = args.visuals or settings.visuals
    vis_cfg = resolve_visual_settings(
        visuals,
        fps=fps,
        proxy_fps=args.proxy_fps if args.proxy_fps is not None else settings.proxy_fps,
        media_resolution=args.media_resolution or settings.media_resolution,
        max_height=args.max_height if args.max_height is not None else settings.max_height,
    )

    if args.languages is not None:
        language_codes = [c.strip() for c in args.languages.split(",") if c.strip()]
    else:
        language_codes = list(settings.languages)

    speaker_names = [s.strip() for s in args.speakers.split(",") if s.strip()]
    custom_vocab = _load_vocab(args.vocab_file)

    project = args.project if args.project is not None else settings.project
    transcribe_backend_name = args.transcribe_backend or settings.transcribe_backend
    refine_backend_name = args.refine_backend or settings.refine_backend

    output_paths = resolve_output_paths(
        video_path,
        transcript=transcript,
        subtitles=subtitles,
        review=review,
        output_override=args.output,
    )
    effective_citations = citations and (output_paths.markdown is not None)

    transcriber = (
        create_transcriber(
            transcribe_backend_name,
            TranscribeBackendConfig(
                model=args.transcribe_model or settings.transcribe_model,
                project=project,
                location=args.transcribe_location or settings.transcribe_location,
                timeout_seconds=settings.timeout_seconds,
                max_retries=settings.max_retries,
            ),
        )
        if not args.dry_run and args.stage in ("stage1", "all")
        else None
    )
    refine_cfg = RefineBackendConfig(
        model=args.refine_model or settings.refine_model,
        project=project,
        location=args.refine_location or settings.refine_location,
        timeout_seconds=settings.timeout_seconds,
        max_retries=settings.max_retries,
    )
    refiner = (
        create_refiner(refine_backend_name, refine_cfg)
        if not args.dry_run and args.stage in ("stage2", "all")
        else None
    )
    citation_resolver = (
        create_citation_resolver(refine_backend_name, refine_cfg)
        if not args.dry_run and args.stage in ("stage2", "all") and effective_citations
        else None
    )

    cache_dir = (
        args.cache_dir.expanduser().resolve()
        if args.cache_dir is not None
        else video_cache_dir(video_path)
    )

    options = RunOptions(
        video_path=video_path,
        cache_dir=cache_dir,
        output_paths=output_paths,
        chapters_spec=args.chapters,
        chunk_seconds=(
            args.chunk_seconds if args.chunk_seconds is not None else settings.chunk_seconds
        ),
        visuals_mode=visuals,
        visual_settings=vis_cfg,
        output_language=args.output_language or settings.output_language,
        language_codes=language_codes,
        custom_vocabulary=custom_vocab,
        speaker_names=speaker_names,
        thinking_level=args.thinking_level or settings.thinking_level,
        skip_sponsors=skip_sponsors,
        citations=citations,
        extra_instructions=extra_instructions,
        workers=workers,
        stage=args.stage,
        force_media=args.force_media,
        force_stage1=args.force_stage1,
        force_stage2=args.force_stage2,
        dry_run=args.dry_run,
        ass_config=settings.ass,
    )
    return run_pipeline(
        options,
        transcriber=transcriber,
        refiner=refiner,
        citation_resolver=citation_resolver,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _execute(args)
    except VernierError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
