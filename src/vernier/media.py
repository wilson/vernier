"""Media inspection, URL metadata extraction, ffmpeg slicing, and timeline utilities."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from vernier.errors import ConfigError, MediaError
from vernier.models import (
    VISUAL_PRESETS,
    Chapter,
    MediaResolutionLevel,
    RawProbeOutput,
    Stage1Result,
    VideoManifest,
    VisualSettings,
    VisualsMode,
    WordTiming,
)

_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)s$")
_MMSS_RE = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2})(?:\.(\d+))?$")
_SENTENCE_END_RE = re.compile(r'[.?!]["\'\)\]]*$')

FFPROBE_JSON_OPTIONS: tuple[str, ...] = (
    "-v",
    "error",
    "-print_format",
    "json",
    "-show_format",
    "-show_streams",
    "-show_chapters",
)

FFMPEG_GLOBAL_OPTIONS: tuple[str, ...] = (
    "-hide_banner",
    "-v",
    "error",
    "-y",
)


@dataclass(frozen=True)
class OpusAudioProfile:
    """Speech-tuned mono Ogg Opus encoding profile."""

    bitrate_kbps: int
    codec: str = "libopus"
    channels: int = 1
    application: str = "voip"
    container: str = "ogg"

    def to_args(self) -> list[str]:
        return [
            "-vn",
            "-c:a",
            self.codec,
            "-b:a",
            f"{self.bitrate_kbps}k",
            "-ac",
            str(self.channels),
            "-application",
            self.application,
            "-f",
            self.container,
        ]


@dataclass(frozen=True)
class ProxyVideoProfile:
    """Low-FPS H.264 + mono AAC MP4 proxy encoding profile."""

    crf: int
    video_codec: str = "libx264"
    preset: str = "veryfast"
    pixel_format: str = "yuv420p"
    audio_codec: str = "aac"
    audio_bitrate_kbps: int = 64
    audio_channels: int = 1
    movflags: str = "+faststart"
    container: str = "mp4"

    def to_args(self) -> list[str]:
        return [
            "-c:v",
            self.video_codec,
            "-preset",
            self.preset,
            "-crf",
            str(self.crf),
            "-pix_fmt",
            self.pixel_format,
            "-c:a",
            self.audio_codec,
            "-b:a",
            f"{self.audio_bitrate_kbps}k",
            "-ac",
            str(self.audio_channels),
            "-movflags",
            self.movflags,
            "-f",
            self.container,
        ]


@dataclass(frozen=True)
class FfmpegInvocation:
    """Structured ffmpeg command specification with named input, filter, and output sections."""

    input_path: Path
    output_path: Path
    input_options: tuple[tuple[str, str], ...] = ()
    video_filters: tuple[str, ...] = ()
    audio_filters: tuple[str, ...] = ()
    output_options: tuple[str, ...] = ()

    def to_argv(self) -> list[str]:
        argv: list[str] = ["ffmpeg", *FFMPEG_GLOBAL_OPTIONS]
        for flag, value in self.input_options:
            argv.extend((flag, value))
        argv.extend(("-i", str(self.input_path)))
        if self.video_filters:
            argv.extend(("-vf", ",".join(self.video_filters)))
        if self.audio_filters:
            argv.extend(("-af", ",".join(self.audio_filters)))
        argv.extend(self.output_options)
        argv.append(str(self.output_path))
        return argv


def check_media_binaries(*, require_ffmpeg: bool) -> None:
    """Verify required external media binaries exist on PATH."""
    required = ["ffprobe"]
    if require_ffmpeg:
        required.append("ffmpeg")

    missing = [name for name in required if shutil.which(name) is None]
    if missing:
        names = ", ".join(missing)
        raise MediaError(
            f"Required media binary not found on PATH: {names}.\n"
            "Install FFmpeg (which provides both ffmpeg and ffprobe), e.g.:\n"
            "  brew install ffmpeg",
            exit_code=2,
        )


def extract_source_url(tags: dict[str, str]) -> str:
    """Validate and extract an embedded HTTP(S) source URL from `purl` or `comment` tags."""
    lower_tags = {k.lower(): v for k, v in tags.items()}
    for key in ("purl", "comment"):
        raw = (lower_tags.get(key) or "").strip()
        if not raw:
            continue
        if any(ch.isspace() or ord(ch) < 32 or ch in "<>()" for ch in raw):
            continue
        parsed = urlsplit(raw)
        if parsed.scheme in ("http", "https") and parsed.netloc and "." in parsed.netloc:
            return raw
    return ""


def parse_google_duration(value: str | None) -> float:
    """Parse Google protobuf Duration strings such as '12.34s' into seconds."""
    if not value:
        return 0.0
    match = _DURATION_RE.match(value.strip())
    if not match:
        raise ValueError(f"Unrecognized Google duration string: {value!r}")
    return float(match.group(1))


def parse_mmss(value: str) -> float | None:
    """Parse 'MM:SS', 'MM:SS.d', or 'H:MM:SS.d' into seconds; returns None if malformed."""
    match = _MMSS_RE.match(value.strip())
    if not match:
        return None
    hours_s, minutes_s, seconds_s, frac_s = match.groups()
    hours = int(hours_s) if hours_s is not None else 0
    minutes = int(minutes_s)
    seconds = int(seconds_s)
    frac = float(f"0.{frac_s}") if frac_s else 0.0
    return hours * 3600 + minutes * 60 + seconds + frac


def format_timestamp(seconds: float) -> str:
    """Format non-negative seconds as M:SS or H:MM:SS."""
    total = max(0, round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def parse_chapter_selection(spec: str | None, total_chapters: int) -> list[int]:
    """Validate and expand chapter selector like '1', '1,3,6', or '1-3'."""
    if total_chapters < 1:
        raise ConfigError("total_chapters must be >= 1")
    if not spec or spec.strip().lower() == "all":
        return list(range(1, total_chapters + 1))

    selected: set[int] = set()
    for token in spec.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                raise ConfigError(f"Invalid chapter range: {part!r}")
            lo, hi = int(bounds[0]), int(bounds[1])
            if lo < 1 or hi > total_chapters or lo > hi:
                raise ConfigError(f"Chapter range {part!r} out of bounds (1..{total_chapters})")
            selected.update(range(lo, hi + 1))
        elif part.isdigit():
            idx = int(part)
            if idx < 1 or idx > total_chapters:
                raise ConfigError(f"Chapter {idx} out of bounds (1..{total_chapters})")
            selected.add(idx)
        else:
            raise ConfigError(f"Invalid chapter selector token: {part!r}")

    if not selected:
        raise ConfigError(f"No chapters selected from spec: {spec!r}")
    return sorted(selected)


def compute_padded_proxy_duration(duration_seconds: float, proxy_fps: float) -> float:
    """Round chapter duration up to an integer frame boundary at `proxy_fps`.

    Ensures `video_duration == audio_duration >= duration_seconds` so low-fps MP4s
    never truncate trailing chapter audio when ingested by video-aware models.
    """
    if duration_seconds <= 0:
        raise ValueError(f"duration_seconds must be > 0, got {duration_seconds}")
    if proxy_fps <= 0:
        raise ValueError(f"proxy_fps must be > 0, got {proxy_fps}")
    n_frames = math.ceil((duration_seconds + 0.05) * proxy_fps)
    return round(n_frames / proxy_fps, 3)


def resolve_visual_settings(
    visuals: VisualsMode,
    *,
    fps: float | None,
    proxy_fps: float | None,
    media_resolution: MediaResolutionLevel | None,
    max_height: int | None,
) -> VisualSettings:
    """Resolve effective visual extraction and tokenization settings from preset and overrides."""
    preset = VISUAL_PRESETS[visuals]
    if visuals == "none":
        return preset.model_copy()

    resolved_fps = fps if fps is not None else preset.fps
    resolved_proxy_fps = proxy_fps if proxy_fps is not None else preset.proxy_fps
    if (
        resolved_fps is not None
        and resolved_proxy_fps is not None
        and resolved_proxy_fps < resolved_fps
    ):
        resolved_proxy_fps = resolved_fps
    resolved_res = media_resolution if media_resolution is not None else preset.media_resolution
    if max_height is not None:
        resolved_max_height = None if max_height == 0 else max_height
    else:
        resolved_max_height = preset.max_height

    return VisualSettings(
        fps=resolved_fps,
        proxy_fps=resolved_proxy_fps,
        media_resolution=resolved_res,
        max_height=resolved_max_height,
        crf=preset.crf,
    )


def group_words_into_lines(
    words: list[WordTiming],
    window_seconds: float = 10.0,
) -> list[str]:
    """Group word timings into readable timestamped lines."""
    if not words:
        return []
    lines: list[str] = []
    bucket_start = words[0].start_seconds
    bucket_words: list[str] = []

    for wt in words:
        if bucket_words and (wt.start_seconds - bucket_start) >= window_seconds:
            lines.append(f"[{format_timestamp(bucket_start)}] {' '.join(bucket_words)}")
            bucket_start = wt.start_seconds
            bucket_words = [wt.word]
        else:
            bucket_words.append(wt.word)

    if bucket_words:
        lines.append(f"[{format_timestamp(bucket_start)}] {' '.join(bucket_words)}")
    return lines


def snap_chapters_to_words(
    chapters: list[Chapter],
    words: list[WordTiming],
    *,
    search_window_seconds: float = 6.0,
) -> list[Chapter]:
    """Snap internal chapter boundaries to exact sentence-ending word boundaries."""
    if len(chapters) <= 1 or not words:
        return [ch.model_copy() for ch in chapters]

    snapped = [ch.model_copy() for ch in chapters]
    for i in range(len(snapped) - 1):
        nominal = snapped[i].end_seconds
        lo = max(snapped[i].start_seconds + 1.0, nominal - search_window_seconds)
        hi = min(snapped[i + 1].end_seconds - 1.0, nominal + search_window_seconds)
        if lo >= hi:
            continue

        sentence_candidates: list[tuple[float, int]] = []
        gap_candidates: list[tuple[float, int]] = []
        for idx, wt in enumerate(words):
            if wt.end_seconds < lo or wt.end_seconds > hi:
                continue
            dist = abs(wt.end_seconds - nominal)
            if _SENTENCE_END_RE.search(wt.word):
                sentence_candidates.append((dist, idx))
            if idx + 1 < len(words):
                gap = max(0.0, words[idx + 1].start_seconds - wt.end_seconds)
                gap_candidates.append((gap - 0.05 * dist, idx))

        chosen_idx: int | None = None
        if sentence_candidates:
            sentence_candidates.sort(key=lambda item: item[0])
            chosen_idx = sentence_candidates[0][1]
        elif gap_candidates:
            gap_candidates.sort(key=lambda item: item[0], reverse=True)
            chosen_idx = gap_candidates[0][1]

        if chosen_idx is None:
            continue

        w_end = words[chosen_idx].end_seconds
        if chosen_idx + 1 < len(words):
            next_start = words[chosen_idx + 1].start_seconds
            snap_t = (w_end + next_start) / 2.0 if next_start > w_end else next_start
        else:
            snap_t = w_end

        snap_t = round(max(lo, min(hi, snap_t)), 3)
        snapped[i].end_seconds = snap_t
        snapped[i + 1].start_seconds = snap_t

    return snapped


def slice_stage1_for_chapter(
    full_stage1: Stage1Result,
    chapter: Chapter,
    *,
    is_last_chapter: bool = False,
    window_seconds: float = 10.0,
) -> Stage1Result:
    """Slice whole-video Stage 1 word timings into a chapter-relative `Stage1Result`."""
    ch_words: list[WordTiming] = []
    for wt in full_stage1.words:
        mid = 0.5 * (wt.start_seconds + wt.end_seconds)
        in_start = mid >= chapter.start_seconds
        in_end = mid <= chapter.end_seconds + 1e-6 if is_last_chapter else mid < chapter.end_seconds
        if in_start and in_end:
            rel_start = max(0.0, wt.start_seconds - chapter.start_seconds)
            rel_end = max(rel_start, wt.end_seconds - chapter.start_seconds)
            ch_words.append(
                WordTiming(
                    word=wt.word,
                    start_seconds=round(rel_start, 3),
                    end_seconds=round(rel_end, 3),
                )
            )

    full_text = " ".join(w.word for w in ch_words).strip()
    lines = group_words_into_lines(ch_words, window_seconds=window_seconds)
    if not lines and full_text:
        lines = [f"[0:00] {full_text}"]

    return Stage1Result(
        chapter_index=chapter.index,
        backend=full_stage1.backend,
        model=full_stage1.model,
        language_codes=list(full_stage1.language_codes),
        detected_languages=list(full_stage1.detected_languages),
        full_text=full_text,
        words=ch_words,
        timestamped_lines=lines,
    )


def probe_video(video_path: Path, fallback_chunk_seconds: float = 600.0) -> VideoManifest:
    """Inspect video metadata, audio language tag, source URL, and chapter markers via ffprobe."""
    cmd = ["ffprobe", *FFPROBE_JSON_OPTIONS, str(video_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise MediaError(
            "Required media binary 'ffprobe' not found on PATH. Install FFmpeg.",
            exit_code=2,
        ) from exc
    if proc.returncode != 0:
        raise MediaError(
            f"ffprobe failed on {video_path.name} (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    raw = RawProbeOutput.model_validate_json(proc.stdout)
    tags = raw.format.tags
    title = (tags.get("title") or video_path.stem).strip()
    artist = (tags.get("artist") or "").strip()
    description = (tags.get("description") or tags.get("synopsis") or "").strip()
    audio_lang = ""
    for st in raw.streams:
        if st.codec_type == "audio":
            lang = (st.tags.get("language") or "").strip()
            if lang and lang.lower() != "und":
                audio_lang = lang
                break

    chapters: list[Chapter] = []
    if raw.chapters:
        for i, ch in enumerate(raw.chapters, start=1):
            ch_title = (ch.tags.get("title") or f"Chapter {i}").strip()
            chapters.append(
                Chapter(
                    index=i,
                    title=ch_title,
                    start_seconds=ch.start_time,
                    end_seconds=ch.end_time,
                )
            )
    else:
        cursor = 0.0
        idx = 1
        while cursor < raw.format.duration:
            end = min(cursor + fallback_chunk_seconds, raw.format.duration)
            chapters.append(
                Chapter(
                    index=idx,
                    title=f"Part {idx}",
                    start_seconds=cursor,
                    end_seconds=end,
                )
            )
            cursor = end
            idx += 1

    return VideoManifest(
        source_path=str(video_path.resolve()),
        title=title,
        artist=artist,
        description=description,
        audio_language=audio_lang,
        source_url=extract_source_url(tags),
        duration_seconds=raw.format.duration,
        chapters=chapters,
    )


def extract_full_audio(
    video_path: Path,
    cache_dir: Path,
    *,
    duration_seconds: float,
    max_inline_mb: float = 18.5,
    force: bool = False,
) -> Path:
    """Extract the full audio track as mono Ogg Opus sized under `max_inline_mb`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_path = cache_dir / "full_audio.ogg"
    if not force and audio_path.exists():
        return audio_path

    candidate_rates: list[int] = []
    for rate in (40, 32, 24):
        est_mb = (duration_seconds * rate * 1000 / 8) / (1024 * 1024)
        if est_mb <= max_inline_mb * 0.95 or rate == 24:
            candidate_rates.append(rate)

    for rate in candidate_rates:
        tmp = audio_path.with_suffix(".tmp.ogg")
        invocation = FfmpegInvocation(
            input_path=video_path,
            output_path=tmp,
            output_options=tuple(OpusAudioProfile(bitrate_kbps=rate).to_args()),
        )
        proc = subprocess.run(invocation.to_argv(), capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise MediaError(f"ffmpeg full audio extraction failed: {proc.stderr.strip()}")
        size_mb = tmp.stat().st_size / (1024 * 1024)
        tmp.replace(audio_path)
        if size_mb <= max_inline_mb or rate == 24:
            return audio_path

    return audio_path


def extract_chapter_audio(
    video_path: Path,
    chapter: Chapter,
    cache_dir: Path,
    *,
    force: bool = False,
) -> Path:
    """Extract frame-accurate chapter audio (mono Ogg Opus) for audio-only mode."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    audio_path = cache_dir / f"ch{chapter.index:02d}_audio.ogg"
    if not force and audio_path.exists():
        return audio_path

    tmp = audio_path.with_suffix(".tmp.ogg")
    invocation = FfmpegInvocation(
        input_path=video_path,
        output_path=tmp,
        input_options=(("-ss", f"{chapter.start_seconds:.3f}"),),
        output_options=(
            "-t",
            f"{chapter.duration_seconds:.3f}",
            *OpusAudioProfile(bitrate_kbps=64).to_args(),
        ),
    )
    proc = subprocess.run(invocation.to_argv(), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise MediaError(
            f"ffmpeg chapter audio extraction failed for ch{chapter.index:02d}: "
            f"{proc.stderr.strip()}"
        )
    tmp.replace(audio_path)
    return audio_path


def extract_chapter_proxy(
    video_path: Path,
    chapter: Chapter,
    cache_dir: Path,
    *,
    visuals_mode: VisualsMode,
    proxy_fps: float,
    max_height: int | None,
    crf: int,
    force: bool = False,
) -> Path:
    """Extract frame-accurate chapter video+audio proxy with frame-aligned tail padding."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    proxy_path = cache_dir / f"ch{chapter.index:02d}_proxy_{visuals_mode}.mp4"
    if not force and proxy_path.exists():
        return proxy_path

    exact_dur = chapter.duration_seconds
    padded_dur = compute_padded_proxy_duration(exact_dur, proxy_fps)
    pad_extra = round((padded_dur - exact_dur) + (2.0 / proxy_fps), 3)
    proxy_tmp = proxy_path.with_suffix(".tmp.mp4")

    video_filters = [
        f"trim=duration={exact_dur:.3f}",
        "setpts=PTS-STARTPTS",
        f"fps={proxy_fps:g}",
    ]
    if max_height is not None:
        video_filters.append(f"scale=-2:'min({max_height},ih)':flags=lanczos")
    video_filters.append(f"tpad=stop_mode=clone:stop_duration={pad_extra:.3f}")

    invocation = FfmpegInvocation(
        input_path=video_path,
        output_path=proxy_tmp,
        input_options=(
            ("-ss", f"{chapter.start_seconds:.3f}"),
            ("-t", f"{exact_dur + 1.0:.3f}"),
        ),
        video_filters=tuple(video_filters),
        audio_filters=(
            f"atrim=duration={exact_dur:.3f}",
            "asetpts=PTS-STARTPTS",
            f"apad=whole_dur={padded_dur:.3f}",
        ),
        output_options=(
            "-t",
            f"{padded_dur:.3f}",
            *ProxyVideoProfile(crf=crf).to_args(),
        ),
    )
    proc = subprocess.run(invocation.to_argv(), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        proxy_tmp.unlink(missing_ok=True)
        raise MediaError(
            f"ffmpeg proxy extraction failed for ch{chapter.index:02d}: {proc.stderr.strip()}"
        )
    proxy_tmp.replace(proxy_path)
    return proxy_path
