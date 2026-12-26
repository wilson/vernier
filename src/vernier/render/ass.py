"""Advanced SubStation Alpha (`.ass`, V4+) subtitle renderer.

Differentiates speakers by font color (yellow, green, cyan, ...) rather than printing
speaker names inline, defaults to Helvetica, and places load-bearing visual notes in a
top-centered `VisualNote` style so they never collide with bottom dialogue subtitles.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from vernier.config import AssStyleConfig
from vernier.media import parse_mmss
from vernier.models import SpeakerRoster, Stage2Result, VideoManifest
from vernier.render import pick_translated_video_title

_SPEAKER_PREFIX_RE = re.compile(r"^\s*\*\*[^*]{1,60}:\*\*\s*")
_HEX_RE = re.compile(r"^#([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})([0-9A-Fa-f]{2})$")


@dataclass(frozen=True)
class _AssEvent:
    layer: int
    start: float
    end: float
    style: str
    actor: str
    text: str


def hex_to_ass_color(rgb_hex: str, *, alpha: int = 0) -> str:
    """Convert `#RRGGBB` hex color and alpha (`0` opaque..`255` transparent) to `&HAABBGGRR`."""
    match = _HEX_RE.match(rgb_hex.strip())
    if not match:
        raise ValueError(f"Expected #RRGGBB hex color, got {rgb_hex!r}")
    if not 0 <= alpha <= 255:
        raise ValueError(f"ASS alpha must be in 0..255, got {alpha}")
    rr, gg, bb = match.groups()
    return f"&H{alpha:02X}{bb.upper()}{gg.upper()}{rr.upper()}"


def format_ass_timestamp(seconds: float) -> str:
    """Format non-negative seconds as ASS `H:MM:SS.cc` with safe centisecond rounding."""
    total_cs = max(0, round(seconds * 100))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def sanitize_ass_text(text: str) -> str:
    """Clean dialogue text for ASS events: strip speaker prefixes, escape braces, preserve breaks."""
    cleaned = _SPEAKER_PREFIX_RE.sub("", text.strip())
    cleaned = cleaned.replace("{", "(").replace("}", ")")
    lines = [" ".join(line.split()) for line in cleaned.splitlines() if line.strip()]
    return r"\N".join(lines)


def _sanitize_actor(name: str) -> str:
    return name.replace(",", "").replace("\n", " ").strip()


def _speaker_style_map(
    speaker_roster: SpeakerRoster | None,
    stage2_by_ch: dict[int, Stage2Result],
) -> tuple[dict[str, str], list[str]]:
    """Assign deterministic `Speaker1`, `Speaker2`, ... styles in roster discovery order."""
    ordered_names: list[str] = []
    if speaker_roster:
        for sp in speaker_roster.speakers:
            key = sp.name.strip().casefold()
            if key and key not in ordered_names:
                ordered_names.append(key)

    for idx in sorted(stage2_by_ch.keys()):
        for cue in stage2_by_ch[idx].payload.subtitle_cues:
            if parse_mmss(cue.start_mmss) is None or not sanitize_ass_text(cue.text):
                continue
            key = cue.speaker.strip().casefold()
            if key and key not in ordered_names:
                ordered_names.append(key)

    if not ordered_names:
        ordered_names = ["speaker1"]

    style_for_key: dict[str, str] = {}
    style_names: list[str] = []
    for i, key in enumerate(ordered_names, start=1):
        style_name = f"Speaker{i}"
        style_for_key[key] = style_name
        style_names.append(style_name)
    return style_for_key, style_names


def _build_style_line(
    name: str,
    *,
    font: str,
    font_size: int,
    primary_color: str,
    italic: bool,
    alignment: int,
    margin_v: int,
    outline: float,
    shadow: float,
) -> str:
    italic_flag = -1 if italic else 0
    return (
        f"Style: {name},{font},{font_size},{primary_color},&H000000FF,&H00000000,&H80000000,"
        f"0,{italic_flag},0,0,100,100,0,0,1,{outline:g},{shadow:g},{alignment},80,80,{margin_v},1"
    )


def render_ass_subtitles(
    manifest: VideoManifest,
    stage2_by_ch: dict[int, Stage2Result],
    speaker_roster: SpeakerRoster | None,
    ass_config: AssStyleConfig,
    output_path: Path,
) -> Path:
    """Render an Advanced SubStation Alpha (`.ass`) subtitle file to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title = pick_translated_video_title(manifest, stage2_by_ch) or manifest.title
    style_for_key, style_names = _speaker_style_map(speaker_roster, stage2_by_ch)

    lines: list[str] = [
        "[Script Info]",
        f"Title: {title}",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {ass_config.play_res_x}",
        f"PlayResY: {ass_config.play_res_y}",
        "Collisions: Normal",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
    ]

    palette = ass_config.speaker_colors
    for i, style_name in enumerate(style_names):
        rgb = palette[i % len(palette)]
        lines.append(
            _build_style_line(
                style_name,
                font=ass_config.font,
                font_size=ass_config.font_size,
                primary_color=hex_to_ass_color(rgb),
                italic=False,
                alignment=2,
                margin_v=ass_config.margin_v,
                outline=ass_config.outline,
                shadow=ass_config.shadow,
            )
        )

    lines.append(
        _build_style_line(
            "VisualNote",
            font=ass_config.font,
            font_size=ass_config.visual_note_font_size,
            primary_color=hex_to_ass_color(ass_config.visual_note_color),
            italic=True,
            alignment=8,
            margin_v=max(24, ass_config.margin_v - 12),
            outline=max(1.5, ass_config.outline - 0.5),
            shadow=ass_config.shadow,
        )
    )

    dialogue_events: list[_AssEvent] = []
    visual_events: list[_AssEvent] = []

    for ch in manifest.chapters:
        s2 = stage2_by_ch.get(ch.index)
        if s2 is None:
            continue

        for cue in s2.payload.subtitle_cues:
            start_local = parse_mmss(cue.start_mmss)
            end_local = parse_mmss(cue.end_mmss)
            if start_local is None:
                continue
            start_abs = ch.start_seconds + start_local
            end_abs = (
                ch.start_seconds + end_local
                if end_local is not None and end_local > start_local
                else start_abs + 2.5
            )
            end_abs = min(ch.end_seconds, max(start_abs + 0.5, end_abs))
            text = sanitize_ass_text(cue.text)
            if not text:
                continue
            style = style_for_key.get(cue.speaker.strip().casefold(), style_names[0])
            dialogue_events.append(
                _AssEvent(
                    layer=0,
                    start=start_abs,
                    end=end_abs,
                    style=style,
                    actor=_sanitize_actor(cue.speaker),
                    text=text,
                )
            )

        for va in s2.payload.visual_aids:
            local_t = parse_mmss(va.timestamp_mmss)
            if local_t is None:
                continue
            start_abs = ch.start_seconds + local_t
            end_abs = min(ch.end_seconds, start_abs + 4.5)
            if end_abs <= start_abs + 0.4:
                continue
            desc = sanitize_ass_text(va.description)
            if not desc:
                continue
            visual_events.append(
                _AssEvent(
                    layer=1,
                    start=start_abs,
                    end=end_abs,
                    style="VisualNote",
                    actor="Visual",
                    text=f"Visual: {desc}",
                )
            )

    dialogue_events.sort(key=lambda ev: (ev.start, ev.end))
    visual_events.sort(key=lambda ev: (ev.start, ev.end))

    # Avoid visual note self-overlaps at top of screen
    trimmed_visuals: list[_AssEvent] = []
    for i, ev in enumerate(visual_events):
        end = ev.end
        if i + 1 < len(visual_events) and visual_events[i + 1].start < end:
            end = max(ev.start + 0.5, visual_events[i + 1].start - 0.05)
        trimmed_visuals.append(
            _AssEvent(
                layer=ev.layer,
                start=ev.start,
                end=end,
                style=ev.style,
                actor=ev.actor,
                text=ev.text,
            )
        )

    all_events = sorted(
        [*dialogue_events, *trimmed_visuals],
        key=lambda ev: (ev.start, ev.layer, ev.end),
    )

    lines.extend(
        [
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )
    for ev in all_events:
        start_s = format_ass_timestamp(ev.start)
        end_s = format_ass_timestamp(ev.end)
        lines.append(
            f"Dialogue: {ev.layer},{start_s},{end_s},{ev.style},{ev.actor},0,0,0,,{ev.text}"
        )

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output_path
