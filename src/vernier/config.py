"""XDG path resolution and strict `settings.toml` configuration loading."""

from __future__ import annotations

import hashlib
import os
import re
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from vernier.errors import ConfigError
from vernier.models import (
    MediaResolutionLevel,
    ThinkingLevel,
    VisualsMode,
)

DEFAULT_SPEAKER_COLORS: tuple[str, ...] = (
    "#FFFF55",  # Yellow
    "#66FF66",  # Green
    "#55FFFF",  # Cyan
    "#FF88CC",  # Pink
    "#FFAA55",  # Orange
    "#CC99FF",  # Lavender
)

_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


class AssStyleConfig(BaseModel):
    """Subtitle styling options for Advanced SubStation Alpha (`.ass`) output."""

    model_config = ConfigDict(extra="forbid")

    font: str = Field(default="Helvetica", min_length=1)
    font_size: int = Field(default=54, ge=12, le=160)
    visual_note_font_size: int = Field(default=40, ge=12, le=120)
    play_res_x: int = Field(default=1920, ge=320)
    play_res_y: int = Field(default=1080, ge=240)
    margin_v: int = Field(default=48, ge=0)
    outline: float = Field(default=2.5, ge=0.0)
    shadow: float = Field(default=1.0, ge=0.0)
    speaker_colors: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SPEAKER_COLORS),
        min_length=1,
    )
    visual_note_color: str = "#E8E8E8"

    @field_validator("speaker_colors")
    @classmethod
    def _validate_speaker_colors(cls, colors: list[str]) -> list[str]:
        for color in colors:
            if not _HEX_COLOR_RE.match(color):
                raise ValueError(f"ASS color must be #RRGGBB hex, got {color!r}")
        return colors

    @field_validator("visual_note_color")
    @classmethod
    def _validate_visual_color(cls, color: str) -> str:
        if not _HEX_COLOR_RE.match(color):
            raise ValueError(f"visual_note_color must be #RRGGBB hex, got {color!r}")
        return color


class Settings(BaseModel):
    """Validated user configuration loaded from `settings.toml` and merged with CLI flags."""

    model_config = ConfigDict(extra="forbid")

    project: str | None = None
    transcribe_backend: str = "gemini"
    refine_backend: str = "gemini"
    transcribe_model: str = "gemini-transcribe-1"
    refine_model: str = "gemini-4-neon"
    transcribe_location: str = "us"
    refine_location: str = "global"
    visuals: VisualsMode = "auto"
    output_language: str = "en"
    transcript: bool = True
    subtitles: bool = False
    languages: list[str] = Field(default_factory=list)
    thinking_level: ThinkingLevel = "medium"
    fps: float | None = Field(default=None, gt=0.0, le=24.0)
    proxy_fps: float | None = Field(default=None, gt=0.0, le=24.0)
    media_resolution: MediaResolutionLevel | None = None
    max_height: int | None = Field(default=None, ge=0)
    chunk_seconds: float = Field(default=600.0, gt=0.0)
    workers: int = Field(default=4, ge=1, le=32)
    review: bool = False
    skip_sponsors: bool = True
    citations: bool = True
    instructions: str = ""
    timeout_seconds: float = Field(default=600.0, gt=0.0)
    max_retries: int = Field(default=4, ge=0, le=10)
    ass: AssStyleConfig = Field(default_factory=AssStyleConfig)

    @model_validator(mode="after")
    def _validate_outputs(self) -> Settings:
        if not self.transcript and not self.subtitles:
            raise ValueError("At least one of `transcript` or `subtitles` must be enabled")
        return self


def xdg_config_home() -> Path:
    """Return `$XDG_CONFIG_HOME/vernier` (default `~/.config/vernier`)."""
    base = os.environ.get("XDG_CONFIG_HOME", "").strip()
    root = Path(base).expanduser() if base else (Path.home() / ".config")
    return root / "vernier"


def xdg_cache_home() -> Path:
    """Return `$XDG_CACHE_HOME/vernier` (default `~/.cache/vernier`)."""
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(base).expanduser() if base else (Path.home() / ".cache")
    return root / "vernier"


def default_config_path() -> Path:
    """Default location of the optional TOML configuration file."""
    return xdg_config_home() / "settings.toml"


def video_cache_dir(video_path: Path, cache_root: Path | None = None) -> Path:
    """Compute a collision-resistant cache directory inside `$XDG_CACHE_HOME/vernier`."""
    resolved = video_path.expanduser().resolve()
    size = resolved.stat().st_size if resolved.is_file() else 0
    digest = hashlib.sha256(f"{resolved}\0{size}".encode()).hexdigest()[:12]
    safe_stem = _SAFE_STEM_RE.sub("_", resolved.stem).strip("._-") or "video"
    root = cache_root.expanduser().resolve() if cache_root else xdg_cache_home()
    return root / f"{safe_stem[:64]}-{digest}"


def load_settings(config_path: Path | None = None, *, explicit: bool = False) -> Settings:
    """Load optional `settings.toml`, validate strictly, and overlay environment variables."""
    target = config_path.expanduser() if config_path else default_config_path()
    raw_data: dict[str, Any] = {}

    if target.is_file():
        try:
            raw_data = tomllib.loads(target.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ConfigError(f"Failed to read config file {target}: {exc}") from exc
    elif explicit:
        raise ConfigError(f"Config file not found: {target}")

    # Environment variables override settings.toml when present
    if env_project := os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip():
        raw_data.setdefault("project", env_project)
        raw_data["project"] = env_project
    if env_tloc := os.environ.get("GOOGLE_CLOUD_TRANSCRIBE_LOCATION", "").strip():
        raw_data["transcribe_location"] = env_tloc
    if env_rloc := os.environ.get("GOOGLE_CLOUD_LOCATION", "").strip():
        raw_data["refine_location"] = env_rloc

    try:
        return Settings.model_validate(raw_data)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration in {target}:\n{exc}") from exc
