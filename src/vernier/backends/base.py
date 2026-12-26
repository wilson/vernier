"""Backend adapter protocols and request types for Stage 1 and Stage 2."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from vernier.models import (
    Chapter,
    MediaResolutionLevel,
    ReferenceCandidate,
    ResolvedCitation,
    SpeakerRoster,
    Stage1Result,
    Stage2Result,
    ThinkingLevel,
    VideoManifest,
    VisualsMode,
)


@dataclass(frozen=True)
class TranscribeBackendConfig:
    """Runtime configuration passed when instantiating a Stage 1 backend."""

    model: str
    project: str | None = None
    location: str = "us"
    timeout_seconds: float = 600.0
    max_retries: int = 4


@dataclass(frozen=True)
class RefineBackendConfig:
    """Runtime configuration passed when instantiating a Stage 2 backend."""

    model: str
    project: str | None = None
    location: str = "global"
    timeout_seconds: float = 600.0
    max_retries: int = 4


@dataclass(frozen=True)
class TranscribeRequest:
    """Inputs for a Stage 1 verbatim transcription call."""

    audio_path: Path
    chapter_index: int = 0
    language_codes: list[str] = field(default_factory=list)
    custom_vocabulary: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RefineRequest:
    """Inputs for a Stage 2 multimodal verification/refinement call."""

    manifest: VideoManifest
    chapter: Chapter
    media_path: Path
    stage1: Stage1Result
    visuals_mode: VisualsMode
    output_language: str
    speaker_roster: SpeakerRoster | None
    fps: float | None
    media_resolution: MediaResolutionLevel
    thinking_level: ThinkingLevel
    include_subtitles: bool = False
    skip_sponsors: bool = True
    extract_citations: bool = False
    extra_instructions: str = ""


@dataclass(frozen=True)
class CitationResolveRequest:
    """Inputs for resolving a single deduplicated ReferenceCandidate to a canonical URL."""

    dedup_id: str
    candidate: ReferenceCandidate
    video_title: str


class TranscriberBackend(Protocol):
    """Plugin interface for Stage 1 verbatim speech-to-text backends."""

    name: str

    def preflight(self) -> None:
        """Validate credentials and configuration before running expensive media work."""
        ...

    def transcribe(self, request: TranscribeRequest) -> tuple[Stage1Result, dict[str, Any]]:
        """Transcribe `request.audio_path` verbatim with word timings."""
        ...


class RefinerBackend(Protocol):
    """Plugin interface for Stage 2 multimodal refinement backends."""

    name: str

    def preflight(self) -> None:
        """Validate credentials and configuration before running expensive media work."""
        ...

    def refine(self, request: RefineRequest) -> Stage2Result:
        """Refine Stage 1 output against chapter audio/video and return structured results."""
        ...


class CitationResolverBackend(Protocol):
    """Plugin interface for search-grounded canonical citation URL resolution."""

    name: str

    def preflight(self) -> None:
        """Validate credentials and configuration before running citation lookups."""
        ...

    def resolve(self, request: CitationResolveRequest) -> ResolvedCitation:
        """Resolve `request.candidate` to a verified URL or return an omitted outcome."""
        ...
