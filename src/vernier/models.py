"""Validated domain and boundary models for Vernier."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

VisualsMode = Literal["auto", "minimal", "none", "full"]
MediaResolutionLevel = Literal["low", "medium", "high"]
ThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh"]
ReferenceKind = Literal["video", "article", "paper", "book", "other"]
ConfidenceLevel = Literal["high", "medium", "low"]


class VisualSettings(BaseModel):
    """Resolved visual extraction and Stage 2 tokenization parameters."""

    model_config = ConfigDict(extra="forbid")

    fps: float | None = Field(default=None, gt=0.0, le=24.0)
    proxy_fps: float | None = Field(default=None, gt=0.0, le=24.0)
    media_resolution: MediaResolutionLevel = "high"
    max_height: int | None = Field(default=None, gt=0)
    crf: int | None = Field(default=None, ge=0, le=51)


VISUAL_PRESETS: dict[VisualsMode, VisualSettings] = {
    "auto": VisualSettings(
        fps=0.5,
        proxy_fps=1.0,
        media_resolution="high",
        max_height=1080,
        crf=20,
    ),
    "minimal": VisualSettings(
        fps=0.25,
        proxy_fps=0.5,
        media_resolution="low",
        max_height=720,
        crf=24,
    ),
    "none": VisualSettings(
        fps=None,
        proxy_fps=None,
        media_resolution="low",
        max_height=None,
        crf=None,
    ),
    "full": VisualSettings(
        fps=0.5,
        proxy_fps=1.0,
        media_resolution="high",
        max_height=None,
        crf=18,
    ),
}


class RawProbeChapter(BaseModel):
    """Untrusted ffprobe chapter entry validated at the boundary."""

    model_config = ConfigDict(extra="ignore")

    id: int | str | None = None
    start_time: float
    end_time: float
    tags: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_bounds(self) -> RawProbeChapter:
        if not (math.isfinite(self.start_time) and math.isfinite(self.end_time)):
            raise ValueError("Chapter timestamps must be finite")
        if self.start_time < 0 or self.end_time <= self.start_time:
            raise ValueError(
                f"Invalid chapter bounds: start={self.start_time}, end={self.end_time}"
            )
        return self


class RawProbeFormat(BaseModel):
    """Untrusted ffprobe format metadata validated at the boundary."""

    model_config = ConfigDict(extra="ignore")

    duration: float
    tags: dict[str, str] = Field(default_factory=dict)

    @field_validator("duration")
    @classmethod
    def _check_duration(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Video duration must be positive and finite, got {value}")
        return value


class RawProbeStream(BaseModel):
    """Untrusted ffprobe stream entry validated at the boundary."""

    model_config = ConfigDict(extra="ignore")

    codec_type: str = ""
    tags: dict[str, str] = Field(default_factory=dict)


class RawProbeOutput(BaseModel):
    """Top-level ffprobe JSON boundary sink."""

    model_config = ConfigDict(extra="ignore")

    format: RawProbeFormat
    streams: list[RawProbeStream] = Field(default_factory=list)
    chapters: list[RawProbeChapter] = Field(default_factory=list)


class Chapter(BaseModel):
    """Validated chapter time span."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=1)
    title: str = Field(min_length=1)
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(gt=0.0)

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @model_validator(mode="after")
    def _check_order(self) -> Chapter:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("Chapter end_seconds must exceed start_seconds")
        return self


class VideoManifest(BaseModel):
    """Validated media metadata and chapter plan."""

    model_config = ConfigDict(extra="forbid")

    source_path: str
    title: str
    artist: str = ""
    description: str = ""
    audio_language: str = ""
    source_url: str = ""
    duration_seconds: float = Field(gt=0.0)
    chapters: list[Chapter] = Field(min_length=1)


class UsageStats(BaseModel):
    """Token and timing accounting for a backend call."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    elapsed_seconds: float = 0.0


class WordTiming(BaseModel):
    """Single word with start and end offsets in seconds."""

    model_config = ConfigDict(extra="forbid")

    word: str
    start_seconds: float = Field(ge=0.0)
    end_seconds: float = Field(ge=0.0)


class Stage1Result(BaseModel):
    """Validated Stage 1 verbatim transcription output."""

    model_config = ConfigDict(extra="forbid")

    chapter_index: int = Field(ge=0)
    backend: str = "gemini"
    model: str
    language_codes: list[str] = Field(default_factory=list)
    detected_languages: list[str] = Field(default_factory=list)
    full_text: str
    words: list[WordTiming] = Field(default_factory=list)
    timestamped_lines: list[str] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)


class SpeakerProfile(BaseModel):
    """Identified speaker anchored across chapters."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        description=(
            "Display name for this speaker (e.g., 'Jeremy Howard', 'Ivan Denisov', "
            "or 'Host' / 'Speaker 1' if unnamed)."
        )
    )
    role: str = Field(description="Brief role label (e.g., 'host', 'guest', 'narrator').")
    identifying_cues: str = Field(
        description=(
            "Concise visual and/or vocal anchor so parallel chapters assign the same "
            "speaker consistently."
        )
    )


class SpeakerRoster(BaseModel):
    """Locked speaker list discovered in the lead chapter or supplied by the user."""

    model_config = ConfigDict(extra="forbid")

    is_multi_speaker: bool
    speakers: list[SpeakerProfile] = Field(default_factory=list)


class CorrectionEntry(BaseModel):
    """Substantive correction where Stage 2 overrode Stage 1."""

    model_config = ConfigDict(extra="forbid")

    timestamp_mmss: str = Field(
        description="Chapter-relative timestamp (MM:SS) where the correction occurs."
    )
    stage1_text: str = Field(description="Exact word or short phrase from Stage 1.")
    corrected_text: str = Field(
        description="Corrected word or phrase (in the output language, or source+gloss)."
    )
    evidence: Literal["visual", "audio", "both", "context"] = Field(
        description="Primary basis for overriding Stage 1: visual, audio, both, or context."
    )
    rationale: str = Field(description="Concise one-sentence explanation.")


class VisualAidEntry(BaseModel):
    """Load-bearing visual aid documented in the transcript."""

    model_config = ConfigDict(extra="forbid")

    timestamp_mmss: str = Field(
        description="Chapter-relative timestamp (MM:SS) when the visual aid appears."
    )
    description: str = Field(
        description="Concise visual note included in the prose (without '> Visual:' prefix)."
    )
    why_load_bearing: str = Field(
        description="Brief justification for why this visual adds non-redundant context."
    )


class UncertaintyEntry(BaseModel):
    """Flagged passage that remains genuinely ambiguous after checking audio and video."""

    model_config = ConfigDict(extra="forbid")

    timestamp_mmss: str = Field(description="Chapter-relative timestamp (MM:SS).")
    excerpt: str = Field(description="Short surrounding phrase or best guess.")
    note: str = Field(description="Why it remains uncertain.")


class OmittedSegment(BaseModel):
    """Paid third-party sponsor segment omitted during Stage 2 refinement."""

    model_config = ConfigDict(extra="forbid")

    start_mmss: str = Field(description="Chapter-relative start timestamp (MM:SS).")
    end_mmss: str = Field(description="Chapter-relative end timestamp (MM:SS).")
    sponsor: str = Field(description="Sponsor or brand name (or 'Unknown' if unnamed).")
    reason: str = Field(description="Brief visual/audio cues identifying this as a paid ad read.")


class ReferenceCandidate(BaseModel):
    """Cited work identified from on-screen overlays or speech for footnote resolution."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(
        description="Short lowercase ASCII slug matching an inline [^key] marker in prose_markdown."
    )
    title: str = Field(description="Exact title of the video, paper, article, or book.")
    creator: str = Field(default="", description="Author, channel, speaker, or publication.")
    year: str = Field(default="", description="Release or publication year if shown or stated.")
    kind: ReferenceKind = Field(
        default="other",
        description="Work type: video, article, paper, book, or other.",
    )
    context: str = Field(default="", description="Brief note on how it is referenced.")


class CitationLookupPayload(BaseModel):
    """Structured search-grounded resolution response for a single ReferenceCandidate."""

    model_config = ConfigDict(extra="forbid")

    confidence: ConfidenceLevel = Field(
        description="Confidence that the URL is the exact canonical source ('high', 'medium', 'low')."
    )
    url: str | None = Field(
        default=None,
        description="Canonical direct URL (never a search-results URL); null if not high confidence.",
    )
    canonical_title: str = Field(default="", description="Verified title of the referenced work.")
    source_label: str = Field(
        default="", description="Concise attribution (creator, channel, or journal and year)."
    )
    rationale: str = Field(default="", description="Brief explanation of the match or omission.")


class ResolvedCitation(BaseModel):
    """Cached citation resolution outcome for one deduplicated reference."""

    model_config = ConfigDict(extra="forbid")

    dedup_id: str
    candidate: ReferenceCandidate
    status: Literal["verified", "omitted"]
    url: str = ""
    canonical_title: str = ""
    source_label: str = ""
    confidence: ConfidenceLevel = "low"
    rationale: str = ""


class CitationCache(BaseModel):
    """On-disk cache mapping deduplicated reference IDs to resolution outcomes."""

    model_config = ConfigDict(extra="forbid")

    entries: dict[str, ResolvedCitation] = Field(default_factory=dict)


class SubtitleCue(BaseModel):
    """Single timed subtitle dialogue cue in chapter-relative coordinates."""

    model_config = ConfigDict(extra="forbid")

    start_mmss: str = Field(description="Chapter-relative cue start (MM:SS or MM:SS.d).")
    end_mmss: str = Field(description="Chapter-relative cue end (MM:SS or MM:SS.d), after start.")
    speaker: str = Field(
        description="Speaker name from the locked roster (used for color; omitted from cue text)."
    )
    text: str = Field(
        description="1-2 line subtitle text in the target language without speaker prefixes."
    )


class Stage2ProsePayload(BaseModel):
    """Structured Stage 2 contract when Markdown prose is requested without subtitles."""

    model_config = ConfigDict(extra="forbid")

    translated_video_title: str | None = Field(
        default=None,
        description="Target-language translation of the video title when in a different language; else null.",
    )
    translated_chapter_title: str | None = Field(
        default=None,
        description="Target-language translation of this chapter's title when in a different language; else null.",
    )
    speakers_identified: list[SpeakerProfile] = Field(
        default_factory=list,
        description="Speakers heard or seen in this chapter.",
    )
    prose_markdown: str = Field(
        description="Publication-ready Markdown transcript for this chapter in the target language."
    )
    corrections: list[CorrectionEntry] = Field(default_factory=list)
    visual_aids: list[VisualAidEntry] = Field(default_factory=list)
    uncertainties: list[UncertaintyEntry] = Field(default_factory=list)
    omitted_segments: list[OmittedSegment] = Field(default_factory=list)
    references: list[ReferenceCandidate] = Field(default_factory=list)


class Stage2Payload(Stage2ProsePayload):
    """Full Stage 2 contract including timed subtitle cues for ASS generation."""

    model_config = ConfigDict(extra="forbid")

    subtitle_cues: list[SubtitleCue] = Field(
        default_factory=list,
        description="Chronological 1-2 line subtitle cues covering spoken dialogue in this chapter.",
    )


class Stage2Result(BaseModel):
    """Cached Stage 2 result including execution parameters and usage."""

    model_config = ConfigDict(extra="forbid")

    chapter_index: int = Field(ge=1)
    backend: str = "gemini"
    model: str
    visuals_mode: VisualsMode = "auto"
    output_language: str = "en"
    fps: float | None = Field(default=None, gt=0.0, le=24.0)
    media_resolution: MediaResolutionLevel = "high"
    thinking_level: ThinkingLevel = "medium"
    has_subtitles: bool = False
    skip_sponsors: bool = False
    citations_enabled: bool = False
    extra_instructions: str = ""
    payload: Stage2Payload
    usage: UsageStats = Field(default_factory=UsageStats)
