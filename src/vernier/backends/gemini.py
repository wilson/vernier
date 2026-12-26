"""Vertex AI / Gemini Enterprise adapters for Stage 1 (`transcribe-1`) and Stage 2 (`neon`)."""

from __future__ import annotations

import time
from typing import Any

import google.auth
from google import genai
from google.auth import exceptions as google_auth_exceptions
from google.auth.transport.requests import Request as GoogleAuthRequest
from google.genai import errors as genai_errors
from google.genai import types

from vernier.backends.base import (
    CitationResolveRequest,
    RefineBackendConfig,
    RefineRequest,
    TranscribeBackendConfig,
    TranscribeRequest,
)
from vernier.citations import verify_citation_url
from vernier.errors import AuthError, BackendError, ConfigError
from vernier.media import group_words_into_lines, parse_google_duration
from vernier.models import (
    CitationLookupPayload,
    ResolvedCitation,
    Stage1Result,
    Stage2Payload,
    Stage2ProsePayload,
    Stage2Result,
    UsageStats,
    WordTiming,
)
from vernier.prompts import build_citation_lookup_prompts, build_stage2_prompts
from vernier.retry import call_with_backoff

_MEDIA_RES_MAP = {
    "low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
    "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
    "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH,
}

_THINKING_LEVEL_MAP = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
    "xhigh": types.ThinkingLevel.XHIGH,
}

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_VERTEX_GROUNDING_REDIRECT_HOSTS = frozenset({"vertexaisearch.cloud.google.com"})


def resolve_gcloud_project(project: str | None) -> str:
    """Validate Google Cloud ADC and resolve the active GCP project ID."""
    project_hint = project or "YOUR_PROJECT_ID"
    try:
        creds, adc_project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        if not creds.valid:
            creds.refresh(GoogleAuthRequest())
    except (
        google_auth_exceptions.DefaultCredentialsError,
        google_auth_exceptions.RefreshError,
    ) as exc:
        raise AuthError(
            f"Google Cloud authentication failed: {exc}\n"
            "Run:\n"
            "  gcloud auth application-default login\n"
            f"  gcloud auth application-default set-quota-project {project_hint}",
            exit_code=1,
        ) from exc

    resolved = (project or adc_project or "").strip()
    if not resolved:
        raise ConfigError(
            "No Google Cloud project configured. Do one of:\n"
            "  - pass `--project YOUR_PROJECT_ID`,\n"
            "  - export `GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID`,\n"
            '  - set `project = "..."` in settings.toml, or\n'
            "  - run `gcloud config set project YOUR_PROJECT_ID`"
        )
    return resolved


def is_retryable_genai_error(exc: Exception) -> bool:
    """Return True for transient network errors and retryable HTTP status codes."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        return isinstance(code, int) and code in _RETRYABLE_STATUS_CODES
    return False


def build_genai_client(project: str, location: str, *, timeout_seconds: float) -> genai.Client:
    """Create a Vertex AI / Gemini Enterprise SDK client with explicit request timeout."""
    timeout_ms = max(1_000, round(timeout_seconds * 1_000))
    return genai.Client(
        enterprise=True,
        project=project,
        location=location,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


def extract_usage(response: Any, elapsed_seconds: float) -> UsageStats:
    """Safely extract token usage accounting from a `GenerateContentResponse`."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return UsageStats(elapsed_seconds=round(elapsed_seconds, 2))
    return UsageStats(
        prompt_tokens=int(getattr(meta, "prompt_token_count", None) or 0),
        output_tokens=int(getattr(meta, "candidates_token_count", None) or 0),
        thoughts_tokens=int(getattr(meta, "thoughts_token_count", None) or 0),
        cached_tokens=int(getattr(meta, "cached_content_token_count", None) or 0),
        total_tokens=int(getattr(meta, "total_token_count", None) or 0),
        elapsed_seconds=round(elapsed_seconds, 2),
    )


def parse_stage1_response(
    response: Any,
    *,
    chapter_index: int,
    model: str,
    language_codes: list[str],
    elapsed_seconds: float,
) -> Stage1Result:
    """Validate and normalize a `gemini-transcribe-1` response into a `Stage1Result`."""
    text_chunks: list[str] = []
    words: list[WordTiming] = []
    detected_langs: list[str] = []

    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            at = getattr(part, "audio_transcription", None)
            if at is not None:
                lang = (getattr(at, "language_code", None) or "").strip()
                if lang and lang not in detected_langs:
                    detected_langs.append(lang)
                if getattr(at, "text", None):
                    text_chunks.append(at.text.strip())
                for w in getattr(at, "words", None) or []:
                    word_text = (getattr(w, "word", None) or "").strip()
                    if not word_text:
                        continue
                    words.append(
                        WordTiming(
                            word=word_text,
                            start_seconds=parse_google_duration(getattr(w, "start_offset", None)),
                            end_seconds=parse_google_duration(getattr(w, "end_offset", None)),
                        )
                    )
            elif getattr(part, "text", None):
                text_chunks.append(part.text.strip())

    if not text_chunks and getattr(response, "text", None):
        text_chunks.append(response.text.strip())

    full_text = "\n".join(chunk for chunk in text_chunks if chunk).strip()
    if not full_text and words:
        full_text = " ".join(w.word for w in words)

    if not full_text:
        raise BackendError(
            f"Stage 1 ({model}) returned empty transcript (chapter_index={chapter_index})"
        )

    timestamped_lines = group_words_into_lines(words, window_seconds=10.0)
    if not timestamped_lines:
        timestamped_lines = [f"[0:00] {full_text}"]

    return Stage1Result(
        chapter_index=chapter_index,
        backend="gemini",
        model=model,
        language_codes=language_codes,
        detected_languages=detected_langs,
        full_text=full_text,
        words=words,
        timestamped_lines=timestamped_lines,
        usage=extract_usage(response, elapsed_seconds),
    )


class GeminiTranscribeBackend:
    """Stage 1 adapter backed by Vertex AI `gemini-transcribe-1`."""

    name = "gemini"

    def __init__(self, config: TranscribeBackendConfig) -> None:
        self._config = config
        self._resolved_project: str | None = config.project

    def preflight(self) -> None:
        self._resolved_project = resolve_gcloud_project(self._config.project)

    def _project(self) -> str:
        if not self._resolved_project:
            self.preflight()
        assert self._resolved_project is not None
        return self._resolved_project

    def transcribe(self, request: TranscribeRequest) -> tuple[Stage1Result, dict[str, Any]]:
        audio_bytes = request.audio_path.read_bytes()
        cfg_kwargs: dict[str, Any] = {
            "mode": types.AudioTranscriptionConfigMode.VERBATIM,
            "word_timestamp": True,
        }
        if request.language_codes:
            cfg_kwargs["language_codes"] = request.language_codes
        if request.custom_vocabulary:
            cfg_kwargs["custom_vocabulary"] = request.custom_vocabulary[:1000]

        gen_config = types.GenerateContentConfig(
            audio_transcription_config=types.AudioTranscriptionConfig(**cfg_kwargs)
        )
        client = build_genai_client(
            self._project(),
            self._config.location,
            timeout_seconds=self._config.timeout_seconds,
        )

        def _invoke() -> Any:
            return client.models.generate_content(
                model=self._config.model,
                contents=[
                    types.Part(
                        inline_data=types.Blob(
                            mime_type="audio/ogg",
                            data=audio_bytes,
                        )
                    )
                ],
                config=gen_config,
            )

        t0 = time.monotonic()
        try:
            response = call_with_backoff(
                _invoke,
                is_retryable=is_retryable_genai_error,
                max_retries=self._config.max_retries,
            )
        except genai_errors.APIError as exc:
            raise BackendError(f"Vertex AI transcription error: {exc}") from exc
        elapsed = time.monotonic() - t0

        result = parse_stage1_response(
            response,
            chapter_index=request.chapter_index,
            model=self._config.model,
            language_codes=request.language_codes,
            elapsed_seconds=elapsed,
        )
        raw_dump = response.model_dump(mode="json", exclude_none=True)
        return result, raw_dump


class GeminiMultimodalBackend:
    """Stage 2 multimodal refinement adapter backed by Vertex AI Gemini models."""

    name = "gemini"

    def __init__(self, config: RefineBackendConfig) -> None:
        self._config = config
        self._resolved_project: str | None = config.project

    def preflight(self) -> None:
        self._resolved_project = resolve_gcloud_project(self._config.project)

    def _project(self) -> str:
        if not self._resolved_project:
            self.preflight()
        assert self._resolved_project is not None
        return self._resolved_project

    def refine(self, request: RefineRequest) -> Stage2Result:
        media_bytes = request.media_path.read_bytes()
        system_instruction, user_prompt = build_stage2_prompts(
            request.manifest,
            request.chapter,
            request.stage1,
            visuals_mode=request.visuals_mode,
            output_language=request.output_language,
            speaker_roster=request.speaker_roster,
            include_subtitles=request.include_subtitles,
            skip_sponsors=request.skip_sponsors,
            extract_citations=request.extract_citations,
            extra_instructions=request.extra_instructions,
        )

        if request.visuals_mode == "none":
            media_part = types.Part(inline_data=types.Blob(mime_type="audio/ogg", data=media_bytes))
        else:
            if request.fps is None:
                raise ConfigError("fps must be set when visuals_mode != 'none'")
            media_part = types.Part(
                inline_data=types.Blob(mime_type="video/mp4", data=media_bytes),
                media_processing=types.MediaProcessing.STATIC,
                video_metadata=types.VideoMetadata(
                    fps=request.fps,
                    content_layers=[
                        types.VideoMetadataContentLayer.FRAMES,
                        types.VideoMetadataContentLayer.AUDIO,
                    ],
                ),
            )

        schema_cls: type[Stage2ProsePayload] = (
            Stage2Payload if request.include_subtitles else Stage2ProsePayload
        )
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "thinking_config": types.ThinkingConfig(
                thinking_level=_THINKING_LEVEL_MAP[request.thinking_level]
            ),
            "response_mime_type": "application/json",
            "response_schema": schema_cls,
            "temperature": 0.2,
        }
        if request.visuals_mode != "none":
            config_kwargs["media_resolution"] = _MEDIA_RES_MAP[request.media_resolution]

        gen_config = types.GenerateContentConfig(**config_kwargs)
        client = build_genai_client(
            self._project(),
            self._config.location,
            timeout_seconds=self._config.timeout_seconds,
        )

        def _invoke() -> Any:
            return client.models.generate_content(
                model=self._config.model,
                contents=[media_part, user_prompt],
                config=gen_config,
            )

        t0 = time.monotonic()
        try:
            response = call_with_backoff(
                _invoke,
                is_retryable=is_retryable_genai_error,
                max_retries=self._config.max_retries,
            )
        except genai_errors.APIError as exc:
            raise BackendError(
                f"Vertex AI refinement error on chapter {request.chapter.index}: {exc}"
            ) from exc
        elapsed = time.monotonic() - t0

        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise BackendError(
                f"Stage 2 ({self._config.model}) returned empty response for "
                f"chapter {request.chapter.index}"
            )

        parsed = schema_cls.model_validate_json(raw_text)
        payload = (
            parsed
            if isinstance(parsed, Stage2Payload)
            else Stage2Payload.model_validate(parsed.model_dump())
        )
        return Stage2Result(
            chapter_index=request.chapter.index,
            backend=self.name,
            model=self._config.model,
            visuals_mode=request.visuals_mode,
            output_language=request.output_language,
            fps=request.fps,
            media_resolution=request.media_resolution,
            thinking_level=request.thinking_level,
            has_subtitles=request.include_subtitles,
            skip_sponsors=request.skip_sponsors,
            citations_enabled=request.extract_citations,
            extra_instructions=request.extra_instructions,
            payload=payload,
            usage=extract_usage(response, elapsed),
        )


def _extract_grounding_urls(response: Any) -> list[str]:
    """Collect web URIs returned in Vertex AI Google Search grounding metadata."""
    urls: list[str] = []
    for cand in getattr(response, "candidates", None) or []:
        meta = getattr(cand, "grounding_metadata", None)
        for chunk in getattr(meta, "grounding_chunks", None) or []:
            web = getattr(chunk, "web", None)
            uri = (getattr(web, "uri", None) or "").strip() if web is not None else ""
            if uri and uri not in urls:
                urls.append(uri)
    return urls


class GeminiCitationResolver:
    """Search-grounded citation URL resolver backed by Vertex AI Google Search grounding."""

    name = "gemini"

    def __init__(self, config: RefineBackendConfig) -> None:
        self._config = config
        self._resolved_project: str | None = config.project

    def preflight(self) -> None:
        self._resolved_project = resolve_gcloud_project(self._config.project)

    def _project(self) -> str:
        if not self._resolved_project:
            self.preflight()
        assert self._resolved_project is not None
        return self._resolved_project

    def resolve(self, request: CitationResolveRequest) -> ResolvedCitation:
        system_instruction, user_prompt = build_citation_lookup_prompts(
            request.candidate,
            video_title=request.video_title,
        )
        gen_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(google_search=types.GoogleSearch())],
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            response_mime_type="application/json",
            response_schema=CitationLookupPayload,
            temperature=0.0,
        )
        client = build_genai_client(
            self._project(),
            self._config.location,
            timeout_seconds=min(120.0, self._config.timeout_seconds),
        )

        def _invoke() -> Any:
            return client.models.generate_content(
                model=self._config.model,
                contents=[user_prompt],
                config=gen_config,
            )

        try:
            response = call_with_backoff(
                _invoke,
                is_retryable=is_retryable_genai_error,
                max_retries=self._config.max_retries,
            )
        except genai_errors.APIError as exc:
            raise BackendError(f"Vertex AI citation lookup error: {exc}") from exc

        raw_text = getattr(response, "text", None)
        if not raw_text:
            return ResolvedCitation(
                dedup_id=request.dedup_id,
                candidate=request.candidate,
                status="omitted",
                confidence="low",
                rationale="empty citation lookup response",
            )

        parsed = CitationLookupPayload.model_validate_json(raw_text)
        grounded_urls = _extract_grounding_urls(response)
        verified_url, note = verify_citation_url(
            parsed.url,
            confidence=parsed.confidence,
            grounded_urls=grounded_urls,
            redirect_hosts=_VERTEX_GROUNDING_REDIRECT_HOSTS,
            timeout_seconds=min(15.0, self._config.timeout_seconds),
        )
        if verified_url is None:
            return ResolvedCitation(
                dedup_id=request.dedup_id,
                candidate=request.candidate,
                status="omitted",
                canonical_title=parsed.canonical_title,
                source_label=parsed.source_label,
                confidence=parsed.confidence,
                rationale=parsed.rationale or note,
            )

        return ResolvedCitation(
            dedup_id=request.dedup_id,
            candidate=request.candidate,
            status="verified",
            url=verified_url,
            canonical_title=parsed.canonical_title or request.candidate.title,
            source_label=parsed.source_label,
            confidence="high",
            rationale=parsed.rationale or note,
        )
