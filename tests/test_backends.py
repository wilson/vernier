"""Tests for the backend plugin registry and Vertex AI Gemini adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.auth import exceptions as google_auth_exceptions
from google.genai import errors as genai_errors

from vernier import backends, prompts
from vernier.backends import gemini
from vernier.backends.base import (
    CitationResolveRequest,
    RefineBackendConfig,
    RefineRequest,
    TranscribeBackendConfig,
    TranscribeRequest,
)
from vernier.errors import AuthError, BackendError, ConfigError
from vernier.models import (
    Chapter,
    CitationLookupPayload,
    ReferenceCandidate,
    SpeakerProfile,
    SpeakerRoster,
    Stage1Result,
    Stage2Payload,
    Stage2ProsePayload,
    SubtitleCue,
    VideoManifest,
)


def test_backend_registry_and_entrypoint_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "gemini" in backends.list_transcribers()
    assert "gemini" in backends.list_refiners()
    assert "gemini" in backends.list_citation_resolvers()

    with pytest.raises(ConfigError, match="Unknown transcribe backend"):
        backends.create_transcriber("nope", TranscribeBackendConfig(model="x"))
    with pytest.raises(ConfigError, match="Unknown refine backend"):
        backends.create_refiner("nope", RefineBackendConfig(model="x"))
    with pytest.raises(ConfigError, match="Unknown citation resolver backend"):
        backends.create_citation_resolver("nope", RefineBackendConfig(model="x"))

    sentinel_t: Any = SimpleNamespace(name="dummy-t")
    sentinel_r: Any = SimpleNamespace(name="dummy-r")
    sentinel_c: Any = SimpleNamespace(name="dummy-c")
    monkeypatch.setattr(backends, "_TRANSCRIBERS", dict(backends._TRANSCRIBERS))
    monkeypatch.setattr(backends, "_REFINERS", dict(backends._REFINERS))
    monkeypatch.setattr(backends, "_CITATION_RESOLVERS", dict(backends._CITATION_RESOLVERS))
    backends.register_transcriber("dummy-test", lambda cfg: sentinel_t)
    backends.register_refiner("dummy-test", lambda cfg: sentinel_r)
    backends.register_citation_resolver("dummy-test", lambda cfg: sentinel_c)
    assert (
        backends.create_transcriber("dummy-test", TranscribeBackendConfig(model="x")) is sentinel_t
    )
    assert backends.create_refiner("dummy-test", RefineBackendConfig(model="x")) is sentinel_r
    assert (
        backends.create_citation_resolver("dummy-test", RefineBackendConfig(model="x"))
        is sentinel_c
    )

    ep_t = SimpleNamespace(name="ep-t", load=lambda: lambda cfg: sentinel_t)
    ep_r = SimpleNamespace(name="ep-r", load=lambda: lambda cfg: sentinel_r)
    ep_c = SimpleNamespace(name="ep-c", load=lambda: lambda cfg: sentinel_c)
    monkeypatch.setattr(backends, "_ENTRYPOINTS_LOADED", False)
    monkeypatch.setattr(
        backends.metadata,
        "entry_points",
        lambda group: (
            [ep_t]
            if group == "vernier.transcribers"
            else ([ep_r] if group == "vernier.refiners" else [ep_c])
        ),
    )
    assert "ep-t" in backends.list_transcribers()
    assert "ep-r" in backends.list_refiners()
    assert "ep-c" in backends.list_citation_resolvers()


def test_stage2_and_citation_prompt_variants() -> None:
    manifest = VideoManifest(
        source_path="/tmp/v.mp4",
        title="Title",
        artist="Creator",
        description="Context blurb.",
        audio_language="eng",
        duration_seconds=60.0,
        chapters=[Chapter(index=1, title="Ch1", start_seconds=0.0, end_seconds=60.0)],
    )
    s1 = Stage1Result(
        chapter_index=1,
        model="m",
        detected_languages=["en"],
        full_text="Hello.",
        timestamped_lines=["[0:00] Hello."],
    )
    solo_roster = SpeakerRoster(
        is_multi_speaker=False,
        speakers=[SpeakerProfile(name="Solo", role="host", identifying_cues="only voice")],
    )
    duo_roster = SpeakerRoster(
        is_multi_speaker=True,
        speakers=[
            SpeakerProfile(name="A", role="host", identifying_cues="left"),
            SpeakerProfile(name="B", role="guest", identifying_cues="right"),
        ],
    )

    sys_auto, usr_solo = prompts.build_stage2_prompts(
        manifest,
        manifest.chapters[0],
        s1,
        visuals_mode="auto",
        output_language="en",
        speaker_roster=solo_roster,
        include_subtitles=False,
        skip_sponsors=False,
        extract_citations=True,
        extra_instructions="Prefer British spelling.",
    )
    assert "## Visual Notes" in sys_auto
    assert "including sponsor reads verbatim" in sys_auto
    assert "## Citations & Reference Extraction" in sys_auto
    assert "## Additional Instructions\nPrefer British spelling." in sys_auto
    assert "## Timed Subtitles" not in sys_auto
    assert "solo monologue (no speaker prefixes)" in usr_solo
    assert "Context blurb." in usr_solo

    sys_none, usr_duo = prompts.build_stage2_prompts(
        manifest,
        manifest.chapters[0],
        s1,
        visuals_mode="none",
        output_language="source",
        speaker_roster=duo_roster,
        include_subtitles=True,
        skip_sponsors=True,
        extract_citations=False,
    )
    assert "Audio-only mode" in sys_none
    assert "Omit paid third-party sponsor ad reads" in sys_none
    assert "emit no cues or placeholders during omitted sponsor segments" in sys_none
    assert "## Citations & Reference Extraction" not in sys_none
    assert "## Timed Subtitles" in sys_none
    assert "multi-speaker dialogue" in usr_duo

    cite_sys, cite_usr = prompts.build_citation_lookup_prompts(
        ReferenceCandidate(
            key="kahneman-2011",
            title="Thinking, Fast and Slow",
            creator="Daniel Kahneman",
            year="2011",
            kind="book",
            context="Mentioned in intro",
        ),
        video_title="Documentary",
    )
    assert "canonical URL" in cite_sys
    assert "Thinking, Fast and Slow" in cite_usr
    assert "2011" in cite_usr


def test_resolve_gcloud_project_and_retry_predicate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gemini.google.auth,
        "default",
        lambda **kw: (_ for _ in ()).throw(
            google_auth_exceptions.DefaultCredentialsError("missing")
        ),
    )
    with pytest.raises(AuthError, match="gcloud auth application-default login"):
        gemini.resolve_gcloud_project(None)

    refreshed = False

    class _ExpiredCreds:
        valid = False

        def refresh(self, req: Any) -> None:
            nonlocal refreshed
            refreshed = True

    monkeypatch.setattr(gemini.google.auth, "default", lambda **kw: (_ExpiredCreds(), "adc-proj"))
    assert gemini.resolve_gcloud_project(None) == "adc-proj"
    assert refreshed is True
    assert gemini.resolve_gcloud_project("flag-proj") == "flag-proj"

    monkeypatch.setattr(gemini.google.auth, "default", lambda **kw: (_ExpiredCreds(), None))
    with pytest.raises(ConfigError, match="No Google Cloud project configured"):
        gemini.resolve_gcloud_project(None)

    assert gemini.is_retryable_genai_error(TimeoutError("t")) is True
    assert gemini.is_retryable_genai_error(genai_errors.APIError(429, {}, None)) is True
    assert gemini.is_retryable_genai_error(genai_errors.APIError(503, {}, None)) is True
    assert gemini.is_retryable_genai_error(genai_errors.APIError(400, {}, None)) is False
    assert gemini.is_retryable_genai_error(ValueError("bad")) is False

    captured: dict[str, Any] = {}
    monkeypatch.setattr(gemini.genai, "Client", lambda **kw: captured.update(kw) or "client")
    assert gemini.build_genai_client("p", "us", timeout_seconds=45.0) == "client"
    assert captured["http_options"].timeout == 45_000


def test_gemini_transcribe_and_multimodal_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "audio.ogg"
    audio.write_bytes(b"ogg")
    proxy = tmp_path / "proxy.mp4"
    proxy.write_bytes(b"mp4")

    class _FakeS1Resp:
        def __init__(self) -> None:
            self.candidates = [
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                audio_transcription=SimpleNamespace(
                                    text="Hello world.",
                                    language_code="en",
                                    words=[
                                        SimpleNamespace(
                                            word="Hello", start_offset="0.0s", end_offset="0.4s"
                                        ),
                                        SimpleNamespace(
                                            word="world.", start_offset="0.4s", end_offset="0.9s"
                                        ),
                                    ],
                                ),
                                text=None,
                            )
                        ]
                    )
                )
            ]
            self.text = None
            self.usage_metadata = SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
                thoughts_token_count=0,
                cached_content_token_count=0,
                total_token_count=15,
            )

        def model_dump(self, **kw: Any) -> dict[str, Any]:
            return {"ok": True}

    calls = 0

    def _s1_generate(**kw: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise genai_errors.APIError(429, {"error": {"message": "rate limit"}}, None)
        return _FakeS1Resp()

    monkeypatch.setattr(
        gemini,
        "build_genai_client",
        lambda *a, **kw: SimpleNamespace(models=SimpleNamespace(generate_content=_s1_generate)),
    )
    monkeypatch.setattr(gemini, "resolve_gcloud_project", lambda p: p or "test-proj")
    monkeypatch.setattr("vernier.retry.time.sleep", lambda _: None)

    t_backend = gemini.GeminiTranscribeBackend(
        TranscribeBackendConfig(model="gemini-transcribe-1", project="test-proj", max_retries=2)
    )
    t_backend.preflight()
    s1_res, raw = t_backend.transcribe(
        TranscribeRequest(audio_path=audio, language_codes=["en-US"], custom_vocabulary=["Vernier"])
    )
    assert calls == 2
    assert raw == {"ok": True}
    assert s1_res.full_text == "Hello world."

    # Stage 1 fallback parsing (part.text, response.text, word-only) & error paths
    part_text_res = gemini.parse_stage1_response(
        SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(audio_transcription=None, text="Fallback part.")]
                    )
                )
            ],
            text=None,
            usage_metadata=None,
        ),
        chapter_index=0,
        model="gemini-transcribe-1",
        language_codes=[],
        elapsed_seconds=0.1,
    )
    assert part_text_res.timestamped_lines == ["[0:00] Fallback part."]

    resp_text_res = gemini.parse_stage1_response(
        SimpleNamespace(candidates=[], text="Top text.", usage_metadata=None),
        chapter_index=0,
        model="gemini-transcribe-1",
        language_codes=[],
        elapsed_seconds=0.1,
    )
    assert resp_text_res.full_text == "Top text."

    with pytest.raises(BackendError, match="empty transcript"):
        gemini.parse_stage1_response(
            SimpleNamespace(candidates=[], text="", usage_metadata=None),
            chapter_index=0,
            model="gemini-transcribe-1",
            language_codes=[],
            elapsed_seconds=0.1,
        )

    # Non-retryable Stage 1 API error wraps cleanly in BackendError
    monkeypatch.setattr(
        gemini,
        "build_genai_client",
        lambda *a, **kw: SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kw: (_ for _ in ()).throw(
                    genai_errors.APIError(400, {"error": {"message": "bad req"}}, None)
                )
            )
        ),
    )
    with pytest.raises(BackendError, match="Vertex AI transcription error"):
        gemini.GeminiTranscribeBackend(
            TranscribeBackendConfig(model="gemini-transcribe-1", project=None, max_retries=0)
        ).transcribe(TranscribeRequest(audio_path=audio))

    # Stage 2 prose-only and subtitle schemas
    manifest = VideoManifest(
        source_path=str(proxy),
        title="Test",
        duration_seconds=10.0,
        chapters=[Chapter(index=1, title="Ch1", start_seconds=0.0, end_seconds=10.0)],
    )
    prose_json = Stage2ProsePayload(
        prose_markdown="Hello world.",
        speakers_identified=[SpeakerProfile(name="Host", role="narrator", identifying_cues="solo")],
    ).model_dump_json()
    sub_json = Stage2Payload(
        prose_markdown="Hello world.",
        subtitle_cues=[
            SubtitleCue(start_mmss="0:00", end_mmss="0:01", speaker="Host", text="Hello world.")
        ],
    ).model_dump_json()

    seen_schemas: list[Any] = []

    def _s2_generate(**kw: Any) -> Any:
        schema = kw["config"].response_schema
        seen_schemas.append(schema)
        txt = sub_json if schema is Stage2Payload else prose_json
        return SimpleNamespace(text=txt, usage_metadata=None)

    monkeypatch.setattr(
        gemini,
        "build_genai_client",
        lambda *a, **kw: SimpleNamespace(models=SimpleNamespace(generate_content=_s2_generate)),
    )
    r_backend = gemini.GeminiMultimodalBackend(
        RefineBackendConfig(model="gemini-4-neon", project="test-proj")
    )
    r_backend.preflight()

    res_prose = r_backend.refine(
        RefineRequest(
            manifest=manifest,
            chapter=manifest.chapters[0],
            media_path=proxy,
            stage1=s1_res,
            visuals_mode="minimal",
            output_language="en",
            speaker_roster=None,
            fps=0.25,
            media_resolution="low",
            thinking_level="medium",
            include_subtitles=False,
        )
    )
    assert res_prose.has_subtitles is False
    assert res_prose.skip_sponsors is True
    assert seen_schemas[-1] is Stage2ProsePayload

    res_sub = r_backend.refine(
        RefineRequest(
            manifest=manifest,
            chapter=manifest.chapters[0],
            media_path=audio,
            stage1=s1_res,
            visuals_mode="none",
            output_language="source",
            speaker_roster=None,
            fps=None,
            media_resolution="low",
            thinking_level="medium",
            include_subtitles=True,
            skip_sponsors=False,
        )
    )
    assert res_sub.has_subtitles is True
    assert res_sub.skip_sponsors is False
    assert len(res_sub.payload.subtitle_cues) == 1
    assert seen_schemas[-1] is Stage2Payload

    # Stage 2 error paths: missing fps with video, empty response, APIError
    with pytest.raises(ConfigError, match="fps must be set"):
        r_backend.refine(
            RefineRequest(
                manifest=manifest,
                chapter=manifest.chapters[0],
                media_path=proxy,
                stage1=s1_res,
                visuals_mode="auto",
                output_language="en",
                speaker_roster=None,
                fps=None,
                media_resolution="high",
                thinking_level="medium",
                include_subtitles=False,
            )
        )

    monkeypatch.setattr(
        gemini,
        "build_genai_client",
        lambda *a, **kw: SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kw: SimpleNamespace(text="", usage_metadata=None)
            )
        ),
    )
    with pytest.raises(BackendError, match="returned empty response"):
        gemini.GeminiMultimodalBackend(
            RefineBackendConfig(model="gemini-4-neon", project=None)
        ).refine(
            RefineRequest(
                manifest=manifest,
                chapter=manifest.chapters[0],
                media_path=audio,
                stage1=s1_res,
                visuals_mode="none",
                output_language="en",
                speaker_roster=None,
                fps=None,
                media_resolution="low",
                thinking_level="medium",
                include_subtitles=False,
            )
        )

    monkeypatch.setattr(
        gemini,
        "build_genai_client",
        lambda *a, **kw: SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kw: (_ for _ in ()).throw(
                    genai_errors.APIError(400, {"error": {"message": "bad"}}, None)
                )
            )
        ),
    )
    with pytest.raises(BackendError, match="Vertex AI refinement error"):
        r_backend.refine(
            RefineRequest(
                manifest=manifest,
                chapter=manifest.chapters[0],
                media_path=audio,
                stage1=s1_res,
                visuals_mode="none",
                output_language="en",
                speaker_roster=None,
                fps=None,
                media_resolution="low",
                thinking_level="medium",
                include_subtitles=False,
            )
        )


def test_gemini_citation_resolver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gemini, "resolve_gcloud_project", lambda p: p or "test-proj")
    cand = ReferenceCandidate(
        key="paper-1",
        title="Attention Is All You Need",
        creator="Vaswani et al.",
        year="2017",
        kind="paper",
    )
    req = CitationResolveRequest(dedup_id="deadbeef", candidate=cand, video_title="AI History")

    # Verified via grounding chunk
    ok_payload = CitationLookupPayload(
        confidence="high",
        url="https://arxiv.org/abs/1706.03762",
        canonical_title="Attention Is All You Need",
        source_label="Vaswani et al., 2017",
    ).model_dump_json()
    ok_resp = SimpleNamespace(
        text=ok_payload,
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    grounding_chunks=[
                        SimpleNamespace(web=SimpleNamespace(uri="https://arxiv.org/abs/1706.03762"))
                    ]
                )
            )
        ],
    )
    monkeypatch.setattr(
        gemini,
        "build_genai_client",
        lambda *a, **kw: SimpleNamespace(
            models=SimpleNamespace(generate_content=lambda **kw: ok_resp)
        ),
    )
    resolver = gemini.GeminiCitationResolver(RefineBackendConfig(model="gemini-4-neon"))
    resolver.preflight()
    verified = resolver.resolve(req)
    assert verified.status == "verified"
    assert verified.url == "https://arxiv.org/abs/1706.03762"

    # Low confidence -> omitted
    low_payload = CitationLookupPayload(
        confidence="low", url=None, rationale="ambiguous"
    ).model_dump_json()
    monkeypatch.setattr(
        gemini,
        "build_genai_client",
        lambda *a, **kw: SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kw: SimpleNamespace(text=low_payload, candidates=[])
            )
        ),
    )
    assert resolver.resolve(req).status == "omitted"

    # Empty response -> omitted
    monkeypatch.setattr(
        gemini,
        "build_genai_client",
        lambda *a, **kw: SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kw: SimpleNamespace(text="", candidates=[])
            )
        ),
    )
    assert resolver.resolve(req).status == "omitted"

    # APIError wraps cleanly as BackendError
    monkeypatch.setattr(
        gemini,
        "build_genai_client",
        lambda *a, **kw: SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kw: (_ for _ in ()).throw(
                    genai_errors.APIError(400, {"error": {"message": "bad"}}, None)
                )
            )
        ),
    )
    with pytest.raises(BackendError, match="Vertex AI citation lookup error"):
        resolver.resolve(req)
