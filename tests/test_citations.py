"""Tests for citation deduplication, strict URL validation, and verification."""

from __future__ import annotations

import urllib.error
from email.message import Message
from typing import Any

import pytest

from vernier import citations
from vernier.models import (
    ReferenceCandidate,
    Stage2Payload,
    Stage2Result,
)


def test_deduplication_and_chapter_collection() -> None:
    ref1 = ReferenceCandidate(
        key="curtis-2002",
        title="The Century of the Self",
        creator="Adam Curtis",
        year="",
        kind="video",
    )
    ref2 = ReferenceCandidate(
        key="century-clip",
        title="the century of the self!",
        creator="Adam Curtis",
        year="2002",
        kind="video",
        context="On-screen overlay",
    )
    ref3 = ReferenceCandidate(
        key="other",
        title="The Century of the Self",
        creator="Adam Curtis",
        year="2002",
    )
    assert citations.reference_dedup_id(ref2) == citations.reference_dedup_id(ref3)
    assert citations.reference_dedup_id(ref1) != citations.reference_dedup_id(ref2)

    s2_1 = Stage2Result(
        chapter_index=1,
        model="m",
        payload=Stage2Payload(prose_markdown="p1", references=[ref3]),
    )
    s2_2 = Stage2Result(
        chapter_index=2,
        model="m",
        payload=Stage2Payload(prose_markdown="p2", references=[ref2]),
    )
    unique, key_map = citations.collect_chapter_references({1: s2_1, 2: s2_2})
    assert len(unique) == 1
    did = key_map[(1, "other")]
    assert key_map[(2, "century-clip")] == did
    assert unique[did].context == "On-screen overlay"


def test_validate_citation_url_and_normalization() -> None:
    # Accepted canonical URLs
    assert (
        citations.validate_citation_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    )
    assert citations.validate_citation_url("https://doi.org/10.1038/s41586-020-2649-2") is not None
    assert citations.validate_citation_url("https://arxiv.org/abs/1706.03762") is not None
    assert (
        citations.validate_citation_url("https://en.wikipedia.org/wiki/Gnosticism")
        == "https://en.wikipedia.org/wiki/Gnosticism"
    )

    # Rejected search-query and malformed URLs
    rejected = [
        None,
        "",
        "ftp://example.com/file",
        "https://localhost/doc",
        "https://example.com/has space",
        "https://www.google.com/search?q=kahneman+2011",
        "https://scholar.google.com/scholar?q=attention+is+all+you+need",
        "https://www.youtube.com/results?search_query=century+of+the+self",
        "https://duckduckgo.com/?q=test",
        "https://kagi.com/search?q=test",
        "https://www.bing.com/search?q=test",
        "https://arxiv.org/search/?query=transformers",
        "https://en.wikipedia.org/w/index.php?search=Gnosticism",
        "https://www.amazon.com/s?k=thinking+fast+and+slow",
    ]
    for bad in rejected:
        assert citations.validate_citation_url(bad) is None, f"expected rejection for {bad!r}"

    assert (
        citations.validate_citation_url(
            "https://proxy.example.test/r/123",
            blocked_hosts=("proxy.example.test",),
        )
        is None
    )

    assert citations.normalize_url_key("https://youtu.be/abc123?t=5") == (
        "youtube.com/watch?v=abc123"
    )
    assert citations.normalize_url_key("https://m.youtube.com/watch?v=abc123&pp=1") == (
        "youtube.com/watch?v=abc123"
    )


def test_redirect_unwrapping_reachability_and_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redir_hosts = frozenset({"proxy.example.test"})
    redir = "https://proxy.example.test/grounding-redirect/TOKEN"
    dest = "https://www.youtube.com/watch?v=abc123"

    class _FakeOpener:
        def open(self, req: Any, timeout: float = 10.0) -> Any:
            hdrs = Message()
            hdrs["Location"] = dest
            raise urllib.error.HTTPError(req.full_url, 302, "Found", hdrs, None)

    monkeypatch.setattr(citations.urllib.request, "build_opener", lambda *a: _FakeOpener())
    assert citations.unwrap_redirect_url(redir, redirect_hosts=redir_hosts) == dest

    # Verification via grounding match does not need origin HTTP reachability
    verified, note = citations.verify_citation_url(
        redir,
        confidence="high",
        grounded_urls=[redir],
        redirect_hosts=redir_hosts,
    )
    assert verified == dest
    assert "grounding" in note

    # Low/medium confidence and search URLs are omitted immediately
    assert citations.verify_citation_url(dest, confidence="medium", grounded_urls=[dest])[0] is None
    assert citations.verify_citation_url(None, confidence="high", grounded_urls=[])[0] is None
    assert (
        citations.verify_citation_url(
            "https://www.google.com/search?q=foo", confidence="high", grounded_urls=[]
        )[0]
        is None
    )

    # Fallback HTTP reachability: HEAD 405 -> GET 200 succeeds; 404 rejects
    methods_seen: list[str] = []

    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def geturl(self) -> str:
            return "https://arxiv.org/abs/1706.03762"

    def _fake_urlopen(req: Any, timeout: float = 10.0) -> Any:
        methods_seen.append(req.get_method())
        if req.get_method() == "HEAD":
            raise urllib.error.HTTPError(req.full_url, 405, "Method Not Allowed", Message(), None)
        return _FakeResp()

    monkeypatch.setattr(citations.urllib.request, "urlopen", _fake_urlopen)
    url_ok, note_ok = citations.verify_citation_url(
        "https://arxiv.org/abs/1706.03762",
        confidence="high",
        grounded_urls=[],
    )
    assert url_ok == "https://arxiv.org/abs/1706.03762"
    assert methods_seen == ["HEAD", "GET"]
    assert "reachability" in note_ok

    def _fake_404(req: Any, timeout: float = 10.0) -> Any:
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", Message(), None)

    monkeypatch.setattr(citations.urllib.request, "urlopen", _fake_404)
    assert (
        citations.verify_citation_url(
            "https://example.com/missing-paper",
            confidence="high",
            grounded_urls=[],
        )[0]
        is None
    )
    assert citations._is_retryable_http_error(TimeoutError("t")) is True
    assert (
        citations._is_retryable_http_error(
            urllib.error.HTTPError("https://x.test", 503, "err", Message(), None)
        )
        is True
    )
    assert (
        citations._is_retryable_http_error(
            urllib.error.HTTPError("https://x.test", 404, "not found", Message(), None)
        )
        is False
    )
    assert citations._is_retryable_http_error(ValueError("bad")) is False
