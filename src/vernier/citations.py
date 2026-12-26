"""Citation deduplication, strict URL validation, and redirect/reachability verification."""

from __future__ import annotations

import hashlib
import re
import urllib.error
import urllib.request
from collections.abc import Collection
from typing import Any
from urllib.parse import parse_qs, urljoin, urlsplit

from vernier.models import (
    ConfidenceLevel,
    ReferenceCandidate,
    Stage2Result,
)
from vernier.retry import call_with_backoff

_NORM_RE = re.compile(r"[^a-z0-9]+")
_USER_AGENT = "vernier/0.1 (+https://github.com/vernier)"

_BLOCKED_SEARCH_HOSTS = frozenset(
    {
        "bing.com",
        "duckduckgo.com",
        "ecosia.org",
        "kagi.com",
        "perplexity.ai",
        "search.brave.com",
        "search.yahoo.com",
        "startpage.com",
    }
)

_SEARCH_QUERY_KEYS = frozenset({"q", "query", "search", "search_query", "k", "text"})
_SEARCH_PATH_SEGMENTS = frozenset({"search", "results", "scholar", "find"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Capture 3xx responses directly without auto-following."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


def _norm_token(value: str) -> str:
    return _NORM_RE.sub(" ", value.casefold()).strip()


def reference_dedup_id(candidate: ReferenceCandidate) -> str:
    """Compute a deterministic deduplication ID from normalized title, creator, and year."""
    fingerprint = "|".join(
        (
            _norm_token(candidate.title),
            _norm_token(candidate.creator),
            _norm_token(candidate.year),
        )
    )
    return hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:16]


def collect_chapter_references(
    stage2_by_ch: dict[int, Stage2Result],
) -> tuple[dict[str, ReferenceCandidate], dict[tuple[int, str], str]]:
    """Deduplicate Stage 2 references across chapters and map `(ch_idx, slug)` to `dedup_id`."""
    unique: dict[str, ReferenceCandidate] = {}
    key_map: dict[tuple[int, str], str] = {}

    for ch_idx in sorted(stage2_by_ch.keys()):
        for ref in stage2_by_ch[ch_idx].payload.references:
            slug = ref.key.strip().lower()
            if not slug or not ref.title.strip():
                continue
            dedup_id = reference_dedup_id(ref)
            key_map[(ch_idx, slug)] = dedup_id
            existing = unique.get(dedup_id)
            if existing is None:
                unique[dedup_id] = ref
            else:
                unique[dedup_id] = existing.model_copy(
                    update={
                        "creator": existing.creator or ref.creator,
                        "year": existing.year or ref.year,
                        "context": existing.context or ref.context,
                    }
                )

    return unique, key_map


def is_redirect_host(url: str, redirect_hosts: Collection[str]) -> bool:
    """Return True if `url`'s hostname matches any entry in `redirect_hosts`."""
    if not redirect_hosts:
        return False
    host = (urlsplit(url.strip()).hostname or "").casefold()
    return host in {h.casefold() for h in redirect_hosts}


def validate_citation_url(
    raw_url: str | None,
    *,
    blocked_hosts: Collection[str] = (),
) -> str | None:
    """Strict URL validation sink: accept only direct HTTP(S) non-search canonical URLs."""
    if not raw_url:
        return None
    url = raw_url.strip()
    if not url or any(ch.isspace() or ord(ch) < 32 or ch in "<>()[]" for ch in url):
        return None

    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").casefold()
    if not host or "." not in host:
        return None

    bare_host = host.removeprefix("www.")
    extra_blocked = {h.casefold() for h in blocked_hosts}
    if (
        bare_host in _BLOCKED_SEARCH_HOSTS
        or host in _BLOCKED_SEARCH_HOSTS
        or bare_host in extra_blocked
        or host in extra_blocked
    ):
        return None

    path = parsed.path.casefold()
    path_parts = [p for p in path.split("/") if p]
    query_keys = {k.casefold() for k in parse_qs(parsed.query, keep_blank_values=True)}

    # Reject Google / Yandex / Baidu search & redirect endpoints
    if (
        bare_host.startswith("google.")
        or bare_host.endswith(".google.com")
        or bare_host.startswith("yandex.")
        or bare_host == "baidu.com"
    ) and (
        not path_parts
        or path_parts[0] in ("search", "url", "imgres", "scholar")
        or bool(query_keys & _SEARCH_QUERY_KEYS)
    ):
        return None

    # Reject YouTube search result pages while preserving watch/shorts/playlist/channel URLs
    if bare_host in ("youtube.com", "m.youtube.com") and (
        (path_parts and path_parts[0] == "results") or "search_query" in query_keys
    ):
        return None

    # Reject generic search endpoints on any site (e.g., /search?q=..., /w/index.php?search=...)
    if path_parts and path_parts[-1] in _SEARCH_PATH_SEGMENTS and (query_keys & _SEARCH_QUERY_KEYS):
        return None
    if bare_host.endswith("wikipedia.org") and "search" in query_keys:
        return None
    if bare_host.startswith("amazon.") and path_parts == ["s"] and "k" in query_keys:
        return None

    return url


def normalize_url_key(url: str) -> str:
    """Normalize a validated URL for grounding corroboration comparisons."""
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").casefold().removeprefix("www.").removeprefix("m.")
    path = parsed.path.rstrip("/")
    qs = parse_qs(parsed.query)
    if host == "youtu.be" and path:
        return f"youtube.com/watch?v={path.lstrip('/').split('/')[0]}"
    if host == "youtube.com" and path == "/watch" and "v" in qs:
        return f"youtube.com/watch?v={qs['v'][0]}"
    return f"{host}{path}"


def _is_retryable_http_error(exc: Exception) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 429, 500, 502, 503, 504)
    return isinstance(exc, (TimeoutError, ConnectionError, OSError, urllib.error.URLError))


def unwrap_redirect_url(
    url: str,
    *,
    redirect_hosts: Collection[str],
    timeout_seconds: float = 10.0,
    max_hops: int = 5,
) -> str | None:
    """Follow redirect `Location` headers off intermediate proxy hosts to the canonical URL."""
    current = url.strip()
    opener = urllib.request.build_opener(_NoRedirectHandler())

    for _ in range(max_hops):
        if not is_redirect_host(current, redirect_hosts):
            return current

        def _fetch(target: str = current) -> str | None:
            req = urllib.request.Request(
                target,
                method="GET",
                headers={"User-Agent": _USER_AGENT},
            )
            try:
                with opener.open(req, timeout=timeout_seconds) as resp:
                    location = resp.headers.get("Location")
                    return urljoin(target, location) if location else None
            except urllib.error.HTTPError as err:
                if err.code in (301, 302, 303, 307, 308):
                    location = err.headers.get("Location") if err.headers else None
                    return urljoin(target, location) if location else None
                raise

        try:
            next_url = call_with_backoff(
                _fetch,
                is_retryable=_is_retryable_http_error,
                max_retries=2,
                base_delay_seconds=0.5,
                max_delay_seconds=4.0,
            )
        except Exception:
            return None

        if not next_url:
            return None
        current = next_url

    return None if is_redirect_host(current, redirect_hosts) else current


def verify_url_reachable(
    url: str,
    *,
    blocked_hosts: Collection[str] = (),
    timeout_seconds: float = 10.0,
) -> str | None:
    """Verify a direct URL returns HTTP 2xx/3xx and validate the final post-redirect URL."""
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, method=method, headers={"User-Agent": _USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                status = getattr(resp, "status", 200)
                final_url = resp.geturl()
                if 200 <= status < 400:
                    return validate_citation_url(final_url, blocked_hosts=blocked_hosts)
                return None
        except urllib.error.HTTPError as err:
            if err.code == 405 and method == "HEAD":
                continue
            return None
        except Exception:
            return None
    return None


def verify_citation_url(
    raw_url: str | None,
    *,
    confidence: ConfidenceLevel,
    grounded_urls: list[str],
    redirect_hosts: Collection[str] = (),
    timeout_seconds: float = 10.0,
) -> tuple[str | None, str]:
    """Validate and verify a candidate citation URL against grounding results or HTTP reachability."""
    if confidence != "high":
        return None, f"omitted: confidence={confidence}"
    if not raw_url:
        return None, "omitted: no URL returned"

    resolved_candidate = (
        unwrap_redirect_url(raw_url, redirect_hosts=redirect_hosts, timeout_seconds=timeout_seconds)
        if is_redirect_host(raw_url, redirect_hosts)
        else raw_url
    )
    validated = validate_citation_url(resolved_candidate, blocked_hosts=redirect_hosts)
    if validated is None:
        return None, f"omitted: rejected invalid or search-query URL ({raw_url})"

    grounded_keys: set[str] = set()
    for g_url in grounded_urls:
        unwrapped = (
            unwrap_redirect_url(
                g_url, redirect_hosts=redirect_hosts, timeout_seconds=timeout_seconds
            )
            if is_redirect_host(g_url, redirect_hosts)
            else g_url
        )
        g_valid = validate_citation_url(unwrapped, blocked_hosts=redirect_hosts)
        if g_valid is not None:
            grounded_keys.add(normalize_url_key(g_valid))

    if normalize_url_key(validated) in grounded_keys:
        return validated, "verified via search grounding"

    reachable = verify_url_reachable(
        validated, blocked_hosts=redirect_hosts, timeout_seconds=timeout_seconds
    )
    if reachable is not None:
        return reachable, "verified via HTTP reachability"

    return None, f"omitted: URL could not be verified ({validated})"
