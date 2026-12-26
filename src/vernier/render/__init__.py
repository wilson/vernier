"""Output renderers for Markdown transcripts, review reports, and ASS subtitles."""

from __future__ import annotations

from vernier.models import Stage2Result, VideoManifest


def pick_translated_video_title(
    manifest: VideoManifest,
    stage2_by_ch: dict[int, Stage2Result],
) -> str | None:
    """Return the translated video title from the earliest chapter providing one."""
    for idx in sorted(stage2_by_ch.keys()):
        candidate = (stage2_by_ch[idx].payload.translated_video_title or "").strip()
        if candidate and candidate.casefold() != manifest.title.strip().casefold():
            return candidate
    return None
