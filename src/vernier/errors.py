"""Domain exception hierarchy for Vernier."""

from __future__ import annotations


class VernierError(RuntimeError):
    """User-facing operational error reported cleanly without a traceback."""

    def __init__(self, message: str, *, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class ConfigError(VernierError):
    """Invalid configuration file or CLI argument."""

    def __init__(self, message: str) -> None:
        super().__init__(message, exit_code=2)


class MediaError(VernierError):
    """Missing media binaries or ffprobe/ffmpeg extraction failure."""


class AuthError(VernierError):
    """Missing, invalid, or expired backend credentials."""


class BackendError(VernierError):
    """Upstream model API failure or invalid model output."""
