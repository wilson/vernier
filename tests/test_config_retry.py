"""Tests for XDG paths, settings.toml loading, and exponential backoff."""

from __future__ import annotations

from pathlib import Path

import pytest

from vernier import config as cfg
from vernier.errors import ConfigError
from vernier.retry import call_with_backoff


def test_xdg_dirs_and_cache_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert cfg.xdg_config_home() == tmp_path / "cfg" / "vernier"
    assert cfg.default_config_path() == tmp_path / "cfg" / "vernier" / "settings.toml"
    assert cfg.xdg_cache_home() == tmp_path / "cache" / "vernier"

    vid = tmp_path / "My Video [123].mp4"
    vid.write_bytes(b"payload")
    cache_a = cfg.video_cache_dir(vid)
    assert cache_a.parent == tmp_path / "cache" / "vernier"
    assert cache_a.name.startswith("My_Video_123-")
    assert cfg.video_cache_dir(vid) == cache_a

    vid.write_bytes(b"different-size-payload")
    assert cfg.video_cache_dir(vid) != cache_a


def test_load_settings_toml_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_CLOUD_TRANSCRIBE_LOCATION",
    ):
        monkeypatch.delenv(var, raising=False)

    # Missing default config returns built-in defaults
    missing = tmp_path / "settings.toml"
    defaults = cfg.load_settings(missing, explicit=False)
    assert defaults.visuals == "auto"
    assert defaults.transcript is True
    assert defaults.subtitles is False
    assert defaults.review is False
    assert defaults.skip_sponsors is True
    assert defaults.citations is True
    assert defaults.instructions == ""
    assert defaults.ass.font == "Helvetica"

    with pytest.raises(ConfigError, match="Config file not found"):
        cfg.load_settings(missing, explicit=True)

    toml_path = tmp_path / "settings.toml"
    toml_path.write_text(
        'project = "toml-proj"\n'
        'visuals = "minimal"\n'
        "transcript = true\n"
        "subtitles = true\n"
        "review = true\n"
        "skip_sponsors = false\n"
        "citations = false\n"
        'instructions = "Keep acronyms uppercase."\n'
        "[ass]\n"
        'font = "Helvetica"\n'
        'speaker_colors = ["#FFFF55", "#66FF66"]\n',
        encoding="utf-8",
    )
    loaded = cfg.load_settings(toml_path, explicit=True)
    assert loaded.project == "toml-proj"
    assert loaded.visuals == "minimal"
    assert loaded.transcript is True
    assert loaded.subtitles is True
    assert loaded.review is True
    assert loaded.skip_sponsors is False
    assert loaded.citations is False
    assert loaded.instructions == "Keep acronyms uppercase."

    # Environment overrides TOML
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "env-proj")
    monkeypatch.setenv("GOOGLE_CLOUD_TRANSCRIBE_LOCATION", "eu")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    overridden = cfg.load_settings(toml_path, explicit=True)
    assert overridden.project == "env-proj"
    assert overridden.transcribe_location == "eu"
    assert overridden.refine_location == "us-central1"


def test_load_settings_rejects_bad_toml_and_unknown_keys(tmp_path: Path) -> None:
    bad_syntax = tmp_path / "bad.toml"
    bad_syntax.write_text("visuals = [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="Failed to read config"):
        cfg.load_settings(bad_syntax, explicit=True)

    bad_key = tmp_path / "unknown.toml"
    bad_key.write_text("not_a_real_option = 42\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid configuration"):
        cfg.load_settings(bad_key, explicit=True)

    bad_color = tmp_path / "bad_color.toml"
    bad_color.write_text('[ass]\nspeaker_colors = ["yellow"]\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid configuration"):
        cfg.load_settings(bad_color, explicit=True)

    no_outputs = tmp_path / "no_outputs.toml"
    no_outputs.write_text("transcript = false\nsubtitles = false\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid configuration"):
        cfg.load_settings(no_outputs, explicit=True)


def test_call_with_backoff_retries_and_caps() -> None:
    sleeps: list[float] = []
    attempts = 0

    def _flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TimeoutError("transient")
        return "ok"

    result = call_with_backoff(
        _flaky,
        is_retryable=lambda e: isinstance(e, TimeoutError),
        max_retries=4,
        base_delay_seconds=1.0,
        max_delay_seconds=5.0,
        sleep_fn=sleeps.append,
    )
    assert result == "ok"
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 1.25
    assert 2.0 <= sleeps[1] <= 2.5

    # Non-retryable exception fails immediately without sleeping
    sleeps.clear()
    with pytest.raises(ValueError, match="fatal"):
        call_with_backoff(
            lambda: (_ for _ in ()).throw(ValueError("fatal")),
            is_retryable=lambda e: isinstance(e, TimeoutError),
            max_retries=3,
            sleep_fn=sleeps.append,
        )
    assert sleeps == []
