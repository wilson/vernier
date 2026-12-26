"""Backend adapter registry and entry-point plugin discovery."""

from __future__ import annotations

from collections.abc import Callable
from importlib import metadata

from vernier.backends.base import (
    CitationResolverBackend,
    RefineBackendConfig,
    RefinerBackend,
    TranscribeBackendConfig,
    TranscriberBackend,
)
from vernier.backends.gemini import (
    GeminiCitationResolver,
    GeminiMultimodalBackend,
    GeminiTranscribeBackend,
)
from vernier.errors import ConfigError

TranscriberFactory = Callable[[TranscribeBackendConfig], TranscriberBackend]
RefinerFactory = Callable[[RefineBackendConfig], RefinerBackend]
CitationResolverFactory = Callable[[RefineBackendConfig], CitationResolverBackend]

_TRANSCRIBERS: dict[str, TranscriberFactory] = {
    "gemini": GeminiTranscribeBackend,
}

_REFINERS: dict[str, RefinerFactory] = {
    "gemini": GeminiMultimodalBackend,
}

_CITATION_RESOLVERS: dict[str, CitationResolverFactory] = {
    "gemini": GeminiCitationResolver,
}

_ENTRYPOINTS_LOADED = False


def _load_entrypoint_plugins() -> None:
    global _ENTRYPOINTS_LOADED
    if _ENTRYPOINTS_LOADED:
        return
    for ep in metadata.entry_points(group="vernier.transcribers"):
        _TRANSCRIBERS.setdefault(ep.name, ep.load())
    for ep in metadata.entry_points(group="vernier.refiners"):
        _REFINERS.setdefault(ep.name, ep.load())
    for ep in metadata.entry_points(group="vernier.citation_resolvers"):
        _CITATION_RESOLVERS.setdefault(ep.name, ep.load())
    _ENTRYPOINTS_LOADED = True


def register_transcriber(name: str, factory: TranscriberFactory) -> None:
    """Register a Stage 1 transcriber backend factory under `name`."""
    _TRANSCRIBERS[name] = factory


def register_refiner(name: str, factory: RefinerFactory) -> None:
    """Register a Stage 2 refiner backend factory under `name`."""
    _REFINERS[name] = factory


def register_citation_resolver(name: str, factory: CitationResolverFactory) -> None:
    """Register a citation resolver backend factory under `name`."""
    _CITATION_RESOLVERS[name] = factory


def list_transcribers() -> list[str]:
    """Return sorted names of available Stage 1 transcriber backends."""
    _load_entrypoint_plugins()
    return sorted(_TRANSCRIBERS)


def list_refiners() -> list[str]:
    """Return sorted names of available Stage 2 refiner backends."""
    _load_entrypoint_plugins()
    return sorted(_REFINERS)


def list_citation_resolvers() -> list[str]:
    """Return sorted names of available citation resolver backends."""
    _load_entrypoint_plugins()
    return sorted(_CITATION_RESOLVERS)


def create_transcriber(name: str, config: TranscribeBackendConfig) -> TranscriberBackend:
    """Instantiate a Stage 1 transcriber backend by registered plugin name."""
    _load_entrypoint_plugins()
    factory = _TRANSCRIBERS.get(name)
    if factory is None:
        avail = ", ".join(sorted(_TRANSCRIBERS))
        raise ConfigError(f"Unknown transcribe backend {name!r}; available: {avail}")
    return factory(config)


def create_refiner(name: str, config: RefineBackendConfig) -> RefinerBackend:
    """Instantiate a Stage 2 refiner backend by registered plugin name."""
    _load_entrypoint_plugins()
    factory = _REFINERS.get(name)
    if factory is None:
        avail = ", ".join(sorted(_REFINERS))
        raise ConfigError(f"Unknown refine backend {name!r}; available: {avail}")
    return factory(config)


def create_citation_resolver(name: str, config: RefineBackendConfig) -> CitationResolverBackend:
    """Instantiate a citation resolver backend by registered plugin name."""
    _load_entrypoint_plugins()
    factory = _CITATION_RESOLVERS.get(name)
    if factory is None:
        avail = ", ".join(sorted(_CITATION_RESOLVERS))
        raise ConfigError(f"Unknown citation resolver backend {name!r}; available: {avail}")
    return factory(config)
