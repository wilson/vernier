# Vernier

Vernier is a two-stage multimodal video transcription, translation, and subtitle CLI.

Like a vernier caliper's secondary scale, it pairs a verbatim speech-to-text pass with a chapter-parallel multimodal refinement pass that inspects video frames and raw audio to resolve accents, domain jargon, proper nouns, speaker attribution, translation, and load-bearing visual aids.

## How It Works

1. **Probe (`ffprobe`)**: Reads embedded chapters (or synthesizes fixed chunks via `--chunk-seconds`), metadata, and any embedded source URL (such as `purl`/`comment` tags written by `yt-dlp`).
2. **Stage 1 — Verbatim Transcription**: Extracts a single mono Opus audio track and produces a whole-video verbatim transcript with word-level timestamps. Chapter boundaries are snapped to nearby sentence endings so speech is not split mid-sentence.
3. **Stage 2 — Multimodal Refinement**: Extracts per-chapter padded video proxies (or audio-only slices under `--visuals none`), runs the first selected chapter to lock the speaker roster across the video (unless `--speakers` is supplied), and refines remaining chapters concurrently.
   - **Translation**: When the primary spoken language differs from `--output-language` (default `en`), Stage 2 translates faithfully without summarizing and adds a translated title above the original title. When the spoken language matches `--output-language`, intentional foreign terms are preserved in italics. Pass `--output-language source` to keep the original language.
   - **Visual Notes**: Inserts concise `> Visual: ...` blockquotes only when an on-screen element carries information not spoken aloud (diagrams, covers, headlines, demonstrations, unnamed figures).
   - **Sponsor Filtering**: Enabled by default (`--skip-sponsors` / `--no-skip-sponsors`). Paid third-party sponsor ad reads are replaced in Markdown with a terse `> Sponsor segment omitted: <Sponsor>.` blockquote (and logged in `--review`), while `.ass` subtitles stay clean with no placeholder text during the ad.
   - **Verified Footnotes**: Enabled by default for Markdown (`--citations` / `--no-citations`, automatically disabled with `--no-transcript`). Stage 2 extracts cited videos, articles, papers, and books (including on-screen title/creator/year overlays), deduplicates them across chapters, resolves each via search grounding, validates against search-query URLs and dead links, and emits numbered GFM footnotes at the end of the transcript — omitting any match below high confidence.
   - **Custom Instructions**: Pass `--instructions "..."` (or set `instructions` in `settings.toml`) to append extra guidance to Stage 2.
   - **Source Links**: When the container embeds a source URL, the literal video title in Markdown is linked to it.
4. **Output Rendering**: Writes sibling files next to the input video using the same basename (`video.mp4` -> `video.md`, `video.ass`, and optionally `video.review.md` when `--review` is enabled).

## Requirements

- Python 3.14+ and [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` and `ffprobe` on `PATH`
- For the built-in `gemini` backends: a Google Cloud project with Vertex AI enabled and Application Default Credentials configured:

```sh
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID
gcloud auth application-default set-quota-project YOUR_PROJECT_ID
```

Note that Vertex AI hosts `gemini-transcribe-1` in multi-regions (`us`, `eu`) and `gemini-4-neon` in `global`; Vernier configures those locations independently (`--transcribe-location`, `--refine-location`).

## Installation

```sh
uv sync
uv run vernier --help
uv run vernier --help-all
```

## Usage

```sh
# Default Markdown transcript written next to the video (talk.md)
vernier path/to/talk.mp4

# Talking-head interview with minimal visual sampling
vernier interview.mp4 --visuals minimal

# Audio-only Stage 2 refinement (no video proxy extraction or visual tokens)
vernier podcast.mp4 --visuals none

# Emit both Markdown transcript and Advanced SubStation Alpha (.ass) subtitles
vernier lecture.mp4 --subtitles

# Emit only ASS subtitles plus an audit review log (lecture.ass, lecture.review.md)
vernier lecture.mp4 --subtitles --no-transcript --review

# Preserve original spoken language instead of translating to English
vernier vortrag.mp4 --output-language source

# Keep paid sponsor ad reads verbatim (sponsor skipping is on by default)
vernier talk.mp4 --no-skip-sponsors

# Disable footnote citation lookups, or append custom Stage 2 instructions
vernier documentary.mp4 --no-citations
vernier documentary.mp4 --instructions "Preserve archaic spelling in quoted documents."

# Inspect chapters without extracting media or calling backends
vernier talk.mp4 --dry-run

# Process specific chapters and write to a custom directory or filename
vernier talk.mp4 --chapters 1-3 -o ./out/
```

### Visual Presets (`--visuals`)

| Preset | Max Proxy Height | Sampled FPS | Proxy FPS | Media Resolution | Notes |
| --- | --- | --- | --- | --- | --- |
| `auto` (default) | 1080p | 0.5 | 1.0 | `high` | General videos with slides, covers, or diagrams |
| `minimal` | 720p | 0.25 | 0.5 | `low` | Interviews and talking-head discussions |
| `none` | — | — | — | — | Audio-only Stage 2 (no video frames sent) |
| `full` | Native (uncapped) | 0.5 | 1.0 | `high` | Dense high-resolution text or technical diagrams |

Individual parameters can be overridden via `--fps`, `--proxy-fps`, `--media-resolution`, and `--max-height` (`0` for uncapped native height).

### Subtitle Output (`.ass`)

When `--subtitles` is enabled (or `subtitles = true` in `settings.toml`), Stage 2 requests word-grounded subtitle cues and renders a V4+ Advanced SubStation Alpha file:

- **Color-coded speakers**: Speakers are distinguished by font color rather than inline name prefixes (`Speaker1`, `Speaker2`, ... assigned deterministically in roster order). Default palette: yellow (`#FFFF55`), green (`#66FF66`), cyan (`#55FFFF`), pink (`#FF88CC`), orange (`#FFAA55`), lavender (`#CC99FF`).
- **Typography**: Defaults to `Helvetica` on a `1920x1080` script canvas (`PlayResX`/`PlayResY`), bottom-centered for dialogue.
- **Visual notes**: Load-bearing visual aids are placed in a top-centered italic `VisualNote` style (`Alignment=8`) with automatic overlap trimming so they do not collide with bottom dialogue.

## Configuration & Cache (XDG)

Vernier reads an optional TOML configuration file at `$XDG_CONFIG_HOME/vernier/settings.toml` (default `~/.config/vernier/settings.toml`; override with `--config`). Unknown keys and malformed values are rejected during validation.

Precedence from highest to lowest:

1. CLI flags
2. Environment variables (`GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_TRANSCRIBE_LOCATION`, `GOOGLE_CLOUD_LOCATION`)
3. `settings.toml`
4. Built-in defaults

Example `settings.toml`:

```toml
project = "my-gcp-project"
transcribe_backend = "gemini"
refine_backend = "gemini"
transcribe_model = "gemini-transcribe-1"
refine_model = "gemini-4-neon"
transcribe_location = "us"
refine_location = "global"

visuals = "auto"
output_language = "en"
transcript = true
subtitles = false
thinking_level = "medium"
workers = 4
review = false
skip_sponsors = true
citations = true
instructions = ""
timeout_seconds = 600.0
max_retries = 4

[ass]
font = "Helvetica"
font_size = 54
visual_note_font_size = 40
speaker_colors = ["#FFFF55", "#66FF66", "#55FFFF", "#FF88CC", "#FFAA55", "#CC99FF"]
visual_note_color = "#E8E8E8"
```

Intermediate audio, video proxies, manifests, speaker rosters, and per-chapter stage outputs are cached under `$XDG_CACHE_HOME/vernier/<stem>-<hash>` (default `~/.cache/vernier/...`; override with `--cache-dir`). Re-running resumes cached stages automatically. Enabling `--subtitles` after an earlier transcript-only run reuses the cached Stage 1 transcript and re-runs only Stage 2 to populate timed subtitle cues.

## Backend Plugin Architecture

The pipeline in `vernier.pipeline` depends only on `Protocol` interfaces defined in `vernier.backends.base`:

- `TranscriberBackend`: `preflight()` and `transcribe(TranscribeRequest) -> tuple[Stage1Result, dict[str, Any]]`
- `RefinerBackend`: `preflight()` and `refine(RefineRequest) -> Stage2Result`
- `CitationResolverBackend`: `preflight()` and `resolve(CitationResolveRequest) -> ResolvedCitation`

The built-in Vertex AI Gemini adapters (`GeminiTranscribeBackend`, `GeminiMultimodalBackend`, `GeminiCitationResolver` in `vernier.backends.gemini`) are registered under the name `gemini`. Additional backends can be registered programmatically via `vernier.backends.register_transcriber`, `register_refiner`, or `register_citation_resolver`, or discovered automatically via Python package entry points:

```toml
[project.entry-points."vernier.transcribers"]
my_backend = "my_pkg.adapter:MyTranscriber"

[project.entry-points."vernier.refiners"]
my_backend = "my_pkg.adapter:MyRefiner"

[project.entry-points."vernier.citation_resolvers"]
my_backend = "my_pkg.adapter:MyCitationResolver"
```

Select registered plugins with `--transcribe-backend` and `--refine-backend` (or in `settings.toml`).

## Package Layout

- `src/vernier/cli.py` — CLI parser and entrypoint
- `src/vernier/config.py` — XDG paths and strict `settings.toml` validation
- `src/vernier/models.py` — Pydantic domain models and Stage 2 response schemas
- `src/vernier/media.py` — `ffprobe`/`ffmpeg` structured command builders, probing, chapter snapping, audio/proxy extraction
- `src/vernier/citations.py` — Reference deduplication, strict URL validation sink, redirect unwrapping, reachability verification
- `src/vernier/prompts.py` — Backend-agnostic Markdown-structured Stage 2 and citation lookup prompt builders
- `src/vernier/retry.py` — Capped exponential backoff with jitter
- `src/vernier/pipeline.py` — Two-stage orchestrator, caching, and output path resolution
- `src/vernier/backends/` — Plugin protocols, registry, and Gemini Vertex AI adapters
- `src/vernier/render/` — Markdown transcript, review audit log, and ASS V4+ subtitle renderers

## Development

```sh
uv run ruff check src tests
uv run ruff format --check src tests
uv run ty check src tests
uv run pytest
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
