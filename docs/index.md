# `clerk` Documentation

Welcome to the technical documentation for **`clerk` (`v3.0.0`)**, a privacy-focused Python CLI application that automates audio extraction, speech-to-text (STT) transcription, structured Portuguese LLM summarization, and optional interactive `.srt`-grounded Ata refinement from local media files or YouTube URLs.

---

## 🚀 High-Level Architecture Overview

The `clerk` workflow runs an option-aware **Step 0 Preflight Healthcheck**, followed by **3 core pipeline stages** (**Audio Extraction / YouTube Fast-Path**, **Batched Transcription**, and **Map-Reduce Summarization**), with optional **`--consolidate`** temporary file cleanup and an optional **`--experimental` Interactive Textual TUI**:

```mermaid
flowchart TD
    A["Input (Local Media, YouTube URL, .srt, or .md)"] --> H0["Step 0: Preflight Healthcheck (healthcheck.py)"]
    H0 -->|"YouTube Subtitles Found"| YT["YouTube Subtitle Fast-Path (skips Whisper)"]
    H0 -->|"Local Media or Audio Fallback"| B["Stage 1: Audio Normalization (audio.py)"]
    B -->|"16kHz Mono WAV"| C["Stage 2: faster-whisper Transcription (+ hotwords)"]
    C -->|"Timestamped .srt"| D["Stage 3: Map-Reduce Summarization (+ <<<MEETING_CONTEXT>>>)"]
    YT -->|".srt Fast-Path"| D
    D --> E["Outputs (_ata.md / _resume.md, _metadata.json, .srt) + optional --consolidate"]
    E -.->|"--experimental -i or --experimental <file>.md"| F["Optional Textual TUI (Fix Terms / Context / Refine Section / Re-generate / SRT Search)"]
    C -.->|"rg / grep SRT Excerpts"| F
```

0. **Step 0 · Preflight Healthcheck**: Verifies only the dependencies required by your resolved options (`yt-dlp`, `ffmpeg`, writable output dir, CUDA GPU, Ollama reachability/model readiness, and SRT search engine; bypass with `--skip-healthcheck`).
1. **Stage 1 · Audio Extraction & YouTube Fast-Path**: Uses `yt-dlp` to fetch existing YouTube subtitles (`.srt`) directly when available (unless `--force` or `--transcribe-only` is set), falling back to downloading audio or extracting local media into 16kHz mono PCM `.wav` via `ffmpeg`.
2. **Stage 2 · Batched Transcription**: Transcribes normalized audio with `faster-whisper` (`BatchedInferencePipeline`), forwarding `--glossary` / `--context-file` / sidecar terms as `hotwords`, displaying a Rich progress bar, and explicitly unloading CTranslate2 VRAM when done.
3. **Stage 3 · Map-Reduce Summarization**: Feeds the cleaned transcript and optional `<<<MEETING_CONTEXT>>>` to a local Ollama LLM (`backends/ollama.py`) via Map-Reduce chunking + Stage 3 phonetic entity reconciliation to generate structured Portuguese meeting minutes (`<stem>_ata.md`) or video summaries (`<stem>_resume.md`).
4. **Optional Cleanup (`--consolidate`) & Interactive TUI (`--experimental`)**: `--consolidate` removes temporary/backup artifacts (`_normalized.wav`, `.srt.orig`, `_context.json`), while `--experimental -i` (or passing a `.md` target with `--experimental`) opens the full-screen Textual TUI.

---

## 📦 Core Modules Map

| Module | Location | Purpose & Primary Responsibilities |
|---|---|---|
| **CLI & Configuration** | [`src/clerk/cli.py`](modules/cli.md) & [`src/clerk/config.py`](modules/cli.md) | Typer CLI entrypoint, hardware/speed presets (`cpu`, `fast`, `gpu`, `cuda`, `accurate`), option validation, `--experimental`, `--context`/`--context-file`/`--glossary`, `--skip-healthcheck`, `--consolidate`, and error recovery loop. |
| **Preflight Healthcheck** | [`src/clerk/healthcheck.py`](modules/healthcheck.md) | Step 0 option-aware checks (`yt-dlp`, `ffmpeg`, writable output dir, CUDA GPU, Ollama `/api/tags`, and SRT search engine). |
| **Terminal UI** | [`src/clerk/ui.py`](modules/ui.md) | Rich startup banners, config cards, healthcheck panels, step spinners, Whisper progress bar, completion summary tables, Markdown previews, and Questionary recovery menu. |
| **Context & Term Fixes** | [`src/clerk/context.py`](modules/context.md) | `MeetingContext` sidecar (`<stem>_context.json`), `.json`/`.md`/`.txt` context loading, glossary parsing, Whisper `hotwords`, deterministic find/replace with `.srt.orig` backup, and `--consolidate` cleanup. |
| **Pipeline Coordinator** | [`src/clerk/pipeline.py`](modules/pipeline.md) | Sequential and isolated stage orchestration (`--transcribe-only`, `--summarize-only`, `--resume`), immediate step persistence, `MeetingContext` merging, and `_metadata.json` export. |
| **Audio Processing** | [`src/clerk/audio.py`](modules/audio.md) | `ffmpeg` audio extraction to 16kHz mono WAV and `yt-dlp` YouTube subtitle fast-path / audio downloads. |
| **Speech-to-Text** | [`src/clerk/transcribe.py`](modules/transcribe.md) | `faster-whisper` (`BatchedInferencePipeline`) transcription, `hotwords` support, CUDA library preloading, HF cache fallback, Rich progress bar, and explicit CTranslate2 VRAM unloading. |
| **Summarization & Entity Review** | [`src/clerk/summarize.py`](modules/summarize.md) | Boundary-aware transcript chunking (`split_transcript_smart`), 3-stage Map-Reduce + Stage 3 phonetic entity reconciliation, section parsing, bullet normalization, and noise guard rails. |
| **LLM Backends** | [`src/clerk/backends/`](modules/backends.md) | `LLMBackend` protocol, `get_backend()` factory, and `OllamaBackend` (`ollama.py`) handling HTTP `/api/generate` & `/api/chat`, missing-model `/api/pull` auto-pull, and `keep_alive: 0` cleanup. |
| **Prompts & Security** | [`src/clerk/prompts/`](modules/prompts.md) | CPU/GPU/Custom prompt strategies, `inject_meeting_context()`, SRT timestamp stripping, delimiter injection protection (`<<<TRANSCRIPT>>>`, `<<<ITEMS>>>`, `<<<MEETING_CONTEXT>>>`, `<<<DRAFT>>>`), tag sanitization, and noise guard rails. |
| **Interactive TUI & SRT Search** *(Experimental: `--experimental`)* | [`src/clerk/interactive.py`](modules/interactive.md) | Full-screen Textual TUI (`src/clerk/tui.py`), scoped single-section LLM refinement, full Ata re-generation, `rg` $\rightarrow$ `grep` $\rightarrow$ Python `.srt` block search (`src/clerk/srt_search.py`), diff confirmation, and Undo. |

---

## ⚡ Common Workflows Quick Reference

| Goal | Command | Outputs |
|---|---|---|
| **Full CPU pipeline (local meeting)** | `uv run clerk meeting.mp4` | `<stem>_normalized.wav`, `<stem>_transcript.srt`, `<stem>_ata.md`, `<stem>_metadata.json` |
| **GPU mode with context & glossary** | `uv run clerk meeting.mp4 --gpu --context-file team_ctx.md --glossary "Kubernetes, LGPD"` | `<stem>_normalized.wav`, `<stem>_transcript.srt`, `<stem>_ata.md`, `<stem>_metadata.json`, `<stem>_context.json` |
| **YouTube video summary** | `uv run clerk "https://youtu.be/bWZndc9ycII" --gpu` | `<title>_transcript.srt`, `<title>_resume.md`, `<title>_metadata.json` *(skips Whisper if subtitles exist)* |
| **Transcribe only** | `uv run clerk meeting.mp4 --transcribe-only` | `<stem>_normalized.wav`, `<stem>_transcript.srt`, `<stem>_metadata.json` |
| **Summarize existing `.srt`** | `uv run clerk output/meeting_transcript.srt --gpu` | `<stem>_ata.md` (or `_resume.md` with `--video`), `<stem>_metadata.json` |
| **Resume interrupted run** | `uv run clerk meeting.mp4 --gpu --resume` | Reuses existing summary, `.srt`, or `_normalized.wav` |
| **Experimental TUI after pipeline** | `uv run clerk meeting.mp4 --gpu --experimental -i` | Runs pipeline, launches interactive TUI, updates `.md` / `.srt` / `_context.json` |
| **Open existing Ata in TUI** | `uv run clerk output/meeting_ata.md --gpu --experimental` | Edits existing `.md` (and auto-discovered companion `.srt` / `_context.json`) |
| **Clean temporary artifacts** | `uv run clerk meeting.mp4 --gpu --consolidate` | Keeps only `.md`, `_metadata.json`, and `.srt` (removes `.wav`, `.srt.orig`, `_context.json`) |

---

## 🌍 Environment Variables Reference

| Variable | Default | Used By | Description |
|---|---|---|---|
| `ENABLE_GPU` | *(unset — auto-detect via CTranslate2)* | `config.py` | Explicitly force GPU availability on (`true`/`1`/`yes`/`on`/`enable`/`enabled`) or off (`false`/`0`/`no`/`off`/`disable`/`disabled`). |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | `backends/ollama.py` | Highest-priority environment override for the Ollama server base URL. |
| `OLLAMA_HOST` | *(unset)* | `backends/ollama.py` | Secondary Ollama host/URL fallback checked if `OLLAMA_BASE_URL` is unset (automatically prefixed with `http://` if scheme omitted). |
| `HF_HOME` / `HUGGINGFACE_HUB_CACHE` | `~/.cache/huggingface/hub` | `transcribe.py` | Target directory checked for write permissions when caching `faster-whisper` models; falls back to `<tempdir>/huggingface_cache` if unwritable. |
| `COMPOSE_FILE` | `docker-compose.yaml` | `.env` / Docker Compose | Selects CPU (`docker-compose.yaml`) or GPU (`docker-compose.yaml:docker-compose.gpu.yaml`) Ollama container configuration. |

---

## 🛠️ Quick Developer Commands

```bash
# Run test suite (>=85% coverage gate)
uv run clerk-test

# Run static type checker
uv run pyrefly check

# Run linter and code style check
uv run ruff check
```
