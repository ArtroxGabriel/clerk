# Clerk - Local Meeting & Audio Pipeline

**English** | [Português (BR)](README.pt-BR.md)

A high-performance, privacy-focused Python CLI application that processes audio or video files (and YouTube URLs), transcribes them using `faster-whisper`, generates structured Portuguese meeting minutes (`Ata`) or video summaries using local LLMs via Ollama, and provides an interactive TUI session to refine the `Ata` with `.srt` transcript grounding.

---

## 🏗️ Pipeline Architecture

```mermaid
graph TD
    A["Audio / Video Input or YouTube URL"] --> H0["Step 0 · Preflight Healthcheck (ffmpeg / yt-dlp / CUDA / Ollama)"]
    H0 --> B["Audio Extraction & Normalization (FFmpeg / yt-dlp)"]
    B -->|"16kHz Mono WAV"| C["Batched Transcription (faster-whisper + hotwords)"]
    C -->|"Generate transcript.srt"| D["Map-Reduce LLM Summarization (Ollama + Meeting Context)"]
    D -->|"Generate ata.md / resume.md"| E["Outputs & Status Report"]
    E -.->|"--experimental -i or .md target"| F["Full-Screen Textual TUI (Fix Terms / Context / Refine Section / Re-generate / SRT Search)"]
    C -.->|"Timestamped SRT Excerpts"| F
```

0. **Step 0 · Preflight Healthcheck**: Verifies only the dependencies required by your chosen flags (`yt-dlp`, `ffmpeg`, writable output dir, CUDA GPU, Ollama reachability & model status, and SRT search engine) before starting any heavy work (`--skip-healthcheck` to bypass).
1. **Audio Extraction**: For YouTube URLs, first attempts a subtitle fast-path (`yt-dlp` `.srt` download, skipping Whisper unless `--force` or `--transcribe-only` is set); otherwise converts local media files (`.mp3`, `.mp4`, `.wav`, `.mkv`) or downloaded YouTube audio into normalized PCM 16-bit, 16kHz mono `.wav` via `ffmpeg`.
2. **Batched Transcription**: Transcribes audio in parallel batches using `faster-whisper` (`BatchedInferencePipeline`), forwarding optional `--glossary` / `--context-file` terms as `hotwords`, and outputs a timestamped `.srt` subtitle file.
3. **Structured Summarization**: Feeds the transcript (and optional `<<<MEETING_CONTEXT>>>` reference) to a local **Ollama** model (`LiquidAI/lfm2.5-1.2b-instruct`, `gemma4:e2b`, or custom) to produce structured Portuguese meeting minutes / Ata (*Contexto*, *Pauta e discussões*, *Decisões*, *Encaminhamentos*, *Pendências*). Long transcripts are automatically split and consolidated using Map-Reduce followed by Stage 3 phonetic entity reconciliation.
4. **Interactive Ata Refinement (`v3.0`, Experimental)**: Optionally opens a full-screen, no-scroll **Textual TUI** (`--experimental -i` or passing an existing `*_ata.md` with `--experimental`) for deterministic Find & Replace (with Match Case, Whole Word, and Regex toggles), editing meeting context/participants, scoped single-section LLM refinement, full Ata re-generation, and native Rust `.srt` search (`clerk._core`).

---

## 💻 Local CLI Execution

### Prerequisites

* **Python >= 3.12**
* **[uv](https://docs.astral.sh/uv/)** package manager
* **Rust toolchain (`rustc` / `cargo`)** *(for building the native `clerk._core` PyO3 extension via `maturin`)*
* **FFmpeg** (`apt install ffmpeg` or `brew install ffmpeg`)
* **[Ollama](https://ollama.com/)** running locally on port `11434` (either native `ollama serve` or via the included `docker-compose.yaml`):

```bash
# Option A: Start Ollama + auto-pull default model via Docker Compose
cp .env.example .env   # Edit .env to enable docker-compose.gpu.yaml for GPU mode
docker compose up -d

# Option B: Native Ollama daemon
ollama pull LiquidAI/lfm2.5-1.2b-instruct
```

### Installation & Usage

```bash
# Install dependencies (CPU default)
uv sync

# Or install with NVIDIA CUDA runtime libraries for GPU mode
uv sync --extra cuda

# Run pipeline
uv run clerk <path_or_youtube_url> [OPTIONS]
```

### Configuration Profiles & Presets

| Shortcut | Preset (`-p`) | Whisper Model | Device | Compute Type | Default LLM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *(Default)* | `cpu` | `large-v3-turbo` | `cpu` | `int8` | `LiquidAI/lfm2.5-1.2b-instruct` |
| `--fast` | `fast` | `small` | `cpu` | `int8` | `LiquidAI/lfm2.5-1.2b-instruct` |
| `--gpu` | `gpu` / `cuda` | `large-v3-turbo` | `cuda` | `float16` | `gemma4:e2b` |
| — | `accurate` | `large-v3` | `cuda` | `float16` | `gemma4:e2b` |

> 💡 *GPU presets (`gpu`, `cuda`, `accurate`) and `--gpu` flags are automatically validated and disabled when running in CPU mode.*

### Options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--target` | `str` | *Required* | Local file path (`.mp4`, `.mp3`, `.srt`, `.md`) or YouTube URL (also accepted as positional argument) |
| `--output-dir` | `path` | `output` | Output directory for generated `.srt`, `.md`, `_metadata.json`, and `_context.json` files |
| `--preset`, `-p` | `str` | `cpu` | Configuration profile (`cpu`, `fast`, `gpu`, `cuda`, `accurate`) |
| `--gpu` | `flag` | `False` | Shortcut for `--preset gpu` |
| `--fast` | `flag` | `False` | Shortcut for `--preset fast` |
| `--experimental` | `flag` | `False` | Enable experimental features (required for interactive Ata refinement mode) |
| `--interactive`, `-i` | `flag` | `False` | *[Experimental: requires `--experimental`]* Launch full-screen Textual TUI for interactive Ata refinement (auto-enabled if target is `.md`) |
| `--srt` | `path` | `None` | *[Experimental: requires `--experimental`]* Explicit path to companion `.srt` file for interactive grounding |
| `--context` | `str` | `None` | Inline meeting background/context injected into summarization prompts |
| `--context-file` | `path` | `None` | Path to reusable meeting context file (`.json`, `.md`, or `.txt`) |
| `--glossary` | `str` | `None` | Comma-separated domain terms/acronyms (or path to a `.txt`/`.md` file) passed to Whisper `hotwords` and LLM spelling dictionary |
| `--skip-healthcheck` | `flag` | `False` | Skip Step 0 preflight dependency and service checks before starting the pipeline |
| `--consolidate` | `flag` | `False` | Remove temporary/backup files (`_normalized.wav`, `.srt.orig`, `_context.json`) after finishing, keeping only `.md`, `_metadata.json`, and `.srt` |
| `--transcribe-only` | `flag` | `False` | Execute only audio extraction and speech transcription steps |
| `--summarize-only` | `flag` | `False` | Execute only transcript summarization step (auto-detected if target is `.srt`) |
| `--prompt` | `str` | `None` | Inline custom summary prompt template (supports `{transcript}` and `{language}`) |
| `--prompt-file` | `path` | `None` | Path to custom summary prompt template file |
| `--consolidation-prompt` | `str` | `None` | Inline custom consolidation prompt template (supports `{category}`, `{items}`, `{language}`) |
| `--consolidation-prompt-file` | `path` | `None` | Path to custom consolidation prompt template file |
| `--whisper-batch-size` | `int` | *(preset)* | Transcription batch size (Default: `2` on CPU, `4` on GPU) |
| `--whisper-model` | `str` | *(preset)* | Whisper model size (`tiny`, `small`, `medium`, `large-v3`, `large-v3-turbo`) |
| `--whisper-device` | `str` | *(preset)* | Compute device (`cpu` or `cuda`) |
| `--whisper-compute-type` | `str` | *(preset)* | Quantization (`int8`, `float16`, `float32`, `default`) |
| `--llm-model` | `str` | *(preset)* | Ollama model name |
| `--language` | `str` | `pt` | Summary/transcription language (`pt`, `en`, `es`, etc., or `auto` for automatic speech detection) |
| `--resume`, `-r` | `flag` | `False` | Reuse existing intermediate files (`.wav` / `.srt` / summary) |
| `--force`, `-f` | `flag` | `False` | Force re-generation of all pipeline steps from scratch |
| `--video` | `flag` | `False` | Enforce video summary prompt template (saves summary to `<stem>_resume.md`) |
| `--meeting` | `flag` | `False` | Enforce meeting minutes (Ata) prompt template (saves summary to `<stem>_ata.md`) |
| `--verbose` | `flag` | `False` | Enable detailed configuration and step timing logs |
| `--version`, `-V` | `flag` | `False` | Show the application version and exit |

---

## 💬 Interactive Ata Refinement (`v3.0`, Experimental)

> **Note:** Interactive Ata refinement is currently an **experimental** feature and requires passing the `--experimental` flag.

Because `faster-whisper` transcribes speech without speaker diarization or external project context, you can supply context upfront (`--context`, `--context-file`, `--glossary`) and refine the generated `Ata` in a full-screen, no-scroll **Textual TUI**:

```bash
# 1. Run full pipeline with glossary/context and open the TUI right after
uv run clerk meeting.mp4 --gpu --glossary "Kubernetes, PostgreSQL, LGPD" --context "Sprint planning for backend migration" --experimental -i

# 2. Re-summarize an existing .srt without re-transcribing and open the TUI
uv run clerk output/meeting_transcript.srt --gpu --experimental -i

# 3. Open an existing Ata directly (auto-discovers companion .srt and _context.json if present; works without .srt too)
uv run clerk output/meeting_ata.md --gpu --experimental
```

### TUI Keybindings & Workflow

- **`j` / `k` / `Ctrl+d` / `Ctrl+u` / `g` / `G`**: Vim-compatible scrolling in the Ata pane, Diff modal, and SRT search results (`/` also opens SRT search).
- **`f` · Fix Term (Find & Replace)**: Deterministic find/replace (e.g. `Kubernets -> Kubernetes` or regex `K8s\s+v(\d) -> Kubernetes v\1`) with **Match Case (`Aa`)**, **Whole Word (`\b`)**, and **Regex (`.*`)** toggles plus live match preview across `.srt` + `.md`. Creates a one-time `<stem>_transcript.srt.orig` backup on first transcript edit and records non-regex rules in `<stem>_context.json`.
- **`c` · Context**: Edit participants, meeting background/objective, and glossary terms; persisted immediately to `<stem>_context.json`.
- **`C` · Consolidate**: Remove temporary/backup files (`_normalized.wav`, `.srt.orig`, `_context.json`) after confirmation, keeping only the final `.md`, `_metadata.json`, and `.srt`.
- **`r` · Refine Section**: Pick a single section (`Contexto`, `Decisões`, etc.) and describe what's missing or wrong. Sends only that section + context + relevant SRT excerpts to Ollama, stitches only that section back in, and requires unified diff confirmation before saving.
- **`R` · Re-generate**: Re-runs full summarization using the updated `<stem>_context.json` and corrected `.srt` (requires a companion `.srt`), with diff confirmation before overwriting.
- **`s` / `/` · Search SRT**: Instant native Rust search (`clerk._core`) over the `.srt` file displaying timestamped `[HH:MM:SS -> HH:MM:SS]` quotes.
- **`d` · Diff**: Inspect all changes made since the start of the session.
- **`u` · Undo**: Revert the last change (restores `.md`, `.srt`, and `_context.json` on disk when applicable).
- **`q` · Quit**: Exit the TUI and unload the Ollama model from memory.

---

### 📋 Meeting Context & Glossary Formats

You can pass reusable team/project context and domain terminology before running the pipeline. Terms in **Participants** and **Glossary** are automatically forwarded to `faster-whisper` (`hotwords`) and used silently by the LLM for accurate spelling and action-item attribution (never echoed as a glossary bullet).

#### Inline CLI flags
```bash
uv run clerk meeting.mp4 --gpu \
  --context "Weekly backend sprint planning for the Q4 Kubernetes migration." \
  --glossary "Kubernetes, PostgreSQL, LGPD, SLA"
```

#### `--glossary` file (`.txt` or `.md` — comma-separated, one per line, or mixed; `#` comments ignored)
```text
# Core infrastructure terms
Kubernetes, PostgreSQL, Redis
LGPD
UI/UX
```
```bash
uv run clerk meeting.mp4 --glossary team_glossary.txt
```

#### `--context-file` (`.md`, `.txt`, or `.json`)

- **Markdown (`.md`)** — supports optional `## Participants` (or `## Participantes`), `## Context` / `## Background` (or `## Contexto`), and `## Glossary` (or `## Glossário`) headings:
  ```markdown
  ## Participants
  Ana Lima, Carlos Souza, Fernanda Costa

  ## Context
  Weekly alignment meeting between the backend and product teams about the Kubernetes migration.

  ## Glossary
  Kubernetes, PostgreSQL, LGPD, SLA
  ```
- **Plain text (`.txt`)** — loaded directly as meeting background/objective.
- **JSON (`.json`)** — same schema as the auto-saved `<stem>_context.json` sidecar:
  ```json
  {
    "participants": ["Ana Lima", "Carlos Souza"],
    "background": "Weekly backend sprint planning for Q4 migration.",
    "glossary": ["Kubernetes", "PostgreSQL", "LGPD"],
    "replacements": {
      "Kubernets": "Kubernetes"
    }
  }
  ```

```bash
uv run clerk meeting.mp4 --gpu --context-file team_context.md --consolidate
```

---

### ⚡ Isolated Step Execution

You can run individual stages of the pipeline independently without re-executing the entire workflow:

- **Transcribe Only**:
  ```bash
  uv run clerk audio.mp3 --transcribe-only
  ```
- **Summarize Only** (Target `.srt` transcript or existing audio/video with `.srt` present):
  ```bash
  uv run clerk output/sample_transcript.srt
  ```

### 🎨 Custom Prompt Overrides

Override default prompts for stage 1 (summary/chunk) or stage 2 (item consolidation):

```bash
# Custom summary prompt file
uv run clerk video.mp4 --prompt-file my_summary_prompt.txt

# Dual prompt overrides
uv run clerk meeting.mp3 \
  --prompt-file prompts/chunk_summary.txt \
  --consolidation-prompt-file prompts/merge_items.txt
```

---

## 📁 Output Artifacts

All outputs are suffixed with the input file/video name and saved to `--output-dir` (default: `output/`):

- **`<name>_transcript.srt`**: Timestamps and subtitles in SubRip format.
- **`<name>_resume.md`**: Video summary (used when `--video` is set or processing video URLs).
- **`<name>_ata.md`**: Meeting minutes / Ata summary (used when `--meeting` is set or processing local audio/meeting files).
- **`<name>_metadata.json`**: Execution timings, models used, and audio metrics.
- **`<name>_context.json`**: Per-meeting participants, background, glossary, and deterministic term replacement rules (created when context/glossary or TUI edits are used).
- **`<name>_transcript.srt.orig`**: One-time automatic backup of the original Whisper transcript created before the first deterministic term replacement in the TUI.
- **`<name>_normalized.wav`**: 16kHz mono audio extracted from input.

---

## 🛠️ Verification & Testing

```bash
# Run unit tests (>=85% coverage gate)
uv run clerk-test

# Type checking (Pyrefly)
uv run pyrefly check

# Code linting (Ruff)
uv run ruff check
```
