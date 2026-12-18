# Modules Overview

The `clerk` codebase is structured into modular, decoupled Python components under `src/clerk/`. Each module adheres to single-responsibility principles with clear boundaries between CLI parsing, preflight checks, media processing, neural inference, and terminal presentation.

---

## 🏗️ Module Architecture / Dependency Graph

```mermaid
flowchart TD
    subgraph Entrypoint["Entrypoint & Configuration"]
        CLI["cli.py"]
        CFG["config.py"]
    end

    subgraph PreflightUI["Preflight & Terminal UI"]
        HC["healthcheck.py"]
        UI["ui.py"]
    end

    subgraph PipelineCore["Pipeline & Processing"]
        PIPE["pipeline.py"]
        AUD["audio.py"]
        TX["transcribe.py"]
        SUM["summarize.py"]
        CTX["context.py"]
    end

    subgraph BackendsPrompts["Backends & Prompts"]
        BACK["backends/ (base, factory, ollama)"]
        PRM["prompts/ (base, cleaners, cpu, gpu, custom)"]
    end

    subgraph ExperimentalTUI["Experimental TUI (--experimental)"]
        INT["interactive.py"]
        TUI["tui.py"]
        SRT["srt_search.py"]
    end

    CLI --> CFG
    CLI --> HC
    CLI --> UI
    CLI --> PIPE
    CLI --> AUD
    CLI --> CTX
    CLI -.-> INT
    HC --> CFG
    HC --> BACK
    PIPE --> AUD
    PIPE --> TX
    PIPE --> SUM
    PIPE --> CTX
    PIPE --> UI
    TX --> UI
    SUM --> BACK
    SUM --> PRM
    BACK --> PRM
    INT --> TUI
    INT --> SRT
    INT --> SUM
    INT --> CTX
    INT --> BACK
    TUI --> INT
    TUI --> CTX
    TUI --> SRT
```

---

## 🗺️ Module Reference Index

### 1. [CLI Application & Configuration (`src/clerk/cli.py` & `src/clerk/config.py`)](cli.md)
Entrypoint powered by Typer (`cli.py`) paired with preset and option resolution (`config.py`). Handles hardware/speed presets (`cpu`, `fast`, `gpu`, `cuda`, `accurate`), `ENABLE_GPU` / CTranslate2 CUDA detection (`is_gpu_available()`), upfront CPU compute type validation, `.srt` and `.md` target auto-detection, `--experimental` gating, Step 0 preflight healthcheck execution, optional preflight context prompts (`_prompt_preflight_context()`), `--consolidate` cleanup, and the interactive error recovery loop.

### 2. [Preflight Healthcheck (`src/clerk/healthcheck.py`)](healthcheck.md)
Executes Step 0 option-aware dependency verification (`run_healthcheck()`) before heavy pipeline stages begin: checks `yt-dlp` (for URLs), `ffmpeg` (when audio processing is needed), writable `output_dir`, CUDA GPU availability, Ollama `/api/tags` reachability and model readiness, and `rg`/`grep`/Python SRT search availability.

### 3. [Terminal UI (`src/clerk/ui.py`)](ui.md)
Centralizes all Rich and Questionary terminal output: startup banners, verbose config panels, Step 0 healthcheck tables, live step spinners, Whisper transcription progress bars (`create_transcription_progress()`), centisecond execution timing formatting (`format_time_hhmmssmm()`), completion status cards, Markdown previews, and interactive error recovery prompts (including the `libcublas` CUDA hint).

### 4. [Context & Term Replacements (`src/clerk/context.py`)](context.md)
Manages `MeetingContext` (`participants`, `background`, `glossary`, `replacements`) persisted to `<stem>_context.json`, parses `.json`/`.md`/`.txt` context files and `.txt`/`.md` glossaries, generates Whisper `hotwords` and silent LLM `<<<MEETING_CONTEXT>>>` reference blocks, executes deterministic find/replace with one-time `.srt.orig` backups, and handles `--consolidate` artifact cleanup.

### 5. [Pipeline Coordinator (`src/clerk/pipeline.py`)](pipeline.md)
Coordinates sequential and isolated stage execution (Audio $\rightarrow$ Transcribe $\rightarrow$ Summarize), `--resume` artifact reuse (summary $\rightarrow$ `.srt` $\rightarrow$ `_normalized.wav`), immediate step persistence (`.srt` and interim `_metadata.json` with `llm_model: "in_progress"`), `MeetingContext` sidecar merging/saving, `hotwords` forwarding, and final `<stem>_metadata.json` export.

### 6. [Audio Processing (`src/clerk/audio.py`)](audio.md)
Handles system binary checks (`ensure_binary`, `ensure_ffmpeg`, `ensure_yt_dlp`), YouTube subtitle fast-path (`download_youtube_subtitles`), title-restricted YouTube audio downloading (`download_youtube_audio`), and 16kHz mono PCM WAV audio normalization via `ffmpeg` (`extract_audio`).

### 7. [Speech-to-Text (`src/clerk/transcribe.py`)](transcribe.md)
Interfaces with `faster-whisper` (`BatchedInferencePipeline`) for CTranslate2 accelerated neural transcription. Features VAD filtering, `hotwords` support, `language="auto"` handling, `preload_cuda_libraries()`, HF cache writability check with tempdir fallback (`_resolve_download_root()`), Rich progress bar updates, and explicit `finally:` CTranslate2 VRAM unloading (`unload_model(to_cpu=False)`, `gc.collect()`).

### 8. [Summarization & Entity Review (`src/clerk/summarize.py`)](summarize.md)
Coordinates 3-stage Map-Reduce summarization: noise/empty-transcript guard rails (`is_meaningful_transcript`), boundary-aware transcript chunking (`split_transcript_smart`), section header parsing with boilerplate filtering (`parse_summary_sections`), bullet normalization (`normalize_markdown_bullets`), and Stage 3 phonetic entity reconciliation (`_extract_candidate_entities` + `_review_consolidated_summary`).

### 9. [LLM Backends (`src/clerk/backends/`)](backends.md)
Provides the `LLMBackend` protocol (`base.py`), `get_backend()` factory (`factory.py`), and `OllamaBackend` (`ollama.py`) managing persistent `httpx.Client` connections to `/api/generate` and `/api/chat`, `OLLAMA_BASE_URL` / `OLLAMA_HOST` resolution, automatic missing-model `/api/pull` fallback, and `keep_alive: 0` VRAM unloading.

### 10. [Prompts & Security (`src/clerk/prompts/`)](prompts.md)
Implements the Strategy Pattern (`BasePromptStrategy`, `CpuPromptStrategy`, `GpuPromptStrategy`, and `CustomPromptStrategy`), `inject_meeting_context()`, SRT timestamp stripping (`clean_srt_for_prompt`), prompt injection delimiters (`<<<TRANSCRIPT>>>`, `<<<ITEMS>>>`, `<<<MEETING_CONTEXT>>>`, `<<<DRAFT>>>`), tag sanitization (`clean_llm_output`), and ASR noise guard rails (`is_meaningful_transcript`).

### 11. [Interactive Refinement, TUI & SRT Search (`src/clerk/interactive.py`, `src/clerk/tui.py` & `src/clerk/srt_search.py`)](interactive.md)
Powers the `--experimental` full-screen alternate-screen Textual TUI (`ClerkRefineApp`) with Vim motions, deterministic Find & Replace (`FixTermModal` with Match Case / Whole Word / Regex toggles), `<stem>_context.json` editing (`ContextModal`), scoped single-section LLM refinement (`refine_single_section`), full Ata re-generation (`regenerate_ata_with_context`), `rg` $\rightarrow$ `grep` $\rightarrow$ Python `.srt` search (`SearchSrtModal` & `srt_search.py`), unified diff confirmation (`DiffConfirmModal`), output consolidation (`ConsolidateModal`), and Undo across `.md`, `.srt`, and `_context.json`.
