# Modules: `src/clerk/cli.py` & `src/clerk/config.py`

The `cli` and `config` modules provide the **Typer** command-line entrypoint and configuration resolution layer. They handle hardware/speed presets, `ENABLE_GPU` / CTranslate2 GPU detection, upfront option validation, `.srt`/`.md` target auto-detection, Step 0 preflight healthcheck, optional preflight context prompting, pipeline error recovery, and `--consolidate` / temporary YouTube cleanup.

---

## 🔄 CLI Execution Lifecycle

```mermaid
flowchart TD
    A["Typer main() Entrypoint"] --> B["configure_logging(verbose) & resolve_cli_config()"]
    B --> C["render_startup_banner() (+ render_config_panel if --verbose)"]
    C --> D{"--skip-healthcheck?"}
    D -- No --> HC["Step 0: run_healthcheck(cfg) -> exit 1 on failure"]
    D -- Yes --> M{"cfg.interactive_only (.md target)?"}
    HC --> M
    M -- Yes --> TUI1["resolve_companion_srt() -> run_interactive_session()"]
    M -- No --> CTX{"cfg.interactive and no CLI context?"}
    CTX -- Yes --> PR["_prompt_preflight_context()"]
    CTX -- No --> PREP["_prepare_input_target(cfg)"]
    PR --> PREP
    PREP --> RUN["_run_pipeline_with_recovery() (retry loop via Questionary)"]
    RUN --> STAT["print_pipeline_status()"]
    STAT --> POST{"cfg.interactive?"}
    POST -- Yes --> TUI2["run_interactive_session()"]
    POST -- No --> PREV["render_markdown_preview()"]
    TUI1 --> CON{"--consolidate?"}
    TUI2 --> CON
    PREV --> CON
    CON -- Yes --> CLEAN["consolidate_outputs()"]
    CON -- No --> FIN["finally: unlink temp YouTube audio file"]
    CLEAN --> FIN
```

---

## 🎯 Preset Configurations (`src/clerk/config.py`)

`config.py` defines five hardware and speed presets (`-p` / `--preset`), with `"cuda"` aliased to `"gpu"`:

| Preset | Whisper Model | Device | Compute Type | Batch Size | LLM Model |
|---|---|---|---|---|---|
| `cpu` (Default) | `large-v3-turbo` | `cpu` | `int8` | `2` | `LiquidAI/lfm2.5-1.2b-instruct` |
| `fast` | `small` | `cpu` | `int8` | `2` | `LiquidAI/lfm2.5-1.2b-instruct` |
| `gpu` | `large-v3-turbo` | `cuda` | `float16` | `4` | `gemma4:e2b` |
| `cuda` | `large-v3-turbo` | `cuda` | `float16` | `4` | `gemma4:e2b` |
| `accurate` | `large-v3` | `cuda` | `float16` | `4` | `gemma4:e2b` |

---

## 🛠️ Key Implementation Features

### GPU Detection (`is_gpu_available()`)
1. Reads `ENABLE_GPU` environment variable:
   - `"false"`, `"0"`, `"no"`, `"off"`, `"disable"`, `"disabled"` $\rightarrow$ returns `False` immediately.
   - `"true"`, `"1"`, `"yes"`, `"on"`, `"enable"`, `"enabled"` $\rightarrow$ returns `True` immediately.
2. Otherwise calls `preload_cuda_libraries()` and returns `ctranslate2.get_cuda_device_count() > 0` (returning `False` on any exception).

### Upfront Validation, Target Auto-Detection & Mode Inference (`resolve_cli_config()`)
Before downloading media or loading models, `resolve_cli_config()` produces an immutable `ResolvedConfig`:
- **Mutual-Exclusion Guards**: Rejects `--resume` + `--force`, `--video` + `--meeting`, `--gpu` + `--fast`, `--transcribe-only` + `--summarize-only`, `--transcribe-only` + `--interactive`, `--prompt` + `--prompt-file`, and `--consolidation-prompt` + `--consolidation-prompt-file`.
- **Target Auto-Detection (`_validate_target_path`)**:
  - URLs (`http://`, `https://`, `www.`, `youtube.com`, `youtu.be`) set `is_url=True`.
  - Local `.srt` targets (when not `--transcribe-only`) automatically set `summarize_only=True`.
  - Local `.md` targets automatically set `interactive=True` and `interactive_only=True`.
- **Experimental Feature Gate (`--experimental`)**: Any run with `interactive=True`, `interactive_only=True`, or `--srt` exits with code `1` unless `--experimental` is passed.
- **Content Mode Inference (`is_video`)**:
  - `--video` $\rightarrow$ `True` (`<stem>_resume.md`).
  - `--meeting` $\rightarrow$ `False` (`<stem>_ata.md`).
  - Otherwise $\rightarrow$ `True` if `is_url` or (`interactive_only` and `<target>.stem.endswith("_resume")`); else `False`.

### Valid Devices & Compute Types Matrix

| Device (`--whisper-device`) | Valid Compute Types (`--whisper-compute-type`) | Rejected Compute Types |
|---|---|---|
| `cpu`, `auto` | `default`, `float32`, `int8`, `int8_float32` | `float16`, `int8_float16`, `bfloat16`, `int8_bfloat16` |
| `cuda`, `gpu` *(requires `gpu_supported=True`)* | `int8`, `int8_float16`, `int8_bfloat16`, `int8_float32`, `float16`, `bfloat16`, `float32`, `default` | *(Any value outside `VALID_COMPUTE_TYPES`)* |

---

### Step 0 Healthcheck, Preflight Context & Cleanup
- **Step 0 Healthcheck**: Unless `--skip-healthcheck` is passed, `main()` runs `run_healthcheck(cfg)` inside `step_spinner()` and prints `render_healthcheck_report()`, aborting with exit code `1` if `not health_report.ok`.
- **Optional Preflight Context (`_prompt_preflight_context()`)**: When `--experimental -i` is used (not `.md` `interactive_only`) and no `--context`/`--context-file`/`--glossary` was provided, prompts in TTY sessions via Questionary for optional participants, background, and glossary (Enter skips any field).
- **`--consolidate` & Temp YouTube Cleanup**: If `--consolidate` is set, calls `consolidate_outputs()` after the pipeline/TUI finishes to remove `_normalized.wav`, `.srt.orig`, and `_context.json`. Regardless of outcome, `main()`'s `finally:` block unlinks any temporary YouTube `.wav` or `.srt` file created in the system temp dir.
- **Time Formatting**: `cli.py` re-exports `format_time_hhmmssmm` from [`src/clerk/ui.py`](ui.md) for `hh:mm:ss:cs` duration formatting.

---

### Interactive Model & Pipeline Recovery Loop (`_run_pipeline_with_recovery`)
If `run_pipeline()` raises an exception (other than `KeyboardInterrupt` or `typer.Exit`), `cli.py` calls `_prompt_pipeline_recovery()` $\rightarrow$ `ui.prompt_recovery_menu()`:
- Displays the error panel; if `"libcublas"` appears in the error text, also shows a hint recommending `uv sync --extra cuda`.
- In interactive TTY sessions, presents a Questionary menu to change `--llm-model`, `--whisper-model`, `--whisper-compute-type`, `--whisper-device`, retry as-is, or exit.
- On retry, sets `effective_resume = True` so completed `.wav` / `.srt` artifacts are reused without re-downloading or re-transcribing.

---

## 📖 Complete CLI Flags Reference

### Input, Output & Execution Modes
| Option | Type / Default | Description |
|---|---|---|
| `POSITIONAL_TARGET` / `--target` | `str` *(Required)* | Local media/transcript/summary path or YouTube URL. |
| `--output-dir` | `Path` (`output`) | Directory for generated transcripts, summaries, metadata, and sidecars. |
| `--video` | `flag` (`False`) | Enforce video summary prompt template (`<stem>_resume.md`). |
| `--meeting` | `flag` (`False`) | Enforce meeting minutes (Ata) prompt template (`<stem>_ata.md`). |
| `--transcribe-only` | `flag` (`False`) | Execute only audio normalization and Whisper transcription. |
| `--summarize-only` | `flag` (`False`) | Execute only summarization (auto-enabled for `.srt` targets). |
| `--resume`, `-r` | `flag` (`False`) | Reuse existing summary, `.srt`, or `_normalized.wav` files. |
| `--force`, `-f` | `flag` (`False`) | Force regeneration of all steps (disables YouTube subtitle fast-path). |
| `--skip-healthcheck` | `flag` (`False`) | Bypass Step 0 preflight checks. |
| `--consolidate` | `flag` (`False`) | Delete `_normalized.wav`, `.srt.orig`, and `_context.json` after finishing. |
| `--verbose` | `flag` (`False`) | Enable `DEBUG` logging, detailed config panel, and detailed healthcheck/timing tables. |
| `--version`, `-V` | `flag` (`False`) | Print the application version (`clerk <version>`) and exit immediately. |

### Presets, Whisper & LLM Options
| Option | Type / Default | Description |
|---|---|---|
| `--preset`, `-p` | `str` (`None` -> `cpu`) | Preset profile (`cpu`, `fast`, `gpu`, `cuda`, `accurate`). |
| `--gpu` | `flag` (`False`) | Shortcut for `--preset gpu`. |
| `--fast` | `flag` (`False`) | Shortcut for `--preset fast`. |
| `--whisper-model` | `str` *(preset)* | Whisper model (`tiny`, `small`, `medium`, `large-v3`, `large-v3-turbo`). |
| `--whisper-device` | `str` *(preset)* | Compute device (`cpu`, `cuda`, `gpu`, `auto`). |
| `--whisper-compute-type` | `str` *(preset)* | CTranslate2 quantization (`int8`, `float16`, `int8_float16`, `float32`, `default`, etc.). |
| `--whisper-batch-size` | `int` *(preset: `2` CPU / `4` GPU)* | Batch size for `BatchedInferencePipeline` (`>= 1`). |
| `--llm-model` | `str` *(preset)* | Ollama model name. |
| `--language` | `str` (`"pt"`) | Transcription/summary language code (`pt`, `en`, `es`, etc., or `"auto"`). |

### Context, Custom Prompts & Experimental TUI
| Option | Type / Default | Description |
|---|---|---|
| `--context` | `str` (`None`) | Inline meeting background/objective injected into prompts. |
| `--context-file` | `Path` (`None`) | Path to reusable context file (`.json`, `.md`, or `.txt`). |
| `--glossary` | `str` (`None`) | Comma-separated terms or `.txt`/`.md` file path for Whisper `hotwords` & LLM spelling dictionary. |
| `--prompt` | `str` (`None`) | Inline Stage 1 summary prompt template (`{transcript}`, `{language}`). |
| `--prompt-file` | `Path` (`None`) | Path to Stage 1 custom summary prompt file. |
| `--consolidation-prompt` | `str` (`None`) | Inline Stage 2 consolidation prompt template (`{category}`, `{items}`, `{language}`). |
| `--consolidation-prompt-file` | `Path` (`None`) | Path to Stage 2 custom consolidation prompt file. |
| `--experimental` | `flag` (`False`) | Enables experimental features (required for `-i`, `--srt`, and `.md` targets). |
| `--interactive`, `-i` | `flag` (`False`) | Launches full-screen Textual TUI after pipeline (or immediately on `.md` target). |
| `--srt` | `Path` (`None`) | Explicit companion `.srt` path for interactive TUI grounding. |

---

## 🚦 Exit Codes

| Constant | Code | Meaning |
|---|---|---|
| `EXIT_SUCCESS` | `0` | Pipeline / TUI completed successfully. |
| `EXIT_ERROR` | `1` | Validation error, failed Step 0 healthcheck, or unrecovered pipeline exception. |
| `EXIT_INTERRUPTED` | `130` | Process interrupted by user (`KeyboardInterrupt` / `Ctrl+C`). |
