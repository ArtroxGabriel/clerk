# Module: `src/clerk/healthcheck.py`

The `healthcheck` module implements **Step 0 Preflight Healthcheck**, validating only the external binaries, filesystem permissions, CUDA hardware, Ollama server/model availability, and SRT search tools required by the user's resolved CLI configuration before starting heavy pipeline work.

---

## 🎯 Option-Aware Preflight Flow

```mermaid
flowchart TD
    A["run_healthcheck(cfg)"] --> B{"cfg.is_url?"}
    B -- Yes --> C["Check yt-dlp in PATH"]
    B -- No --> D{"needs_audio_pipeline?"}
    C --> D
    D -- "not summarize_only and not interactive_only" --> E["Check ffmpeg in PATH"]
    D -- No --> F{"not cfg.interactive_only?"}
    E --> F
    F -- Yes --> G["Check output_dir writable"]
    F -- No --> H{"needs_audio_pipeline and CUDA?"}
    G --> H
    H -- Yes --> I["Check CUDA GPU via is_gpu_available()"]
    H -- No --> J{"needs_llm?"}
    I --> J
    J -- "not transcribe_only" --> K["GET Ollama /api/tags & check model"]
    J -- No --> L{"interactive or interactive_only?"}
    K --> L
    L -- Yes --> M["Check SRT search engine (rg / grep / Python)"]
    L -- No --> N["Return HealthCheckReport"]
    M --> N
```

> Step 0 can be bypassed with `--skip-healthcheck`. When healthy and without warnings (outside `--verbose` mode), `ui.render_healthcheck_report()` prints a single compact completion line; on failure, warning, or `--verbose`, it renders a full Rich status table.

---

## 📋 Option-Aware Preflight Check Matrix

| Check | Helper Function | Condition to Run | Pass / Warning / Fail Behavior |
|---|---|---|---|
| **yt-dlp** | `_check_binary("yt-dlp", ...)` | `cfg.is_url` is `True` | **Pass** if found in `PATH`; **Fail** (`ok=False`) otherwise. |
| **FFmpeg** | `_check_binary("ffmpeg", ...)` | `not cfg.summarize_only and not cfg.interactive_only` | **Pass** if found in `PATH`; **Fail** (`ok=False`) otherwise. |
| **Output Directory** | `_check_output_dir_writable(cfg.output_dir)` | `not cfg.interactive_only` | Creates directory if needed and writes a temporary file (`.clerk_health_*`). **Fail** if path is a file or `OSError` occurs. |
| **Whisper GPU (CUDA)** | `_check_cuda_device(whisper_model, compute_type)` | `needs_audio_pipeline` and `cfg.whisper_device.lower() in ("cuda", "gpu")` | Calls `is_gpu_available()`. **Fail** if no CUDA device is available. |
| **Ollama Server** | `_check_ollama(cfg.llm_model, base_url=...)` | `not cfg.transcribe_only` | Queries `GET {base_url}/api/tags` (timeout `10.0s`, connect `5.0s`, `trust_env=not is_loopback`). **Pass** if reachable & model matches (exact or `<model>:latest`); **Pass with Warning** (`ok=True, warning=True`) if reachable but model is not pulled yet (auto-pulled on demand); **Fail** on timeout, connection error, or non-200 HTTP status. |
| **SRT Search Engine** | `_check_srt_search_engine()` | `cfg.interactive or cfg.interactive_only` | Always **Pass**: reports `rg`, `grep`, or `Python fallback` when neither binary is in `PATH`. |

---

## 🛠️ Data Models & Constants

### Constants
```python
HEALTHCHECK_TIMEOUT_SECONDS = 10.0
HEALTHCHECK_CONNECT_TIMEOUT_SECONDS = 5.0
```

### `HealthCheckItem`
Frozen dataclass representing a single check outcome:
- `name: str`
- `ok: bool`
- `detail: str`
- `warning: bool = False`

### `HealthCheckReport`
Frozen dataclass aggregating `items: tuple[HealthCheckItem, ...]`:
- `ok` property: returns `True` if `all(item.ok for item in self.items)`.
- `has_warnings` property: returns `True` if `any(item.warning for item in self.items)`.

---

## 📖 Public API Reference

| Symbol | Signature / Fields | Return Type | Description |
|---|---|---|---|
| `HealthCheckItem` | `(name, ok, detail, warning=False)` | `HealthCheckItem` | Immutable result of a single preflight check. |
| `HealthCheckReport` | `(items: tuple[HealthCheckItem, ...])` | `HealthCheckReport` | Aggregated Step 0 report with `.ok` and `.has_warnings` properties. |
| `run_healthcheck` | `(cfg: ResolvedConfig, *, ollama_base_url: str \| None = None)` | `HealthCheckReport` | Executes option-aware Step 0 preflight checks and returns the aggregated report. |
