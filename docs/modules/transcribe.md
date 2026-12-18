# Module: `src/clerk/transcribe.py`

The `transcribe` module provides Speech-to-Text (STT) transcription powered by `faster-whisper` (`BatchedInferencePipeline`). It handles CUDA shared-library preloading, Hugging Face cache permission fallback, compute type adaptation, Voice Activity Detection (VAD) filtering, `hotwords` injection, Rich progress bar tracking, SRT timestamp formatting, and explicit CTranslate2 VRAM unloading.

---

## 🎯 Architectural Purpose & Engine

`transcribe.py` interfaces with CTranslate2 C++ backends via `faster-whisper` to execute accelerated neural ASR inference:

```mermaid
flowchart TD
    A["Normalized WAV Audio (16kHz Mono)"] --> B{"device is CUDA?"}
    B -- Yes --> C["preload_cuda_libraries() & int8 -> int8_float16"]
    B -- No --> D["_resolve_download_root() (HF cache check)"]
    C --> D
    D --> E["WhisperModel & BatchedInferencePipeline"]
    E --> F["transcribe(vad_filter=True, batch_size=N, hotwords=...)"]
    F --> G["Rich Progress Bar (ui.create_transcription_progress)"]
    G --> H["segments_to_srt()"]
    H --> I["Plain Text (in-memory)"]
    H --> J["Timestamped SRT String"]
    H --> K["Audio Metadata Dict"]
    F --> L["finally: unload_model(to_cpu=False), del & gc.collect()"]
```

---

## 🛠️ Key Implementation Methods & Functions

### `format_timestamp(seconds: float) -> str`
Converts floating-point duration in seconds into standard SRT timestamp strings (`HH:MM:SS,mmm`) using inline millisecond divisors (`3_600_000`, `60_000`, `1000`):

```python
def format_timestamp(seconds: float) -> str:
    total_ms = round(seconds * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"
```

**Example Output**:
`125.45` $\rightarrow$ `"00:02:05,450"`

---

### `segments_to_srt(segments: list) -> tuple[str, str]`
Processes segment objects yielded by `faster-whisper`, filtering empty text lines and generating sequential 1-based index SRT blocks.

**Return Value**:
Returns an in-memory tuple `(plain_text, srt_text)`:
- `plain_text`: Multiline string of spoken sentences without timestamps (kept in memory and passed to summarization).
- `srt_text`: Formatted SRT subtitle document (persisted to `<stem>_transcript.srt` by `pipeline.py`).

**Example SRT Block**:
```text
1
00:00:00,000 --> 00:00:02,500
Olá, bem-vindos à reunião de alinhamento.
```

---

### `preload_cuda_libraries() -> bool`
Preloads bundled NVIDIA CUDA runtime libraries (`nvidia.cublas.lib` and `nvidia.cudnn.lib`) when running on CUDA:
- Prepends each discovered package directory to `LD_LIBRARY_PATH` if not already present.
- Loads all `*.so*` files with `ctypes.CDLL(str(so_file), mode=ctypes.RTLD_GLOBAL)` so CTranslate2 can resolve `libcublas` / `libcudnn` symbols without system-wide CUDA toolkit installation.
- Returns `True` if at least one shared library was loaded, `False` otherwise.

---

### `_resolve_download_root() -> str | None`
Determines whether the Hugging Face model cache directory is writable before instantiating `WhisperModel`:
1. Checks `HF_HOME` or `HUGGINGFACE_HUB_CACHE`, defaulting to `~/.cache/huggingface/hub`.
2. Attempts to create the directory and touch/unlink `.permission_check`.
3. If writable, returns `None` (letting `faster-whisper` use its default cache); on `PermissionError` or `OSError`, falls back to `<tempdir>/huggingface_cache` and returns that path string.

---

### `transcribe_file(...)`
Main entrypoint for transcribing an audio file.

**Signature & Parameters**:
```python
def transcribe_file(
    audio_path: Path,
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    language: str | None = "pt",
    batch_size: int = DEFAULT_BATCH_SIZE,
    verbose: bool = False,
    log_progress: bool = True,
    hotwords: str | None = None,
) -> tuple[str, str, dict]
```

**Key Execution Features**:
1. **File & Argument Validation**: Validates `audio_path.exists()` (`FileNotFoundError`) and `batch_size >= 1` (`ValueError`, `DEFAULT_BATCH_SIZE = 2`).
2. **Language Auto-Detection**: Converts `language="auto"` (case-insensitive) to `None` so `faster-whisper` detects speech language automatically.
3. **Hotwords Forwarding**: Strips `hotwords` and passes it to `batched_model.transcribe(..., hotwords=clean_hotwords)` only when non-empty.
4. **VAD Filtering**: Enables `vad_filter=True` with `word_timestamps=False` to skip silent stretches and background noise.
5. **Rich Progress Bar**: Calls `batched_model.transcribe(..., log_progress=False)` and drives a styled Rich progress bar via `ui.create_transcription_progress()`, updating `completed=min(segment.end, total_duration)` against `info.duration_after_vad` (falling back to `info.duration`, clamped to at least `1.0`).
6. **Explicit VRAM Cleanup (`finally:`)**: Calls `model.model.unload_model(to_cpu=False)` (when available), deletes `batched_model` and `model`, and runs `gc.collect()` so 6GB GPUs reclaim VRAM before Ollama loads.

---

## ⚙️ Device & Compute Type Adaptation

| Requested `device` | Requested `compute_type` | Effective `compute_type` | Preload CUDA Libs? |
|---|---|---|---|
| `cuda` / `gpu` / `cuda:*` | `int8` | `int8_float16` | Yes (`preload_cuda_libraries()`) |
| `cuda` / `gpu` / `cuda:*` | `float16`, `int8_float16`, `float32`, etc. | Unchanged | Yes (`preload_cuda_libraries()`) |
| `cpu` / `auto` | `int8`, `float32`, `int8_float32`, `default` | Unchanged | No |

---

## 📊 Returned Metadata Dictionary Schema

| Key | Type | Source | Description |
|---|---|---|---|
| `language` | `str` | `info.language` | Detected or configured ISO language code (e.g. `"pt"`). |
| `language_probability` | `float` | `info.language_probability` | Whisper confidence score for `language` (`0.0`–`1.0`). |
| `duration` | `float` | `info.duration` | Total audio duration in seconds. |
| `duration_after_vad` | `float` | `info.duration_after_vad` | Active speech duration after Voice Activity Detection in seconds. |

---

## 📖 Public API Reference

| Function | Input Parameters | Return Type | Key Exceptions |
|---|---|---|---|
| `format_timestamp` | `seconds: float` | `str` | N/A |
| `segments_to_srt` | `segments: list` | `tuple[str, str]` | N/A |
| `preload_cuda_libraries` | None | `bool` | N/A |
| `transcribe_file` | `audio_path, model_name="small", device="cpu", compute_type="int8", language="pt", batch_size=2, verbose=False, log_progress=True, hotwords=None` | `tuple[str, str, dict]` | `FileNotFoundError`, `ValueError` (`batch_size < 1`), `RuntimeError` (`empty transcript`) |
