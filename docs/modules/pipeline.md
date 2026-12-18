# Module: `src/clerk/pipeline.py`

The `pipeline` module orchestrates sequential and isolated stage execution (audio extraction, Speech-to-Text transcription, and LLM summarization), merges and persists `MeetingContext`, reuses intermediate artifacts on `--resume`, saves step files immediately, and exports uniform execution metadata.

---

## 🎯 Pipeline Flow & Artifact Reuse

```mermaid
flowchart TD
    A["run_pipeline() Entrypoint"] --> CTX["Load & Merge <base_stem>_context.json"]
    CTX --> M{"Mode?"}
    M -- "summarize_only=True" --> S1["Resolve .srt/.txt (normalize _transcript stem)"]
    S1 --> S2{"resume & non-empty summary exists?"}
    S2 -- Yes --> RET["Return existing paths & metadata"]
    S2 -- No --> SUM["summarize_transcript() + <<<MEETING_CONTEXT>>>"]
    M -- "Full / transcribe_only" --> R1{"resume & non-empty summary exists?"}
    R1 -- Yes --> RET
    R1 -- No --> R2{"resume & non-empty .srt exists?"}
    R2 -- Yes --> TONLY{"transcribe_only?"}
    R2 -- No --> R3{"resume & non-empty _normalized.wav exists?"}
    R3 -- Yes --> TX["transcribe_file() (+ hotwords)"]
    R3 -- No --> AUD["extract_audio() -> _normalized.wav"]
    AUD --> TX
    TX --> PERSIST["Write .srt & interim _metadata.json (llm_model: 'in_progress')"]
    PERSIST --> TONLY
    TONLY -- Yes --> FINAL_TX["Write final _metadata.json (llm_model: 'skipped')"]
    TONLY -- No --> SUM
    SUM --> FINAL["Write _ata.md / _resume.md & final _metadata.json"]
```

---

## 📋 Pipeline Execution Modes Matrix

| Mode | Trigger | Audio Extraction | Transcription | Summarization | Metadata `models` Fields |
|---|---|---|---|---|---|
| **Full Pipeline** | Default (`transcribe_only=False, summarize_only=False`) | Runs `extract_audio()` (unless reused by `--resume`) | Runs `transcribe_file()` with `hotwords` (unless reused by `--resume`) | Runs `summarize_transcript()` with `meeting_context` | Both Whisper and LLM fields populated |
| **Transcribe Only** | `--transcribe-only` | Runs `extract_audio()` | Runs `transcribe_file()` and writes `.srt` | Skipped (`summary_path` is `None`) | `llm_model: "skipped"`, `summary_words: 0` |
| **Summarize Only** | `--summarize-only`, `.srt` target, or YouTube subtitle fast-path | Skipped | Skipped (reads `.srt` / `.txt` directly) | Runs `summarize_transcript()` | `whisper_model/device/compute_type: "skipped"`, `whisper_batch_size: 0` |

---

## 🛠️ Key Implementation Methods

### `run_pipeline(...)`
Main orchestration entrypoint supporting full pipeline, `--transcribe-only`, `--summarize-only`, `--resume`, custom prompts, and `MeetingContext` injection.

**Signature & Parameters**:
```python
def run_pipeline(
    input_path: Path,
    output_dir: Path,
    whisper_model: str,
    whisper_device: str,
    whisper_compute_type: str,
    llm_model: str,
    language: str | None,
    whisper_batch_size: int = 2,
    is_video: bool = False,
    verbose: bool = False,
    transcribe_only: bool = False,
    summarize_only: bool = False,
    custom_prompt: str | None = None,
    custom_consolidation_prompt: str | None = None,
    resume: bool = False,
    meeting_context: MeetingContext | None = None,
) -> tuple[Path | None, Path | None, dict]
```

### `MeetingContext` Merging & Forwarding
Before running any stage, `run_pipeline()` loads `<base_stem>_context.json` via `load_meeting_context(context_path)` and merges any CLI/preflight `meeting_context`:
- If the merged `effective_context` is non-empty, it is immediately persisted to `<base_stem>_context.json`.
- `effective_context.format_whisper_hotwords()` is passed to `transcribe_file(..., hotwords=...)`.
- `effective_context.format_context_block()` is passed to `summarize_transcript(..., meeting_context=...)`.

### `--resume` Artifact Reuse Order & Immediate Persistence
- **Reuse Order (Full Pipeline)**:
  1. **Existing Summary** (`summary_path` exists and size `> 0`): returns `(transcript_path, summary_path, _read_json_safe(metadata_path))` immediately.
  2. **Existing Transcript** (`<stem>_transcript.srt` exists and size `> 0`): reads `.srt`, cleans timestamps via `clean_srt_for_prompt()`, loads `_metadata.json` (restoring auto-detected `language`), and skips audio + transcription.
  3. **Existing Normalized Audio** (`<stem>_normalized.wav` exists and size `> 0`): skips `extract_audio()` and proceeds directly to `transcribe_file()`.
- **Immediate Step Persistence**: Immediately after `transcribe_file()` completes, `run_pipeline()` writes `<stem>_transcript.srt` and an interim `<stem>_metadata.json` (with `llm_model: "in_progress"` if summarization follows, or `"skipped"` for `--transcribe-only`) so transcription work is never lost if LLM summarization fails downstream.

### `summarize_only` Stem Normalization & `.srt` Discovery
- **Stem Normalization**: Strips a trailing `"_transcript"` suffix (`base_stem = stem[:-11] if stem.endswith("_transcript") else stem`) so `meeting_transcript.srt` writes `meeting_ata.md` / `meeting_metadata.json` / `meeting_context.json` instead of `meeting_transcript_ata.md`.
- **`.srt` Discovery Order**:
  1. If `input_path.suffix.lower()` is `.srt` or `.txt`, uses `input_path` directly.
  2. Otherwise searches in order: `output_dir / f"{base_stem}_transcript.srt"` $\rightarrow$ `output_dir / f"{base_stem}.srt"` $\rightarrow$ `input_path.with_suffix(".srt")`. Raises `FileNotFoundError` if missing.
- **Auto Language Recovery**: When `language` is `None` or `"auto"`, reads `existing_meta.get("language")` from `<base_stem>_metadata.json` (falling back to `"pt"`).

---

## 📁 Output Artifacts & Naming Conventions

| Artifact | Path Pattern | Created When |
|---|---|---|
| **Normalized Audio** | `<stem>_normalized.wav` | Full or `--transcribe-only` run (removed by `--consolidate`) |
| **SRT Transcript** | `<stem>_transcript.srt` | Transcription completes (or copied by YouTube subtitle fast-path) |
| **Meeting Minutes (Ata)** | `<base_stem>_ata.md` | Summarization completes with `is_video=False` |
| **Video Summary** | `<base_stem>_resume.md` | Summarization completes with `is_video=True` |
| **Execution Metadata** | `<base_stem>_metadata.json` | Written after transcription (`in_progress`/`skipped`) and finalized after summarization |
| **Context Sidecar** | `<base_stem>_context.json` | Saved whenever merged `MeetingContext` is non-empty (removed by `--consolidate`) |

---

## 📊 Sample Metadata Schema (`<stem>_metadata.json`)

Example output from the default `gpu` preset (`large-v3-turbo`, `cuda`, `float16`, `batch_size: 4`, `gemma4:e2b`):

```json
{
  "language": "pt",
  "language_probability": 0.98,
  "duration": 485.2,
  "duration_after_vad": 450.1,
  "timings": {
    "audio_extraction_seconds": 1.25,
    "transcription_seconds": 12.45,
    "summarization_seconds": 5.1,
    "total_seconds": 18.8
  },
  "models": {
    "whisper_model": "large-v3-turbo",
    "whisper_device": "cuda",
    "whisper_compute_type": "float16",
    "whisper_batch_size": 4,
    "llm_model": "gemma4:e2b"
  },
  "word_counts": {
    "transcript_words": 1420,
    "summary_words": 280
  },
  "output_files": {
    "audio_path": "output/sample_normalized.wav",
    "transcript_path": "output/sample_transcript.srt",
    "summary_path": "output/sample_ata.md",
    "metadata_path": "output/sample_metadata.json"
  }
}
```
