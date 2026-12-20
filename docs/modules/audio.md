# Module: `src/clerk/audio.py`

The `audio` module handles external binary dependencies (`ffmpeg`, `yt-dlp`), YouTube subtitle fast-path retrieval, YouTube audio extraction with human-readable video titles, and audio normalization into 16kHz mono PCM WAV format.

---

## 🎯 Architectural Purpose

```mermaid
flowchart TD
    A["Input Source"] --> B{"Is YouTube / URL?"}
    B -- Yes --> S{"--force or --transcribe-only?"}
    S -- No --> DSUB["download_youtube_subtitles()"]
    DSUB -->|".srt Found (Fast-Path)"| SRT["Copy to output_dir & Skip Whisper"]
    DSUB -- "None (Unavailable)" --> C["extract_youtube_id()"]
    S -- Yes --> C
    C --> D["download_youtube_audio() via yt-dlp"]
    D --> E["Temp WAV File"]
    B -- No --> F["Local Audio / Video File"]
    E --> G["extract_audio() via ffmpeg"]
    F --> G
    G --> H["Normalized 16kHz Mono WAV File"]
```

---

## 🔀 YouTube Processing Paths

In `cli.py:_prepare_input_target()`, YouTube URLs try the Subtitle Fast-Path first unless `--force` or `--transcribe-only` is set:

| Path | Function | Condition | Outcome |
|---|---|---|---|
| **Subtitle Fast-Path** | `download_youtube_subtitles()` | URL target and neither `--force` nor `--transcribe-only` | Downloads existing or auto-generated `.srt` via `yt-dlp`; copies to `output_dir` and enables `summarize_only=True` (skips `ffmpeg` & `faster-whisper`). |
| **Audio Download Fallback** | `download_youtube_audio()` | Subtitle fast-path returns `None`, or `--force` / `--transcribe-only` is set | Downloads WAV audio into system temp dir via `yt-dlp`, then runs `extract_audio()` and `transcribe_file()`. Temp file is deleted in `cli.py`'s `finally:` block. |

---

## 🛠️ Key Implementation Methods & Constants

### Constants
```python
DEFAULT_SAMPLE_RATE = "16000"
DEFAULT_CHANNELS = "1"
DEFAULT_AUDIO_CODEC = "pcm_s16le"
```

---

### `ensure_binary(binary_name: str) -> None`
Checks `shutil.which(binary_name)` and raises `RuntimeError(f"{binary_name} not found in PATH")` if missing. Wrapped by `ensure_ffmpeg()` and `ensure_yt_dlp()`.

---

### `extract_youtube_id(url: str) -> str | None`
Extracts standard 11-character YouTube video identifiers across different URL formats using regular expressions:

```python
r"(?:v=|\/|embed\/|shorts\/)([a-zA-Z0-9_-]{11})"
```

**Supported URL Formats**:
- `https://www.youtube.com/watch?v=bWZndc9ycII`
- `https://youtu.be/bWZndc9ycII`
- `https://www.youtube.com/embed/bWZndc9ycII`
- `https://www.youtube.com/shorts/bWZndc9ycII`

---

### `download_youtube_subtitles(url: str, language: str = "pt") -> Path | None`
Attempts to download embedded or auto-generated YouTube subtitles (`.srt`) via `yt-dlp` without downloading the video or audio stream. Called by `cli.py:_prepare_input_target()` unless `--force` or `--transcribe-only` is enabled.

- **Language Resolution**: Normalizes `language` (`"auto"` or empty defaults to `"pt"`). Requests `"{lang}.*,{lang},en.*,en"` when `lang != "en"`, or `"en.*,en"` when `lang == "en"`.
- **`yt-dlp` Flags**: `--write-subs`, `--write-auto-subs`, `--sub-langs <sub_langs>`, `--sub-format srt`, `--convert-subs srt`, `--skip-download`, `--restrict-filenames`, `-o <work_dir>/yt_%(title)s.%(ext)s`.
- **Temp Output & Cleanup**: Uses an isolated temporary working directory (`clerk_subs_*`), strips the trailing language code from the matched `.srt` stem, moves the first non-empty `.srt` file to `<tempdir>/<base_stem>_transcript.srt`, and always removes `work_dir` in `finally:`. Returns `None` if no non-empty `.srt` is produced or an error occurs.

---

### `download_youtube_audio(url: str) -> Path`
Downloads YouTube audio into the system temporary directory (`tempfile.gettempdir()`) using `yt-dlp -x --audio-format wav --restrict-filenames --print after_move:filepath -o <tempdir>/yt_%(title)s.%(ext)s <url>`:

1. Resolves the output path from the last non-empty line printed by `--print after_move:filepath`.
2. Falls back to `<tempdir>/yt_<id>.wav` (when `extract_youtube_id(url)` succeeds) or `<tempdir>/yt_<uuid8>.wav` (8-hex UUID prefix) if stdout does not contain an existing path.
3. Raises `RuntimeError` if `yt-dlp` exits non-zero or the downloaded `.wav` cannot be located.

---

### `extract_audio(input_path: Path, output_path: Path) -> Path`
Executes `ffmpeg` to extract and normalize audio streams into 16kHz mono PCM WAV format.

**Command Executed**:
```bash
ffmpeg -y -i <input_path> -vn -acodec pcm_s16le -ar 16000 -ac 1 <output_path>
```

**Exceptions**:
- `FileNotFoundError`: Raised immediately if `input_path` does not exist.
- `PermissionError`: Raised when `output_path.parent.mkdir(...)` fails or `ffmpeg` stderr contains `"Permission denied"`.
- `RuntimeError`: Raised if `ensure_ffmpeg()` fails or `ffmpeg` exits with a non-zero return code.

---

## 📖 Public API Reference

| Function | Input Parameters | Return Type | Key Exceptions | Description |
|---|---|---|---|---|
| `ensure_binary` | `binary_name: str` | `None` | `RuntimeError` | Verifies a binary exists in `PATH`. |
| `ensure_ffmpeg` | None | `None` | `RuntimeError` | Verifies `ffmpeg` binary exists in `PATH`. |
| `ensure_yt_dlp` | None | `None` | `RuntimeError` | Verifies `yt-dlp` binary exists in `PATH`. |
| `extract_youtube_id` | `url: str` | `str \| None` | N/A | Extracts 11-character YouTube video ID. |
| `download_youtube_subtitles` | `url: str, language: str = "pt"` | `Path \| None` | `RuntimeError` (missing `yt-dlp`) | Fetches `.srt` subtitles into temp dir, or returns `None` if unavailable. |
| `download_youtube_audio` | `url: str` | `Path` | `RuntimeError` | Downloads YouTube audio to temp WAV via `yt-dlp`. |
| `extract_audio` | `input_path: Path, output_path: Path` | `Path` | `FileNotFoundError`, `PermissionError`, `RuntimeError` | Normalizes input file to 16kHz mono WAV using `ffmpeg`. |
