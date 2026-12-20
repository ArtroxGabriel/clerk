# Module: `src/clerk/summarize.py`

The `summarize` module orchestrates transcript guard rails, GPU model auto-detection, smart sentence-boundary chunking, 3-stage Map-Reduce summarization with phonetic entity reconciliation, section parsing, bullet normalization, and backend lifecycle cleanup via [`src/clerk/backends/`](backends.md).

---

## 🎯 Architectural Purpose & 3-Stage Summarization Flow

```mermaid
flowchart TD
    A["Raw Transcript (.srt or text)"] --> B["clean_srt_for_prompt() + is_meaningful_transcript()"]
    B -- "Empty / Noise" --> ERR["Raise ValueError('transcript is empty')"]
    B -- Valid --> C{"words <= max_words_per_chunk (2000)?"}
    C -- Yes --> D["Single-Pass build_summary_prompt() -> backend.generate()"]
    D --> N1["normalize_markdown_bullets()"]
    C -- No --> E["split_transcript_smart()"]
    E --> F["Stage 1 (Map): _process_chunks() -> parse_summary_sections()"]
    F --> G["Stage 2 (Reduce): _consolidate_sections() + normalize_markdown_bullets()"]
    G --> H["Stage 3 (Review): _extract_candidate_entities() + _review_consolidated_summary()"]
    N1 --> I["finally: backend.cleanup() (if cleanup_backend=True)"]
    H --> I
```

---

## 📋 Summary Modes & Section Structure

`get_summary_config(is_video: bool) -> SummaryConfig` returns the canonical headings and primary section name:

| Mode | Config Constant | Primary Section | Ordered Markdown Sections | Output File |
|---|---|---|---|---|
| **Meeting / Ata** (`is_video=False`) | `MEETING_CONFIG` | `Contexto` | `## Contexto`, `## Pauta e discussões`, `## Decisões`, `## Encaminhamentos`, `## Pendências` | `<stem>_ata.md` |
| **Video** (`is_video=True`) | `VIDEO_CONFIG` | `Resumo geral` | `## Resumo geral`, `## Principais tópicos`, `## Momentos importantes`, `## Conclusões ou mensagens finais` | `<stem>_resume.md` |

---

## 🛠️ Key Implementation Methods & Functions

### Guard Rail & Model Strategy Selection
- **Noise / Empty Short-Circuit**: `summarize_transcript()` cleans SRT headers (`clean_srt_for_prompt`) and checks `is_meaningful_transcript(transcript)` before creating any LLM call. Empty, noise-only, or hallucinated transcripts raise `ValueError("transcript is empty")`.
- **GPU Model Auto-Detection Heuristic**: Even when `is_gpu_model=False`, `summarize_transcript()` checks if `model_name.lower()` contains any of `"llama3"`, `"qwen"`, `"gemma"`, `"gpu"`, `"cuda"`, `"4b"`, `"7b"`, or `"8b"`, automatically promoting `is_gpu_model = True` so `GpuPromptStrategy` is used.

---

### `split_transcript_smart(transcript: str, max_words: int = 2000) -> list[str]`
Splits long transcripts without slicing through sentences, clauses, or words (also aliased as `split_transcript_by_words`):
1. Cleans SRT metadata via `clean_srt_for_prompt` and splits lines on sentence boundaries (`(?<=[.!?])\s+`).
2. Accumulates units into chunks up to `max_words` (`DEFAULT_MAX_WORDS_PER_CHUNK = 2000`).
3. If a single unit exceeds `max_words`, splits along clause punctuation (`(?<=[,;:])\s+`), falling back to word-level slicing if a single clause still exceeds `max_words`.

---

### Stage 3 · Phonetic Entity Reconciliation (`_extract_candidate_entities` & `_review_consolidated_summary`)
For multi-chunk transcripts, after Map (`_process_chunks`) and Reduce (`_consolidate_sections`), `summarize_transcript()` runs a third LLM pass to fix ASR spelling drift across names and titles:
1. **`_extract_candidate_entities(text)`**: Strips leading bullet/speaker prefixes, extracts mid-sentence capitalized names and titles (e.g. `Professor(a) ...`, `Dr(a). ...`, or capitalized multi-word names `>= 4` chars) across `{transcript}\n{draft}`, and formats them alphabetically with frequency counts (`- João Silva (4x)`).
2. **`_review_consolidated_summary(...)`**: Calls `prompt_strategy.build_review_prompt(...)` (passing `candidates or draft` inside `<<<DRAFT>>>` plus optional `<<<MEETING_CONTEXT>>>`), parses `variant -> canonical_name` lines (ignoring `NONE` and identity/short `< 3` char variants), and applies case-insensitive whole-word regex replacement (`\b...\b`) across the consolidated draft.

---

### Bullet Formatting & Empty-Section Filtering
- **`normalize_markdown_bullets(text: str) -> str`**: Converts leading `- `, `+ `, or numbered (`1. `) list markers outside `#` headings to `* ` for consistent Ata formatting.
- **`format_empty_fallback(section: str, primary_section: str) -> str`**: Returns `* Nenhum <section> registrado.` for the primary section (`Contexto` / `Resumo geral`), or `* Nenhuma registrada.` for all other sections.
- **`parse_summary_sections(summary: str, is_video: bool = False) -> dict[str, list[str]]`**: Parses section headers and filters out common empty-section boilerplate phrases (`"nenhuma registrada"`, `"nenhum contexto"`, `"não foram registradas decisões"`, `"sem pendências formais"`, `"none registered"`, `"no summary"`, etc.) so placeholder text is never treated as a real item during Stage 2 consolidation.

---

### Backend Communication & Lifecycle (`_call_ollama_generate`, `unload_ollama_model`)
- `summarize_transcript()` resolves `active_backend = backend or get_backend("ollama", model_name=model_name, base_url=base_url, timeout_seconds=timeout_seconds)` (see [`backends.md`](backends.md)) and always calls `active_backend.cleanup()` in `finally:` when `cleanup_backend=True`.
- `_call_ollama_generate(prompt, model_name, base_url, timeout_seconds)` is a thin compatibility wrapper around `OllamaBackend(...).generate(prompt)`.
- `unload_ollama_model(model_name, base_url, timeout_seconds=10.0)` delegates to `OllamaBackend(...).cleanup()` to send `"keep_alive": 0` and close the HTTP client.

---

## 📖 Public API Reference

| Function / Symbol | Input Parameters | Return Type | Description |
|---|---|---|---|
| `get_summary_config` | `is_video: bool` | `SummaryConfig` | Returns `VIDEO_CONFIG` or `MEETING_CONFIG` section definitions. |
| `split_transcript_smart` | `transcript: str, max_words: int = 2000` | `list[str]` | Boundary-aware transcript chunker (`split_transcript_by_words` alias). |
| `parse_summary_sections` | `summary: str, is_video: bool = False` | `dict[str, list[str]]` | Parses markdown section bullets while filtering empty-section boilerplate. |
| `normalize_markdown_bullets` | `text: str` | `str` | Normalizes `-`, `+`, and numbered list markers to `* ` outside headers. |
| `format_empty_fallback` | `section: str, primary_section: str` | `str` | Formats standard empty-section fallback bullet in Portuguese. |
| `unload_ollama_model` | `model_name, base_url, timeout_seconds=10.0` | `None` | Unloads model from Ollama VRAM/RAM (`keep_alive: 0`). |
| `summarize_transcript` | `transcript, model_name=DEFAULT_LLM_MODEL, base_url=None, timeout_seconds=300.0, max_words_per_chunk=2000, language="pt", is_video=False, is_gpu_model=False, custom_prompt=None, custom_consolidation_prompt=None, backend=None, progress_callback=None, meeting_context=None, cleanup_backend=True` | `str` | Main entrypoint for single-pass or 3-stage Map-Reduce transcript summarization. |
