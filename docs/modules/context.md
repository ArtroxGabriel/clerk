# Module: `src/clerk/context.py`

The `context` module manages structured per-meeting context (`MeetingContext`), glossary/context file parsing, Whisper `hotwords` generation, silent LLM prompt context formatting, deterministic find-and-replace across Ata and SRT files, and temporary output consolidation.

---

## 🔄 Context Data Flow

```mermaid
flowchart TD
    A["CLI Flags (--context, --context-file, --glossary)"] --> M["Merge Order: Sidecar -> File -> Inline -> Glossary"]
    S["Existing <stem>_context.json"] --> M
    M --> C["MeetingContext"]
    C --> W["format_whisper_hotwords() -> faster-whisper"]
    C --> P["format_context_block() -> <<<MEETING_CONTEXT>>>"]
    C --> J["save_meeting_context() -> <stem>_context.json"]
    T["Interactive Fix Term (apply_term_replacement)"] -->|"Updates Ata & SRT (.srt.orig backup)"| C
```

---

## 📋 Context Sources & Merge Order

`MeetingContext.merge(other)` produces a new `MeetingContext` combining `self` and `other` (`other` takes precedence on `replacements` keys, `participants` and `glossary` are deduplicated case-insensitively preserving insertion order, and non-duplicate `background` paragraphs are joined with `\n`):

| Priority | Source | Input Format / Mechanism | Fields Populated |
|---|---|---|---|
| 1 | **Existing Sidecar** | `<stem>_context.json` in `output_dir` (loaded automatically via `load_meeting_context()`) | `participants`, `background`, `glossary`, `replacements` |
| 2 | **`--context-file`** | `.json` (sidecar schema), `.md` (optional `## Participantes`/`Participants`, `## Contexto`/`Context`/`Background`, `## Glossário`/`Glossary` headings), or `.txt` (background text) | `participants`, `background`, `glossary`, `replacements` |
| 3 | **`--context`** | Inline string from CLI | `background` |
| 4 | **`--glossary`** | Comma/newline-separated string or path to `.txt`/`.md` file (ignores `#` comments and leading `-`/`*`/`•` bullets) | `glossary` |
| 5 | **Preflight Prompt** | Optional interactive terminal prompt (`cli.py:_prompt_preflight_context`) when `-i` is enabled without CLI context | `participants`, `background`, `glossary` |
| 6 | **TUI Edits (`c` / `f`)** | Saved immediately to `<stem>_context.json` (`ContextModal` or non-regex `apply_term_replacement`) | All fields / `replacements` + `glossary` |

> **Stem Normalization (`_base_stem`)**: `resolve_context_path(anchor_path)` strips trailing `_ata`, `_resume`, or `_transcript` suffixes before appending `_context.json`, ensuring the Ata, SRT, and input media all share the same sidecar path.

---

## 🛠️ Key Implementation Features

### Whisper Hotwords & LLM Context Block
- **`format_whisper_hotwords()`**: Deduplicates `glossary + list(replacements.values()) + participants` and joins them with `", "` for `faster-whisper` `hotwords`.
- **`format_context_block()`**: Renders `Background / Objective`, `Participants`, `Spelling Dictionary` (explicitly marked as internal reference only so the LLM never echoes a glossary bullet), and `Transcription Spelling Fixes` (`wrong -> right`) for injection into `<<<MEETING_CONTEXT>>>`.

### Deterministic Term Replacement (`apply_term_replacement`)
- Applies regex or literal replacement (`case_sensitive: bool = False`, `whole_word: bool = True`, `use_regex: bool = False`) to both `<stem>_ata.md` and companion `.srt`.
- When `srt_matches > 0`, creates a one-time `<srt_name>.orig` backup via `shutil.copy2` if it does not already exist.
- For non-regex replacements where matches are found (`ata_matches > 0 or srt_matches > 0`), records `context.replacements[clean_wrong] = clean_right`, appends `clean_right` to `context.glossary` if not already present (case-insensitive), and persists `context_path` when provided.

### Consolidation Artifact Policy (`--consolidate` / TUI `C`)

| Artifact | Pattern | Action on Consolidate |
|---|---|---|
| **Final Summary** | `<stem>_ata.md` or `<stem>_resume.md` | **Kept** |
| **Transcript** | `<stem>_transcript.srt` (or `.srt`) | **Kept** |
| **Execution Metadata** | `<stem>_metadata.json` | **Kept** |
| **Normalized Audio** | `<stem>_normalized.wav` | **Removed** |
| **SRT Backup** | `<stem>_transcript.srt.orig`, `<stem>.srt.orig`, `<srt_path.name>.orig` | **Removed** |
| **Context Sidecar** | `<stem>_context.json` | **Removed** |

---

## 📖 Public API Reference

| Symbol | Input Parameters | Return Type | Description |
|---|---|---|---|
| `MeetingContext` | `participants, background, glossary, replacements` | `MeetingContext` | Dataclass with `is_empty()`, `to_dict()`, `from_dict()`, `merge()`, `format_context_block()`, `format_whisper_hotwords()`. |
| `parse_csv_items` | `raw: str \| None` | `list[str]` | Splits comma/newline items, strips `#` comments & bullets, and deduplicates preserving order. |
| `parse_glossary_input` | `raw: str \| None` | `list[str]` | Parses inline glossary string or reads a `.txt`/`.md` glossary file path. |
| `resolve_context_path` | `anchor_path: Path` | `Path` | Computes `<base_stem>_context.json` next to `anchor_path`. |
| `load_context_file` | `path: Path` | `MeetingContext` | Loads `.json`, `.md`, or `.txt` context files (`ValueError` on invalid JSON root). |
| `load_meeting_context` | `path: Path` | `MeetingContext` | Safely loads `<stem>_context.json`, returning an empty `MeetingContext` if missing or invalid. |
| `save_meeting_context` | `path: Path, context: MeetingContext` | `Path` | Writes formatted UTF-8 JSON to disk. |
| `replace_term_in_text` | `text, wrong, right, *, case_sensitive=False, whole_word=True, use_regex=False` | `tuple[str, int]` | Performs deterministic replacement and returns `(updated_text, count)`. |
| `preview_term_replacement` | `wrong, right, ata_text, srt_text=None, max_samples=5, *, ...` | `TermReplacementPreview` | Dry-run match counts (`ata_matches`, `srt_matches`, `total_matches`) and sample lines. |
| `apply_term_replacement` | `wrong, right, *, summary_path, srt_path, context, context_path=None, ...` | `TermReplacementResult` | Applies find/replace to `.md` & `.srt`, creates `.srt.orig`, and updates `_context.json`. |
| `find_consolidatable_files` | `anchor_path: Path, srt_path: Path \| None = None` | `list[Path]` | Lists existing temporary/backup artifacts eligible for removal. |
| `consolidate_outputs` | `anchor_path: Path, srt_path: Path \| None = None` | `list[Path]` | Deletes temporary/backup artifacts while preserving `.md`, `_metadata.json`, and `.srt`. |
