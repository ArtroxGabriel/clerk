# Modules: `src/clerk/interactive.py`, `rust/src/tui/` & `src/clerk/srt_search.py`

> **Main Workflow**: Interactive Ata refinement is launched directly via `-i` / `--interactive` (`uv run clerk <target> -i`) or by passing any `.md` target (`uv run clerk <file>_ata.md`).

These modules power **Clerk's full-screen native Rust `ratatui` + `crossterm` TUI** (`clerk._core.run_tui`) and `.srt`-grounded refinement workflow. Instead of fragile free-form chat rewriting, interactive mode combines **100%-deterministic operations** (term find/replace and context persistence in [`context.py`](context.md), plus in-process Rust SRT search and inline word-level Myers diffs) with **scoped single-section LLM refinement** and **full re-summarization** using the same local Ollama backend.

---

## 🔄 Scoped Single-Section Refinement (`r`) Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant TUI as "ratatui TUI (rust/src/tui/)"
    participant INT as "interactive.py"
    participant SRT as "srt_search.py"
    participant LLM as "OllamaBackend"

    User->>TUI: Press "r" & select section + instruction
    TUI->>TUI: Set _busy = True & launch @work(thread=True)
    TUI->>INT: refine_single_section(section, instruction, current_ata, ...)
    INT->>SRT: search_srt_file(srt_path, extract_search_keywords(instruction))
    SRT-->>INT: Timestamped SrtMatchWindow excerpts
    INT->>INT: build_section_refinement_prompt() (small vs GPU rules)
    INT->>LLM: backend.generate(prompt)
    LLM-->>INT: Updated bullet lines
    INT->>INT: _parse_bullet_lines() & replace_ata_section()
    INT-->>TUI: SectionRefinementResult
    TUI->>User: Push DiffConfirmModal (Accept & Save / Discard)
    User-->>TUI: Accept & Save
    TUI->>TUI: Push UndoSnapshot & write updated .md
```

---

## 🎯 Architectural Overview

- **Context Sidecar & Term Fixes ([`src/clerk/context.py`](context.md))**:
  - `apply_term_replacement()` supports `case_sensitive: bool = False`, `whole_word: bool = True`, and `use_regex: bool = False` across both `<stem>_ata.md` and the companion `.srt`.
  - Saves a one-time `<srt_name>.orig` backup on the first SRT modification.
  - When `ata_matches > 0 or srt_matches > 0` and `use_regex=False`, records `context.replacements[wrong] = right`, appends `right` to `context.glossary` if missing, and saves `<stem>_context.json`.
  - See [`context.md`](context.md) for the full `MeetingContext` schema, merge rules, and `--consolidate` policy.
- **Scoped Single-Section Refinement (`interactive.py:refine_single_section`)**:
  - Extracts search keywords (`extract_search_keywords()`), queries the companion `.srt` (`search_srt_file()`), and builds a tightly scoped prompt (`build_section_refinement_prompt()`) containing `<<<MEETING_CONTEXT>>>`, `<<<CURRENT_SECTION>>>`, optional `<<<SRT_EXCERPTS>>>`, and `<<<INSTRUCTION>>>`.
  - Adapts prompt instructions via `is_small_cpu_model(model_name, is_gpu)` (detects small CPU models when `is_gpu=False` and none of `llama3`, `qwen`, `gemma`, `gpu`, `cuda`, `4b`, `7b`, `8b`, `14b`, `32b` match).
  - Parses bullet output (`_parse_bullet_lines()`) and stitches **only** the selected section back via `replace_ata_section()`, guaranteeing untouched sections cannot be dropped or altered.
- **Full-Screen Native Rust TUI (`rust/src/tui/` via `clerk._core.run_tui`)**:
  - Requires a live interactive TTY (`sys.stdin.isatty() and sys.stdout.isatty()`); otherwise `run_interactive_session()` raises `RuntimeError`.
  - Renders in alternate-screen raw mode via `crossterm` with a RAII `TerminalGuard` that guarantees terminal restoration on exit or panic, and highlights changed words inline in unified diffs (`similar::TextDiff::from_words`).
  - Runs LLM calls (`refine_single_section`, `regenerate_ata_with_context`) in background worker threads (`@work(thread=True)`) protected by an instance `_busy` guard so concurrent mutations are blocked while an inference request is in flight.
  - `UndoSnapshot` captures `(ata_text, srt_text, description, context_data)` so pressing `u` restores `.md`, `.srt` (if modified), and `<stem>_context.json` (if modified).
  - `run_interactive_session()` guarantees `active_backend.cleanup()` runs in `finally:` on exit.

---

## 🔍 Companion `.srt` Discovery Order (`resolve_companion_srt`)

When opening an existing `.md` summary (or running `cli.py` post-pipeline without an explicit `--srt`), `resolve_companion_srt(summary_path, explicit_srt=None)` resolves the companion `.srt` in this exact order:

| Priority | Source Checked | Notes |
|---|---|---|
| 1 | `explicit_srt` (`--srt`) | Returned immediately if provided and exists on disk. |
| 2 | `<base_stem>_metadata.json` -> `output_files.transcript_path` | Strips `_ata` / `_resume` from `summary_path.stem` and checks the recorded transcript path if it exists. |
| 3 | `<parent>/<base_stem>_transcript.srt` | Standard clerk transcript naming convention. |
| 4 | `<parent>/<base_stem>.srt` | Bare stem fallback; if none exist, logs a warning and returns `None` (Ata-only mode). |

---

## 🔍 SRT Search Engine (`src/clerk/srt_search.py`)

1. **Keyword Extraction (`extract_search_keywords(user_message, max_keywords=8)`)**: Tokenizes words `>= 3` characters, drops Portuguese/English `STOPWORDS` (e.g. `que`, `sobre`, `adicione`, `falou`, `the`, `for`), and prioritizes capitalized/numeric tokens ahead of regular terms up to `max_keywords`.
2. **Line-Number Lookup (`find_matching_lines(srt_path, pattern)`)**: Runs a single-pass, case-insensitive native Rust regex search (`clerk._core` / `rust/src/srt.rs`), automatically falling back to literal escaped matching on invalid regex patterns.
3. **Block Parsing & Windowing (`parse_srt_blocks`, `search_srt_file`)**: Parses `.srt` blocks into line-indexed `SrtBlock` objects, expands each hit by `±window` neighboring blocks (`window=1`), merges overlapping/adjacent intervals, ranks windows by query term frequency, and returns up to `max_results=6` `SrtMatchWindow` citations (`[HH:MM:SS -> HH:MM:SS] text`).

---

## 🪟 TUI Modal Screens (`rust/src/tui/`)

| Modal Class | Trigger Key | Result Type | Purpose |
|---|---|---|---|
| `FixTermModal` | `f` | `TermReplacementRequest \| None` | Deterministic Find & Replace across `.md` & `.srt` with **Match Case (`Aa`)**, **Whole Word (`\b`)**, and **Regex (`.*`)** checkboxes + live match preview. |
| `ContextModal` | `c` | `MeetingContext \| None` | Edit `participants`, `background`, and `glossary`; persists immediately to `<stem>_context.json`. |
| `RefineSectionModal` | `r` | `tuple[str, str] \| None` | Pick a single Ata/Video section and enter a refinement instruction. |
| `DiffConfirmModal` | `r`, `R`, `d` | `bool` | Displays colored unified diff with Vim scrolling (`j`/`k`/`Ctrl+d`/`Ctrl+u`/`g`/`G`). Uses **Accept & Save / Discard** for LLM proposals or **Close** for session diff (`d`). |
| `SearchSrtModal` | `s` / `/` | `None` | Interactive native Rust (`clerk._core`) search over companion `.srt` with Vim-scrollable timestamped citations. |
| `ConsolidateModal` | `C` | `bool` | Lists removable temp/backup files with sizes & total freed bytes before deleting them. |

---

## ⌨️ TUI Keybindings

| Key | Action | Works without `.srt`? |
|---|---|---|
| `j` / `k` / `Ctrl+d` / `Ctrl+u` / `g` / `G` | Vim-compatible scrolling (line, half-page, top/bottom) | Yes |
| `f` | Deterministic Find & Replace with Match Case, Whole Word, and Regex toggles + live preview | Yes (updates `.md` & context) |
| `c` | Edit participants, meeting background, and glossary | Yes |
| `C` | Consolidate outputs — remove `.wav`, `.srt.orig`, `_context.json` after confirmation | Yes |
| `r` | Scoped single-section LLM refinement with diff confirmation | Yes (uses section + context) |
| `R` | Re-generate full Ata from `.srt` + updated context with diff confirmation | Requires `.srt` |
| `s` / `/` | Search SRT transcript via native Rust engine (`clerk._core`) | Requires `.srt` |
| `d` | View unified diff of all changes since session start | Yes |
| `u` | Undo last change (restores `.md`, `.srt`, and `_context.json` when applicable) | Yes |
| `q` | Quit TUI and unload Ollama model (`cleanup()`) | Yes |

---

## 📖 Public API Reference

### `src/clerk/interactive.py`

| Symbol | Key Parameters | Return Type | Description |
|---|---|---|---|
| `SectionRefinementResult` | `section_name, updated_ata, changed, srt_matches=()` | `SectionRefinementResult` | Immutable result from `refine_single_section()`. |
| `is_small_cpu_model` | `model_name: str, is_gpu: bool = False` | `bool` | Returns `True` for small CPU-tier LLM models lacking GPU-tier hints. |
| `resolve_companion_srt` | `summary_path: Path, explicit_srt: Path \| None = None` | `Path \| None` | Discovers companion `.srt` via explicit flag, `_metadata.json`, or filename conventions. |
| `replace_ata_section` | `current_ata, section_name, new_bullets, is_video=False` | `str` | Replaces only `section_name` while preserving all other sections. |
| `build_section_refinement_prompt` | `section_name, current_bullets, instruction, *, language, context_block=None, srt_matches=None, is_small_model=False` | `str` | Builds scoped prompt with `<<<MEETING_CONTEXT>>>`, `<<<CURRENT_SECTION>>>`, `<<<SRT_EXCERPTS>>>`, and `<<<INSTRUCTION>>>`. |
| `refine_single_section` | `section_name, instruction, current_ata, *, srt_path, context, backend, language="pt", is_video=False, is_gpu=False, llm_model=DEFAULT_LLM_MODEL` | `SectionRefinementResult` | Searches SRT, generates refined bullets for one section, and stitches back into Ata. |
| `regenerate_ata_with_context` | `srt_path, context, *, llm_model=DEFAULT_LLM_MODEL, language="pt", is_video=False, is_gpu=False, backend=None` | `str` | Re-runs full `summarize_transcript()` using updated SRT and `MeetingContext`. |
| `build_unified_diff` | `old_text: str, new_text: str, filename: str = "ata.md"` | `str` | Generates unified diff between current and proposed Ata versions. |
| `run_interactive_session` | `summary_path, srt_path, llm_model=DEFAULT_LLM_MODEL, language="pt", is_video=False, is_gpu=False, backend=None, initial_context=None` | `None` | Merges context, verifies TTY, wires callbacks into `clerk._core.run_tui`, and cleans up backend. |

### `src/clerk/srt_search.py`

| Symbol | Key Parameters | Return Type | Description |
|---|---|---|---|
| `SrtBlock` | `index, start_time, end_time, start_line, end_line, text` | `SrtBlock` | Parsed subtitle block with 1-based file line bounds. |
| `SrtMatchWindow` | `start_time, end_time, text, matched_indices` | `SrtMatchWindow` | Merged subtitle window with `format_citation()` (`[HH:MM:SS -> HH:MM:SS] text`). |
| `parse_srt_blocks` | `srt_content: str` | `list[SrtBlock]` | Parses raw `.srt` text into `SrtBlock` objects. |
| `find_matching_lines` | `srt_path: Path, pattern: str` | `set[int]` | Finds matching 1-based line numbers using the native Rust engine (`clerk._core`). |
| `search_srt_file` | `srt_path: Path, query: str, *, window: int = 1, max_results: int = 6` | `list[SrtMatchWindow]` | Searches SRT and returns top-ranked merged context windows. |
| `extract_search_keywords` | `user_message: str, max_keywords: int = 8` | `str` | Extracts prioritized search keywords while filtering `STOPWORDS`. |
