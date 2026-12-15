# Modules: `src/clerk/interactive.py`, `src/clerk/tui.py`, `src/clerk/context.py` & `src/clerk/srt_search.py`

> **Experimental Feature**: Interactive Ata refinement is gated behind the `--experimental` CLI flag (`uv run clerk <target> --experimental -i` or `uv run clerk <file>_ata.md --experimental`).

These modules power **Clerk v3.0's full-screen Textual TUI** and structured context/glossary workflow. Instead of fragile free-form chat editing, interactive refinement combines **100%-deterministic Python operations** (term find/replace and context persistence) with **scoped single-section LLM refinement** and **full re-summarization** using the same local Ollama model.

---

## 🎯 Architectural Overview

- **Context Sidecar (`src/clerk/context.py`)**: Stores per-meeting `participants`, `background`, `glossary`, and `replacements` in `<stem>_context.json`. Accepts reusable `.json`, `.md`, or `.txt` files via `--context-file`, inline text via `--context`, and comma/newline-separated terms via `--glossary`.
- **Deterministic Term Replacement (`apply_term_replacement`)**: Case-insensitive whole-word find/replace across both `<stem>_ata.md` and `<stem>_transcript.srt` with live match preview. Automatically saves a one-time `<stem>_transcript.srt.orig` backup before the first transcript edit.
- **Scoped Single-Section Refinement (`refine_single_section`)**: Sends **only** the selected section's current bullets + `<<<MEETING_CONTEXT>>>` + relevant timestamped SRT excerpts (`srt_search.py`) + user instruction to Ollama `/api/generate`. Python stitches only that section back into the Ata (`replace_ata_section`), guaranteeing untouched sections can never be dropped or corrupted.
- **Full-Screen Textual TUI (`src/clerk/tui.py`)**: Alternate-screen `ClerkRefineApp` with live scrollable Markdown preview, context sidebar, modal dialogs, unified diff confirmation, and an Undo stack that restores both `.md` and `.srt` on disk. Works with or without a companion `.srt` file.

---

## 🔍 SRT Search Engine (`src/clerk/srt_search.py`)

1. **Line-Number Lookup (`find_matching_lines`)**: Uses `rg -n -i --no-heading` when available, falling back to `grep -n -i -E`, and finally pure Python `re.search`.
2. **Block Windowing (`search_srt_file`)**: Maps matched lines to `SrtBlock` objects and merges `±1` neighboring subtitle blocks into `SrtMatchWindow` citations (`[HH:MM:SS -> HH:MM:SS] text`).

---

## ⌨️ TUI Keybindings

| Key | Action | Works without `.srt`? |
|---|---|---|
| `j` / `k` / `Ctrl+d` / `Ctrl+u` / `g` / `G` | Vim-compatible scrolling (line, half-page, top/bottom) | Yes |
| `f` | Deterministic Find & Replace (`Kubernets -> Kubernetes`) with **Match Case**, **Whole Word**, and **Regex** toggles + live preview | Yes (updates `.md` & context) |
| `c` | Edit participants, meeting background, and glossary | Yes |
| `C` | Consolidate outputs — remove temp/backup files (`.wav`, `.srt.orig`, `_context.json`), keeping only `.md`, `_metadata.json`, and `.srt` | Yes |
| `r` | Scoped single-section LLM refinement with diff confirmation | Yes (uses section + context) |
| `R` | Re-generate full Ata from `.srt` + updated context with diff confirmation | Requires `.srt` |
| `s` / `/` | Search SRT transcript via `rg` / `grep` | Requires `.srt` |
| `d` | View unified diff of all changes since session start | Yes |
| `u` | Undo last change (restores `.md` and `.srt` if modified) | Yes |
| `q` | Quit TUI and unload Ollama model | Yes |
