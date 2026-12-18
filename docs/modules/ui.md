# Module: `src/clerk/ui.py`

The `ui` module centralizes all Rich and Questionary terminal presentation helpers: startup banners, resolved configuration cards, live step spinners, Whisper progress bars, Step 0 healthcheck reports, pipeline completion status cards, Markdown previews, SRT/diff formatters, and interactive error recovery menus.

---

## 🛠️ Key Implementation Details

- **Singleton Consoles**: `get_console()` and `get_err_console()` return shared `rich.console.Console(highlight=False)` singletons for `stdout` and `stderr`.
- **Centisecond Time Formatting (`format_time_hhmmssmm`)**: Converts floating-point seconds into `hh:mm:ss:cs` (`00:02:05:45`) for pipeline status tables and step completion timers.
- **Step 0 Healthcheck Display (`render_healthcheck_report`)**: Prints a single green checkmark line when all checks pass cleanly without warnings (and `verbose=False`); renders a detailed Rich table panel when any check fails, warns, or `--verbose` is enabled.
- **CUDA Missing-Library Recovery Hint**: Inside `prompt_recovery_menu()`, if `"libcublas"` appears in the exception message, `ui.py` prints a yellow hint panel suggesting `uv sync --extra cuda` before showing the Questionary recovery choices (or returning `retry=False` in non-TTY environments).

---

## 📖 UI Functions Reference

| Function | Key Parameters | Return Type | Purpose |
|---|---|---|---|
| `get_console` | None | `Console` | Returns the shared `stdout` Rich `Console` singleton. |
| `get_err_console` | None | `Console` | Returns the shared `stderr` Rich `Console` singleton. |
| `format_time_hhmmssmm` | `seconds: float` | `str` | Formats durations as `hh:mm:ss:cs` (`_format_time_hhmmssmm` alias). |
| `render_startup_banner` | `target, preset, whisper_model, llm_model, device, console=None` | `None` | Prints the `clerk v3.0.0` startup banner panel. |
| `render_config_panel` | `cfg: ResolvedConfig, console=None` | `None` | Displays all resolved configuration options when `--verbose` is set. |
| `render_healthcheck_report` | `report: HealthCheckReport, elapsed_seconds=None, verbose=False, console=None` | `None` | Prints concise or detailed Step 0 preflight check output. |
| `create_transcription_progress` | `console=None` | `Progress` | Builds the styled Rich `Progress` bar consumed by `transcribe.py`. |
| `step_spinner` | `status_text: str, console=None` | `Generator[Callable[[str], None]]` | Context manager displaying a live Rich dots spinner with status updates. |
| `print_step_complete` | `message: str, elapsed=None, console=None` | `None` | Prints a green checkmark line with optional formatted elapsed time. |
| `render_status_summary` | `transcript_path, summary_path, output_dir, metadata, verbose=False, console=None` | `None` | Renders the completion card (paths, models, timings, language, duration, word counts). |
| `render_markdown_preview` | `markdown_content: str, title="Generated Summary", console=None` | `None` | Renders the generated Markdown summary inside a cyan Rich panel. |
| `prompt_recovery_menu` | `error, current_llm, current_whisper, current_compute, current_device, is_interactive=None, console=None` | `tuple[str, str, str, str, bool]` | Shows error panel (+ `libcublas` hint if applicable) and Questionary recovery menu; non-TTY safe. |
| `render_srt_search_results` | `query: str, matches: list[SrtMatchWindow], console=None` | `None` | Renders timestamped SRT search matches in a green/yellow Rich panel. |
| `render_ata_diff` | `old_ata: str, new_ata: str, title="Proposed Ata Changes", console=None` | `None` | Renders a colorized unified diff between current and proposed Ata Markdown. |
