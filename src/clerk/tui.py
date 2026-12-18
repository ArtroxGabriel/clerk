from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

from rich.markup import escape as escape_markup
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.theme import BUILTIN_THEMES
from textual.widgets import Button, Checkbox, Footer, Header, Input, Label, Markdown, Select, Static, TextArea

from .backends import DEFAULT_LLM_MODEL, LLMBackend, get_backend
from .context import (
    MeetingContext,
    apply_term_replacement,
    consolidate_outputs,
    find_consolidatable_files,
    parse_csv_items,
    preview_term_replacement,
    save_meeting_context,
)
from .interactive import (
    build_unified_diff,
    is_small_cpu_model,
    refine_single_section,
    regenerate_ata_with_context,
)
from .srt_search import search_srt_file
from .summarize import get_summary_config

logger = logging.getLogger(__name__)


CLERK_ANSI_THEME = replace(
    BUILTIN_THEMES["ansi-dark"],
    name="clerk-ansi",
    primary="ansi_magenta",
    secondary="ansi_cyan",
    accent="ansi_magenta",
)


def _scroll_container_vim(container: VerticalScroll, action: str) -> None:
    """Applies Vim-compatible vertical scroll motions to a Textual VerticalScroll widget."""
    half_page = max(1, container.size.height // 2)
    if action == "down":
        container.scroll_relative(y=1, animate=False)
    elif action == "up":
        container.scroll_relative(y=-1, animate=False)
    elif action == "half_down":
        container.scroll_relative(y=half_page, animate=False)
    elif action == "half_up":
        container.scroll_relative(y=-half_page, animate=False)
    elif action == "top":
        container.scroll_home(animate=False)
    elif action == "bottom":
        container.scroll_end(animate=False)


@dataclass(frozen=True)
class UndoSnapshot:
    """Captures Ata, optional SRT, and optional MeetingContext state prior to a mutation."""

    ata_text: str
    srt_text: str | None
    description: str
    context_data: dict[str, Any] | None = None


def _render_colored_diff(diff_text: str) -> Text:
    if not diff_text.strip():
        return Text("No differences.", style="dim")
    rendered = Text()
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---")):
            rendered.append(line + "\n", style="bold cyan")
        elif line.startswith("@@"):
            rendered.append(line + "\n", style="magenta")
        elif line.startswith("+"):
            rendered.append(line + "\n", style="green")
        elif line.startswith("-"):
            rendered.append(line + "\n", style="red")
        else:
            rendered.append(line + "\n")
    return rendered


@dataclass(frozen=True)
class TermReplacementRequest:
    """User-submitted Find & Replace query and editor-style match flags."""

    wrong: str
    right: str
    case_sensitive: bool = False
    whole_word: bool = True
    use_regex: bool = False


class FixTermModal(ModalScreen[TermReplacementRequest | None]):
    """Modal dialog for deterministic find/replace across Ata and SRT with live match preview."""

    DEFAULT_CSS = """
    FixTermModal {
        align: center middle;
    }
    #fix-dialog {
        width: 78;
        height: auto;
        max-height: 95%;
        border: round $accent;
        background: $surface;
        padding: 0 2;
    }
    #fix-options {
        height: auto;
        margin-top: 0;
    }
    #fix-options Checkbox {
        margin-right: 2;
        background: ansi_default;
        border: none;
        padding: 0 1 0 0;
    }
    #fix-preview {
        margin-top: 0;
        padding: 0 1;
        border: solid $panel;
        height: auto;
        max-height: 4;
    }
    .modal-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    .modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, ata_text: str, srt_text: str | None) -> None:
        super().__init__()
        self._ata_text = ata_text
        self._srt_text = srt_text

    def compose(self) -> ComposeResult:
        with Vertical(id="fix-dialog"):
            yield Label("[bold cyan]Find & Replace (Deterministic across Ata & SRT)[/bold cyan]")
            yield Label("Find (e.g. Kubernets or \\bK8s\\b):")
            yield Input(placeholder="Kubernets", id="wrong-term")
            yield Label("Replace with (e.g. Kubernetes):")
            yield Input(placeholder="Kubernetes", id="right-term")
            with Horizontal(id="fix-options"):
                yield Checkbox("Match Case (Aa)", value=False, id="opt-case")
                yield Checkbox("Whole Word (\\b)", value=True, id="opt-word")
                yield Checkbox("Regex (.*)", value=False, id="opt-regex")
            yield Static("Type find and replace terms to preview exact matches.", id="fix-preview")
            with Horizontal(classes="modal-buttons"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Apply Replacement", variant="primary", id="apply-btn")

    def _read_request(self) -> TermReplacementRequest:
        use_regex = self.query_one("#opt-regex", Checkbox).value
        raw_wrong = self.query_one("#wrong-term", Input).value
        raw_right = self.query_one("#right-term", Input).value
        return TermReplacementRequest(
            wrong=raw_wrong if use_regex else raw_wrong.strip(),
            right=raw_right if use_regex else raw_right.strip(),
            case_sensitive=self.query_one("#opt-case", Checkbox).value,
            whole_word=self.query_one("#opt-word", Checkbox).value,
            use_regex=use_regex,
        )

    def _update_preview(self) -> None:
        req = self._read_request()
        preview_widget = self.query_one("#fix-preview", Static)
        if not req.wrong or not req.right:
            preview_widget.update("Type both find and replace terms to preview matches.")
            return
        try:
            preview = preview_term_replacement(
                req.wrong,
                req.right,
                self._ata_text,
                self._srt_text,
                case_sensitive=req.case_sensitive,
                whole_word=req.whole_word,
                use_regex=req.use_regex,
            )
        except re.error as exc:
            preview_widget.update(f"[red]Invalid regex:[/red] {escape_markup(str(exc))}")
            return
        lines = [f"Matches -> Ata: {preview.ata_matches} | SRT: {preview.srt_matches} (Total: {preview.total_matches})"]
        lines.extend(escape_markup(line) for line in preview.sample_lines)
        preview_widget.update("\n".join(lines))

    @on(Input.Changed)
    def _on_input_changed(self, _event: Input.Changed) -> None:
        self._update_preview()

    @on(Checkbox.Changed)
    def _on_checkbox_changed(self, _event: Checkbox.Changed) -> None:
        self._update_preview()

    @on(Button.Pressed, "#apply-btn")
    def _on_apply(self) -> None:
        req = self._read_request()
        if not req.wrong or not req.right or (not req.use_regex and req.wrong == req.right):
            self.query_one("#fix-preview", Static).update("[yellow]Enter two different non-empty terms.[/yellow]")
            return
        if req.use_regex:
            try:
                preview_term_replacement(
                    req.wrong,
                    req.right,
                    self._ata_text,
                    self._srt_text,
                    case_sensitive=req.case_sensitive,
                    whole_word=req.whole_word,
                    use_regex=True,
                )
            except re.error as exc:
                self.query_one("#fix-preview", Static).update(f"[red]Invalid regex:[/red] {escape_markup(str(exc))}")
                return
        self.dismiss(req)

    @on(Button.Pressed, "#cancel-btn")
    def action_cancel(self) -> None:
        self.dismiss(None)


class ContextModal(ModalScreen[MeetingContext | None]):
    """Modal dialog for editing meeting participants, background, and glossary."""

    DEFAULT_CSS = """
    ContextModal {
        align: center middle;
    }
    #context-dialog {
        width: 78;
        height: auto;
        max-height: 92%;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #ctx-background {
        height: 5;
        margin-bottom: 1;
    }
    .modal-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    .modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, context: MeetingContext) -> None:
        super().__init__()
        self._meeting_context = context

    def compose(self) -> ComposeResult:
        with Vertical(id="context-dialog"):
            yield Label("[bold cyan]Edit Meeting Context & Glossary[/bold cyan]")
            yield Label("Participants (comma-separated):")
            yield Input(value=", ".join(self._meeting_context.participants), placeholder="Ana Lima, Carlos Souza", id="ctx-participants")
            yield Label("Meeting background / objective (facts known to attendees):")
            yield TextArea(self._meeting_context.background, id="ctx-background")
            yield Label("Glossary / domain terms (comma-separated, e.g. Kubernetes, SLA, LGPD):")
            yield Input(value=", ".join(self._meeting_context.glossary), placeholder="Kubernetes, PostgreSQL, LGPD", id="ctx-glossary")
            with Horizontal(classes="modal-buttons"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Save Context", variant="primary", id="save-btn")

    @on(Button.Pressed, "#save-btn")
    def _on_save(self) -> None:
        participants = parse_csv_items(self.query_one("#ctx-participants", Input).value)
        background = self.query_one("#ctx-background", TextArea).text.strip()
        glossary = parse_csv_items(self.query_one("#ctx-glossary", Input).value)
        updated = MeetingContext(
            participants=participants,
            background=background,
            glossary=glossary,
            replacements=dict(self._meeting_context.replacements),
        )
        self.dismiss(updated)

    @on(Button.Pressed, "#cancel-btn")
    def action_cancel(self) -> None:
        self.dismiss(None)


class RefineSectionModal(ModalScreen[tuple[str, str] | None]):
    """Modal dialog for selecting a single Ata section and providing a refinement instruction."""

    DEFAULT_CSS = """
    RefineSectionModal {
        align: center middle;
    }
    #refine-dialog {
        width: 78;
        height: auto;
        max-height: 90%;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #refine-instruction {
        height: 5;
        margin-top: 1;
    }
    .modal-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    .modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, sections: list[str]) -> None:
        super().__init__()
        self._sections = sections

    def compose(self) -> ComposeResult:
        options = [(sec, sec) for sec in self._sections]
        with Vertical(id="refine-dialog"):
            yield Label("[bold cyan]Refine a Single Section[/bold cyan]")
            yield Label("Choose section to update (other sections remain untouched):")
            yield Select(options, value=self._sections[0], allow_blank=False, id="section-select")
            yield Label("What is missing or needs to be updated in this section?")
            yield TextArea("", id="refine-instruction")
            with Horizontal(classes="modal-buttons"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Generate Proposal", variant="primary", id="refine-btn")

    @on(Button.Pressed, "#refine-btn")
    def _on_refine(self) -> None:
        section_val = self.query_one("#section-select", Select).value
        instruction = self.query_one("#refine-instruction", TextArea).text.strip()
        if not isinstance(section_val, str) or not instruction:
            return
        self.dismiss((section_val, instruction))

    @on(Button.Pressed, "#cancel-btn")
    def action_cancel(self) -> None:
        self.dismiss(None)


class DiffConfirmModal(ModalScreen[bool]):
    """Modal dialog showing a colored unified diff with Accept/Discard or Close buttons."""

    DEFAULT_CSS = """
    DiffConfirmModal {
        align: center middle;
    }
    #diff-dialog {
        width: 90%;
        height: 85%;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #diff-scroll {
        height: 1fr;
        border: solid $panel;
        padding: 1;
        margin-top: 1;
    }
    .modal-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    .modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "discard", "Close"),
        Binding("j", "vim_down", "Down", show=False),
        Binding("k", "vim_up", "Up", show=False),
        Binding("ctrl+d", "vim_half_down", "Half Down", show=False),
        Binding("ctrl+u", "vim_half_up", "Half Up", show=False),
        Binding("g", "vim_top", "Top", show=False),
        Binding("G", "vim_bottom", "Bottom", show=False),
    ]

    def __init__(self, title: str, diff_text: str, confirm_mode: bool = True) -> None:
        super().__init__()
        self._title = title
        self._diff_text = diff_text
        self._confirm_mode = confirm_mode

    def compose(self) -> ComposeResult:
        with Vertical(id="diff-dialog"):
            yield Label(f"[bold cyan]{escape_markup(self._title)}[/bold cyan]")
            with VerticalScroll(id="diff-scroll"):
                yield Static(_render_colored_diff(self._diff_text), id="diff-body")
            with Horizontal(classes="modal-buttons"):
                if self._confirm_mode:
                    yield Button("Discard", id="discard-btn")
                    yield Button("Accept & Save", variant="success", id="accept-btn")
                else:
                    yield Button("Close", variant="primary", id="discard-btn")

    def action_vim_down(self) -> None:
        _scroll_container_vim(self.query_one("#diff-scroll", VerticalScroll), "down")

    def action_vim_up(self) -> None:
        _scroll_container_vim(self.query_one("#diff-scroll", VerticalScroll), "up")

    def action_vim_half_down(self) -> None:
        _scroll_container_vim(self.query_one("#diff-scroll", VerticalScroll), "half_down")

    def action_vim_half_up(self) -> None:
        _scroll_container_vim(self.query_one("#diff-scroll", VerticalScroll), "half_up")

    def action_vim_top(self) -> None:
        _scroll_container_vim(self.query_one("#diff-scroll", VerticalScroll), "top")

    def action_vim_bottom(self) -> None:
        _scroll_container_vim(self.query_one("#diff-scroll", VerticalScroll), "bottom")

    @on(Button.Pressed, "#accept-btn")
    def _on_accept(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#discard-btn")
    def action_discard(self) -> None:
        self.dismiss(False)


class SearchSrtModal(ModalScreen[None]):
    """Modal dialog for fast rg/grep timestamped SRT transcript search."""

    DEFAULT_CSS = """
    SearchSrtModal {
        align: center middle;
    }
    #search-dialog {
        width: 88%;
        height: 80%;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #search-results-scroll {
        height: 1fr;
        border: solid $panel;
        padding: 1;
        margin-top: 1;
    }
    .modal-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "close", "Close"),
        Binding("j", "vim_down", "Down", show=False),
        Binding("k", "vim_up", "Up", show=False),
        Binding("ctrl+d", "vim_half_down", "Half Down", show=False),
        Binding("ctrl+u", "vim_half_up", "Half Up", show=False),
        Binding("g", "vim_top", "Top", show=False),
        Binding("G", "vim_bottom", "Bottom", show=False),
        Binding("/", "focus_search", "Search", show=False),
    ]

    def __init__(self, srt_path: Path | None) -> None:
        super().__init__()
        self._srt_path = srt_path

    def compose(self) -> ComposeResult:
        with Vertical(id="search-dialog"):
            yield Label("[bold cyan]Search SRT Transcript[/bold cyan]")
            yield Input(placeholder="Enter keywords and press Enter...", id="search-input")
            with VerticalScroll(id="search-results-scroll"):
                initial = (
                    "Type keywords and press Enter to search timestamped SRT quotes."
                    if (self._srt_path and self._srt_path.exists())
                    else "No companion .srt file available for search."
                )
                yield Static(initial, id="search-results", markup=False)
            with Horizontal(classes="modal-buttons"):
                yield Button("Close", variant="primary", id="close-btn")

    def action_focus_search(self) -> None:
        self.query_one("#search-input", Input).focus()

    def action_vim_down(self) -> None:
        _scroll_container_vim(self.query_one("#search-results-scroll", VerticalScroll), "down")

    def action_vim_up(self) -> None:
        _scroll_container_vim(self.query_one("#search-results-scroll", VerticalScroll), "up")

    def action_vim_half_down(self) -> None:
        _scroll_container_vim(self.query_one("#search-results-scroll", VerticalScroll), "half_down")

    def action_vim_half_up(self) -> None:
        _scroll_container_vim(self.query_one("#search-results-scroll", VerticalScroll), "half_up")

    def action_vim_top(self) -> None:
        _scroll_container_vim(self.query_one("#search-results-scroll", VerticalScroll), "top")

    def action_vim_bottom(self) -> None:
        _scroll_container_vim(self.query_one("#search-results-scroll", VerticalScroll), "bottom")

    @on(Input.Submitted, "#search-input")
    def _on_search(self, event: Input.Submitted) -> None:
        results_widget = self.query_one("#search-results", Static)
        query = event.value.strip()
        if not self._srt_path or not self._srt_path.exists():
            results_widget.update("No companion .srt file available for search.")
            return
        if not query:
            results_widget.update("Enter keywords to search.")
            return
        matches = search_srt_file(self._srt_path, query)
        if not matches:
            results_widget.update(f"No SRT matches found for '{query}'.")
            return
        results_widget.update("\n\n".join(win.format_citation() for win in matches))

    @on(Button.Pressed, "#close-btn")
    def action_close(self) -> None:
        self.dismiss(None)


def _format_file_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{size_bytes / 1024:.1f} KB"


class RegenerateConfirmModal(ModalScreen[bool]):
    """Confirmation modal before launching a full LLM re-generation."""

    DEFAULT_CSS = """
    RegenerateConfirmModal {
        align: center middle;
    }
    #regenerate-dialog {
        width: 72;
        height: auto;
        border: round $warning;
        background: $surface;
        padding: 1 2;
    }
    .modal-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    .modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, llm_model: str, srt_name: str, *, is_video: bool = False) -> None:
        super().__init__()
        self._llm_model = llm_model
        self._srt_name = srt_name
        self._is_video = is_video

    def compose(self) -> ComposeResult:
        doc_label = "summary" if self._is_video else "Ata"
        with Vertical(id="regenerate-dialog"):
            yield Label(f"[bold yellow]Re-generate Full {doc_label}[/bold yellow]")
            yield Label(
                f"Run full re-generation from [bold]{self._srt_name}[/bold] using [cyan]{self._llm_model}[/cyan] "
                "with your current context and glossary?"
            )
            yield Label("[dim]You will review the unified diff before anything is saved.[/dim]")
            with Horizontal(classes="modal-buttons"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Re-generate", variant="warning", id="confirm-regenerate-btn")

    @on(Button.Pressed, "#confirm-regenerate-btn")
    def _on_confirm(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#cancel-btn")
    def action_cancel(self) -> None:
        self.dismiss(False)


class ConsolidateModal(ModalScreen[bool]):
    """Confirmation modal listing temporary/backup files to remove while keeping core deliverables."""

    DEFAULT_CSS = """
    ConsolidateModal {
        align: center middle;
    }
    #consolidate-dialog {
        width: 76;
        height: auto;
        max-height: 85%;
        border: round $warning;
        background: $surface;
        padding: 1 2;
    }
    #consolidate-list {
        margin-top: 1;
        padding: 0 1;
        border: solid $panel;
        height: auto;
        max-height: 8;
    }
    .modal-buttons {
        margin-top: 1;
        height: auto;
        align-horizontal: right;
    }
    .modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, targets: list[Path]) -> None:
        super().__init__()
        self._targets = targets

    def compose(self) -> ComposeResult:
        total_bytes = sum(p.stat().st_size for p in self._targets if p.exists())
        file_lines = "\n".join(
            f"• {p.name} ({_format_file_size(p.stat().st_size)})" for p in self._targets if p.exists()
        )
        with Vertical(id="consolidate-dialog"):
            yield Label("[bold yellow]Consolidate Output Files[/bold yellow]")
            yield Label(
                "Remove temporary/backup files below? "
                "[green]Kept: .md summary, _metadata.json, and .srt transcript.[/green]"
            )
            yield Static(f"{file_lines}\n\nTotal to free: {_format_file_size(total_bytes)}", id="consolidate-list", markup=False)
            with Horizontal(classes="modal-buttons"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Consolidate", variant="warning", id="confirm-consolidate-btn")

    @on(Button.Pressed, "#confirm-consolidate-btn")
    def _on_confirm(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#cancel-btn")
    def action_cancel(self) -> None:
        self.dismiss(False)


class ClerkRefineApp(App[None]):
    """Full-screen alternate-screen Textual TUI for refining generated Atas."""

    TITLE = "clerk — Interactive Ata Refinement"
    CSS = """
    Screen {
        layout: vertical;
        background: ansi_default;
    }
    Header {
        background: ansi_default;
        color: ansi_magenta;
    }
    Footer {
        background: ansi_default;
    }
    #main-body {
        height: 1fr;
    }
    #ata-scroll {
        width: 3fr;
        border: round $primary;
        padding: 1 2;
        background: ansi_default;
    }
    #ata-markdown {
        background: ansi_default;
    }
    #sidebar {
        width: 1fr;
        min-width: 30;
        border: round $secondary;
        padding: 1 2;
        background: ansi_default;
    }
    #status-banner {
        margin-top: 1;
        padding: 1;
        border: round $accent;
        background: ansi_default;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("j", "vim_down", "Down", show=False),
        Binding("k", "vim_up", "Up", show=False),
        Binding("ctrl+d", "vim_half_down", "Half Down", show=False),
        Binding("ctrl+u", "vim_half_up", "Half Up", show=False),
        Binding("g", "vim_top", "Top", show=False),
        Binding("G", "vim_bottom", "Bottom", show=False),
        Binding("f", "fix_term", "Fix Term"),
        Binding("c", "edit_context", "Context"),
        Binding("C", "consolidate_files", "Consolidate"),
        Binding("r", "refine_section", "Refine"),
        Binding("R", "regenerate_ata", "Re-generate"),
        Binding("/", "search_srt", "Search", show=False),
        Binding("s", "search_srt", "Search SRT"),
        Binding("d", "show_diff", "Diff"),
        Binding("u", "undo", "Undo"),
        Binding("q", "quit_app", "Quit"),
    ]

    def __init__(
        self,
        *,
        summary_path: Path,
        srt_path: Path | None,
        context: MeetingContext,
        context_path: Path,
        llm_model: str = DEFAULT_LLM_MODEL,
        language: str = "pt",
        is_video: bool = False,
        is_gpu: bool = False,
        backend: LLMBackend | None = None,
    ) -> None:
        super().__init__()
        self.summary_path = summary_path
        self.srt_path = srt_path
        self.context = context
        self.context_path = context_path
        self.llm_model = llm_model
        self.language = language
        self.is_video = is_video
        self.is_gpu = is_gpu
        self.backend = backend or get_backend("ollama", model_name=llm_model)
        self.initial_ata = summary_path.read_text(encoding="utf-8").strip()
        self.current_ata = self.initial_ata
        self.undo_stack: list[UndoSnapshot] = []
        self._busy = False
        self.register_theme(CLERK_ANSI_THEME)
        self.theme = CLERK_ANSI_THEME.name
        self.ansi_color = True

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Horizontal(id="main-body"):
            with VerticalScroll(id="ata-scroll"):
                yield Markdown(self.current_ata, id="ata-markdown")
            with Vertical(id="sidebar"):
                yield Static(self._format_sidebar_text(), id="sidebar-info")
                yield Static("Ready. Use keys below to refine the Ata.", id="status-banner", markup=False)
        yield Footer()

    def _format_sidebar_text(self) -> str:
        srt_label = self.srt_path.name if (self.srt_path and self.srt_path.exists()) else "None"
        participants = ", ".join(self.context.participants) if self.context.participants else "—"
        glossary = ", ".join(self.context.glossary) if self.context.glossary else "—"
        bg_preview = self.context.background[:120] + ("…" if len(self.context.background) > 120 else "") if self.context.background else "—"
        lines = [
            f"[bold cyan]File:[/bold cyan] {escape_markup(self.summary_path.name)}",
            f"[bold cyan]SRT:[/bold cyan] {escape_markup(srt_label)}",
            f"[bold cyan]Model:[/bold cyan] {escape_markup(self.llm_model)}",
            "",
            "[bold magenta]Meeting Context[/bold magenta]",
            f"[b]Participants:[/b] {escape_markup(participants)}",
            f"[b]Background:[/b] {escape_markup(bg_preview)}",
            f"[b]Glossary:[/b] {escape_markup(glossary)}",
            f"[b]Term Fixes:[/b] {len(self.context.replacements)}",
            f"[b]Undo Steps:[/b] {len(self.undo_stack)}",
        ]
        if is_small_cpu_model(self.llm_model, is_gpu=self.is_gpu):
            lines.extend(
                [
                    "",
                    "[yellow]Tip (CPU model):[/yellow] Deterministic [b]Fix Term[/b] & [b]Re-generate[/b] are most reliable.",
                ]
            )
        return "\n".join(lines)

    def _refresh_ui(self, status_message: str | None = None) -> None:
        self.query_one("#ata-markdown", Markdown).update(self.current_ata)
        self.query_one("#sidebar-info", Static).update(self._format_sidebar_text())
        if status_message is not None:
            self.query_one("#status-banner", Static).update(status_message)

    def _set_status(self, message: str) -> None:
        self.query_one("#status-banner", Static).update(message)

    def action_fix_term(self) -> None:
        if self._busy:
            return
        srt_text = self.srt_path.read_text(encoding="utf-8") if (self.srt_path and self.srt_path.exists()) else None
        self.push_screen(FixTermModal(self.current_ata, srt_text), self._handle_fix_term_result)

    def _handle_fix_term_result(self, result: TermReplacementRequest | None) -> None:
        if result is None:
            return
        prev_srt = self.srt_path.read_text(encoding="utf-8") if (self.srt_path and self.srt_path.exists()) else None
        prev_context = self.context.to_dict()
        try:
            outcome = apply_term_replacement(
                result.wrong,
                result.right,
                summary_path=self.summary_path,
                srt_path=self.srt_path,
                context=self.context,
                context_path=self.context_path,
                case_sensitive=result.case_sensitive,
                whole_word=result.whole_word,
                use_regex=result.use_regex,
            )
        except re.error as exc:
            self._set_status(f"Invalid regex replacement: {exc}")
            return
        if outcome.total_matches > 0:
            self.undo_stack.append(
                UndoSnapshot(
                    ata_text=self.current_ata,
                    srt_text=prev_srt if outcome.srt_matches > 0 else None,
                    description=f"Replace {result.wrong} -> {result.right}",
                    context_data=prev_context,
                )
            )
            self.current_ata = outcome.updated_ata.strip()
            msg = (
                f"Replaced '{result.wrong}' -> '{result.right}' "
                f"(Ata: {outcome.ata_matches}, SRT: {outcome.srt_matches})."
            )
        else:
            msg = f"No occurrences of '{result.wrong}' found."
        self._refresh_ui(msg)

    def action_edit_context(self) -> None:
        if self._busy:
            return
        self.push_screen(ContextModal(self.context), self._handle_context_result)

    def _handle_context_result(self, updated: MeetingContext | None) -> None:
        if updated is None:
            return
        self.context = updated
        save_meeting_context(self.context_path, self.context)
        self._refresh_ui(f"Saved meeting context to {self.context_path.name}.")

    def action_refine_section(self) -> None:
        if self._busy:
            return
        sections = get_summary_config(self.is_video).sections
        self.push_screen(RefineSectionModal(sections), self._handle_refine_modal_result)

    def _handle_refine_modal_result(self, result: tuple[str, str] | None) -> None:
        if result is None:
            return
        section_name, instruction = result
        self._busy = True
        self._set_status(f"Refining '{section_name}' with {self.llm_model}...")
        self._run_section_refinement_worker(section_name, instruction)

    @work(thread=True)
    def _run_section_refinement_worker(self, section_name: str, instruction: str) -> None:
        try:
            res = refine_single_section(
                section_name,
                instruction,
                self.current_ata,
                srt_path=self.srt_path,
                context=self.context,
                backend=self.backend,
                language=self.language,
                is_video=self.is_video,
                is_gpu=self.is_gpu,
                llm_model=self.llm_model,
            )
            self.call_from_thread(self._finish_llm_proposal, f"Refine '{res.section_name}'", res.updated_ata, res.changed)
        except Exception as exc:
            logger.exception("Section refinement failed")
            self.call_from_thread(self._finish_llm_error, f"Refinement failed: {exc}")

    def action_regenerate_ata(self) -> None:
        if self._busy:
            return
        if not self.srt_path or not self.srt_path.exists():
            self._set_status("Cannot re-generate: no companion .srt transcript found.")
            return

        def _on_confirm(confirmed: bool | None) -> None:
            if not confirmed:
                self._set_status("Re-generation cancelled.")
                return
            self._busy = True
            self._set_status(f"Re-generating full Ata with {self.llm_model}...")
            self._run_regenerate_worker()

        self.push_screen(
            RegenerateConfirmModal(self.llm_model, self.srt_path.name, is_video=self.is_video),
            _on_confirm,
        )

    @work(thread=True)
    def _run_regenerate_worker(self) -> None:
        assert self.srt_path is not None
        try:
            proposed = regenerate_ata_with_context(
                self.srt_path,
                self.context,
                llm_model=self.llm_model,
                language=self.language,
                is_video=self.is_video,
                is_gpu=self.is_gpu,
                backend=self.backend,
            )
            changed = proposed.strip() != self.current_ata.strip()
            self.call_from_thread(self._finish_llm_proposal, "Re-generate Full Ata", proposed, changed)
        except Exception as exc:
            logger.exception("Ata re-generation failed")
            self.call_from_thread(self._finish_llm_error, f"Re-generation failed: {exc}")

    def _finish_llm_error(self, message: str) -> None:
        self._busy = False
        self._set_status(message)

    def _finish_llm_proposal(self, title: str, proposed_ata: str, changed: bool) -> None:
        self._busy = False
        if not changed:
            self._set_status(f"{title}: no changes proposed by {self.llm_model}.")
            return
        diff_text = build_unified_diff(self.current_ata, proposed_ata, filename=self.summary_path.name)

        def _on_confirm(accepted: bool | None) -> None:
            if accepted:
                self.undo_stack.append(UndoSnapshot(ata_text=self.current_ata, srt_text=None, description=title))
                self.current_ata = proposed_ata.strip()
                self.summary_path.write_text(self.current_ata + "\n", encoding="utf-8")
                self._refresh_ui(f"Applied '{title}' and saved to {self.summary_path.name}.")
            else:
                self._set_status(f"Discarded '{title}'.")

        self.push_screen(DiffConfirmModal(f"Proposed Changes — {title}", diff_text, confirm_mode=True), _on_confirm)

    def action_search_srt(self) -> None:
        if self._busy:
            return
        self.push_screen(SearchSrtModal(self.srt_path))

    def action_show_diff(self) -> None:
        if self._busy:
            return
        diff_text = build_unified_diff(self.initial_ata, self.current_ata, filename=self.summary_path.name)
        self.push_screen(DiffConfirmModal("Session Changes Since Start", diff_text, confirm_mode=False))

    def action_undo(self) -> None:
        if self._busy:
            return
        if not self.undo_stack:
            self._set_status("Nothing to undo.")
            return
        snap = self.undo_stack.pop()
        self.current_ata = snap.ata_text
        self.summary_path.write_text(self.current_ata + "\n", encoding="utf-8")
        if snap.srt_text is not None and self.srt_path is not None:
            self.srt_path.write_text(snap.srt_text, encoding="utf-8")
        if snap.context_data is not None:
            self.context = MeetingContext.from_dict(snap.context_data)
            save_meeting_context(self.context_path, self.context)
        self._refresh_ui(f"Undid: {snap.description}")

    def action_consolidate_files(self) -> None:
        if self._busy:
            return
        targets = find_consolidatable_files(self.summary_path, srt_path=self.srt_path)
        if not targets:
            self._set_status("Already consolidated — no temporary or backup files found.")
            return

        def _on_confirm(confirmed: bool | None) -> None:
            if not confirmed:
                self._set_status("Consolidation cancelled.")
                return
            sizes = {p: p.stat().st_size for p in targets if p.exists()}
            removed = consolidate_outputs(self.summary_path, srt_path=self.srt_path)
            freed = sum(sizes.get(p, 0) for p in removed)
            self._refresh_ui(
                f"Consolidated: removed {len(removed)} temp/backup file(s) ({_format_file_size(freed)} freed)."
            )

        self.push_screen(ConsolidateModal(targets), _on_confirm)

    def action_vim_down(self) -> None:
        _scroll_container_vim(self.query_one("#ata-scroll", VerticalScroll), "down")

    def action_vim_up(self) -> None:
        _scroll_container_vim(self.query_one("#ata-scroll", VerticalScroll), "up")

    def action_vim_half_down(self) -> None:
        _scroll_container_vim(self.query_one("#ata-scroll", VerticalScroll), "half_down")

    def action_vim_half_up(self) -> None:
        _scroll_container_vim(self.query_one("#ata-scroll", VerticalScroll), "half_up")

    def action_vim_top(self) -> None:
        _scroll_container_vim(self.query_one("#ata-scroll", VerticalScroll), "top")

    def action_vim_bottom(self) -> None:
        _scroll_container_vim(self.query_one("#ata-scroll", VerticalScroll), "bottom")

    def action_quit_app(self) -> None:
        if self._busy:
            return
        self.exit()
