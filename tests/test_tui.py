from __future__ import annotations

import asyncio
from pathlib import Path

from textual.widgets import Input, TextArea

from clerk.backends.base import ChatResponse
from clerk.context import MeetingContext, load_meeting_context
from clerk.tui import ClerkRefineApp

SAMPLE_ATA = """## Contexto
* Integração com o CERPRO em andamento.

## Pauta e discussões
* Alinhamento de prazos.

## Decisões
* Nenhuma registrada.

## Encaminhamentos
* Nenhuma registrada.

## Pendências
* Nenhuma registrada."""

SAMPLE_SRT = """1
00:00:01,000 --> 00:00:05,000
Vamos validar o ambiente do CERPRO na sexta-feira.
"""


class FakeBackend:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._responses.pop(0) if self._responses else ""

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        return ChatResponse(content="")

    def cleanup(self) -> None:
        pass


def test_tui_fix_term_and_undo(tmp_path: Path) -> None:
    ata = tmp_path / "sync_ata.md"
    srt = tmp_path / "sync_transcript.srt"
    ctx_path = tmp_path / "sync_context.json"
    ata.write_text(SAMPLE_ATA, encoding="utf-8")
    srt.write_text(SAMPLE_SRT, encoding="utf-8")

    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=srt,
        context=MeetingContext(),
        context_path=ctx_path,
        backend=FakeBackend([]),
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.press("f")
            await pilot.pause()
            app.screen.query_one("#wrong-term", Input).value = "CERPRO"
            app.screen.query_one("#right-term", Input).value = "SERPRO"
            await pilot.pause()
            await pilot.click("#apply-btn")
            await pilot.pause()

            assert "SERPRO" in ata.read_text(encoding="utf-8")
            assert "SERPRO" in srt.read_text(encoding="utf-8")
            assert (tmp_path / "sync_transcript.srt.orig").exists()
            assert len(app.undo_stack) == 1

            # Undo should restore both Ata and SRT
            await pilot.press("u")
            await pilot.pause()
            assert "CERPRO" in ata.read_text(encoding="utf-8")
            assert "CERPRO" in srt.read_text(encoding="utf-8")
            assert len(app.undo_stack) == 0

            await pilot.press("q")

    asyncio.run(_run())


def test_tui_edit_context_persists_sidecar(tmp_path: Path) -> None:
    ata = tmp_path / "sync_ata.md"
    ctx_path = tmp_path / "sync_context.json"
    ata.write_text(SAMPLE_ATA, encoding="utf-8")

    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=None,
        context=MeetingContext(),
        context_path=ctx_path,
        backend=FakeBackend([]),
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.press("c")
            await pilot.pause()
            app.screen.query_one("#ctx-participants", Input).value = "João, Maria"
            app.screen.query_one("#ctx-background", TextArea).text = "Reunião de infraestrutura."
            app.screen.query_one("#ctx-glossary", Input).value = "SERPRO, LGPD"
            await pilot.click("#save-btn")
            await pilot.pause()
            await pilot.press("q")

    asyncio.run(_run())

    saved = load_meeting_context(ctx_path)
    assert saved.participants == ["João", "Maria"]
    assert saved.background == "Reunião de infraestrutura."
    assert saved.glossary == ["SERPRO", "LGPD"]


def test_tui_refine_section_and_accept_diff(tmp_path: Path) -> None:
    ata = tmp_path / "sync_ata.md"
    srt = tmp_path / "sync_transcript.srt"
    ctx_path = tmp_path / "sync_context.json"
    ata.write_text(SAMPLE_ATA, encoding="utf-8")
    srt.write_text(SAMPLE_SRT, encoding="utf-8")

    backend = FakeBackend(["* Integração com o SERPRO validada para sexta-feira."])
    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=srt,
        context=MeetingContext(glossary=["SERPRO"]),
        context_path=ctx_path,
        backend=backend,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.press("r")
            await pilot.pause()
            app.screen.query_one("#refine-instruction", TextArea).text = "Adicionar validação na sexta-feira"
            await pilot.click("#refine-btn")
            await app.workers.wait_for_complete()
            await pilot.pause()

            # DiffConfirmModal is now open
            await pilot.click("#accept-btn")
            await pilot.pause()

            assert "Integração com o SERPRO validada para sexta-feira." in ata.read_text(encoding="utf-8")
            assert "## Pauta e discussões" in ata.read_text(encoding="utf-8")

            # Open Search SRT and Diff modals cleanly
            await pilot.press("s")
            await pilot.pause()
            search_input = app.screen.query_one("#search-input", Input)
            search_input.value = "CERPRO"
            await search_input.action_submit()
            await pilot.pause()
            await pilot.click("#close-btn")
            await pilot.pause()

            await pilot.press("d")
            await pilot.pause()
            await pilot.click("#discard-btn")
            await pilot.pause()

            await pilot.press("q")

    asyncio.run(_run())


def test_tui_regenerate_ata_and_accept_diff(tmp_path: Path) -> None:
    ata = tmp_path / "sync_ata.md"
    srt = tmp_path / "sync_transcript.srt"
    ctx_path = tmp_path / "sync_context.json"
    ata.write_text(SAMPLE_ATA, encoding="utf-8")
    srt.write_text(SAMPLE_SRT, encoding="utf-8")

    regenerated = SAMPLE_ATA.replace("CERPRO", "SERPRO")
    backend = FakeBackend([regenerated])
    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=srt,
        context=MeetingContext(glossary=["SERPRO"], background="Alinhamento de infra"),
        context_path=ctx_path,
        backend=backend,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.press("R")
            await pilot.pause()
            await pilot.click("#confirm-regenerate-btn")
            await app.workers.wait_for_complete()
            await pilot.pause()

            await pilot.click("#accept-btn")
            await pilot.pause()
            assert "SERPRO" in ata.read_text(encoding="utf-8")
            assert len(app.undo_stack) == 1
            await pilot.press("q")

    asyncio.run(_run())


def test_tui_regenerate_ata_cancel_skips_llm(tmp_path: Path) -> None:
    ata = tmp_path / "sync_ata.md"
    srt = tmp_path / "sync_transcript.srt"
    ctx_path = tmp_path / "sync_context.json"
    ata.write_text(SAMPLE_ATA, encoding="utf-8")
    srt.write_text(SAMPLE_SRT, encoding="utf-8")

    backend = FakeBackend([SAMPLE_ATA.replace("CERPRO", "SERPRO")])
    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=srt,
        context=MeetingContext(glossary=["SERPRO"]),
        context_path=ctx_path,
        backend=backend,
    )

    async def _run() -> None:
        async with app.run_test() as pilot:
            await pilot.press("R")
            await pilot.pause()
            await pilot.click("#cancel-btn")
            await pilot.pause()

            assert backend.prompts == []
            assert "CERPRO" in ata.read_text(encoding="utf-8")
            assert len(app.undo_stack) == 0
            await pilot.press("q")

    asyncio.run(_run())


def test_tui_vim_motions_and_terminal_ansi_theme(tmp_path: Path) -> None:
    ata = tmp_path / "long_ata.md"
    ctx_path = tmp_path / "long_context.json"
    bullets = "\n".join(f"* Ponto detalhado número {i} da reunião técnica." for i in range(1, 60))
    ata.write_text(f"## Contexto\n{bullets}\n", encoding="utf-8")

    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=None,
        context=MeetingContext(),
        context_path=ctx_path,
        backend=FakeBackend([]),
    )

    async def _run() -> None:
        async with app.run_test(size=(90, 24)) as pilot:
            assert app.theme == "clerk-ansi"
            scroll = app.query_one("#ata-scroll")
            assert scroll.scroll_y == 0

            await pilot.press("j")
            await pilot.press("j")
            await pilot.pause()
            assert scroll.scroll_y > 0

            await pilot.press("G")
            await pilot.pause()
            bottom_y = scroll.scroll_y
            assert bottom_y > 2

            await pilot.press("ctrl+u")
            await pilot.pause()
            assert scroll.scroll_y < bottom_y

            await pilot.press("g")
            await pilot.pause()
            assert scroll.scroll_y == 0

            await pilot.press("q")

    asyncio.run(_run())


def test_tui_fix_term_regex_and_case_options(tmp_path: Path) -> None:
    from textual.widgets import Checkbox

    ata = tmp_path / "sync_ata.md"
    ctx_path = tmp_path / "sync_context.json"
    ata.write_text("## Contexto\n* Migração K8s v2 e k8s v3.\n", encoding="utf-8")

    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=None,
        context=MeetingContext(),
        context_path=ctx_path,
        backend=FakeBackend([]),
    )

    async def _run() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("f")
            await pilot.pause()
            app.screen.query_one("#opt-regex", Checkbox).value = True
            app.screen.query_one("#opt-word", Checkbox).value = False
            app.screen.query_one("#wrong-term", Input).value = r"K8s\s+v(\d)"
            app.screen.query_one("#right-term", Input).value = r"Kubernetes v\1"
            await pilot.pause()
            await pilot.click("#apply-btn")
            await pilot.pause()

            assert "Kubernetes v2 e Kubernetes v3" in ata.read_text(encoding="utf-8")
            await pilot.press("q")

    asyncio.run(_run())


def test_tui_consolidate_removes_temp_and_keeps_core_files(tmp_path: Path) -> None:
    ata = tmp_path / "sync_ata.md"
    meta = tmp_path / "sync_metadata.json"
    srt = tmp_path / "sync_transcript.srt"
    wav = tmp_path / "sync_normalized.wav"
    orig = tmp_path / "sync_transcript.srt.orig"
    ctx_path = tmp_path / "sync_context.json"

    ata.write_text(SAMPLE_ATA, encoding="utf-8")
    meta.write_text("{}", encoding="utf-8")
    srt.write_text(SAMPLE_SRT, encoding="utf-8")
    wav.write_bytes(b"0" * 4096)
    orig.write_text(SAMPLE_SRT, encoding="utf-8")
    ctx_path.write_text("{}", encoding="utf-8")

    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=srt,
        context=MeetingContext(),
        context_path=ctx_path,
        backend=FakeBackend([]),
    )

    async def _run() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("C")
            await pilot.pause()
            await pilot.click("#confirm-consolidate-btn")
            await pilot.pause()
            await pilot.press("q")

    asyncio.run(_run())

    assert not wav.exists()
    assert not orig.exists()
    assert not ctx_path.exists()
    assert ata.exists()
    assert meta.exists()
    assert srt.exists()


def test_tui_fix_term_invalid_regex_replacement_and_markup_do_not_crash(tmp_path: Path) -> None:
    from textual.widgets import Checkbox

    ata = tmp_path / "sync_ata.md"
    ctx_path = tmp_path / "sync_context.json"
    ata.write_text("## Contexto\n* Migração K8s [/test] no cluster.\n", encoding="utf-8")

    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=None,
        context=MeetingContext(background="Reunião sobre [/tag] e [bold]"),
        context_path=ctx_path,
        backend=FakeBackend([]),
    )

    async def _run() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("f")
            await pilot.pause()
            app.screen.query_one("#opt-regex", Checkbox).value = True
            app.screen.query_one("#wrong-term", Input).value = r"K8s"
            app.screen.query_one("#right-term", Input).value = r"Kubernetes \1"
            await pilot.pause()
            await pilot.click("#apply-btn")
            await pilot.pause()
            # Modal stays open with an error instead of crashing
            assert len(app.screen_stack) == 2

            # Character class containing [/\\] must not trigger Rich MarkupError
            app.screen.query_one("#wrong-term", Input).value = r"[/\\]"
            app.screen.query_one("#right-term", Input).value = "-"
            await pilot.pause()
            await pilot.click("#cancel-btn")
            await pilot.pause()
            await pilot.press("q")

    asyncio.run(_run())
    assert "K8s" in ata.read_text(encoding="utf-8")


def test_tui_undo_restores_meeting_context_and_sidecar(tmp_path: Path) -> None:
    from clerk.context import load_meeting_context

    ata = tmp_path / "sync_ata.md"
    srt = tmp_path / "sync_transcript.srt"
    ctx_path = tmp_path / "sync_context.json"
    ata.write_text("## Contexto\n* Migração no CERPRO.\n", encoding="utf-8")
    srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nUsamos o Cerpro.\n", encoding="utf-8")

    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=srt,
        context=MeetingContext(glossary=["LGPD"]),
        context_path=ctx_path,
        backend=FakeBackend([]),
    )

    async def _run() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("f")
            await pilot.pause()
            app.screen.query_one("#wrong-term", Input).value = "CERPRO"
            app.screen.query_one("#right-term", Input).value = "SERPRO"
            await pilot.pause()
            await pilot.click("#apply-btn")
            await pilot.pause()
            assert app.context.replacements == {"CERPRO": "SERPRO"}
            assert "SERPRO" in app.context.glossary

            await pilot.press("u")
            await pilot.pause()
            assert app.context.replacements == {}
            assert app.context.glossary == ["LGPD"]
            await pilot.press("q")

    asyncio.run(_run())
    reloaded = load_meeting_context(ctx_path)
    assert reloaded.replacements == {}
    assert reloaded.glossary == ["LGPD"]


def test_tui_context_modal_does_not_read_local_file_as_glossary(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    secret_file = tmp_path / "README.md"
    secret_file.write_text("LINE1\nLINE2\nSECRET_CONTENT\n", encoding="utf-8")

    ata = tmp_path / "sync_ata.md"
    ctx_path = tmp_path / "sync_context.json"
    ata.write_text(SAMPLE_ATA, encoding="utf-8")

    app = ClerkRefineApp(
        summary_path=ata,
        srt_path=None,
        context=MeetingContext(),
        context_path=ctx_path,
        backend=FakeBackend([]),
    )

    async def _run() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.press("c")
            await pilot.pause()
            app.screen.query_one("#ctx-glossary", Input).value = "README.md"
            await pilot.click("#save-btn")
            await pilot.pause()
            await pilot.press("q")

    asyncio.run(_run())
    assert app.context.glossary == ["README.md"]
