from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from clerk.backends.base import ChatResponse
from clerk.context import MeetingContext
from clerk.interactive import (
    build_section_refinement_prompt,
    build_unified_diff,
    is_small_cpu_model,
    refine_single_section,
    regenerate_ata_with_context,
    replace_ata_section,
    resolve_companion_srt,
    run_interactive_session,
)

SAMPLE_ATA = """## Contexto
* Reunião de alinhamento do projeto.

## Pauta e discussões
* Discussão sobre migração de banco de dados.

## Decisões
* Nenhuma registrada.

## Encaminhamentos
* Nenhuma registrada.

## Pendências
* Nenhuma registrada."""

SAMPLE_SRT = """1
00:00:01,000 --> 00:00:05,000
A migração do SERPRO ficou para sexta-feira com o João.
"""


class FakeBackend:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.cleaned_up = False

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._responses.pop(0) if self._responses else ""

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        return ChatResponse(content="")

    def cleanup(self) -> None:
        self.cleaned_up = True


def test_is_small_cpu_model() -> None:
    assert is_small_cpu_model("LiquidAI/lfm2.5-1.2b-instruct", is_gpu=False) is True
    assert is_small_cpu_model("gemma4:e2b", is_gpu=False) is False
    assert is_small_cpu_model("llama3.1:8b", is_gpu=True) is False


def test_replace_ata_section_preserves_all_other_sections() -> None:
    updated = replace_ata_section(
        SAMPLE_ATA,
        "Decisões",
        ["Migração do SERPRO aprovada para sexta-feira."],
        is_video=False,
    )
    assert "## Contexto\n* Reunião de alinhamento do projeto." in updated
    assert "## Pauta e discussões\n* Discussão sobre migração de banco de dados." in updated
    assert "## Decisões\n* Migração do SERPRO aprovada para sexta-feira." in updated
    assert "## Pendências\n* Nenhuma registrada." in updated


def test_build_section_refinement_prompt_includes_context_and_section_only() -> None:
    prompt = build_section_refinement_prompt(
        "Decisões",
        ["Item antigo."],
        "Adicionar decisão do SERPRO",
        language="pt",
        context_block="Canonical Domain Terms / Acronyms: SERPRO",
        is_small_model=True,
    )
    assert "<<<MEETING_CONTEXT>>>" in prompt
    assert "SERPRO" in prompt
    assert "<<<CURRENT_SECTION>>>" in prompt
    assert "* Item antigo." in prompt
    assert "No `##` header" in prompt


def test_refine_single_section_updates_only_target_section(tmp_path: Path) -> None:
    srt_path = tmp_path / "meeting_transcript.srt"
    srt_path.write_text(SAMPLE_SRT, encoding="utf-8")
    backend = FakeBackend(["* Aprovada a migração do SERPRO para sexta-feira."])
    ctx = MeetingContext(participants=["João"], glossary=["SERPRO"])

    res = refine_single_section(
        "Decisões",
        "Adicionar decisão sobre a migração do SERPRO para sexta",
        SAMPLE_ATA,
        srt_path=srt_path,
        context=ctx,
        backend=backend,
        language="pt",
        is_video=False,
        is_gpu=False,
        llm_model="LiquidAI/lfm2.5-1.2b-instruct",
    )
    assert res.changed is True
    assert res.section_name == "Decisões"
    assert "Aprovada a migração do SERPRO para sexta-feira." in res.updated_ata
    assert "Reunião de alinhamento do projeto." in res.updated_ata
    assert "SERPRO" in backend.prompts[0]


def test_refine_single_section_empty_llm_output_is_noop() -> None:
    backend = FakeBackend(["   "])
    res = refine_single_section(
        "Decisões",
        "Nada",
        SAMPLE_ATA,
        srt_path=None,
        context=MeetingContext(),
        backend=backend,
    )
    assert res.changed is False
    assert res.updated_ata == SAMPLE_ATA


def test_regenerate_ata_with_context(tmp_path: Path) -> None:
    srt_path = tmp_path / "meeting_transcript.srt"
    srt_path.write_text(SAMPLE_SRT, encoding="utf-8")
    backend = FakeBackend([SAMPLE_ATA])
    ctx = MeetingContext(background="Reunião semanal de infra", glossary=["SERPRO"])

    out = regenerate_ata_with_context(
        srt_path,
        ctx,
        llm_model="gemma4:e2b",
        language="pt",
        is_video=False,
        is_gpu=True,
        backend=backend,
    )
    assert "## Contexto" in out
    assert "<<<MEETING_CONTEXT>>>" in backend.prompts[0]
    assert "SERPRO" in backend.prompts[0]


def test_resolve_companion_srt_via_metadata_and_convention(tmp_path: Path) -> None:
    ata = tmp_path / "call_ata.md"
    ata.write_text(SAMPLE_ATA, encoding="utf-8")
    srt = tmp_path / "call_transcript.srt"
    srt.write_text(SAMPLE_SRT, encoding="utf-8")

    assert resolve_companion_srt(ata) == srt

    custom_srt = tmp_path / "explicit.srt"
    custom_srt.write_text(SAMPLE_SRT, encoding="utf-8")
    assert resolve_companion_srt(ata, explicit_srt=custom_srt) == custom_srt

    meta = tmp_path / "call_metadata.json"
    meta.write_text(json.dumps({"output_files": {"transcript_path": str(custom_srt)}}), encoding="utf-8")
    assert resolve_companion_srt(ata) == custom_srt


def test_build_unified_diff() -> None:
    diff = build_unified_diff("linha 1\nlinha 2", "linha 1\nlinha 2 alterada", "call_ata.md")
    assert "-linha 2" in diff
    assert "+linha 2 alterada" in diff


def test_run_interactive_session_requires_file_and_tty(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_interactive_session(tmp_path / "missing_ata.md", None)

    ata = tmp_path / "call_ata.md"
    ata.write_text(SAMPLE_ATA, encoding="utf-8")

    with (
        patch("clerk.interactive.sys.stdin.isatty", return_value=False),
        pytest.raises(RuntimeError, match="interactive terminal"),
    ):
        run_interactive_session(ata, None)

    backend = FakeBackend([])
    mock_app = MagicMock()
    with (
        patch("clerk.interactive.sys.stdin.isatty", return_value=True),
        patch("clerk.interactive.sys.stdout.isatty", return_value=True),
        patch("clerk.tui.ClerkRefineApp", return_value=mock_app),
    ):
        run_interactive_session(
            ata,
            None,
            backend=backend,
            initial_context=MeetingContext(glossary=["SERPRO"]),
        )
    mock_app.run.assert_called_once()
    assert backend.cleaned_up is True
    assert (tmp_path / "call_context.json").exists()


def test_regenerate_ata_with_caller_owned_backend_does_not_cleanup(tmp_path: Path) -> None:
    srt = tmp_path / "sync_transcript.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:04,000\nDiscutimos a entrega do Kubernetes hoje.\n", encoding="utf-8")
    backend = FakeBackend(["## Contexto\n* Entrega do Kubernetes.\n"])

    result = regenerate_ata_with_context(
        srt,
        MeetingContext(glossary=["Kubernetes"]),
        backend=backend,
    )

    assert "Kubernetes" in result
    assert backend.cleaned_up is False
