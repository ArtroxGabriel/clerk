from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from clerk.backends.base import ChatResponse
from clerk.context import MeetingContext
from clerk.interactive import (
    MAX_REFINE_SRT_EXCERPT_CHARS,
    build_section_refinement_prompt,
    build_unified_diff,
    is_small_cpu_model,
    refine_single_section,
    regenerate_ata_with_context,
    replace_ata_section,
    resolve_companion_srt,
    run_interactive_session,
)
from clerk.srt_search import SrtMatchWindow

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
    with (
        patch("clerk.interactive.sys.stdin.isatty", return_value=True),
        patch("clerk.interactive.sys.stdout.isatty", return_value=True),
        patch("clerk.interactive._core.run_tui") as mock_run_tui,
    ):
        run_interactive_session(
            ata,
            None,
            backend=backend,
            initial_context=MeetingContext(glossary=["SERPRO"]),
        )
    mock_run_tui.assert_called_once()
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


def test_build_section_refinement_prompt_budgets_large_srt_excerpts() -> None:
    matches = [
        SrtMatchWindow(
            start_time=f"00:{i:02d}:00",
            end_time=f"00:{i:02d}:30",
            text="Discussão detalhada sobre arquitetura. " * 60,
            matched_indices=(i,),
        )
        for i in range(1, 10)
    ]
    prompt = build_section_refinement_prompt(
        "Pauta e discussões",
        ["Item existente."],
        "Adicionar detalhes de arquitetura",
        language="pt",
        srt_matches=matches,
    )
    start = prompt.index("<<<SRT_EXCERPTS>>>\n") + len("<<<SRT_EXCERPTS>>>\n")
    end = prompt.index("\n<<<END SRT_EXCERPTS>>>")
    excerpts_body = prompt[start:end]
    assert len(excerpts_body) <= MAX_REFINE_SRT_EXCERPT_CHARS


def test_run_interactive_session_suppresses_logging_during_tui(tmp_path: Path) -> None:
    ata = tmp_path / "call_ata.md"
    ata.write_text(SAMPLE_ATA, encoding="utf-8")
    backend = FakeBackend([])
    observed_disable_levels: list[int] = []

    def fake_run_tui(*_args: object) -> None:
        observed_disable_levels.append(logging.root.manager.disable)

    prev_disable = logging.root.manager.disable
    with (
        patch("clerk.interactive.sys.stdin.isatty", return_value=True),
        patch("clerk.interactive.sys.stdout.isatty", return_value=True),
        patch("clerk.interactive._core.run_tui", side_effect=fake_run_tui),
    ):
        run_interactive_session(ata, None, backend=backend)

    assert observed_disable_levels == [logging.CRITICAL]
    assert logging.root.manager.disable == prev_disable


def test_refine_single_section_skips_srt_excerpts_for_pure_removal(tmp_path: Path) -> None:
    srt_path = tmp_path / "meeting_transcript.srt"
    srt_path.write_text(
        "1\n00:00:01,000 --> 00:00:05,000\nA arquitetura hexagonal foi aprovada e discutimos hand-offs.\n",
        encoding="utf-8",
    )
    backend = FakeBackend(["* Discussão sobre migração de banco de dados.", "* Novo item adicionado."])

    refine_single_section(
        "Pauta e discussões",
        "remova as mencoes da arquitetura hexagonal foi aprovada",
        SAMPLE_ATA,
        srt_path=srt_path,
        context=MeetingContext(),
        backend=backend,
        language="pt",
    )
    assert "<<<SRT_EXCERPTS>>>" not in backend.prompts[0]

    refine_single_section(
        "Pauta e discussões",
        "remova hand-offs e adicione detalhes da arquitetura hexagonal",
        SAMPLE_ATA,
        srt_path=srt_path,
        context=MeetingContext(),
        backend=backend,
        language="pt",
    )
    assert "<<<SRT_EXCERPTS>>>" in backend.prompts[1]


def test_build_section_refinement_prompt_prioritizes_removal_instructions() -> None:
    for is_small in (True, False):
        prompt = build_section_refinement_prompt(
            "Pauta e discussões",
            ["Foi mencionado que a aprovação da arquitetura Hexagonal já foi obtida."],
            "remova as mencoes da arquitetura hexagonal foi aprovada",
            language="pt",
            is_small_model=is_small,
        )
        assert "Follow <<<INSTRUCTION>>> as your top priority" in prompt
        assert "REMOVE" in prompt
        assert "paraphrases" in prompt


def test_build_section_refinement_prompt_includes_rewrite_rules() -> None:
    for is_small in (True, False):
        prompt = build_section_refinement_prompt(
            "Decisões",
            ["Foi alinhado que a discussão deve continuar."],
            "reescreva porque está ambíguo",
            language="pt",
            is_small_model=is_small,
        )
        assert "REWRITE" in prompt
        assert "CLARIFY" in prompt


def test_refine_single_section_explicit_empty_marker_clears_section() -> None:
    backend = FakeBackend(["* Nenhuma registrada."])
    res = refine_single_section(
        "Pauta e discussões",
        "remova tudo dessa seção",
        SAMPLE_ATA,
        srt_path=None,
        context=MeetingContext(),
        backend=backend,
    )
    assert res.changed is True
    assert "## Pauta e discussões\n* Nenhuma registrada." in res.updated_ata


def test_refine_single_section_keeps_srt_excerpts_for_false_positive_and_mixed_prompts(tmp_path: Path) -> None:
    srt_path = tmp_path / "meeting_transcript.srt"
    srt_path.write_text(
        "1\n00:00:01,000 --> 00:00:05,000\nSessão tira-dúvidas sobre dropdown, acesso exclusivo e prazo.\n",
        encoding="utf-8",
    )
    instructions = [
        "Explique melhor a sessão de tira-dúvidas sobre API",
        "Corrija os detalhes do componente dropdown",
        "Detalhe o acesso exclusivo para admins",
        "remova o prazo antigo e substitua pela data correta",
    ]
    backend = FakeBackend(["* Atualizado."] * len(instructions))
    for idx, instruction in enumerate(instructions):
        refine_single_section(
            "Pauta e discussões",
            instruction,
            SAMPLE_ATA,
            srt_path=srt_path,
            context=MeetingContext(),
            backend=backend,
            language="pt",
        )
        assert "<<<SRT_EXCERPTS>>>" in backend.prompts[idx], f"SRT excerpts skipped for: {instruction}"
