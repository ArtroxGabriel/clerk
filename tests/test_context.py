from __future__ import annotations

import json
from pathlib import Path

import pytest

from clerk.context import (
    MeetingContext,
    apply_term_replacement,
    load_context_file,
    load_meeting_context,
    parse_csv_items,
    parse_glossary_input,
    preview_term_replacement,
    replace_term_in_text,
    resolve_context_path,
    save_meeting_context,
)


def test_parse_csv_and_glossary_string_and_file(tmp_path: Path) -> None:
    assert parse_csv_items("SERPRO, LGPD, serpro, João") == ["SERPRO", "LGPD", "João"]
    assert parse_glossary_input("SERPRO, Kubernetes\n# comment\n- LGPD") == ["SERPRO", "Kubernetes", "LGPD"]

    glossary_file = tmp_path / "glossary.txt"
    glossary_file.write_text("# Domain terms\nSERPRO, LGPD\nKubernetes\nserpro\n", encoding="utf-8")
    assert parse_glossary_input(str(glossary_file)) == ["SERPRO", "LGPD", "Kubernetes"]


def test_meeting_context_formatting_and_merge() -> None:
    base = MeetingContext(
        participants=["João", "Maria"],
        background="Migração de infraestrutura.",
        glossary=["SERPRO"],
    )
    extra = MeetingContext(
        participants=["Maria", "Carlos"],
        background="Prazo em dezembro.",
        glossary=["LGPD"],
        replacements={"CERPRO": "SERPRO"},
    )
    merged = base.merge(extra)
    assert merged.participants == ["João", "Maria", "Carlos"]
    assert "Migração de infraestrutura." in merged.background
    assert "Prazo em dezembro." in merged.background
    assert merged.glossary == ["SERPRO", "LGPD"]
    assert merged.replacements == {"CERPRO": "SERPRO"}

    block = merged.format_context_block()
    assert block is not None
    assert "SERPRO" in block
    assert "CERPRO -> SERPRO" in block
    assert "João, Maria, Carlos" in block

    hotwords = merged.format_whisper_hotwords()
    assert hotwords is not None
    assert "SERPRO" in hotwords
    assert "LGPD" in hotwords
    assert "João" in hotwords

    assert MeetingContext().is_empty() is True
    assert MeetingContext().format_context_block() is None
    assert MeetingContext().format_whisper_hotwords() is None


def test_load_context_file_json_and_markdown(tmp_path: Path) -> None:
    json_file = tmp_path / "meeting_context.json"
    save_meeting_context(
        json_file,
        MeetingContext(
            participants=["Ana"],
            background="Revisão trimestral",
            glossary=["SERPRO"],
            replacements={"CERPRO": "SERPRO"},
        ),
    )
    loaded = load_context_file(json_file)
    assert loaded.participants == ["Ana"]
    assert loaded.background == "Revisão trimestral"
    assert loaded.replacements == {"CERPRO": "SERPRO"}

    md_file = tmp_path / "reusable.md"
    md_file.write_text(
        "## Participantes\n- João, Maria\n## Contexto\nProjeto de migração.\n## Glossário\nSERPRO, LGPD\n",
        encoding="utf-8",
    )
    md_loaded = load_context_file(md_file)
    assert md_loaded.participants == ["João", "Maria"]
    assert md_loaded.background == "Projeto de migração."
    assert md_loaded.glossary == ["SERPRO", "LGPD"]

    plain_file = tmp_path / "notes.txt"
    plain_file.write_text("Reunião de alinhamento com time de dados.", encoding="utf-8")
    plain_loaded = load_context_file(plain_file)
    assert plain_loaded.background == "Reunião de alinhamento com time de dados."

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain an object"):
        load_context_file(bad_json)


def test_resolve_context_path_and_safe_load(tmp_path: Path) -> None:
    assert resolve_context_path(tmp_path / "sync_ata.md") == tmp_path / "sync_context.json"
    assert resolve_context_path(tmp_path / "sync_resume.md") == tmp_path / "sync_context.json"
    assert resolve_context_path(tmp_path / "sync_transcript.srt") == tmp_path / "sync_context.json"
    assert load_meeting_context(tmp_path / "missing_context.json").is_empty()


def test_term_replacement_preview_and_apply_with_orig_backup(tmp_path: Path) -> None:
    ata = tmp_path / "call_ata.md"
    srt = tmp_path / "call_transcript.srt"
    ctx_path = tmp_path / "call_context.json"

    ata.write_text("## Contexto\n* Integração com o CERPRO e cerpro.\n", encoding="utf-8")
    srt.write_text("1\n00:00:01,000 --> 00:00:04,000\nVamos falar do Cerpro hoje.\n", encoding="utf-8")

    text, count = replace_term_in_text("O CERPRO e o cerpro.", "CERPRO", "SERPRO")
    assert text == "O SERPRO e o SERPRO."
    assert count == 2

    preview = preview_term_replacement("CERPRO", "SERPRO", ata.read_text(), srt.read_text())
    assert preview.ata_matches == 2
    assert preview.srt_matches == 1
    assert preview.total_matches == 3
    assert len(preview.sample_lines) >= 2

    ctx = MeetingContext()
    result = apply_term_replacement(
        "CERPRO",
        "SERPRO",
        summary_path=ata,
        srt_path=srt,
        context=ctx,
        context_path=ctx_path,
    )
    assert result.ata_matches == 2
    assert result.srt_matches == 1
    assert result.backup_path == tmp_path / "call_transcript.srt.orig"
    assert result.backup_path is not None
    assert result.backup_path.exists()
    assert "Cerpro" in result.backup_path.read_text(encoding="utf-8")
    assert "SERPRO" in srt.read_text(encoding="utf-8")
    assert "SERPRO" in ata.read_text(encoding="utf-8")
    assert ctx.replacements == {"CERPRO": "SERPRO"}
    assert "SERPRO" in ctx.glossary
    assert ctx_path.exists()
