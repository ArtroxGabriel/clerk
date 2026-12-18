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


def test_replace_term_options_case_whole_word_and_regex() -> None:
    text = "K8s cluster and k8s-prod with K8sV2."

    # Match Case = True, Whole Word = True -> only exact "K8s"
    out_case, n_case = replace_term_in_text(text, "K8s", "Kubernetes", case_sensitive=True, whole_word=True)
    assert n_case == 1
    assert out_case == "Kubernetes cluster and k8s-prod with K8sV2."

    # Whole Word = False, Case-insensitive -> matches K8s, k8s, K8s in K8sV2
    out_sub, n_sub = replace_term_in_text(text, "k8s", "Kubernetes", case_sensitive=False, whole_word=False)
    assert n_sub == 3
    assert out_sub == "Kubernetes cluster and Kubernetes-prod with KubernetesV2."

    # Regex with capture group
    out_rx, n_rx = replace_term_in_text(
        "Versão K8s v2 e K8s v3.",
        r"K8s\s+v(\d)",
        r"Kubernetes v\1",
        use_regex=True,
        whole_word=False,
    )
    assert n_rx == 2
    assert out_rx == "Versão Kubernetes v2 e Kubernetes v3."


def test_consolidate_outputs_removes_only_temp_and_backup_files(tmp_path: Path) -> None:
    from clerk.context import consolidate_outputs, find_consolidatable_files

    ata = tmp_path / "sync_ata.md"
    meta = tmp_path / "sync_metadata.json"
    srt = tmp_path / "sync_transcript.srt"
    wav = tmp_path / "sync_normalized.wav"
    orig = tmp_path / "sync_transcript.srt.orig"
    ctx = tmp_path / "sync_context.json"

    for f in (ata, meta, srt, wav, orig, ctx):
        f.write_text("data", encoding="utf-8")

    found = find_consolidatable_files(ata, srt_path=srt)
    assert {p.name for p in found} == {"sync_normalized.wav", "sync_transcript.srt.orig", "sync_context.json"}

    removed = consolidate_outputs(ata, srt_path=srt)
    assert len(removed) == 3
    assert not wav.exists()
    assert not orig.exists()
    assert not ctx.exists()
    # Core deliverables MUST remain intact
    assert ata.exists()
    assert meta.exists()
    assert srt.exists()


def test_apply_term_replacement_zero_matches_does_not_mutate_context(tmp_path: Path) -> None:
    ata = tmp_path / "call_ata.md"
    ctx_path = tmp_path / "call_context.json"
    ata.write_text("## Contexto\n* Nada relacionado.\n", encoding="utf-8")

    ctx = MeetingContext()
    result = apply_term_replacement(
        "Inexistente",
        "Substituto",
        summary_path=ata,
        srt_path=None,
        context=ctx,
        context_path=ctx_path,
    )

    assert result.total_matches == 0
    assert ctx.replacements == {}
    assert ctx.glossary == []
    assert not ctx_path.exists()


def test_preview_term_replacement_invalid_regex_template_raises() -> None:
    import re

    with pytest.raises(re.error):
        preview_term_replacement(
            "K8s",
            r"Kubernetes \1",
            "## Contexto\n* K8s cluster.\n",
            use_regex=True,
        )
