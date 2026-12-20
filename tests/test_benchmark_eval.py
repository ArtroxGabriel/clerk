from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALUATE_PATH = REPO_ROOT / "benchmarks" / "evaluate.py"


def _load_evaluate_module() -> Any:
    spec = importlib.util.spec_from_file_location("benchmark_evaluate", EVALUATE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_evaluate"] = module
    spec.loader.exec_module(module)
    return module


ev = _load_evaluate_module()


def test_compute_wer_identical_and_srt_stripping() -> None:
    ref = "1\n00:00:00,000 --> 00:00:02,000\nHello, World! DynamoDB is fast.\n"
    hyp = "hello world dynamodb is fast"
    assert ev.compute_wer(ref, hyp) == 0.0


def test_compute_wer_edits_and_empty_cases() -> None:
    assert ev.compute_wer("the cat sat on the mat", "the dog sat on mat") == pytest.approx(2 / 6)
    assert ev.compute_wer("", "") == 0.0
    assert ev.compute_wer("", "hallucinated words") == 1.0
    assert ev.compute_wer("real speech", "") == 1.0


def test_compute_term_recall() -> None:
    recall, missing = ev.compute_term_recall(("DynamoDB", "Kafka", "ClickHouse"), "We use dynamodb and kafka daily.")
    assert recall == pytest.approx(2 / 3)
    assert missing == ("ClickHouse",)
    assert ev.compute_term_recall((), "any text") == (None, ())

    # Short terms must not match inside unrelated words
    wb_recall, wb_missing = ev.compute_term_recall(
        ("Git", "REST", "AWS"),
        "Interesting digital laws do not mention version control or cloud APIs.",
    )
    assert wb_recall == 0.0
    assert wb_missing == ("Git", "REST", "AWS")


def test_check_summary_structure_valid_and_invalid() -> None:
    valid_video = (
        "## Resumo geral\n* Ponto A\n"
        "## Principais tópicos\n* Ponto B\n"
        "## Momentos importantes\n* Ponto C\n"
        "## Conclusões ou mensagens finais\n* Ponto D\n"
    )
    res = ev.check_summary_structure(valid_video, mode="video")
    assert res.passed is True
    assert res.missing_headers == ()
    assert res.leaked_tags == ()
    assert res.empty_sections == ()

    broken_video = (
        "<think>reasoning</think>\n"
        "## Resumo geral\n* Nenhum resumo geral registrado.\n"
        "## Principais tópicos\n* <<<TRANSCRIPT>>> leak\n"
        "## Momentos importantes\n*\n---\n"
    )
    bad = ev.check_summary_structure(broken_video, mode="video")
    assert bad.passed is False
    assert "Conclusões ou mensagens finais" in bad.missing_headers
    assert "<think>" in bad.leaked_tags
    assert "<<<TRANSCRIPT>>>" in bad.leaked_tags
    assert "Resumo geral" in bad.empty_sections
    assert "Momentos importantes" in bad.empty_sections

    valid_meeting = (
        "## Contexto\n* Reunião semanal\n"
        "## Pauta e discussões\n* Escopo\n"
        "## Decisões\n* Aprovado\n"
        "## Encaminhamentos\n* Ana envia docs\n"
        "## Pendências\n* Orçamento\n"
    )
    assert ev.check_summary_structure(valid_meeting, mode="meeting").passed is True


def test_check_negative_rejection() -> None:
    assert ev.check_negative_rejection(None, {}) is True
    assert ev.check_negative_rejection("", {}) is True
    empty_ata = "## Resumo geral\n* Nenhum resumo geral registrado.\n## Principais tópicos\n* Nenhuma registrada.\n"
    assert ev.check_negative_rejection(empty_ata, {"word_counts": {"summary_words": 10}}) is True
    hallucinated = "## Resumo geral\n* O palestrante discutiu arquitetura de microsserviços.\n"
    assert ev.check_negative_rejection(hallucinated, {"word_counts": {"summary_words": 12}}) is False


@pytest.mark.parametrize(
    "case_name",
    ["01_en_tech_multichunk", "03_short_single_chunk", "05_en_tech_multichunk_en"],
)
def test_case_gold_summary_scores_perfectly(case_name: str) -> None:
    case_dir = REPO_ROOT / "benchmarks" / "cases" / case_name
    case = ev.load_case(case_dir)
    result, summary_text = ev.evaluate_run(
        case=case,
        transcript_path=case_dir / "reference.srt",
        summary_path=case_dir / "gold_summary.md",
        model="true-baseline",
        verdict="accept",
        hallucinations=0,
    )
    assert result.wer == 0.0
    assert result.term_recall == 1.0
    assert result.structural is not None and result.structural.passed is True
    assert result.fact_keyword_recall == 1.0
    assert result.missed_facts == ()
    scorecard = ev.render_scorecard(case, result, summary_text)
    assert "Benchmark Scorecard" in scorecard
    assert "Hybrid Judge Prompt" in scorecard


def test_main_rejects_missing_run_dir_and_explicit_paths(tmp_path: Path) -> None:
    case_dir = REPO_ROOT / "benchmarks" / "cases" / "04_negative_noise"
    with pytest.raises(SystemExit) as exc_dir:
        ev.main(["--case", str(case_dir), "--run-dir", str(tmp_path / "does_not_exist")])
    assert exc_dir.value.code == 2

    with pytest.raises(SystemExit) as exc_sum:
        ev.main(["--case", str(case_dir), "--summary", str(tmp_path / "missing.md")])
    assert exc_sum.value.code == 2


def test_append_result_and_format_report_rejection_rate(tmp_path: Path) -> None:
    case_dir = REPO_ROOT / "benchmarks" / "cases" / "04_negative_noise"
    case = ev.load_case(case_dir)
    results_file = tmp_path / "results.jsonl"

    r1, _ = ev.evaluate_run(case=case, summary_path=None, model="m1", verdict="accept", hallucinations=0)
    r2, _ = ev.evaluate_run(case=case, summary_path=None, model="m2", verdict="reject", hallucinations=2)
    ev.append_result(results_file, r1)
    ev.append_result(results_file, r2)

    lines = results_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["rejection_pass"] is True

    report = ev.format_report(results_file)
    assert "Reviewed runs: 2 | Rejected: 1 (50.0% rejection rate)" in report
