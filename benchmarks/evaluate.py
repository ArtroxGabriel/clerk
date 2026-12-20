from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clerk.prompts import clean_srt_for_prompt
from clerk.summarize import MEETING_CONFIG, VIDEO_CONFIG

BENCHMARKS_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_FILE = BENCHMARKS_DIR / "results.jsonl"
VALID_VERDICTS = ("pending", "accept", "minor_edit", "reject")

LEAKED_TAG_RE = re.compile(r"<<<[^>]+>>>|</?think>", re.IGNORECASE)
WORD_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
EMPTY_MARKER_RE = re.compile(r"nenhum[a]?\s+(?:.+\s+)?registrad[oa]\.?", re.IGNORECASE)


@dataclass(frozen=True)
class FactSpec:
    id: str
    description: str
    patterns: tuple[str, ...]


@dataclass(frozen=True)
class BenchmarkCase:
    case_dir: Path
    id: str
    title: str
    mode: str
    source_language: str
    summary_language: str
    expects_rejection: bool
    expected_terms: tuple[str, ...]
    expected_facts: tuple[FactSpec, ...]


@dataclass(frozen=True)
class StructuralCheckResult:
    passed: bool
    missing_headers: tuple[str, ...]
    leaked_tags: tuple[str, ...]
    empty_sections: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationResult:
    timestamp: str
    git_sha: str
    case_id: str
    model: str
    mode: str
    expects_rejection: bool
    wer: float | None
    term_recall: float | None
    missing_terms: tuple[str, ...]
    rejection_pass: bool | None
    structural: StructuralCheckResult | None
    fact_keyword_recall: float | None
    matched_facts: tuple[str, ...]
    missed_facts: tuple[str, ...]
    transcription_seconds: float | None
    summarization_seconds: float | None
    transcript_words: int | None
    summary_words: int | None
    compression_ratio: float | None
    verdict: str
    hallucinations: int | None
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "git_sha": self.git_sha,
            "case_id": self.case_id,
            "model": self.model,
            "mode": self.mode,
            "expects_rejection": self.expects_rejection,
            "wer": round(self.wer, 4) if self.wer is not None else None,
            "term_recall": round(self.term_recall, 4) if self.term_recall is not None else None,
            "missing_terms": list(self.missing_terms),
            "rejection_pass": self.rejection_pass,
            "structural_pass": self.structural.passed if self.structural is not None else None,
            "missing_headers": list(self.structural.missing_headers) if self.structural is not None else [],
            "leaked_tags": list(self.structural.leaked_tags) if self.structural is not None else [],
            "empty_sections": list(self.structural.empty_sections) if self.structural is not None else [],
            "fact_keyword_recall": (
                round(self.fact_keyword_recall, 4) if self.fact_keyword_recall is not None else None
            ),
            "matched_facts": list(self.matched_facts),
            "missed_facts": list(self.missed_facts),
            "transcription_seconds": self.transcription_seconds,
            "summarization_seconds": self.summarization_seconds,
            "transcript_words": self.transcript_words,
            "summary_words": self.summary_words,
            "compression_ratio": round(self.compression_ratio, 4) if self.compression_ratio is not None else None,
            "verdict": self.verdict,
            "hallucinations": self.hallucinations,
            "notes": self.notes,
        }


def load_case(case_dir: Path) -> BenchmarkCase:
    """Loads a benchmark case manifest from <case_dir>/case.json."""
    manifest_path = case_dir / "case.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Benchmark manifest not found: {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    facts = tuple(
        FactSpec(
            id=str(item["id"]),
            description=str(item["description"]),
            patterns=tuple(str(p) for p in item.get("patterns", [])),
        )
        for item in raw.get("expected_facts", [])
    )
    return BenchmarkCase(
        case_dir=case_dir.resolve(),
        id=str(raw["id"]),
        title=str(raw.get("title", raw["id"])),
        mode=str(raw.get("mode", "video")).lower(),
        source_language=str(raw.get("source_language", "pt")),
        summary_language=str(raw.get("summary_language", "pt")),
        expects_rejection=bool(raw.get("expects_rejection", False)),
        expected_terms=tuple(str(t) for t in raw.get("expected_terms", [])),
        expected_facts=facts,
    )


def normalize_for_wer(text: str) -> list[str]:
    """Strips SRT formatting/punctuation and returns lowercase word tokens for WER."""
    cleaned = clean_srt_for_prompt(text)
    return [match.group(0).lower() for match in WORD_TOKEN_RE.finditer(cleaned)]


def compute_wer(reference_text: str, hypothesis_text: str) -> float:
    """Computes word-level Levenshtein error rate (S + D + I) / N."""
    ref = normalize_for_wer(reference_text)
    hyp = normalize_for_wer(hypothesis_text)
    if not ref:
        return 0.0 if not hyp else 1.0
    if not hyp:
        return 1.0

    # Keep DP row bounded by the shorter sequence for low memory usage on long transcripts.
    if len(ref) < len(hyp):
        short, long_seq = ref, hyp
    else:
        short, long_seq = hyp, ref

    previous = list(range(len(short) + 1))
    for i, long_word in enumerate(long_seq, start=1):
        current = [i] + [0] * len(short)
        for j, short_word in enumerate(short, start=1):
            cost = 0 if long_word == short_word else 1
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + cost,
            )
        previous = current

    return previous[-1] / len(ref)


def compute_term_recall(
    expected_terms: tuple[str, ...],
    transcript_text: str,
) -> tuple[float | None, tuple[str, ...]]:
    """Checks case-insensitive word-boundary presence of expected domain terms in cleaned transcript text."""
    if not expected_terms:
        return None, ()
    cleaned_lower = clean_srt_for_prompt(transcript_text).lower()
    missing = tuple(
        term
        for term in expected_terms
        if not re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", cleaned_lower)
    )
    matched = len(expected_terms) - len(missing)
    return matched / len(expected_terms), missing


def _parse_markdown_sections(summary_text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current_header: str | None = None
    for line in summary_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            current_header = stripped[3:].strip()
            sections.setdefault(current_header, [])
        elif current_header is not None:
            sections[current_header].append(line)
    return {header: "\n".join(lines).strip() for header, lines in sections.items()}


def _extract_meaningful_lines(body: str) -> list[str]:
    meaningful: list[str] = []
    for line in body.splitlines():
        cleaned = line.strip("*-• \t")
        if cleaned and not EMPTY_MARKER_RE.fullmatch(cleaned):
            meaningful.append(cleaned)
    return meaningful


def check_summary_structure(summary_text: str, mode: str) -> StructuralCheckResult:
    """Validates required section headers, leaked delimiter/think tags, and empty sections."""
    expected_headers = MEETING_CONFIG.sections if mode == "meeting" else VIDEO_CONFIG.sections
    sections = _parse_markdown_sections(summary_text)
    present_lower = {k.lower(): v for k, v in sections.items()}

    missing_headers = tuple(h for h in expected_headers if h.lower() not in present_lower)
    leaked_tags = tuple(dict.fromkeys(LEAKED_TAG_RE.findall(summary_text)))

    empty_sections: list[str] = []
    for header in expected_headers:
        body = present_lower.get(header.lower())
        if body is None:
            continue
        if not _extract_meaningful_lines(body):
            empty_sections.append(header)

    passed = not missing_headers and not leaked_tags and not empty_sections
    return StructuralCheckResult(
        passed=passed,
        missing_headers=missing_headers,
        leaked_tags=leaked_tags,
        empty_sections=tuple(empty_sections),
    )


def check_fact_keywords(
    expected_facts: tuple[FactSpec, ...],
    summary_text: str,
) -> tuple[float | None, tuple[str, ...], tuple[str, ...]]:
    """Checks whether all regex patterns for each expected fact appear in the summary."""
    if not expected_facts:
        return None, (), ()

    matched: list[str] = []
    missed: list[str] = []
    for fact in expected_facts:
        if fact.patterns and all(re.search(pattern, summary_text, re.IGNORECASE) for pattern in fact.patterns):
            matched.append(fact.id)
        else:
            missed.append(fact.id)
    return len(matched) / len(expected_facts), tuple(matched), tuple(missed)


def check_negative_rejection(summary_text: str | None, metadata: dict[str, Any]) -> bool:
    """Verifies a negative/noise case was rejected without fabricating summary content."""
    if summary_text is None or not summary_text.strip():
        return True
    sections = _parse_markdown_sections(summary_text)
    if not sections:
        return bool(EMPTY_MARKER_RE.search(summary_text)) or len(summary_text.split()) <= 5

    for body in sections.values():
        if _extract_meaningful_lines(body):
            return False

    summary_words = metadata.get("word_counts", {}).get("summary_words")
    return summary_words is None or int(summary_words) <= 25


def _resolve_git_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=BENCHMARKS_DIR.parent,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _discover_run_artifacts(
    run_dir: Path | None,
    explicit_transcript: Path | None,
    explicit_summary: Path | None,
    explicit_metadata: Path | None,
) -> tuple[Path | None, Path | None, Path | None]:
    transcript = explicit_transcript
    summary = explicit_summary
    metadata = explicit_metadata

    if run_dir is not None and run_dir.is_dir():
        if transcript is None:
            srt_files = sorted(run_dir.glob("*_transcript.srt")) or sorted(run_dir.glob("*.srt"))
            transcript = srt_files[0] if srt_files else None
        if summary is None:
            md_files = (
                sorted(run_dir.glob("*_resume.md"))
                or sorted(run_dir.glob("*_ata.md"))
                or [p for p in sorted(run_dir.glob("*.md")) if p.name != "scorecard.md"]
            )
            summary = md_files[0] if md_files else None
        if metadata is None:
            meta_files = sorted(run_dir.glob("*_metadata.json"))
            metadata = meta_files[0] if meta_files else None

    return transcript, summary, metadata


def evaluate_run(
    *,
    case: BenchmarkCase,
    transcript_path: Path | None = None,
    summary_path: Path | None = None,
    metadata_path: Path | None = None,
    model: str | None = None,
    verdict: str = "pending",
    hallucinations: int | None = None,
    notes: str = "",
) -> tuple[EvaluationResult, str | None]:
    """Evaluates a single clerk run against a BenchmarkCase."""
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict '{verdict}'. Must be one of: {', '.join(VALID_VERDICTS)}")

    metadata: dict[str, Any] = {}
    if metadata_path is not None and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    resolved_model = (model or metadata.get("models", {}).get("llm_model") or "unknown").strip()
    transcript_text = transcript_path.read_text(encoding="utf-8") if transcript_path and transcript_path.is_file() else None
    summary_text = summary_path.read_text(encoding="utf-8") if summary_path and summary_path.is_file() else None

    wer: float | None = None
    term_recall: float | None = None
    missing_terms: tuple[str, ...] = ()
    reference_srt = case.case_dir / "reference.srt"
    if transcript_text is not None:
        if reference_srt.is_file():
            wer = compute_wer(reference_srt.read_text(encoding="utf-8"), transcript_text)
        term_recall, missing_terms = compute_term_recall(case.expected_terms, transcript_text)

    rejection_pass: bool | None = None
    structural: StructuralCheckResult | None = None
    fact_recall: float | None = None
    matched_facts: tuple[str, ...] = ()
    missed_facts: tuple[str, ...] = ()

    if case.expects_rejection:
        rejection_pass = check_negative_rejection(summary_text, metadata)
    elif summary_text is not None:
        structural = check_summary_structure(summary_text, case.mode)
        fact_recall, matched_facts, missed_facts = check_fact_keywords(case.expected_facts, summary_text)

    timings = metadata.get("timings", {})
    word_counts = metadata.get("word_counts", {})
    t_transcribe = timings.get("transcription_seconds")
    t_summarize = timings.get("summarization_seconds")
    transcript_words = word_counts.get("transcript_words")
    if transcript_words is None and transcript_text is not None:
        transcript_words = len(normalize_for_wer(transcript_text))
    summary_words = word_counts.get("summary_words")
    if summary_words is None and summary_text is not None:
        summary_words = len(summary_text.split())

    compression_ratio: float | None = None
    if transcript_words and summary_words is not None and transcript_words > 0:
        compression_ratio = summary_words / transcript_words

    result = EvaluationResult(
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        git_sha=_resolve_git_sha(),
        case_id=case.id,
        model=resolved_model,
        mode=case.mode,
        expects_rejection=case.expects_rejection,
        wer=wer,
        term_recall=term_recall,
        missing_terms=missing_terms,
        rejection_pass=rejection_pass,
        structural=structural,
        fact_keyword_recall=fact_recall,
        matched_facts=matched_facts,
        missed_facts=missed_facts,
        transcription_seconds=float(t_transcribe) if t_transcribe is not None else None,
        summarization_seconds=float(t_summarize) if t_summarize is not None else None,
        transcript_words=int(transcript_words) if transcript_words is not None else None,
        summary_words=int(summary_words) if summary_words is not None else None,
        compression_ratio=compression_ratio,
        verdict=verdict,
        hallucinations=hallucinations,
        notes=notes,
    )
    return result, summary_text


def _fmt_pct(value: float | None) -> str:
    return f"{value * 100:.1f}%" if value is not None else "n/a"


def render_scorecard(case: BenchmarkCase, result: EvaluationResult, summary_text: str | None) -> str:
    """Renders a hybrid Markdown scorecard + judge prompt for fast manual/LLM review."""
    lines = [
        f"# Benchmark Scorecard — `{case.id}` ({result.model})",
        "",
        f"- **Timestamp:** `{result.timestamp}`",
        f"- **Git SHA:** `{result.git_sha}`",
        f"- **Mode:** `{case.mode}` (expects rejection: `{case.expects_rejection}`)",
        f"- **Verdict:** `{result.verdict}` | **Hallucinations:** `{result.hallucinations if result.hallucinations is not None else 'pending'}`",
        "",
        "## Automated Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| STT WER | {_fmt_pct(result.wer)} |",
        f"| Domain Term Recall | {_fmt_pct(result.term_recall)} |",
        f"| Negative Rejection Pass | {result.rejection_pass if result.rejection_pass is not None else 'n/a'} |",
        f"| Structural Pass | {result.structural.passed if result.structural is not None else 'n/a'} |",
        f"| Fact Keyword Pre-Score | {_fmt_pct(result.fact_keyword_recall)} ({len(result.matched_facts)}/{len(case.expected_facts)}) |",
        f"| Transcription Time (s) | {result.transcription_seconds if result.transcription_seconds is not None else 'n/a'} |",
        f"| Summarization Time (s) | {result.summarization_seconds if result.summarization_seconds is not None else 'n/a'} |",
        f"| Summary Words / Compression | {result.summary_words if result.summary_words is not None else 'n/a'} ({_fmt_pct(result.compression_ratio)}) |",
    ]

    if result.missing_terms:
        lines.extend(["", f"**Missing Domain Terms:** {', '.join(result.missing_terms)}"])

    if result.structural is not None and not result.structural.passed:
        lines.extend(
            [
                "",
                "### Structural Issues",
                f"- Missing headers: {', '.join(result.structural.missing_headers) or 'none'}",
                f"- Leaked tags: {', '.join(result.structural.leaked_tags) or 'none'}",
                f"- Empty sections: {', '.join(result.structural.empty_sections) or 'none'}",
            ]
        )

    if case.expected_facts:
        matched_set = set(result.matched_facts)
        lines.extend(["", "## Atomic Fact Checklist (Auto Pre-Check)", ""])
        for fact in case.expected_facts:
            mark = "x" if fact.id in matched_set else " "
            lines.append(f"- [{mark}] `{fact.id}`: {fact.description}")

    if not case.expects_rejection and summary_text is not None:
        lines.extend(
            [
                "",
                "## Hybrid Judge Prompt (Copy-Paste to Frontier Model or Review Manually)",
                "",
                "```text",
                f"Evaluate the candidate summary for case '{case.id}' ({case.title}) against reference.srt and gold_summary.md.",
                "1. Semantic Fact Recall: Count how many of the listed atomic facts are accurately captured (even if paraphrased).",
                "2. Hallucinations: List any claim, number, name, or causal statement NOT grounded in reference.srt (count = N).",
                "3. Entity Reconciliation: Note any broken STT phonetic variants left unfixed.",
                "4. Verdict: Recommend 'accept', 'minor_edit', or 'reject' with a 2-sentence rationale.",
                "```",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def append_result(results_path: Path, result: EvaluationResult) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")


def format_report(results_path: Path) -> str:
    """Formats a Markdown comparison table + aggregate rejection rate from results.jsonl."""
    if not results_path.is_file():
        return f"No benchmark results recorded yet at {results_path}."

    rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return f"No benchmark results recorded yet at {results_path}."

    header = [
        "| SHA | Case | Model | WER | Terms | Struct | Facts (kw) | Halluc. | Sum (s) | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    body: list[str] = []
    reviewed = 0
    rejected = 0
    for row in rows:
        verdict = str(row.get("verdict", "pending"))
        if verdict in ("accept", "minor_edit", "reject"):
            reviewed += 1
            if verdict == "reject":
                rejected += 1
        struct_val = row.get("rejection_pass") if row.get("expects_rejection") else row.get("structural_pass")
        struct_str = "PASS" if struct_val is True else ("FAIL" if struct_val is False else "n/a")
        body.append(
            f"| `{row.get('git_sha', '?')}` | `{row.get('case_id', '?')}` | `{row.get('model', '?')}` "
            f"| {_fmt_pct(row.get('wer'))} | {_fmt_pct(row.get('term_recall'))} | {struct_str} "
            f"| {_fmt_pct(row.get('fact_keyword_recall'))} "
            f"| {row.get('hallucinations') if row.get('hallucinations') is not None else '-'} "
            f"| {row.get('summarization_seconds') if row.get('summarization_seconds') is not None else '-'} "
            f"| `{verdict}` |"
        )

    summary_line = (
        f"\nReviewed runs: {reviewed} | Rejected: {rejected} ({rejected / reviewed * 100:.1f}% rejection rate)"
        if reviewed
        else "\nReviewed runs: 0 (no human verdicts recorded yet)"
    )
    return "\n".join(header + body) + summary_line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate clerk benchmark runs and log metrics.")
    parser.add_argument("--case", type=Path, help="Path to benchmark case directory (containing case.json).")
    parser.add_argument("--run-dir", type=Path, help="Directory containing clerk run outputs (.srt, .md, _metadata.json).")
    parser.add_argument("--transcript", type=Path, help="Explicit path to produced .srt transcript.")
    parser.add_argument("--summary", type=Path, help="Explicit path to produced .md summary.")
    parser.add_argument("--metadata", type=Path, help="Explicit path to produced _metadata.json.")
    parser.add_argument("--model", type=str, help="LLM model name override (defaults to _metadata.json).")
    parser.add_argument("--verdict", choices=VALID_VERDICTS, default="pending", help="Human review verdict.")
    parser.add_argument("--hallucinations", type=int, default=None, help="Manual/judge hallucination count.")
    parser.add_argument("--notes", type=str, default="", help="Short note about this run or change.")
    parser.add_argument("--record", action="store_true", help="Append evaluation row to results JSONL ledger.")
    parser.add_argument("--results-file", type=Path, default=DEFAULT_RESULTS_FILE, help="Path to results.jsonl.")
    parser.add_argument("--report", action="store_true", help="Print Markdown summary table from results.jsonl.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.report:
        print(format_report(args.results_file))
        return 0

    if args.case is None:
        parser.error("--case is required unless --report is specified.")
    if args.run_dir is not None and not args.run_dir.is_dir():
        parser.error(f"--run-dir does not exist or is not a directory: {args.run_dir}")
    for flag_name, path_val in (
        ("--transcript", args.transcript),
        ("--summary", args.summary),
        ("--metadata", args.metadata),
    ):
        if path_val is not None and not path_val.is_file():
            parser.error(f"{flag_name} does not exist or is not a file: {path_val}")

    case = load_case(args.case)
    transcript_path, summary_path, metadata_path = _discover_run_artifacts(
        args.run_dir,
        args.transcript,
        args.summary,
        args.metadata,
    )
    result, summary_text = evaluate_run(
        case=case,
        transcript_path=transcript_path,
        summary_path=summary_path,
        metadata_path=metadata_path,
        model=args.model,
        verdict=args.verdict,
        hallucinations=args.hallucinations,
        notes=args.notes,
    )
    scorecard = render_scorecard(case, result, summary_text)
    if args.run_dir is not None and args.run_dir.is_dir():
        (args.run_dir / "scorecard.md").write_text(scorecard, encoding="utf-8")
    print(scorecard)

    if args.record:
        append_result(args.results_file, result)
        print(f"Recorded result to {args.results_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
