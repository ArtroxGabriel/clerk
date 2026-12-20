# `clerk` Quality Benchmark Suite

A lightweight, repeatable hybrid evaluation suite to quantify whether changes to `clerk` (Whisper settings, VAD, hotwords, chunking, prompts, or Ollama models) improve or degrade transcription and summarization quality.

## Golden Cases

| Case ID | Scenario | Language | Mode | What It Tests |
|---|---|---|---|---|
| `01_en_tech_multichunk` | 17m English System Design video (`v3yiCJl77U8`) | `en` -> `pt` | `video` | Multi-chunk Stage 1 + Stage 2 consolidation, high factual density, numbers, phonetic entity reconciliation |
| `03_short_single_chunk` | 10m PT-BR `Git // Dicionário do Programador` (`za5KWZ5pRag`, 1,690 words) | `pt` -> `pt` | `video` | Single-chunk Stage 1 summarization and PT-BR STT accuracy |
| `04_negative_noise` | 20s synthetic silence/noise WAV | `pt` | `video` | Guard-rail rejection (`is_meaningful_transcript`), ensuring zero hallucinated summaries |
| `05_en_tech_multichunk_en` | 17m English System Design video (`v3yiCJl77U8`, same as Case 01) | `en` -> `en` | `video` | Isolates multi-chunk Stage 1 + Stage 2 consolidation from cross-lingual (`en` -> `pt`) translation degradation |

*(Case `02_pt_meeting_ata` is reserved for a future non-NDA / synthetic PT-BR meeting recording.)*

## Metrics Tracked

### 1. Automated (Deterministic — `benchmarks/evaluate.py`)
- **STT WER** (`wer`): Normalized word-level Levenshtein error rate against `reference.srt`.
- **Domain Term Recall** (`term_recall`): Fraction of `expected_terms` found in the produced transcript.
- **Guard-Rail Rejection** (`rejection_pass`): For negative cases (`expects_rejection: true`), verifies the pipeline short-circuited without fabricating a summary.
- **Structural Pass** (`structural_pass`):
  - Exact required `##` Markdown headers present (4 for `video`, 5 for `meeting`).
  - Zero leaked delimiter tags (`<<<TRANSCRIPT>>>`, `<<<ITEMS>>>`, `<<<MEETING_CONTEXT>>>`) or reasoning tags (`<think>`).
  - No unexpected empty sections (`Nenhuma registrada` when facts exist).
- **Fact Keyword Pre-Score** (`fact_keyword_recall`): Automated regex/keyword hit rate across `expected_facts` in `case.json`.
- **Operational Metrics**: `transcription_seconds`, `summarization_seconds`, `summary_words`, `compression_ratio` (read from `clerk`'s `_metadata.json`).

### 2. Human / Hybrid Review (Scorecard)
For each evaluated run, `evaluate.py` generates a Markdown scorecard (`<run_dir>/scorecard.md`) containing:
- Deterministic metric summary.
- The case's atomic fact checklist (for fast 2-minute semantic verification).
- A copy-pasteable Judge Prompt comparing the candidate summary against `reference.srt` and `gold_summary.md`.
- A verdict field (`accept` | `minor_edit` | `reject`) recorded into `benchmarks/results.jsonl` to track **rejection rate** across commits.

## Quick Start

### 1. Run `clerk` on a benchmark case
```bash
# Example: summarize-only on Case 01 using a candidate model
uv run clerk --gpu --video --summarize-only --language pt --force \
  --llm-model gemma4:e2b \
  --output-dir benchmarks/runs/01_gemma4_e2b \
  benchmarks/cases/01_en_tech_multichunk/reference.srt
```

For Case 04 (negative noise), generate the deterministic 20s noise clip first. Use `|| true` if chaining with `evaluate.py`, since Whisper/VAD is expected to abort cleanly with `empty transcript`:
```bash
bash benchmarks/cases/04_negative_noise/generate_audio.sh
uv run clerk --gpu --video --language pt --force \
  --output-dir benchmarks/runs/04_gemma4_e2b \
  benchmarks/cases/04_negative_noise/input.wav || true
```

### 2. Evaluate the run and log to `results.jsonl`
```bash
uv run python benchmarks/evaluate.py \
  --case benchmarks/cases/01_en_tech_multichunk \
  --run-dir benchmarks/runs/01_gemma4_e2b \
  --model gemma4:e2b \
  --verdict accept \
  --hallucinations 0 \
  --notes "baseline gpu preset" \
  --record
```

Omit `--record` for a dry-run preview; omit `--verdict` to leave the human verdict as `pending` while reviewing `<run_dir>/scorecard.md`.

### 3. View history / compare commits
```bash
uv run python benchmarks/evaluate.py --report
```
