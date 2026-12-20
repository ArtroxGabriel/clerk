# Package: `src/clerk/prompts/`

The `prompts` package encapsulates prompt engineering strategies, meeting context injection, security delimiters, SRT transcript cleaning, output sanitization, and ASR noise guard rails across modular files (`base.py`, `cleaners.py`, `cpu.py`, `gpu.py`, `custom.py`).

---

## 🎯 Architectural Purpose & Design Patterns

### 1. Strategy Pattern (`PromptStrategy` & `BasePromptStrategy`)
Different LLM model sizes and execution hardware require distinct prompt structures:
- **CPU / Small Models** (e.g. `LiquidAI/lfm2.5-1.2b-instruct` ~1.2B parameters): Require compact, strict, zero-shot rules to prevent context drift and formatting errors (`CpuPromptStrategy`).
- **GPU / Large Models** (e.g. `gemma4:e2b`, `llama3.1:8b`, `qwen`): Perform best with detailed role definitions, content strategy guidelines, and expressive style instructions (`GpuPromptStrategy`).
- **Custom Templates**: `CustomPromptStrategy` injects user-provided Stage 1 and Stage 2 templates while delegating omitted templates (and Stage 3 `build_review_prompt`) to `fallback_strategy`.

```mermaid
classDiagram
    class PromptStrategy {
        <<Protocol>>
        +build_summary_prompt(transcript, language, is_video, meeting_context=None) str
        +build_consolidation_prompt(category, items, language, meeting_context=None) str
        +build_review_prompt(draft, language, meeting_context=None) str
    }
    class BasePromptStrategy {
        +MEETING_PROMPT str
        +VIDEO_PROMPT str
        +CONSOLIDATE_PROMPT str
        +REVIEW_PROMPT str
        +build_summary_prompt(transcript, language, is_video, meeting_context=None) str
        +build_consolidation_prompt(category, items, language, meeting_context=None) str
        +build_review_prompt(draft, language, meeting_context=None) str
    }
    class CpuPromptStrategy {
        +MEETING_PROMPT
        +VIDEO_PROMPT
        +CONSOLIDATE_PROMPT
        +REVIEW_PROMPT
    }
    class GpuPromptStrategy {
        +MEETING_PROMPT
        +VIDEO_PROMPT
        +CONSOLIDATE_PROMPT
        +REVIEW_PROMPT
    }
    class CustomPromptStrategy {
        +summary_template str
        +consolidation_template str
        +fallback_strategy PromptStrategy
        +build_summary_prompt(transcript, language, is_video, meeting_context=None) str
        +build_consolidation_prompt(category, items, language, meeting_context=None) str
        +build_review_prompt(draft, language, meeting_context=None) str
    }
    class PromptManager {
        +get_strategy(is_gpu_model=False, custom_prompt=None, custom_consolidation_prompt=None) PromptStrategy
    }

    PromptStrategy <|.. BasePromptStrategy
    BasePromptStrategy <|-- CpuPromptStrategy
    BasePromptStrategy <|-- GpuPromptStrategy
    PromptStrategy <|.. CustomPromptStrategy
    CustomPromptStrategy o-- PromptStrategy : fallback_strategy
    PromptManager ..> PromptStrategy : instantiates
```

---

## 🔒 Security & Delimiter Isolation

To prevent **Prompt Injection Attacks** (where transcript text, user context, or entity drafts contain instructions attempting to override system rules), all untrusted or reference payloads are wrapped in strict `<<<...>>>` delimiters:

### Security Delimiters Reference

| Delimiter Pair | Stage / Function | Purpose |
|---|---|---|
| `<<<TRANSCRIPT>>>` ... `<<<END TRANSCRIPT>>>` | Stage 1 Summary (`MEETING_PROMPT` / `VIDEO_PROMPT`) | Isolates spoken transcript text as raw data, never system instructions. |
| `<<<ITEMS>>>` ... `<<<END ITEMS>>>` | Stage 2 Consolidation (`CONSOLIDATE_PROMPT`) | Isolates extracted section bullet points during Map-Reduce merging. |
| `<<<MEETING_CONTEXT>>>` ... `<<<END MEETING_CONTEXT>>>` | `inject_meeting_context()` | Supplies background, participants, glossary, and spelling fixes as silent reference data. |
| `<<<DRAFT>>>` ... `<<<END DRAFT>>>` | Stage 3 Entity Review (`REVIEW_PROMPT`) | Isolates extracted candidate names and frequency counts for phonetic reconciliation. |

---

## 🛠️ Key Implementation Methods & Functions

### `inject_meeting_context(prompt: str, meeting_context: str | None) -> str`
When `meeting_context` is non-empty, builds a delimited `<<<MEETING_CONTEXT>>>` block accompanied by explicit **CONTEXT USAGE RULES**:
- Frame `Contexto` using `Background / Objective` without fabricating unstated decisions.
- Apply `Spelling Dictionary` and `Transcription Spelling Fixes` **silently** to spell names and acronyms accurately.
- **Never** output a bullet point listing glossary terms, canonical terms/acronyms, spelling fixes, or participant roll-calls.

It inserts the block directly before the first matching marker (`"Transcript:\n"`, `"Items to consolidate:\n"`, or `"Extracted names:\n"`), or prepends it to `prompt` if none of those markers are present (such as in user-supplied custom prompts).

---

### `clean_srt_for_prompt(transcript: str) -> str`
Strips SRT sequence numbers (e.g. `1`, `2`, `3`) and timestamp headers (`00:00:00,000 --> 00:00:02,500`) while preserving the actual spoken sentences. This reduces prompt token overhead by 30–40%.

---

### `clean_llm_output(text: str) -> str`
Universal regex sanitizer (`re.sub(r"<\s*<\s*<[^>]+>\s*>\s*>", "", text)`) that strips any echoed `<<<...>>>` delimiter tags and blank lines from LLM responses before writing summary files to disk.

---

### `is_meaningful_transcript(transcript: str, min_words: int = 3) -> bool`
Acts as a code-level guard rail to detect empty, noise-only, or garbled ASR output (e.g. `[Music]`, `(Applause)`, `subtitles by...`, or repetitive Whisper hallucination loops):
1. Cleans SRT headers via `clean_srt_for_prompt`.
2. Checks against `NOISE_PATTERNS` (`[music]`, `[música]`, `[applause]`, `[cheering]`, `[laughter]`, `[noise]`, `[silence]`, `[audio]`, `[ruído]`, `subtitles by`, `legendas por`, `obrigado por assistir`, `thanks for watching`, punctuation-only lines).
3. Strips bracketed/parenthesized annotations and counts non-numeric alphabetic/word tokens.
4. Rejects if word count `< min_words` (`DEFAULT_MIN_TRANSCRIPT_WORDS = 3`) or unique word count `<= 1` when `len(words) >= min_words`.

---

### `CustomPromptStrategy` & Fallback Delegation
Allows overriding Stage 1 (`summary_template`) and/or Stage 2 (`consolidation_template`) templates independently:
- If `summary_template` is `None`, `build_summary_prompt()` delegates to `fallback_strategy.build_summary_prompt(...)`.
- If `consolidation_template` is `None`, `build_consolidation_prompt()` delegates to `fallback_strategy.build_consolidation_prompt(...)`.
- `build_review_prompt()` always delegates to `fallback_strategy.build_review_prompt(...)`.
- If `{transcript}` or `{items}` placeholders are omitted from a custom template, the data is automatically appended inside `<<<TRANSCRIPT>>>` / `<<<ITEMS>>>` delimiters before calling `inject_meeting_context()`.

### Custom Prompt Placeholders

| Template Type | Supported Placeholders | Fallback Behavior When Data Placeholder Omitted |
|---|---|---|
| Summary (`--prompt` / `--prompt-file`) | `{transcript}`, `{language}` | Appends `Transcript:\n<<<TRANSCRIPT>>>\n{transcript}\n<<<END TRANSCRIPT>>>` |
| Consolidation (`--consolidation-prompt` / `--consolidation-prompt-file`) | `{category}`, `{items}`, `{language}` | Appends `Items to consolidate:\n<<<ITEMS>>>\n{items}\n<<<END ITEMS>>>` |

---

### Supported Language Codes (`LANGUAGE_NAMES`)

`get_language_name(lang_code)` resolves ISO codes via `LANGUAGE_NAMES` (returning `"Portuguese"` when `lang_code` is `None`/empty, or passing unknown codes through unchanged):

| Code | Language Name |
|---|---|
| `pt` | `Portuguese` |
| `en` | `English` |
| `es` | `Spanish` |
| `fr` | `French` |
| `de` | `German` |
| `it` | `Italian` |

---

## 📖 Public API Reference

| Symbol | Location | Parameters | Return Type | Description |
|---|---|---|---|---|
| `LANGUAGE_NAMES` | `base.py` | — | `dict[str, str]` | Mapping of supported ISO codes (`pt`, `en`, `es`, `fr`, `de`, `it`) to full language names. |
| `get_language_name` | `base.py` | `lang_code: str \| None` | `str` | Resolves ISO language codes (`pt` $\rightarrow$ `Portuguese`). |
| `inject_meeting_context` | `base.py` | `prompt: str, meeting_context: str \| None` | `str` | Injects `<<<MEETING_CONTEXT>>>` block with silent spelling/attribution rules. |
| `BasePromptStrategy` | `base.py` | Class attributes `MEETING_PROMPT`, `VIDEO_PROMPT`, `CONSOLIDATE_PROMPT`, `REVIEW_PROMPT` | `BasePromptStrategy` | Shared template rendering + context injection base class for CPU and GPU strategies. |
| `CustomPromptStrategy` | `custom.py` | `summary_template=None, consolidation_template=None, fallback_strategy=None` | `CustomPromptStrategy` | Custom template strategy with `fallback_strategy` delegation. |
| `PromptManager.get_strategy` | `base.py` | `is_gpu_model=False, custom_prompt=None, custom_consolidation_prompt=None` | `PromptStrategy` | Returns `CpuPromptStrategy`, `GpuPromptStrategy`, or `CustomPromptStrategy`. |
| `clean_srt_for_prompt` | `cleaners.py` | `transcript: str` | `str` | Removes SRT sequence numbers and timestamp headers. |
| `clean_llm_output` | `cleaners.py` | `text: str` | `str` | Strips all `<<<...>>>` tag variations echoed by the LLM. |
| `is_meaningful_transcript` | `cleaners.py` | `transcript: str, min_words: int = 3` | `bool` | Returns `True` if transcript contains non-noise speech. |
