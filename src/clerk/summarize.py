from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher

from .backends import (
    DEFAULT_LLM_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    LLMBackend,
    OllamaBackend,
    get_backend,
)
from .backends.ollama import UNLOAD_TIMEOUT_SECONDS
from .prompts import (
    PromptManager,
    PromptStrategy,
    clean_srt_for_prompt,
    get_language_name,
    is_meaningful_transcript,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_WORDS_PER_CHUNK = 2000


def split_transcript_smart(
    transcript: str,
    max_words: int = DEFAULT_MAX_WORDS_PER_CHUNK,
) -> list[str]:
    """Splits transcript into chunks without breaking mid-sentence, word, or phrase."""
    cleaned = clean_srt_for_prompt(transcript)
    if not cleaned:
        return []

    lines = cleaned.splitlines()
    units: list[str] = []

    for line in lines:
        line_str = line.strip()
        if not line_str:
            continue
        sub_sentences = re.split(r"(?<=[.!?])\s+", line_str)
        for s in sub_sentences:
            if s.strip():
                units.append(s.strip())

    chunks: list[str] = []
    current_chunk: list[str] = []
    current_word_count = 0

    for unit in units:
        words = unit.split()
        unit_word_count = len(words)
        if not words:
            continue

        if unit_word_count > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_word_count = 0

            clauses = re.split(r"(?<=[,;:])\s+", unit)
            if len(clauses) == 1:
                for i in range(0, len(words), max_words):
                    chunks.append(" ".join(words[i : i + max_words]))
            else:
                sub_chunk: list[str] = []
                sub_count = 0
                for clause in clauses:
                    c_words = clause.split()
                    if not c_words:
                        continue
                    if sub_count + len(c_words) > max_words and sub_chunk:
                        chunks.append(" ".join(sub_chunk))
                        sub_chunk = [clause]
                        sub_count = len(c_words)
                    else:
                        sub_chunk.append(clause)
                        sub_count += len(c_words)
                if sub_chunk:
                    chunks.append(" ".join(sub_chunk))
            continue

        if current_word_count + unit_word_count > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
            current_chunk = [unit]
            current_word_count = unit_word_count
        else:
            current_chunk.append(unit)
            current_word_count += unit_word_count

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


split_transcript_by_words = split_transcript_smart


@dataclass(frozen=True)
class SummaryConfig:
    sections: list[str]
    primary_section: str


VIDEO_CONFIG = SummaryConfig(
    sections=["Resumo geral", "Principais tópicos", "Momentos importantes", "Conclusões ou mensagens finais"],
    primary_section="Resumo geral",
)
MEETING_CONFIG = SummaryConfig(
    sections=["Contexto", "Pauta e discussões", "Decisões", "Encaminhamentos", "Pendências"],
    primary_section="Contexto",
)


def get_summary_config(is_video: bool) -> SummaryConfig:
    return VIDEO_CONFIG if is_video else MEETING_CONFIG


def format_empty_fallback(section: str, primary_section: str) -> str:
    return f"* Nenhum {section.lower()} registrado." if section == primary_section else "* Nenhuma registrada."


def normalize_markdown_bullets(text: str) -> str:
    """Normalizes leading `- ` or numbered markdown list markers to `* ` outside headers."""
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            lines.append(line)
            continue
        lines.append(re.sub(r"^(\s*)(?:[-+]|\d+\.)\s+", r"\1* ", line))
    return "\n".join(lines)


def unload_ollama_model(
    model_name: str,
    base_url: str,
    timeout_seconds: float = UNLOAD_TIMEOUT_SECONDS,
) -> None:
    """Unload model from Ollama memory by posting keep_alive: 0."""
    OllamaBackend(model_name=model_name, base_url=base_url, timeout_seconds=timeout_seconds).cleanup()


def parse_summary_sections(summary: str, is_video: bool = False) -> dict[str, list[str]]:
    config = get_summary_config(is_video)
    sections: dict[str, list[str]] = {sec: [] for sec in config.sections}
    current_section: str | None = None

    regex_pattern = (
        r"^#{1,4}\s*(?:\*\*|__)?(?:\d+[\.\)]\s*)?("
        + "|".join(re.escape(sec) for sec in config.sections)
        + r")\b"
    )

    for line in summary.splitlines():
        line_strip = line.strip()
        if not line_strip:
            continue

        header_match = re.match(regex_pattern, line_strip, re.IGNORECASE)

        if header_match:
            matched_name = header_match.group(1).lower()
            for key in sections:
                if key.lower() == matched_name:
                    current_section = key
                    break
            continue

        if current_section:
            item_match = re.match(r"^([-*]|\d+\.)\s*(.*)$", line_strip)
            content = item_match.group(2).strip() if item_match else line_strip
            lower_content = content.lower()

            if content and not any(
                phrase in lower_content
                for phrase in [
                    "nenhuma registrada",
                    "nenhum contexto",
                    "nenhum encaminhamento",
                    "nenhum ponto",
                    "nenhum resumo",
                    "nenhuma decisão",
                    "nenhuma pendência",
                    "não foram registradas decisões",
                    "não foram tomadas decisões",
                    "não foram formalizadas decisões",
                    "não houve registro de decisão",
                    "não houve decisões",
                    "sem pendências formais",
                    "não há",
                    "none registered",
                    "no summary",
                ]
            ):
                sections[current_section].append(content)

    return sections


def _call_ollama_generate(
    prompt: str,
    model_name: str,
    base_url: str,
    timeout_seconds: float,
) -> str:
    backend = OllamaBackend(model_name=model_name, base_url=base_url, timeout_seconds=timeout_seconds)
    return backend.generate(prompt)


def _process_chunks(
    chunks: list[str],
    prompt_strategy: PromptStrategy,
    backend: LLMBackend,
    lang_name: str,
    is_video: bool,
    config: SummaryConfig,
    model_name: str = DEFAULT_LLM_MODEL,
    progress_callback: Callable[[str], None] | None = None,
    meeting_context: str | None = None,
) -> dict[str, list[str]]:
    """Generates and parses section items for each transcript chunk."""
    combined_sections: dict[str, list[str]] = {sec: [] for sec in config.sections}
    for i, chunk in enumerate(chunks):
        logger.info("Summarizing chunk %d/%d...", i + 1, len(chunks))
        if progress_callback:
            progress_callback(f"Summarizing chunk {i + 1}/{len(chunks)} with {model_name}...")
        prompt = prompt_strategy.build_summary_prompt(
            transcript=chunk,
            language=lang_name,
            is_video=is_video,
            meeting_context=meeting_context,
        )
        summary = backend.generate(prompt)
        if summary:
            chunk_sections = parse_summary_sections(summary, is_video=is_video)
            for sec, items in chunk_sections.items():
                if sec in combined_sections:
                    combined_sections[sec].extend(items)
    return combined_sections


def _consolidate_sections(
    combined_sections: dict[str, list[str]],
    prompt_strategy: PromptStrategy,
    backend: LLMBackend,
    lang_name: str,
    config: SummaryConfig,
    model_name: str = DEFAULT_LLM_MODEL,
    progress_callback: Callable[[str], None] | None = None,
    meeting_context: str | None = None,
) -> str:
    """Consolidates accumulated section items into structured markdown."""
    logger.info("Consolidating section summaries...")
    summaries: dict[str, str] = {}
    for idx, sec in enumerate(config.sections, start=1):
        items = combined_sections.get(sec, [])
        if not items:
            summaries[sec] = format_empty_fallback(sec, config.primary_section)
            continue

        if progress_callback:
            progress_callback(f"Consolidating section {idx}/{len(config.sections)} ({sec}) with {model_name}...")
        items_text = "\n".join(f"* {item}" for item in items)
        prompt = prompt_strategy.build_consolidation_prompt(
            category=sec,
            items=items_text,
            language=lang_name,
            meeting_context=meeting_context,
        )
        content = backend.generate(prompt)
        normalized_content = normalize_markdown_bullets(content) if content else ""
        summaries[sec] = normalized_content or format_empty_fallback(sec, config.primary_section)

    return "\n\n".join(f"## {sec}\n{summaries[sec]}" for sec in config.sections).strip()


_ENTITY_CANDIDATE_PATTERN = re.compile(
    r"\b[A-ZÀ-Ý][A-Za-zÀ-ÿ]+(?:\s+[A-ZÀ-Ý][A-Za-zÀ-ÿ]+)*\b"
)
_NON_REPLACEMENT_CANONICALS = frozenset(
    {
        "none",
        "n/a",
        "na",
        "no change",
        "unchanged",
        "no correction",
        "no correction needed",
        "no variant",
        "no variant found",
        "same",
        "keep",
        "nenhum",
        "nenhuma",
        "ninguem",
    }
)
_MIN_ENTITY_SIMILARITY = 0.72
_MIN_TOKEN_SIMILARITY = 0.65


def _normalize_for_similarity(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower().strip()


def _is_valid_entity_replacement(wrong: str, canonical: str) -> bool:
    """Validates that an LLM-proposed Stage-3 replacement is a real phonetic variant."""
    if not wrong or not canonical or len(wrong) < 3:
        return False
    if wrong.lower() == canonical.lower():
        return False
    # Only reconcile proper names, organizations, or acronyms (never pure lowercase words)
    if not any(ch.isupper() for ch in wrong):
        return False
    # Reject LLM parenthetical meta-commentary or inline Markdown emphasis
    if any(ch in canonical or ch in wrong for ch in ("(", ")", "*")):
        return False
    norm_wrong = _normalize_for_similarity(wrong)
    norm_canonical = _normalize_for_similarity(canonical)
    if not norm_wrong or not norm_canonical or norm_canonical in _NON_REPLACEMENT_CANONICALS:
        return False
    if max(len(norm_wrong), len(norm_canonical)) > 2 * min(len(norm_wrong), len(norm_canonical)):
        return False
    if SequenceMatcher(None, norm_wrong, norm_canonical).ratio() < _MIN_ENTITY_SIMILARITY:
        return False
    # For multi-word/hyphenated names, ensure differing tokens themselves are phonetically close
    wrong_tokens = [t for t in re.split(r"[\s-]+", norm_wrong) if t]
    canon_tokens = [t for t in re.split(r"[\s-]+", norm_canonical) if t]
    if len(wrong_tokens) == len(canon_tokens) and len(wrong_tokens) > 1:
        diff_pairs = [(w, c) for w, c in zip(wrong_tokens, canon_tokens, strict=True) if w != c]
        if any(SequenceMatcher(None, w, c).ratio() < _MIN_TOKEN_SIMILARITY for w, c in diff_pairs):
            return False
    return True


def _extract_candidate_entities(text: str) -> str:
    """Extracts sorted unique mid-sentence capitalized names and entities with frequency counts."""
    lines = [
        re.sub(r"^[*+-]\s*(?:\*\*[^*]+\*\*|\[[^\]]+\]:?|[A-ZÀ-Ý][a-zà-ÿ]+:)?\s*", "", line)
        for line in text.splitlines()
        if not line.startswith("#")
    ]
    body = "\n".join(lines)
    counts: Counter[str] = Counter()
    for match in _ENTITY_CANDIDATE_PATTERN.finditer(body):
        entity = match.group(0).strip()
        if len(entity) < 4:
            continue
        if " " not in entity:
            # Skip single capitalized words at line/sentence starts to avoid flooding REVIEW_PROMPT
            prefix = body[: match.start()].rstrip(" \"'([{\u2014\u2013-")
            if not prefix or prefix[-1] in "\n.!?:;":
                continue
        counts[entity] += 1
    sorted_items = sorted(counts.items(), key=lambda x: x[0].lower())
    return "\n".join(f"- {name} ({count}x)" for name, count in sorted_items)


def _replace_entity_safely(text: str, wrong: str, canonical: str) -> str:
    """Replaces wrong entity with canonical without doubling an already-present leading prefix."""
    wrong_tokens = wrong.split()
    canon_tokens = canonical.split()
    if len(canon_tokens) > len(wrong_tokens):
        trailing = " ".join(canon_tokens[-len(wrong_tokens) :])
        if (
            SequenceMatcher(
                None,
                _normalize_for_similarity(wrong),
                _normalize_for_similarity(trailing),
            ).ratio()
            >= _MIN_TOKEN_SIMILARITY
        ):
            prefix_tokens = canon_tokens[: -len(wrong_tokens)]
            prefix_pattern = r"\s+".join(re.escape(tok) for tok in prefix_tokens)
            pattern = rf"(?:\b{prefix_pattern}\s+)?\b{re.escape(wrong)}\b"
            return re.sub(pattern, canonical, text, flags=re.IGNORECASE)
    return re.sub(rf"\b{re.escape(wrong)}\b", canonical, text, flags=re.IGNORECASE)


def _review_consolidated_summary(
    draft: str,
    transcript: str,
    prompt_strategy: PromptStrategy,
    backend: LLMBackend,
    lang_name: str,
    model_name: str = DEFAULT_LLM_MODEL,
    progress_callback: Callable[[str], None] | None = None,
    meeting_context: str | None = None,
) -> str:
    """Extracts phonetic entity replacement pairs via LLM and applies them across the draft."""
    logger.info("Reviewing consolidated summary for entity consistency...")
    if progress_callback:
        progress_callback(f"Reviewing entity consistency with {model_name}...")
    candidates = _extract_candidate_entities(f"{transcript}\n{draft}")
    prompt = prompt_strategy.build_review_prompt(
        draft=candidates or draft, language=lang_name, meeting_context=meeting_context
    )
    mapping_output = backend.generate(prompt)
    if not mapping_output:
        return draft

    logger.debug("Entity review output:\n%s", mapping_output)
    updated = draft
    for raw_line in mapping_output.splitlines():
        line = re.sub(r"^[-*•\d.)\s`]+|[`\s]+$", "", raw_line)
        if "->" not in line:
            continue
        lhs, canonical = (
            re.sub(r"\s*\(\d+x\)$", "", part.strip(" `'\"*_")) for part in line.split("->", 1)
        )
        if not canonical or canonical.upper() == "NONE":
            continue
        for wrong in re.split(r"\s*[,;/]\s*", lhs):
            wrong_clean = re.sub(r"\s*\(\d+x\)$", "", wrong.strip(" `'\"*_"))
            if _is_valid_entity_replacement(wrong_clean, canonical):
                updated = _replace_entity_safely(updated, wrong_clean, canonical)
    return updated


def summarize_transcript(
    transcript: str,
    model_name: str = DEFAULT_LLM_MODEL,
    base_url: str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_words_per_chunk: int = DEFAULT_MAX_WORDS_PER_CHUNK,
    language: str = "pt",
    is_video: bool = False,
    is_gpu_model: bool = False,
    custom_prompt: str | None = None,
    custom_consolidation_prompt: str | None = None,
    backend: LLMBackend | None = None,
    progress_callback: Callable[[str], None] | None = None,
    meeting_context: str | None = None,
    cleanup_backend: bool = True,
) -> str:
    """Generates structured summary for a transcript using an LLM backend."""
    cleaned_transcript = clean_srt_for_prompt(transcript)
    if not transcript or not transcript.strip() or not is_meaningful_transcript(transcript):
        logger.error("Transcript is empty, garbled, or contains insufficient speech content")
        raise ValueError("transcript is empty")

    lang_name = get_language_name(language)
    config = get_summary_config(is_video)

    if not is_gpu_model:
        lower_m = model_name.lower()
        if any(kw in lower_m for kw in ("llama3", "qwen", "gemma", "gpu", "cuda", "4b", "7b", "8b")):
            is_gpu_model = True

    prompt_strategy = PromptManager.get_strategy(
        is_gpu_model=is_gpu_model,
        custom_prompt=custom_prompt,
        custom_consolidation_prompt=custom_consolidation_prompt,
    )
    active_backend = backend or get_backend(
        "ollama",
        model_name=model_name,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
    )

    words = cleaned_transcript.split()
    try:
        if len(words) <= max_words_per_chunk:
            prompt = prompt_strategy.build_summary_prompt(
                transcript=cleaned_transcript,
                language=lang_name,
                is_video=is_video,
                meeting_context=meeting_context,
            )
            content = active_backend.generate(prompt)
            if content:
                return normalize_markdown_bullets(content)
            logger.error("LLM backend returned empty response")
            raise RuntimeError("empty summary")

        logger.info(
            "Transcript length (%d words) exceeds chunk size (%d). Processing in chunks...",
            len(words),
            max_words_per_chunk,
        )
        chunks = split_transcript_smart(cleaned_transcript, max_words_per_chunk)
        combined_sections = _process_chunks(
            chunks,
            prompt_strategy,
            active_backend,
            lang_name,
            is_video,
            config,
            model_name,
            progress_callback,
            meeting_context=meeting_context,
        )
        draft = _consolidate_sections(
            combined_sections,
            prompt_strategy,
            active_backend,
            lang_name,
            config,
            model_name,
            progress_callback,
            meeting_context=meeting_context,
        )
        return _review_consolidated_summary(
            draft,
            cleaned_transcript,
            prompt_strategy,
            active_backend,
            lang_name,
            model_name,
            progress_callback,
            meeting_context=meeting_context,
        )
    finally:
        if cleanup_backend:
            active_backend.cleanup()
