from __future__ import annotations

from clerk import _core

DEFAULT_MIN_TRANSCRIPT_WORDS = 3


def clean_srt_for_prompt(transcript: str) -> str:
    """Removes SRT sequence numbers and timestamp headers for clean LLM prompt input."""
    return _core.clean_srt_for_prompt(transcript)


def clean_llm_output(text: str) -> str:
    """Strips any <<<text>>> delimiter tags echoed by the LLM."""
    return _core.clean_llm_output(text)


def is_meaningful_transcript(transcript: str, min_words: int = DEFAULT_MIN_TRANSCRIPT_WORDS) -> bool:
    """Verifies whether a transcript contains meaningful content or is garbled/noise/minimal ASR output."""
    return _core.is_meaningful_transcript(transcript, min_words)
