from __future__ import annotations

from collections.abc import Callable

def parse_srt_blocks(srt_content: str) -> list[tuple[int, str, str, int, int, str]]: ...
def find_matching_lines(srt_path: str, pattern: str) -> list[int]: ...
def search_srt_file(
    srt_path: str,
    query: str,
    window: int = 1,
    max_results: int = 6,
) -> list[tuple[str, str, str, list[int]]]: ...
def extract_search_keywords(user_message: str, max_keywords: int = 8) -> str: ...

def clean_srt_for_prompt(transcript: str) -> str: ...
def clean_llm_output(text: str) -> str: ...
def is_meaningful_transcript(transcript: str, min_words: int = 3) -> bool: ...
def split_transcript_smart(transcript: str, max_words: int = 2000) -> list[str]: ...
def normalize_markdown_bullets(text: str) -> str: ...
def parse_summary_sections(summary: str, is_video: bool = False) -> list[tuple[str, list[str]]]: ...

def run_tui(
    summary_path: str,
    srt_path: str | None,
    context_path: str,
    llm_model: str,
    is_video: bool,
    is_gpu: bool,
    on_refine_section: Callable[[str, str, str], str],
    on_regenerate: Callable[[], str],
    on_preview_replace: Callable[
        [str, str, str, str | None, bool, bool, bool],
        tuple[int, int, list[str], str | None],
    ],
    on_apply_replace: Callable[
        [str, str, bool, bool, bool],
        tuple[int, int, bool, str],
    ],
) -> None: ...
