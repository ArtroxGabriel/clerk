from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from clerk import _core


@dataclass(frozen=True)
class SrtBlock:
    """Represents a single parsed subtitle block from an SRT file.

    Example:
        >>> block = SrtBlock(1, "00:00:01", "00:00:04", 1, 4, "Olá mundo")
        >>> block.start_time
        '00:00:01'
    """

    index: int
    start_time: str
    end_time: str
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class SrtMatchWindow:
    """Represents a contiguous window of SRT subtitle blocks around a search match.

    Example:
        >>> win = SrtMatchWindow("00:01:00", "00:01:10", "Texto falado", (2, 3))
        >>> win.format_citation()
        '[00:01:00 -> 00:01:10] Texto falado'
    """

    start_time: str
    end_time: str
    text: str
    matched_indices: tuple[int, ...]

    def format_citation(self) -> str:
        """Formats the window with timestamp brackets for LLM or TUI display."""
        return f"[{self.start_time} -> {self.end_time}] {self.text}"


def parse_srt_blocks(srt_content: str) -> list[SrtBlock]:
    """Parses raw SRT subtitle content into structured SrtBlock instances.

    Example:
        >>> blocks = parse_srt_blocks("1\\n00:00:01,000 --> 00:00:02,000\\nOi\\n")
        >>> len(blocks)
        1
    """
    return [SrtBlock(*raw) for raw in _core.parse_srt_blocks(srt_content)]


def find_matching_lines(srt_path: Path, pattern: str) -> set[int]:
    """Finds 1-based matching line numbers in an SRT file using the native Rust engine.

    Example:
        >>> find_matching_lines(Path("nonexistent.srt"), "termo")
        set()
    """
    return set(_core.find_matching_lines(str(srt_path), pattern))


def search_srt_file(
    srt_path: Path,
    query: str,
    *,
    window: int = 1,
    max_results: int = 6,
) -> list[SrtMatchWindow]:
    """Searches an SRT file using the native Rust engine and returns timestamped context windows.

    Example:
        >>> search_srt_file(Path("missing.srt"), "budget")
        []
    """
    return [
        SrtMatchWindow(start_time=s, end_time=e, text=text, matched_indices=tuple(indices))
        for s, e, text, indices in _core.search_srt_file(str(srt_path), query, window, max_results)
    ]


def extract_search_keywords(user_message: str, max_keywords: int = 8) -> str:
    """Extracts meaningful search keywords and entities from a user chat prompt.

    Example:
        >>> extract_search_keywords("Adicione que o Gabriel falou sobre migração")
        'Gabriel migração'
    """
    return _core.extract_search_keywords(user_message, max_keywords)
