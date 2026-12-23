from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SUMMARY_SUFFIXES = ("_ata", "_resume", "_transcript")


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        clean = item.strip()
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            result.append(clean)
    return result


def parse_csv_items(raw: str | None) -> list[str]:
    """Splits comma- or newline-separated items into a deduplicated list."""
    if not raw or not raw.strip():
        return []
    parts: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for token in stripped.split(","):
            clean = token.strip().lstrip("-*• ").strip()
            if clean:
                parts.append(clean)
    return _dedupe_preserve_order(parts)


def parse_glossary_input(raw: str | None) -> list[str]:
    """Parses a comma-separated glossary string or a path to a .txt/.md glossary file."""
    if not raw or not raw.strip():
        return []
    cleaned = raw.strip()
    candidate = Path(cleaned)
    try:
        if candidate.exists() and candidate.is_file():
            return parse_csv_items(candidate.read_text(encoding="utf-8"))
    except OSError:
        pass
    return parse_csv_items(cleaned)


@dataclass
class MeetingContext:
    """Structured meeting context, glossary, and deterministic term replacements."""

    participants: list[str] = field(default_factory=list)
    background: str = ""
    glossary: list[str] = field(default_factory=list)
    replacements: dict[str, str] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (self.participants or self.background.strip() or self.glossary or self.replacements)

    def to_dict(self) -> dict[str, Any]:
        return {
            "participants": _dedupe_preserve_order(self.participants),
            "background": self.background.strip(),
            "glossary": _dedupe_preserve_order(self.glossary),
            "replacements": dict(self.replacements),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MeetingContext:
        raw_participants = data.get("participants", [])
        participants = (
            [str(p).strip() for p in raw_participants if str(p).strip()]
            if isinstance(raw_participants, list)
            else parse_csv_items(str(raw_participants))
        )
        raw_glossary = data.get("glossary", [])
        glossary = (
            [str(g).strip() for g in raw_glossary if str(g).strip()]
            if isinstance(raw_glossary, list)
            else parse_csv_items(str(raw_glossary))
        )
        raw_replacements = data.get("replacements", {})
        replacements = (
            {str(k).strip(): str(v).strip() for k, v in raw_replacements.items() if str(k).strip() and str(v).strip()}
            if isinstance(raw_replacements, dict)
            else {}
        )
        background = str(data.get("background", "") or "").strip()
        return cls(
            participants=_dedupe_preserve_order(participants),
            background=background,
            glossary=_dedupe_preserve_order(glossary),
            replacements=replacements,
        )

    def merge(self, other: MeetingContext | None) -> MeetingContext:
        """Returns a new MeetingContext combining self with other (other takes precedence on replacements)."""
        if other is None:
            return MeetingContext.from_dict(self.to_dict())
        bg_parts = [p for p in (self.background.strip(), other.background.strip()) if p]
        if len(bg_parts) == 2 and bg_parts[0] == bg_parts[1]:
            bg_parts = [bg_parts[0]]
        merged_replacements = dict(self.replacements)
        merged_replacements.update(other.replacements)
        return MeetingContext(
            participants=_dedupe_preserve_order(self.participants + other.participants),
            background="\n".join(bg_parts),
            glossary=_dedupe_preserve_order(self.glossary + other.glossary),
            replacements=merged_replacements,
        )

    def format_context_block(self) -> str | None:
        """Formats non-empty meeting context for injection into LLM prompts."""
        if self.is_empty():
            return None
        lines: list[str] = []
        if self.background.strip():
            lines.append(f"Background / Objective:\n{self.background.strip()}")
        if self.participants:
            lines.append(
                "Participants (reference for attributing actions/names; do NOT list as a roll-call bullet): "
                f"{', '.join(_dedupe_preserve_order(self.participants))}"
            )
        canonical_terms = _dedupe_preserve_order(self.glossary + list(self.replacements.values()))
        if canonical_terms:
            lines.append(
                "Spelling Dictionary (internal reference ONLY — use these exact spellings when a term "
                "appears in the transcript; NEVER output a bullet listing glossary or canonical terms): "
                f"{', '.join(canonical_terms)}"
            )
        if self.replacements:
            pairs = ", ".join(f"{wrong} -> {right}" for wrong, right in self.replacements.items())
            lines.append(
                "Transcription Spelling Fixes (internal reference ONLY — apply silently, NEVER mention in output): "
                f"{pairs}"
            )
        return "\n".join(lines)

    def format_whisper_hotwords(self) -> str | None:
        """Formats glossary, canonical replacements, and participant names for faster-whisper hotwords."""
        terms = _dedupe_preserve_order(self.glossary + list(self.replacements.values()) + self.participants)
        return ", ".join(terms) if terms else None


def base_stem(stem: str) -> str:
    for suffix in _SUMMARY_SUFFIXES:
        if stem.endswith(suffix) and len(stem) > len(suffix):
            return stem[: -len(suffix)]
    return stem


_base_stem = base_stem


def resolve_context_path(anchor_path: Path) -> Path:
    """Computes the per-meeting <stem>_context.json sidecar path from a summary, transcript, or input file."""
    return anchor_path.parent / f"{base_stem(anchor_path.stem)}_context.json"


def load_context_file(path: Path) -> MeetingContext:
    """Loads a MeetingContext from a .json sidecar or a human-authored .md/.txt file."""
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError(f"Context JSON file must contain an object: {path}")
        return MeetingContext.from_dict(data)

    # Plain .md / .txt: optionally parse simple headings, otherwise treat entire text as background.
    section_re = re.compile(r"^#{1,3}\s*(participants?|participantes|glossary|gloss[áa]rio|context|contexto|background)\s*$", re.IGNORECASE)
    sections: dict[str, list[str]] = {}
    current_key: str | None = None
    unheaded: list[str] = []

    for line in content.splitlines():
        match = section_re.match(line.strip())
        if match:
            label = match.group(1).lower()
            if label.startswith("particip"):
                current_key = "participants"
            elif label.startswith("gloss"):
                current_key = "glossary"
            else:
                current_key = "background"
            sections.setdefault(current_key, [])
            continue
        if current_key is None:
            unheaded.append(line)
        else:
            sections[current_key].append(line)

    if not sections:
        return MeetingContext(background=content.strip())

    bg_lines = [line for line in (unheaded + sections.get("background", [])) if line.strip()]
    return MeetingContext(
        participants=parse_csv_items("\n".join(sections.get("participants", []))),
        background="\n".join(bg_lines).strip(),
        glossary=parse_csv_items("\n".join(sections.get("glossary", []))),
    )


def load_meeting_context(path: Path) -> MeetingContext:
    """Safely loads an existing <stem>_context.json sidecar, returning an empty context if missing."""
    if not path.exists():
        return MeetingContext()
    try:
        return load_context_file(path)
    except Exception as exc:
        logger.warning("Failed to load context file %s: %s", path, exc)
        return MeetingContext()


def save_meeting_context(path: Path, context: MeetingContext) -> Path:
    """Persists MeetingContext to disk as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(context.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


@dataclass(frozen=True)
class TermReplacementPreview:
    """Dry-run summary of a deterministic term replacement."""

    wrong: str
    right: str
    ata_matches: int
    srt_matches: int
    sample_lines: tuple[str, ...] = ()

    @property
    def total_matches(self) -> int:
        return self.ata_matches + self.srt_matches


@dataclass(frozen=True)
class TermReplacementResult:
    """Outcome of applying a deterministic term replacement to Ata and optional SRT."""

    updated_ata: str
    updated_srt: str | None
    ata_matches: int
    srt_matches: int
    backup_path: Path | None = None

    @property
    def total_matches(self) -> int:
        return self.ata_matches + self.srt_matches


def _term_pattern(
    wrong: str,
    *,
    case_sensitive: bool = False,
    whole_word: bool = True,
    use_regex: bool = False,
) -> re.Pattern[str]:
    body = wrong if use_regex else re.escape(wrong)
    if whole_word:
        body = rf"(?<!\w)(?:{body})(?!\w)"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(body, flags)


def replace_term_in_text(
    text: str,
    wrong: str,
    right: str,
    *,
    case_sensitive: bool = False,
    whole_word: bool = True,
    use_regex: bool = False,
) -> tuple[str, int]:
    """Deterministically replaces occurrences of wrong with right using editor-style match options."""
    clean_wrong = wrong if use_regex else wrong.strip()
    clean_right = right if use_regex else right.strip()
    if not clean_wrong or not clean_right or (not use_regex and clean_wrong == clean_right):
        return text, 0
    pattern = _term_pattern(
        clean_wrong,
        case_sensitive=case_sensitive,
        whole_word=whole_word,
        use_regex=use_regex,
    )
    if use_regex:
        return pattern.subn(clean_right, text)
    return pattern.subn(lambda _: clean_right, text)


def preview_term_replacement(
    wrong: str,
    right: str,
    ata_text: str,
    srt_text: str | None = None,
    max_samples: int = 5,
    *,
    case_sensitive: bool = False,
    whole_word: bool = True,
    use_regex: bool = False,
) -> TermReplacementPreview:
    """Computes exact match counts and sample matching lines before modifying files."""
    clean_wrong = wrong if use_regex else wrong.strip()
    clean_right = right if use_regex else right.strip()
    if not clean_wrong or not clean_right:
        return TermReplacementPreview(wrong=clean_wrong, right=clean_right, ata_matches=0, srt_matches=0)

    pattern = _term_pattern(
        clean_wrong,
        case_sensitive=case_sensitive,
        whole_word=whole_word,
        use_regex=use_regex,
    )
    if use_regex:
        first_match = pattern.search(ata_text) or (pattern.search(srt_text) if srt_text else None)
        if first_match is not None:
            first_match.expand(clean_right)
    ata_count = len(pattern.findall(ata_text))
    srt_count = len(pattern.findall(srt_text)) if srt_text else 0

    samples: list[str] = []
    for label, blob in (("Ata", ata_text), ("SRT", srt_text or "")):
        for line in blob.splitlines():
            if len(samples) >= max_samples:
                break
            if pattern.search(line):
                samples.append(f"[{label}] {line.strip()}")
    return TermReplacementPreview(
        wrong=clean_wrong,
        right=clean_right,
        ata_matches=ata_count,
        srt_matches=srt_count,
        sample_lines=tuple(samples),
    )


def apply_term_replacement(
    wrong: str,
    right: str,
    *,
    summary_path: Path,
    srt_path: Path | None,
    context: MeetingContext,
    context_path: Path | None = None,
    case_sensitive: bool = False,
    whole_word: bool = True,
    use_regex: bool = False,
) -> TermReplacementResult:
    """Applies deterministic find/replace to Ata and SRT, saving a one-time .orig SRT backup."""
    clean_wrong = wrong if use_regex else wrong.strip()
    clean_right = right if use_regex else right.strip()
    ata_text = summary_path.read_text(encoding="utf-8")
    updated_ata, ata_matches = replace_term_in_text(
        ata_text,
        clean_wrong,
        clean_right,
        case_sensitive=case_sensitive,
        whole_word=whole_word,
        use_regex=use_regex,
    )

    updated_srt: str | None = None
    srt_matches = 0
    backup_path: Path | None = None

    if srt_path is not None and srt_path.exists():
        srt_text = srt_path.read_text(encoding="utf-8")
        candidate_srt, srt_matches = replace_term_in_text(
            srt_text,
            clean_wrong,
            clean_right,
            case_sensitive=case_sensitive,
            whole_word=whole_word,
            use_regex=use_regex,
        )
        if srt_matches > 0:
            orig_backup = srt_path.with_name(f"{srt_path.name}.orig")
            if not orig_backup.exists():
                shutil.copy2(srt_path, orig_backup)
            backup_path = orig_backup
            srt_path.write_text(candidate_srt, encoding="utf-8")
            updated_srt = candidate_srt

    if ata_matches > 0:
        summary_path.write_text(updated_ata, encoding="utf-8")

    if (ata_matches > 0 or srt_matches > 0) and not use_regex and clean_wrong and clean_right and clean_wrong != clean_right:
        context.replacements[clean_wrong] = clean_right
        if clean_right.lower() not in {g.lower() for g in context.glossary}:
            context.glossary.append(clean_right)
        if context_path is not None:
            save_meeting_context(context_path, context)

    return TermReplacementResult(
        updated_ata=updated_ata,
        updated_srt=updated_srt,
        ata_matches=ata_matches,
        srt_matches=srt_matches,
        backup_path=backup_path,
    )


def find_consolidatable_files(anchor_path: Path, srt_path: Path | None = None) -> list[Path]:
    """Finds removable temporary/backup artifacts (.wav, .srt.orig, _context.json) for a meeting stem.

    Always preserves the core deliverables: summary (.md), metadata (_metadata.json), and transcript (.srt).
    """
    parent = anchor_path.parent
    base = base_stem(anchor_path.stem)
    candidates: list[Path] = [
        parent / f"{base}_normalized.wav",
        parent / f"{base}_transcript.srt.orig",
        parent / f"{base}.srt.orig",
        parent / f"{base}_context.json",
    ]
    if srt_path is not None:
        candidates.append(srt_path.with_name(f"{srt_path.name}.orig"))

    seen: set[Path] = set()
    existing: list[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen and path.exists() and path.is_file():
            seen.add(resolved)
            existing.append(path)
    return existing


def consolidate_outputs(anchor_path: Path, srt_path: Path | None = None) -> list[Path]:
    """Removes temporary/backup artifacts, keeping only .md, _metadata.json, and .srt deliverables."""
    removed: list[Path] = []
    for path in find_consolidatable_files(anchor_path, srt_path=srt_path):
        try:
            path.unlink()
            removed.append(path)
        except OSError as exc:
            logger.warning("Failed to remove temporary file %s: %s", path, exc)
    return removed
