use std::collections::HashSet;
use std::sync::LazyLock;

use pyo3::prelude::*;
use regex::{Regex, RegexBuilder};

static TIMESTAMP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\d{2}:\d{2}:\d{2}[,\.]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[,\.]\d{3}")
        .expect("valid timestamp regex")
});

static DELIMITER_TAG_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<\s*<\s*<[^>]+>\s*>\s*>").expect("valid delimiter regex"));

static NOISE_PATTERNS_RE: LazyLock<Regex> = LazyLock::new(|| {
    RegexBuilder::new(
        r"^(\s*(\[\s*(music|música|applause|cheering|laughter|noise|silence|audio|ruído)\s*\]|\(\s*(music|música|applause|cheering|laughter|noise|silence|audio|ruído)\s*\)|subtitles by|legendas por|obrigado por assistir|thanks for watching|\.+|\?+|,+)\s*)+$",
    )
    .case_insensitive(true)
    .build()
    .expect("valid noise regex")
});

static ANNOTATION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[[^\]]*\]|\([^\)]*\)").expect("valid annotation regex"));

static WORD_TOKEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[a-zA-ZÀ-ÿ0-9_-]+\b").expect("valid word token regex"));

static BULLET_MARKER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(\s*)(?:[-+]|\d+\.)\s+").expect("valid bullet regex"));

static ITEM_PREFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([-*]|\d+\.)\s*(.*)$").expect("valid item prefix regex"));

pub(crate) const VIDEO_SECTIONS: &[&str] = &[
    "Resumo geral",
    "Principais tópicos",
    "Momentos importantes",
    "Conclusões ou mensagens finais",
];

pub(crate) const MEETING_SECTIONS: &[&str] = &[
    "Contexto",
    "Pauta e discussões",
    "Decisões",
    "Encaminhamentos",
    "Pendências",
];

static VIDEO_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| build_section_header_re(VIDEO_SECTIONS));
static MEETING_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| build_section_header_re(MEETING_SECTIONS));

const EMPTY_PHRASES: &[&str] = &[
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
];

fn build_section_header_re(sections: &[&str]) -> Regex {
    let escaped: Vec<String> = sections.iter().map(|s| regex::escape(s)).collect();
    let pattern = format!(
        r"^#{{1,4}}\s*(?:\*\*|__)?(?:\d+[\.\)]\s*)?({})\b",
        escaped.join("|")
    );
    RegexBuilder::new(&pattern)
        .case_insensitive(true)
        .build()
        .expect("valid section header regex")
}

pub(crate) fn is_all_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

#[pyfunction]
pub fn clean_srt_for_prompt(transcript: &str) -> String {
    if transcript.trim().is_empty() {
        return String::new();
    }

    let mut lines: Vec<&str> = Vec::new();
    for line in transcript.lines() {
        let stripped = line.trim();
        if stripped.is_empty() || is_all_ascii_digits(stripped) || TIMESTAMP_RE.is_match(stripped) {
            continue;
        }
        lines.push(stripped);
    }

    lines.join("\n").trim().to_string()
}

#[pyfunction]
pub fn clean_llm_output(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let cleaned = DELIMITER_TAG_RE.replace_all(text, "");
    let lines: Vec<&str> = cleaned.lines().filter(|l| !l.trim().is_empty()).collect();
    lines.join("\n").trim().to_string()
}

#[pyfunction]
#[pyo3(signature = (transcript, min_words=3))]
pub fn is_meaningful_transcript(transcript: &str, min_words: usize) -> bool {
    let cleaned = clean_srt_for_prompt(transcript);
    let cleaned_trimmed = cleaned.trim();
    if cleaned_trimmed.is_empty() {
        return false;
    }

    if NOISE_PATTERNS_RE.is_match(cleaned_trimmed) {
        return false;
    }

    let no_annotations = ANNOTATION_RE.replace_all(cleaned_trimmed, "");
    let words: Vec<&str> = WORD_TOKEN_RE
        .find_iter(no_annotations.trim())
        .map(|m| m.as_str())
        .filter(|w| !is_all_ascii_digits(w))
        .collect();

    if words.len() < min_words {
        return false;
    }

    let unique: HashSet<String> = words.iter().map(|w| w.to_lowercase()).collect();
    !(words.len() >= min_words && unique.len() <= 1)
}

/// Splits `text` on whitespace that immediately follows any byte in `puncts`
/// (equivalent to Python `re.split(r"(?<=[...])\s+", text)` without lookbehind).
fn split_after_punct<'a>(text: &'a str, puncts: &[u8]) -> Vec<&'a str> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut parts: Vec<&'a str> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < len {
        if puncts.contains(&bytes[i]) {
            let mut ws_end = i + 1;
            while ws_end < len {
                let ch = text[ws_end..].chars().next().unwrap();
                if ch.is_whitespace() {
                    ws_end += ch.len_utf8();
                } else {
                    break;
                }
            }
            if ws_end > i + 1 {
                parts.push(&text[start..=i]);
                start = ws_end;
                i = ws_end;
                continue;
            }
        }
        i += 1;
    }
    parts.push(&text[start..]);
    parts
}

#[pyfunction]
#[pyo3(signature = (transcript, max_words=2000))]
pub fn split_transcript_smart(transcript: &str, max_words: usize) -> Vec<String> {
    let cleaned = clean_srt_for_prompt(transcript);
    if cleaned.is_empty() || max_words == 0 {
        return Vec::new();
    }

    let mut units: Vec<&str> = Vec::new();
    for line in cleaned.lines() {
        let stripped = line.trim();
        if stripped.is_empty() {
            continue;
        }
        for sub in split_after_punct(stripped, b".!?") {
            let trimmed = sub.trim();
            if !trimmed.is_empty() {
                units.push(trimmed);
            }
        }
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut current_chunk: Vec<&str> = Vec::new();
    let mut current_word_count: usize = 0;

    for unit in units {
        let words: Vec<&str> = unit.split_whitespace().collect();
        let unit_word_count = words.len();
        if unit_word_count == 0 {
            continue;
        }

        if unit_word_count > max_words {
            if !current_chunk.is_empty() {
                chunks.push(current_chunk.join(" "));
                current_chunk.clear();
                current_word_count = 0;
            }

            let clauses = split_after_punct(unit, b",;:");
            if clauses.len() == 1 {
                for slice in words.chunks(max_words) {
                    chunks.push(slice.join(" "));
                }
            } else {
                let mut sub_chunk: Vec<&str> = Vec::new();
                let mut sub_count: usize = 0;
                for clause in clauses {
                    let c_count = clause.split_whitespace().count();
                    if c_count == 0 {
                        continue;
                    }
                    if sub_count + c_count > max_words && !sub_chunk.is_empty() {
                        chunks.push(sub_chunk.join(" "));
                        sub_chunk.clear();
                        sub_chunk.push(clause);
                        sub_count = c_count;
                    } else {
                        sub_chunk.push(clause);
                        sub_count += c_count;
                    }
                }
                if !sub_chunk.is_empty() {
                    chunks.push(sub_chunk.join(" "));
                }
            }
            continue;
        }

        if current_word_count + unit_word_count > max_words {
            if !current_chunk.is_empty() {
                chunks.push(current_chunk.join(" "));
            }
            current_chunk.clear();
            current_chunk.push(unit);
            current_word_count = unit_word_count;
        } else {
            current_chunk.push(unit);
            current_word_count += unit_word_count;
        }
    }

    if !current_chunk.is_empty() {
        chunks.push(current_chunk.join(" "));
    }

    chunks
}

#[pyfunction]
pub fn normalize_markdown_bullets(text: &str) -> String {
    text.lines()
        .map(|line| {
            let stripped = line.trim();
            if stripped.is_empty() || stripped.starts_with('#') {
                line.to_string()
            } else {
                BULLET_MARKER_RE.replace(line, "${1}* ").into_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[pyfunction]
#[pyo3(signature = (summary, is_video=false))]
pub fn parse_summary_sections(summary: &str, is_video: bool) -> Vec<(String, Vec<String>)> {
    let section_names = if is_video {
        VIDEO_SECTIONS
    } else {
        MEETING_SECTIONS
    };
    let header_re = if is_video {
        &*VIDEO_HEADER_RE
    } else {
        &*MEETING_HEADER_RE
    };

    let mut sections: Vec<(String, Vec<String>)> = section_names
        .iter()
        .map(|&s| (s.to_string(), Vec::new()))
        .collect();
    let mut current_idx: Option<usize> = None;

    for line in summary.lines() {
        let stripped = line.trim();
        if stripped.is_empty() {
            continue;
        }

        if let Some(caps) = header_re.captures(stripped) {
            let matched_lower = caps[1].to_lowercase();
            for (idx, (name, _)) in sections.iter().enumerate() {
                if name.to_lowercase() == matched_lower {
                    current_idx = Some(idx);
                    break;
                }
            }
            continue;
        }

        if let Some(idx) = current_idx {
            let content = ITEM_PREFIX_RE
                .captures(stripped)
                .and_then(|caps| caps.get(2))
                .map_or(stripped, |m| m.as_str().trim());
            if content.is_empty() {
                continue;
            }
            let lower_content = content.to_lowercase();
            if !EMPTY_PHRASES.iter().any(|p| lower_content.contains(p)) {
                sections[idx].1.push(content.to_string());
            }
        }
    }

    sections
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleaners_and_chunking_work() {
        let srt = "1\n00:00:01,000 --> 00:00:02,000\nOlá mundo. Tudo bem?\n";
        assert_eq!(clean_srt_for_prompt(srt), "Olá mundo. Tudo bem?");
        assert!(is_meaningful_transcript(srt, 3));
        assert!(!is_meaningful_transcript("[music]", 3));

        let chunks = split_transcript_smart("Um dois. Três quatro. Cinco seis.", 4);
        assert_eq!(chunks, vec!["Um dois. Três quatro.", "Cinco seis."]);
    }

    #[test]
    fn normalize_and_parse_sections_work() {
        let md = "## Decisões\n- Adiar deploy\n* Nenhuma registrada.\n";
        assert_eq!(
            normalize_markdown_bullets(md),
            "## Decisões\n* Adiar deploy\n* Nenhuma registrada."
        );
        let parsed = parse_summary_sections(md, false);
        let decisoes = parsed.iter().find(|(k, _)| k == "Decisões").unwrap();
        assert_eq!(decisoes.1, vec!["Adiar deploy"]);
    }
}
