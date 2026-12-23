use std::collections::HashSet;
use std::fs;
use std::sync::LazyLock;

use pyo3::prelude::*;
use regex::{Regex, RegexBuilder};

static TIMESTAMP_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(\d{2}:\d{2}:\d{2})[,\.]\d{3}\s*-->\s*(\d{2}:\d{2}:\d{2})[,\.]\d{3}")
        .expect("valid timestamp regex")
});

static QUERY_WORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-zA-ZÀ-ÿ0-9_$+-]{2,}").expect("valid query token regex"));

static KEYWORD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[a-zA-ZÀ-ÿ0-9_-]{3,}").expect("valid keyword regex"));

static STOPWORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    HashSet::from([
        "a", "adicione", "ao", "aos", "aquela", "aquele", "as", "ata", "ate", "até", "atualize",
        "busque", "coloque", "com", "como", "da", "das", "de", "dela", "dele", "disse", "do",
        "dos", "e", "edite", "ela", "ele", "em", "entao", "então", "era", "essa", "esse", "esta",
        "está", "este", "eu", "falou", "foi", "for", "in", "is", "isso", "isto", "ja", "já", "la",
        "lá", "mais", "mas", "me", "melhore", "mesmo", "meu", "minha", "mude", "muito", "na",
        "nao", "não", "nas", "nem", "no", "nos", "nós", "o", "of", "on", "os", "ou", "para",
        "pela", "pelas", "pelo", "pelos", "por", "procure", "qual", "quando", "que", "quem",
        "resumo", "se", "sem", "ser", "seu", "sobre", "sua", "tambem", "também", "tem", "the",
        "to", "um", "uma", "umas", "uns", "voce", "você",
    ])
});

const MAX_MERGED_WINDOW_BLOCKS: usize = 8;

pub type RawSrtBlock = (i64, String, String, usize, usize, String);
pub type RawSrtMatchWindow = (String, String, String, Vec<i64>);

fn is_stopword(word: &str) -> bool {
    STOPWORDS.contains(word)
}

fn is_all_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

fn flush_block(
    idx: Option<i64>,
    start_ts: Option<String>,
    end_ts: Option<String>,
    start_line: usize,
    end_line: usize,
    text_lines: &[&str],
) -> Option<RawSrtBlock> {
    let (start_ts, end_ts) = (start_ts?, end_ts?);
    if text_lines.is_empty() {
        return None;
    }
    let joined = text_lines.join(" ");
    let trimmed = joined.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some((
        idx.unwrap_or(0),
        start_ts,
        end_ts,
        start_line,
        end_line,
        trimmed.to_string(),
    ))
}

#[pyfunction]
pub fn parse_srt_blocks(srt_content: &str) -> Vec<RawSrtBlock> {
    if srt_content.trim().is_empty() {
        return Vec::new();
    }

    let mut blocks: Vec<RawSrtBlock> = Vec::new();
    let mut cur_idx: Option<i64> = None;
    let mut cur_start: Option<String> = None;
    let mut cur_end: Option<String> = None;
    let mut block_start_line: usize = 1;
    let mut last_line_num: usize = 1;
    let mut text_lines: Vec<&str> = Vec::new();

    for (idx_zero, raw_line) in srt_content.lines().enumerate() {
        let line_num = idx_zero + 1;
        let stripped = raw_line.trim();

        if stripped.is_empty() {
            if let Some(block) = flush_block(
                cur_idx,
                cur_start.take(),
                cur_end.take(),
                block_start_line,
                last_line_num,
                &text_lines,
            ) {
                blocks.push(block);
            }
            cur_idx = None;
            text_lines.clear();
            continue;
        }

        if cur_start.is_none() && is_all_ascii_digits(stripped) {
            if let Ok(parsed) = stripped.parse::<i64>() {
                cur_idx = Some(parsed);
                block_start_line = line_num;
                last_line_num = line_num;
                continue;
            }
        }

        if let Some(caps) = TIMESTAMP_LINE_RE.captures(stripped) {
            if cur_idx.is_none() {
                block_start_line = line_num;
            }
            cur_start = Some(caps[1].to_string());
            cur_end = Some(caps[2].to_string());
            last_line_num = line_num;
            continue;
        }

        if cur_start.is_some() {
            text_lines.push(stripped);
            last_line_num = line_num;
        }
    }

    if let Some(block) = flush_block(
        cur_idx,
        cur_start,
        cur_end,
        block_start_line,
        last_line_num,
        &text_lines,
    ) {
        blocks.push(block);
    }

    blocks
}

fn compile_case_insensitive_regex(pattern: &str) -> Regex {
    RegexBuilder::new(pattern)
        .case_insensitive(true)
        .build()
        .unwrap_or_else(|_| {
            RegexBuilder::new(&regex::escape(pattern))
                .case_insensitive(true)
                .build()
                .expect("escaped regex is always valid")
        })
}

fn find_matching_lines_in_content(content: &str, pattern: &str) -> HashSet<usize> {
    let compiled = compile_case_insensitive_regex(pattern);
    content
        .lines()
        .enumerate()
        .filter_map(|(idx, line)| compiled.is_match(line).then_some(idx + 1))
        .collect()
}

#[pyfunction]
pub fn find_matching_lines(srt_path: &str, pattern: &str) -> Vec<usize> {
    if pattern.trim().is_empty() {
        return Vec::new();
    }
    let Ok(bytes) = fs::read(srt_path) else {
        return Vec::new();
    };
    let content = String::from_utf8_lossy(&bytes);
    let mut lines: Vec<usize> = find_matching_lines_in_content(&content, pattern)
        .into_iter()
        .collect();
    lines.sort_unstable();
    lines
}

fn build_safe_regex_from_query(query: &str) -> (String, Vec<String>) {
    let word_tokens: Vec<&str> = QUERY_WORD_RE.find_iter(query).map(|m| m.as_str()).collect();
    let candidates: Vec<&str> = if !word_tokens.is_empty() {
        word_tokens
    } else {
        query.split_whitespace().collect()
    };

    let mut seen: HashSet<&str> = HashSet::new();
    let mut unique_terms: Vec<&str> = Vec::new();
    for tok in candidates {
        if seen.insert(tok) {
            unique_terms.push(tok);
        }
    }

    if unique_terms.is_empty() {
        return (String::new(), Vec::new());
    }

    let escaped: Vec<String> = unique_terms.iter().map(|t| regex::escape(t)).collect();
    let lowered: Vec<String> = unique_terms.iter().map(|t| t.to_lowercase()).collect();
    (escaped.join("|"), lowered)
}

#[pyfunction]
#[pyo3(signature = (srt_path, query, window=1, max_results=6))]
pub fn search_srt_file(
    srt_path: &str,
    query: &str,
    window: usize,
    max_results: usize,
) -> Vec<RawSrtMatchWindow> {
    if query.trim().is_empty() || max_results == 0 {
        return Vec::new();
    }

    let (pattern, terms) = build_safe_regex_from_query(query);
    if pattern.is_empty() {
        return Vec::new();
    }

    let Ok(bytes) = fs::read(srt_path) else {
        return Vec::new();
    };
    let content = String::from_utf8_lossy(&bytes);

    let blocks = parse_srt_blocks(&content);
    if blocks.is_empty() {
        return Vec::new();
    }

    let matched_lines = find_matching_lines_in_content(&content, &pattern);
    if matched_lines.is_empty() {
        return Vec::new();
    }

    let hit_positions: Vec<usize> = blocks
        .iter()
        .enumerate()
        .filter_map(|(pos, block)| {
            let start_line = block.3;
            let end_line = block.4;
            matched_lines
                .iter()
                .any(|&ln| start_line <= ln && ln <= end_line)
                .then_some(pos)
        })
        .collect();

    if hit_positions.is_empty() {
        return Vec::new();
    }

    let total = blocks.len();
    let mut intervals: Vec<(usize, usize)> = Vec::new();
    for pos in hit_positions {
        let lo = pos.saturating_sub(window);
        let hi = (pos + window).min(total - 1);
        if let Some(last) = intervals.last_mut() {
            let proposed_hi = last.1.max(hi);
            if lo <= last.1 + 1 && (proposed_hi - last.0 + 1) <= MAX_MERGED_WINDOW_BLOCKS {
                last.1 = proposed_hi;
                continue;
            }
            if lo <= last.1 {
                let next_lo = last.1 + 1;
                if pos > last.1 && next_lo <= hi {
                    intervals.push((next_lo, hi));
                }
                continue;
            }
        }
        intervals.push((lo, hi));
    }

    let mut scored: Vec<(usize, usize, RawSrtMatchWindow)> = intervals
        .into_iter()
        .enumerate()
        .map(|(order, (lo, hi))| {
            let slice = &blocks[lo..=hi];
            let combined_text = slice
                .iter()
                .map(|b| b.5.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            let lower_text = combined_text.to_lowercase();
            let score: usize = terms.iter().map(|t| lower_text.matches(t.as_str()).count()).sum();
            let matched_indices: Vec<i64> = slice.iter().map(|b| b.0).collect();
            let win = (
                slice[0].1.clone(),
                slice[slice.len() - 1].2.clone(),
                combined_text,
                matched_indices,
            );
            (score, order, win)
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored
        .into_iter()
        .take(max_results)
        .map(|(_, _, win)| win)
        .collect()
}

#[pyfunction]
#[pyo3(signature = (user_message, max_keywords=8))]
pub fn extract_search_keywords(user_message: &str, max_keywords: usize) -> String {
    let mut prioritized: Vec<String> = Vec::new();
    let mut prioritized_lower: HashSet<String> = HashSet::new();
    let mut regular: Vec<String> = Vec::new();
    let mut regular_lower: HashSet<String> = HashSet::new();

    for m in KEYWORD_RE.find_iter(user_message) {
        let word = m.as_str();
        let lower = word.to_lowercase();
        if is_stopword(&lower) {
            continue;
        }
        let is_priority = word.chars().next().is_some_and(|c| c.is_uppercase())
            || word.chars().any(|c| c.is_ascii_digit());
        if is_priority {
            if !prioritized.iter().any(|p| p == word) {
                prioritized.push(word.to_string());
                prioritized_lower.insert(lower);
            }
        } else if !regular_lower.contains(&lower) && !prioritized_lower.contains(&lower) {
            regular_lower.insert(lower);
            regular.push(word.to_string());
        }
    }

    prioritized
        .into_iter()
        .chain(regular)
        .take(max_keywords)
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopwords_contains_accented_entries() {
        assert!(is_stopword("até"));
        assert!(is_stopword("não"));
        assert!(!is_stopword("selene"));
    }

    #[test]
    fn parse_and_extract_keywords_work() {
        let srt = "1\n00:00:01,200 --> 00:00:04,500\nBom dia\nSelene\n\n";
        let blocks = parse_srt_blocks(srt);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].0, 1);
        assert_eq!(blocks[0].1, "00:00:01");
        assert_eq!(blocks[0].5, "Bom dia Selene");

        let kw = extract_search_keywords("Adicione que o Gabriel falou sobre migração", 8);
        assert_eq!(kw, "Gabriel migração");
    }

    #[test]
    fn dense_matches_do_not_merge_past_max_window_blocks() {
        let mut content = String::new();
        for idx in 1..=30 {
            let start = format!("00:{:02}:00,000", idx - 1);
            let end = format!("00:{:02}:05,000", idx - 1);
            content.push_str(&format!("{idx}\n{start} --> {end}\narquitetura bloco {idx}\n\n"));
        }
        let path = std::env::temp_dir().join("clerk_dense_match_test.srt");
        fs::write(&path, content).unwrap();

        let windows = search_srt_file(&path.to_string_lossy(), "arquitetura", 1, 6);
        let _ = fs::remove_file(&path);

        assert!(!windows.is_empty());
        for (_, _, _, indices) in &windows {
            assert!(
                indices.len() <= MAX_MERGED_WINDOW_BLOCKS,
                "window had {} blocks, expected <= {MAX_MERGED_WINDOW_BLOCKS}",
                indices.len()
            );
        }
    }

    #[test]
    fn exact_max_window_hit_run_does_not_emit_phantom_trailing_window() {
        let mut content = String::new();
        for idx in 1..=8 {
            let start = format!("00:{:02}:00,000", idx - 1);
            let end = format!("00:{:02}:05,000", idx - 1);
            content.push_str(&format!("{idx}\n{start} --> {end}\narquitetura bloco {idx}\n\n"));
        }
        content.push_str("9\n00:08:00,000 --> 00:08:05,000\nencerramento sem termo\n\n");

        let path = std::env::temp_dir().join("clerk_phantom_window_test.srt");
        fs::write(&path, content).unwrap();

        let windows = search_srt_file(&path.to_string_lossy(), "arquitetura", 1, 6);
        let _ = fs::remove_file(&path);

        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].3, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
