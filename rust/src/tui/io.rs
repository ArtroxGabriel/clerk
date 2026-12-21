use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use similar::TextDiff;

const SUMMARY_SUFFIXES: &[&str] = &["_ata", "_resume", "_transcript"];

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct MeetingContextJson {
    #[serde(default)]
    pub participants: Vec<String>,
    #[serde(default)]
    pub background: String,
    #[serde(default)]
    pub glossary: Vec<String>,
    #[serde(default)]
    pub replacements: BTreeMap<String, String>,
}

impl MeetingContextJson {
    pub fn is_empty(&self) -> bool {
        self.participants.is_empty()
            && self.background.trim().is_empty()
            && self.glossary.is_empty()
            && self.replacements.is_empty()
    }
}

pub fn parse_csv_items(raw: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for part in raw.split([',', ';', '\n']) {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = trimmed.to_lowercase();
        if seen.insert(key) {
            out.push(trimmed.to_string());
        }
    }
    out
}

pub fn load_context(path: &Path) -> MeetingContextJson {
    let Ok(raw) = fs::read_to_string(path) else {
        return MeetingContextJson::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn save_context(path: &Path, ctx: &MeetingContextJson) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(ctx)?;
    fs::write(path, format!("{json}\n"))
}

pub fn base_stem(path: &Path) -> String {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    for suffix in SUMMARY_SUFFIXES {
        if let Some(stripped) = stem.strip_suffix(suffix) {
            return stripped.to_string();
        }
    }
    stem.to_string()
}

pub fn find_consolidatable_files(
    summary_path: &Path,
    srt_path: Option<&Path>,
) -> Vec<(PathBuf, u64)> {
    let Some(parent) = summary_path.parent() else {
        return Vec::new();
    };
    let stem = base_stem(summary_path);
    let mut candidates = vec![
        parent.join(format!("{stem}_normalized.wav")),
        parent.join(format!("{stem}_context.json")),
        parent.join(format!("{stem}_transcript.srt.orig")),
    ];
    if let Some(srt) = srt_path {
        let orig = PathBuf::from(format!("{}.orig", srt.display()));
        candidates.push(orig);
    }

    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut found: Vec<(PathBuf, u64)> = Vec::new();
    for cand in candidates {
        if !cand.is_file() {
            continue;
        }
        let canon = fs::canonicalize(&cand).unwrap_or_else(|_| cand.clone());
        if seen.insert(canon) {
            let size = fs::metadata(&cand).map(|m| m.len()).unwrap_or(0);
            found.push((cand, size));
        }
    }
    found
}

pub fn consolidate_outputs(files: &[(PathBuf, u64)]) -> usize {
    let mut removed = 0usize;
    for (path, _) in files {
        if fs::remove_file(path).is_ok() {
            removed += 1;
        }
    }
    removed
}

pub fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

pub fn build_unified_diff(old_text: &str, new_text: &str, filename: &str) -> String {
    let diff = TextDiff::from_lines(old_text, new_text);
    let mut udiff = diff.unified_diff();
    udiff.header(
        &format!("{filename} (current)"),
        &format!("{filename} (proposed)"),
    );
    udiff.to_string()
}

pub fn is_small_cpu_model(llm_model: &str, is_gpu: bool) -> bool {
    if is_gpu {
        return false;
    }
    let lower = llm_model.to_lowercase();
    ["1.2b", "1b", "1.5b", "2b", "3b", "lfm2.5", "tiny", "mini"]
        .iter()
        .any(|token| lower.contains(token))
}

pub fn section_names(is_video: bool) -> &'static [&'static str] {
    if is_video {
        &[
            "Resumo geral",
            "Principais tópicos",
            "Momentos importantes",
            "Conclusões ou mensagens finais",
        ]
    } else {
        &[
            "Contexto",
            "Pauta e discussões",
            "Decisões",
            "Encaminhamentos",
            "Pendências",
        ]
    }
}
