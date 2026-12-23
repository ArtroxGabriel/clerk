use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use regex::{NoExpand, Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use similar::TextDiff;

use crate::text::{MEETING_SECTIONS, VIDEO_SECTIONS};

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

pub fn parse_csv_items(raw: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for line in raw.lines() {
        let stripped = line.trim();
        if stripped.is_empty() || stripped.starts_with('#') {
            continue;
        }
        for part in stripped.split([',', ';']) {
            let trimmed = part
                .trim()
                .trim_start_matches(['-', '*', '•', ' '])
                .trim();
            if trimmed.is_empty() {
                continue;
            }
            let key = trimmed.to_lowercase();
            if seen.insert(key) {
                out.push(trimmed.to_string());
            }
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
        if let Some(stripped) = stem.strip_suffix(suffix)
            && !stripped.is_empty()
        {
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
        parent.join(format!("{stem}_transcript.srt.orig")),
        parent.join(format!("{stem}.srt.orig")),
        parent.join(format!("{stem}_context.json")),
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

pub fn section_names(is_video: bool) -> &'static [&'static str] {
    if is_video {
        VIDEO_SECTIONS
    } else {
        MEETING_SECTIONS
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermPreview {
    pub ata_hits: usize,
    pub srt_hits: usize,
    pub samples: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TermApplyResult {
    pub ata_hits: usize,
    pub srt_hits: usize,
    pub backup_created: bool,
    pub updated_ata: String,
}

fn build_term_regex(
    wrong: &str,
    match_case: bool,
    whole_word: bool,
    use_regex: bool,
) -> Result<Regex, String> {
    let body = if use_regex {
        wrong.to_string()
    } else {
        regex::escape(wrong)
    };
    let pattern = if whole_word {
        if use_regex {
            format!(r"\b(?:{body})\b")
        } else {
            let lead = if wrong
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
            {
                r"\b"
            } else {
                ""
            };
            let trail = if wrong
                .chars()
                .last()
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
            {
                r"\b"
            } else {
                ""
            };
            format!("{lead}{body}{trail}")
        }
    } else {
        body
    };
    RegexBuilder::new(&pattern)
        .case_insensitive(!match_case)
        .build()
        .map_err(|e| e.to_string())
}

pub fn preview_term_replacement(
    wrong: &str,
    right: &str,
    ata_text: &str,
    srt_text: Option<&str>,
    match_case: bool,
    whole_word: bool,
    use_regex: bool,
) -> Result<TermPreview, String> {
    let clean_wrong = if use_regex { wrong } else { wrong.trim() };
    let clean_right = if use_regex { right } else { right.trim() };
    if clean_wrong.is_empty() || clean_right.is_empty() {
        return Ok(TermPreview {
            ata_hits: 0,
            srt_hits: 0,
            samples: Vec::new(),
        });
    }
    let re = build_term_regex(clean_wrong, match_case, whole_word, use_regex)?;
    let ata_hits = re.find_iter(ata_text).count();
    let srt_hits = srt_text
        .map(|s| re.find_iter(s).count())
        .unwrap_or(0);

    let mut samples: Vec<String> = Vec::new();
    const MAX_SAMPLES: usize = 5;
    for (label, blob) in [("Ata", ata_text), ("SRT", srt_text.unwrap_or(""))] {
        for line in blob.lines() {
            if samples.len() >= MAX_SAMPLES {
                break;
            }
            if re.is_match(line) {
                samples.push(format!("[{label}] {}", line.trim()));
            }
        }
    }
    Ok(TermPreview {
        ata_hits,
        srt_hits,
        samples,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn apply_term_replacement(
    wrong: &str,
    right: &str,
    summary_path: &Path,
    srt_path: Option<&Path>,
    context: &mut MeetingContextJson,
    context_path: &Path,
    match_case: bool,
    whole_word: bool,
    use_regex: bool,
) -> Result<TermApplyResult, String> {
    let clean_wrong = if use_regex { wrong } else { wrong.trim() };
    let clean_right = if use_regex { right } else { right.trim() };
    let ata_text = fs::read_to_string(summary_path)
        .map_err(|e| format!("Failed to read summary file: {e}"))?;
    if clean_wrong.is_empty()
        || clean_right.is_empty()
        || (!use_regex && clean_wrong == clean_right)
    {
        return Ok(TermApplyResult {
            ata_hits: 0,
            srt_hits: 0,
            backup_created: false,
            updated_ata: ata_text,
        });
    }

    let re = build_term_regex(clean_wrong, match_case, whole_word, use_regex)?;
    let ata_hits = re.find_iter(&ata_text).count();
    let updated_ata = if ata_hits > 0 {
        if use_regex {
            re.replace_all(&ata_text, clean_right).into_owned()
        } else {
            re.replace_all(&ata_text, NoExpand(clean_right)).into_owned()
        }
    } else {
        ata_text
    };

    let mut srt_hits = 0usize;
    let mut backup_created = false;
    if let Some(srt_p) = srt_path
        && srt_p.is_file()
    {
        let srt_text = fs::read_to_string(srt_p)
            .map_err(|e| format!("Failed to read SRT file: {e}"))?;
        srt_hits = re.find_iter(&srt_text).count();
        if srt_hits > 0 {
            let candidate_srt = if use_regex {
                re.replace_all(&srt_text, clean_right).into_owned()
            } else {
                re.replace_all(&srt_text, NoExpand(clean_right)).into_owned()
            };
            let orig_backup = PathBuf::from(format!("{}.orig", srt_p.display()));
            if !orig_backup.exists() {
                fs::copy(srt_p, &orig_backup)
                    .map_err(|e| format!("Failed to create SRT backup: {e}"))?;
                backup_created = true;
            }
            fs::write(srt_p, candidate_srt)
                .map_err(|e| format!("Failed to write SRT file: {e}"))?;
        }
    }

    if ata_hits > 0 {
        fs::write(summary_path, &updated_ata)
            .map_err(|e| format!("Failed to write summary file: {e}"))?;
    }

    if (ata_hits > 0 || srt_hits > 0) && !use_regex && clean_wrong != clean_right {
        let mut next_ctx = context.clone();
        next_ctx
            .replacements
            .insert(clean_wrong.to_string(), clean_right.to_string());
        let right_lower = clean_right.to_lowercase();
        if !next_ctx
            .glossary
            .iter()
            .any(|g| g.to_lowercase() == right_lower)
        {
            next_ctx.glossary.push(clean_right.to_string());
        }
        save_context(context_path, &next_ctx)
            .map_err(|e| format!("Failed to save context file: {e}"))?;
        *context = next_ctx;
    }

    Ok(TermApplyResult {
        ata_hits,
        srt_hits,
        backup_created,
        updated_ata,
    })
}

pub fn format_error_for_modal(raw: &str) -> (String, Option<String>) {
    let mut msg = raw.trim().to_string();
    for prefix in [
        "RuntimeError: ",
        "ValueError: ",
        "OSError: ",
        "FileNotFoundError: ",
    ] {
        if let Some(rest) = msg.strip_prefix(prefix) {
            msg = rest.trim().to_string();
            break;
        }
    }

    if let (Some(start), Some(end)) = (msg.find('{'), msg.rfind('}'))
        && end > start
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&msg[start..=end])
        && let Some(err_str) = val.get("error").and_then(|v| v.as_str())
    {
        let err_trimmed = err_str.trim();
        if !err_trimmed.is_empty() {
            let prefix = msg[..start].trim();
            msg = if prefix.is_empty() {
                err_trimmed.to_string()
            } else {
                format!("{prefix} {err_trimmed}")
            };
        }
    }

    let lower = msg.to_lowercase();
    let hint = if lower.contains("context length") || lower.contains("prompt is longer") {
        Some(
            "Hint: Prompt exceeded the model's context window. Try a shorter instruction or a model with a larger context."
                .to_string(),
        )
    } else if lower.contains("could not connect") || lower.contains("connection refused") {
        Some("Hint: Ensure Ollama is running ('ollama serve') and reachable.".to_string())
    } else if lower.contains("not found") {
        Some("Hint: Pull the model with 'ollama pull <model>' or switch models.".to_string())
    } else {
        None
    };

    (msg, hint)
}

pub(crate) fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn try_clipboard_cmd(program: &str, args: &[&str], text: &str) -> bool {
    let Ok(mut child) = Command::new(program)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
    else {
        return false;
    };
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(text.as_bytes());
    }
    child.wait().is_ok_and(|s| s.success())
}

pub fn copy_to_clipboard(text: &str) -> Result<&'static str, String> {
    #[cfg(target_os = "macos")]
    {
        if try_clipboard_cmd("pbcopy", &[], text) {
            return Ok("pbcopy");
        }
    }

    #[cfg(target_os = "windows")]
    {
        if try_clipboard_cmd("clip", &[], text) {
            return Ok("clip");
        }
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let wayland = std::env::var_os("WAYLAND_DISPLAY").is_some();
        if wayland && try_clipboard_cmd("wl-copy", &[], text) {
            return Ok("wl-copy");
        }
        if try_clipboard_cmd("xclip", &["-selection", "clipboard"], text) {
            return Ok("xclip");
        }
        if try_clipboard_cmd("xsel", &["--clipboard", "--input"], text) {
            return Ok("xsel");
        }
        if !wayland && try_clipboard_cmd("wl-copy", &[], text) {
            return Ok("wl-copy");
        }
    }

    // Fallback: OSC 52 escape sequence for terminals supporting remote clipboard copy.
    let encoded = encode_base64(text.as_bytes());
    let mut stdout = std::io::stdout();
    write!(stdout, "\x1b]52;c;{encoded}\x07")
        .and_then(|()| stdout.flush())
        .map(|()| "terminal (OSC 52)")
        .map_err(|e| format!("no clipboard tool available and OSC 52 write failed: {e}"))
}
