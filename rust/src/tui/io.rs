use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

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
