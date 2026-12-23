pub mod io;
pub mod render;
pub mod state;

use std::fs;
use std::io as stdio;
use std::path::PathBuf;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;

use crate::srt;
use io::{
    apply_term_replacement, consolidate_outputs, copy_to_clipboard, find_consolidatable_files,
    load_context, parse_csv_items, preview_term_replacement, save_context,
};
use state::{Action, AppState, ConsolidateModalState, FixTermState, Modal, TuiInit, UndoSnapshot};

enum WorkerMessage {
    Proposal {
        proposed_ata: String,
        description: String,
    },
    Error(String),
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> stdio::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = stdio::stdout();
        execute!(stdout, EnterAlternateScreen)?;
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let mut stdout = stdio::stdout();
        let _ = execute!(stdout, LeaveAlternateScreen);
    }
}

#[pyfunction]
#[pyo3(signature = (
    summary_path,
    srt_path,
    context_path,
    llm_model,
    is_video,
    is_small_model,
    on_refine_section,
    on_regenerate,
))]
#[allow(clippy::too_many_arguments)]
pub fn run_tui(
    py: Python<'_>,
    summary_path: String,
    srt_path: Option<String>,
    context_path: String,
    llm_model: String,
    is_video: bool,
    is_small_model: bool,
    on_refine_section: Py<PyAny>,
    on_regenerate: Py<PyAny>,
) -> PyResult<()> {
    let summary_pb = PathBuf::from(&summary_path);
    let srt_pb = srt_path.map(PathBuf::from);
    let context_pb = PathBuf::from(&context_path);

    let initial_ata = fs::read_to_string(&summary_pb)
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to read summary file: {e}")))?;
    let context = load_context(&context_pb);

    let mut state = AppState::new(TuiInit {
        summary_path: summary_pb,
        srt_path: srt_pb,
        context_path: context_pb,
        llm_model,
        is_video,
        is_small_model,
        initial_ata,
        context,
    });

    py.allow_threads(move || -> Result<(), String> {
        let _guard =
            TerminalGuard::enter().map_err(|e| format!("Failed to initialize terminal: {e}"))?;
        let backend = CrosstermBackend::new(stdio::stdout());
        let mut terminal =
            Terminal::new(backend).map_err(|e| format!("Failed to create ratatui terminal: {e}"))?;

        let (tx, rx) = mpsc::channel::<WorkerMessage>();

        loop {
            while let Ok(msg) = rx.try_recv() {
                state.busy = false;
                match msg {
                    WorkerMessage::Proposal {
                        proposed_ata,
                        description,
                    } => {
                        state.set_status(format!("Proposal ready ({description}). Review diff."));
                        state.open_proposal_diff(proposed_ata, description);
                    }
                    WorkerMessage::Error(err) => {
                        state.open_error("LLM Error", &err);
                    }
                }
            }

            terminal
                .draw(|f| render::draw(f, &state))
                .map_err(|e| format!("Draw error: {e}"))?;

            if !event::poll(Duration::from_millis(80))
                .map_err(|e| format!("Event poll error: {e}"))?
            {
                continue;
            }

            let Event::Key(key) =
                event::read().map_err(|e| format!("Event read error: {e}"))?
            else {
                continue;
            };
            if key.kind != KeyEventKind::Press {
                continue;
            }

            let height = terminal.size().map(|s| s.height).unwrap_or(24);
            let action = state.handle_key(key, height);

            match action {
                Action::None => {}
                Action::Quit => break,
                Action::OpenFixTerm => {
                    let cached_srt_text = state
                        .srt_path
                        .as_ref()
                        .and_then(|p| fs::read_to_string(p).ok());
                    state.modal = Modal::FixTerm(FixTermState {
                        cached_srt_text,
                        ..FixTermState::default()
                    });
                }
                Action::PrepareConsolidate => {
                    let files = find_consolidatable_files(
                        &state.summary_path,
                        state.srt_path.as_deref(),
                    );
                    if files.is_empty() {
                        state.set_status("No temporary/backup files to clean up.");
                    } else {
                        state.pending_consolidate_files = files.clone();
                        state.modal = Modal::Consolidate(ConsolidateModalState { files });
                    }
                }
                Action::PreviewFixTerm => {
                    if let Modal::FixTerm(ref mut st) = state.modal {
                        if st.wrong.trim().is_empty() {
                            st.preview_ata_hits = 0;
                            st.preview_srt_hits = 0;
                            st.preview_samples.clear();
                            st.preview_error = None;
                        } else {
                            match preview_term_replacement(
                                &st.wrong,
                                &st.right,
                                &state.current_ata,
                                st.cached_srt_text.as_deref(),
                                st.match_case,
                                st.whole_word,
                                st.use_regex,
                            ) {
                                Ok(preview) => {
                                    st.preview_ata_hits = preview.ata_hits;
                                    st.preview_srt_hits = preview.srt_hits;
                                    st.preview_samples = preview.samples;
                                    st.preview_error = None;
                                }
                                Err(e) => {
                                    st.preview_error = Some(e);
                                }
                            }
                        }
                    }
                }
                Action::ApplyFixTerm {
                    wrong,
                    right,
                    match_case,
                    whole_word,
                    use_regex,
                } => {
                    let prev_ata = state.current_ata.clone();
                    let prev_srt = state
                        .srt_path
                        .as_ref()
                        .and_then(|p| fs::read_to_string(p).ok());
                    let prev_ctx = state.context.clone();

                    match apply_term_replacement(
                        &wrong,
                        &right,
                        &state.summary_path,
                        state.srt_path.as_deref(),
                        &mut state.context,
                        &state.context_path,
                        match_case,
                        whole_word,
                        use_regex,
                    ) {
                        Ok(res) => {
                            if res.ata_hits == 0 && res.srt_hits == 0 {
                                state.set_status(format!("No occurrences of '{wrong}' found."));
                            } else {
                                state.undo_stack.push(UndoSnapshot {
                                    ata_text: prev_ata,
                                    srt_text: prev_srt,
                                    context_data: Some(prev_ctx),
                                    description: format!("Fix '{wrong}' -> '{right}'"),
                                });
                                state.current_ata = res.updated_ata;
                                let backup_note = if res.backup_created {
                                    " (.srt.orig backup created)"
                                } else {
                                    ""
                                };
                                state.set_status(format!(
                                    "Replaced '{wrong}' -> '{right}' ({} Ata, {} SRT){backup_note}.",
                                    res.ata_hits, res.srt_hits
                                ));
                            }
                        }
                        Err(e) => {
                            state.open_error("Replace Failed", &e);
                        }
                    }
                }
                Action::SaveContext {
                    participants,
                    background,
                    glossary,
                } => {
                    state.context.participants = parse_csv_items(&participants);
                    state.context.background = background.trim().to_string();
                    state.context.glossary = parse_csv_items(&glossary);
                    match save_context(&state.context_path, &state.context) {
                        Ok(()) => {
                            state.set_status("Saved meeting context.");
                        }
                        Err(e) => {
                            state.open_error("Save Context Failed", &e.to_string());
                        }
                    }
                }
                Action::ExecuteConsolidate => {
                    let removed = consolidate_outputs(&state.pending_consolidate_files);
                    state.pending_consolidate_files.clear();
                    state.set_status(format!("Consolidated: removed {removed} temporary file(s)."));
                }
                Action::StartRefineSection {
                    section,
                    instruction,
                } => {
                    state.set_busy(format!("Refining section '{section}' with {}...", state.llm_model));
                    let tx_clone = tx.clone();
                    let cb = Python::with_gil(|py| on_refine_section.clone_ref(py));
                    let current_ata = state.current_ata.clone();
                    thread::spawn(move || {
                        let res = Python::with_gil(|py| {
                            cb.call1(py, (current_ata, section.clone(), instruction))
                                .and_then(|obj| obj.extract::<String>(py))
                        });
                        match res {
                            Ok(proposed_ata) => {
                                let _ = tx_clone.send(WorkerMessage::Proposal {
                                    proposed_ata,
                                    description: format!("Refine section '{section}'"),
                                });
                            }
                            Err(e) => {
                                let _ = tx_clone.send(WorkerMessage::Error(e.to_string()));
                            }
                        }
                    });
                }
                Action::StartRegenerate => {
                    state.set_busy(format!("Re-generating full document with {}...", state.llm_model));
                    let tx_clone = tx.clone();
                    let cb = Python::with_gil(|py| on_regenerate.clone_ref(py));
                    thread::spawn(move || {
                        let res = Python::with_gil(|py| {
                            cb.call0(py).and_then(|obj| obj.extract::<String>(py))
                        });
                        match res {
                            Ok(proposed_ata) => {
                                let _ = tx_clone.send(WorkerMessage::Proposal {
                                    proposed_ata,
                                    description: "Full re-generation".to_string(),
                                });
                            }
                            Err(e) => {
                                let _ = tx_clone.send(WorkerMessage::Error(e.to_string()));
                            }
                        }
                    });
                }
                Action::RunSrtSearch { query } => {
                    let results = if let Some(ref srt_path) = state.srt_path {
                        srt::search_srt_file(
                            &srt_path.to_string_lossy(),
                            &query,
                            1,
                            6,
                        )
                        .into_iter()
                        .map(|(s, e, text, _)| format!("[{s} -> {e}] {text}"))
                        .collect::<Vec<_>>()
                    } else {
                        Vec::new()
                    };
                    if let Modal::SearchSrt(ref mut st) = state.modal {
                        st.results = results;
                    }
                }
                Action::AcceptProposal {
                    proposed_ata,
                    description,
                } => {
                    let prev_ata = state.current_ata.clone();
                    match fs::write(&state.summary_path, &proposed_ata) {
                        Ok(()) => {
                            state.undo_stack.push(UndoSnapshot {
                                ata_text: prev_ata,
                                srt_text: None,
                                context_data: None,
                                description: description.clone(),
                            });
                            state.current_ata = proposed_ata;
                            state.set_status(format!("Saved: {description}."));
                        }
                        Err(e) => {
                            state.open_error("Save Summary Failed", &e.to_string());
                        }
                    }
                }
                Action::PerformUndo => {
                    if let Some(snap) = state.undo_stack.pop() {
                        let mut undo_err: Option<String> = None;
                        if let Err(e) = fs::write(&state.summary_path, &snap.ata_text) {
                            undo_err = Some(format!("Failed to restore summary: {e}"));
                        } else {
                            if let (Some(srt_path), Some(srt_text)) =
                                (&state.srt_path, snap.srt_text.as_ref())
                                && let Err(e) = fs::write(srt_path, srt_text)
                            {
                                undo_err = Some(format!("Failed to restore SRT: {e}"));
                            }
                            if undo_err.is_none()
                                && let Some(ctx) = snap.context_data.as_ref()
                            {
                                if let Err(e) = save_context(&state.context_path, ctx) {
                                    undo_err = Some(format!("Failed to restore context: {e}"));
                                } else {
                                    state.context = ctx.clone();
                                }
                            }
                        }
                        if let Some(err) = undo_err {
                            state.undo_stack.push(snap);
                            state.open_error("Undo Failed", &err);
                        } else {
                            state.current_ata = snap.ata_text;
                            state.set_status(format!("Undone: {}.", snap.description));
                        }
                    }
                }
                Action::CopyToClipboard(text) => {
                    let notice = match copy_to_clipboard(&text) {
                        Ok(method) => format!("✓ Copied to clipboard ({method})."),
                        Err(err) => format!("Copy failed: {err}"),
                    };
                    if let Modal::Error(ref mut st) = state.modal {
                        st.copied_notice = Some(notice);
                    }
                }
            }
        }
        Ok(())
    })
    .map_err(PyRuntimeError::new_err)
}

#[cfg(test)]
mod tests {
    use super::io::MeetingContextJson;
    use super::render;
    use super::state::{Action, AppState, FixTermState, Modal, TuiInit};
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use std::path::PathBuf;

    fn sample_state() -> AppState {
        AppState::new(TuiInit {
            summary_path: PathBuf::from("/tmp/meeting_ata.md"),
            srt_path: None,
            context_path: PathBuf::from("/tmp/meeting_context.json"),
            llm_model: "gemma4:e2b".to_string(),
            is_video: false,
            is_small_model: false,
            initial_ata:
                "## Contexto\n* Reunião de arquitetura.\n\n## Decisões\n* Migrar TUI para Rust.\n"
                    .to_string(),
            context: MeetingContextJson::default(),
        })
    }

    #[test]
    fn vim_scroll_and_modals_work_headlessly() {
        let mut st = sample_state();
        assert_eq!(st.ata_scroll, 0);

        st.handle_key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE), 24);
        assert_eq!(st.ata_scroll, 1);

        st.handle_key(KeyEvent::new(KeyCode::Char('g'), KeyModifiers::NONE), 24);
        assert_eq!(st.ata_scroll, 0);

        // Pressing 'f' emits OpenFixTerm; 'C' emits PrepareConsolidate
        assert_eq!(
            st.handle_key(KeyEvent::new(KeyCode::Char('f'), KeyModifiers::NONE), 24),
            Action::OpenFixTerm
        );
        assert_eq!(
            st.handle_key(KeyEvent::new(KeyCode::Char('C'), KeyModifiers::SHIFT), 24),
            Action::PrepareConsolidate
        );
        // Once mod.rs opens FixTerm, type wrong/right and press Enter -> ApplyFixTerm
        st.modal = Modal::FixTerm(FixTermState::default());
        st.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE), 24);
        st.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), 24);
        st.handle_key(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::NONE), 24);
        let act = st.handle_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), 24);
        assert_eq!(
            act,
            Action::ApplyFixTerm {
                wrong: "a".to_string(),
                right: "b".to_string(),
                match_case: false,
                whole_word: true,
                use_regex: false,
            }
        );

        // Busy blocks quit
        st.busy = true;
        assert_eq!(
            st.handle_key(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE), 24),
            Action::None
        );
        st.busy = false;
        assert_eq!(
            st.handle_key(KeyEvent::new(KeyCode::Char('q'), KeyModifiers::NONE), 24),
            Action::Quit
        );
    }

    #[test]
    fn ratatui_renders_main_screen_and_diff_modal() {
        let mut st = sample_state();
        let backend = TestBackend::new(100, 30);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| render::draw(f, &st)).unwrap();

        st.open_proposal_diff(
            "## Contexto\n* Reunião atualizada.\n".to_string(),
            "Refine Contexto".to_string(),
        );
        assert!(matches!(st.modal, Modal::Diff(_)));
        terminal.draw(|f| render::draw(f, &st)).unwrap();
    }

    #[test]
    fn diff_highlights_only_changed_words_inline() {
        use ratatui::style::Color;
        let diff = "--- ata.md (current)\n+++ ata.md (proposed)\n@@ -1 +1 @@\n-* JSON and JavaScript lose precision.\n+* JSON and Gabrigas lose precision.\n";
        let lines = render::build_highlighted_diff_lines(diff);
        let del_line = &lines[3];
        let ins_line = &lines[4];

        assert!(
            del_line
                .spans
                .iter()
                .any(|s| s.content == "JavaScript" && s.style.bg == Some(Color::Red))
        );
        assert!(
            ins_line
                .spans
                .iter()
                .any(|s| s.content == "Gabrigas" && s.style.bg == Some(Color::Green))
        );
        assert!(
            del_line
                .spans
                .iter()
                .any(|s| s.content.contains("JSON") && s.style.bg.is_none())
        );
    }

    #[test]
    fn error_modal_formats_ollama_json_copies_and_recalls() {
        use super::io::{encode_base64, format_error_for_modal};
        use super::state::StatusLevel;

        assert_eq!(encode_base64(b"hello"), "aGVsbG8=");

        let raw = r#"RuntimeError: ollama request failed: 400 {"error":"the prompt is longer than the context length currently available to the model"}"#;
        let (clean, hint) = format_error_for_modal(raw);
        assert!(!clean.starts_with("RuntimeError:"));
        assert!(!clean.contains("{\"error\""));
        assert!(clean.contains("400 the prompt is longer than the context length"));
        assert!(hint.as_deref().is_some_and(|h| h.contains("context window")));

        let mut st = sample_state();
        st.open_error("LLM Error", raw);
        assert_eq!(st.status_level, StatusLevel::Error);
        assert!(matches!(st.modal, Modal::Error(_)));
        assert!(st.last_error.is_some());

        // Copy returns CopyToClipboard with error message & hint
        let copy_act = st.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE), 24);
        match copy_act {
            Action::CopyToClipboard(payload) => {
                assert!(payload.contains("LLM Error:"));
                assert!(payload.contains("context length"));
                assert!(payload.contains("Hint:"));
            }
            other => panic!("expected CopyToClipboard, got {other:?}"),
        }

        // Render modal headlessly
        let backend = TestBackend::new(100, 30);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| render::draw(f, &st)).unwrap();

        // Dismiss with Esc, keep last_error, reopen with 'e'
        st.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), 24);
        assert!(matches!(st.modal, Modal::None));
        assert_eq!(st.status_level, StatusLevel::Error);
        assert!(st.status.contains("[e]"));

        st.handle_key(KeyEvent::new(KeyCode::Char('e'), KeyModifiers::NONE), 24);
        assert!(matches!(st.modal, Modal::Error(_)));

        // Dismiss and verify non-error status resets StatusLevel to Info
        st.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), 24);
        st.handle_key(KeyEvent::new(KeyCode::Char('R'), KeyModifiers::SHIFT), 24);
        assert_eq!(st.status_level, StatusLevel::Info);

        // Long single-line error with no newline or hint should still scroll
        let long_msg = "x".repeat(200);
        st.open_error("Long Error", &long_msg);
        st.handle_key(KeyEvent::new(KeyCode::Char('j'), KeyModifiers::NONE), 24);
        match &st.modal {
            Modal::Error(err_st) => assert!(err_st.scroll > 0),
            other => panic!("expected Error modal, got {other:?}"),
        }
    }

    #[test]
    fn native_term_preview_apply_and_consolidate_work() {
        use super::io::{
            apply_term_replacement, find_consolidatable_files, parse_csv_items,
            preview_term_replacement,
        };
        use std::fs;

        let dir = std::env::temp_dir().join("clerk_native_term_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let ata_path = dir.join("sync_ata.md");
        let srt_path = dir.join("sync_transcript.srt");
        let ctx_path = dir.join("sync_context.json");
        let plain_orig = dir.join("sync.srt.orig");

        fs::write(&ata_path, "## Contexto\n* Kubernets e KubernetsExtra.\n").unwrap();
        fs::write(&srt_path, "1\n00:00:01,000 --> 00:00:03,000\nKubernets hoje.\n").unwrap();
        fs::write(&plain_orig, "backup").unwrap();

        let preview = preview_term_replacement(
            "Kubernets",
            "Kubernetes",
            "## Contexto\n* Kubernets e KubernetsExtra.\n",
            Some("1\n00:00:01,000 --> 00:00:03,000\nKubernets hoje.\n"),
            false,
            true,
            false,
        )
        .unwrap();
        assert_eq!(preview.ata_hits, 1);
        assert_eq!(preview.srt_hits, 1);
        assert!(!preview.samples.is_empty());

        let mut ctx = MeetingContextJson::default();
        let res = apply_term_replacement(
            "Kubernets",
            "Kubernetes",
            &ata_path,
            Some(&srt_path),
            &mut ctx,
            &ctx_path,
            false,
            true,
            false,
        )
        .unwrap();
        assert_eq!(res.ata_hits, 1);
        assert_eq!(res.srt_hits, 1);
        assert!(res.backup_created);
        assert!(res.updated_ata.contains("Kubernetes e KubernetsExtra"));
        assert_eq!(
            ctx.replacements.get("Kubernets").map(String::as_str),
            Some("Kubernetes")
        );

        let consolidatable = find_consolidatable_files(&ata_path, None);
        assert!(consolidatable.iter().any(|(p, _)| p == &plain_orig));

        // Invalid regex returns Err cleanly
        assert!(
            preview_term_replacement("[unclosed", "x", "abc", None, false, false, true).is_err()
        );

        // Second apply on the same SRT preserves the original .srt.orig backup and uses NoExpand for literal '$'
        let second = apply_term_replacement(
            "hoje",
            "$1_literal",
            &ata_path,
            Some(&srt_path),
            &mut ctx,
            &ctx_path,
            false,
            true,
            false,
        )
        .unwrap();
        assert_eq!(second.srt_hits, 1);
        assert!(!second.backup_created);
        let orig_content = fs::read_to_string(dir.join("sync_transcript.srt.orig")).unwrap();
        assert!(orig_content.contains("Kubernets hoje."));
        let updated_srt = fs::read_to_string(&srt_path).unwrap();
        assert!(updated_srt.contains("$1_literal"));

        let items = parse_csv_items("# comment\n- Alice, * Bob; charlie\n");
        assert_eq!(items, vec!["Alice", "Bob", "charlie"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vim_scroll_helper_supports_page_and_home_end() {
        use super::state::apply_vim_scroll;

        let mut scroll = 0u16;
        assert!(apply_vim_scroll(
            &mut scroll,
            KeyEvent::new(KeyCode::PageDown, KeyModifiers::NONE),
            5,
            20
        ));
        assert_eq!(scroll, 5);
        assert!(apply_vim_scroll(
            &mut scroll,
            KeyEvent::new(KeyCode::End, KeyModifiers::NONE),
            5,
            20
        ));
        assert_eq!(scroll, 20);
        assert!(apply_vim_scroll(
            &mut scroll,
            KeyEvent::new(KeyCode::Home, KeyModifiers::NONE),
            5,
            20
        ));
        assert_eq!(scroll, 0);
    }
}
