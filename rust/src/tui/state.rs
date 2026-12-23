use std::path::PathBuf;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::io::{MeetingContextJson, build_unified_diff, format_error_for_modal, section_names};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusLevel {
    Info,
    Busy,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorModalState {
    pub title: String,
    pub message: String,
    pub hint: Option<String>,
    pub scroll: u16,
    pub copied_notice: Option<String>,
}

#[derive(Debug, Clone)]
pub struct UndoSnapshot {
    pub ata_text: String,
    pub srt_text: Option<String>,
    pub context_data: Option<MeetingContextJson>,
    pub description: String,
}

#[derive(Debug, Clone)]
pub struct FixTermState {
    pub wrong: String,
    pub right: String,
    pub match_case: bool,
    pub whole_word: bool,
    pub use_regex: bool,
    /// 0 = wrong, 1 = right, 2 = match_case, 3 = whole_word, 4 = use_regex
    pub focus: usize,
    pub preview_ata_hits: usize,
    pub preview_srt_hits: usize,
    pub preview_samples: Vec<String>,
    pub preview_error: Option<String>,
}

impl Default for FixTermState {
    fn default() -> Self {
        Self {
            wrong: String::new(),
            right: String::new(),
            match_case: false,
            whole_word: true,
            use_regex: false,
            focus: 0,
            preview_ata_hits: 0,
            preview_srt_hits: 0,
            preview_samples: Vec::new(),
            preview_error: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ContextModalState {
    pub participants: String,
    pub background: String,
    pub glossary: String,
    /// 0 = participants, 1 = background, 2 = glossary
    pub focus: usize,
}

#[derive(Debug, Clone)]
pub struct RefineSectionState {
    pub section_idx: usize,
    pub instruction: String,
    /// 0 = section selector, 1 = instruction input
    pub focus: usize,
}

#[derive(Debug, Clone)]
pub struct SearchSrtState {
    pub query: String,
    pub results: Vec<String>,
    pub scroll: u16,
    pub input_focused: bool,
}

#[derive(Debug, Clone)]
pub struct DiffModalState {
    pub title: String,
    pub diff_text: String,
    pub scroll: u16,
    pub confirm_mode: bool,
    pub proposed_ata: Option<String>,
    pub proposal_description: String,
}

#[derive(Debug, Clone)]
pub struct ConsolidateModalState {
    pub files: Vec<(PathBuf, u64)>,
}

#[derive(Debug, Clone)]
pub enum Modal {
    None,
    FixTerm(FixTermState),
    Context(ContextModalState),
    Consolidate(ConsolidateModalState),
    RefineSection(RefineSectionState),
    RegenerateConfirm,
    SearchSrt(SearchSrtState),
    Diff(DiffModalState),
    Error(ErrorModalState),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    None,
    Quit,
    PreviewFixTerm,
    ApplyFixTerm {
        wrong: String,
        right: String,
        match_case: bool,
        whole_word: bool,
        use_regex: bool,
    },
    SaveContext {
        participants: String,
        background: String,
        glossary: String,
    },
    ExecuteConsolidate,
    StartRefineSection {
        section: String,
        instruction: String,
    },
    StartRegenerate,
    RunSrtSearch {
        query: String,
    },
    AcceptProposal {
        proposed_ata: String,
        description: String,
    },
    PerformUndo,
    CopyToClipboard(String),
}

pub struct AppState {
    pub summary_path: PathBuf,
    pub srt_path: Option<PathBuf>,
    pub context_path: PathBuf,
    pub llm_model: String,
    pub is_video: bool,
    pub is_gpu: bool,
    pub initial_ata: String,
    pub current_ata: String,
    pub context: MeetingContextJson,
    pub undo_stack: Vec<UndoSnapshot>,
    pub ata_scroll: u16,
    pub busy: bool,
    pub status: String,
    pub status_level: StatusLevel,
    pub last_error: Option<ErrorModalState>,
    pub modal: Modal,
    pub pending_consolidate_files: Vec<(PathBuf, u64)>,
}

impl AppState {
    pub fn new(
        summary_path: PathBuf,
        srt_path: Option<PathBuf>,
        context_path: PathBuf,
        llm_model: String,
        is_video: bool,
        is_gpu: bool,
        initial_ata: String,
        context: MeetingContextJson,
    ) -> Self {
        Self {
            summary_path,
            srt_path,
            context_path,
            llm_model,
            is_video,
            is_gpu,
            current_ata: initial_ata.clone(),
            initial_ata,
            context,
            undo_stack: Vec::new(),
            ata_scroll: 0,
            busy: false,
            status: "Ready. Press a key below to refine, search SRT, or edit context.".to_string(),
            status_level: StatusLevel::Info,
            last_error: None,
            modal: Modal::None,
            pending_consolidate_files: Vec::new(),
        }
    }

    pub fn set_status(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_level = StatusLevel::Info;
    }

    pub fn set_busy(&mut self, msg: impl Into<String>) {
        self.busy = true;
        self.status = msg.into();
        self.status_level = StatusLevel::Busy;
    }

    pub fn open_error(&mut self, title: impl Into<String>, raw_error: &str) {
        let title_str = title.into();
        let (message, hint) = format_error_for_modal(raw_error);
        let err_state = ErrorModalState {
            title: title_str.clone(),
            message: message.clone(),
            hint,
            scroll: 0,
            copied_notice: None,
        };
        self.last_error = Some(err_state.clone());
        let first_line = message.lines().next().unwrap_or("").trim();
        self.status = format!("{title_str}: {first_line} (press [e] to view)");
        self.status_level = StatusLevel::Error;
        self.modal = Modal::Error(err_state);
    }

    pub fn filename(&self) -> String {
        self.summary_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("ata.md")
            .to_string()
    }

    pub fn open_proposal_diff(&mut self, proposed_ata: String, description: String) {
        let diff_text = build_unified_diff(&self.current_ata, &proposed_ata, &self.filename());
        if diff_text.trim().is_empty() {
            self.set_status("No changes proposed by the model.");
            return;
        }
        self.modal = Modal::Diff(DiffModalState {
            title: format!("Review Proposal — {description}"),
            diff_text,
            scroll: 0,
            confirm_mode: true,
            proposed_ata: Some(proposed_ata),
            proposal_description: description,
        });
    }

    pub fn handle_key(&mut self, key: KeyEvent, page_height: u16) -> Action {
        let half_page = (page_height / 2).max(5);
        match &mut self.modal {
            Modal::None => self.handle_main_key(key, half_page),
            Modal::FixTerm(_) => self.handle_fix_term_key(key),
            Modal::Context(_) => self.handle_context_key(key),
            Modal::Consolidate(_) => self.handle_consolidate_key(key),
            Modal::RefineSection(_) => self.handle_refine_key(key),
            Modal::RegenerateConfirm => self.handle_regenerate_key(key),
            Modal::SearchSrt(_) => self.handle_search_srt_key(key, half_page),
            Modal::Diff(_) => self.handle_diff_key(key, half_page),
            Modal::Error(_) => self.handle_error_key(key, half_page),
        }
    }

    fn handle_main_key(&mut self, key: KeyEvent, half_page: u16) -> Action {
        let max_scroll = self.current_ata.lines().count().saturating_sub(1) as u16;
        match (key.code, key.modifiers) {
            (KeyCode::Char('j') | KeyCode::Down, KeyModifiers::NONE) => {
                self.ata_scroll = (self.ata_scroll + 1).min(max_scroll);
                Action::None
            }
            (KeyCode::Char('k') | KeyCode::Up, KeyModifiers::NONE) => {
                self.ata_scroll = self.ata_scroll.saturating_sub(1);
                Action::None
            }
            (KeyCode::Char('d'), KeyModifiers::CONTROL) | (KeyCode::PageDown, _) => {
                self.ata_scroll = (self.ata_scroll + half_page).min(max_scroll);
                Action::None
            }
            (KeyCode::Char('u'), KeyModifiers::CONTROL) | (KeyCode::PageUp, _) => {
                self.ata_scroll = self.ata_scroll.saturating_sub(half_page);
                Action::None
            }
            (KeyCode::Char('g'), KeyModifiers::NONE) | (KeyCode::Home, _) => {
                self.ata_scroll = 0;
                Action::None
            }
            (KeyCode::Char('G'), _) | (KeyCode::End, _) => {
                self.ata_scroll = max_scroll;
                Action::None
            }
            (KeyCode::Char('q'), KeyModifiers::NONE) | (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                if self.busy {
                    self.status = "Wait for the current LLM request to finish before quitting.".to_string();
                    Action::None
                } else {
                    Action::Quit
                }
            }
            _ if self.busy => {
                self.status = "LLM request in progress — please wait...".to_string();
                Action::None
            }
            (KeyCode::Char('f'), KeyModifiers::NONE) => {
                self.modal = Modal::FixTerm(FixTermState::default());
                Action::None
            }
            (KeyCode::Char('c'), KeyModifiers::NONE) => {
                self.modal = Modal::Context(ContextModalState {
                    participants: self.context.participants.join(", "),
                    background: self.context.background.clone(),
                    glossary: self.context.glossary.join(", "),
                    focus: 0,
                });
                Action::None
            }
            (KeyCode::Char('C'), _) => {
                let files = super::io::find_consolidatable_files(
                    &self.summary_path,
                    self.srt_path.as_deref(),
                );
                if files.is_empty() {
                    self.set_status("No temporary/backup files to clean up.");
                } else {
                    self.pending_consolidate_files = files.clone();
                    self.modal = Modal::Consolidate(ConsolidateModalState { files });
                }
                Action::None
            }
            (KeyCode::Char('r'), KeyModifiers::NONE) => {
                self.modal = Modal::RefineSection(RefineSectionState {
                    section_idx: 0,
                    instruction: String::new(),
                    focus: 0,
                });
                Action::None
            }
            (KeyCode::Char('R'), _) => {
                if self.srt_path.as_ref().is_some_and(|p| p.is_file()) {
                    self.modal = Modal::RegenerateConfirm;
                } else {
                    self.set_status("Full re-generation requires a companion .srt file.");
                }
                Action::None
            }
            (KeyCode::Char('s') | KeyCode::Char('/'), KeyModifiers::NONE) => {
                if self.srt_path.as_ref().is_some_and(|p| p.is_file()) {
                    self.modal = Modal::SearchSrt(SearchSrtState {
                        query: String::new(),
                        results: Vec::new(),
                        scroll: 0,
                        input_focused: true,
                    });
                } else {
                    self.set_status("SRT search requires a companion .srt file.");
                }
                Action::None
            }
            (KeyCode::Char('d'), KeyModifiers::NONE) => {
                let diff_text =
                    build_unified_diff(&self.initial_ata, &self.current_ata, &self.filename());
                let body = if diff_text.trim().is_empty() {
                    "No changes made since session start.".to_string()
                } else {
                    diff_text
                };
                self.modal = Modal::Diff(DiffModalState {
                    title: "Session Diff (since start)".to_string(),
                    diff_text: body,
                    scroll: 0,
                    confirm_mode: false,
                    proposed_ata: None,
                    proposal_description: String::new(),
                });
                Action::None
            }
            (KeyCode::Char('u'), KeyModifiers::NONE) => {
                if self.undo_stack.is_empty() {
                    self.set_status("Nothing to undo.");
                    Action::None
                } else {
                    Action::PerformUndo
                }
            }
            (KeyCode::Char('e'), KeyModifiers::NONE) => {
                if let Some(mut err) = self.last_error.clone() {
                    err.copied_notice = None;
                    err.scroll = 0;
                    self.modal = Modal::Error(err);
                } else {
                    self.set_status("No errors recorded in this session.");
                }
                Action::None
            }
            _ => Action::None,
        }
    }

    fn handle_fix_term_key(&mut self, key: KeyEvent) -> Action {
        let Modal::FixTerm(st) = &mut self.modal else {
            return Action::None;
        };
        match key.code {
            KeyCode::Esc => {
                self.modal = Modal::None;
                Action::None
            }
            KeyCode::Tab | KeyCode::Down => {
                st.focus = (st.focus + 1) % 5;
                Action::None
            }
            KeyCode::BackTab | KeyCode::Up => {
                st.focus = (st.focus + 4) % 5;
                Action::None
            }
            KeyCode::Enter => {
                if st.wrong.trim().is_empty() {
                    return Action::None;
                }
                let action = Action::ApplyFixTerm {
                    wrong: st.wrong.clone(),
                    right: st.right.clone(),
                    match_case: st.match_case,
                    whole_word: st.whole_word,
                    use_regex: st.use_regex,
                };
                self.modal = Modal::None;
                action
            }
            KeyCode::Char(' ') if st.focus >= 2 => {
                match st.focus {
                    2 => st.match_case = !st.match_case,
                    3 => st.whole_word = !st.whole_word,
                    4 => st.use_regex = !st.use_regex,
                    _ => {}
                }
                Action::PreviewFixTerm
            }
            KeyCode::Backspace if st.focus == 0 => {
                st.wrong.pop();
                Action::PreviewFixTerm
            }
            KeyCode::Backspace if st.focus == 1 => {
                st.right.pop();
                Action::PreviewFixTerm
            }
            KeyCode::Char(c) if st.focus == 0 => {
                st.wrong.push(c);
                Action::PreviewFixTerm
            }
            KeyCode::Char(c) if st.focus == 1 => {
                st.right.push(c);
                Action::PreviewFixTerm
            }
            _ => Action::None,
        }
    }

    fn handle_context_key(&mut self, key: KeyEvent) -> Action {
        let Modal::Context(st) = &mut self.modal else {
            return Action::None;
        };
        match (key.code, key.modifiers) {
            (KeyCode::Esc, _) => {
                self.modal = Modal::None;
                Action::None
            }
            (KeyCode::Tab, _) => {
                st.focus = (st.focus + 1) % 3;
                Action::None
            }
            (KeyCode::BackTab, _) => {
                st.focus = (st.focus + 2) % 3;
                Action::None
            }
            (KeyCode::Char('s'), KeyModifiers::CONTROL) | (KeyCode::Enter, KeyModifiers::NONE) => {
                let action = Action::SaveContext {
                    participants: st.participants.clone(),
                    background: st.background.clone(),
                    glossary: st.glossary.clone(),
                };
                self.modal = Modal::None;
                action
            }
            (KeyCode::Backspace, _) => {
                match st.focus {
                    0 => {
                        st.participants.pop();
                    }
                    1 => {
                        st.background.pop();
                    }
                    2 => {
                        st.glossary.pop();
                    }
                    _ => {}
                }
                Action::None
            }
            (KeyCode::Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                match st.focus {
                    0 => st.participants.push(c),
                    1 => st.background.push(c),
                    2 => st.glossary.push(c),
                    _ => {}
                }
                Action::None
            }
            _ => Action::None,
        }
    }

    fn handle_consolidate_key(&mut self, key: KeyEvent) -> Action {
        match key.code {
            KeyCode::Esc | KeyCode::Char('n') | KeyCode::Char('N') => {
                self.modal = Modal::None;
                Action::None
            }
            KeyCode::Enter | KeyCode::Char('y') | KeyCode::Char('Y') => {
                self.modal = Modal::None;
                Action::ExecuteConsolidate
            }
            _ => Action::None,
        }
    }

    fn handle_refine_key(&mut self, key: KeyEvent) -> Action {
        let sections = section_names(self.is_video);
        let Modal::RefineSection(st) = &mut self.modal else {
            return Action::None;
        };
        match key.code {
            KeyCode::Esc => {
                self.modal = Modal::None;
                Action::None
            }
            KeyCode::Tab | KeyCode::BackTab => {
                st.focus = 1 - st.focus;
                Action::None
            }
            KeyCode::Down | KeyCode::Char('j') if st.focus == 0 => {
                st.section_idx = (st.section_idx + 1) % sections.len();
                Action::None
            }
            KeyCode::Up | KeyCode::Char('k') if st.focus == 0 => {
                st.section_idx = (st.section_idx + sections.len() - 1) % sections.len();
                Action::None
            }
            KeyCode::Enter if st.focus == 0 => {
                st.focus = 1;
                Action::None
            }
            KeyCode::Enter if st.focus == 1 => {
                if st.instruction.trim().is_empty() {
                    return Action::None;
                }
                let action = Action::StartRefineSection {
                    section: sections[st.section_idx].to_string(),
                    instruction: st.instruction.trim().to_string(),
                };
                self.modal = Modal::None;
                action
            }
            KeyCode::Backspace if st.focus == 1 => {
                st.instruction.pop();
                Action::None
            }
            KeyCode::Char(c) if st.focus == 1 => {
                st.instruction.push(c);
                Action::None
            }
            _ => Action::None,
        }
    }

    fn handle_regenerate_key(&mut self, key: KeyEvent) -> Action {
        match key.code {
            KeyCode::Esc | KeyCode::Char('n') | KeyCode::Char('N') => {
                self.modal = Modal::None;
                Action::None
            }
            KeyCode::Enter | KeyCode::Char('y') | KeyCode::Char('Y') => {
                self.modal = Modal::None;
                Action::StartRegenerate
            }
            _ => Action::None,
        }
    }

    fn handle_search_srt_key(&mut self, key: KeyEvent, half_page: u16) -> Action {
        let Modal::SearchSrt(st) = &mut self.modal else {
            return Action::None;
        };
        let max_scroll = st.results.len().saturating_mul(3) as u16;
        if st.input_focused {
            match key.code {
                KeyCode::Esc => {
                    self.modal = Modal::None;
                    Action::None
                }
                KeyCode::Tab => {
                    st.input_focused = false;
                    Action::None
                }
                KeyCode::Enter => {
                    let q = st.query.trim().to_string();
                    if q.is_empty() {
                        Action::None
                    } else {
                        st.input_focused = false;
                        st.scroll = 0;
                        Action::RunSrtSearch { query: q }
                    }
                }
                KeyCode::Backspace => {
                    st.query.pop();
                    Action::None
                }
                KeyCode::Char(c) => {
                    st.query.push(c);
                    Action::None
                }
                _ => Action::None,
            }
        } else {
            match (key.code, key.modifiers) {
                (KeyCode::Esc | KeyCode::Char('q'), _) => {
                    self.modal = Modal::None;
                    Action::None
                }
                (KeyCode::Char('/') | KeyCode::Tab, _) => {
                    st.input_focused = true;
                    Action::None
                }
                (KeyCode::Char('j') | KeyCode::Down, _) => {
                    st.scroll = (st.scroll + 1).min(max_scroll);
                    Action::None
                }
                (KeyCode::Char('k') | KeyCode::Up, _) => {
                    st.scroll = st.scroll.saturating_sub(1);
                    Action::None
                }
                (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
                    st.scroll = (st.scroll + half_page).min(max_scroll);
                    Action::None
                }
                (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
                    st.scroll = st.scroll.saturating_sub(half_page);
                    Action::None
                }
                (KeyCode::Char('g'), KeyModifiers::NONE) => {
                    st.scroll = 0;
                    Action::None
                }
                (KeyCode::Char('G'), _) => {
                    st.scroll = max_scroll;
                    Action::None
                }
                _ => Action::None,
            }
        }
    }

    fn handle_diff_key(&mut self, key: KeyEvent, half_page: u16) -> Action {
        let Modal::Diff(st) = &mut self.modal else {
            return Action::None;
        };
        let max_scroll = st.diff_text.lines().count().saturating_sub(1) as u16;
        match (key.code, key.modifiers) {
            (KeyCode::Esc | KeyCode::Char('q') | KeyCode::Char('n'), _) => {
                self.modal = Modal::None;
                Action::None
            }
            (KeyCode::Char('y') | KeyCode::Enter, _) if st.confirm_mode => {
                let proposed = st.proposed_ata.clone().unwrap_or_default();
                let desc = st.proposal_description.clone();
                self.modal = Modal::None;
                Action::AcceptProposal {
                    proposed_ata: proposed,
                    description: desc,
                }
            }
            (KeyCode::Char('j') | KeyCode::Down, _) => {
                st.scroll = (st.scroll + 1).min(max_scroll);
                Action::None
            }
            (KeyCode::Char('k') | KeyCode::Up, _) => {
                st.scroll = st.scroll.saturating_sub(1);
                Action::None
            }
            (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
                st.scroll = (st.scroll + half_page).min(max_scroll);
                Action::None
            }
            (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
                st.scroll = st.scroll.saturating_sub(half_page);
                Action::None
            }
            (KeyCode::Char('g'), KeyModifiers::NONE) => {
                st.scroll = 0;
                Action::None
            }
            (KeyCode::Char('G'), _) => {
                st.scroll = max_scroll;
                Action::None
            }
            _ => Action::None,
        }
    }

    fn handle_error_key(&mut self, key: KeyEvent, half_page: u16) -> Action {
        let Modal::Error(st) = &mut self.modal else {
            return Action::None;
        };
        let msg_lines: usize = st
            .message
            .lines()
            .map(|l| l.chars().count().max(1).div_ceil(30))
            .sum();
        let hint_lines = st
            .hint
            .as_ref()
            .map_or(0, |h| 2 + h.chars().count().max(1).div_ceil(30));
        let notice_lines = st
            .copied_notice
            .as_ref()
            .map_or(0, |n| 2 + n.chars().count().max(1).div_ceil(30));
        let max_scroll = msg_lines
            .saturating_add(hint_lines)
            .saturating_add(notice_lines)
            .saturating_sub(1) as u16;
        match (key.code, key.modifiers) {
            (KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q'), _) => {
                self.modal = Modal::None;
                Action::None
            }
            (KeyCode::Char('c') | KeyCode::Char('y'), KeyModifiers::NONE) => {
                let mut payload = format!("{}: {}", st.title, st.message);
                if let Some(hint) = &st.hint {
                    payload.push('\n');
                    payload.push_str(hint);
                }
                Action::CopyToClipboard(payload)
            }
            (KeyCode::Char('j') | KeyCode::Down, _) => {
                st.scroll = (st.scroll + 1).min(max_scroll);
                Action::None
            }
            (KeyCode::Char('k') | KeyCode::Up, _) => {
                st.scroll = st.scroll.saturating_sub(1);
                Action::None
            }
            (KeyCode::Char('d'), KeyModifiers::CONTROL) | (KeyCode::PageDown, _) => {
                st.scroll = (st.scroll + half_page).min(max_scroll);
                Action::None
            }
            (KeyCode::Char('u'), KeyModifiers::CONTROL) | (KeyCode::PageUp, _) => {
                st.scroll = st.scroll.saturating_sub(half_page);
                Action::None
            }
            (KeyCode::Char('g'), KeyModifiers::NONE) | (KeyCode::Home, _) => {
                st.scroll = 0;
                Action::None
            }
            (KeyCode::Char('G'), _) | (KeyCode::End, _) => {
                st.scroll = max_scroll;
                Action::None
            }
            _ => Action::None,
        }
    }
}
