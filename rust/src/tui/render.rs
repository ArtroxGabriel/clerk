use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use similar::{ChangeTag, TextDiff};

use super::io::{format_bytes, is_small_cpu_model, section_names};
use super::state::{
    AppState, ConsolidateModalState, ContextModalState, DiffModalState, ErrorModalState,
    FixTermState, Modal, RefineSectionState, SearchSrtState, StatusLevel,
};

pub fn draw(frame: &mut Frame, state: &AppState) {
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(5),
            Constraint::Length(2),
        ])
        .split(frame.area());

    // Header
    let title = format!(
        " Clerk — Interactive {} Refinement ({}) ",
        if state.is_video { "Summary" } else { "Ata" },
        state.filename()
    );
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            title,
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ))),
        outer[0],
    );

    // Main body: Ata pane (70%) + Sidebar (30%)
    let body = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(70), Constraint::Percentage(30)])
        .split(outer[1]);

    draw_ata_pane(frame, body[0], state);
    draw_sidebar(frame, body[1], state);
    draw_footer(frame, outer[2], state);

    // Modal overlay
    match &state.modal {
        Modal::None => {}
        Modal::FixTerm(st) => draw_fix_term_modal(frame, st),
        Modal::Context(st) => draw_context_modal(frame, st),
        Modal::Consolidate(st) => draw_consolidate_modal(frame, st),
        Modal::RefineSection(st) => draw_refine_modal(frame, st, state.is_video),
        Modal::RegenerateConfirm => draw_regenerate_modal(frame, state),
        Modal::SearchSrt(st) => draw_search_srt_modal(frame, st),
        Modal::Diff(st) => draw_diff_modal(frame, st),
        Modal::Error(st) => draw_error_modal(frame, st),
    }
}

fn draw_ata_pane(frame: &mut Frame, area: Rect, state: &AppState) {
    let lines: Vec<Line> = state
        .current_ata
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if trimmed.starts_with("# ") || trimmed.starts_with("## ") || trimmed.starts_with("### ")
            {
                Line::from(Span::styled(
                    line.to_string(),
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ))
            } else if trimmed.starts_with("* ") || trimmed.starts_with("- ") {
                Line::from(Span::styled(line.to_string(), Style::default().fg(Color::White)))
            } else {
                Line::from(line.to_string())
            }
        })
        .collect();

    let para = Paragraph::new(lines)
        .block(
            Block::default()
                .title(format!(" {} ", state.filename()))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan)),
        )
        .wrap(Wrap { trim: false })
        .scroll((state.ata_scroll, 0));
    frame.render_widget(para, area);
}

fn draw_sidebar(frame: &mut Frame, area: Rect, state: &AppState) {
    let srt_label = state
        .srt_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("none");
    let participants = if state.context.participants.is_empty() {
        "—".to_string()
    } else {
        state.context.participants.join(", ")
    };
    let glossary = if state.context.glossary.is_empty() {
        "—".to_string()
    } else {
        state.context.glossary.join(", ")
    };
    let bg_preview = if state.context.background.trim().is_empty() {
        "—".to_string()
    } else {
        state.context.background.chars().take(120).collect()
    };

    let mut lines = vec![
        Line::from(vec![
            Span::styled("File: ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(state.filename()),
        ]),
        Line::from(vec![
            Span::styled("SRT: ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(srt_label),
        ]),
        Line::from(vec![
            Span::styled("Model: ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::raw(state.llm_model.clone()),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "Participants:",
            Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        )),
        Line::from(participants),
        Line::from(Span::styled(
            "Background:",
            Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        )),
        Line::from(bg_preview),
        Line::from(Span::styled(
            "Glossary:",
            Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        )),
        Line::from(glossary),
        Line::from(""),
        Line::from(format!(
            "Term rules: {} | Undo: {}",
            state.context.replacements.len(),
            state.undo_stack.len()
        )),
    ];

    if is_small_cpu_model(&state.llm_model, state.is_gpu) {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "Tip: Small CPU model active — prefer [f] Fix Term for spelling.",
            Style::default().fg(Color::Yellow),
        )));
    }

    let sidebar = Paragraph::new(lines)
        .block(
            Block::default()
                .title(" Session Info ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray)),
        )
        .wrap(Wrap { trim: true });
    frame.render_widget(sidebar, area);
}

fn draw_footer(frame: &mut Frame, area: Rect, state: &AppState) {
    let status_style = match state.status_level {
        StatusLevel::Busy => Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD),
        StatusLevel::Error => Style::default()
            .fg(Color::Red)
            .add_modifier(Modifier::BOLD),
        StatusLevel::Info => Style::default().fg(Color::Green),
    };
    let lines = vec![
        Line::from(Span::styled(format!(" {}", state.status), status_style)),
        Line::from(Span::styled(
            " [j/k]Scroll [f]Fix [c]Ctx [C]Clean [r]Refine [R]Regen [s//]SRT [d]Diff [u]Undo [e]Err [q]Quit",
            Style::default().fg(Color::DarkGray),
        )),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn centered_rect(percent_x: u16, percent_y: u16, area: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(area);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}

fn draw_fix_term_modal(frame: &mut Frame, st: &FixTermState) {
    let area = centered_rect(72, 65, frame.area());
    frame.render_widget(Clear, area);

    let active = Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    let normal = Style::default().fg(Color::White);
    let chk = |b: bool| if b { "[x]" } else { "[ ]" };

    let mut lines = vec![
        Line::from(Span::styled(
            format!("Find:     {}{}", st.wrong, if st.focus == 0 { "█" } else { "" }),
            if st.focus == 0 { active } else { normal },
        )),
        Line::from(Span::styled(
            format!("Replace:  {}{}", st.right, if st.focus == 1 { "█" } else { "" }),
            if st.focus == 1 { active } else { normal },
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled(
                format!("{} Match Case (Aa)   ", chk(st.match_case)),
                if st.focus == 2 { active } else { normal },
            ),
            Span::styled(
                format!("{} Whole Word (\\b)   ", chk(st.whole_word)),
                if st.focus == 3 { active } else { normal },
            ),
            Span::styled(
                format!("{} Regex (.*)", chk(st.use_regex)),
                if st.focus == 4 { active } else { normal },
            ),
        ]),
        Line::from(""),
    ];

    if let Some(err) = &st.preview_error {
        lines.push(Line::from(Span::styled(
            format!("Error: {err}"),
            Style::default().fg(Color::Red),
        )));
    } else if !st.wrong.is_empty() {
        lines.push(Line::from(Span::styled(
            format!(
                "Preview: {} hit(s) in Ata, {} hit(s) in SRT",
                st.preview_ata_hits, st.preview_srt_hits
            ),
            Style::default().fg(Color::Cyan),
        )));
        for sample in &st.preview_samples {
            lines.push(Line::from(format!("  • {sample}")));
        }
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Tab/↑/↓: navigate | Space: toggle | Enter: Apply | Esc: Cancel",
        Style::default().fg(Color::DarkGray),
    )));

    let widget = Paragraph::new(lines)
        .block(
            Block::default()
                .title(" Fix Term (Find & Replace) ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan)),
        )
        .wrap(Wrap { trim: false });
    frame.render_widget(widget, area);
}

fn draw_context_modal(frame: &mut Frame, st: &ContextModalState) {
    let area = centered_rect(72, 60, frame.area());
    frame.render_widget(Clear, area);

    let active = Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    let normal = Style::default().fg(Color::White);

    let lines = vec![
        Line::from(Span::styled(
            format!(
                "Participants (CSV): {}{}",
                st.participants,
                if st.focus == 0 { "█" } else { "" }
            ),
            if st.focus == 0 { active } else { normal },
        )),
        Line::from(""),
        Line::from(Span::styled(
            format!(
                "Background:         {}{}",
                st.background,
                if st.focus == 1 { "█" } else { "" }
            ),
            if st.focus == 1 { active } else { normal },
        )),
        Line::from(""),
        Line::from(Span::styled(
            format!(
                "Glossary (CSV):     {}{}",
                st.glossary,
                if st.focus == 2 { "█" } else { "" }
            ),
            if st.focus == 2 { active } else { normal },
        )),
        Line::from(""),
        Line::from(Span::styled(
            "Tab: next field | Enter / Ctrl+s: Save | Esc: Cancel",
            Style::default().fg(Color::DarkGray),
        )),
    ];

    let widget = Paragraph::new(lines)
        .block(
            Block::default()
                .title(" Meeting Context ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan)),
        )
        .wrap(Wrap { trim: false });
    frame.render_widget(widget, area);
}

fn draw_consolidate_modal(frame: &mut Frame, st: &ConsolidateModalState) {
    let area = centered_rect(65, 50, frame.area());
    frame.render_widget(Clear, area);

    let total: u64 = st.files.iter().map(|(_, sz)| *sz).sum();
    let mut lines = vec![
        Line::from("Remove temporary/backup files?"),
        Line::from(""),
    ];
    for (path, size) in &st.files {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        lines.push(Line::from(format!("  • {name} ({})", format_bytes(*size))));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        format!("Total space to free: {}", format_bytes(total)),
        Style::default().fg(Color::Yellow),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Enter / y: Delete files | Esc / n: Cancel",
        Style::default().fg(Color::DarkGray),
    )));

    frame.render_widget(
        Paragraph::new(lines)
            .block(
                Block::default()
                    .title(" Consolidate Outputs ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Yellow)),
            )
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn draw_refine_modal(frame: &mut Frame, st: &RefineSectionState, is_video: bool) {
    let area = centered_rect(72, 60, frame.area());
    frame.render_widget(Clear, area);

    let sections = section_names(is_video);
    let active = Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD);
    let normal = Style::default().fg(Color::White);

    let mut lines = vec![Line::from(Span::styled(
        "Select section (↑/↓ or j/k, Enter to edit instruction):",
        if st.focus == 0 { active } else { normal },
    ))];
    for (idx, sec) in sections.iter().enumerate() {
        let marker = if idx == st.section_idx { "▸ " } else { "  " };
        let style = if idx == st.section_idx {
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD)
        } else {
            normal
        };
        lines.push(Line::from(Span::styled(format!("{marker}{sec}"), style)));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        format!(
            "Instruction: {}{}",
            st.instruction,
            if st.focus == 1 { "█" } else { "" }
        ),
        if st.focus == 1 { active } else { normal },
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "Tab: switch pane | Enter: Submit | Esc: Cancel",
        Style::default().fg(Color::DarkGray),
    )));

    frame.render_widget(
        Paragraph::new(lines)
            .block(
                Block::default()
                    .title(" Refine Single Section ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Cyan)),
            )
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn draw_regenerate_modal(frame: &mut Frame, state: &AppState) {
    let area = centered_rect(60, 35, frame.area());
    frame.render_widget(Clear, area);

    let kind = if state.is_video { "summary" } else { "Ata" };
    let srt_name = state
        .srt_path
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or(".srt");
    let lines = vec![
        Line::from(format!(
            "Re-generate full {kind} from '{srt_name}' using '{}'?",
            state.llm_model
        )),
        Line::from("You will review the unified diff before saving."),
        Line::from(""),
        Line::from(Span::styled(
            "Enter / y: Re-generate | Esc / n: Cancel",
            Style::default().fg(Color::DarkGray),
        )),
    ];

    frame.render_widget(
        Paragraph::new(lines)
            .block(
                Block::default()
                    .title(" Confirm Full Re-generation ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Yellow)),
            )
            .wrap(Wrap { trim: true }),
        area,
    );
}

fn draw_search_srt_modal(frame: &mut Frame, st: &SearchSrtState) {
    let area = centered_rect(80, 75, frame.area());
    frame.render_widget(Clear, area);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(3), Constraint::Length(1)])
        .split(area);

    let input_style = if st.input_focused {
        Style::default().fg(Color::Yellow)
    } else {
        Style::default().fg(Color::DarkGray)
    };
    frame.render_widget(
        Paragraph::new(format!(
            "{}{}",
            st.query,
            if st.input_focused { "█" } else { "" }
        ))
        .block(
            Block::default()
                .title(" Search SRT (Enter to search) ")
                .borders(Borders::ALL)
                .border_style(input_style),
        ),
        chunks[0],
    );

    let result_text = if st.results.is_empty() {
        "No results yet. Type a query and press Enter.".to_string()
    } else {
        st.results.join("\n\n")
    };
    frame.render_widget(
        Paragraph::new(result_text)
            .block(
                Block::default()
                    .title(" Citations ")
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Cyan)),
            )
            .wrap(Wrap { trim: false })
            .scroll((st.scroll, 0)),
        chunks[1],
    );

    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            " /: focus search | j/k/Ctrl+d/Ctrl+u/g/G: scroll | Esc: close",
            Style::default().fg(Color::DarkGray),
        ))),
        chunks[2],
    );
}

pub(crate) fn build_highlighted_diff_lines(diff_text: &str) -> Vec<Line<'static>> {
    let raw_lines: Vec<&str> = diff_text.lines().collect();
    let mut out: Vec<Line<'static>> = Vec::with_capacity(raw_lines.len());
    let mut i = 0usize;

    let del_base = Style::default().fg(Color::Red);
    let del_emph = Style::default()
        .fg(Color::White)
        .bg(Color::Red)
        .add_modifier(Modifier::BOLD);
    let ins_base = Style::default().fg(Color::Green);
    let ins_emph = Style::default()
        .fg(Color::Black)
        .bg(Color::Green)
        .add_modifier(Modifier::BOLD);

    while i < raw_lines.len() {
        let line = raw_lines[i];
        if line.starts_with("+++") || line.starts_with("---") {
            out.push(Line::from(Span::styled(
                line.to_string(),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            i += 1;
            continue;
        }
        if line.starts_with("@@") {
            out.push(Line::from(Span::styled(
                line.to_string(),
                Style::default().fg(Color::Magenta),
            )));
            i += 1;
            continue;
        }

        // Pair consecutive `-` lines with following `+` lines for inline word-level emphasis.
        if line.starts_with('-') {
            let del_start = i;
            while i < raw_lines.len()
                && raw_lines[i].starts_with('-')
                && !raw_lines[i].starts_with("---")
            {
                i += 1;
            }
            let dels = &raw_lines[del_start..i];

            let ins_start = i;
            while i < raw_lines.len()
                && raw_lines[i].starts_with('+')
                && !raw_lines[i].starts_with("+++")
            {
                i += 1;
            }
            let inss = &raw_lines[ins_start..i];

            let paired = dels.len().min(inss.len());
            let mut del_lines: Vec<Line<'static>> = Vec::with_capacity(dels.len());
            let mut ins_lines: Vec<Line<'static>> = Vec::with_capacity(inss.len());

            for idx in 0..paired {
                let old_body = &dels[idx][1..];
                let new_body = &inss[idx][1..];
                let word_diff = TextDiff::from_words(old_body, new_body);

                let mut d_spans = vec![Span::styled("-".to_string(), del_base)];
                let mut i_spans = vec![Span::styled("+".to_string(), ins_base)];
                for change in word_diff.iter_all_changes() {
                    let val = change.value().to_string();
                    match change.tag() {
                        ChangeTag::Equal => {
                            d_spans.push(Span::styled(val.clone(), del_base));
                            i_spans.push(Span::styled(val, ins_base));
                        }
                        ChangeTag::Delete => {
                            d_spans.push(Span::styled(val, del_emph));
                        }
                        ChangeTag::Insert => {
                            i_spans.push(Span::styled(val, ins_emph));
                        }
                    }
                }
                del_lines.push(Line::from(d_spans));
                ins_lines.push(Line::from(i_spans));
            }
            for &extra in &dels[paired..] {
                del_lines.push(Line::from(Span::styled(extra.to_string(), del_base)));
            }
            for &extra in &inss[paired..] {
                ins_lines.push(Line::from(Span::styled(extra.to_string(), ins_base)));
            }
            out.extend(del_lines);
            out.extend(ins_lines);
            continue;
        }

        if line.starts_with('+') {
            out.push(Line::from(Span::styled(line.to_string(), ins_base)));
        } else {
            out.push(Line::from(Span::styled(
                line.to_string(),
                Style::default().fg(Color::White),
            )));
        }
        i += 1;
    }

    out
}

fn draw_diff_modal(frame: &mut Frame, st: &DiffModalState) {
    let area = centered_rect(85, 80, frame.area());
    frame.render_widget(Clear, area);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(1)])
        .split(area);

    let lines = build_highlighted_diff_lines(&st.diff_text);

    frame.render_widget(
        Paragraph::new(lines)
            .block(
                Block::default()
                    .title(format!(" {} ", st.title))
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Cyan)),
            )
            .wrap(Wrap { trim: false })
            .scroll((st.scroll, 0)),
        chunks[0],
    );

    let hint = if st.confirm_mode {
        " Enter/y: Accept & Save | Esc/n: Discard | j/k/Ctrl+d/Ctrl+u/g/G: scroll"
    } else {
        " Esc/q: Close | j/k/Ctrl+d/Ctrl+u/g/G: scroll"
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            hint,
            Style::default().fg(Color::DarkGray),
        ))),
        chunks[1],
    );
}

fn draw_error_modal(frame: &mut Frame, st: &ErrorModalState) {
    let area = centered_rect(76, 55, frame.area());
    frame.render_widget(Clear, area);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(3), Constraint::Length(1)])
        .split(area);

    let mut lines: Vec<Line> = st
        .message
        .lines()
        .map(|line| Line::from(Span::styled(line.to_string(), Style::default().fg(Color::White))))
        .collect();
    if lines.is_empty() {
        lines.push(Line::from(Span::styled(
            "An unknown error occurred.",
            Style::default().fg(Color::White),
        )));
    }
    if let Some(hint) = &st.hint {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            hint.clone(),
            Style::default().fg(Color::Yellow),
        )));
    }
    if let Some(note) = &st.copied_notice {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            note.clone(),
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        )));
    }

    frame.render_widget(
        Paragraph::new(lines)
            .block(
                Block::default()
                    .title(format!(" {} ", st.title))
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Red)),
            )
            .wrap(Wrap { trim: false })
            .scroll((st.scroll, 0)),
        chunks[0],
    );

    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            " c/y: Copy to clipboard | j/k: scroll | Esc/Enter/q: Dismiss",
            Style::default().fg(Color::DarkGray),
        ))),
        chunks[1],
    );
}
