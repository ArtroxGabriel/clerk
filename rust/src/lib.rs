mod srt;
mod text;
mod tui;

use pyo3::prelude::*;

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(srt::parse_srt_blocks, m)?)?;
    m.add_function(wrap_pyfunction!(srt::find_matching_lines, m)?)?;
    m.add_function(wrap_pyfunction!(srt::search_srt_file, m)?)?;
    m.add_function(wrap_pyfunction!(srt::extract_search_keywords, m)?)?;

    m.add_function(wrap_pyfunction!(text::clean_srt_for_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(text::clean_llm_output, m)?)?;
    m.add_function(wrap_pyfunction!(text::is_meaningful_transcript, m)?)?;
    m.add_function(wrap_pyfunction!(text::split_transcript_smart, m)?)?;
    m.add_function(wrap_pyfunction!(text::normalize_markdown_bullets, m)?)?;
    m.add_function(wrap_pyfunction!(text::parse_summary_sections, m)?)?;
    m.add_function(wrap_pyfunction!(tui::run_tui, m)?)?;
    Ok(())
}
