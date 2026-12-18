from __future__ import annotations

from clerk.prompts import (
    CpuPromptStrategy,
    GpuPromptStrategy,
    PromptManager,
    clean_llm_output,
    clean_srt_for_prompt,
    get_language_name,
    is_meaningful_transcript,
)


def test_clean_llm_output() -> None:
    raw = """<<<ITEMS>>>
- Item 1
- Item 2
<<<END ITEMS>>>"""
    assert clean_llm_output(raw) == "- Item 1\n- Item 2"

    raw_consolidado = """<<<consolidado>>>
- Item A
- Item B
<<<END CONSOLIDADO>>>"""
    assert clean_llm_output(raw_consolidado) == "- Item A\n- Item B"


def test_get_language_name() -> None:
    assert get_language_name("pt") == "Portuguese"
    assert get_language_name("en") == "English"
    assert get_language_name(None) == "Portuguese"
    assert get_language_name("custom") == "custom"


def test_clean_srt_for_prompt() -> None:
    raw_srt = """1
00:00:00,000 --> 00:00:02,500
Hello world, welcome to the test.

2
00:00:03,000 --> 00:00:05,000
This is a secondary line.
"""
    cleaned = clean_srt_for_prompt(raw_srt)
    assert "00:00:00" not in cleaned
    assert "1" not in cleaned.splitlines()
    assert "Hello world, welcome to the test." in cleaned
    assert "This is a secondary line." in cleaned


def test_is_meaningful_transcript() -> None:
    assert is_meaningful_transcript("Reunião produtiva com decisões importantes sobre o projeto.") is True
    assert is_meaningful_transcript("") is False
    assert is_meaningful_transcript("   ") is False
    assert is_meaningful_transcript("[Music]") is False
    assert is_meaningful_transcript("noise noise noise noise") is False
    assert is_meaningful_transcript("3 words noise") is False


def test_prompt_manager_and_strategies() -> None:
    cpu_strat = PromptManager.get_strategy(is_gpu_model=False)
    gpu_strat = PromptManager.get_strategy(is_gpu_model=True)

    assert isinstance(cpu_strat, CpuPromptStrategy)
    assert isinstance(gpu_strat, GpuPromptStrategy)

    meeting_prompt_cpu = cpu_strat.build_summary_prompt("test transcript", "Portuguese", is_video=False)
    assert "## Contexto" in meeting_prompt_cpu
    assert "## Pauta e discussões" in meeting_prompt_cpu
    assert "## Decisões" in meeting_prompt_cpu
    assert "## Encaminhamentos" in meeting_prompt_cpu
    assert "## Pendências" in meeting_prompt_cpu
    assert "<<<TRANSCRIPT>>>" in meeting_prompt_cpu
    assert "<<<END TRANSCRIPT>>>" in meeting_prompt_cpu

    meeting_prompt_gpu = gpu_strat.build_summary_prompt("test transcript", "Portuguese", is_video=False)
    assert "## Contexto" in meeting_prompt_gpu
    assert "## Pauta e discussões" in meeting_prompt_gpu
    assert "## Encaminhamentos" in meeting_prompt_gpu

    video_prompt_gpu = gpu_strat.build_summary_prompt("test transcript", "English", is_video=True)
    assert "## Resumo geral" in video_prompt_gpu
    assert "content strategist" in video_prompt_gpu
    assert "<<<TRANSCRIPT>>>" in video_prompt_gpu
    assert "<<<END TRANSCRIPT>>>" in video_prompt_gpu
    assert video_prompt_gpu.index("<<<END TRANSCRIPT>>>") < video_prompt_gpu.index("OUTPUT FORMAT:")
    assert meeting_prompt_cpu.index("<<<END TRANSCRIPT>>>") < meeting_prompt_cpu.index("OUTPUT FORMAT:")
    assert "phonetic spelling variations" in meeting_prompt_cpu
    assert "phonetic spelling variations" in meeting_prompt_gpu
    assert "phonetic spelling variations" in cpu_strat.build_consolidation_prompt("Contexto", "- a", "Portuguese")
    assert "phonetic spelling variations" in gpu_strat.build_consolidation_prompt("Contexto", "- a", "Portuguese")
    assert "<<<DRAFT>>>" in cpu_strat.build_review_prompt("## Contexto\n- a", "Portuguese")
    assert "<<<DRAFT>>>" in gpu_strat.build_review_prompt("## Contexto\n- a", "Portuguese")


def test_custom_prompt_strategy() -> None:
    from clerk.prompts import CustomPromptStrategy

    custom_summary = "Custom summary for {language}: {transcript}"
    custom_consolidation = "Consolidate category {category} in {language}: {items}"
    strat = CustomPromptStrategy(custom_summary, custom_consolidation)

    p_summary = strat.build_summary_prompt("my transcript", "Portuguese", is_video=False)
    assert p_summary == "Custom summary for Portuguese: my transcript"

    p_cons = strat.build_consolidation_prompt("Pontos principais", "- item 1", "Portuguese")
    assert p_cons == "Consolidate category Pontos principais in Portuguese: - item 1"

    no_placeholder_strat = CustomPromptStrategy("Simple summary prompt for {language}")
    p_auto = no_placeholder_strat.build_summary_prompt("my transcript", "English", is_video=False)
    assert "Simple summary prompt for English" in p_auto
    assert "<<<TRANSCRIPT>>>\nmy transcript\n<<<END TRANSCRIPT>>>" in p_auto


def test_custom_prompt_injects_meeting_context_before_transcript_body() -> None:
    from clerk.prompts import CustomPromptStrategy

    strat = CustomPromptStrategy("Summarize in {language}:\n{transcript}")
    transcript_with_marker = "Intro line.\nTranscript:\nActual spoken words."
    prompt = strat.build_summary_prompt(
        transcript_with_marker,
        "Portuguese",
        is_video=False,
        meeting_context="Glossary: Kubernetes",
    )
    assert prompt.index("<<<MEETING_CONTEXT>>>") < prompt.index("Intro line.")
    assert "Intro line.\nTranscript:\nActual spoken words." in prompt


def test_inject_meeting_context_instructs_synthesized_rewrite() -> None:
    gpu_strat = PromptManager.get_strategy(is_gpu_model=True)
    ctx = "Background / Objective:\nSprint 12 pre-planning for checkout API."
    meeting_prompt = gpu_strat.build_summary_prompt("We discussed payment retries.", "Portuguese", is_video=False, meeting_context=ctx)
    video_prompt = gpu_strat.build_summary_prompt("This video explains retries.", "Portuguese", is_video=True, meeting_context=ctx)

    for prompt in (meeting_prompt, video_prompt):
        assert "<<<MEETING_CONTEXT>>>" in prompt
        assert "Do NOT copy or paste Background / Objective verbatim" in prompt
        assert "synthesize and rewrite Background / Objective together with what was actually discussed" in prompt
        assert "Resumo geral" in prompt

