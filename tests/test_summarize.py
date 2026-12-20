from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from clerk.backends import ChatResponse
from clerk.summarize import (
    DEFAULT_MAX_WORDS_PER_CHUNK,
    parse_summary_sections,
    split_transcript_by_words,
    summarize_transcript,
)


def test_default_max_words_per_chunk_is_2000() -> None:
    assert DEFAULT_MAX_WORDS_PER_CHUNK == 2000


def test_parse_summary_sections_handles_markdown_bold_and_colons() -> None:
    # Arrange
    summary_text = """
## **Resumo geral:**
- O inimigo percebido é o Estado.
### 1. Principais tópicos
* Queda nas periferias.
## Momentos importantes:
- Vitória por 32 votos.
## Conclusões ou mensagens finais
* Perda de diálogo.
"""
    # Act
    sections = parse_summary_sections(summary_text, is_video=True)

    # Assert
    assert sections["Resumo geral"] == ["O inimigo percebido é o Estado."]
    assert sections["Principais tópicos"] == ["Queda nas periferias."]
    assert sections["Momentos importantes"] == ["Vitória por 32 votos."]
    assert sections["Conclusões ou mensagens finais"] == ["Perda de diálogo."]


def test_split_transcript_by_words() -> None:
    text = "word1 word2 word3\nword4 word5 word6"
    chunks = split_transcript_by_words(text, max_words=3)
    assert len(chunks) == 2
    assert chunks[0] == "word1 word2 word3"
    assert chunks[1] == "word4 word5 word6"


def test_parse_summary_sections() -> None:
    summary_text = """
## Contexto
- Alinhamento do projeto

## Pauta e discussões
- Ponto 1
* Ponto 2

## Decisões
1. Decisão A

## Encaminhamentos
- Nenhuma registrada.

## Pendências
- Pendência X
"""
    sections = parse_summary_sections(summary_text)
    assert sections["Contexto"] == ["Alinhamento do projeto"]
    assert sections["Pauta e discussões"] == ["Ponto 1", "Ponto 2"]
    assert sections["Decisões"] == ["Decisão A"]
    assert sections["Encaminhamentos"] == []
    assert sections["Pendências"] == ["Pendência X"]


def test_parse_summary_sections_filters_no_decision_and_no_pendencia_phrases() -> None:
    # Arrange
    summary_text = """
## Decisões
- Nenhuma decisão formal específica foi registrada no trecho transcrito.
- Não foram registradas decisões formais sobre a arquitetura.
- Decisão real aprovada.

## Pendências
- Nenhuma pendência registrada.
- Sem pendências formais específicas registradas.
- Pendência real aberta.
"""
    # Act
    sections = parse_summary_sections(summary_text)

    # Assert
    assert sections["Decisões"] == ["Decisão real aprovada."]
    assert sections["Pendências"] == ["Pendência real aberta."]


def test_summarize_empty_transcript() -> None:
    with pytest.raises(ValueError, match="transcript is empty"):
        summarize_transcript("   ")


def test_summarize_success() -> None:
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": "## Pontos principais\n- Reunião produtiva"}

    mock_client = MagicMock()
    mock_client.post.return_value = mock_response
    mock_client.__enter__.return_value = mock_client

    with patch("httpx.Client", return_value=mock_client):
        result = summarize_transcript("Some transcript content")
        assert result == "## Pontos principais\n* Reunião produtiva"
        assert mock_client.post.call_count == 2
        generate_call = mock_client.post.call_args_list[0]
        unload_call = mock_client.post.call_args_list[1]
        payload = generate_call[1]["json"]
        assert payload["model"] == "LiquidAI/lfm2.5-1.2b-instruct"
        assert "Some transcript content" in payload["prompt"]
        assert unload_call[1]["json"] == {
            "model": "LiquidAI/lfm2.5-1.2b-instruct",
            "keep_alive": 0,
        }


def test_summarize_video_prompt() -> None:
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": "## Resumo geral\n- Video summary point"}

    mock_client = MagicMock()
    mock_client.post.return_value = mock_response
    mock_client.__enter__.return_value = mock_client

    with patch("httpx.Client", return_value=mock_client):
        result = summarize_transcript("Video transcript content", is_video=True)
        assert result == "## Resumo geral\n* Video summary point"
        assert mock_client.post.call_count == 2
        payload = mock_client.post.call_args_list[0][1]["json"]
        assert "transcript of a video" in payload["prompt"]
        assert "## Resumo geral" in payload["prompt"]


def test_summarize_multi_chunk() -> None:
    # 6 words total, max_words_per_chunk=3 -> 2 chunks
    long_transcript = "one two three\nfour five six"

    # Mock Ollama responses: 2 chunk summaries + 1 consolidation response + 1 review response + 1 unload response
    chunk_1_resp = MagicMock()
    chunk_1_resp.status_code = 200
    chunk_1_resp.json.return_value = {"response": "## Contexto\n- Point 1"}

    chunk_2_resp = MagicMock()
    chunk_2_resp.status_code = 200
    chunk_2_resp.json.return_value = {"response": "## Contexto\n- Point 2"}

    cons_resp = MagicMock()
    cons_resp.status_code = 200
    cons_resp.json.return_value = {"response": "- Consolidated Point"}

    review_resp = MagicMock()
    review_resp.status_code = 200
    review_resp.json.return_value = {"response": "NONE"}

    unload_resp = MagicMock()
    unload_resp.status_code = 200

    mock_client = MagicMock()
    mock_client.post.side_effect = [chunk_1_resp, chunk_2_resp, cons_resp, review_resp, unload_resp]
    mock_client.__enter__.return_value = mock_client

    with patch("httpx.Client", return_value=mock_client):
        result = summarize_transcript(long_transcript, max_words_per_chunk=3)
        assert "## Contexto" in result
        assert "## Pauta e discussões" in result
        assert "## Encaminhamentos" in result
        assert "* Consolidated Point" in result
        assert mock_client.post.call_count == 5


def test_summarize_multi_chunk_review_applies_entity_replacements() -> None:
    # Arrange: review pass returns `variant -> canonical_name` rules applied across sections
    long_transcript = "one two three\nfour five six"

    class SequenceFakeBackend:
        def __init__(self, responses: list[str]) -> None:
            self.responses = list(responses)
            self.prompts: list[str] = []

        def generate(self, prompt: str) -> str:
            self.prompts.append(prompt)
            return self.responses.pop(0)

        def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
            return ChatResponse(content=self.generate(str(messages)))

        def cleanup(self) -> None:
            pass

    backend = SequenceFakeBackend(
        [
            "## Contexto\n- João Silv falou",
            "## Contexto\n- João Silva confirmou",
            "- João Silv e João Silva alinharam com Professora Imônica",
            "- `João Silv -> João Silva`\n- Professora Imônica -> Professora Mônica",
        ]
    )

    # Act
    result = summarize_transcript(long_transcript, max_words_per_chunk=3, backend=backend)

    # Assert
    assert "## Contexto\n* João Silva e João Silva alinharam com Professora Mônica" in result
    assert "João Silv " not in result
    assert "Professora Imônica" not in result
    assert "## Pauta e discussões" in result
    assert len(backend.prompts) == 4
    assert "<<<DRAFT>>>" in backend.prompts[-1]



def test_summarize_http_error() -> None:
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.text = "Internal Server Error"

    mock_client = MagicMock()
    mock_client.post.return_value = mock_response
    mock_client.__enter__.return_value = mock_client

    with patch("httpx.Client", return_value=mock_client), pytest.raises(RuntimeError, match="ollama request failed"):
        summarize_transcript("Some transcript content")


def test_summarize_empty_response_from_ollama() -> None:
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": ""}

    mock_client = MagicMock()
    mock_client.post.return_value = mock_response
    mock_client.__enter__.return_value = mock_client

    with patch("httpx.Client", return_value=mock_client), pytest.raises(RuntimeError, match="empty summary"):
        summarize_transcript("Some transcript content")


def test_split_transcript_giant_line() -> None:
    giant_line = "word " * 10
    chunks = split_transcript_by_words(giant_line.strip(), max_words=3)
    assert len(chunks) == 4
    assert chunks[0] == "word word word"


def test_summarize_auto_model_pull() -> None:
    # 404 response triggers pull endpoint, then succeeds on retry
    not_found_resp = MagicMock()
    not_found_resp.status_code = 404
    not_found_resp.text = "model not found"

    pull_resp = MagicMock()
    pull_resp.status_code = 200

    success_resp = MagicMock()
    success_resp.status_code = 200
    success_resp.json.return_value = {"response": "## Pontos principais\n- Pulled model summary"}

    mock_client = MagicMock()
    mock_client.post.side_effect = [not_found_resp, pull_resp, success_resp, MagicMock(status_code=200)]
    mock_client.__enter__.return_value = mock_client

    with patch("httpx.Client", return_value=mock_client):
        res = summarize_transcript("transcript for pulled model")
        assert res == "## Pontos principais\n* Pulled model summary"
        assert mock_client.post.call_count == 4


def test_unload_ollama_model_handles_exception() -> None:
    from clerk.summarize import unload_ollama_model

    mock_client = MagicMock()
    mock_client.post.side_effect = Exception("Connection error")
    mock_client.__enter__.return_value = mock_client

    with patch("httpx.Client", return_value=mock_client):
        # Should not raise exception when unloading fails
        unload_ollama_model("test_model", "http://localhost:11434")


def test_summarize_connection_error() -> None:
    import httpx

    mock_client = MagicMock()
    mock_client.post.side_effect = httpx.ConnectError("Connection refused")
    mock_client.__enter__.return_value = mock_client

    with patch("httpx.Client", return_value=mock_client), pytest.raises(RuntimeError, match="Ensure Ollama is running"):
        summarize_transcript("This is a valid meeting transcript with content")


def test_summarize_auto_pull_offline_failure() -> None:
    import httpx

    not_found_resp = MagicMock()
    not_found_resp.status_code = 404
    not_found_resp.text = "model not found"

    mock_client = MagicMock()
    mock_client.post.side_effect = [not_found_resp, httpx.ConnectError("Network unreachable")]
    mock_client.__enter__.return_value = mock_client

    with patch("httpx.Client", return_value=mock_client), pytest.raises(RuntimeError, match="cannot be pulled while offline"):
        summarize_transcript("This is a valid meeting transcript with content")


class FakeLLMBackend:
    """Named fake LLMBackend for isolated summarizer tests."""

    def __init__(self, response_text: str = "## Pontos principais\n- Fake point") -> None:
        self.response_text = response_text
        self.generated_prompts: list[str] = []
        self.cleaned_up: bool = False

    def generate(self, prompt: str) -> str:
        self.generated_prompts.append(prompt)
        return self.response_text

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        return ChatResponse(content=self.response_text)

    def cleanup(self) -> None:
        self.cleaned_up = True


def test_summarize_uses_injected_backend() -> None:
    # Arrange
    fake_backend = FakeLLMBackend("## Pontos principais\n- Injected summary point")

    # Act
    result = summarize_transcript("This is a valid meeting transcript with content", backend=fake_backend)

    # Assert
    assert result == "## Pontos principais\n* Injected summary point"
    assert len(fake_backend.generated_prompts) == 1
    assert fake_backend.cleaned_up is True


def test_summarize_cleans_up_backend_on_error() -> None:
    # Arrange
    class FailingBackend:
        def __init__(self) -> None:
            self.cleaned_up = False

        def generate(self, prompt: str) -> str:
            raise RuntimeError("Inference failed")

        def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
            raise RuntimeError("Inference failed")

        def cleanup(self) -> None:
            self.cleaned_up = True

    failing_backend = FailingBackend()

    # Act & Assert
    with pytest.raises(RuntimeError, match="Inference failed"):
        summarize_transcript("This is a valid meeting transcript with content", backend=failing_backend)

    assert failing_backend.cleaned_up is True




def test_summarize_multi_chunk_reports_progress_updates() -> None:
    long_transcript = "Esta é uma frase longa. " * 20
    updates: list[str] = []
    fake_backend = FakeLLMBackend("## Contexto\n- Ponto")

    summarize_transcript(
        long_transcript,
        max_words_per_chunk=15,
        backend=fake_backend,
        progress_callback=updates.append,
    )

    assert any("chunk 1/" in u.lower() for u in updates)
    assert any("Contexto" in u for u in updates)


def test_summarize_multi_chunk_passes_meeting_context_to_stage3_review() -> None:
    long_transcript = "Professor João Silva apresentou o Kubernetes na reunião. " * 12
    fake_backend = FakeLLMBackend("## Contexto\n- João Silva apresentou Kubernetes.")

    summarize_transcript(
        long_transcript,
        max_words_per_chunk=25,
        backend=fake_backend,
        meeting_context="Participants: João Silva\nSpelling Dictionary: Kubernetes",
    )

    # Last prompt is Stage 3 entity review; it must include <<<MEETING_CONTEXT>>> before Extracted names:
    review_prompt = fake_backend.generated_prompts[-1]
    assert "<<<MEETING_CONTEXT>>>" in review_prompt
    assert "João Silva" in review_prompt
    assert review_prompt.index("<<<MEETING_CONTEXT>>>") < review_prompt.index("Extracted names:")


def test_review_ignores_parenthetical_meta_commentary_and_non_phonetic_rewrites() -> None:
    """Regression: non-Gemma models emit `(NONE)`/`(no correction needed)` or translations in Stage 3."""
    long_transcript = "one two three\nfour five six"

    class SequenceFakeBackend:
        def __init__(self, responses: list[str]) -> None:
            self.responses = list(responses)

        def generate(self, prompt: str) -> str:
            return self.responses.pop(0)

        def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
            return ChatResponse(content=self.generate(str(messages)))

        def cleanup(self) -> None:
            pass

    backend = SequenceFakeBackend(
        [
            "## Contexto\n- Para dados com ACID e trade-offs em B-tree no Elasticsearch com Kleppman.",
            "## Contexto\n- Kafka e Ana usam Cloud Code.",
            "- Para dados com ACID e trade-offs em B-tree no Elasticsearch com Kleppman, Kafka, Ana e Cloud Code.",
            "\n".join(
                [
                    "Para -> Para (NONE)",
                    "Dados -> Dados (no correction needed)",
                    "Kafka -> Kafka (already present, no correction needed)",
                    "Ana -> Ana (highest frequency)",
                    "Elasticsearch -> Elasticsearch (no variant found)",
                    "ACID -> Atomicity",
                    "trade-offs -> Troca-offs",
                    "B-tree -> B-Árvore",
                    "Kleppman -> Kleppmann",
                    "Cloud Code -> Claude Code",
                ]
            ),
        ]
    )

    result = summarize_transcript(long_transcript, max_words_per_chunk=3, backend=backend)

    # Garbage meta-commentary and non-phonetic translations must be rejected
    assert "(NONE)" not in result
    assert "(no correction needed)" not in result
    assert "(already present" not in result
    assert "(highest frequency)" not in result
    assert "(no variant found)" not in result
    assert "Atomicity" not in result
    assert "Troca-offs" not in result
    assert "B-Árvore" not in result
    assert "ACID" in result
    assert "trade-offs" in result
    assert "B-tree" in result
    # Valid phonetic spelling corrections must still be applied
    assert "Kleppmann" in result
    assert "Claude Code" in result


def test_extract_candidate_entities_skips_sentence_starters() -> None:
    """Sentence-initial common words after punctuation should not flood REVIEW_PROMPT."""
    from clerk.summarize import _extract_candidate_entities

    text = (
        "When users click a button, Postgres responds. "
        "However, DynamoDB also scales. "
        "Para sistemas reais, Martin Kleppmann recomenda Redis."
    )
    candidates = _extract_candidate_entities(text)

    assert "Postgres" in candidates
    assert "DynamoDB" in candidates
    assert "Martin Kleppmann" in candidates
    assert "Redis" in candidates
    assert "When" not in candidates
    assert "However" not in candidates
    assert "Para" not in candidates


def test_review_avoids_prefix_doubling_and_markdown_leak() -> None:
    """Regression: Stage-3 mappings must not double an existing title/first-name prefix or leak `**`."""
    long_transcript = "one two three\nfour five six"

    class SequenceFakeBackend:
        def __init__(self, responses: list[str]) -> None:
            self.responses = list(responses)

        def generate(self, prompt: str) -> str:
            return self.responses.pop(0)

        def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
            return ChatResponse(content=self.generate(str(messages)))

        def cleanup(self) -> None:
            pass

    backend = SequenceFakeBackend(
        [
            "## Contexto\n- **Martin Kleppman** escreveu o livro.",
            "## Contexto\n- Dr. João Silv e João Silv participaram.",
            "- **Martin Kleppman** citou Dr. João Silv e João Silv na apresentação.",
            "\n".join(
                [
                    "Martin Kleppman -> **Martin Kleppmann**",
                    "João Silv -> Dr. João Silva",
                ]
            ),
        ]
    )

    result = summarize_transcript(long_transcript, max_words_per_chunk=3, backend=backend)

    assert "Dr. Dr." not in result
    assert "****" not in result
    assert "**Martin Kleppmann**" in result
    assert "Dr. João Silva" in result


def test_is_valid_entity_replacement_rejects_distinct_people_in_multi_word_names() -> None:
    from clerk.summarize import _is_valid_entity_replacement

    assert _is_valid_entity_replacement("Professor João Miguel", "Professor João Regis") is False
    assert _is_valid_entity_replacement("Professor João Silv", "Professor João Silva") is True
