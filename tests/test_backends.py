from __future__ import annotations

import httpx
import pytest

from clerk.backends import (
    ChatResponse,
    LLMBackend,
    OllamaBackend,
    ToolCall,
    ToolNotSupportedError,
    get_backend,
)


class FakeHttpResponse:
    """Fake HTTP response simulating httpx.Response."""

    def __init__(self, status_code: int = 200, json_data: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._json_data = json_data or {}
        self.text = text or ("" if json_data is None else str(json_data))

    def json(self) -> dict:
        return self._json_data


class FakeHttpClient:
    """Fake HTTP client simulating httpx.Client for testing OllamaBackend."""

    def __init__(self, responses: list[FakeHttpResponse | Exception]) -> None:
        self._responses = list(responses)
        self.posted_payloads: list[dict] = []
        self.posted_urls: list[str] = []
        self.closed: bool = False

    def __enter__(self) -> FakeHttpClient:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True

    def post(self, url: str, json: dict | None = None, timeout: float | None = None) -> FakeHttpResponse:
        self.posted_urls.append(url)
        self.posted_payloads.append(json or {})
        if not self._responses:
            return FakeHttpResponse(status_code=200)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def test_ollama_backend_satisfies_protocol() -> None:
    # Arrange & Act
    backend = OllamaBackend(model_name="test-model", base_url="http://127.0.0.1:11434")

    # Assert
    assert isinstance(backend, LLMBackend)


def test_ollama_backend_generates_response_successfully(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    fake_client = FakeHttpClient([FakeHttpResponse(200, {"response": "Structured summary."})])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="test-model", base_url="http://127.0.0.1:11434")

    # Act
    output = backend.generate("Meeting transcript")

    # Assert
    assert output == "Structured summary."
    assert fake_client.posted_urls == ["/api/generate"]
    assert fake_client.posted_payloads[0]["model"] == "test-model"
    assert fake_client.posted_payloads[0]["prompt"] == "Meeting transcript"
    assert fake_client.posted_payloads[0]["think"] is False
    assert fake_client.posted_payloads[0]["options"] == {
        "num_ctx": 6144,
        "temperature": 0.1,
        "top_p": 0.9,
        "repeat_penalty": 1.05,
    }


def test_ollama_backend_custom_options(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    fake_client = FakeHttpClient([FakeHttpResponse(200, {"response": "Custom summary."})])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    custom_opts = {"num_ctx": 8192, "temperature": 0.0}
    backend = OllamaBackend(model_name="test-model", options=custom_opts)

    # Act
    backend.generate("Transcript")

    # Assert
    assert fake_client.posted_payloads[0]["options"] == custom_opts


def test_ollama_backend_auto_pulls_missing_model_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    fake_client = FakeHttpClient([
        FakeHttpResponse(404, text="model 'test-model' not found"),
        FakeHttpResponse(200, {"status": "success"}),
        FakeHttpResponse(200, {"response": "Retried summary."}),
    ])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="test-model", base_url="http://127.0.0.1:11434")

    # Act
    output = backend.generate("Meeting transcript")

    # Assert
    assert output == "Retried summary."
    assert fake_client.posted_urls == ["/api/generate", "/api/pull", "/api/generate"]
    assert fake_client.posted_payloads[1]["name"] == "test-model"


def test_ollama_backend_raises_clear_error_when_server_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    connect_error = httpx.ConnectError("Connection refused")
    fake_client = FakeHttpClient([connect_error])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="test-model", base_url="http://127.0.0.1:11434")

    # Act & Assert
    with pytest.raises(RuntimeError, match=r"Could not connect to local Ollama server at http://127\.0\.0\.1:11434"):
        backend.generate("Meeting transcript")


def test_ollama_backend_raises_clear_error_when_status_not_200(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    fake_client = FakeHttpClient([FakeHttpResponse(500, text="Internal server error")])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="test-model", base_url="http://127.0.0.1:11434")

    # Act & Assert
    with pytest.raises(RuntimeError, match="ollama request failed: 500 Internal server error"):
        backend.generate("Meeting transcript")


def test_ollama_backend_extracts_json_error_on_400(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    fake_client = FakeHttpClient([
        FakeHttpResponse(
            400,
            json_data={"error": "the prompt is longer than the context length"},
            text='{"error":"the prompt is longer than the context length"}',
        )
    ])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="test-model", base_url="http://127.0.0.1:11434")

    # Act & Assert
    with pytest.raises(
        RuntimeError,
        match=r"ollama request failed: 400 the prompt is longer than the context length$",
    ):
        backend.generate("Very long prompt")


def test_ollama_backend_cleanup_unloads_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    fake_client = FakeHttpClient([FakeHttpResponse(200, {})])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="test-model", base_url="http://127.0.0.1:11434")

    # Act
    backend.cleanup()

    # Assert
    assert fake_client.posted_urls == ["/api/generate"]
    assert fake_client.posted_payloads[0] == {"model": "test-model", "keep_alive": 0}


def test_get_backend_factory_returns_ollama_backend() -> None:
    # Arrange & Act
    backend = get_backend("ollama", model_name="custom-model")

    # Assert
    assert isinstance(backend, OllamaBackend)
    assert backend.model_name == "custom-model"


def test_get_backend_factory_raises_error_for_unsupported_backend() -> None:
    # Arrange & Act & Assert
    with pytest.raises(ValueError, match="Unsupported backend: 'unsupported'"):
        get_backend("unsupported")


def test_ollama_backend_reuses_http_client_across_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    created_clients: list[FakeHttpClient] = []

    def make_client(*args: object, **kwargs: object) -> FakeHttpClient:
        client = FakeHttpClient([
            FakeHttpResponse(200, {"response": "First chunk"}),
            FakeHttpResponse(200, {"response": "Second chunk"}),
            FakeHttpResponse(200, {}),
        ])
        created_clients.append(client)
        return client

    monkeypatch.setattr("httpx.Client", make_client)
    backend = OllamaBackend(model_name="test-model", base_url="http://127.0.0.1:11434")

    # Act
    out1 = backend.generate("Chunk 1")
    out2 = backend.generate("Chunk 2")
    backend.cleanup()

    # Assert
    assert out1 == "First chunk"
    assert out2 == "Second chunk"
    assert len(created_clients) == 1
    assert created_clients[0].closed is True


def test_ollama_backend_chat_returns_sanitized_content(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = FakeHttpClient([
        FakeHttpResponse(200, {"message": {"role": "assistant", "content": "<<<TAG>>> Resposta limpa."}})
    ])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="test-model", base_url="http://127.0.0.1:11434")

    resp = backend.chat([{"role": "user", "content": "Olá"}])

    assert resp == ChatResponse(content="Resposta limpa.", tool_calls=())
    assert fake_client.posted_urls == ["/api/chat"]
    assert fake_client.posted_payloads[0]["model"] == "test-model"
    assert fake_client.posted_payloads[0]["messages"] == [{"role": "user", "content": "Olá"}]


def test_ollama_backend_chat_parses_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = FakeHttpClient([
        FakeHttpResponse(
            200,
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "search_srt", "arguments": {"query": "Gabriel banco"}}}
                    ],
                }
            },
        )
    ])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="gemma4:e2b")
    tools = [{"type": "function", "function": {"name": "search_srt"}}]

    resp = backend.chat([{"role": "user", "content": "Quem falou do banco?"}], tools=tools)

    assert resp.content == ""
    assert resp.tool_calls == (ToolCall(name="search_srt", arguments={"query": "Gabriel banco"}),)
    assert fake_client.posted_payloads[0]["tools"] == tools


def test_ollama_backend_chat_auto_pulls_missing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = FakeHttpClient([
        FakeHttpResponse(404, text="model 'gemma4:e2b' not found"),
        FakeHttpResponse(200, {"status": "success"}),
        FakeHttpResponse(200, {"message": {"role": "assistant", "content": "Pulled chat reply"}}),
    ])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="gemma4:e2b")

    resp = backend.chat([{"role": "user", "content": "Oi"}])

    assert resp.content == "Pulled chat reply"
    assert fake_client.posted_urls == ["/api/chat", "/api/pull", "/api/chat"]


def test_ollama_backend_chat_raises_tool_not_supported_error_on_400(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = FakeHttpClient([
        FakeHttpResponse(400, text="registry.ollama.ai/library/model does not support tools")
    ])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="test-model")

    with pytest.raises(ToolNotSupportedError, match="does not support tools"):
        backend.chat(
            [{"role": "user", "content": "Oi"}],
            tools=[{"type": "function", "function": {"name": "search_srt"}}],
        )


def test_ollama_backend_chat_raises_clear_error_when_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_client = FakeHttpClient([httpx.ConnectError("Connection refused")])
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: fake_client)
    backend = OllamaBackend(model_name="test-model")

    with pytest.raises(RuntimeError, match="Could not connect to local Ollama server"):
        backend.chat([{"role": "user", "content": "Oi"}])
