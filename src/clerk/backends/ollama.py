from __future__ import annotations

import logging
import os
from typing import Any
from urllib.parse import urlparse

import httpx

from clerk.prompts import clean_llm_output

from .base import ChatResponse, ToolCall, ToolNotSupportedError

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL = "LiquidAI/lfm2.5-1.2b-instruct"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT_SECONDS = 300.0
UNLOAD_TIMEOUT_SECONDS = 10.0
PULL_TIMEOUT_SECONDS = 600.0

DEFAULT_OLLAMA_OPTIONS: dict[str, int | float] = {
    "num_ctx": 6144,
    "temperature": 0.1,
    "top_p": 0.9,
    "repeat_penalty": 1.05,
}


def resolve_ollama_base_url(base_url: str | None = None) -> str:
    """Resolves the Ollama server URL from explicit arg, OLLAMA_BASE_URL, OLLAMA_HOST, or default."""
    raw = (
        (base_url or "").strip()
        or os.environ.get("OLLAMA_BASE_URL", "").strip()
        or os.environ.get("OLLAMA_HOST", "").strip()
    )
    if not raw:
        return DEFAULT_OLLAMA_BASE_URL
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def _extract_ollama_error(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and isinstance(data.get("error"), str) and data["error"].strip():
            return data["error"].strip()
    except Exception:
        pass
    return resp.text.strip()


def _parse_tool_calls(raw_calls: list[dict[str, Any]] | None) -> tuple[ToolCall, ...]:
    if not raw_calls:
        return ()
    parsed: list[ToolCall] = []
    for item in raw_calls:
        fn = item.get("function") or {}
        name = str(fn.get("name", "")).strip()
        args = fn.get("arguments")
        if name and isinstance(args, dict):
            parsed.append(ToolCall(name=name, arguments=args))
    return tuple(parsed)


class OllamaBackend:
    """Inference backend communicating with a local Ollama daemon.

    Example:
        >>> backend = OllamaBackend("LiquidAI/lfm2.5-1.2b-instruct")
        >>> output = backend.generate("Hello world")
        >>> backend.cleanup()
    """

    def __init__(
        self,
        model_name: str = DEFAULT_LLM_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        pull_timeout_seconds: float = PULL_TIMEOUT_SECONDS,
        options: dict | None = None,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.pull_timeout_seconds = pull_timeout_seconds
        self.options = options if options is not None else DEFAULT_OLLAMA_OPTIONS.copy()
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            host = (urlparse(self.base_url).hostname or "").lower()
            is_loopback = host in {"127.0.0.1", "localhost", "::1"}
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                trust_env=not is_loopback,
            )
        return self._client

    def _attempt_auto_pull(self, client: httpx.Client) -> None:
        """Pulls missing model from Ollama library."""
        logger.info("Model '%s' not found locally. Pulling...", self.model_name)
        try:
            resp = client.post(
                "/api/pull",
                json={"name": self.model_name, "stream": False},
                timeout=self.pull_timeout_seconds,
            )
            if resp.status_code != 200:
                logger.error("Failed to pull model '%s': %s", self.model_name, resp.text)
                raise RuntimeError(
                    f"ollama request failed: Model '{self.model_name}' not found and auto-pull failed. "
                    f"Run 'ollama pull {self.model_name}'."
                )
            logger.info("Model '%s' successfully pulled.", self.model_name)
        except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError) as err:
            logger.error("Network error pulling model '%s': %s", self.model_name, err)
            raise RuntimeError(
                f"ollama request failed: Model '{self.model_name}' not found and cannot be pulled while offline."
            ) from err

    def _post_with_auto_pull(self, client: httpx.Client, endpoint: str, payload: dict[str, Any]) -> httpx.Response:
        """Posts JSON payload to an Ollama endpoint and retries after auto-pull on 404."""
        resp = client.post(endpoint, json=payload)
        if resp.status_code != 200 and ("not found" in resp.text.lower() or resp.status_code == 404):
            self._attempt_auto_pull(client)
            resp = client.post(endpoint, json=payload)
        return resp

    def _execute_generate_post(self, client: httpx.Client, payload: dict[str, Any]) -> str:
        """Posts generate request and handles 404 auto-pull fallback."""
        resp = self._post_with_auto_pull(client, "/api/generate", payload)
        if resp.status_code != 200:
            detail = _extract_ollama_error(resp)
            logger.error("Ollama request failed: %s %s", resp.status_code, detail)
            raise RuntimeError(f"ollama request failed: {resp.status_code} {detail}")

        data = resp.json()
        return clean_llm_output(data.get("response", "").strip())

    def generate(self, prompt: str) -> str:
        """Generates text from prompt using Ollama."""
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": self.options,
        }
        try:
            return self._execute_generate_post(self._get_client(), payload)
        except (httpx.ConnectError, httpx.ConnectTimeout) as err:
            logger.error("Could not connect to Ollama at %s: %s", self.base_url, err)
            raise RuntimeError(
                f"ollama request failed: Could not connect to local Ollama server at {self.base_url}. "
                "Ensure Ollama is running ('ollama serve')."
            ) from err

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatResponse:
        """Executes a multi-turn chat request against Ollama /api/chat."""
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": self.options,
        }
        if tools:
            payload["tools"] = tools

        try:
            resp = self._post_with_auto_pull(self._get_client(), "/api/chat", payload)
        except (httpx.ConnectError, httpx.ConnectTimeout) as err:
            logger.error("Could not connect to Ollama at %s: %s", self.base_url, err)
            raise RuntimeError(
                f"ollama request failed: Could not connect to local Ollama server at {self.base_url}. "
                "Ensure Ollama is running ('ollama serve')."
            ) from err

        if resp.status_code == 400 and "support tools" in resp.text.lower():
            raise ToolNotSupportedError(f"Model '{self.model_name}' does not support tools: {resp.text.strip()}")

        if resp.status_code != 200:
            detail = _extract_ollama_error(resp)
            logger.error("Ollama chat request failed: %s %s", resp.status_code, detail)
            raise RuntimeError(f"ollama request failed: {resp.status_code} {detail}")

        data = resp.json()
        msg = data.get("message") or {}
        content = clean_llm_output(str(msg.get("content", "")).strip())
        tool_calls = _parse_tool_calls(msg.get("tool_calls"))
        return ChatResponse(content=content, tool_calls=tool_calls)

    def cleanup(self) -> None:
        """Unloads model from Ollama memory via keep_alive: 0 and closes HTTP client."""
        payload = {"model": self.model_name, "keep_alive": 0}
        try:
            client = self._get_client()
            client.post("/api/generate", json=payload, timeout=UNLOAD_TIMEOUT_SECONDS)
            logger.info("Unloaded Ollama model '%s' from memory", self.model_name)
        except Exception as err:
            logger.warning("Failed to unload Ollama model '%s': %s", self.model_name, err)
        finally:
            if self._client is not None:
                self._client.close()
                self._client = None
