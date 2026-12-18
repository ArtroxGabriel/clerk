# Package: `src/clerk/backends/`

The `backends` subpackage abstracts local LLM inference behind the `LLMBackend` protocol (`base.py`), provides the `get_backend()` factory (`factory.py`), and implements `OllamaBackend` (`ollama.py`) with persistent `httpx.Client` connections, automatic missing-model pulling, `/api/generate` & `/api/chat` support, and VRAM unloading.

---

## 🔄 `OllamaBackend.generate()` & 404 Auto-Pull Sequence

```mermaid
sequenceDiagram
    autonumber
    participant Caller as "summarize.py / interactive.py"
    participant Backend as "OllamaBackend"
    participant Ollama as "Local Ollama Server"

    Caller->>Backend: generate(prompt)
    Backend->>Ollama: POST /api/generate (stream=false, think=false, options)
    alt Model available (HTTP 200)
        Ollama-->>Backend: 200 OK {"response": "..."}
        Backend-->>Caller: clean_llm_output(response)
    else HTTP 404 or "not found"
        Ollama-->>Backend: 404 Not Found
        Backend->>Ollama: POST /api/pull {"name": model_name, "stream": false}
        Ollama-->>Backend: 200 OK (pulled)
        Backend->>Ollama: Retry POST /api/generate
        Ollama-->>Backend: 200 OK {"response": "..."}
        Backend-->>Caller: clean_llm_output(response)
    end
    Caller->>Backend: cleanup()
    Backend->>Ollama: POST /api/generate {"model": model_name, "keep_alive": 0}
```

---

## ⚙️ `DEFAULT_OLLAMA_OPTIONS` & Timeouts (`ollama.py`)

| Setting / Constant | Value | Purpose |
|---|---|---|
| `DEFAULT_LLM_MODEL` | `"LiquidAI/lfm2.5-1.2b-instruct"` | Default CPU-tier Ollama model name. |
| `DEFAULT_OLLAMA_BASE_URL` | `"http://127.0.0.1:11434"` | Fallback server URL when neither argument nor env var is set. |
| `DEFAULT_TIMEOUT_SECONDS` | `300.0` | Request timeout for `/api/generate` and `/api/chat`. |
| `PULL_TIMEOUT_SECONDS` | `600.0` | Extended timeout for `/api/pull` model downloads. |
| `UNLOAD_TIMEOUT_SECONDS` | `10.0` | Short timeout for `keep_alive: 0` unload requests in `cleanup()`. |
| `options["num_ctx"]` | `6144` | Context window size passed in Ollama `options`. |
| `options["temperature"]` | `0.1` | Low sampling temperature for factual determinism. |
| `options["top_p"]` | `0.9` | Nucleus sampling threshold. |
| `options["repeat_penalty"]` | `1.05` | Mild repetition penalty. |

### URL Resolution & Proxy Handling
- `resolve_ollama_base_url(base_url)` checks `base_url` $\rightarrow$ `OLLAMA_BASE_URL` $\rightarrow$ `OLLAMA_HOST` $\rightarrow$ `DEFAULT_OLLAMA_BASE_URL`, prepending `http://` if no scheme is present and stripping trailing slashes.
- `_get_client()` disables system HTTP proxy env inheritance (`trust_env=False`) for loopback hosts (`127.0.0.1`, `localhost`, `::1`) so local Ollama calls never get routed through corporate/system proxies.

---

## 📖 Public API Reference

| Symbol | Location | Parameters / Fields | Return Type | Description |
|---|---|---|---|---|
| `LLMBackend` | `base.py` | `generate(prompt)`, `chat(messages, tools=None)`, `cleanup()` | `Protocol` | Runtime-checkable protocol defining the LLM backend contract. |
| `ToolCall` | `base.py` | `name: str`, `arguments: dict[str, Any]` | `ToolCall` | Immutable dataclass representing a parsed tool call. |
| `ChatResponse` | `base.py` | `content: str`, `tool_calls: tuple[ToolCall, ...]` | `ChatResponse` | Structured chat response from `chat()`. |
| `ToolNotSupportedError` | `base.py` | `RuntimeError` subclass | Exception | Raised when Ollama returns HTTP 400 indicating the model does not support tools. |
| `resolve_ollama_base_url` | `ollama.py` | `base_url: str \| None = None` | `str` | Resolves Ollama URL from arg, `OLLAMA_BASE_URL`, `OLLAMA_HOST`, or default. |
| `OllamaBackend` | `ollama.py` | `model_name, base_url, timeout_seconds, pull_timeout_seconds, options` | `OllamaBackend` | Persistent `httpx.Client` backend supporting `generate()`, `chat()`, auto-pull, and `cleanup()`. |
| `get_backend` | `factory.py` | `backend_name="ollama", *, model_name, base_url=None, timeout_seconds=300.0, options=None` | `LLMBackend` | Factory returning a configured backend (`ValueError` for unsupported backend names). |
