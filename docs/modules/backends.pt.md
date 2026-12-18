# Pacote: `src/clerk/backends/`

O subpacote `backends` abstrai a inferência local de LLMs por trás do protocolo `LLMBackend` (`base.py`), fornece a fábrica `get_backend()` (`factory.py`) e implementa `OllamaBackend` (`ollama.py`) com conexões `httpx.Client` persistentes, download automático de modelos ausentes, suporte a `/api/generate` e `/api/chat` e descarregamento de VRAM.

---

## 🔄 Sequência de `OllamaBackend.generate()` e Auto-Pull em 404

```mermaid
sequenceDiagram
    autonumber
    participant Caller as "summarize.py / interactive.py"
    participant Backend as "OllamaBackend"
    participant Ollama as "Servidor Ollama local"

    Caller->>Backend: generate(prompt)
    Backend->>Ollama: POST /api/generate (stream=false, think=false, options)
    alt Modelo disponível (HTTP 200)
        Ollama-->>Backend: 200 OK {"response": "..."}
        Backend-->>Caller: clean_llm_output(response)
    else HTTP 404 ou "not found"
        Ollama-->>Backend: 404 Not Found
        Backend->>Ollama: POST /api/pull {"name": model_name, "stream": false}
        Ollama-->>Backend: 200 OK (baixado)
        Backend->>Ollama: Repetir POST /api/generate
        Ollama-->>Backend: 200 OK {"response": "..."}
        Backend-->>Caller: clean_llm_output(response)
    end
    Caller->>Backend: cleanup()
    Backend->>Ollama: POST /api/generate {"model": model_name, "keep_alive": 0}
```

---

## ⚙️ `DEFAULT_OLLAMA_OPTIONS` e Timeouts (`ollama.py`)

| Configuração / Constante | Valor | Finalidade |
|---|---|---|
| `DEFAULT_LLM_MODEL` | `"LiquidAI/lfm2.5-1.2b-instruct"` | Nome padrão do modelo Ollama para nível CPU. |
| `DEFAULT_OLLAMA_BASE_URL` | `"http://127.0.0.1:11434"` | URL de fallback do servidor quando nem argumento nem variável de ambiente está definida. |
| `DEFAULT_TIMEOUT_SECONDS` | `300.0` | Timeout de requisição para `/api/generate` e `/api/chat`. |
| `PULL_TIMEOUT_SECONDS` | `600.0` | Timeout estendido para downloads de modelos via `/api/pull`. |
| `UNLOAD_TIMEOUT_SECONDS` | `10.0` | Timeout curto para requisições de descarregamento `keep_alive: 0` em `cleanup()`. |
| `options["num_ctx"]` | `6144` | Tamanho da janela de contexto passada em `options` do Ollama. |
| `options["temperature"]` | `0.1` | Temperatura de amostragem baixa para determinismo factual. |
| `options["top_p"]` | `0.9` | Limiar de amostragem nucleus. |
| `options["repeat_penalty"]` | `1.05` | Penalidade leve de repetição. |

### Resolução de URL e Tratamento de Proxy
- `resolve_ollama_base_url(base_url)` verifica `base_url` $\rightarrow$ `OLLAMA_BASE_URL` $\rightarrow$ `OLLAMA_HOST` $\rightarrow$ `DEFAULT_OLLAMA_BASE_URL`, adicionando `http://` caso nenhum esquema esteja presente e removendo barras finais.
- `_get_client()` desativa a herança de variáveis de ambiente de proxy HTTP do sistema (`trust_env=False`) para hosts de loopback (`127.0.0.1`, `localhost`, `::1`) para que chamadas locais ao Ollama nunca sejam roteadas por proxies corporativos ou do sistema.

---

## 📖 Referência da API Pública

| Símbolo | Localização | Parâmetros / Campos | Tipo de Retorno | Descrição |
|---|---|---|---|---|
| `LLMBackend` | `base.py` | `generate(prompt)`, `chat(messages, tools=None)`, `cleanup()` | `Protocol` | Protocolo verificável em tempo de execução que define o contrato do backend de LLM. |
| `ToolCall` | `base.py` | `name: str`, `arguments: dict[str, Any]` | `ToolCall` | Dataclass imutável que representa uma chamada de ferramenta analisada. |
| `ChatResponse` | `base.py` | `content: str`, `tool_calls: tuple[ToolCall, ...]` | `ChatResponse` | Resposta estruturada de chat vinda de `chat()`. |
| `ToolNotSupportedError` | `base.py` | Subclasse de `RuntimeError` | Exceção | Lançada quando o Ollama retorna HTTP 400 indicando que o modelo não suporta ferramentas. |
| `resolve_ollama_base_url` | `ollama.py` | `base_url: str \| None = None` | `str` | Resolve a URL do Ollama a partir do argumento, `OLLAMA_BASE_URL`, `OLLAMA_HOST` ou padrão. |
| `OllamaBackend` | `ollama.py` | `model_name, base_url, timeout_seconds, pull_timeout_seconds, options` | `OllamaBackend` | Backend com `httpx.Client` persistente com suporte a `generate()`, `chat()`, auto-pull e `cleanup()`. |
| `get_backend` | `factory.py` | `backend_name="ollama", *, model_name, base_url=None, timeout_seconds=300.0, options=None` | `LLMBackend` | Fábrica que retorna um backend configurado (`ValueError` para nomes de backend não suportados). |
