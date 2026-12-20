# Módulo: `src/clerk/healthcheck.py`

O módulo `healthcheck` implementa a **Etapa 0 · Preflight Healthcheck**, validando apenas os binários externos, permissões de sistema de arquivos, hardware CUDA, disponibilidade do servidor/modelo Ollama e ferramentas de busca SRT exigidos pela configuração CLI resolvida do usuário antes de iniciar o trabalho pesado do pipeline.

---

## 🎯 Fluxo de Preflight Sensível às Opções

```mermaid
flowchart TD
    A["run_healthcheck(cfg)"] --> B{"cfg.is_url?"}
    B -- Sim --> C["Verificar yt-dlp no PATH"]
    B -- Não --> D{"needs_audio_pipeline?"}
    C --> D
    D -- "não summarize_only e não interactive_only" --> E["Verificar ffmpeg no PATH"]
    D -- Não --> F{"não cfg.interactive_only?"}
    E --> F
    F -- Sim --> G["Verificar output_dir gravável"]
    F -- Não --> H{"needs_audio_pipeline e CUDA?"}
    G --> H
    H -- Sim --> I["Verificar GPU CUDA via is_gpu_available()"]
    H -- Não --> J{"needs_llm?"}
    I --> J
    J -- "não transcribe_only" --> K["GET Ollama /api/tags e verificar modelo"]
    J -- Não --> L{"interactive ou interactive_only?"}
    K --> L
    L -- Sim --> M["Verificar motor de busca SRT (rg / grep / Python)"]
    L -- Não --> N["Retornar HealthCheckReport"]
    M --> N
```

> A Etapa 0 pode ser ignorada com `--skip-healthcheck`. Quando saudável e sem avisos (fora do modo `--verbose`), `ui.render_healthcheck_report()` imprime uma única linha compacta de conclusão; em caso de falha, aviso ou `--verbose`, renderiza uma tabela completa de status em Rich.

---

## 📋 Matriz de Verificações Preflight Sensíveis às Opções

| Verificação | Função Auxiliar | Condição para Executar | Comportamento de Sucesso / Aviso / Falha |
|---|---|---|---|
| **yt-dlp** | `_check_binary("yt-dlp", ...)` | `cfg.is_url` é `True` | **Pass** se encontrado no `PATH`; **Fail** (`ok=False`) caso contrário. |
| **FFmpeg** | `_check_binary("ffmpeg", ...)` | `not cfg.summarize_only and not cfg.interactive_only` | **Pass** se encontrado no `PATH`; **Fail** (`ok=False`) caso contrário. |
| **Diretório de Saída** | `_check_output_dir_writable(cfg.output_dir)` | `not cfg.interactive_only` | Cria o diretório se necessário e grava um arquivo temporário (`.clerk_health_*`). **Fail** se o caminho for um arquivo ou ocorrer `OSError`. |
| **GPU Whisper (CUDA)** | `_check_cuda_device(whisper_model, compute_type)` | `needs_audio_pipeline` e `cfg.whisper_device.lower() in ("cuda", "gpu")` | Chama `is_gpu_available()`. **Fail** se nenhum dispositivo CUDA estiver disponível. |
| **Servidor Ollama** | `_check_ollama(cfg.llm_model, base_url=...)` | `not cfg.transcribe_only` | Consulta `GET {base_url}/api/tags` (timeout `10.0s`, conexão `5.0s`, `trust_env=not is_loopback`). **Pass** se acessível e o modelo corresponder (exato ou `<model>:latest`); **Pass with Warning** (`ok=True, warning=True`) se acessível mas o modelo ainda não foi baixado (baixado automaticamente sob demanda); **Fail** em timeout, erro de conexão ou status HTTP diferente de 200. |
| **Motor de Busca SRT** | `_check_srt_search_engine()` | `cfg.interactive or cfg.interactive_only` | Sempre **Pass**: informa `rg`, `grep` ou `Python fallback` quando nenhum dos dois binários está no `PATH`. |

---

## 🛠️ Modelos de Dados e Constantes

### Constantes
```python
HEALTHCHECK_TIMEOUT_SECONDS = 10.0
HEALTHCHECK_CONNECT_TIMEOUT_SECONDS = 5.0
```

### `HealthCheckItem`
Dataclass congelada que representa o resultado de uma única verificação:
- `name: str`
- `ok: bool`
- `detail: str`
- `warning: bool = False`

### `HealthCheckReport`
Dataclass congelada que agrega `items: tuple[HealthCheckItem, ...]`:
- Propriedade `ok`: retorna `True` se `all(item.ok for item in self.items)`.
- Propriedade `has_warnings`: retorna `True` se `any(item.warning for item in self.items)`.

---

## 📖 Referência da API Pública

| Símbolo | Assinatura / Campos | Tipo de Retorno | Descrição |
|---|---|---|---|
| `HealthCheckItem` | `(name, ok, detail, warning=False)` | `HealthCheckItem` | Resultado imutável de uma única verificação prévia. |
| `HealthCheckReport` | `(items: tuple[HealthCheckItem, ...])` | `HealthCheckReport` | Relatório agregado da Etapa 0 com propriedades `.ok` e `.has_warnings`. |
| `run_healthcheck` | `(cfg: ResolvedConfig, *, ollama_base_url: str \| None = None)` | `HealthCheckReport` | Executa as verificações prévias da Etapa 0 sensíveis às opções e retorna o relatório agregado. |
