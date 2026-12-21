# Módulos: `src/clerk/cli.py` e `src/clerk/config.py`

Os módulos `cli` e `config` fornecem o ponto de entrada de linha de comando em **Typer** e a camada de resolução de configurações. Eles gerenciam presets de hardware/velocidade, detecção de GPU via `ENABLE_GPU` / CTranslate2, validação antecipada de opções, detecção automática de alvos `.srt`/`.md`, Etapa 0 Preflight Healthcheck, solicitação opcional de contexto pré-execução, recuperação de erros do pipeline e `--consolidate` / limpeza temporária do YouTube.

---

## 🔄 Ciclo de Vida de Execução da CLI

```mermaid
flowchart TD
    A["Ponto de entrada main() do Typer"] --> B["configure_logging(verbose) e resolve_cli_config()"]
    B --> C["render_startup_banner() (+ render_config_panel se --verbose)"]
    C --> D{"--skip-healthcheck?"}
    D -- Não --> HC["Etapa 0: run_healthcheck(cfg) -> saída 1 em falha"]
    D -- Sim --> M{"cfg.interactive_only (alvo .md)?"}
    HC --> M
    M -- Sim --> TUI1["resolve_companion_srt() -> run_interactive_session()"]
    M -- Não --> CTX{"cfg.interactive e sem contexto via CLI?"}
    CTX -- Sim --> PR["_prompt_preflight_context()"]
    CTX -- Não --> PREP["_prepare_input_target(cfg)"]
    PR --> PREP
    PREP --> RUN["_run_pipeline_with_recovery() (loop de tentativa via Questionary)"]
    RUN --> STAT["print_pipeline_status()"]
    STAT --> POST{"cfg.interactive?"}
    POST -- Sim --> TUI2["run_interactive_session()"]
    POST -- Não --> PREV["render_markdown_preview()"]
    TUI1 --> CON{"--consolidate?"}
    TUI2 --> CON
    PREV --> CON
    CON -- Sim --> CLEAN["consolidate_outputs()"]
    CON -- Não --> FIN["finally: remover arquivo temporário de áudio do YouTube"]
    CLEAN --> FIN
```

---

## 🎯 Configurações de Preset (`src/clerk/config.py`)

`config.py` define cinco presets de hardware e velocidade (`-p` / `--preset`), com `"cuda"` atuando como alias para `"gpu"`:

| Preset | Modelo Whisper | Dispositivo | Tipo de Computação | Tamanho de Lote | Modelo LLM |
|---|---|---|---|---|---|
| `cpu` (Padrão) | `large-v3-turbo` | `cpu` | `int8` | `2` | `LiquidAI/lfm2.5-1.2b-instruct` |
| `fast` | `small` | `cpu` | `int8` | `2` | `LiquidAI/lfm2.5-1.2b-instruct` |
| `gpu` | `large-v3-turbo` | `cuda` | `float16` | `4` | `gemma4:e2b` |
| `cuda` | `large-v3-turbo` | `cuda` | `float16` | `4` | `gemma4:e2b` |
| `accurate` | `large-v3` | `cuda` | `float16` | `4` | `gemma4:e2b` |

---

## 🛠️ Principais Recursos de Implementação

### Detecção de GPU (`is_gpu_available()`)
1. Lê a variável de ambiente `ENABLE_GPU`:
   - `"false"`, `"0"`, `"no"`, `"off"`, `"disable"`, `"disabled"` $\rightarrow$ retorna `False` imediatamente.
   - `"true"`, `"1"`, `"yes"`, `"on"`, `"enable"`, `"enabled"` $\rightarrow$ retorna `True` imediatamente.
2. Caso contrário, chama `preload_cuda_libraries()` e retorna `ctranslate2.get_cuda_device_count() > 0` (retornando `False` em qualquer exceção).

### Validação Antecipada, Detecção Automática de Alvo e Inferência de Modo (`resolve_cli_config()`)
Antes de baixar mídia ou carregar modelos, `resolve_cli_config()` produz um `ResolvedConfig` imutável:
- **Guardas de Exclusão Mútua**: Rejeita `--resume` + `--force`, `--video` + `--meeting`, `--gpu` + `--fast`, `--transcribe-only` + `--summarize-only`, `--transcribe-only` + `--interactive`, `--prompt` + `--prompt-file` e `--consolidation-prompt` + `--consolidation-prompt-file`.
- **Detecção Automática de Alvo (`_validate_target_path`)**:
  - URLs (`http://`, `https://`, `www.`, `youtube.com`, `youtu.be`) definem `is_url=True`.
  - Alvos `.srt` locais (quando não há `--transcribe-only`) definem automaticamente `summarize_only=True`.
  - Alvos `.md` locais definem automaticamente `interactive=True` e `interactive_only=True`.
- **Gate de Recurso Experimental (`--experimental`)**: Qualquer execução com `interactive=True`, `interactive_only=True` ou `--srt` encerra com código `1` a menos que `--experimental` seja informado.
- **Inferência de Modo de Conteúdo (`is_video`)**:
  - `--video` $\rightarrow$ `True` (`<stem>_resume.md`).
  - `--meeting` $\rightarrow$ `False` (`<stem>_ata.md`).
  - Caso contrário $\rightarrow$ `True` se `is_url` ou (`interactive_only` e `<target>.stem.endswith("_resume")`); senão `False`.

### Matriz de Dispositivos e Tipos de Computação Válidos

| Dispositivo (`--whisper-device`) | Tipos de Computação Válidos (`--whisper-compute-type`) | Tipos de Computação Rejeitados |
|---|---|---|
| `cpu`, `auto` | `default`, `float32`, `int8`, `int8_float32` | `float16`, `int8_float16`, `bfloat16`, `int8_bfloat16` |
| `cuda`, `gpu` *(requer `gpu_supported=True`)* | `int8`, `int8_float16`, `int8_bfloat16`, `int8_float32`, `float16`, `bfloat16`, `float32`, `default` | *(Qualquer valor fora de `VALID_COMPUTE_TYPES`)* |

---

### Etapa 0 Healthcheck, Contexto Pré-Execução e Limpeza
- **Etapa 0 Healthcheck**: A menos que `--skip-healthcheck` seja informado, `main()` executa `run_healthcheck(cfg)` dentro de `step_spinner()` e imprime `render_healthcheck_report()`, abortando com código de saída `1` se `not health_report.ok`.
- **Contexto Opcional Pré-Execução (`_prompt_preflight_context()`)**: Quando `--experimental -i` é usado (não em `interactive_only` de `.md`) e nenhum `--context`/`--context-file`/`--glossary` foi fornecido, solicita em sessões TTY via Questionary participantes, contexto e glossário opcionais (Enter pula qualquer campo).
- **`--consolidate` e Limpeza Temporária do YouTube**: Se `--consolidate` estiver ativo, chama `consolidate_outputs()` após o término do pipeline/TUI para remover `_normalized.wav`, `.srt.orig` e `_context.json`. Independentemente do resultado, o bloco `finally:` de `main()` remove qualquer arquivo temporário `.wav` ou `.srt` do YouTube criado no diretório temporário do sistema.
- **Formatação de Tempo**: `cli.py` reexporta `format_time_hhmmssmm` de [`src/clerk/ui.py`](ui.md) para formatação de duração em `hh:mm:ss:cs`.

---

### Loop Interativo de Recuperação de Modelo e Pipeline (`_run_pipeline_with_recovery`)
Se `run_pipeline()` lançar uma exceção (exceto `KeyboardInterrupt` ou `typer.Exit`), `cli.py` chama `_prompt_pipeline_recovery()` $\rightarrow$ `ui.prompt_recovery_menu()`:
- Exibe o painel de erro; se `"libcublas"` aparecer no texto do erro, também exibe uma dica recomendando `uv sync --extra cuda`.
- Em sessões TTY interativas, apresenta um menu Questionary para alterar `--llm-model`, `--whisper-model`, `--whisper-compute-type`, `--whisper-device`, tentar novamente como está ou sair.
- Ao tentar novamente, define `effective_resume = True` para que artefatos `.wav` / `.srt` já concluídos sejam reutilizados sem baixar novamente nem retranscrever.

---

## 📖 Referência Completa de Flags da CLI

### Entrada, Saída e Modos de Execução
| Opção | Tipo / Padrão | Descrição |
|---|---|---|
| `POSITIONAL_TARGET` / `--target` | `str` *(Obrigatório)* | Caminho de mídia/transcrição/resumo local ou URL do YouTube. |
| `--output-dir` | `Path` (`output`) | Diretório para transcrições, resumos, metadados e sidecars gerados. |
| `--video` | `flag` (`False`) | Força o template de prompt de resumo de vídeo (`<stem>_resume.md`). |
| `--meeting` | `flag` (`False`) | Força o template de prompt de ata de reunião (`<stem>_ata.md`). |
| `--transcribe-only` | `flag` (`False`) | Executa apenas normalização de áudio e transcrição com Whisper. |
| `--summarize-only` | `flag` (`False`) | Executa apenas a sumarização (habilitado automaticamente para alvos `.srt`). |
| `--resume`, `-r` | `flag` (`False`) | Reutiliza arquivos existentes de resumo, `.srt` ou `_normalized.wav`. |
| `--force`, `-f` | `flag` (`False`) | Força a regeração de todas as etapas (desabilita o caminho rápido de legendas do YouTube). |
| `--skip-healthcheck` | `flag` (`False`) | Ignora as verificações prévias da Etapa 0. |
| `--consolidate` | `flag` (`False`) | Remove `_normalized.wav`, `.srt.orig` e `_context.json` após finalizar. |
| `--verbose` | `flag` (`False`) | Habilita logging `DEBUG`, painel detalhado de configuração e tabelas detalhadas de healthcheck/tempos. |
| `--version`, `-V` | `flag` (`False`) | Exibe a versão da aplicação (`clerk <version>`) e encerra imediatamente. |

### Presets, Whisper e Opções de LLM
| Opção | Tipo / Padrão | Descrição |
|---|---|---|
| `--preset`, `-p` | `str` (`None` -> `cpu`) | Perfil de preset (`cpu`, `fast`, `gpu`, `cuda`, `accurate`). |
| `--gpu` | `flag` (`False`) | Atalho para `--preset gpu`. |
| `--fast` | `flag` (`False`) | Atalho para `--preset fast`. |
| `--whisper-model` | `str` *(preset)* | Modelo Whisper (`tiny`, `small`, `medium`, `large-v3`, `large-v3-turbo`). |
| `--whisper-device` | `str` *(preset)* | Dispositivo de computação (`cpu`, `cuda`, `gpu`, `auto`). |
| `--whisper-compute-type` | `str` *(preset)* | Quantização CTranslate2 (`int8`, `float16`, `int8_float16`, `float32`, `default`, etc.). |
| `--whisper-batch-size` | `int` *(preset: `2` CPU / `4` GPU)* | Tamanho de lote para `BatchedInferencePipeline` (`>= 1`). |
| `--llm-model` | `str` *(preset)* | Nome do modelo Ollama. |
| `--language` | `str` (`"pt"`) | Código de idioma da transcrição/resumo (`pt`, `en`, `es`, etc., ou `"auto"`). |

### Contexto, Prompts Personalizados e TUI Experimental
| Opção | Tipo / Padrão | Descrição |
|---|---|---|
| `--context` | `str` (`None`) | Contexto/objetivo da reunião em linha injetado nos prompts. |
| `--context-file` | `Path` (`None`) | Caminho para arquivo reutilizável de contexto (`.json`, `.md` ou `.txt`). |
| `--glossary` | `str` (`None`) | Termos separados por vírgula ou caminho de arquivo `.txt`/`.md` para `hotwords` do Whisper e dicionário ortográfico do LLM. |
| `--prompt` | `str` (`None`) | Template de prompt personalizado em linha para o Estágio 1 (`{transcript}`, `{language}`). |
| `--prompt-file` | `Path` (`None`) | Caminho para arquivo de prompt de resumo personalizado do Estágio 1. |
| `--consolidation-prompt` | `str` (`None`) | Template de prompt personalizado em linha para consolidação no Estágio 2 (`{category}`, `{items}`, `{language}`). |
| `--consolidation-prompt-file` | `Path` (`None`) | Caminho para arquivo de prompt personalizado de consolidação do Estágio 2. |
| `--experimental` | `flag` (`False`) | Habilita recursos experimentais (necessário para `-i`, `--srt` e alvos `.md`). |
| `--interactive`, `-i` | `flag` (`False`) | Inicia a Textual TUI em tela cheia após o pipeline (ou imediatamente em alvos `.md`). |
| `--srt` | `Path` (`None`) | Caminho explícito de `.srt` complementar para embasamento na TUI interativa. |

---

## 🚦 Códigos de Saída

| Constante | Código | Significado |
|---|---|---|
| `EXIT_SUCCESS` | `0` | Pipeline / TUI concluído com sucesso. |
| `EXIT_ERROR` | `1` | Erro de validação, falha no healthcheck da Etapa 0 ou exceção não recuperada do pipeline. |
| `EXIT_INTERRUPTED` | `130` | Processo interrompido pelo usuário (`KeyboardInterrupt` / `Ctrl+C`). |
