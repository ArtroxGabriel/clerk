# Visão Geral dos Módulos

A base de código do `clerk` é estruturada em componentes Python modulares e desacoplados sob `src/clerk/`. Cada módulo segue princípios de responsabilidade única, com fronteiras claras entre parsing de CLI, verificações prévias, processamento de mídia, inferência neural e apresentação no terminal.

---

## 🏗️ Arquitetura de Módulos / Grafo de Dependências

```mermaid
flowchart TD
    subgraph Entrypoint["Ponto de Entrada e Configuração"]
        CLI["cli.py"]
        CFG["config.py"]
    end

    subgraph PreflightUI["Preflight e UI de Terminal"]
        HC["healthcheck.py"]
        UI["ui.py"]
    end

    subgraph PipelineCore["Pipeline e Processamento"]
        PIPE["pipeline.py"]
        AUD["audio.py"]
        TX["transcribe.py"]
        SUM["summarize.py"]
        CTX["context.py"]
    end

    subgraph BackendsPrompts["Backends e Prompts"]
        BACK["backends/ (base, factory, ollama)"]
        PRM["prompts/ (base, cleaners, cpu, gpu, custom)"]
    end

    subgraph ExperimentalTUI["TUI Experimental (--experimental)"]
        INT["interactive.py"]
        TUI["tui.py"]
        SRT["srt_search.py"]
    end

    CLI --> CFG
    CLI --> HC
    CLI --> UI
    CLI --> PIPE
    CLI --> AUD
    CLI --> CTX
    CLI -.-> INT
    HC --> CFG
    HC --> BACK
    PIPE --> AUD
    PIPE --> TX
    PIPE --> SUM
    PIPE --> CTX
    PIPE --> UI
    TX --> UI
    SUM --> BACK
    SUM --> PRM
    BACK --> PRM
    INT --> TUI
    INT --> SRT
    INT --> SUM
    INT --> CTX
    INT --> BACK
    TUI --> INT
    TUI --> CTX
    TUI --> SRT
```

---

## 🗺️ Índice de Referência dos Módulos

### 1. [Aplicação CLI e Configuração (`src/clerk/cli.py` e `src/clerk/config.py`)](cli.md)
Ponto de entrada com **Typer** (`cli.py`) em conjunto com a resolução de presets e opções (`config.py`). Lida com presets de hardware/velocidade (`cpu`, `fast`, `gpu`, `cuda`, `accurate`), detecção CUDA via `ENABLE_GPU` / CTranslate2 (`is_gpu_available()`), validação antecipada do tipo de computação em CPU, detecção automática de alvos `.srt` e `.md`, gate `--experimental`, execução do preflight healthcheck da Etapa 0, prompts opcionais de contexto pré-execução (`_prompt_preflight_context()`), limpeza `--consolidate` e o loop interativo de recuperação de erros.

### 2. [Preflight Healthcheck (`src/clerk/healthcheck.py`)](healthcheck.md)
Executa a verificação de dependências da Etapa 0 sensível às opções (`run_healthcheck()`) antes do início dos estágios pesados do pipeline: checa `yt-dlp` (para URLs), `ffmpeg` (quando o processamento de áudio é necessário), `output_dir` gravável, disponibilidade de GPU CUDA, acessibilidade e prontidão do modelo no `/api/tags` do Ollama e disponibilidade de busca SRT com `rg`/`grep`/Python.

### 3. [UI de Terminal (`src/clerk/ui.py`)](ui.md)
Centraliza toda a saída de terminal em Rich e Questionary: banners de inicialização, painéis de configuração detalhados, tabelas do healthcheck da Etapa 0, spinners de etapa ao vivo, barras de progresso da transcrição Whisper (`create_transcription_progress()`), formatação de tempo em centésimos de segundo (`format_time_hhmmssmm()`), cartões de status de conclusão, pré-visualizações em Markdown e prompts interativos de recuperação de erros (incluindo a dica CUDA para `libcublas`).

### 4. [Contexto e Substituição de Termos (`src/clerk/context.py`)](context.md)
Gerencia `MeetingContext` (`participants`, `background`, `glossary`, `replacements`) persistido em `<stem>_context.json`, faz o parsing de arquivos de contexto `.json`/`.md`/`.txt` e glossários `.txt`/`.md`, gera `hotwords` do Whisper e blocos silenciosos `<<<MEETING_CONTEXT>>>` para o LLM, executa localizar/substituir determinístico com backups únicos `.srt.orig` e realiza a limpeza de artefatos `--consolidate`.

### 5. [Coordenador do Pipeline (`src/clerk/pipeline.py`)](pipeline.md)
Coordena a execução sequencial e isolada de estágios (Áudio $\rightarrow$ Transcrição $\rightarrow$ Sumarização), reutilização de artefatos com `--resume` (resumo $\rightarrow$ `.srt` $\rightarrow$ `_normalized.wav`), persistência imediata por etapa (`.srt` e `_metadata.json` intermediário com `llm_model: "in_progress"`), mesclagem/salvamento do sidecar `MeetingContext`, encaminhamento de `hotwords` e exportação final de `<stem>_metadata.json`.

### 6. [Processamento de Áudio (`src/clerk/audio.py`)](audio.md)
Gerencia verificações de binários do sistema (`ensure_binary`, `ensure_ffmpeg`, `ensure_yt_dlp`), caminho rápido de legendas do YouTube (`download_youtube_subtitles`), download de áudio do YouTube com restrição de título (`download_youtube_audio`) e normalização de áudio para WAV PCM mono 16kHz via `ffmpeg` (`extract_audio`).

### 7. [Fala para Texto (`src/clerk/transcribe.py`)](transcribe.md)
Integra-se com `faster-whisper` (`BatchedInferencePipeline`) para transcrição neural acelerada por CTranslate2. Inclui filtragem VAD, suporte a `hotwords`, tratamento de `language="auto"`, `preload_cuda_libraries()`, verificação de permissão de escrita no cache HF com fallback para diretório temporário (`_resolve_download_root()`), atualizações da barra de progresso Rich e descarregamento explícito em `finally:` da VRAM do CTranslate2 (`unload_model(to_cpu=False)`, `gc.collect()`).

### 8. [Sumarização e Revisão de Entidades (`src/clerk/summarize.py`)](summarize.md)
Coordena a sumarização Map-Reduce em 3 estágios: guard rails contra ruído/transcrição vazia (`is_meaningful_transcript`), divisão de transcrição respeitando limites de frase (`split_transcript_smart`), parsing de cabeçalhos de seção com filtragem de texto padrão (`parse_summary_sections`), normalização de marcadores (`normalize_markdown_bullets`) e Etapa 3 de reconciliação fonética de entidades (`_extract_candidate_entities` + `_review_consolidated_summary`).

### 9. [Backends de LLM (`src/clerk/backends/`)](backends.md)
Fornece o protocolo `LLMBackend` (`base.py`), a factory `get_backend()` (`factory.py`) e o `OllamaBackend` (`ollama.py`) gerenciando conexões persistentes `httpx.Client` para `/api/generate` e `/api/chat`, resolução de `OLLAMA_BASE_URL` / `OLLAMA_HOST`, fallback automático `/api/pull` para modelos ausentes e descarregamento de VRAM com `keep_alive: 0`.

### 10. [Prompts e Segurança (`src/clerk/prompts/`)](prompts.md)
Implementa o padrão Strategy (`BasePromptStrategy`, `CpuPromptStrategy`, `GpuPromptStrategy` e `CustomPromptStrategy`), `inject_meeting_context()`, remoção de timestamps SRT (`clean_srt_for_prompt`), delimitadores contra injeção de prompt (`<<<TRANSCRIPT>>>`, `<<<ITEMS>>>`, `<<<MEETING_CONTEXT>>>`, `<<<DRAFT>>>`), sanitização de tags (`clean_llm_output`) e guard rails contra ruído de ASR (`is_meaningful_transcript`).

### 11. [Refinamento Interativo, TUI e Busca SRT (`src/clerk/interactive.py`, `src/clerk/tui.py` e `src/clerk/srt_search.py`)](interactive.md)
Alimenta a Textual TUI em tela cheia `--experimental` (`ClerkRefineApp`) com navegação estilo Vim, Localizar e Substituir determinístico (`FixTermModal` com alternâncias Match Case / Whole Word / Regex), edição de `<stem>_context.json` (`ContextModal`), refinamento de seção única com escopo via LLM (`refine_single_section`), regeração completa da Ata (`regenerate_ata_with_context`), busca em `.srt` via `rg` $\rightarrow$ `grep` $\rightarrow$ Python (`SearchSrtModal` e `srt_search.py`), confirmação por diff unificado (`DiffConfirmModal`), consolidação de saídas (`ConsolidateModal`) e Undo entre `.md`, `.srt` e `_context.json`.
