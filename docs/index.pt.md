# Documentação do `clerk`

Bem-vindo à documentação técnica do **`clerk` (`v3.0.0`)**, uma aplicação CLI em Python focada em privacidade que automatiza a extração de áudio, transcrição de fala para texto (STT), sumarização estruturada em português via LLM local e refinamento interativo opcional da Ata embasado em `.srt` a partir de arquivos de mídia locais ou URLs do YouTube.

---

## 🚀 Visão Geral da Arquitetura de Alto Nível

O fluxo do `clerk` executa uma **Etapa 0 · Preflight Healthcheck** sensível às opções informadas, seguida por **3 estágios centrais do pipeline** (**Extração de Áudio / Caminho Rápido do YouTube**, **Transcrição em Lote** e **Sumarização Map-Reduce**), com limpeza opcional de arquivos temporários via **`--consolidate`** e uma **Textual TUI Interativa** opcional via **`--experimental`**:

```mermaid
flowchart TD
    A["Entrada (Mídia Local, URL do YouTube, .srt ou .md)"] --> H0["Etapa 0: Preflight Healthcheck (healthcheck.py)"]
    H0 -->|"Legendas do YouTube Encontradas"| YT["Caminho Rápido de Legendas do YouTube (pula o Whisper)"]
    H0 -->|"Mídia Local ou Fallback de Áudio"| B["Estágio 1: Normalização de Áudio (audio.py)"]
    B -->|"WAV Mono 16kHz"| C["Estágio 2: Transcrição faster-whisper (+ hotwords)"]
    C -->|".srt com timestamps"| D["Estágio 3: Sumarização Map-Reduce (+ <<<MEETING_CONTEXT>>>)"]
    YT -->|"Caminho Rápido .srt"| D
    D --> E["Saídas (_ata.md / _resume.md, _metadata.json, .srt) + --consolidate opcional"]
    E -.->|"--experimental -i ou --experimental <file>.md"| F["Textual TUI Opcional (Corrigir Termos / Contexto / Refinar Seção / Regerar / Buscar SRT)"]
    C -.->|"Trechos SRT via rg / grep"| F
```

0. **Etapa 0 · Preflight Healthcheck**: Verifica apenas as dependências exigidas pelas opções resolvidas (`yt-dlp`, `ffmpeg`, diretório de saída gravável, GPU CUDA, acessibilidade do Ollama/prontidão do modelo e motor de busca SRT; ignore com `--skip-healthcheck`).
1. **Estágio 1 · Extração de Áudio e Caminho Rápido do YouTube**: Usa `yt-dlp` para baixar legendas existentes do YouTube (`.srt`) diretamente quando disponíveis (a menos que `--force` ou `--transcribe-only` esteja definido), recorrendo ao download de áudio ou à extração de mídia local para `.wav` PCM mono 16kHz via `ffmpeg`.
2. **Estágio 2 · Transcrição em Lote**: Transcreve o áudio normalizado com `faster-whisper` (`BatchedInferencePipeline`), encaminhando termos de `--glossary` / `--context-file` / sidecar como `hotwords`, exibindo uma barra de progresso Rich e descarregando explicitamente a VRAM do CTranslate2 ao concluir.
3. **Estágio 3 · Sumarização Map-Reduce**: Envia a transcrição limpa e o `<<<MEETING_CONTEXT>>>` opcional para um LLM local no Ollama (`backends/ollama.py`) via divisão Map-Reduce + Etapa 3 de reconciliação fonética de entidades para gerar atas de reunião estruturadas em português (`<stem>_ata.md`) ou resumos de vídeo (`<stem>_resume.md`).
4. **Limpeza Opcional (`--consolidate`) e TUI Interativa (`--experimental`)**: `--consolidate` remove artefatos temporários/de backup (`_normalized.wav`, `.srt.orig`, `_context.json`), enquanto `--experimental -i` (ou passar um alvo `.md` com `--experimental`) abre a Textual TUI em tela cheia.

---

## 📦 Mapa de Módulos Principais

| Módulo | Localização | Propósito e Responsabilidades Principais |
|---|---|---|
| **CLI e Configuração** | [`src/clerk/cli.py`](modules/cli.md) e [`src/clerk/config.py`](modules/cli.md) | Ponto de entrada Typer da CLI, presets de hardware/velocidade (`cpu`, `fast`, `gpu`, `cuda`, `accurate`), validação de opções, `--experimental`, `--context`/`--context-file`/`--glossary`, `--skip-healthcheck`, `--consolidate` e loop de recuperação de erros. |
| **Preflight Healthcheck** | [`src/clerk/healthcheck.py`](modules/healthcheck.md) | Verificações da Etapa 0 sensíveis às opções (`yt-dlp`, `ffmpeg`, diretório de saída gravável, GPU CUDA, `/api/tags` do Ollama e motor de busca SRT). |
| **UI de Terminal** | [`src/clerk/ui.py`](modules/ui.md) | Banners de inicialização Rich, cartões de configuração, painéis de healthcheck, spinners de etapa, barra de progresso do Whisper, tabelas de resumo de conclusão, pré-visualizações em Markdown e menu de recuperação Questionary. |
| **Contexto e Correções de Termos** | [`src/clerk/context.py`](modules/context.md) | Sidecar `MeetingContext` (`<stem>_context.json`), carregamento de contexto `.json`/`.md`/`.txt`, parsing de glossário, `hotwords` do Whisper, localizar/substituir determinístico com backup `.srt.orig` e limpeza `--consolidate`. |
| **Coordenador do Pipeline** | [`src/clerk/pipeline.py`](modules/pipeline.md) | Orquestração sequencial e isolada de estágios (`--transcribe-only`, `--summarize-only`, `--resume`), persistência imediata por etapa, mesclagem de `MeetingContext` e exportação de `_metadata.json`. |
| **Processamento de Áudio** | [`src/clerk/audio.py`](modules/audio.md) | Extração de áudio com `ffmpeg` para WAV mono 16kHz e caminho rápido de legendas / downloads de áudio do YouTube com `yt-dlp`. |
| **Fala para Texto (STT)** | [`src/clerk/transcribe.py`](modules/transcribe.md) | Transcrição com `faster-whisper` (`BatchedInferencePipeline`), suporte a `hotwords`, pré-carregamento de bibliotecas CUDA, fallback de cache HF, barra de progresso Rich e descarregamento explícito de VRAM do CTranslate2. |
| **Sumarização e Revisão de Entidades** | [`src/clerk/summarize.py`](modules/summarize.md) | Divisão da transcrição respeitando limites de frase (`split_transcript_smart`), Map-Reduce em 3 estágios + Etapa 3 de reconciliação fonética de entidades, parsing de seções, normalização de marcadores e guard rails contra ruído. |
| **Backends de LLM** | [`src/clerk/backends/`](modules/backends.md) | Protocolo `LLMBackend`, factory `get_backend()` e `OllamaBackend` (`ollama.py`) gerenciando HTTP `/api/generate` e `/api/chat`, auto-pull via `/api/pull` para modelos ausentes e limpeza com `keep_alive: 0`. |
| **Prompts e Segurança** | [`src/clerk/prompts/`](modules/prompts.md) | Estratégias de prompt CPU/GPU/Custom, `inject_meeting_context()`, remoção de timestamps SRT, proteção contra injeção de prompt por delimitadores (`<<<TRANSCRIPT>>>`, `<<<ITEMS>>>`, `<<<MEETING_CONTEXT>>>`, `<<<DRAFT>>>`), sanitização de tags e guard rails contra ruído. |
| **TUI Interativa e Busca SRT** *(Experimental: `--experimental`)* | [`src/clerk/interactive.py`](modules/interactive.md) | Textual TUI em tela cheia (`src/clerk/tui.py`), refinamento de seção única com escopo via LLM, regeração completa da Ata, busca em blocos `.srt` via `rg` $\rightarrow$ `grep` $\rightarrow$ Python (`src/clerk/srt_search.py`), confirmação por diff e Undo. |

---

## ⚡ Referência Rápida de Fluxos Comuns

| Objetivo | Comando | Saídas |
|---|---|---|
| **Pipeline completo em CPU (reunião local)** | `uv run clerk meeting.mp4` | `<stem>_normalized.wav`, `<stem>_transcript.srt`, `<stem>_ata.md`, `<stem>_metadata.json` |
| **Modo GPU com contexto e glossário** | `uv run clerk meeting.mp4 --gpu --context-file team_ctx.md --glossary "Kubernetes, LGPD"` | `<stem>_normalized.wav`, `<stem>_transcript.srt`, `<stem>_ata.md`, `<stem>_metadata.json`, `<stem>_context.json` |
| **Resumo de vídeo do YouTube** | `uv run clerk "https://youtu.be/bWZndc9ycII" --gpu` | `<title>_transcript.srt`, `<title>_resume.md`, `<title>_metadata.json` *(pula o Whisper se houver legendas)* |
| **Apenas transcrever** | `uv run clerk meeting.mp4 --transcribe-only` | `<stem>_normalized.wav`, `<stem>_transcript.srt`, `<stem>_metadata.json` |
| **Sumarizar `.srt` existente** | `uv run clerk output/meeting_transcript.srt --gpu` | `<stem>_ata.md` (ou `_resume.md` com `--video`), `<stem>_metadata.json` |
| **Retomar execução interrompida** | `uv run clerk meeting.mp4 --gpu --resume` | Reutiliza resumo, `.srt` ou `_normalized.wav` existentes |
| **TUI experimental após o pipeline** | `uv run clerk meeting.mp4 --gpu --experimental -i` | Executa o pipeline, abre a TUI interativa e atualiza `.md` / `.srt` / `_context.json` |
| **Abrir Ata existente na TUI** | `uv run clerk output/meeting_ata.md --gpu --experimental` | Edita o `.md` existente (e `.srt` / `_context.json` complementares descobertos automaticamente) |
| **Limpar artefatos temporários** | `uv run clerk meeting.mp4 --gpu --consolidate` | Mantém apenas `.md`, `_metadata.json` e `.srt` (remove `.wav`, `.srt.orig`, `_context.json`) |

---

## 🌍 Referência de Variáveis de Ambiente

| Variável | Padrão | Usada Por | Descrição |
|---|---|---|---|
| `ENABLE_GPU` | *(não definida — detecção automática via CTranslate2)* | `config.py` | Força explicitamente a disponibilidade de GPU como ligada (`true`/`1`/`yes`/`on`/`enable`/`enabled`) ou desligada (`false`/`0`/`no`/`off`/`disable`/`disabled`). |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | `backends/ollama.py` | Sobrescrita de ambiente de maior prioridade para a URL base do servidor Ollama. |
| `OLLAMA_HOST` | *(não definida)* | `backends/ollama.py` | Fallback secundário de host/URL do Ollama verificado se `OLLAMA_BASE_URL` não estiver definida (prefixado automaticamente com `http://` se o esquema for omitido). |
| `HF_HOME` / `HUGGINGFACE_HUB_CACHE` | `~/.cache/huggingface/hub` | `transcribe.py` | Diretório alvo verificado quanto a permissões de escrita ao armazenar modelos `faster-whisper` em cache; faz fallback para `<tempdir>/huggingface_cache` se não for gravável. |
| `COMPOSE_FILE` | `docker-compose.yaml` | `.env` / Docker Compose | Seleciona a configuração do contêiner Ollama em CPU (`docker-compose.yaml`) ou GPU (`docker-compose.yaml:docker-compose.gpu.yaml`). |

---

## 🛠️ Comandos Rápidos para Desenvolvedores

```bash
# Executar suíte de testes (meta de cobertura >=85%)
uv run clerk-test

# Executar verificador estático de tipos
uv run pyrefly check

# Executar linter e verificação de estilo de código
uv run ruff check
```
