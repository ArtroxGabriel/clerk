# Clerk - Pipeline Local de Reuniões e Áudio

[English](README.md) | **Português (BR)**

Uma aplicação CLI em Python de alto desempenho e focada em privacidade que processa arquivos de áudio ou vídeo (e URLs do YouTube), transcreve-os com `faster-whisper`, gera atas de reunião estruturadas em português (`Ata`) ou resumos de vídeo usando LLMs locais via Ollama e oferece uma sessão TUI interativa para refinar a `Ata` com embasamento na transcrição `.srt`.

---

## 🏗️ Arquitetura do Pipeline

```mermaid
graph TD
    A["Entrada de Áudio / Vídeo ou URL do YouTube"] --> H0["Etapa 0 · Preflight Healthcheck (ffmpeg / yt-dlp / CUDA / Ollama)"]
    H0 --> B["Extração e Normalização de Áudio (FFmpeg / yt-dlp)"]
    B -->|"WAV Mono 16kHz"| C["Transcrição em Lote (faster-whisper + hotwords)"]
    C -->|"Gerar transcript.srt"| D["Sumarização LLM Map-Reduce (Ollama + Contexto da Reunião)"]
    D -->|"Gerar ata.md / resume.md"| E["Saídas e Relatório de Status"]
    E -.->|"--experimental -i ou alvo .md"| F["Textual TUI em Tela Cheia (Corrigir Termos / Contexto / Refinar Seção / Regerar / Buscar SRT)"]
    C -.->|"Trechos SRT com timestamps"| F
```

0. **Etapa 0 · Preflight Healthcheck**: Verifica apenas as dependências exigidas pelas flags selecionadas (`yt-dlp`, `ffmpeg`, diretório de saída gravável, GPU CUDA, acessibilidade do Ollama e status do modelo, além do motor de busca SRT) antes de iniciar qualquer processamento pesado (`--skip-healthcheck` para ignorar).
1. **Extração de Áudio**: Para URLs do YouTube, tenta primeiro o caminho rápido de legendas (download de `.srt` via `yt-dlp`, pulando o Whisper a menos que `--force` ou `--transcribe-only` esteja ativo); caso contrário, converte arquivos de mídia locais (`.mp3`, `.mp4`, `.wav`, `.mkv`) ou áudio baixado do YouTube para `.wav` PCM 16-bit, 16kHz mono normalizado via `ffmpeg`.
2. **Transcrição em Lote**: Transcreve o áudio em lotes paralelos usando `faster-whisper` (`BatchedInferencePipeline`), encaminhando termos opcionais de `--glossary` / `--context-file` como `hotwords`, e gera um arquivo de legendas `.srt` com timestamps.
3. **Sumarização Estruturada**: Envia a transcrição (e a referência opcional `<<<MEETING_CONTEXT>>>`) para um modelo **Ollama** local (`LiquidAI/lfm2.5-1.2b-instruct`, `gemma4:e2b` ou personalizado) para produzir uma ata de reunião estruturada em português (*Contexto*, *Pauta e discussões*, *Decisões*, *Encaminhamentos*, *Pendências*). Transcrições longas são divididas e consolidadas automaticamente com Map-Reduce, seguidas pela Etapa 3 de reconciliação fonética de entidades.
4. **Refinamento Interativo da Ata (`v3.0`, Experimental)**: Opcionalmente abre uma **Textual TUI** em tela cheia sem rolagem externa (`--experimental -i` ou passando um `*_ata.md` existente com `--experimental`) para Localizar e Substituir determinístico (com alternância de Diferenciar Maiúsculas/Minúsculas, Palavra Inteira e Regex), edição de contexto/participantes da reunião, refinamento de seção única com escopo via LLM, regeração completa da Ata e busca nativa em Rust no `.srt` (`clerk._core`).

---

## 💻 Execução Local via CLI

### Pré-requisitos

* **Python >= 3.12**
* Gerenciador de pacotes **[uv](https://docs.astral.sh/uv/)**
* **Toolchain Rust (`rustc` / `cargo`)** *(para compilar a extensão nativa PyO3 `clerk._core` via `maturin`)*
* **FFmpeg** (`apt install ffmpeg` ou `brew install ffmpeg`)
* **[Ollama](https://ollama.com/)** em execução localmente na porta `11434` (seja com `ollama serve` nativo ou pelo `docker-compose.yaml` incluído):

```bash
# Opção A: Iniciar o Ollama + baixar o modelo padrão automaticamente via Docker Compose
cp .env.example .env   # Edite o .env para habilitar docker-compose.gpu.yaml no modo GPU
docker compose up -d

# Opção B: Daemon nativo do Ollama
ollama pull LiquidAI/lfm2.5-1.2b-instruct
```

### Instalação e Uso

```bash
# Instalar dependências (padrão CPU)
uv sync

# Ou instalar com bibliotecas de runtime NVIDIA CUDA para o modo GPU
uv sync --extra cuda

# Executar o pipeline
uv run clerk <path_or_youtube_url> [OPTIONS]
```

### Perfis de Configuração e Presets

| Atalho | Preset (`-p`) | Modelo Whisper | Dispositivo | Tipo de Computação | LLM Padrão |
| :--- | :--- | :--- | :--- | :--- | :--- |
| *(Padrão)* | `cpu` | `large-v3-turbo` | `cpu` | `int8` | `LiquidAI/lfm2.5-1.2b-instruct` |
| `--fast` | `fast` | `small` | `cpu` | `int8` | `LiquidAI/lfm2.5-1.2b-instruct` |
| `--gpu` | `gpu` / `cuda` | `large-v3-turbo` | `cuda` | `float16` | `gemma4:e2b` |
| — | `accurate` | `large-v3` | `cuda` | `float16` | `gemma4:e2b` |

> 💡 *Presets de GPU (`gpu`, `cuda`, `accurate`) e flags `--gpu` são validados e desabilitados automaticamente ao executar em modo CPU.*

### Opções

| Opção | Tipo | Padrão | Descrição |
| :--- | :--- | :--- | :--- |
| `--target` | `str` | *Obrigatório* | Caminho de arquivo local (`.mp4`, `.mp3`, `.srt`, `.md`) ou URL do YouTube (também aceito como argumento posicional) |
| `--output-dir` | `path` | `output` | Diretório de saída para os arquivos gerados `.srt`, `.md`, `_metadata.json` e `_context.json` |
| `--preset`, `-p` | `str` | `cpu` | Perfil de configuração (`cpu`, `fast`, `gpu`, `cuda`, `accurate`) |
| `--gpu` | `flag` | `False` | Atalho para `--preset gpu` |
| `--fast` | `flag` | `False` | Atalho para `--preset fast` |
| `--experimental` | `flag` | `False` | Habilita recursos experimentais (necessário para o modo de refinamento interativo da Ata) |
| `--interactive`, `-i` | `flag` | `False` | *[Experimental: requer `--experimental`]* Inicia a Textual TUI em tela cheia para refinamento interativo da Ata (habilitado automaticamente se o alvo for `.md`) |
| `--srt` | `path` | `None` | *[Experimental: requer `--experimental`]* Caminho explícito para o arquivo `.srt` complementar para embasamento interativo |
| `--context` | `str` | `None` | Contexto/objetivo da reunião em linha injetado nos prompts de sumarização |
| `--context-file` | `path` | `None` | Caminho para arquivo reutilizável de contexto da reunião (`.json`, `.md` ou `.txt`) |
| `--glossary` | `str` | `None` | Termos/siglas de domínio separados por vírgula (ou caminho para arquivo `.txt`/`.md`) enviados ao `hotwords` do Whisper e ao dicionário ortográfico do LLM |
| `--skip-healthcheck` | `flag` | `False` | Pula as verificações prévias de dependências e serviços da Etapa 0 antes de iniciar o pipeline |
| `--consolidate` | `flag` | `False` | Remove arquivos temporários/de backup (`_normalized.wav`, `.srt.orig`, `_context.json`) ao finalizar, mantendo apenas `.md`, `_metadata.json` e `.srt` |
| `--transcribe-only` | `flag` | `False` | Executa apenas as etapas de extração de áudio e transcrição de fala |
| `--summarize-only` | `flag` | `False` | Executa apenas a etapa de sumarização da transcrição (detectado automaticamente se o alvo for `.srt`) |
| `--prompt` | `str` | `None` | Template de prompt personalizado em linha para o resumo (suporta `{transcript}` e `{language}`) |
| `--prompt-file` | `path` | `None` | Caminho para arquivo de template de prompt personalizado para o resumo |
| `--consolidation-prompt` | `str` | `None` | Template de prompt personalizado em linha para a consolidação (suporta `{category}`, `{items}` e `{language}`) |
| `--consolidation-prompt-file` | `path` | `None` | Caminho para arquivo de template de prompt personalizado para a consolidação |
| `--whisper-batch-size` | `int` | *(preset)* | Tamanho do lote de transcrição (Padrão: `2` em CPU, `4` em GPU) |
| `--whisper-model` | `str` | *(preset)* | Tamanho do modelo Whisper (`tiny`, `small`, `medium`, `large-v3`, `large-v3-turbo`) |
| `--whisper-device` | `str` | *(preset)* | Dispositivo de computação (`cpu` ou `cuda`) |
| `--whisper-compute-type` | `str` | *(preset)* | Quantização (`int8`, `float16`, `float32`, `default`) |
| `--llm-model` | `str` | *(preset)* | Nome do modelo Ollama |
| `--language` | `str` | `pt` | Idioma do resumo/transcrição (`pt`, `en`, `es`, etc., ou `auto` para detecção automática de fala) |
| `--resume`, `-r` | `flag` | `False` | Reutiliza arquivos intermediários existentes (`.wav` / `.srt` / resumo) |
| `--force`, `-f` | `flag` | `False` | Força a regeração de todas as etapas do pipeline do zero |
| `--video` | `flag` | `False` | Força o template de prompt de resumo de vídeo (salva o resumo em `<stem>_resume.md`) |
| `--meeting` | `flag` | `False` | Força o template de prompt de ata de reunião (salva o resumo em `<stem>_ata.md`) |
| `--verbose` | `flag` | `False` | Habilita logs detalhados de configuração e tempos de execução por etapa |
| `--version`, `-V` | `flag` | `False` | Exibe a versão da aplicação e encerra |

---

## 💬 Refinamento Interativo da Ata (`v3.0`, Experimental)

> **Observação:** O refinamento interativo da Ata é atualmente um recurso **experimental** e exige a flag `--experimental`.

Como o `faster-whisper` transcreve a fala sem diarização de locutores nem contexto externo do projeto, você pode fornecer contexto antecipadamente (`--context`, `--context-file`, `--glossary`) e refinar a `Ata` gerada em uma **Textual TUI** em tela cheia sem rolagem externa:

```bash
# 1. Executar o pipeline completo com glossário/contexto e abrir a TUI logo em seguida
uv run clerk meeting.mp4 --gpu --glossary "Kubernetes, PostgreSQL, LGPD" --context "Sprint planning for backend migration" --experimental -i

# 2. Resumir novamente um .srt existente sem retranscrever e abrir a TUI
uv run clerk output/meeting_transcript.srt --gpu --experimental -i

# 3. Abrir uma Ata existente diretamente (descobre automaticamente .srt e _context.json complementares se presentes; também funciona sem .srt)
uv run clerk output/meeting_ata.md --gpu --experimental
```

### Atalhos da TUI e Fluxo de Trabalho

- **`j` / `k` / `Ctrl+d` / `Ctrl+u` / `g` / `G`**: Rolagem compatível com Vim no painel da Ata, no modal de Diff e nos resultados de busca no SRT (`/` também abre a busca no SRT).
- **`f` · Fix Term (Localizar e Substituir)**: Substituição determinística (ex.: `Kubernets -> Kubernetes` ou regex `K8s\s+v(\d) -> Kubernetes v\1`) com alternâncias **Match Case (`Aa`)**, **Whole Word (`\b`)** e **Regex (`.*`)**, além de pré-visualização ao vivo das ocorrências em `.srt` + `.md`. Cria um backup único `<stem>_transcript.srt.orig` na primeira edição da transcrição e registra regras não regex em `<stem>_context.json`.
- **`c` · Context**: Edita participantes, contexto/objetivo da reunião e termos do glossário; persistido imediatamente em `<stem>_context.json`.
- **`C` · Consolidate**: Remove arquivos temporários/de backup (`_normalized.wav`, `.srt.orig`, `_context.json`) após confirmação, mantendo apenas `.md`, `_metadata.json` e `.srt` finais.
- **`r` · Refine Section**: Escolha uma única seção (`Contexto`, `Decisões`, etc.) e descreva o que está faltando ou incorreto. Envia apenas essa seção + contexto + trechos relevantes do SRT para o Ollama, reinsere apenas essa seção e exige confirmação via diff unificado antes de salvar.
- **`R` · Re-generate**: Executa novamente a sumarização completa usando o `<stem>_context.json` atualizado e o `.srt` corrigido (requer um `.srt` complementar), com confirmação via diff antes de sobrescrever.
- **`s` / `/` · Search SRT**: Busca instantânea nativa em Rust (`clerk._core`) no arquivo `.srt`, exibindo citações com timestamps `[HH:MM:SS -> HH:MM:SS]`.
- **`d` · Diff**: Inspeciona todas as alterações feitas desde o início da sessão.
- **`u` · Undo**: Reverte a última alteração (restaura `.md`, `.srt` e `_context.json` no disco quando aplicável).
- **`q` · Quit**: Sai da TUI e descarrega o modelo Ollama da memória.

---

## 📋 Formatos de Contexto de Reunião e Glossário

Você pode fornecer contexto reutilizável da equipe/projeto e terminologia de domínio antes de executar o pipeline. Os termos em **Participantes** e **Glossário** são encaminhados automaticamente ao `faster-whisper` (`hotwords`) e usados silenciosamente pelo LLM para ortografia precisa e atribuição de encaminhamentos (nunca ecoados como um item de glossário na ata).

#### Flags CLI em linha
```bash
uv run clerk meeting.mp4 --gpu \
  --context "Weekly backend sprint planning for the Q4 Kubernetes migration." \
  --glossary "Kubernetes, PostgreSQL, LGPD, SLA"
```

#### Arquivo `--glossary` (`.txt` ou `.md` — separado por vírgulas, um por linha ou misto; comentários `#` são ignorados)
```text
# Termos principais de infraestrutura
Kubernetes, PostgreSQL, Redis
LGPD
UI/UX
```
```bash
uv run clerk meeting.mp4 --glossary team_glossary.txt
```

#### `--context-file` (`.md`, `.txt` ou `.json`)

- **Markdown (`.md`)** — suporta títulos opcionais `## Participantes` / `## Participants`, `## Contexto` / `## Context` e `## Glossário` / `## Glossary`:
  ```markdown
  ## Participantes
  Ana Lima, Carlos Souza, Fernanda Costa

  ## Contexto
  Reunião semanal de alinhamento entre o time de backend e produto sobre a migração para Kubernetes.

  ## Glossário
  Kubernetes, PostgreSQL, LGPD, SLA
  ```
- **Texto simples (`.txt`)** — carregado diretamente como contexto/objetivo da reunião.
- **JSON (`.json`)** — mesmo esquema do sidecar `<stem>_context.json` salvo automaticamente:
  ```json
  {
    "participants": ["Ana Lima", "Carlos Souza"],
    "background": "Weekly backend sprint planning for Q4 migration.",
    "glossary": ["Kubernetes", "PostgreSQL", "LGPD"],
    "replacements": {
      "Kubernets": "Kubernetes"
    }
  }
  ```

```bash
uv run clerk meeting.mp4 --gpu --context-file team_context.md --consolidate
```

---

## ⚡ Execução Isolada de Etapas

Você pode executar estágios individuais do pipeline de forma independente sem reexecutar todo o fluxo:

- **Apenas Transcrever**:
  ```bash
  uv run clerk audio.mp3 --transcribe-only
  ```
- **Apenas Sumarizar** (Informe a transcrição `.srt` ou um arquivo de áudio/vídeo existente com `.srt` já presente):
  ```bash
  uv run clerk output/sample_transcript.srt
  ```

### 🎨 Sobrescrita de Prompts Personalizados

Sobrescreva os prompts padrão para o estágio 1 (resumo/chunk) ou estágio 2 (consolidação de itens):

```bash
# Arquivo de prompt de resumo personalizado
uv run clerk video.mp4 --prompt-file my_summary_prompt.txt

# Sobrescrita dupla de prompts
uv run clerk meeting.mp3 \
  --prompt-file prompts/chunk_summary.txt \
  --consolidation-prompt-file prompts/merge_items.txt
```

---

## 📁 Artefatos de Saída

Todas as saídas recebem o sufixo do nome do arquivo/vídeo de entrada e são salvas em `--output-dir` (padrão: `output/`):

- **`<name>_transcript.srt`**: Timestamps e legendas no formato SubRip.
- **`<name>_resume.md`**: Resumo de vídeo (usado quando `--video` está definido ou ao processar URLs de vídeo).
- **`<name>_ata.md`**: Ata de reunião (usado quando `--meeting` está definido ou ao processar arquivos locais de áudio/reunião).
- **`<name>_metadata.json`**: Tempos de execução, modelos utilizados e métricas do áudio.
- **`<name>_context.json`**: Participantes, contexto, glossário e regras determinísticas de substituição de termos por reunião (criado quando contexto/glossário ou edições na TUI são utilizados).
- **`<name>_transcript.srt.orig`**: Backup automático único da transcrição original do Whisper criado antes da primeira substituição determinística de termo na TUI.
- **`<name>_normalized.wav`**: Áudio mono 16kHz extraído da entrada.

---

## 🛠️ Verificação e Testes

```bash
# Executar testes unitários (meta de cobertura >=85%)
uv run clerk-test

# Verificação de tipos (Pyrefly)
uv run pyrefly check

# Linting de código (Ruff)
uv run ruff check
```
