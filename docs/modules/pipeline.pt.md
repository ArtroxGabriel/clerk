# Módulo: `src/clerk/pipeline.py`

O módulo `pipeline` orquestra a execução sequencial e isolada dos estágios (extração de áudio, transcrição Speech-to-Text e sumarização por LLM), mescla e persiste `MeetingContext`, reutiliza artefatos intermediários com `--resume`, grava arquivos de etapa imediatamente e exporta metadados uniformes de execução.

---

## 🎯 Fluxo do Pipeline e Reutilização de Artefatos

```mermaid
flowchart TD
    A["Ponto de entrada run_pipeline()"] --> CTX["Carregar e mesclar <base_stem>_context.json"]
    CTX --> M{"Modo?"}
    M -- "summarize_only=True" --> S1["Resolver .srt/.txt (normalizar stem _transcript)"]
    S1 --> S2{"resume e resumo não vazio existe?"}
    S2 -- Sim --> RET["Retornar caminhos e metadados existentes"]
    S2 -- Não --> SUM["summarize_transcript() + <<<MEETING_CONTEXT>>>"]
    M -- "Completo / transcribe_only" --> R1{"resume e resumo não vazio existe?"}
    R1 -- Sim --> RET
    R1 -- Não --> R2{"resume e .srt não vazio existe?"}
    R2 -- Sim --> TONLY{"transcribe_only?"}
    R2 -- Não --> R3{"resume e _normalized.wav não vazio existe?"}
    R3 -- Sim --> TX["transcribe_file() (+ hotwords)"]
    R3 -- Não --> AUD["extract_audio() -> _normalized.wav"]
    AUD --> TX
    TX --> PERSIST["Gravar .srt e _metadata.json intermediário (llm_model: 'in_progress')"]
    PERSIST --> TONLY
    TONLY -- Sim --> FINAL_TX["Gravar _metadata.json final (llm_model: 'skipped')"]
    TONLY -- Não --> SUM
    SUM --> FINAL["Gravar _ata.md / _resume.md e _metadata.json final"]
```

---

## 📋 Matriz de Modos de Execução do Pipeline

| Modo | Gatilho | Extração de Áudio | Transcrição | Sumarização | Campos `models` nos Metadados |
|---|---|---|---|---|---|
| **Pipeline Completo** | Padrão (`transcribe_only=False, summarize_only=False`) | Executa `extract_audio()` (a menos que reutilizado por `--resume`) | Executa `transcribe_file()` com `hotwords` (a menos que reutilizado por `--resume`) | Executa `summarize_transcript()` com `meeting_context` | Campos do Whisper e do LLM preenchidos |
| **Somente Transcrição** | `--transcribe-only` | Executa `extract_audio()` | Executa `transcribe_file()` e grava `.srt` | Ignorada (`summary_path` é `None`) | `llm_model: "skipped"`, `summary_words: 0` |
| **Somente Sumarização** | `--summarize-only`, alvo `.srt` ou caminho rápido de legendas do YouTube | Ignorada | Ignorada (lê `.srt` / `.txt` diretamente) | Executa `summarize_transcript()` | `whisper_model/device/compute_type: "skipped"`, `whisper_batch_size: 0` |

---

## 🛠️ Principais Métodos de Implementação

### `run_pipeline(...)`
Ponto de entrada principal de orquestração com suporte a pipeline completo, `--transcribe-only`, `--summarize-only`, `--resume`, prompts personalizados e injeção de `MeetingContext`.

**Assinatura e Parâmetros**:
```python
def run_pipeline(
    input_path: Path,
    output_dir: Path,
    whisper_model: str,
    whisper_device: str,
    whisper_compute_type: str,
    llm_model: str,
    language: str | None,
    whisper_batch_size: int = 2,
    is_video: bool = False,
    verbose: bool = False,
    transcribe_only: bool = False,
    summarize_only: bool = False,
    custom_prompt: str | None = None,
    custom_consolidation_prompt: str | None = None,
    resume: bool = False,
    meeting_context: MeetingContext | None = None,
) -> tuple[Path | None, Path | None, dict]
```

### Mesclagem e Encaminhamento de `MeetingContext`
Antes de executar qualquer estágio, `run_pipeline()` carrega `<base_stem>_context.json` via `load_meeting_context(context_path)` e mescla qualquer `meeting_context` vindo da CLI ou do preflight:
- Se o `effective_context` mesclado não estiver vazio, ele é imediatamente persistido em `<base_stem>_context.json`.
- `effective_context.format_whisper_hotwords()` é passado para `transcribe_file(..., hotwords=...)`.
- `effective_context.format_context_block()` é passado para `summarize_transcript(..., meeting_context=...)`.

### Ordem de Reutilização de Artefatos em `--resume` e Persistência Imediata
- **Ordem de Reutilização (Pipeline Completo)**:
  1. **Resumo Existente** (`summary_path` existe e tamanho `> 0`): retorna `(transcript_path, summary_path, _read_json_safe(metadata_path))` imediatamente.
  2. **Transcrição Existente** (`<stem>_transcript.srt` existe e tamanho `> 0`): lê o `.srt`, remove timestamps via `clean_srt_for_prompt()`, carrega `_metadata.json` (restaurando o idioma autodetectado em `language`) e pula áudio + transcrição.
  3. **Áudio Normalizado Existente** (`<stem>_normalized.wav` existe e tamanho `> 0`): pula `extract_audio()` e segue diretamente para `transcribe_file()`.
- **Persistência Imediata de Etapa**: Imediatamente após a conclusão de `transcribe_file()`, `run_pipeline()` grava `<stem>_transcript.srt` e um `<stem>_metadata.json` intermediário (com `llm_model: "in_progress"` se a sumarização vier em seguida, ou `"skipped"` para `--transcribe-only`) para que o trabalho de transcrição nunca seja perdido caso a sumarização por LLM falhe depois.

### Normalização de Stem e Descoberta de `.srt` em `summarize_only`
- **Normalização de Stem**: Remove um sufixo final `"_transcript"` (`base_stem = stem[:-11] if stem.endswith("_transcript") else stem`) para que `meeting_transcript.srt` gere `meeting_ata.md` / `meeting_metadata.json` / `meeting_context.json` em vez de `meeting_transcript_ata.md`.
- **Ordem de Descoberta de `.srt`**:
  1. Se `input_path.suffix.lower()` for `.srt` ou `.txt`, usa `input_path` diretamente.
  2. Caso contrário, busca na ordem: `output_dir / f"{base_stem}_transcript.srt"` $\rightarrow$ `output_dir / f"{base_stem}.srt"` $\rightarrow$ `input_path.with_suffix(".srt")`. Lança `FileNotFoundError` se não encontrar.
- **Recuperação Automática de Idioma**: Quando `language` é `None` ou `"auto"`, lê `existing_meta.get("language")` de `<base_stem>_metadata.json` (usando `"pt"` como fallback).

---

## 📁 Artefatos de Saída e Convenções de Nomenclatura

| Artefato | Padrão de Caminho | Quando é Criado |
|---|---|---|
| **Áudio Normalizado** | `<stem>_normalized.wav` | Execução completa ou `--transcribe-only` (removido por `--consolidate`) |
| **Transcrição SRT** | `<stem>_transcript.srt` | Ao concluir a transcrição (ou copiado pelo caminho rápido de legendas do YouTube) |
| **Ata da Reunião** | `<base_stem>_ata.md` | Ao concluir a sumarização com `is_video=False` |
| **Resumo de Vídeo** | `<base_stem>_resume.md` | Ao concluir a sumarização com `is_video=True` |
| **Metadados de Execução** | `<base_stem>_metadata.json` | Gravado após a transcrição (`in_progress`/`skipped`) e finalizado após a sumarização |
| **Sidecar de Contexto** | `<base_stem>_context.json` | Salvo sempre que o `MeetingContext` mesclado não estiver vazio (removido por `--consolidate`) |

---

## 📊 Exemplo de Schema de Metadados (`<stem>_metadata.json`)

Exemplo de saída do preset padrão `gpu` (`large-v3-turbo`, `cuda`, `float16`, `batch_size: 4`, `gemma4:e2b`):

```json
{
  "language": "pt",
  "language_probability": 0.98,
  "duration": 485.2,
  "duration_after_vad": 450.1,
  "timings": {
    "audio_extraction_seconds": 1.25,
    "transcription_seconds": 12.45,
    "summarization_seconds": 5.1,
    "total_seconds": 18.8
  },
  "models": {
    "whisper_model": "large-v3-turbo",
    "whisper_device": "cuda",
    "whisper_compute_type": "float16",
    "whisper_batch_size": 4,
    "llm_model": "gemma4:e2b"
  },
  "word_counts": {
    "transcript_words": 1420,
    "summary_words": 280
  },
  "output_files": {
    "audio_path": "output/sample_normalized.wav",
    "transcript_path": "output/sample_transcript.srt",
    "summary_path": "output/sample_ata.md",
    "metadata_path": "output/sample_metadata.json"
  }
}
```
