# Módulo: `src/clerk/context.py`

O módulo `context` gerencia o contexto estruturado por reunião (`MeetingContext`), o parsing de arquivos de glossário/contexto, a geração de `hotwords` do Whisper, a formatação silenciosa de contexto em prompts de LLM, localizar e substituir determinístico entre arquivos de Ata e SRT e a consolidação de saídas temporárias.

---

## 🔄 Fluxo de Dados de Contexto

```mermaid
flowchart TD
    A["Flags CLI (--context, --context-file, --glossary)"] --> M["Ordem de Mesclagem: Sidecar -> Arquivo -> Inline -> Glossário"]
    S["<stem>_context.json Existente"] --> M
    M --> C["MeetingContext"]
    C --> W["format_whisper_hotwords() -> faster-whisper"]
    C --> P["format_context_block() -> <<<MEETING_CONTEXT>>>"]
    C --> J["save_meeting_context() -> <stem>_context.json"]
    T["Correção Interativa de Termo (apply_term_replacement)"] -->|"Atualiza Ata e SRT (backup .srt.orig)"| C
```

---

## 📋 Fontes de Contexto e Ordem de Mesclagem

`MeetingContext.merge(other)` produz um novo `MeetingContext` combinando `self` e `other` (`other` tem precedência sobre as chaves de `replacements`, `participants` e `glossary` são deduplicados sem distinção de maiúsculas/minúsculas preservando a ordem de inserção, e parágrafos não duplicados de `background` são unidos com `\n`):

| Prioridade | Fonte | Formato de Entrada / Mecanismo | Campos Preenchidos |
|---|---|---|---|
| 1 | **Sidecar Existente** | `<stem>_context.json` em `output_dir` (carregado automaticamente via `load_meeting_context()`) | `participants`, `background`, `glossary`, `replacements` |
| 2 | **`--context-file`** | `.json` (esquema do sidecar), `.md` (títulos opcionais `## Participantes`/`Participants`, `## Contexto`/`Context`/`Background`, `## Glossário`/`Glossary`) ou `.txt` (texto de contexto) | `participants`, `background`, `glossary`, `replacements` |
| 3 | **`--context`** | String em linha via CLI | `background` |
| 4 | **`--glossary`** | String separada por vírgula/quebra de linha ou caminho para arquivo `.txt`/`.md` (ignora comentários `#` e marcadores iniciais `-`/`*`/`•`) | `glossary` |
| 5 | **Prompt Pré-Execução** | Prompt interativo opcional no terminal (`cli.py:_prompt_preflight_context`) quando `-i` está habilitado sem contexto via CLI | `participants`, `background`, `glossary` |
| 6 | **Edições na TUI (`c` / `f`)** | Salvo imediatamente em `<stem>_context.json` (`ContextModal` ou `apply_term_replacement` não regex) | Todos os campos / `replacements` + `glossary` |

> **Normalização de Stem (`_base_stem`)**: `resolve_context_path(anchor_path)` remove sufixos finais `_ata`, `_resume` ou `_transcript` antes de anexar `_context.json`, garantindo que a Ata, o SRT e a mídia de entrada compartilhem o mesmo caminho de sidecar.

---

## 🛠️ Principais Recursos de Implementação

### Hotwords do Whisper e Bloco de Contexto do LLM
- **`format_whisper_hotwords()`**: Deduplica `glossary + list(replacements.values()) + participants` e une-os com `", "` para o parâmetro `hotwords` do `faster-whisper`.
- **`format_context_block()`**: Renderiza `Background / Objective`, `Participants`, `Spelling Dictionary` (marcado explicitamente apenas como referência interna para que o LLM nunca o ecoe como um item de glossário) e `Transcription Spelling Fixes` (`wrong -> right`) para injeção em `<<<MEETING_CONTEXT>>>`.

### Substituição Determinística de Termos (`apply_term_replacement`)
- Aplica substituição literal ou por regex (`case_sensitive: bool = False`, `whole_word: bool = True`, `use_regex: bool = False`) tanto em `<stem>_ata.md` quanto no `.srt` complementar.
- Quando `srt_matches > 0`, cria um backup único `<srt_name>.orig` via `shutil.copy2` caso ainda não exista.
- Para substituições não regex em que há ocorrências (`ata_matches > 0 or srt_matches > 0`), registra `context.replacements[clean_wrong] = clean_right`, adiciona `clean_right` a `context.glossary` se ainda não estiver presente (sem distinção de maiúsculas/minúsculas) e persiste `context_path` quando fornecido.

### Política de Consolidação de Artefatos (`--consolidate` / `C` na TUI)

| Artefato | Padrão | Ação no Consolidate |
|---|---|---|
| **Resumo Final** | `<stem>_ata.md` ou `<stem>_resume.md` | **Mantido** |
| **Transcrição** | `<stem>_transcript.srt` (ou `.srt`) | **Mantido** |
| **Metadados da Execução** | `<stem>_metadata.json` | **Mantido** |
| **Áudio Normalizado** | `<stem>_normalized.wav` | **Removido** |
| **Backup do SRT** | `<stem>_transcript.srt.orig`, `<stem>.srt.orig`, `<srt_path.name>.orig` | **Removido** |
| **Sidecar de Contexto** | `<stem>_context.json` | **Removido** |

---

## 📖 Referência da API Pública

| Símbolo | Parâmetros de Entrada | Tipo de Retorno | Descrição |
|---|---|---|---|
| `MeetingContext` | `participants, background, glossary, replacements` | `MeetingContext` | Dataclass com `is_empty()`, `to_dict()`, `from_dict()`, `merge()`, `format_context_block()`, `format_whisper_hotwords()`. |
| `parse_csv_items` | `raw: str \| None` | `list[str]` | Separa itens por vírgula/quebra de linha, remove comentários `#` e marcadores e deduplica preservando a ordem. |
| `parse_glossary_input` | `raw: str \| None` | `list[str]` | Faz o parsing de string de glossário em linha ou lê um arquivo `.txt`/`.md` de glossário. |
| `resolve_context_path` | `anchor_path: Path` | `Path` | Calcula `<base_stem>_context.json` ao lado de `anchor_path`. |
| `load_context_file` | `path: Path` | `MeetingContext` | Carrega arquivos de contexto `.json`, `.md` ou `.txt` (`ValueError` em raiz JSON inválida). |
| `load_meeting_context` | `path: Path` | `MeetingContext` | Carrega com segurança `<stem>_context.json`, retornando um `MeetingContext` vazio se ausente ou inválido. |
| `save_meeting_context` | `path: Path, context: MeetingContext` | `Path` | Grava JSON UTF-8 formatado no disco. |
| `replace_term_in_text` | `text, wrong, right, *, case_sensitive=False, whole_word=True, use_regex=False` | `tuple[str, int]` | Executa substituição determinística e retorna `(updated_text, count)`. |
| `preview_term_replacement` | `wrong, right, ata_text, srt_text=None, max_samples=5, *, ...` | `TermReplacementPreview` | Contagens de ocorrência em dry-run (`ata_matches`, `srt_matches`, `total_matches`) e linhas de exemplo. |
| `apply_term_replacement` | `wrong, right, *, summary_path, srt_path, context, context_path=None, ...` | `TermReplacementResult` | Aplica localizar/substituir em `.md` e `.srt`, cria `.srt.orig` e atualiza `_context.json`. |
| `find_consolidatable_files` | `anchor_path: Path, srt_path: Path \| None = None` | `list[Path]` | Lista artefatos temporários/de backup existentes elegíveis para remoção. |
| `consolidate_outputs` | `anchor_path: Path, srt_path: Path \| None = None` | `list[Path]` | Exclui artefatos temporários/de backup preservando `.md`, `_metadata.json` e `.srt`. |
