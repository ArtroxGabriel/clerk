# Módulos: `src/clerk/interactive.py`, `rust/src/tui/` e `src/clerk/srt_search.py`

> **Fluxo Principal**: O refinamento interativo de Ata é iniciado diretamente via `-i` / `--interactive` (`uv run clerk <target> -i`) ou passando qualquer alvo `.md` (`uv run clerk <file>_ata.md`).

Estes módulos alimentam a **TUI nativa em Rust (`ratatui` + `crossterm`) em tela cheia do Clerk** (`clerk._core.run_tui`) e o fluxo de refinamento fundamentado em `.srt`. Em vez de reescritas frágeis via chat livre, o modo interativo combina **operações 100% determinísticas** (localizar/substituir termos e persistência de contexto em [`context.py`](context.md), além de busca SRT nativa em Rust e diffs com destaque inline por palavra) com **refinamento por LLM restrito a uma única seção** e **resumo completo regenerado** usando o mesmo backend local do Ollama.

---

## 🔄 Sequência de Refinamento Restrito a Uma Única Seção (`r`)

```mermaid
sequenceDiagram
    autonumber
    actor User as "Usuário"
    participant TUI as "TUI ratatui (rust/src/tui/)"
    participant INT as "interactive.py"
    participant SRT as "srt_search.py"
    participant LLM as "OllamaBackend"

    User->>TUI: Pressionar "r" e selecionar seção + instrução
    TUI->>TUI: Definir _busy = True e iniciar @work(thread=True)
    TUI->>INT: refine_single_section(section, instruction, current_ata, ...)
    INT->>SRT: search_srt_file(srt_path, extract_search_keywords(instruction))
    SRT-->>INT: Trechos SrtMatchWindow com timestamps
    INT->>INT: build_section_refinement_prompt() (regras modelo pequeno vs GPU)
    INT->>LLM: backend.generate(prompt)
    LLM-->>INT: Linhas de marcadores atualizadas
    INT->>INT: _parse_bullet_lines() e replace_ata_section()
    INT-->>TUI: SectionRefinementResult
    TUI->>User: Abrir DiffConfirmModal (Aceitar e Salvar / Descartar)
    User-->>TUI: Aceitar e Salvar
    TUI->>TUI: Empilhar UndoSnapshot e gravar .md atualizado
```

---

## 🎯 Visão Geral da Arquitetura

- **Sidecar de Contexto e Correção de Termos ([`src/clerk/context.py`](context.md))**:
  - `apply_term_replacement()` oferece suporte a `case_sensitive: bool = False`, `whole_word: bool = True` e `use_regex: bool = False` tanto em `<stem>_ata.md` quanto no `.srt` complementar.
  - Salva um backup único `<srt_name>.orig` na primeira modificação do SRT.
  - Quando `ata_matches > 0 or srt_matches > 0` e `use_regex=False`, registra `context.replacements[wrong] = right`, adiciona `right` a `context.glossary` se estiver ausente e salva `<stem>_context.json`.
  - Veja [`context.md`](context.md) para o schema completo de `MeetingContext`, regras de mesclagem e política de `--consolidate`.
- **Refinamento Restrito a Uma Única Seção (`interactive.py:refine_single_section`)**:
  - Extrai palavras-chave de busca (`extract_search_keywords()`), consulta o `.srt` complementar (`search_srt_file()`) e constrói um prompt estritamente delimitado (`build_section_refinement_prompt()`) contendo `<<<MEETING_CONTEXT>>>`, `<<<CURRENT_SECTION>>>`, `<<<SRT_EXCERPTS>>>` opcional e `<<<INSTRUCTION>>>`.
  - Adapta as instruções do prompt via `is_small_cpu_model(model_name, is_gpu)` (detecta modelos pequenos de CPU quando `is_gpu=False` e nenhum de `llama3`, `qwen`, `gemma`, `gpu`, `cuda`, `4b`, `7b`, `8b`, `14b`, `32b` corresponde).
  - Analisa a saída em marcadores (`_parse_bullet_lines()`) e encaixa **apenas** a seção selecionada de volta via `replace_ata_section()`, garantindo que seções não tocadas não possam ser descartadas ou alteradas.
- **TUI Nativa em Rust em Tela Cheia (`rust/src/tui/` via `clerk._core.run_tui`)**:
  - Requer um TTY interativo ativo (`sys.stdin.isatty() and sys.stdout.isatty()`); caso contrário, `run_interactive_session()` lança `RuntimeError`.
  - Renderiza em modo raw com tela alternativa via `crossterm` com um `TerminalGuard` RAII que garante a restauração do terminal na saída ou em pânico, e destaca palavras alteradas inline em diffs unificados (`similar::TextDiff::from_words`).
  - Executa chamadas ao LLM (`refine_single_section`, `regenerate_ata_with_context`) em threads de worker em segundo plano (`@work(thread=True)`) protegidas por uma trava de instância `_busy` para que mutações concorrentes fiquem bloqueadas enquanto uma requisição de inferência está em andamento.
  - `UndoSnapshot` captura `(ata_text, srt_text, description, context_data)` para que pressionar `u` restaure `.md`, `.srt` (se modificado) e `<stem>_context.json` (se modificado).
  - `run_interactive_session()` garante que `active_backend.cleanup()` seja executado em `finally:` ao sair.

---

## 🔍 Ordem de Descoberta do `.srt` Complementar (`resolve_companion_srt`)

Ao abrir um resumo `.md` existente (ou executar o pós-pipeline do `cli.py` sem um `--srt` explícito), `resolve_companion_srt(summary_path, explicit_srt=None)` resolve o `.srt` complementar exatamente nesta ordem:

| Prioridade | Origem Verificada | Observações |
|---|---|---|
| 1 | `explicit_srt` (`--srt`) | Retornado imediatamente se fornecido e existente em disco. |
| 2 | `<base_stem>_metadata.json` -> `output_files.transcript_path` | Remove `_ata` / `_resume` de `summary_path.stem` e verifica o caminho de transcrição registrado se ele existir. |
| 3 | `<parent>/<base_stem>_transcript.srt` | Convenção padrão de nomenclatura de transcrições do clerk. |
| 4 | `<parent>/<base_stem>.srt` | Fallback pelo stem simples; se nenhum existir, registra um aviso e retorna `None` (modo somente Ata). |

---

## 🔍 Motor de Busca SRT (`src/clerk/srt_search.py`)

1. **Extração de Palavras-Chave (`extract_search_keywords(user_message, max_keywords=8)`)**: Tokeniza palavras com `>= 3` caracteres, descarta `STOPWORDS` em português/inglês (ex.: `que`, `sobre`, `adicione`, `falou`, `the`, `for`) e prioriza tokens capitalizados/numéricos antes de termos comuns até `max_keywords`.
2. **Busca por Número de Linha (`find_matching_lines(srt_path, pattern)`)**: Executa busca regex case-insensitive nativa em Rust em passagem única (`clerk._core` / `rust/src/srt.rs`), recorrendo automaticamente à correspondência literal escapada para padrões regex inválidos.
3. **Análise de Blocos e Janelamento (`parse_srt_blocks`, `search_srt_file`)**: Analisa blocos `.srt` em objetos `SrtBlock` indexados por linha, expande cada ocorrência por `±window` blocos vizinhos (`window=1`), mescla intervalos sobrepostos/adjacentes, ordena janelas por frequência dos termos buscados e retorna até `max_results=6` citações `SrtMatchWindow` (`[HH:MM:SS -> HH:MM:SS] text`).

---

## 🪟 Telas Modais da TUI (`rust/src/tui/`)

| Classe Modal | Tecla de Gatilho | Tipo de Retorno | Finalidade |
|---|---|---|---|
| `FixTermModal` | `f` | `TermReplacementRequest \| None` | Localizar e Substituir determinístico em `.md` e `.srt` com caixas **Diferenciar Maiúsculas (`Aa`)**, **Palavra Inteira (`\b`)** e **Regex (`.*`)** + prévia ao vivo das ocorrências. |
| `ContextModal` | `c` | `MeetingContext \| None` | Editar `participants`, `background` e `glossary`; persiste imediatamente em `<stem>_context.json`. |
| `RefineSectionModal` | `r` | `tuple[str, str] \| None` | Escolher uma única seção da Ata/Vídeo e inserir uma instrução de refinamento. |
| `DiffConfirmModal` | `r`, `R`, `d` | `bool` | Exibe diff unificado colorido com rolagem estilo Vim (`j`/`k`/`Ctrl+d`/`Ctrl+u`/`g`/`G`). Usa **Accept & Save / Discard** para propostas do LLM ou **Close** para o diff da sessão (`d`). |
| `SearchSrtModal` | `s` / `/` | `None` | Busca interativa nativa em Rust (`clerk._core`) no `.srt` complementar com citações com timestamps roláveis no estilo Vim. |
| `ConsolidateModal` | `C` | `bool` | Lista arquivos temporários/backup removíveis com tamanhos e total de bytes liberados antes de excluí-los. |

---

## ⌨️ Atalhos de Teclado da TUI

| Tecla | Ação | Funciona sem `.srt`? |
|---|---|---|
| `j` / `k` / `Ctrl+d` / `Ctrl+u` / `g` / `G` | Rolagem compatível com Vim (linha, meia página, topo/fim) | Sim |
| `f` | Localizar e Substituir determinístico com opções de Maiúsculas/Minúsculas, Palavra Inteira e Regex + prévia ao vivo | Sim (atualiza `.md` e contexto) |
| `c` | Editar participantes, histórico da reunião e glossário | Sim |
| `C` | Consolidar saídas — remover `.wav`, `.srt.orig` e `_context.json` após confirmação | Sim |
| `r` | Refinamento por LLM restrito a uma única seção com confirmação por diff | Sim (usa seção + contexto) |
| `R` | Regenerar a Ata completa a partir do `.srt` + contexto atualizado com confirmação por diff | Requer `.srt` |
| `s` / `/` | Buscar na transcrição SRT via motor nativo em Rust (`clerk._core`) | Requer `.srt` |
| `d` | Visualizar diff unificado de todas as alterações desde o início da sessão | Sim |
| `u` | Desfazer última alteração (restaura `.md`, `.srt` e `_context.json` quando aplicável) | Sim |
| `q` | Sair da TUI e descarregar modelo do Ollama (`cleanup()`) | Sim |

---

## 📖 Referência da API Pública

### `src/clerk/interactive.py`

| Símbolo | Parâmetros Principais | Tipo de Retorno | Descrição |
|---|---|---|---|
| `SectionRefinementResult` | `section_name, updated_ata, changed, srt_matches=()` | `SectionRefinementResult` | Resultado imutável de `refine_single_section()`. |
| `is_small_cpu_model` | `model_name: str, is_gpu: bool = False` | `bool` | Retorna `True` para modelos LLM pequenos de nível CPU sem indícios de nível GPU. |
| `resolve_companion_srt` | `summary_path: Path, explicit_srt: Path \| None = None` | `Path \| None` | Descobre o `.srt` complementar via flag explícita, `_metadata.json` ou convenções de nome de arquivo. |
| `replace_ata_section` | `current_ata, section_name, new_bullets, is_video=False` | `str` | Substitui apenas `section_name` preservando todas as demais seções. |
| `build_section_refinement_prompt` | `section_name, current_bullets, instruction, *, language, context_block=None, srt_matches=None, is_small_model=False` | `str` | Constrói prompt delimitado com `<<<MEETING_CONTEXT>>>`, `<<<CURRENT_SECTION>>>`, `<<<SRT_EXCERPTS>>>` e `<<<INSTRUCTION>>>`. |
| `refine_single_section` | `section_name, instruction, current_ata, *, srt_path, context, backend, language="pt", is_video=False, is_gpu=False, llm_model=DEFAULT_LLM_MODEL` | `SectionRefinementResult` | Busca no SRT, gera marcadores refinados para uma seção e os encaixa de volta na Ata. |
| `regenerate_ata_with_context` | `srt_path, context, *, llm_model=DEFAULT_LLM_MODEL, language="pt", is_video=False, is_gpu=False, backend=None` | `str` | Reexecuta `summarize_transcript()` completo usando o SRT e o `MeetingContext` atualizados. |
| `build_unified_diff` | `old_text: str, new_text: str, filename: str = "ata.md"` | `str` | Gera diff unificado entre a versão atual e a proposta da Ata. |
| `run_interactive_session` | `summary_path, srt_path, llm_model=DEFAULT_LLM_MODEL, language="pt", is_video=False, is_gpu=False, backend=None, initial_context=None` | `None` | Mescla o contexto, verifica o TTY, conecta callbacks ao `clerk._core.run_tui` e limpa o backend. |

### `src/clerk/srt_search.py`

| Símbolo | Parâmetros Principais | Tipo de Retorno | Descrição |
|---|---|---|---|
| `SrtBlock` | `index, start_time, end_time, start_line, end_line, text` | `SrtBlock` | Bloco de legenda analisado com limites de linha no arquivo indexados a partir de 1. |
| `SrtMatchWindow` | `start_time, end_time, text, matched_indices` | `SrtMatchWindow` | Janela de legenda mesclada com `format_citation()` (`[HH:MM:SS -> HH:MM:SS] text`). |
| `parse_srt_blocks` | `srt_content: str` | `list[SrtBlock]` | Analisa texto `.srt` bruto em objetos `SrtBlock`. |
| `find_matching_lines` | `srt_path: Path, pattern: str` | `set[int]` | Encontra números de linha correspondentes (base 1) usando o motor nativo em Rust (`clerk._core`). |
| `search_srt_file` | `srt_path: Path, query: str, *, window: int = 1, max_results: int = 6` | `list[SrtMatchWindow]` | Busca no SRT e retorna as janelas de contexto mescladas mais relevantes. |
| `extract_search_keywords` | `user_message: str, max_keywords: int = 8` | `str` | Extrai palavras-chave de busca priorizadas filtrando `STOPWORDS`. |
