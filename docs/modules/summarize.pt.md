# Módulo: `src/clerk/summarize.py`

O módulo `summarize` orquestra guard rails de transcrição, detecção automática de modelos GPU, fragmentação inteligente por limites de sentenças, sumarização Map-Reduce em 3 estágios com reconciliação fonética de entidades, análise de seções, normalização de marcadores e limpeza do ciclo de vida do backend via [`src/clerk/backends/`](backends.md).

---

## 🎯 Propósito Arquitetural e Fluxo de Sumarização em 3 Estágios

```mermaid
flowchart TD
    A["Transcrição bruta (.srt ou texto)"] --> B["clean_srt_for_prompt() + is_meaningful_transcript()"]
    B -- "Vazio / Ruído" --> ERR["Lançar ValueError('transcript is empty')"]
    B -- Válido --> C{"words <= max_words_per_chunk (2000)?"}
    C -- Sim --> D["Passagem única build_summary_prompt() -> backend.generate()"]
    D --> N1["normalize_markdown_bullets()"]
    C -- Não --> E["split_transcript_smart()"]
    E --> F["Estágio 1 (Map): _process_chunks() -> parse_summary_sections()"]
    F --> G["Estágio 2 (Reduce): _consolidate_sections() + normalize_markdown_bullets()"]
    G --> H["Estágio 3 (Revisão): _extract_candidate_entities() + _review_consolidated_summary()"]
    N1 --> I["finally: backend.cleanup() (se cleanup_backend=True)"]
    H --> I
```

---

## 📋 Modos de Resumo e Estrutura de Seções

`get_summary_config(is_video: bool) -> SummaryConfig` retorna os cabeçalhos canônicos e o nome da seção primária:

| Modo | Constante de Config | Seção Primária | Seções Markdown Ordenadas | Arquivo de Saída |
|---|---|---|---|---|
| **Reunião / Ata** (`is_video=False`) | `MEETING_CONFIG` | `Contexto` | `## Contexto`, `## Pauta e discussões`, `## Decisões`, `## Encaminhamentos`, `## Pendências` | `<stem>_ata.md` |
| **Vídeo** (`is_video=True`) | `VIDEO_CONFIG` | `Resumo geral` | `## Resumo geral`, `## Principais tópicos`, `## Momentos importantes`, `## Conclusões ou mensagens finais` | `<stem>_resume.md` |

---

## 🛠️ Principais Métodos e Funções de Implementação

### Guard Rail e Seleção de Estratégia de Modelo
- **Curto-circuito para Ruído / Vazio**: `summarize_transcript()` limpa cabeçalhos SRT (`clean_srt_for_prompt`) e verifica `is_meaningful_transcript(transcript)` antes de fazer qualquer chamada ao LLM. Transcrições vazias, apenas de ruído ou alucinadas lançam `ValueError("transcript is empty")`.
- **Heurística de Autodetecção de Modelo GPU**: Mesmo quando `is_gpu_model=False`, `summarize_transcript()` verifica se `model_name.lower()` contém algum de `"llama3"`, `"qwen"`, `"gemma"`, `"gpu"`, `"cuda"`, `"4b"`, `"7b"` ou `"8b"`, promovendo automaticamente `is_gpu_model = True` para que `GpuPromptStrategy` seja usada.

---

### `split_transcript_smart(transcript: str, max_words: int = 2000) -> list[str]`
Divide transcrições longas sem cortar sentenças, orações ou palavras ao meio (também acessível pelo alias `split_transcript_by_words`):
1. Limpa metadados SRT via `clean_srt_for_prompt` e divide linhas nos limites de sentença (`(?<=[.!?])\s+`).
2. Acumula unidades em chunks de até `max_words` (`DEFAULT_MAX_WORDS_PER_CHUNK = 2000`).
3. Se uma única unidade exceder `max_words`, divide na pontuação de oração (`(?<=[,;:])\s+`), recorrendo ao corte por palavra se uma única oração ainda exceder `max_words`.

---

### Estágio 3 · Reconciliação Fonética de Entidades (`_extract_candidate_entities` e `_review_consolidated_summary`)
Para transcrições com múltiplos chunks, após Map (`_process_chunks`) e Reduce (`_consolidate_sections`), `summarize_transcript()` executa uma terceira passagem de LLM para corrigir desvios ortográficos do ASR em nomes e títulos:
1. **`_extract_candidate_entities(text)`**: Remove prefixos de marcador/locutor no início da linha, extrai nomes capitalizados e títulos no meio das frases (ex.: `Professor(a) ...`, `Dr(a). ...` ou nomes compostos capitalizados `>= 4` caracteres) em `{transcript}\n{draft}` e os formata em ordem alfabética com contagem de frequência (`- João Silva (4x)`).
2. **`_review_consolidated_summary(...)`**: Chama `prompt_strategy.build_review_prompt(...)` (passando `candidates or draft` dentro de `<<<DRAFT>>>` mais `<<<MEETING_CONTEXT>>>` opcional), analisa linhas `variante -> nome_canônico` (ignorando `NONE` e variantes idênticas ou curtas `< 3` caracteres) e aplica substituição regex por palavra inteira sem distinção de maiúsculas/minúsculas (`\b...\b`) em todo o rascunho consolidado.

---

### Formatação de Marcadores e Filtragem de Seções Vazias
- **`normalize_markdown_bullets(text: str) -> str`**: Converte marcadores iniciais `- `, `+ ` ou numerados (`1. `) fora de cabeçalhos `#` para `* ` visando consistência na formatação da Ata.
- **`format_empty_fallback(section: str, primary_section: str) -> str`**: Retorna `* Nenhum <section> registrado.` para a seção primária (`Contexto` / `Resumo geral`), ou `* Nenhuma registrada.` para todas as demais seções.
- **`parse_summary_sections(summary: str, is_video: bool = False) -> dict[str, list[str]]`**: Analisa cabeçalhos de seção e filtra frases genéricas comuns de seção vazia (`"nenhuma registrada"`, `"nenhum contexto"`, `"não foram registradas decisões"`, `"sem pendências formais"`, `"none registered"`, `"no summary"`, etc.) para que textos de placeholder nunca sejam tratados como itens reais durante a consolidação do Estágio 2.

---

### Comunicação com Backend e Ciclo de Vida (`_call_ollama_generate`, `unload_ollama_model`)
- `summarize_transcript()` resolve `active_backend = backend or get_backend("ollama", model_name=model_name, base_url=base_url, timeout_seconds=timeout_seconds)` (veja [`backends.md`](backends.md)) e sempre chama `active_backend.cleanup()` em `finally:` quando `cleanup_backend=True`.
- `_call_ollama_generate(prompt, model_name, base_url, timeout_seconds)` é um wrapper fino de compatibilidade em torno de `OllamaBackend(...).generate(prompt)`.
- `unload_ollama_model(model_name, base_url, timeout_seconds=10.0)` delega para `OllamaBackend(...).cleanup()` para enviar `"keep_alive": 0` e fechar o cliente HTTP.

---

## 📖 Referência da API Pública

| Função / Símbolo | Parâmetros de Entrada | Tipo de Retorno | Descrição |
|---|---|---|---|
| `get_summary_config` | `is_video: bool` | `SummaryConfig` | Retorna as definições de seção `VIDEO_CONFIG` ou `MEETING_CONFIG`. |
| `split_transcript_smart` | `transcript: str, max_words: int = 2000` | `list[str]` | Divisor de transcrição sensível a limites (alias `split_transcript_by_words`). |
| `parse_summary_sections` | `summary: str, is_video: bool = False` | `dict[str, list[str]]` | Analisa marcadores de seções Markdown filtrando textos genéricos de seção vazia. |
| `normalize_markdown_bullets` | `text: str` | `str` | Normaliza marcadores `-`, `+` e listas numeradas para `* ` fora de cabeçalhos. |
| `format_empty_fallback` | `section: str, primary_section: str` | `str` | Formata o marcador padrão de fallback para seção vazia em português. |
| `unload_ollama_model` | `model_name, base_url, timeout_seconds=10.0` | `None` | Descarrega o modelo da VRAM/RAM do Ollama (`keep_alive: 0`). |
| `summarize_transcript` | `transcript, model_name=DEFAULT_LLM_MODEL, base_url=None, timeout_seconds=300.0, max_words_per_chunk=2000, language="pt", is_video=False, is_gpu_model=False, custom_prompt=None, custom_consolidation_prompt=None, backend=None, progress_callback=None, meeting_context=None, cleanup_backend=True` | `str` | Ponto de entrada principal para sumarização de transcrição em passagem única ou Map-Reduce em 3 estágios. |
