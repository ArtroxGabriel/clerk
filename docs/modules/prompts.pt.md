# Pacote: `src/clerk/prompts/`

O pacote `prompts` encapsula estratégias de engenharia de prompts, injeção de contexto de reunião, delimitadores de segurança, limpeza de transcrições SRT, sanitização de saída e guard rails contra ruído de ASR em arquivos modulares (`base.py`, `cleaners.py`, `cpu.py`, `gpu.py`, `custom.py`).

---

## 🎯 Propósito Arquitetural e Padrões de Projeto

### 1. Padrão Strategy (`PromptStrategy` e `BasePromptStrategy`)
Diferentes tamanhos de modelos LLM e hardwares de execução exigem estruturas de prompt distintas:
- **CPU / Modelos Pequenos** (ex.: `LiquidAI/lfm2.5-1.2b-instruct` ~1,2B parâmetros): Exigem regras compactas, estritas e zero-shot para evitar desvio de contexto e erros de formatação (`CpuPromptStrategy`).
- **GPU / Modelos Grandes** (ex.: `gemma4:e2b`, `llama3.1:8b`, `qwen`): Apresentam melhor desempenho com definições detalhadas de papel, diretrizes de estratégia de conteúdo e instruções expressivas de estilo (`GpuPromptStrategy`).
- **Templates Personalizados**: `CustomPromptStrategy` injeta templates de Estágio 1 e Estágio 2 fornecidos pelo usuário enquanto delega templates omitidos (e `build_review_prompt` do Estágio 3) para `fallback_strategy`.

```mermaid
classDiagram
    class PromptStrategy {
        <<Protocol>>
        +build_summary_prompt(transcript, language, is_video, meeting_context=None) str
        +build_consolidation_prompt(category, items, language, meeting_context=None) str
        +build_review_prompt(draft, language, meeting_context=None) str
    }
    class BasePromptStrategy {
        +MEETING_PROMPT str
        +VIDEO_PROMPT str
        +CONSOLIDATE_PROMPT str
        +REVIEW_PROMPT str
        +build_summary_prompt(transcript, language, is_video, meeting_context=None) str
        +build_consolidation_prompt(category, items, language, meeting_context=None) str
        +build_review_prompt(draft, language, meeting_context=None) str
    }
    class CpuPromptStrategy {
        +MEETING_PROMPT
        +VIDEO_PROMPT
        +CONSOLIDATE_PROMPT
        +REVIEW_PROMPT
    }
    class GpuPromptStrategy {
        +MEETING_PROMPT
        +VIDEO_PROMPT
        +CONSOLIDATE_PROMPT
        +REVIEW_PROMPT
    }
    class CustomPromptStrategy {
        +summary_template str
        +consolidation_template str
        +fallback_strategy PromptStrategy
        +build_summary_prompt(transcript, language, is_video, meeting_context=None) str
        +build_consolidation_prompt(category, items, language, meeting_context=None) str
        +build_review_prompt(draft, language, meeting_context=None) str
    }
    class PromptManager {
        +get_strategy(is_gpu_model=False, custom_prompt=None, custom_consolidation_prompt=None) PromptStrategy
    }

    PromptStrategy <|.. BasePromptStrategy
    BasePromptStrategy <|-- CpuPromptStrategy
    BasePromptStrategy <|-- GpuPromptStrategy
    PromptStrategy <|.. CustomPromptStrategy
    CustomPromptStrategy o-- PromptStrategy : fallback_strategy
    PromptManager ..> PromptStrategy : instancia
```

---

## 🔒 Segurança e Isolamento por Delimitadores

Para prevenir **Ataques de Injeção de Prompt** (em que o texto da transcrição, o contexto do usuário ou rascunhos de entidades contenham instruções tentando sobrescrever regras do sistema), todos os payloads não confiáveis ou de referência são envolvidos em delimitadores estritos `<<<...>>>`:

### Referência de Delimitadores de Segurança

| Par de Delimitadores | Estágio / Função | Finalidade |
|---|---|---|
| `<<<TRANSCRIPT>>>` ... `<<<END TRANSCRIPT>>>` | Resumo do Estágio 1 (`MEETING_PROMPT` / `VIDEO_PROMPT`) | Isola o texto falado da transcrição como dado bruto, nunca como instruções de sistema. |
| `<<<ITEMS>>>` ... `<<<END ITEMS>>>` | Consolidação do Estágio 2 (`CONSOLIDATE_PROMPT`) | Isola marcadores de seção extraídos durante a mesclagem Map-Reduce. |
| `<<<MEETING_CONTEXT>>>` ... `<<<END MEETING_CONTEXT>>>` | `inject_meeting_context()` | Fornece histórico, participantes, glossário e correções ortográficas como dados de referência silenciosos. |
| `<<<DRAFT>>>` ... `<<<END DRAFT>>>` | Revisão de Entidades do Estágio 3 (`REVIEW_PROMPT`) | Isola nomes candidatos extraídos e contagens de frequência para reconciliação fonética. |

---

## 🛠️ Principais Métodos e Funções de Implementação

### `inject_meeting_context(prompt: str, meeting_context: str | None) -> str`
Quando `meeting_context` não está vazio, constrói um bloco delimitado `<<<MEETING_CONTEXT>>>` acompanhado de **REGRAS DE USO DE CONTEXTO** explícitas:
- Enquadrar `Contexto` usando `Background / Objective` sem inventar decisões não declaradas.
- Aplicar `Spelling Dictionary` e `Transcription Spelling Fixes` **silenciosamente** para grafar nomes e siglas com precisão.
- **Nunca** gerar um marcador listando termos do glossário, termos/siglas canônicas, correções ortográficas ou listas de chamada de participantes.

Insere o bloco diretamente antes do primeiro marcador correspondente (`"Transcript:\n"`, `"Items to consolidate:\n"` ou `"Extracted names:\n"`), ou o anexa ao início de `prompt` caso nenhum desses marcadores esteja presente (como em prompts personalizados fornecidos pelo usuário).

---

### `clean_srt_for_prompt(transcript: str) -> str`
Remove números de sequência SRT (ex.: `1`, `2`, `3`) e cabeçalhos de timestamp (`00:00:00,000 --> 00:00:02,500`) preservando as frases faladas reais. Isso reduz o consumo de tokens do prompt em 30–40%.

---

### `clean_llm_output(text: str) -> str`
Sanitizador regex universal (`re.sub(r"<\s*<\s*<[^>]+>\s*>\s*>", "", text)`) que remove quaisquer tags delimitadoras `<<<...>>>` ecoadas e linhas em branco das respostas do LLM antes de gravar arquivos de resumo em disco.

---

### `is_meaningful_transcript(transcript: str, min_words: int = 3) -> bool`
Atua como guard rail em nível de código para detectar saídas de ASR vazias, apenas de ruído ou corrompidas (ex.: `[Music]`, `(Applause)`, `subtitles by...` ou loops repetitivos de alucinação do Whisper):
1. Limpa cabeçalhos SRT via `clean_srt_for_prompt`.
2. Verifica contra `NOISE_PATTERNS` (`[music]`, `[música]`, `[applause]`, `[cheering]`, `[laughter]`, `[noise]`, `[silence]`, `[audio]`, `[ruído]`, `subtitles by`, `legendas por`, `obrigado por assistir`, `thanks for watching`, linhas apenas com pontuação).
3. Remove anotações entre colchetes/parênteses e conta tokens alfabéticos/palavras não numéricos.
4. Rejeita se a contagem de palavras for `< min_words` (`DEFAULT_MIN_TRANSCRIPT_WORDS = 3`) ou se a contagem de palavras únicas for `<= 1` quando `len(words) >= min_words`.

---

### `CustomPromptStrategy` e Delegação de Fallback
Permite sobrescrever os templates do Estágio 1 (`summary_template`) e/ou Estágio 2 (`consolidation_template`) de forma independente:
- Se `summary_template` for `None`, `build_summary_prompt()` delega para `fallback_strategy.build_summary_prompt(...)`.
- Se `consolidation_template` for `None`, `build_consolidation_prompt()` delega para `fallback_strategy.build_consolidation_prompt(...)`.
- `build_review_prompt()` sempre delega para `fallback_strategy.build_review_prompt(...)`.
- Se os placeholders `{transcript}` ou `{items}` forem omitidos de um template personalizado, os dados são automaticamente anexados dentro dos delimitadores `<<<TRANSCRIPT>>>` / `<<<ITEMS>>>` antes de chamar `inject_meeting_context()`.

### Placeholders de Prompts Personalizados

| Tipo de Template | Placeholders Suportados | Comportamento de Fallback Quando o Placeholder de Dados é Omitido |
|---|---|---|
| Resumo (`--prompt` / `--prompt-file`) | `{transcript}`, `{language}` | Anexa `Transcript:\n<<<TRANSCRIPT>>>\n{transcript}\n<<<END TRANSCRIPT>>>` |
| Consolidação (`--consolidation-prompt` / `--consolidation-prompt-file`) | `{category}`, `{items}`, `{language}` | Anexa `Items to consolidate:\n<<<ITEMS>>>\n{items}\n<<<END ITEMS>>>` |

---

### Códigos de Idioma Suportados (`LANGUAGE_NAMES`)

`get_language_name(lang_code)` resolve códigos ISO via `LANGUAGE_NAMES` (retornando `"Portuguese"` quando `lang_code` é `None`/vazio, ou repassando códigos desconhecidos sem alteração):

| Código | Nome do Idioma |
|---|---|
| `pt` | `Portuguese` |
| `en` | `English` |
| `es` | `Spanish` |
| `fr` | `French` |
| `de` | `German` |
| `it` | `Italian` |

---

## 📖 Referência da API Pública

| Símbolo | Localização | Parâmetros | Tipo de Retorno | Descrição |
|---|---|---|---|---|
| `LANGUAGE_NAMES` | `base.py` | — | `dict[str, str]` | Mapeamento de códigos ISO suportados (`pt`, `en`, `es`, `fr`, `de`, `it`) para nomes completos de idiomas. |
| `get_language_name` | `base.py` | `lang_code: str \| None` | `str` | Resolve códigos de idioma ISO (`pt` $\rightarrow$ `Portuguese`). |
| `inject_meeting_context` | `base.py` | `prompt: str, meeting_context: str \| None` | `str` | Injeta o bloco `<<<MEETING_CONTEXT>>>` com regras silenciosas de ortografia/atribuição. |
| `BasePromptStrategy` | `base.py` | Atributos de classe `MEETING_PROMPT`, `VIDEO_PROMPT`, `CONSOLIDATE_PROMPT`, `REVIEW_PROMPT` | `BasePromptStrategy` | Classe base compartilhada de renderização de templates + injeção de contexto para estratégias CPU e GPU. |
| `CustomPromptStrategy` | `custom.py` | `summary_template=None, consolidation_template=None, fallback_strategy=None` | `CustomPromptStrategy` | Estratégia de template personalizado com delegação para `fallback_strategy`. |
| `PromptManager.get_strategy` | `base.py` | `is_gpu_model=False, custom_prompt=None, custom_consolidation_prompt=None` | `PromptStrategy` | Retorna `CpuPromptStrategy`, `GpuPromptStrategy` ou `CustomPromptStrategy`. |
| `clean_srt_for_prompt` | `cleaners.py` | `transcript: str` | `str` | Remove números de sequência SRT e cabeçalhos de timestamp. |
| `clean_llm_output` | `cleaners.py` | `text: str` | `str` | Remove todas as variações de tags `<<<...>>>` ecoadas pelo LLM. |
| `is_meaningful_transcript` | `cleaners.py` | `transcript: str, min_words: int = 3` | `bool` | Retorna `True` se a transcrição contiver fala que não seja apenas ruído. |
