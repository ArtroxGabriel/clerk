# Módulo: `src/clerk/transcribe.py`

O módulo `transcribe` fornece transcrição Speech-to-Text (STT) com base no `faster-whisper` (`BatchedInferencePipeline`). Ele cuida do pré-carregamento de bibliotecas compartilhadas CUDA, fallback de permissão do cache do Hugging Face, adaptação de tipo de computação, filtragem por Detecção de Atividade de Voz (VAD), injeção de `hotwords`, acompanhamento via barra de progresso Rich, formatação de timestamps SRT e descarregamento explícito de VRAM do CTranslate2.

---

## 🎯 Propósito Arquitetural e Motor

`transcribe.py` interage com os backends C++ do CTranslate2 via `faster-whisper` para executar inferência ASR neural acelerada:

```mermaid
flowchart TD
    A["Áudio WAV normalizado (16kHz Mono)"] --> B{"device é CUDA?"}
    B -- Sim --> C["preload_cuda_libraries() e int8 -> int8_float16"]
    B -- Não --> D["_resolve_download_root() (verificação de cache HF)"]
    C --> D
    D --> E["WhisperModel e BatchedInferencePipeline"]
    E --> F["transcribe(vad_filter=True, batch_size=N, hotwords=...)"]
    F --> G["Barra de progresso Rich (ui.create_transcription_progress)"]
    G --> H["segments_to_srt()"]
    H --> I["Texto simples (em memória)"]
    H --> J["String SRT com timestamps"]
    H --> K["Dicionário de metadados do áudio"]
    F --> L["finally: unload_model(to_cpu=False), del e gc.collect()"]
```

---

## 🛠️ Principais Métodos e Funções de Implementação

### `format_timestamp(seconds: float) -> str`
Converte duração em ponto flutuante (segundos) para strings padrão de timestamp SRT (`HH:MM:SS,mmm`) usando divisores em milissegundos inline (`3_600_000`, `60_000`, `1000`):

```python
def format_timestamp(seconds: float) -> str:
    total_ms = round(seconds * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"
```

**Exemplo de Saída**:
`125.45` $\rightarrow$ `"00:02:05,450"`

---

### `segments_to_srt(segments: list) -> tuple[str, str]`
Processa objetos de segmento retornados pelo `faster-whisper`, filtrando linhas de texto vazias e gerando blocos SRT sequenciais indexados a partir de 1.

**Valor de Retorno**:
Retorna uma tupla em memória `(plain_text, srt_text)`:
- `plain_text`: String multilinhas com as frases faladas sem timestamps (mantida em memória e passada para a sumarização).
- `srt_text`: Documento de legenda SRT formatado (persistido em `<stem>_transcript.srt` por `pipeline.py`).

**Exemplo de Bloco SRT**:
```text
1
00:00:00,000 --> 00:00:02,500
Olá, bem-vindos à reunião de alinhamento.
```

---

### `preload_cuda_libraries() -> bool`
Pré-carrega bibliotecas de runtime NVIDIA CUDA empacotadas (`nvidia.cublas.lib` e `nvidia.cudnn.lib`) ao executar em CUDA:
- Adiciona cada diretório de pacote descoberto ao início de `LD_LIBRARY_PATH` caso ainda não esteja presente.
- Carrega todos os arquivos `*.so*` com `ctypes.CDLL(str(so_file), mode=ctypes.RTLD_GLOBAL)` para que o CTranslate2 resolva símbolos `libcublas` / `libcudnn` sem instalação global do CUDA toolkit no sistema.
- Retorna `True` se pelo menos uma biblioteca compartilhada foi carregada, e `False` caso contrário.

---

### `_resolve_download_root() -> str | None`
Determina se o diretório de cache de modelos do Hugging Face possui permissão de escrita antes de instanciar `WhisperModel`:
1. Verifica `HF_HOME` ou `HUGGINGFACE_HUB_CACHE`, usando `~/.cache/huggingface/hub` como padrão.
2. Tenta criar o diretório e tocar/remover `.permission_check`.
3. Se gravável, retorna `None` (deixando o `faster-whisper` usar seu cache padrão); em caso de `PermissionError` ou `OSError`, recorre a `<tempdir>/huggingface_cache` e retorna essa string de caminho.

---

### `transcribe_file(...)`
Ponto de entrada principal para transcrever um arquivo de áudio.

**Assinatura e Parâmetros**:
```python
def transcribe_file(
    audio_path: Path,
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    language: str | None = "pt",
    batch_size: int = DEFAULT_BATCH_SIZE,
    verbose: bool = False,
    log_progress: bool = True,
    hotwords: str | None = None,
) -> tuple[str, str, dict]
```

**Principais Recursos de Execução**:
1. **Validação de Arquivo e Argumentos**: Valida `audio_path.exists()` (`FileNotFoundError`) e `batch_size >= 1` (`ValueError`, `DEFAULT_BATCH_SIZE = 2`).
2. **Detecção Automática de Idioma**: Converte `language="auto"` (sem distinção entre maiúsculas e minúsculas) para `None`, permitindo que o `faster-whisper` detecte o idioma da fala automaticamente.
3. **Encaminhamento de Hotwords**: Remove espaços extras de `hotwords` e passa para `batched_model.transcribe(..., hotwords=clean_hotwords)` apenas quando não vazio.
4. **Filtragem VAD**: Habilita `vad_filter=True` com `word_timestamps=False` para ignorar trechos silenciosos e ruído de fundo.
5. **Barra de Progresso Rich**: Chama `batched_model.transcribe(..., log_progress=False)` e controla uma barra de progresso Rich estilizada via `ui.create_transcription_progress()`, atualizando `completed=min(segment.end, total_duration)` em relação a `info.duration_after_vad` (com fallback para `info.duration`, limitado a no mínimo `1.0`).
6. **Limpeza Explícita de VRAM (`finally:`)**: Chama `model.model.unload_model(to_cpu=False)` (quando disponível), remove `batched_model` e `model` com `del` e executa `gc.collect()` para que GPUs de 6GB recuperem VRAM antes de o Ollama carregar o modelo.

---

## ⚙️ Adaptação de Dispositivo e Tipo de Computação

| `device` Solicitado | `compute_type` Solicitado | `compute_type` Efetivo | Pré-carregar Libs CUDA? |
|---|---|---|---|
| `cuda` / `gpu` / `cuda:*` | `int8` | `int8_float16` | Sim (`preload_cuda_libraries()`) |
| `cuda` / `gpu` / `cuda:*` | `float16`, `int8_float16`, `float32`, etc. | Inalterado | Sim (`preload_cuda_libraries()`) |
| `cpu` / `auto` | `int8`, `float32`, `int8_float32`, `default` | Inalterado | Não |

---

## 📊 Schema do Dicionário de Metadados Retornado

| Chave | Tipo | Origem | Descrição |
|---|---|---|---|
| `language` | `str` | `info.language` | Código ISO do idioma detectado ou configurado (ex.: `"pt"`). |
| `language_probability` | `float` | `info.language_probability` | Pontuação de confiança do Whisper para `language` (`0.0`–`1.0`). |
| `duration` | `float` | `info.duration` | Duração total do áudio em segundos. |
| `duration_after_vad` | `float` | `info.duration_after_vad` | Duração de fala ativa após a Detecção de Atividade de Voz em segundos. |

---

## 📖 Referência da API Pública

| Função | Parâmetros de Entrada | Tipo de Retorno | Principais Exceções |
|---|---|---|---|
| `format_timestamp` | `seconds: float` | `str` | N/A |
| `segments_to_srt` | `segments: list` | `tuple[str, str]` | N/A |
| `preload_cuda_libraries` | Nenhum | `bool` | N/A |
| `transcribe_file` | `audio_path, model_name="small", device="cpu", compute_type="int8", language="pt", batch_size=2, verbose=False, log_progress=True, hotwords=None` | `tuple[str, str, dict]` | `FileNotFoundError`, `ValueError` (`batch_size < 1`), `RuntimeError` (`empty transcript`) |
