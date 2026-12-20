# Módulo: `src/clerk/audio.py`

O módulo `audio` gerencia dependências de binários externos (`ffmpeg`, `yt-dlp`), obtenção via caminho rápido de legendas do YouTube, extração de áudio do YouTube com títulos legíveis de vídeo e normalização de áudio para o formato PCM WAV mono em 16kHz.

---

## 🎯 Propósito Arquitetural

```mermaid
flowchart TD
    A["Fonte de entrada"] --> B{"É YouTube / URL?"}
    B -- Sim --> S{"--force ou --transcribe-only?"}
    S -- Não --> DSUB["download_youtube_subtitles()"]
    DSUB -->|".srt encontrado (Caminho rápido)"| SRT["Copiar para output_dir e pular Whisper"]
    DSUB -- "None (Indisponível)" --> C["extract_youtube_id()"]
    S -- Sim --> C
    C --> D["download_youtube_audio() via yt-dlp"]
    D --> E["Arquivo WAV temporário"]
    B -- Não --> F["Arquivo local de áudio / vídeo"]
    E --> G["extract_audio() via ffmpeg"]
    F --> G
    G --> H["Arquivo WAV mono 16kHz normalizado"]
```

---

## 🔀 Caminhos de Processamento do YouTube

Em `cli.py:_prepare_input_target()`, URLs do YouTube tentam primeiro o Caminho Rápido de Legendas, a menos que `--force` ou `--transcribe-only` esteja definido:

| Caminho | Função | Condição | Resultado |
|---|---|---|---|
| **Caminho Rápido de Legendas** | `download_youtube_subtitles()` | Alvo é URL e nem `--force` nem `--transcribe-only` estão ativos | Baixa `.srt` existente ou gerado automaticamente via `yt-dlp`; copia para `output_dir` e habilita `summarize_only=True` (pula `ffmpeg` e `faster-whisper`). |
| **Fallback de Download de Áudio** | `download_youtube_audio()` | Caminho rápido de legendas retorna `None`, ou `--force` / `--transcribe-only` está ativo | Baixa áudio WAV no diretório temporário do sistema via `yt-dlp`, depois executa `extract_audio()` e `transcribe_file()`. O arquivo temporário é removido no bloco `finally:` de `cli.py`. |

---

## 🛠️ Principais Métodos de Implementação e Constantes

### Constantes
```python
DEFAULT_SAMPLE_RATE = "16000"
DEFAULT_CHANNELS = "1"
DEFAULT_AUDIO_CODEC = "pcm_s16le"
```

---

### `ensure_binary(binary_name: str) -> None`
Verifica `shutil.which(binary_name)` e lança `RuntimeError(f"{binary_name} not found in PATH")` se ausente. Encapsulada por `ensure_ffmpeg()` e `ensure_yt_dlp()`.

---

### `extract_youtube_id(url: str) -> str | None`
Extrai identificadores padrão de 11 caracteres de vídeos do YouTube em diferentes formatos de URL usando expressões regulares:

```python
r"(?:v=|\/|embed\/|shorts\/)([a-zA-Z0-9_-]{11})"
```

**Formatos de URL Suportados**:
- `https://www.youtube.com/watch?v=bWZndc9ycII`
- `https://youtu.be/bWZndc9ycII`
- `https://www.youtube.com/embed/bWZndc9ycII`
- `https://www.youtube.com/shorts/bWZndc9ycII`

---

### `download_youtube_subtitles(url: str, language: str = "pt") -> Path | None`
Tenta baixar legendas incorporadas ou geradas automaticamente do YouTube (`.srt`) via `yt-dlp` sem baixar o fluxo de vídeo ou áudio. Chamada por `cli.py:_prepare_input_target()`, a menos que `--force` ou `--transcribe-only` esteja habilitado.

- **Resolução de Idioma**: Normaliza `language` (`"auto"` ou vazio assume `"pt"` como padrão). Solicita `"{lang}.*,{lang},en.*,en"` quando `lang != "en"`, ou `"en.*,en"` quando `lang == "en"`.
- **Flags do `yt-dlp`**: `--write-subs`, `--write-auto-subs`, `--sub-langs <sub_langs>`, `--sub-format srt`, `--convert-subs srt`, `--skip-download`, `--restrict-filenames`, `-o <work_dir>/yt_%(title)s.%(ext)s`.
- **Saída Temporária e Limpeza**: Usa um diretório de trabalho temporário isolado (`clerk_subs_*`), remove o código de idioma ao final do stem do `.srt` encontrado, move o primeiro arquivo `.srt` não vazio para `<tempdir>/<base_stem>_transcript.srt` e sempre remove `work_dir` no `finally:`. Retorna `None` se nenhum `.srt` não vazio for produzido ou se ocorrer algum erro.

---

### `download_youtube_audio(url: str) -> Path`
Baixa o áudio do YouTube para o diretório temporário do sistema (`tempfile.gettempdir()`) usando `yt-dlp -x --audio-format wav --restrict-filenames --print after_move:filepath -o <tempdir>/yt_%(title)s.%(ext)s <url>`:

1. Resolve o caminho de saída a partir da última linha não vazia impressa por `--print after_move:filepath`.
2. Recorre a `<tempdir>/yt_<id>.wav` (quando `extract_youtube_id(url)` tem sucesso) ou `<tempdir>/yt_<uuid8>.wav` (prefixo UUID de 8 hex) se a saída padrão não contiver um caminho existente.
3. Lança `RuntimeError` se o `yt-dlp` sair com código diferente de zero ou se o `.wav` baixado não puder ser localizado.

---

### `extract_audio(input_path: Path, output_path: Path) -> Path`
Executa o `ffmpeg` para extrair e normalizar fluxos de áudio para o formato PCM WAV mono 16kHz.

**Comando Executado**:
```bash
ffmpeg -y -i <input_path> -vn -acodec pcm_s16le -ar 16000 -ac 1 <output_path>
```

**Exceções**:
- `FileNotFoundError`: Lançada imediatamente se `input_path` não existir.
- `PermissionError`: Lançada quando `output_path.parent.mkdir(...)` falha ou o stderr do `ffmpeg` contém `"Permission denied"`.
- `RuntimeError`: Lançada se `ensure_ffmpeg()` falhar ou o `ffmpeg` sair com código de retorno diferente de zero.

---

## 📖 Referência da API Pública

| Função | Parâmetros de Entrada | Tipo de Retorno | Principais Exceções | Descrição |
|---|---|---|---|---|
| `ensure_binary` | `binary_name: str` | `None` | `RuntimeError` | Verifica se um binário existe no `PATH`. |
| `ensure_ffmpeg` | Nenhum | `None` | `RuntimeError` | Verifica se o binário `ffmpeg` existe no `PATH`. |
| `ensure_yt_dlp` | Nenhum | `None` | `RuntimeError` | Verifica se o binário `yt-dlp` existe no `PATH`. |
| `extract_youtube_id` | `url: str` | `str \| None` | N/A | Extrai o ID de 11 caracteres de um vídeo do YouTube. |
| `download_youtube_subtitles` | `url: str, language: str = "pt"` | `Path \| None` | `RuntimeError` (`yt-dlp` ausente) | Baixa legendas `.srt` para o diretório temporário, ou retorna `None` se indisponíveis. |
| `download_youtube_audio` | `url: str` | `Path` | `RuntimeError` | Baixa áudio do YouTube para WAV temporário via `yt-dlp`. |
| `extract_audio` | `input_path: Path, output_path: Path` | `Path` | `FileNotFoundError`, `PermissionError`, `RuntimeError` | Normaliza o arquivo de entrada para WAV mono 16kHz usando `ffmpeg`. |
