# Módulo: `src/clerk/ui.py`

O módulo `ui` centraliza todos os auxiliares de apresentação no terminal em Rich e Questionary: banners de inicialização, cartões de configuração resolvida, spinners de etapa ao vivo, barras de progresso do Whisper, relatórios do healthcheck da Etapa 0, cartões de status de conclusão do pipeline, pré-visualizações em Markdown, formatadores de SRT/diff e menus interativos de recuperação de erros.

---

## 🛠️ Detalhes Principais de Implementação

- **Consoles Singleton**: `get_console()` e `get_err_console()` retornam instâncias singleton compartilhadas de `rich.console.Console(highlight=False)` para `stdout` e `stderr`.
- **Formatação de Tempo em Centésimos de Segundo (`format_time_hhmmssmm`)**: Converte segundos em ponto flutuante para `hh:mm:ss:cs` (`00:02:05:45`) para tabelas de status do pipeline e cronômetros de conclusão de etapas.
- **Exibição do Healthcheck da Etapa 0 (`render_healthcheck_report`)**: Imprime uma única linha verde com marca de seleção quando todas as verificações passam sem avisos (e `verbose=False`); renderiza um painel de tabela detalhado em Rich quando alguma verificação falha, emite aviso ou `--verbose` está habilitado.
- **Dica de Recuperação para Biblioteca CUDA Ausente**: Dentro de `prompt_recovery_menu()`, se `"libcublas"` aparecer na mensagem de exceção, `ui.py` imprime um painel amarelo com a dica sugerindo `uv sync --extra cuda` antes de exibir as opções de recuperação do Questionary (ou retornando `retry=False` em ambientes não-TTY).

---

## 📖 Referência de Funções de UI

| Função | Parâmetros Principais | Tipo de Retorno | Propósito |
|---|---|---|---|
| `get_console` | Nenhum | `Console` | Retorna o singleton `Console` do Rich compartilhado para `stdout`. |
| `get_err_console` | Nenhum | `Console` | Retorna o singleton `Console` do Rich compartilhado para `stderr`. |
| `format_time_hhmmssmm` | `seconds: float` | `str` | Formata durações como `hh:mm:ss:cs` (alias `_format_time_hhmmssmm`). |
| `render_startup_banner` | `target, preset, whisper_model, llm_model, device, console=None` | `None` | Imprime o painel do banner de inicialização do `clerk v3.0.0`. |
| `render_config_panel` | `cfg: ResolvedConfig, console=None` | `None` | Exibe todas as opções de configuração resolvidas quando `--verbose` está definido. |
| `render_healthcheck_report` | `report: HealthCheckReport, elapsed_seconds=None, verbose=False, console=None` | `None` | Imprime saída concisa ou detalhada da verificação prévia da Etapa 0. |
| `create_transcription_progress` | `console=None` | `Progress` | Constrói a barra estilizada `Progress` do Rich consumida por `transcribe.py`. |
| `step_spinner` | `status_text: str, console=None` | `Generator[Callable[[str], None]]` | Gerenciador de contexto que exibe um spinner Rich animado com atualizações de status. |
| `print_step_complete` | `message: str, elapsed=None, console=None` | `None` | Imprime uma linha verde com marca de seleção e tempo decorrido formatado opcional. |
| `render_status_summary` | `transcript_path, summary_path, output_dir, metadata, verbose=False, console=None` | `None` | Renderiza o cartão de conclusão (caminhos, modelos, tempos, idioma, duração, contagens de palavras). |
| `render_markdown_preview` | `markdown_content: str, title="Generated Summary", console=None` | `None` | Renderiza o resumo Markdown gerado dentro de um painel ciano do Rich. |
| `prompt_recovery_menu` | `error, current_llm, current_whisper, current_compute, current_device, is_interactive=None, console=None` | `tuple[str, str, str, str, bool]` | Mostra painel de erro (+ dica `libcublas` se aplicável) e menu de recuperação Questionary; seguro para ambientes não-TTY. |
| `render_srt_search_results` | `query: str, matches: list[SrtMatchWindow], console=None` | `None` | Renderiza ocorrências de busca SRT com timestamps em um painel verde/amarelo do Rich. |
| `render_ata_diff` | `old_ata: str, new_ata: str, title="Proposed Ata Changes", console=None` | `None` | Renderiza um diff unificado colorido entre o Markdown atual e o proposto da Ata. |
