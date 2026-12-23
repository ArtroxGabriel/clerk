from __future__ import annotations

import logging
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import typer
from rich.logging import RichHandler

from . import __version__
from .audio import download_youtube_audio, download_youtube_subtitles
from .config import (
    EXIT_ERROR,
    EXIT_INTERRUPTED,
    EXIT_SUCCESS,
    GPU_PRESETS,
    PRESETS,
    VALID_COMPUTE_TYPES,
    VALID_DEVICES,
    ResolvedConfig,
    is_gpu_available,
    resolve_cli_config,
)
from .context import MeetingContext, consolidate_outputs, parse_csv_items
from .healthcheck import run_healthcheck
from .interactive import resolve_companion_srt, run_interactive_session
from .pipeline import run_pipeline
from .ui import (
    format_time_hhmmssmm,
    get_console,
    prompt_batch_size_clamp,
    prompt_recovery_menu,
    render_config_panel,
    render_healthcheck_report,
    render_markdown_preview,
    render_startup_banner,
    render_status_summary,
    step_spinner,
)

app = typer.Typer(add_completion=False)
logger = logging.getLogger(__name__)

__all__ = [
    "EXIT_ERROR",
    "EXIT_INTERRUPTED",
    "EXIT_SUCCESS",
    "GPU_PRESETS",
    "PRESETS",
    "VALID_COMPUTE_TYPES",
    "VALID_DEVICES",
    "app",
    "format_time_hhmmssmm",
    "is_gpu_available",
    "main",
    "print_pipeline_status",
]


def configure_logging(verbose: bool) -> None:
    """Configure unified logging with RichHandler to match TUI presentation."""
    console = get_console()
    if verbose:
        handler = RichHandler(
            console=console,
            show_time=True,
            show_path=False,
            markup=True,
            rich_tracebacks=True,
        )
        logging.basicConfig(level=logging.DEBUG, handlers=[handler], format="%(message)s", force=True)
        logging.getLogger("faster_whisper").setLevel(logging.DEBUG)
    else:
        handler = RichHandler(
            console=console,
            show_time=False,
            show_path=False,
            markup=True,
        )
        logging.basicConfig(level=logging.WARNING, handlers=[handler], format="%(message)s", force=True)
        for logger_name in ("clerk", "httpx", "httpcore", "faster_whisper", "urllib3"):
            logging.getLogger(logger_name).setLevel(logging.WARNING)


def print_pipeline_status(
    transcript_path: Path | None,
    summary_path: Path | None,
    output_dir: Path,
    metadata: dict,
    verbose: bool,
) -> None:
    render_status_summary(
        transcript_path=transcript_path,
        summary_path=summary_path,
        output_dir=output_dir,
        metadata=metadata,
        verbose=verbose,
    )


def _print_verbose_config(cfg: ResolvedConfig) -> None:
    render_config_panel(cfg)
    logger.debug(
        "Resolved config: target=%s, output_dir=%s, preset=%s, whisper_model=%s, whisper_device=%s, "
        "whisper_compute_type=%s, whisper_batch_size=%d, llm_model=%s, language=%s, is_video=%s, "
        "resume=%s, force=%s, transcribe_only=%s, summarize_only=%s",
        cfg.target,
        cfg.output_dir,
        cfg.selected_preset,
        cfg.whisper_model,
        cfg.whisper_device,
        cfg.whisper_compute_type,
        cfg.whisper_batch_size,
        cfg.llm_model,
        cfg.language,
        cfg.is_video,
        cfg.resume,
        cfg.force,
        cfg.transcribe_only,
        cfg.summarize_only,
    )


def _prepare_input_target(cfg: ResolvedConfig) -> tuple[Path, Path | None, bool]:
    """Resolve input media target or download YouTube media."""
    if not cfg.is_url:
        return Path(cfg.target), None, cfg.summarize_only

    t0 = time.perf_counter()
    try_subtitles = not (cfg.force or cfg.transcribe_only)
    sub_file = download_youtube_subtitles(cfg.target, language=cfg.language) if try_subtitles else None
    if sub_file and sub_file.exists():
        elapsed = time.perf_counter() - t0
        logger.info("YouTube subtitles fetched in %.2fs (skipping Whisper)", elapsed)
        get_console().print(f"[bold green]✓[/bold green] YouTube subtitles fetched (skipping faster-whisper) [dim]({elapsed:.2f}s)[/dim]")
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        persisted_srt = cfg.output_dir / sub_file.name
        shutil.copy2(sub_file, persisted_srt)
        return persisted_srt, sub_file, True

    if try_subtitles:
        logger.info("No YouTube subtitles available for %s; falling back to faster-whisper (%s)", cfg.target, cfg.whisper_model)
        get_console().print(
            f"[bold yellow]⚠[/bold yellow] No YouTube subtitles available — downloading audio and falling back to faster-whisper ([cyan]{cfg.whisper_model}[/cyan])"
        )

    temp_file = download_youtube_audio(cfg.target)
    logger.info("YouTube audio download completed in %.2fs", time.perf_counter() - t0)
    return temp_file, temp_file, cfg.summarize_only


def _prompt_pipeline_recovery(
    error: Exception,
    current_llm: str,
    current_whisper: str,
    current_compute: str,
    current_device: str,
) -> tuple[str, str, str, str, bool]:
    """Displays interactive recovery options on pipeline error. Returns updated configs and retry flag."""
    return prompt_recovery_menu(
        error=error,
        current_llm=current_llm,
        current_whisper=current_whisper,
        current_compute=current_compute,
        current_device=current_device,
    )


def _prompt_preflight_context() -> MeetingContext | None:
    """Optional pre-summary prompt in interactive mode for participants, background, and glossary."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    import questionary

    console = get_console()
    console.print("[bold cyan]Optional pre-summary context[/bold cyan] [dim](press Enter to skip any field)[/dim]")
    try:
        participants_raw = questionary.text("Participants (comma-separated):").ask()
        if participants_raw is None:
            return None
        background_raw = questionary.text("Meeting background / objective:").ask()
        if background_raw is None:
            return None
        glossary_raw = questionary.text("Glossary / acronyms (comma-separated, e.g. Kubernetes, SLA, LGPD):").ask()
        if glossary_raw is None:
            return None
    except (EOFError, KeyboardInterrupt):
        return None

    ctx = MeetingContext(
        participants=parse_csv_items(participants_raw),
        background=(background_raw or "").strip(),
        glossary=parse_csv_items(glossary_raw),
    )
    return None if ctx.is_empty() else ctx


def _run_pipeline_with_recovery(
    input_path: Path,
    cfg: ResolvedConfig,
    effective_summarize_only: bool,
    meeting_context: MeetingContext | None = None,
) -> tuple[Path | None, Path | None, dict]:
    """Execute pipeline with interactive recovery retry loop."""
    effective_llm = cfg.llm_model
    effective_whisper = cfg.whisper_model
    effective_compute = cfg.whisper_compute_type
    effective_device = cfg.whisper_device
    effective_resume = cfg.resume

    while True:
        try:
            pipeline_kwargs: dict = {
                "input_path": input_path,
                "output_dir": cfg.output_dir,
                "whisper_model": effective_whisper,
                "whisper_device": effective_device,
                "whisper_compute_type": effective_compute,
                "llm_model": effective_llm,
                "language": cfg.language,
                "whisper_batch_size": cfg.whisper_batch_size,
                "is_video": cfg.is_video,
                "verbose": cfg.verbose,
                "transcribe_only": cfg.transcribe_only,
                "summarize_only": effective_summarize_only,
                "custom_prompt": cfg.custom_prompt,
                "custom_consolidation_prompt": cfg.custom_consolidation_prompt,
                "resume": effective_resume,
            }
            if meeting_context is not None:
                pipeline_kwargs["meeting_context"] = meeting_context
            return run_pipeline(**pipeline_kwargs)
        except (KeyboardInterrupt, typer.Exit):
            raise
        except Exception as e:
            (
                effective_llm,
                effective_whisper,
                effective_compute,
                effective_device,
                retry,
            ) = _prompt_pipeline_recovery(
                error=e,
                current_llm=effective_llm,
                current_whisper=effective_whisper,
                current_compute=effective_compute,
                current_device=effective_device,
            )
            if retry:
                effective_resume = True
                continue
            logger.exception("Pipeline execution failed")
            raise typer.Exit(code=EXIT_ERROR) from e


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"clerk {__version__}")
        raise typer.Exit()


def _launch_interactive_session(
    summary_path: Path,
    srt_path: Path | None,
    cfg: ResolvedConfig,
    *,
    language: str,
    is_gpu_mode: bool,
    initial_context: MeetingContext | None,
) -> None:
    interactive_kwargs: dict = {
        "summary_path": summary_path,
        "srt_path": srt_path,
        "llm_model": cfg.llm_model,
        "language": language,
        "is_video": cfg.is_video,
        "is_gpu": is_gpu_mode,
    }
    if initial_context is not None:
        interactive_kwargs["initial_context"] = initial_context
    run_interactive_session(**interactive_kwargs)


def _run_consolidate_if_requested(anchor: Path | None, srt_path: Path | None, consolidate: bool) -> None:
    if not consolidate or anchor is None or not anchor.exists():
        return
    removed = consolidate_outputs(anchor, srt_path=srt_path)
    if removed:
        get_console().print(
            f"[green]✓ Consolidated outputs (removed {len(removed)} temporary/backup file(s))[/green]"
        )


@app.command()
def main(
    positional_target: str | None = typer.Argument(
        None,
        help="Input file path or YouTube URL of the video/audio to process.",
        show_default=False,
    ),
    target: str | None = typer.Option(
        None,
        "--target",
        help="Input file path or YouTube URL of the video/audio to process.",
    ),
    output_dir: Path = typer.Option(Path("output"), "--output-dir"),
    preset: str | None = typer.Option(
        None,
        "--preset",
        "-p",
        help="Configuration profile ('cpu', 'fast', or GPU profiles 'gpu'/'cuda'/'accurate' when GPU mode is enabled).",
    ),
    gpu: bool = typer.Option(False, "--gpu", help="Shortcut for GPU configuration (--preset gpu)."),
    fast: bool = typer.Option(False, "--fast", help="Shortcut for fast CPU configuration (--preset fast)."),
    whisper_model: str | None = typer.Option(
        None, "--whisper-model", help="Whisper model name ('tiny', 'small', 'medium', 'large-v3', 'large-v3-turbo')."
    ),
    whisper_device: str | None = typer.Option(None, "--whisper-device", help="Whisper model device (e.g., 'cpu', 'cuda')."),
    whisper_compute_type: str | None = typer.Option(
        None, "--whisper-compute-type", help="Whisper model compute type (e.g., 'int8', 'int8_float16', 'float16', 'float32')."
    ),
    whisper_batch_size: int | None = typer.Option(
        None,
        "--whisper-batch-size",
        help="Batch size for faster-whisper transcription (Default: 2 on CPU; auto-sized from free GPU VRAM on CUDA, fallback 4).",
    ),
    llm_model: str | None = typer.Option(None, "--llm-model"),
    language: str = typer.Option(
        "pt", "--language", help="Summary/transcription language ('pt', 'en', 'es', etc., or 'auto' for automatic speech detection)."
    ),
    video: bool = typer.Option(False, "--video", help="Enforce video summary prompt template (saves summary to resume.md)."),
    meeting: bool = typer.Option(
        False, "--meeting", help="Enforce meeting minutes (Ata) prompt template (saves summary to ata.md)."
    ),
    transcribe_only: bool = typer.Option(
        False, "--transcribe-only", help="Execute only audio extraction and speech transcription steps."
    ),
    summarize_only: bool = typer.Option(
        False, "--summarize-only", help="Execute only transcript summarization step (target can be .srt file)."
    ),
    prompt: str | None = typer.Option(
        None, "--prompt", help="Inline custom summary prompt template (supports {transcript} and {language})."
    ),
    prompt_file: Path | None = typer.Option(None, "--prompt-file", help="Path to custom summary prompt template file."),
    consolidation_prompt: str | None = typer.Option(
        None,
        "--consolidation-prompt",
        help="Inline custom consolidation prompt template (supports {category}, {items}, and {language}).",
    ),
    consolidation_prompt_file: Path | None = typer.Option(
        None, "--consolidation-prompt-file", help="Path to custom consolidation prompt template file."
    ),
    resume: bool = typer.Option(
        False, "--resume", "-r", help="Reuse existing intermediate files (.wav / .srt / summary) if available."
    ),
    force: bool = typer.Option(False, "--force", "-f", help="Force re-generation of all pipeline steps."),
    experimental: bool = typer.Option(
        False,
        "--experimental",
        help="Enable experimental features not yet in the main workflow.",
    ),
    interactive: bool = typer.Option(
        False,
        "--interactive",
        "-i",
        help="Launch interactive Ata/summary refinement TUI with SRT grounding.",
    ),
    srt: Path | None = typer.Option(
        None,
        "--srt",
        help="Path to companion .srt file for interactive grounding.",
    ),
    context: str | None = typer.Option(
        None,
        "--context",
        help="Inline meeting background/context injected into summarization prompts.",
    ),
    context_file: Path | None = typer.Option(
        None,
        "--context-file",
        help="Path to reusable meeting context file (.json, .md, or .txt).",
    ),
    glossary: str | None = typer.Option(
        None,
        "--glossary",
        help="Comma-separated domain terms/acronyms (or path to a .txt file) used for Whisper hotwords and LLM prompts.",
    ),
    skip_healthcheck: bool = typer.Option(
        False,
        "--skip-healthcheck",
        help="Skip Step 0 preflight dependency and service checks before starting the pipeline.",
    ),
    consolidate: bool = typer.Option(
        False,
        "--consolidate",
        help="Remove temporary/backup files (_normalized.wav, .srt.orig, _context.json) after finishing, keeping only .md, _metadata.json, and .srt.",
    ),
    verbose: bool = typer.Option(False, "--verbose"),
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show the application version and exit.",
    ),
) -> None:
    configure_logging(verbose)
    cfg = resolve_cli_config(
        target=target if target is not None else positional_target,
        output_dir=output_dir,
        preset=preset,
        gpu=gpu,
        fast=fast,
        whisper_model=whisper_model,
        whisper_device=whisper_device,
        whisper_compute_type=whisper_compute_type,
        whisper_batch_size=whisper_batch_size,
        llm_model=llm_model,
        language=language,
        video=video,
        meeting=meeting,
        transcribe_only=transcribe_only,
        summarize_only=summarize_only,
        prompt=prompt,
        prompt_file=prompt_file,
        consolidation_prompt=consolidation_prompt,
        consolidation_prompt_file=consolidation_prompt_file,
        resume=resume,
        force=force,
        verbose=verbose,
        gpu_supported=is_gpu_available(),
        experimental=experimental,
        interactive=interactive,
        srt=srt,
        context=context,
        context_file=context_file,
        glossary=glossary,
        skip_healthcheck=skip_healthcheck,
        consolidate=consolidate,
    )

    render_startup_banner(
        target=cfg.target,
        preset=cfg.selected_preset,
        whisper_model=cfg.whisper_model,
        llm_model=cfg.llm_model,
        device=cfg.whisper_device,
    )

    if cfg.verbose:
        _print_verbose_config(cfg)

    if not cfg.skip_healthcheck:
        t_health = time.perf_counter()
        with step_spinner("Step 0: Running preflight healthcheck..."):
            health_report = run_healthcheck(cfg)
        render_healthcheck_report(
            health_report,
            elapsed_seconds=time.perf_counter() - t_health,
            verbose=cfg.verbose,
        )
        if not health_report.ok:
            raise typer.Exit(code=EXIT_ERROR)

        if not cfg.whisper_batch_size_explicit and health_report.recommended_whisper_batch_size is not None:
            cfg = replace(cfg, whisper_batch_size=health_report.recommended_whisper_batch_size)
            est = health_report.gpu_vram_estimate
            if est is not None and not health_report.has_warnings and not cfg.verbose:
                get_console().print(
                    f"[dim]  ↳ GPU auto batch_size={cfg.whisper_batch_size} "
                    f"({est.gpu.name}, {est.gpu.free_mb / 1024:.1f}/{est.gpu.total_mb / 1024:.1f} GB free)[/dim]"
                )
        elif (
            cfg.whisper_batch_size_explicit
            and health_report.batch_size_exceeds_vram
            and health_report.recommended_whisper_batch_size is not None
        ):
            est = health_report.gpu_vram_estimate
            chosen = prompt_batch_size_clamp(
                requested_batch_size=cfg.whisper_batch_size,
                recommended_batch_size=health_report.recommended_whisper_batch_size,
                gpu_name=est.gpu.name if est is not None else "CUDA GPU",
                free_mb=est.gpu.free_mb if est is not None else 0,
                estimated_mb=est.estimated_vram_mb(cfg.whisper_batch_size) if est is not None else 0,
            )
            if chosen is None:
                raise typer.Exit(code=EXIT_INTERRUPTED)
            if chosen != cfg.whisper_batch_size:
                cfg = replace(cfg, whisper_batch_size=chosen)
                get_console().print(f"[green]✓[/green] Adjusted whisper_batch_size to [bold]{chosen}[/bold]")

    is_gpu_mode = cfg.selected_preset in GPU_PRESETS or cfg.whisper_device.lower() in ("cuda", "gpu")
    temp_file: Path | None = None
    try:
        if cfg.interactive_only:
            md_path = Path(cfg.target)
            companion_srt = resolve_companion_srt(md_path, explicit_srt=cfg.srt_path)
            _launch_interactive_session(
                md_path,
                companion_srt,
                cfg,
                language=cfg.language,
                is_gpu_mode=is_gpu_mode,
                initial_context=cfg.meeting_context,
            )
            _run_consolidate_if_requested(md_path, companion_srt, cfg.consolidate)
            return

        effective_context = cfg.meeting_context
        if cfg.interactive and effective_context is None:
            effective_context = _prompt_preflight_context()

        input_path, temp_file, effective_summarize_only = _prepare_input_target(cfg)
        transcript_path, summary_path, metadata = _run_pipeline_with_recovery(
            input_path=input_path,
            cfg=cfg,
            effective_summarize_only=effective_summarize_only,
            meeting_context=effective_context,
        )
        print_pipeline_status(
            transcript_path=transcript_path,
            summary_path=summary_path,
            output_dir=cfg.output_dir,
            metadata=metadata,
            verbose=cfg.verbose,
        )
        if summary_path and summary_path.exists():
            if cfg.interactive:
                effective_srt = (
                    cfg.srt_path
                    if cfg.srt_path
                    else (
                        transcript_path
                        if transcript_path and transcript_path.exists()
                        else resolve_companion_srt(summary_path)
                    )
                )
                effective_lang = (
                    (metadata.get("language") or "pt") if cfg.language.lower() == "auto" else cfg.language
                )
                _launch_interactive_session(
                    summary_path,
                    effective_srt,
                    cfg,
                    language=effective_lang,
                    is_gpu_mode=is_gpu_mode,
                    initial_context=effective_context,
                )
            else:
                render_markdown_preview(
                    markdown_content=summary_path.read_text(encoding="utf-8"),
                    title=summary_path.name,
                )
        _run_consolidate_if_requested(summary_path or transcript_path, transcript_path, cfg.consolidate)
    except KeyboardInterrupt as err:
        typer.echo("\nProcess interrupted by user. Exiting...", err=True)
        raise typer.Exit(code=EXIT_INTERRUPTED) from err
    except typer.Exit:
        raise
    except Exception as err:
        logger.exception("Pipeline execution failed")
        raise typer.Exit(code=EXIT_ERROR) from err
    finally:
        if temp_file and temp_file.exists():
            try:
                temp_file.unlink()
                logger.debug("Deleted temporary YouTube audio file: %s", temp_file)
            except Exception as e:
                logger.warning("Failed to delete temporary file %s: %s", temp_file, e)
