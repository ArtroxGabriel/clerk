from __future__ import annotations

import ctypes
import gc
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

# Lazy-loaded in transcribe_file to keep CLI startup fast while preserving patch targets.
BatchedInferencePipeline: Any = None
WhisperModel: Any = None

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 2


def _is_cuda_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cublas_status_alloc_failed" in msg
        or "cuda error: out of memory" in msg
    )


def _resolve_download_root() -> str | None:
    cache_env = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    target_dir = Path(cache_env) if cache_env else (Path.home() / ".cache" / "huggingface" / "hub")
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        test_file = target_dir / ".permission_check"
        test_file.touch()
        test_file.unlink()
        return None
    except (PermissionError, OSError) as e:
        fallback = Path(tempfile.gettempdir()) / "huggingface_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        logger.warning(
            "Cache directory '%s' is not writable (%s). Falling back to '%s'",
            target_dir,
            e,
            fallback,
        )
        return str(fallback)


def format_timestamp(seconds: float) -> str:
    total_ms = round(seconds * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def segments_to_srt(segments: list) -> tuple[str, str]:
    lines: list[str] = []
    srt_blocks: list[str] = []
    index = 1

    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        lines.append(text)
        start_str = format_timestamp(segment.start)
        end_str = format_timestamp(segment.end)
        srt_blocks.append(f"{index}\n{start_str} --> {end_str}\n{text}\n")
        index += 1

    plain_text = "\n".join(lines).strip()
    srt_text = "\n".join(srt_blocks).strip()
    return plain_text, srt_text


def preload_cuda_libraries() -> bool:
    """Preload bundled NVIDIA CUDA libraries into process memory.

    Example:
        >>> loaded = preload_cuda_libraries()
        >>> isinstance(loaded, bool)
        True
    """
    loaded_any = False
    for pkg_name in ("nvidia.cublas.lib", "nvidia.cudnn.lib"):
        try:
            pkg = __import__(pkg_name, fromlist=["__path__"])
        except ImportError:
            continue

        for path_str in getattr(pkg, "__path__", []):
            lib_dir = Path(path_str)
            if not lib_dir.is_dir():
                continue

            current_ld = os.environ.get("LD_LIBRARY_PATH", "")
            if str(lib_dir) not in current_ld.split(":"):
                os.environ["LD_LIBRARY_PATH"] = f"{lib_dir}:{current_ld}".strip(":")

            for so_file in sorted(lib_dir.glob("*.so*")):
                try:
                    ctypes.CDLL(str(so_file), mode=ctypes.RTLD_GLOBAL)
                    loaded_any = True
                except OSError:
                    continue

    return loaded_any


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
) -> tuple[str, str, dict]:
    if not audio_path.exists():
        logger.error("Audio file does not exist: %s", audio_path)
        raise FileNotFoundError(audio_path)

    if batch_size < 1:
        logger.error("batch_size must be >= 1 (got %s)", batch_size)
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    if verbose:
        logging.getLogger("faster_whisper").setLevel(logging.DEBUG)

    if device.lower() in ("cuda", "gpu") or device.lower().startswith("cuda"):
        preload_cuda_libraries()

    effective_compute_type = compute_type
    if compute_type == "int8" and (device.lower() in ("cuda", "gpu") or device.lower().startswith("cuda")):
        effective_compute_type = "int8_float16"

    whisper_model_cls = WhisperModel
    batched_pipeline_cls = BatchedInferencePipeline
    if whisper_model_cls is None or batched_pipeline_cls is None:
        from faster_whisper import BatchedInferencePipeline as _BatchedInferencePipeline
        from faster_whisper import WhisperModel as _WhisperModel

        if whisper_model_cls is None:
            whisper_model_cls = _WhisperModel
        if batched_pipeline_cls is None:
            batched_pipeline_cls = _BatchedInferencePipeline

    download_root = _resolve_download_root()
    model = whisper_model_cls(
        model_name,
        device=device,
        compute_type=effective_compute_type,
        download_root=download_root,
    )
    batched_model = batched_pipeline_cls(model=model)

    whisper_language = None if (language and language.lower() == "auto") else language
    clean_hotwords = hotwords.strip() if hotwords and hotwords.strip() else None
    is_cuda_device = device.lower() in ("cuda", "gpu") or device.lower().startswith("cuda")
    current_batch = batch_size
    try:
        from .ui import create_transcription_progress

        while True:
            segments_list: list = []
            try:
                if clean_hotwords:
                    segments, info = batched_model.transcribe(
                        str(audio_path),
                        language=whisper_language,
                        vad_filter=True,
                        word_timestamps=False,
                        batch_size=current_batch,
                        log_progress=False,
                        hotwords=clean_hotwords,
                    )
                else:
                    segments, info = batched_model.transcribe(
                        str(audio_path),
                        language=whisper_language,
                        vad_filter=True,
                        word_timestamps=False,
                        batch_size=current_batch,
                        log_progress=False,
                    )

                try:
                    duration_val = (
                        float(info.duration_after_vad) if getattr(info, "duration_after_vad", None) is not None else 0.0
                    )
                except (TypeError, ValueError):
                    duration_val = 0.0
                if duration_val <= 0.0:
                    try:
                        duration_val = float(info.duration) if getattr(info, "duration", None) is not None else 1.0
                    except (TypeError, ValueError):
                        duration_val = 1.0
                total_duration = max(duration_val, 1.0)

                with create_transcription_progress() as progress:
                    task_id = progress.add_task("transcribing", total=total_duration, model=model_name)
                    for segment in segments:
                        segments_list.append(segment)
                        try:
                            seg_end = float(segment.end)
                        except (TypeError, ValueError, AttributeError):
                            seg_end = 0.0
                        progress.update(task_id, completed=min(seg_end, total_duration))
                break
            except Exception as exc:
                if is_cuda_device and current_batch > 1 and _is_cuda_oom_error(exc):
                    next_batch = max(1, current_batch // 2)
                    logger.warning(
                        "CUDA out of memory with batch_size=%d; retrying with batch_size=%d (%s)",
                        current_batch,
                        next_batch,
                        exc,
                    )
                    current_batch = next_batch
                    gc.collect()
                    continue
                raise

        plain_text, srt_text = segments_to_srt(segments_list)

        metadata = {
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "duration_after_vad": info.duration_after_vad,
        }
    finally:
        # Explicitly unload CTranslate2 weights from VRAM before LLM stage runs on 6GB GPUs
        if hasattr(model, "model") and hasattr(model.model, "unload_model"):
            try:
                model.model.unload_model(to_cpu=False)
            except Exception as err:
                logger.debug("Failed to explicitly unload CTranslate2 model: %s", err)
        del batched_model
        del model
        gc.collect()

    if plain_text:
        return plain_text, srt_text, metadata

    logger.error("Empty transcript generated")
    raise RuntimeError("empty transcript")

