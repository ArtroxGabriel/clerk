from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .backends.ollama import resolve_ollama_base_url
from .config import ResolvedConfig, is_gpu_available
from .gpu_vram import WhisperBatchEstimate, estimate_whisper_batch_size, query_gpu_memory

logger = logging.getLogger(__name__)

HEALTHCHECK_TIMEOUT_SECONDS = 10.0
HEALTHCHECK_CONNECT_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class HealthCheckItem:
    """Result of a single preflight healthcheck."""

    name: str
    ok: bool
    detail: str
    warning: bool = False


@dataclass(frozen=True)
class HealthCheckReport:
    """Aggregated result of Step 0 preflight checks."""

    items: tuple[HealthCheckItem, ...]
    recommended_whisper_batch_size: int | None = None
    batch_size_exceeds_vram: bool = False
    gpu_vram_estimate: WhisperBatchEstimate | None = None

    @property
    def ok(self) -> bool:
        return all(item.ok for item in self.items)

    @property
    def has_warnings(self) -> bool:
        return any(item.warning for item in self.items)


def _check_binary(binary_name: str, purpose: str) -> HealthCheckItem:
    found = shutil.which(binary_name)
    if found:
        return HealthCheckItem(name=binary_name, ok=True, detail=f"Found ({found})")
    return HealthCheckItem(
        name=binary_name,
        ok=False,
        detail=f"{binary_name} not found in PATH. Install {binary_name} to {purpose}.",
    )


def _check_output_dir_writable(output_dir: Path) -> HealthCheckItem:
    try:
        if output_dir.exists() and not output_dir.is_dir():
            return HealthCheckItem(
                name="Output Directory",
                ok=False,
                detail=f"Output path exists and is not a directory: {output_dir}",
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output_dir, prefix=".clerk_health_", delete=True):
            pass
        return HealthCheckItem(name="Output Directory", ok=True, detail=f"Writable ({output_dir})")
    except OSError as exc:
        return HealthCheckItem(
            name="Output Directory",
            ok=False,
            detail=f"Cannot write to output directory '{output_dir}': {exc}",
        )


def _check_cuda_device(
    whisper_model: str,
    compute_type: str,
    whisper_batch_size: int = 4,
    whisper_batch_size_explicit: bool = False,
    whisper_device: str = "cuda",
) -> tuple[HealthCheckItem, WhisperBatchEstimate | None, int | None, bool]:
    if not is_gpu_available():
        item = HealthCheckItem(
            name="Whisper GPU (CUDA)",
            ok=False,
            detail="CUDA/GPU was requested but no CUDA device is available. Try --preset cpu.",
        )
        return item, None, None, False

    gpu = query_gpu_memory(whisper_device)
    if gpu is None:
        item = HealthCheckItem(
            name="Whisper GPU (CUDA)",
            ok=True,
            detail=f"CUDA available ({whisper_model}, {compute_type}; VRAM unavailable, using batch_size={whisper_batch_size})",
        )
        return item, None, None, False

    est = estimate_whisper_batch_size(gpu, whisper_model, compute_type)
    free_gb = f"{gpu.free_mb / 1024:.1f}"
    total_gb = f"{gpu.total_mb / 1024:.1f}"

    if not whisper_batch_size_explicit:
        if not est.fits_min_batch:
            item = HealthCheckItem(
                name="Whisper GPU (CUDA)",
                ok=True,
                warning=True,
                detail=(
                    f"{gpu.name} ({free_gb}/{total_gb} GB free) — tight VRAM for {whisper_model} ({compute_type}); "
                    "auto batch_size=1 (consider int8_float16 or a smaller model)"
                ),
            )
            return item, est, 1, False
        est_gb = f"{est.estimated_vram_mb(est.recommended_batch_size) / 1024:.1f}"
        item = HealthCheckItem(
            name="Whisper GPU (CUDA)",
            ok=True,
            detail=(
                f"{gpu.name} ({free_gb}/{total_gb} GB free) — auto batch_size={est.recommended_batch_size} "
                f"for {whisper_model} ({compute_type}, est. {est_gb} GB)"
            ),
        )
        return item, est, est.recommended_batch_size, False

    req_gb = f"{est.estimated_vram_mb(whisper_batch_size) / 1024:.1f}"
    if whisper_batch_size > est.recommended_batch_size:
        item = HealthCheckItem(
            name="Whisper GPU (CUDA)",
            ok=True,
            warning=True,
            detail=(
                f"{gpu.name} ({free_gb}/{total_gb} GB free) — requested batch_size={whisper_batch_size} "
                f"(est. {req_gb} GB) exceeds safe VRAM for {whisper_model} ({compute_type}); "
                f"recommended <= {est.recommended_batch_size}"
            ),
        )
        return item, est, est.recommended_batch_size, True

    if not est.fits_min_batch:
        item = HealthCheckItem(
            name="Whisper GPU (CUDA)",
            ok=True,
            warning=True,
            detail=(
                f"{gpu.name} ({free_gb}/{total_gb} GB free) — tight VRAM even for batch_size=1 "
                f"with {whisper_model} ({compute_type}); consider int8_float16 or a smaller model"
            ),
        )
        return item, est, 1, False

    item = HealthCheckItem(
        name="Whisper GPU (CUDA)",
        ok=True,
        detail=(
            f"{gpu.name} ({free_gb}/{total_gb} GB free) — batch_size={whisper_batch_size} fits "
            f"for {whisper_model} ({compute_type}, est. {req_gb} GB; max safe {est.recommended_batch_size})"
        ),
    )
    return item, est, est.recommended_batch_size, False


def _model_matches(requested: str, installed_names: set[str]) -> bool:
    req = requested.strip().lower()
    if req in installed_names:
        return True
    return ":" not in req and f"{req}:latest" in installed_names


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _check_ollama(model_name: str, base_url: str | None = None) -> HealthCheckItem:
    clean_url = resolve_ollama_base_url(base_url)
    timeout = httpx.Timeout(HEALTHCHECK_TIMEOUT_SECONDS, connect=HEALTHCHECK_CONNECT_TIMEOUT_SECONDS)
    try:
        with httpx.Client(timeout=timeout, trust_env=not _is_loopback_url(clean_url)) as client:
            resp = client.get(f"{clean_url}/api/tags")
    except httpx.TimeoutException as exc:
        logger.debug("Ollama healthcheck timed out for %s: %s", clean_url, exc)
        return HealthCheckItem(
            name="Ollama Server",
            ok=False,
            detail=(
                f"Timed out waiting for Ollama at {clean_url} ({HEALTHCHECK_TIMEOUT_SECONDS:.0f}s). "
                "Server may be busy loading a model or blocked by firewall/proxy."
            ),
        )
    except (httpx.ConnectError, httpx.NetworkError) as exc:
        logger.debug("Ollama healthcheck failed for %s: %s", clean_url, exc)
        return HealthCheckItem(
            name="Ollama Server",
            ok=False,
            detail=f"Cannot connect to Ollama at {clean_url} ({exc}). Ensure Ollama is running ('ollama serve').",
        )
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        logger.debug("Ollama healthcheck error for %s: %s", clean_url, exc)
        return HealthCheckItem(
            name="Ollama Server",
            ok=False,
            detail=f"Invalid Ollama configuration or HTTP error for {clean_url} ({exc}).",
        )

    if resp.status_code != 200:
        return HealthCheckItem(
            name="Ollama Server",
            ok=False,
            detail=f"Ollama at {clean_url} returned HTTP {resp.status_code}.",
        )

    installed: set[str] = set()
    try:
        payload = resp.json()
        for entry in payload.get("models", []):
            for key in ("name", "model"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    installed.add(val.strip().lower())
    except Exception:
        pass

    if _model_matches(model_name, installed):
        return HealthCheckItem(
            name="Ollama Server",
            ok=True,
            detail=f"Reachable at {clean_url}; model '{model_name}' ready",
        )
    return HealthCheckItem(
        name="Ollama Server",
        ok=True,
        warning=True,
        detail=f"Reachable at {clean_url}; model '{model_name}' not pulled yet (will auto-pull on demand)",
    )


def _check_srt_search_engine() -> HealthCheckItem:
    return HealthCheckItem(name="SRT Search Engine", ok=True, detail="Using native Rust engine (clerk._core)")


def run_healthcheck(
    cfg: ResolvedConfig,
    *,
    ollama_base_url: str | None = None,
) -> HealthCheckReport:
    """Runs Step 0 preflight checks tailored to the resolved CLI pipeline options."""
    checks: list[HealthCheckItem] = []

    needs_audio_pipeline = not cfg.summarize_only and not cfg.interactive_only
    needs_llm = not cfg.transcribe_only

    if cfg.is_url:
        checks.append(_check_binary("yt-dlp", "download YouTube URLs"))

    if needs_audio_pipeline:
        checks.append(_check_binary("ffmpeg", "normalize audio/video inputs"))

    if not cfg.interactive_only:
        checks.append(_check_output_dir_writable(cfg.output_dir))

    recommended_batch: int | None = None
    exceeds_vram = False
    vram_estimate: WhisperBatchEstimate | None = None

    device_lower = cfg.whisper_device.lower()
    if needs_audio_pipeline and (device_lower in ("cuda", "gpu") or device_lower.startswith("cuda:")):
        cuda_item, vram_estimate, recommended_batch, exceeds_vram = _check_cuda_device(
            cfg.whisper_model,
            cfg.whisper_compute_type,
            whisper_batch_size=cfg.whisper_batch_size,
            whisper_batch_size_explicit=cfg.whisper_batch_size_explicit,
            whisper_device=cfg.whisper_device,
        )
        checks.append(cuda_item)

    if needs_llm:
        checks.append(_check_ollama(cfg.llm_model, base_url=ollama_base_url))

    if cfg.interactive or cfg.interactive_only:
        checks.append(_check_srt_search_engine())

    return HealthCheckReport(
        items=tuple(checks),
        recommended_whisper_batch_size=recommended_batch,
        batch_size_exceeds_vram=exceeds_vram,
        gpu_vram_estimate=vram_estimate,
    )
