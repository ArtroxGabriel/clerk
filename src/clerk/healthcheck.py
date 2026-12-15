from __future__ import annotations

import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .backends.ollama import DEFAULT_OLLAMA_BASE_URL
from .config import ResolvedConfig, is_gpu_available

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


def _check_cuda_device(whisper_model: str, compute_type: str) -> HealthCheckItem:
    if is_gpu_available():
        return HealthCheckItem(
            name="Whisper GPU (CUDA)",
            ok=True,
            detail=f"CUDA available ({whisper_model}, {compute_type})",
        )
    return HealthCheckItem(
        name="Whisper GPU (CUDA)",
        ok=False,
        detail="CUDA/GPU was requested but no CUDA device is available. Try --preset cpu.",
    )


def _model_matches(requested: str, installed_names: set[str]) -> bool:
    req = requested.strip().lower()
    if req in installed_names:
        return True
    return ":" not in req and f"{req}:latest" in installed_names


def _resolve_ollama_base_url(base_url: str | None = None) -> str:
    if base_url:
        return base_url.rstrip("/")
    env_host = os.environ.get("OLLAMA_HOST", "").strip()
    if not env_host:
        return DEFAULT_OLLAMA_BASE_URL
    if not env_host.startswith(("http://", "https://")):
        env_host = f"http://{env_host}"
    return env_host.rstrip("/")


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def _check_ollama(model_name: str, base_url: str | None = None) -> HealthCheckItem:
    clean_url = _resolve_ollama_base_url(base_url)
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
    for binary in ("rg", "grep"):
        if shutil.which(binary):
            return HealthCheckItem(name="SRT Search Engine", ok=True, detail=f"Using {binary}")
    return HealthCheckItem(name="SRT Search Engine", ok=True, detail="Using Python fallback (rg/grep not in PATH)")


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

    if needs_audio_pipeline and cfg.whisper_device.lower() in ("cuda", "gpu"):
        checks.append(_check_cuda_device(cfg.whisper_model, cfg.whisper_compute_type))

    if needs_llm:
        checks.append(_check_ollama(cfg.llm_model, base_url=ollama_base_url))

    if cfg.interactive or cfg.interactive_only:
        checks.append(_check_srt_search_engine())

    return HealthCheckReport(items=tuple(checks))
