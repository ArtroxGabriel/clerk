from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Conservative CTranslate2 / cuBLAS / cuDNN runtime heuristics (not exact allocations).
# Runtime CUDA OOM batch halving in `clerk.transcribe.transcribe_file` acts as the safety net.
CUDA_CONTEXT_OVERHEAD_MB = 450
VRAM_SAFETY_HEADROOM_MB = 512
MAX_AUTO_BATCH_SIZE = 16
NVIDIA_SMI_TIMEOUT_SECONDS = 3.0

# Approximate fp16 footprint per normalized Whisper model: (weights_mb, per_batch_activation_mb).
# Weight sizes derive from OpenAI Whisper's official model parameter counts (~2 bytes/param in fp16):
#   tiny 39M, base 74M, small 244M, medium 769M, large-v3-turbo 809M, large-v3 1550M.
#   https://github.com/openai/whisper#available-models-and-languages
#   https://github.com/SYSTRAN/faster-whisper#benchmark
# `per_batch_activation_mb` values are conservative empirical estimates for BatchedInferencePipeline.
_MODEL_VRAM_FP16_MB: dict[str, tuple[int, int]] = {
    "tiny": (150, 45),
    "base": (290, 65),
    "small": (500, 95),
    "medium": (1550, 150),
    "large-v3-turbo": (1650, 180),
    "turbo": (1650, 180),
    "distil-large-v3": (1650, 180),
    "distil-large-v2": (1650, 180),
    "large-v3": (3100, 220),
    "large-v2": (3100, 220),
    "large-v1": (3100, 220),
    "large": (3100, 220),
}

# Multipliers relative to fp16: (weight_multiplier, activation_multiplier).
# Based on CTranslate2 quantization modes (int8 vs fp16 vs fp32 scaling):
#   https://opennmt.net/CTranslate2/quantization.html
_COMPUTE_TYPE_MULTIPLIERS: dict[str, tuple[float, float]] = {
    "int8": (0.55, 0.75),
    "int8_float16": (0.55, 0.75),
    "int8_bfloat16": (0.55, 0.75),
    "int8_float32": (0.60, 1.0),
    "float16": (1.0, 1.0),
    "bfloat16": (1.0, 1.0),
    "default": (1.0, 1.0),
    "float32": (1.9, 1.4),
}


@dataclass(frozen=True)
class GpuMemoryInfo:
    """Snapshot of a CUDA GPU's name and memory capacity/availability in MiB."""

    name: str
    free_mb: int
    total_mb: int


@dataclass(frozen=True)
class WhisperBatchEstimate:
    """Estimated VRAM usage and safe batch size for a Whisper model on a GPU."""

    gpu: GpuMemoryInfo
    whisper_model: str
    compute_type: str
    base_vram_mb: int
    per_batch_mb: int
    headroom_mb: int
    recommended_batch_size: int
    fits_min_batch: bool

    def estimated_vram_mb(self, batch_size: int) -> int:
        return self.base_vram_mb + max(1, batch_size) * self.per_batch_mb


def _normalize_model_key(model_name: str) -> str:
    cleaned = model_name.strip().lower()
    if cleaned.endswith(".en"):
        cleaned = cleaned[:-3]
    if cleaned in _MODEL_VRAM_FP16_MB:
        return cleaned
    for key in sorted(_MODEL_VRAM_FP16_MB, key=len, reverse=True):
        if key in cleaned:
            return key
    return "large-v3-turbo"


def _parse_cuda_device_index(device: str) -> int:
    cleaned = device.strip().lower()
    if cleaned.startswith("cuda:"):
        suffix = cleaned.split(":", 1)[1].strip()
        try:
            idx = int(suffix)
            return idx if idx >= 0 else 0
        except ValueError:
            return 0
    return 0


def query_gpu_memory(device: str = "cuda") -> GpuMemoryInfo | None:
    """Queries live free/total VRAM via `nvidia-smi`; returns None if unavailable."""
    if not shutil.which("nvidia-smi"):
        return None
    idx = _parse_cuda_device_index(device)
    cmd = [
        "nvidia-smi",
        f"--id={idx}",
        "--query-gpu=name,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_SECONDS,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        logger.debug("nvidia-smi query failed: %s", exc)
        return None

    if result.returncode != 0:
        logger.debug("nvidia-smi exited with %d: %s", result.returncode, result.stderr.strip())
        return None

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        return None

    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) < 3:
        return None

    try:
        name = parts[0]
        free_mb = round(float(parts[1]))
        total_mb = round(float(parts[2]))
    except ValueError:
        logger.debug("Failed to parse nvidia-smi output line: %r", lines[0])
        return None

    return GpuMemoryInfo(name=name, free_mb=max(0, free_mb), total_mb=max(0, total_mb))


def estimate_whisper_batch_size(
    gpu: GpuMemoryInfo,
    whisper_model: str,
    compute_type: str,
) -> WhisperBatchEstimate:
    """Estimates safe `faster-whisper` batch size from live free VRAM."""
    model_key = _normalize_model_key(whisper_model)
    weights_fp16, per_batch_fp16 = _MODEL_VRAM_FP16_MB[model_key]
    w_mult, a_mult = _COMPUTE_TYPE_MULTIPLIERS.get(compute_type.strip().lower(), (1.0, 1.0))

    base_vram_mb = CUDA_CONTEXT_OVERHEAD_MB + round(weights_fp16 * w_mult)
    per_batch_mb = max(32, round(per_batch_fp16 * a_mult))
    usable_mb = gpu.free_mb - VRAM_SAFETY_HEADROOM_MB - base_vram_mb

    fits_min_batch = usable_mb >= per_batch_mb
    recommended_batch_size = 1 if not fits_min_batch else max(1, min(MAX_AUTO_BATCH_SIZE, usable_mb // per_batch_mb))

    return WhisperBatchEstimate(
        gpu=gpu,
        whisper_model=whisper_model,
        compute_type=compute_type,
        base_vram_mb=base_vram_mb,
        per_batch_mb=per_batch_mb,
        headroom_mb=VRAM_SAFETY_HEADROOM_MB,
        recommended_batch_size=recommended_batch_size,
        fits_min_batch=fits_min_batch,
    )
