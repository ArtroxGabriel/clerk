from __future__ import annotations

import subprocess
from unittest.mock import patch

from clerk.gpu_vram import (
    MAX_AUTO_BATCH_SIZE,
    GpuMemoryInfo,
    estimate_whisper_batch_size,
    query_gpu_memory,
)


def test_query_gpu_memory_parses_nvidia_smi_output() -> None:
    completed = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout="NVIDIA GeForce RTX 3060, 9500, 12288\n",
        stderr="",
    )
    with (
        patch("clerk.gpu_vram.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("clerk.gpu_vram.subprocess.run", return_value=completed) as mock_run,
    ):
        info = query_gpu_memory("cuda:1")

    assert info == GpuMemoryInfo(name="NVIDIA GeForce RTX 3060", free_mb=9500, total_mb=12288)
    assert "--id=1" in mock_run.call_args.args[0]


def test_query_gpu_memory_returns_none_when_unavailable_or_invalid() -> None:
    with patch("clerk.gpu_vram.shutil.which", return_value=None):
        assert query_gpu_memory("cuda") is None

    fail_proc = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=1, stdout="", stderr="err")
    with (
        patch("clerk.gpu_vram.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("clerk.gpu_vram.subprocess.run", return_value=fail_proc),
    ):
        assert query_gpu_memory("cuda") is None

    with (
        patch("clerk.gpu_vram.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("clerk.gpu_vram.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=3.0)),
    ):
        assert query_gpu_memory("cuda") is None

    bad_csv = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout="RTX 3060, notanumber, 12288\n", stderr="")
    with (
        patch("clerk.gpu_vram.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("clerk.gpu_vram.subprocess.run", return_value=bad_csv),
    ):
        assert query_gpu_memory("cuda") is None


def test_query_gpu_memory_handles_empty_output_and_bad_index() -> None:
    empty_proc = subprocess.CompletedProcess(args=["nvidia-smi"], returncode=0, stdout="\n  \n", stderr="")
    with (
        patch("clerk.gpu_vram.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("clerk.gpu_vram.subprocess.run", return_value=empty_proc) as mock_run,
    ):
        assert query_gpu_memory("cuda:bad") is None
    assert "--id=0" in mock_run.call_args.args[0]


def test_estimate_whisper_batch_size_scales_with_vram_and_compute_type() -> None:
    gpu_tight = GpuMemoryInfo(name="RTX 3060 Laptop", free_mb=3800, total_mb=6144)
    gpu_12g = GpuMemoryInfo(name="RTX 3060", free_mb=11000, total_mb=12288)
    gpu_24g = GpuMemoryInfo(name="RTX 4090", free_mb=22000, total_mb=24576)

    est_tight_fp16 = estimate_whisper_batch_size(gpu_tight, "large-v3-turbo", "float16")
    est_tight_int8 = estimate_whisper_batch_size(gpu_tight, "large-v3-turbo", "int8_float16")
    est_12g_fp16 = estimate_whisper_batch_size(gpu_12g, "large-v3-turbo", "float16")
    est_24g_fp16 = estimate_whisper_batch_size(gpu_24g, "large-v3-turbo", "float16")
    est_12g_fp32 = estimate_whisper_batch_size(gpu_12g, "Systran/faster-whisper-large-v3", "float32")

    assert est_tight_fp16.fits_min_batch is True
    assert est_tight_int8.recommended_batch_size > est_tight_fp16.recommended_batch_size
    assert est_12g_fp16.recommended_batch_size > est_tight_fp16.recommended_batch_size
    assert est_24g_fp16.recommended_batch_size == MAX_AUTO_BATCH_SIZE
    assert est_12g_fp32.estimated_vram_mb(2) > est_12g_fp16.estimated_vram_mb(2)


def test_estimate_whisper_batch_size_tight_vram_returns_min_batch_1() -> None:
    gpu_tiny = GpuMemoryInfo(name="Small GPU", free_mb=1200, total_mb=2048)
    est = estimate_whisper_batch_size(gpu_tiny, "large-v3", "float16")
    assert est.fits_min_batch is False
    assert est.recommended_batch_size == 1


def test_estimate_whisper_batch_size_handles_en_suffix_and_unknown_model() -> None:
    gpu = GpuMemoryInfo(name="RTX 3060", free_mb=8000, total_mb=12288)
    est_en = estimate_whisper_batch_size(gpu, "small.en", "float16")
    est_unknown = estimate_whisper_batch_size(gpu, "custom-unknown-whisper", "float16")
    assert est_en.base_vram_mb < est_unknown.base_vram_mb
