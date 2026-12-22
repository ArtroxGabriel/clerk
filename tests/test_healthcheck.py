from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from rich.console import Console

from clerk.config import ResolvedConfig
from clerk.healthcheck import HealthCheckItem, HealthCheckReport, run_healthcheck
from clerk.ui import render_healthcheck_report


def _make_cfg(tmp_path: Path, **overrides: object) -> ResolvedConfig:
    defaults: dict[str, object] = {
        "target": str(tmp_path / "meeting.mp4"),
        "output_dir": tmp_path / "out",
        "selected_preset": "cpu",
        "whisper_model": "large-v3-turbo",
        "whisper_device": "cpu",
        "whisper_compute_type": "int8",
        "whisper_batch_size": 2,
        "llm_model": "LiquidAI/lfm2.5-1.2b-instruct",
        "language": "pt",
        "is_url": False,
        "is_video": False,
        "transcribe_only": False,
        "summarize_only": False,
        "custom_prompt": None,
        "custom_consolidation_prompt": None,
        "resume": False,
        "force": False,
        "verbose": False,
        "experimental": False,
        "interactive": False,
        "interactive_only": False,
        "srt_path": None,
    }
    defaults.update(overrides)
    return ResolvedConfig(**defaults)  # type: ignore[arg-type]


def _mock_ollama_client(models: list[str] | None = None, side_effect: Exception | None = None) -> MagicMock:
    client = MagicMock()
    client.__enter__.return_value = client
    client.__exit__.return_value = None
    if side_effect is not None:
        client.get.side_effect = side_effect
    else:
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"models": [{"name": m} for m in (models or [])]}
        client.get.return_value = resp
    return client


def test_healthcheck_full_local_pipeline_all_ok(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    with (
        patch("clerk.healthcheck.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch(
            "clerk.healthcheck.httpx.Client",
            return_value=_mock_ollama_client(["LiquidAI/lfm2.5-1.2b-instruct"]),
        ) as mock_client_cls,
    ):
        report = run_healthcheck(cfg)

    assert report.ok is True
    assert report.has_warnings is False
    assert mock_client_cls.call_args.kwargs["trust_env"] is False
    names = [item.name for item in report.items]
    assert names == ["ffmpeg", "Output Directory", "Ollama Server"]


def test_healthcheck_youtube_url_checks_yt_dlp_and_fails_when_missing(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, target="https://youtu.be/abc12345678", is_url=True)

    def _which(name: str) -> str | None:
        return None if name == "yt-dlp" else f"/usr/bin/{name}"

    with (
        patch("clerk.healthcheck.shutil.which", side_effect=_which),
        patch("clerk.healthcheck.httpx.Client", return_value=_mock_ollama_client(["LiquidAI/lfm2.5-1.2b-instruct"])),
    ):
        report = run_healthcheck(cfg)

    assert report.ok is False
    yt_item = next(i for i in report.items if i.name == "yt-dlp")
    assert yt_item.ok is False
    assert "yt-dlp not found" in yt_item.detail


def test_healthcheck_transcribe_only_skips_ollama(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, transcribe_only=True)
    with (
        patch("clerk.healthcheck.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("clerk.healthcheck.httpx.Client") as mock_client_cls,
    ):
        report = run_healthcheck(cfg)

    assert report.ok is True
    mock_client_cls.assert_not_called()
    assert all(item.name != "Ollama Server" for item in report.items)


def test_healthcheck_summarize_only_skips_ffmpeg_and_cuda(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, summarize_only=True, whisper_device="cuda")
    with (
        patch("clerk.healthcheck.shutil.which", return_value=None),
        patch("clerk.healthcheck.httpx.Client", return_value=_mock_ollama_client(["LiquidAI/lfm2.5-1.2b-instruct"])),
    ):
        report = run_healthcheck(cfg)

    assert report.ok is True
    names = [item.name for item in report.items]
    assert "ffmpeg" not in names
    assert "Whisper GPU (CUDA)" not in names
    assert "Ollama Server" in names


def test_healthcheck_interactive_only_checks_ollama_and_srt_search_only(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, interactive=True, interactive_only=True, experimental=True)
    with (
        patch("clerk.healthcheck.shutil.which", side_effect=lambda name: "/usr/bin/rg" if name == "rg" else None),
        patch("clerk.healthcheck.httpx.Client", return_value=_mock_ollama_client(["gemma4:e2b"])),
    ):
        report = run_healthcheck(cfg)

    assert report.ok is True
    assert report.has_warnings is True  # model not pulled yet -> warning only
    names = [item.name for item in report.items]
    assert names == ["Ollama Server", "SRT Search Engine"]


def test_healthcheck_ollama_unreachable_and_cuda_missing_fail(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, whisper_device="cuda", whisper_compute_type="float16")
    with (
        patch("clerk.healthcheck.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("clerk.healthcheck.is_gpu_available", return_value=False),
        patch("clerk.healthcheck.httpx.Client", return_value=_mock_ollama_client(side_effect=httpx.ConnectError("refused"))),
    ):
        report = run_healthcheck(cfg)

    assert report.ok is False
    by_name = {i.name: i for i in report.items}
    assert by_name["Whisper GPU (CUDA)"].ok is False
    assert by_name["Ollama Server"].ok is False
    assert "ollama serve" in by_name["Ollama Server"].detail


def test_healthcheck_ollama_timeout_reports_distinct_message(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, summarize_only=True)
    with patch(
        "clerk.healthcheck.httpx.Client",
        return_value=_mock_ollama_client(side_effect=httpx.ReadTimeout("timed out")),
    ):
        report = run_healthcheck(cfg)

    assert report.ok is False
    ollama_item = next(i for i in report.items if i.name == "Ollama Server")
    assert "Timed out waiting for Ollama" in ollama_item.detail


def test_healthcheck_output_dir_is_file_fails(tmp_path: Path) -> None:
    bad_out = tmp_path / "not_a_dir"
    bad_out.write_text("file", encoding="utf-8")
    cfg = _make_cfg(tmp_path, output_dir=bad_out, transcribe_only=True)
    with patch("clerk.healthcheck.shutil.which", return_value="/usr/bin/ffmpeg"):
        report = run_healthcheck(cfg)

    assert report.ok is False
    out_item = next(i for i in report.items if i.name == "Output Directory")
    assert out_item.ok is False


def test_render_healthcheck_report_modes() -> None:
    console = Console(record=True, width=100)
    ok_report = HealthCheckReport(items=(HealthCheckItem("ffmpeg", True, "Found"),))
    render_healthcheck_report(ok_report, elapsed_seconds=0.12, verbose=False, console=console)
    assert "Step 0: Preflight healthcheck passed" in console.export_text()

    warn_console = Console(record=True, width=100)
    warn_report = HealthCheckReport(
        items=(
            HealthCheckItem("ffmpeg", True, "Found"),
            HealthCheckItem("Ollama Server", True, "Model not pulled yet", warning=True),
        )
    )
    render_healthcheck_report(warn_report, elapsed_seconds=0.25, verbose=False, console=warn_console)
    warn_out = warn_console.export_text()
    assert "Passed with Warnings" in warn_out
    assert "Model not pulled yet" in warn_out

    fail_console = Console(record=True, width=100)
    fail_report = HealthCheckReport(items=(HealthCheckItem("Ollama Server", False, "Cannot connect"),))
    render_healthcheck_report(fail_report, elapsed_seconds=0.1, verbose=False, console=fail_console)
    fail_out = fail_console.export_text()
    assert "Failed" in fail_out
    assert "Cannot connect" in fail_out


def test_ollama_base_url_resolution_consistent_between_healthcheck_and_backend(
    tmp_path: Path, monkeypatch
) -> None:
    from clerk.backends.factory import get_backend
    from clerk.backends.ollama import OllamaBackend, resolve_ollama_base_url

    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "ollama.internal:11434/")
    assert resolve_ollama_base_url() == "http://ollama.internal:11434"
    backend = get_backend("ollama")
    assert isinstance(backend, OllamaBackend)
    assert backend.base_url == "http://ollama.internal:11434"

    monkeypatch.setenv("OLLAMA_BASE_URL", "https://remote-ollama.example.com/")
    assert resolve_ollama_base_url() == "https://remote-ollama.example.com"
    backend2 = get_backend("ollama")
    assert isinstance(backend2, OllamaBackend)
    assert backend2.base_url == "https://remote-ollama.example.com"

    cfg = _make_cfg(tmp_path, summarize_only=True)
    mock_client = _mock_ollama_client(models=["gemma4:e2b"])
    with patch("clerk.healthcheck.httpx.Client", return_value=mock_client):
        report = run_healthcheck(cfg)

    assert report.ok is True
    mock_client.get.assert_called_once_with("https://remote-ollama.example.com/api/tags")


def test_healthcheck_ollama_catches_invalid_url_and_proxy_errors(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, summarize_only=True)
    with patch(
        "clerk.healthcheck.httpx.Client",
        return_value=_mock_ollama_client(side_effect=httpx.ProxyError("proxy failed")),
    ):
        report = run_healthcheck(cfg)

    assert report.ok is False
    ollama_item = next(i for i in report.items if i.name == "Ollama Server")
    assert "proxy failed" in ollama_item.detail

    with patch(
        "clerk.healthcheck.httpx.Client",
        return_value=_mock_ollama_client(side_effect=httpx.InvalidURL("bad url")),
    ):
        report2 = run_healthcheck(cfg)

    assert report2.ok is False
    ollama_item2 = next(i for i in report2.items if i.name == "Ollama Server")
    assert "bad url" in ollama_item2.detail


def test_healthcheck_cuda_auto_sizes_batch_from_free_vram(tmp_path: Path) -> None:
    from clerk.gpu_vram import GpuMemoryInfo

    cfg = _make_cfg(
        tmp_path,
        whisper_device="cuda",
        whisper_compute_type="float16",
        whisper_batch_size=4,
        whisper_batch_size_explicit=False,
        transcribe_only=True,
    )
    gpu = GpuMemoryInfo(name="RTX 3060", free_mb=10000, total_mb=12288)
    with (
        patch("clerk.healthcheck.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("clerk.healthcheck.is_gpu_available", return_value=True),
        patch("clerk.healthcheck.query_gpu_memory", return_value=gpu),
    ):
        report = run_healthcheck(cfg)

    assert report.ok is True
    assert report.has_warnings is False
    assert report.batch_size_exceeds_vram is False
    assert report.recommended_whisper_batch_size is not None
    assert report.recommended_whisper_batch_size > 4
    cuda_item = next(i for i in report.items if i.name == "Whisper GPU (CUDA)")
    assert "RTX 3060" in cuda_item.detail
    assert f"auto batch_size={report.recommended_whisper_batch_size}" in cuda_item.detail


def test_healthcheck_cuda_explicit_batch_warns_when_exceeding_vram(tmp_path: Path) -> None:
    from clerk.gpu_vram import GpuMemoryInfo

    cfg_over = _make_cfg(
        tmp_path,
        whisper_device="cuda",
        whisper_compute_type="float16",
        whisper_batch_size=24,
        whisper_batch_size_explicit=True,
        transcribe_only=True,
    )
    cfg_ok = _make_cfg(
        tmp_path,
        whisper_device="cuda",
        whisper_compute_type="float16",
        whisper_batch_size=2,
        whisper_batch_size_explicit=True,
        transcribe_only=True,
    )
    gpu = GpuMemoryInfo(name="RTX 3060 Laptop", free_mb=5000, total_mb=6144)
    with (
        patch("clerk.healthcheck.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("clerk.healthcheck.is_gpu_available", return_value=True),
        patch("clerk.healthcheck.query_gpu_memory", return_value=gpu),
    ):
        report_over = run_healthcheck(cfg_over)
        report_ok = run_healthcheck(cfg_ok)

    assert report_over.ok is True
    assert report_over.has_warnings is True
    assert report_over.batch_size_exceeds_vram is True
    assert report_ok.ok is True
    assert report_ok.has_warnings is False
    assert report_ok.batch_size_exceeds_vram is False


def test_healthcheck_cuda_graceful_when_nvidia_smi_unavailable(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        whisper_device="cuda",
        whisper_compute_type="float16",
        whisper_batch_size=4,
        transcribe_only=True,
    )
    with (
        patch("clerk.healthcheck.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("clerk.healthcheck.is_gpu_available", return_value=True),
        patch("clerk.healthcheck.query_gpu_memory", return_value=None),
    ):
        report = run_healthcheck(cfg)

    assert report.ok is True
    assert report.recommended_whisper_batch_size is None
    cuda_item = next(i for i in report.items if i.name == "Whisper GPU (CUDA)")
    assert "VRAM unavailable" in cuda_item.detail
