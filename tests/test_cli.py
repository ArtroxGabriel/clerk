from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from clerk.cli import app, format_time_hhmmssmm
from clerk.healthcheck import HealthCheckItem, HealthCheckReport

runner = CliRunner()


@pytest.fixture(autouse=True)
def _stub_healthcheck_ok():
    ok_report = HealthCheckReport(items=(HealthCheckItem("Preflight", True, "OK"),))
    with patch("clerk.cli.run_healthcheck", return_value=ok_report):
        yield


def _clean_output(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", text)


def test_format_time_hhmmssmm() -> None:
    assert format_time_hhmmssmm(0.0) == "00:00:00:00"
    assert format_time_hhmmssmm(10.5) == "00:00:10:50"
    assert format_time_hhmmssmm(120.0) == "00:02:00:00"
    assert format_time_hhmmssmm(3661.12) == "01:01:01:12"


def test_cli_help() -> None:
    result = runner.invoke(app, ["--help"], env={"NO_COLOR": "1", "TERM": "dumb"})
    assert result.exit_code == 0
    clean_out = _clean_output(result.output)
    assert "--target" in clean_out


def test_cli_missing_argument() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code != 0


def test_cli_nonexistent_file() -> None:
    result = runner.invoke(app, ["--target", "nonexistent_file.mp3"])
    assert result.exit_code != 0
    assert "Input file does not exist" in result.output


def test_cli_success_local_file(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    output_dir = tmp_path / "output_dir"

    mock_res_meta = {
        "language": "pt",
        "language_probability": 0.99,
        "duration": 120.0,
        "duration_after_vad": 115.0,
        "timings": {"total_seconds": 10.5, "audio_extraction_seconds": 1.0, "transcription_seconds": 5.0, "summarization_seconds": 4.5},
        "models": {"whisper_model": "tiny", "whisper_device": "cpu", "whisper_compute_type": "int8", "whisper_batch_size": 2, "llm_model": "LiquidAI/lfm2.5-1.2b-instruct"},
        "word_counts": {"transcript_words": 150, "summary_words": 50},
    }

    with patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(
            app,
            [
                "--target",
                str(input_file),
                "--output-dir",
                str(output_dir),
                "--whisper-model",
                "tiny",
                "--llm-model",
                "LiquidAI/lfm2.5-1.2b-instruct",
                "--language",
                "pt",
                "--verbose"
            ]
        )
        assert result.exit_code == 0
        clean_out = _clean_output(result.output)
        assert "Pipeline Status" in clean_out
        assert "Transcript (SRT) : out/transcript.srt" in clean_out
        assert "Summary          : out/meeting_points.md" in clean_out
        mock_run.assert_called_once_with(
            input_path=input_file,
            output_dir=output_dir,
            whisper_model="tiny",
            whisper_device="cpu",
            whisper_compute_type="int8",
            llm_model="LiquidAI/lfm2.5-1.2b-instruct",
            language="pt",
            whisper_batch_size=2,
            is_video=False,
            verbose=True,
            transcribe_only=False,
            summarize_only=False,
            custom_prompt=None,
            custom_consolidation_prompt=None,
            resume=False,
        )


def test_cli_success_youtube_url(tmp_path: Path) -> None:
    mock_temp_file = tmp_path / "yt_download.wav"
    mock_temp_file.write_text("yt audio")
    yt_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with (
        patch("clerk.cli.download_youtube_subtitles", return_value=None) as mock_subs,
        patch("clerk.cli.download_youtube_audio", return_value=mock_temp_file) as mock_dl,
        patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)),
    ):
        result = runner.invoke(app, ["--target", yt_url])
        assert result.exit_code == 0
        mock_subs.assert_called_once_with(yt_url, language="pt")
        mock_dl.assert_called_once_with(yt_url)
        # Temp file should be deleted in finally block
        assert not mock_temp_file.exists()


def test_cli_youtube_url_uses_subtitle_fast_path(tmp_path: Path) -> None:
    # Arrange
    sub_file = tmp_path / "yt_Fast_Video_transcript.srt"
    sub_file.write_text("1\n00:00:00,000 --> 00:00:02,000\nFast subtitle text\n", encoding="utf-8")
    output_dir = tmp_path / "output"
    yt_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    mock_res_meta = {"timings": {}, "models": {"whisper_model": "skipped"}, "word_counts": {}}

    # Act
    with (
        patch("clerk.cli.download_youtube_subtitles", return_value=sub_file) as mock_subs,
        patch("clerk.cli.download_youtube_audio") as mock_dl,
        patch("clerk.cli.run_pipeline", return_value=(output_dir / "yt_Fast_Video_transcript.srt", output_dir / "yt_Fast_Video_resume.md", mock_res_meta)) as mock_run,
    ):
        result = runner.invoke(app, [yt_url, "--output-dir", str(output_dir)])

    # Assert
    assert result.exit_code == 0
    mock_subs.assert_called_once_with(yt_url, language="pt")
    mock_dl.assert_not_called()
    assert mock_run.call_args[1]["summarize_only"] is True
    assert (output_dir / "yt_Fast_Video_transcript.srt").exists()
    assert not sub_file.exists()


def test_cli_youtube_url_force_skips_subtitle_fast_path(tmp_path: Path) -> None:
    # Arrange
    mock_temp_file = tmp_path / "yt_download.wav"
    mock_temp_file.write_text("yt audio")
    yt_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    # Act
    with (
        patch("clerk.cli.download_youtube_subtitles") as mock_subs,
        patch("clerk.cli.download_youtube_audio", return_value=mock_temp_file) as mock_dl,
        patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/resume.md"), mock_res_meta)),
    ):
        result = runner.invoke(app, [yt_url, "--force"])

    # Assert
    assert result.exit_code == 0
    mock_subs.assert_not_called()
    mock_dl.assert_called_once_with(yt_url)


def test_cli_keyboard_interrupt(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    with patch("clerk.cli.run_pipeline", side_effect=KeyboardInterrupt()):
        result = runner.invoke(app, ["--target", str(input_file)])
        assert result.exit_code == 130
        assert "Process interrupted by user" in result.output


def test_cli_gpu_flag(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.is_gpu_available", return_value=True), \
         patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(input_file), "--gpu"])
        assert result.exit_code == 0
        mock_run.assert_called_once_with(
            input_path=input_file,
            output_dir=Path("output"),
            whisper_model="large-v3-turbo",
            whisper_device="cuda",
            whisper_compute_type="float16",
            llm_model="gemma4:e2b",
            language="pt",
            whisper_batch_size=4,
            is_video=False,
            verbose=False,
            transcribe_only=False,
            summarize_only=False,
            custom_prompt=None,
            custom_consolidation_prompt=None,
            resume=False,
        )


def test_cli_default_cpu_preset_uses_turbo(tmp_path: Path) -> None:
    # Arrange
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    # Act
    with patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(input_file)])

    # Assert
    assert result.exit_code == 0
    assert mock_run.call_args[1]["whisper_model"] == "large-v3-turbo"
    assert mock_run.call_args[1]["whisper_device"] == "cpu"


def test_cli_preset_override(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.is_gpu_available", return_value=True), \
         patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(input_file), "--preset", "gpu", "--whisper-model", "large-v3", "--whisper-batch-size", "4"])
        assert result.exit_code == 0
        mock_run.assert_called_once_with(
            input_path=input_file,
            output_dir=Path("output"),
            whisper_model="large-v3",
            whisper_device="cuda",
            whisper_compute_type="float16",
            llm_model="gemma4:e2b",
            language="pt",
            whisper_batch_size=4,
            is_video=False,
            verbose=False,
            transcribe_only=False,
            summarize_only=False,
            custom_prompt=None,
            custom_consolidation_prompt=None,
            resume=False,
        )




def test_cli_invalid_preset(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, ["--target", str(input_file), "--preset", "invalid_name"])
    assert result.exit_code == 1
    assert "Unknown preset 'invalid_name'" in result.output


def test_cli_gpu_disabled_in_cpu_mode(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    with patch("clerk.cli.is_gpu_available", return_value=False):
        # 1. Test --gpu flag when GPU is disabled
        result_gpu = runner.invoke(app, ["--target", str(input_file), "--gpu"])
        assert result_gpu.exit_code == 1
        assert "GPU execution is disabled or unavailable in CPU mode" in result_gpu.output

        # 2. Test --preset gpu when GPU is disabled
        result_preset = runner.invoke(app, ["--target", str(input_file), "--preset", "gpu"])
        assert result_preset.exit_code == 1
        assert "requires GPU execution, which is disabled or unavailable in CPU mode" in result_preset.output

        # 3. Test --whisper-device cuda when GPU is disabled
        result_device = runner.invoke(app, ["--target", str(input_file), "--whisper-device", "cuda"])
        assert result_device.exit_code == 1
        assert "--whisper-device cuda' was specified, but GPU execution is disabled or unavailable in CPU mode" in result_device.output


def test_cli_does_not_warn_container_when_running_cpu_with_enable_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import clerk

    assert clerk.__version__ == "3.2.0"
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    monkeypatch.setenv("ENABLE_GPU", "true")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.is_gpu_available", return_value=True), \
         patch("clerk.cli.run_pipeline", return_value=(Path("out.srt"), Path("out.md"), mock_res_meta)):
        result = runner.invoke(app, ["--target", str(input_file), "--preset", "cpu"])
        assert result.exit_code == 0
        assert "Warning: Running in CPU mode inside a GPU-enabled container" not in result.output


def test_cli_meeting_flag(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(Path("out/sample_transcript.srt"), Path("out/sample_meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(input_file), "--meeting"])
        assert result.exit_code == 0
        mock_run.assert_called_once()
        assert mock_run.call_args[1]["is_video"] is False


def test_cli_video_and_meeting_mutually_exclusive(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, ["--target", str(input_file), "--video", "--meeting"])
    assert result.exit_code == 1
    assert "Cannot specify both --video and --meeting options simultaneously" in result.output


def test_cli_gpu_and_fast_mutually_exclusive(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, ["--target", str(input_file), "--gpu", "--fast"])
    assert result.exit_code == 1
    assert "Cannot specify both --gpu and --fast options simultaneously" in result.output


def test_cli_invalid_batch_size(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, ["--target", str(input_file), "--whisper-batch-size", "0"])
    assert result.exit_code == 1
    assert "--whisper-batch-size must be a positive integer" in result.output


def test_cli_invalid_compute_type(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, ["--target", str(input_file), "--whisper-compute-type", "invalid_type"])
    assert result.exit_code == 1
    assert "Invalid --whisper-compute-type 'invalid_type'" in result.output


def test_cli_invalid_device(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, ["--target", str(input_file), "--whisper-device", "invalid_dev"])
    assert result.exit_code == 1
    assert "Invalid --whisper-device 'invalid_dev'" in result.output


def test_cli_upfront_option_validation_before_download() -> None:
    # Option error must be caught BEFORE attempting YouTube download
    yt_url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    with patch("clerk.cli.download_youtube_audio") as mock_dl:
        result = runner.invoke(app, ["--target", yt_url, "--whisper-batch-size", "0"])
        assert result.exit_code == 1
        assert "--whisper-batch-size must be a positive integer" in result.output
        mock_dl.assert_not_called()


def test_cli_cpu_float16_not_supported(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, ["--target", str(input_file), "-p", "cpu", "--whisper-compute-type", "float16"])
    assert result.exit_code == 1
    assert "requires GPU (cuda)" in result.output


def test_cli_transcribe_only_and_summarize_only_mutually_exclusive(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, ["--target", str(input_file), "--transcribe-only", "--summarize-only"])
    assert result.exit_code == 1
    assert "Cannot specify both --transcribe-only and --summarize-only options simultaneously" in result.output


def test_cli_transcribe_only_flag(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {"llm_model": "skipped"}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(Path("out/sample_transcript.srt"), None, mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(input_file), "--transcribe-only"])
        assert result.exit_code == 0
        clean_out = _clean_output(result.output)
        assert "Summary          : N/A (skipped)" in clean_out
        assert mock_run.call_args[1]["transcribe_only"] is True
        assert mock_run.call_args[1]["summarize_only"] is False


def test_cli_summarize_only_flag(tmp_path: Path) -> None:
    srt_file = tmp_path / "sample_transcript.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:02,000\nMock srt")
    mock_res_meta = {"timings": {}, "models": {"whisper_model": "skipped"}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(srt_file, Path("out/sample_meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(srt_file), "--summarize-only"])
        assert result.exit_code == 0
        clean_out = _clean_output(result.output)
        assert "Whisper          : Skipped" in clean_out
        assert mock_run.call_args[1]["transcribe_only"] is False
        assert mock_run.call_args[1]["summarize_only"] is True


def test_cli_srt_target_auto_summarize_only(tmp_path: Path) -> None:
    srt_file = tmp_path / "meeting_transcript.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:02,000\nMock srt content")
    mock_res_meta = {"timings": {}, "models": {"whisper_model": "skipped"}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(srt_file, Path("out/meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(srt_file)])
        assert result.exit_code == 0
        assert mock_run.call_args[1]["summarize_only"] is True


def test_prompt_pipeline_recovery_interactive() -> None:
    from clerk.cli import _prompt_pipeline_recovery

    with patch("sys.stdin.isatty", return_value=False):
        llm, _whisper, _compute, _dev, retry = _prompt_pipeline_recovery(
            RuntimeError("test error"), "llm1", "whisper1", "int8", "cpu"
        )
        assert retry is False
        assert llm == "llm1"


def test_cli_startup_banner_rendered(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)):
        result = runner.invoke(app, ["--target", str(input_file)])
        assert result.exit_code == 0
        clean_out = _clean_output(result.output)
        assert "clerk v3.2.0" in clean_out


def test_cli_summary_markdown_preview(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    summary_file = tmp_path / "meeting_points.md"
    summary_file.write_text("# Contexto\nResumo da reunião executiva.\n")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), summary_file, mock_res_meta)):
        result = runner.invoke(app, ["--target", str(input_file)])
        assert result.exit_code == 0
        clean_out = _clean_output(result.output)
        assert "meeting_points.md" in clean_out
        assert "Resumo da reunião executiva" in clean_out

def test_cli_custom_prompt_flags(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    prompt_file = tmp_path / "custom_p.txt"
    prompt_file.write_text("My custom prompt template")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(input_file), "--prompt-file", str(prompt_file)])
        assert result.exit_code == 0
        assert mock_run.call_args[1]["custom_prompt"] == "My custom prompt template"


def test_cli_prompt_and_prompt_file_mutually_exclusive(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    prompt_file = tmp_path / "custom_p.txt"
    prompt_file.write_text("My custom prompt template")

    result = runner.invoke(
        app,
        ["--target", str(input_file), "--prompt", "inline prompt", "--prompt-file", str(prompt_file)],
    )
    assert result.exit_code == 1
    assert "Cannot specify both --prompt and --prompt-file options simultaneously" in result.output


def test_cli_resume_flag(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(input_file), "--resume"])
        assert result.exit_code == 0
        assert mock_run.call_args[1]["resume"] is True


def test_cli_force_flag(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, ["--target", str(input_file), "-f"])
        assert result.exit_code == 0
        assert mock_run.call_args[1]["resume"] is False


def test_cli_resume_and_force_mutually_exclusive(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, ["--target", str(input_file), "--resume", "--force"])
    assert result.exit_code == 1
    assert "Cannot specify both --resume and --force simultaneously" in result.output


def test_cli_verbose_configuration_output(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)):
        result = runner.invoke(app, ["--target", str(input_file), "--verbose", "--resume"])
        assert result.exit_code == 0
        clean_out = _clean_output(result.output)
        assert "--- Configuration ---" in clean_out
        assert "Target:" in clean_out
        assert "Resume: True" in clean_out
        assert "Force: False" in clean_out


def test_cli_positional_target_argument(tmp_path: Path) -> None:
    # Arrange
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    # Act
    with patch("clerk.cli.run_pipeline", return_value=(Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)) as mock_run:
        result = runner.invoke(app, [str(input_file)])

    # Assert
    assert result.exit_code == 0
    assert mock_run.call_args[1]["input_path"] == input_file


def test_cli_recovery_retries_with_resume(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    side_effects = [RuntimeError("summarization failed"), (Path("out/transcript.srt"), Path("out/meeting_points.md"), mock_res_meta)]
    with patch("clerk.cli.run_pipeline", side_effect=side_effects) as mock_run, \
         patch("clerk.cli._prompt_pipeline_recovery", return_value=("new-llm", "tiny", "int8", "cpu", True)):
        result = runner.invoke(app, ["--target", str(input_file)])
        assert result.exit_code == 0
        assert mock_run.call_count == 2
        # First attempt: resume=False
        assert mock_run.call_args_list[0][1]["resume"] is False
        # Retry attempt: resume=True
        assert mock_run.call_args_list[1][1]["resume"] is True







def test_cli_interactive_flag_works_without_experimental_flag(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    summary_file = tmp_path / "sample_ata.md"
    summary_file.write_text("## Contexto\n* Reunião.\n")

    with (
        patch("clerk.cli.run_pipeline", return_value=(None, summary_file, {"timings": {}, "models": {}, "word_counts": {}})),
        patch("clerk.cli.run_interactive_session") as mock_interactive,
    ):
        result = runner.invoke(app, [str(input_file), "-i"])

    assert result.exit_code == 0
    mock_interactive.assert_called_once()


def test_cli_md_target_works_without_experimental_flag(tmp_path: Path) -> None:
    summary_file = tmp_path / "reuniao_ata.md"
    summary_file.write_text("## Contexto\n* Ata existente.\n")

    with patch("clerk.cli.run_interactive_session") as mock_interactive:
        result = runner.invoke(app, [str(summary_file)])

    assert result.exit_code == 0
    mock_interactive.assert_called_once()


def test_cli_interactive_flag_launches_session_after_pipeline(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")
    summary_file = tmp_path / "sample_ata.md"
    summary_file.write_text("## Contexto\n- Reunião.\n")
    srt_file = tmp_path / "sample_transcript.srt"
    srt_file.write_text("1\n00:00:01,000 --> 00:00:03,000\nOi\n")
    mock_res_meta = {"timings": {}, "models": {}, "word_counts": {}}

    with (
        patch("clerk.cli.run_pipeline", return_value=(srt_file, summary_file, mock_res_meta)),
        patch("clerk.cli.run_interactive_session") as mock_interactive,
    ):
        result = runner.invoke(app, [str(input_file), "--experimental", "-i"])
        assert result.exit_code == 0
        mock_interactive.assert_called_once_with(
            summary_path=summary_file,
            srt_path=srt_file,
            llm_model="LiquidAI/lfm2.5-1.2b-instruct",
            language="pt",
            is_video=False,
            is_gpu=False,
        )


def test_cli_md_target_auto_enables_interactive_only_mode(tmp_path: Path) -> None:
    summary_file = tmp_path / "reuniao_ata.md"
    summary_file.write_text("## Contexto\n- Ata existente.\n")
    srt_file = tmp_path / "reuniao_transcript.srt"
    srt_file.write_text("1\n00:00:01,000 --> 00:00:03,000\nOi\n")

    with (
        patch("clerk.cli.run_pipeline") as mock_run,
        patch("clerk.cli.run_interactive_session") as mock_interactive,
    ):
        result = runner.invoke(app, [str(summary_file), "--experimental"])
        assert result.exit_code == 0
        mock_run.assert_not_called()
        mock_interactive.assert_called_once_with(
            summary_path=summary_file,
            srt_path=srt_file,
            llm_model="LiquidAI/lfm2.5-1.2b-instruct",
            language="pt",
            is_video=False,
            is_gpu=False,
        )


def test_cli_md_target_with_explicit_srt_flag(tmp_path: Path) -> None:
    summary_file = tmp_path / "video_resume.md"
    summary_file.write_text("## Resumo geral\n- Resumo.\n")
    custom_srt = tmp_path / "custom.srt"
    custom_srt.write_text("1\n00:00:01,000 --> 00:00:03,000\nOi\n")

    with patch("clerk.cli.run_interactive_session") as mock_interactive:
        result = runner.invoke(app, [str(summary_file), "--experimental", "--srt", str(custom_srt)])
        assert result.exit_code == 0
        mock_interactive.assert_called_once_with(
            summary_path=summary_file,
            srt_path=custom_srt,
            llm_model="LiquidAI/lfm2.5-1.2b-instruct",
            language="pt",
            is_video=True,
            is_gpu=False,
        )


def test_cli_transcribe_only_and_interactive_mutually_exclusive(tmp_path: Path) -> None:
    input_file = tmp_path / "sample.mp3"
    input_file.write_text("mock audio content")

    result = runner.invoke(app, [str(input_file), "--transcribe-only", "--experimental", "--interactive"])
    assert result.exit_code == 1
    assert "Cannot specify both --transcribe-only and --interactive options simultaneously" in result.output


def test_cli_nonexistent_srt_flag_fails(tmp_path: Path) -> None:
    summary_file = tmp_path / "reuniao_ata.md"
    summary_file.write_text("## Contexto\n- Ata.\n")

    result = runner.invoke(app, [str(summary_file), "--experimental", "--srt", str(tmp_path / "missing.srt")])
    assert result.exit_code == 1
    assert "SRT file does not exist" in result.output



def test_cli_context_and_glossary_flags_forwarded_to_pipeline(tmp_path: Path) -> None:
    audio_file = tmp_path / "call.mp3"
    audio_file.write_bytes(b"fake audio")
    ctx_file = tmp_path / "team_context.md"
    ctx_file.write_text("## Participantes\nJoão, Maria\n## Contexto\nProjeto SERPRO.\n", encoding="utf-8")
    summary_file = tmp_path / "call_ata.md"
    summary_file.write_text("## Contexto\n* Projeto SERPRO.\n", encoding="utf-8")

    with (
        patch("clerk.cli.run_pipeline", return_value=(None, summary_file, {})) as mock_run,
        patch("clerk.cli.is_gpu_available", return_value=False),
    ):
        result = runner.invoke(
            app,
            [
                str(audio_file),
                "--context-file",
                str(ctx_file),
                "--context",
                "Prazo em dezembro.",
                "--glossary",
                "SERPRO, LGPD",
            ],
        )

    assert result.exit_code == 0
    called_ctx = mock_run.call_args.kwargs.get("meeting_context")
    assert called_ctx is not None
    assert called_ctx.participants == ["João", "Maria"]
    assert "Projeto SERPRO." in called_ctx.background
    assert "Prazo em dezembro." in called_ctx.background
    assert "SERPRO" in called_ctx.glossary
    assert "LGPD" in called_ctx.glossary



def test_cli_step0_healthcheck_failure_aborts_before_pipeline(tmp_path: Path) -> None:
    audio_file = tmp_path / "call.mp3"
    audio_file.write_bytes(b"fake audio")
    failed_report = HealthCheckReport(
        items=(HealthCheckItem("Ollama Server", False, "Cannot connect to Ollama at http://127.0.0.1:11434"),)
    )

    with (
        patch("clerk.cli.run_healthcheck", return_value=failed_report) as mock_hc,
        patch("clerk.cli.run_pipeline") as mock_run,
        patch("clerk.cli.is_gpu_available", return_value=False),
    ):
        result = runner.invoke(app, [str(audio_file)])

    assert result.exit_code != 0
    mock_hc.assert_called_once()
    mock_run.assert_not_called()
    assert "Preflight Healthcheck" in _clean_output(result.output)


def test_cli_skip_healthcheck_bypasses_step0(tmp_path: Path) -> None:
    audio_file = tmp_path / "call.mp3"
    audio_file.write_bytes(b"fake audio")
    summary_file = tmp_path / "call_ata.md"
    summary_file.write_text("## Contexto\n* OK.\n", encoding="utf-8")

    with (
        patch("clerk.cli.run_healthcheck") as mock_hc,
        patch("clerk.cli.run_pipeline", return_value=(None, summary_file, {})) as mock_run,
        patch("clerk.cli.is_gpu_available", return_value=False),
    ):
        result = runner.invoke(app, [str(audio_file), "--skip-healthcheck"])

    assert result.exit_code == 0
    mock_hc.assert_not_called()
    mock_run.assert_called_once()



def test_cli_consolidate_flag_removes_temp_files_after_pipeline(tmp_path: Path) -> None:
    audio_file = tmp_path / "call.mp3"
    audio_file.write_bytes(b"fake audio")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    summary_file = out_dir / "call_ata.md"
    meta_file = out_dir / "call_metadata.json"
    srt_file = out_dir / "call_transcript.srt"
    wav_file = out_dir / "call_normalized.wav"
    for f in (summary_file, meta_file, srt_file, wav_file):
        f.write_text("ok", encoding="utf-8")

    with (
        patch("clerk.cli.run_pipeline", return_value=(srt_file, summary_file, {})),
        patch("clerk.cli.is_gpu_available", return_value=False),
    ):
        result = runner.invoke(app, [str(audio_file), "--output-dir", str(out_dir), "--consolidate"])

    assert result.exit_code == 0
    assert not wav_file.exists()
    assert summary_file.exists()
    assert meta_file.exists()
    assert srt_file.exists()


def test_cli_import_does_not_eagerly_load_heavy_dependencies() -> None:
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, clerk.cli; "
            "assert 'faster_whisper' not in sys.modules, 'faster_whisper loaded eagerly'; "
            "assert 'questionary' not in sys.modules, 'questionary loaded eagerly'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_cli_version_flag() -> None:
    from clerk import __version__

    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"clerk {__version__}" in result.output


def test_cli_youtube_missing_subtitles_warns_whisper_fallback(tmp_path: Path) -> None:
    downloaded = tmp_path / "video.m4a"
    downloaded.write_bytes(b"audio")
    summary_file = tmp_path / "video_resume.md"
    summary_file.write_text("## Resumo geral\n* Ok.\n", encoding="utf-8")

    with (
        patch("clerk.cli.download_youtube_subtitles", return_value=None),
        patch("clerk.cli.download_youtube_audio", return_value=downloaded),
        patch("clerk.cli.run_pipeline", return_value=(None, summary_file, {})),
        patch("clerk.cli.is_gpu_available", return_value=False),
    ):
        result = runner.invoke(app, ["https://youtu.be/v3yiCJl77U8", "--output-dir", str(tmp_path)])

    assert result.exit_code == 0
    clean_out = _clean_output(result.output)
    assert clean_out.count("No YouTube subtitles available") == 1
    assert "faster-whisper" in clean_out


def test_cli_gpu_auto_sizes_whisper_batch_size_from_healthcheck(tmp_path: Path) -> None:
    from clerk.gpu_vram import GpuMemoryInfo, estimate_whisper_batch_size

    audio = tmp_path / "meeting.mp3"
    audio.write_bytes(b"audio")
    gpu = GpuMemoryInfo(name="RTX 3060", free_mb=10000, total_mb=12288)
    est = estimate_whisper_batch_size(gpu, "large-v3-turbo", "float16")
    report = HealthCheckReport(
        items=(HealthCheckItem("Whisper GPU (CUDA)", True, "auto ok"),),
        recommended_whisper_batch_size=12,
        gpu_vram_estimate=est,
    )

    with (
        patch("clerk.cli.is_gpu_available", return_value=True),
        patch("clerk.cli.run_healthcheck", return_value=report),
        patch("clerk.cli.run_pipeline", return_value=(None, None, {})) as mock_run,
    ):
        result = runner.invoke(app, [str(audio), "--gpu", "--output-dir", str(tmp_path)])

    assert result.exit_code == 0
    assert mock_run.call_args.kwargs["whisper_batch_size"] == 12
    assert "GPU auto batch_size=12" in _clean_output(result.output)


@pytest.mark.parametrize(
    ("choice", "expected_code", "expected_batch"),
    [
        (8, 0, 8),
        (16, 0, 16),
        (None, 130, None),
    ],
)
def test_cli_gpu_explicit_batch_exceeding_vram_prompts_clamp(
    tmp_path: Path,
    choice: int | None,
    expected_code: int,
    expected_batch: int | None,
) -> None:
    from clerk.gpu_vram import GpuMemoryInfo, estimate_whisper_batch_size

    audio = tmp_path / "meeting.mp3"
    audio.write_bytes(b"audio")
    gpu = GpuMemoryInfo(name="RTX 3060", free_mb=6000, total_mb=12288)
    est = estimate_whisper_batch_size(gpu, "large-v3-turbo", "float16")
    report = HealthCheckReport(
        items=(HealthCheckItem("Whisper GPU (CUDA)", True, "exceeds VRAM", warning=True),),
        recommended_whisper_batch_size=8,
        batch_size_exceeds_vram=True,
        gpu_vram_estimate=est,
    )

    with (
        patch("clerk.cli.is_gpu_available", return_value=True),
        patch("clerk.cli.run_healthcheck", return_value=report),
        patch("clerk.cli.prompt_batch_size_clamp", return_value=choice) as mock_prompt,
        patch("clerk.cli.run_pipeline", return_value=(None, None, {})) as mock_run,
    ):
        result = runner.invoke(
            app,
            [str(audio), "--gpu", "--whisper-batch-size", "16", "--output-dir", str(tmp_path)],
        )

    assert result.exit_code == expected_code
    mock_prompt.assert_called_once()
    if expected_batch is None:
        mock_run.assert_not_called()
    else:
        assert mock_run.call_args.kwargs["whisper_batch_size"] == expected_batch
