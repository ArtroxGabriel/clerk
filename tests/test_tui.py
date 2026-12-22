from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from clerk.interactive import run_interactive_session

SAMPLE_ATA = "## Contexto\n* Reunião sobre Kubernets.\n\n## Decisões\n* Adiar deploy.\n"
SAMPLE_SRT = "1\n00:00:01,000 --> 00:00:04,000\nDiscutimos Kubernets hoje.\n"


def test_run_interactive_session_wires_callbacks_and_cleans_up(tmp_path: Path) -> None:
    ata_path = tmp_path / "sprint_ata.md"
    srt_path = tmp_path / "sprint_transcript.srt"
    ata_path.write_text(SAMPLE_ATA, encoding="utf-8")
    srt_path.write_text(SAMPLE_SRT, encoding="utf-8")

    mock_backend = MagicMock()
    mock_backend.generate.return_value = "## Contexto\n* Reunião sobre Kubernetes.\n"
    captured: dict[str, object] = {}

    def fake_run_tui(
        summary_p: str,
        srt_p: str | None,
        ctx_p: str,
        llm_model: str,
        is_video: bool,
        is_gpu: bool,
        on_refine_section,
        on_regenerate,
        on_preview_replace,
        on_apply_replace,
    ) -> None:
        captured["summary_p"] = summary_p
        captured["srt_p"] = srt_p
        captured["ctx_p"] = ctx_p
        captured["llm_model"] = llm_model
        captured["is_video"] = is_video
        captured["is_gpu"] = is_gpu

        # Exercise preview + apply replace callbacks (including invalid regex handling)
        ata_hits, srt_hits, samples, err = on_preview_replace("Kubernets", "Kubernetes", SAMPLE_ATA, SAMPLE_SRT, False, True, False)
        assert ata_hits == 1
        assert srt_hits == 1
        assert err is None
        assert len(samples) >= 1

        _, _, _, bad_err = on_preview_replace("[unclosed", "x", SAMPLE_ATA, None, False, False, True)
        assert bad_err is not None

        a_hits, s_hits, backup_created, updated = on_apply_replace("Kubernets", "Kubernetes", False, True, False)
        assert a_hits == 1
        assert s_hits == 1
        assert backup_created is True
        assert "Kubernetes" in updated

        # Exercise section refinement & regenerate callbacks
        refined = on_refine_section(updated, "Contexto", "Atualize o contexto")
        assert "Kubernetes" in refined

        with patch("clerk.interactive.regenerate_ata_with_context", return_value="## Contexto\n* Regerado.\n") as mock_regen:
            regenerated = on_regenerate()
            assert "Regerado" in regenerated
            mock_regen.assert_called_once()

    with (
        patch("clerk.interactive.sys.stdin.isatty", return_value=True),
        patch("clerk.interactive.sys.stdout.isatty", return_value=True),
        patch("clerk.interactive._core.run_tui", side_effect=fake_run_tui),
    ):
        run_interactive_session(
            summary_path=ata_path,
            srt_path=srt_path,
            llm_model="gemma4:e2b",
            language="pt",
            is_video=False,
            is_gpu=True,
            backend=mock_backend,
        )

    assert captured["summary_p"] == str(ata_path)
    assert captured["srt_p"] == str(srt_path)
    mock_backend.cleanup.assert_called_once()


def test_run_interactive_session_regenerate_without_srt_raises(tmp_path: Path) -> None:
    ata_path = tmp_path / "notes_ata.md"
    ata_path.write_text(SAMPLE_ATA, encoding="utf-8")
    mock_backend = MagicMock()

    def fake_run_tui(*args) -> None:
        on_regenerate = args[7]
        with pytest.raises(FileNotFoundError):
            on_regenerate()

    with (
        patch("clerk.interactive.sys.stdin.isatty", return_value=True),
        patch("clerk.interactive.sys.stdout.isatty", return_value=True),
        patch("clerk.interactive._core.run_tui", side_effect=fake_run_tui),
    ):
        run_interactive_session(
            summary_path=ata_path,
            srt_path=None,
            backend=mock_backend,
        )

    mock_backend.cleanup.assert_called_once()


def test_run_interactive_session_skips_ollama_unload_when_llm_unused(tmp_path: Path) -> None:
    from clerk.backends import OllamaBackend

    ata_path = tmp_path / "local_edits_ata.md"
    ata_path.write_text(SAMPLE_ATA, encoding="utf-8")
    real_backend = OllamaBackend(model_name="gemma4:e2b")

    with (
        patch("clerk.interactive.sys.stdin.isatty", return_value=True),
        patch("clerk.interactive.sys.stdout.isatty", return_value=True),
        patch("clerk.interactive._core.run_tui"),
        patch.object(real_backend, "cleanup") as mock_cleanup,
    ):
        run_interactive_session(
            summary_path=ata_path,
            srt_path=None,
            llm_model="gemma4:e2b",
            backend=real_backend,
        )

    mock_cleanup.assert_not_called()
