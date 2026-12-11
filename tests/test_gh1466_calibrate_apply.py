"""Regression tests for GH-1466: ``socr benchmark calibrate --apply`` config preservation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from socr.benchmark.runner import BenchmarkResults, EngineRun
from socr.benchmark.scorer import DocumentScore, PageScore
from socr.cli import cli
from socr.core.result import DocumentStatus, EngineResult, FailureMode, PageOutput, PageStatus


def _make_scored_run(paper: str, engine: str, wer: float) -> EngineRun:
    result = EngineResult(
        document_path=Path(f"/tmp/{paper}.pdf"),
        engine=engine,
        status=DocumentStatus.SUCCESS,
        failure_mode=FailureMode.NONE,
        pages=[
            PageOutput(
                page_num=0,
                text="sample text",
                status=PageStatus.SUCCESS,
                engine=engine,
                processing_time=1.0,
            )
        ],
        processing_time=1.0,
    )
    score = DocumentScore(
        paper_name=paper,
        engine=engine,
        pages=[
            PageScore(
                page_num=1,
                word_error_rate=wer,
                character_error_rate=wer / 2,
                normalized_edit_similarity=1.0 - wer / 2,
                word_count_ratio=1.0,
            )
        ],
        overall_wer=wer,
        overall_cer=wer / 2,
        overall_nes=1.0 - wer / 2,
        processing_time=1.0,
    )
    return EngineRun(paper_name=paper, engine=engine, result=result, score=score)


def _write_results(path: Path, runs: list[EngineRun]) -> Path:
    BenchmarkResults(runs=runs).save(path)
    return path


class TestCalibrateApply:
    def test_preserves_unrelated_keys_and_updates_engines(self, tmp_path: Path) -> None:
        results_path = _write_results(
            tmp_path / "results.json",
            [
                _make_scored_run("paper_1", "gemini", wer=0.05),
                _make_scored_run("paper_1", "deepseek", wer=0.18),
            ],
        )
        config_path = tmp_path / "config.yaml"
        existing = {
            "primary_engine": "nougat",
            "fallback_chain": ["marker"],
            "judge_backend": "heuristic",
            "native_only": True,
            "qwen_model": "qwen3-vl:30b-a3b-instruct",
            "custom_key": {"nested": [1, 2]},
        }
        config_path.write_text(yaml.safe_dump(existing, sort_keys=False), encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "benchmark",
                "calibrate",
                "--results-file",
                str(results_path),
                "--apply",
                str(config_path),
            ],
        )

        assert result.exit_code == 0, result.output
        updated = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert updated["primary_engine"] == "gemini"
        assert updated["fallback_chain"] == ["deepseek"]
        assert updated["judge_backend"] == "heuristic"
        assert updated["native_only"] is True
        assert updated["qwen_model"] == "qwen3-vl:30b-a3b-instruct"
        assert updated["custom_key"] == {"nested": [1, 2]}
        assert list(tmp_path.glob("*.tmp")) == []

    def test_creates_new_config_when_missing(self, tmp_path: Path) -> None:
        results_path = _write_results(
            tmp_path / "results.json",
            [
                _make_scored_run("paper_1", "gemini", wer=0.04),
                _make_scored_run("paper_1", "marker", wer=0.12),
            ],
        )
        config_path = tmp_path / "nested" / "config.yaml"

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "benchmark",
                "calibrate",
                "--results-file",
                str(results_path),
                "--apply",
                str(config_path),
            ],
        )

        assert result.exit_code == 0, result.output
        created = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert created == {
            "primary_engine": "gemini",
            "fallback_chain": ["marker"],
        }

    def test_refuses_invalid_yaml_without_clobbering(self, tmp_path: Path) -> None:
        results_path = _write_results(
            tmp_path / "results.json",
            [_make_scored_run("paper_1", "gemini", wer=0.05)],
        )
        config_path = tmp_path / "config.yaml"
        original_text = "judge_backend: [unclosed\n"
        config_path.write_text(original_text, encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "benchmark",
                "calibrate",
                "--results-file",
                str(results_path),
                "--apply",
                str(config_path),
            ],
        )

        assert result.exit_code != 0
        assert "invalid yaml" in result.output.lower()
        assert config_path.read_text(encoding="utf-8") == original_text

    @pytest.mark.parametrize(
        "raw_content",
        [
            "- gemini\n- deepseek\n",
            "just a scalar string\n",
            "null\n",
            "",
        ],
    )
    def test_refuses_non_mapping_yaml_without_clobbering(
        self, tmp_path: Path, raw_content: str
    ) -> None:
        results_path = _write_results(
            tmp_path / "results.json",
            [_make_scored_run("paper_1", "gemini", wer=0.05)],
        )
        config_path = tmp_path / "config.yaml"
        config_path.write_text(raw_content, encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "benchmark",
                "calibrate",
                "--results-file",
                str(results_path),
                "--apply",
                str(config_path),
            ],
        )

        assert result.exit_code != 0
        assert "mapping" in result.output.lower()
        assert config_path.read_text(encoding="utf-8") == raw_content

    def test_refuses_empty_calibration_without_clobbering(self, tmp_path: Path) -> None:
        results_path = _write_results(tmp_path / "results.json", [])
        config_path = tmp_path / "config.yaml"
        original_text = yaml.safe_dump(
            {
                "primary_engine": "nougat",
                "fallback_chain": ["marker"],
                "judge_backend": "heuristic",
            },
            sort_keys=False,
        )
        config_path.write_text(original_text, encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "benchmark",
                "calibrate",
                "--results-file",
                str(results_path),
                "--apply",
                str(config_path),
            ],
        )

        assert result.exit_code != 0
        assert "no calibrated" in result.output.lower()
        assert config_path.read_text(encoding="utf-8") == original_text

    def test_refuses_empty_calibration_when_target_missing(self, tmp_path: Path) -> None:
        results_path = _write_results(tmp_path / "results.json", [])
        config_path = tmp_path / "missing_dir" / "config.yaml"

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "benchmark",
                "calibrate",
                "--results-file",
                str(results_path),
                "--apply",
                str(config_path),
            ],
        )

        assert result.exit_code != 0
        assert "no calibrated" in result.output.lower()
        assert not config_path.exists()
        assert not config_path.parent.exists()

    def test_refuses_unknown_only_engines_without_clobbering(self, tmp_path: Path) -> None:
        results_path = _write_results(
            tmp_path / "results.json",
            [_make_scored_run("paper_1", "nonexistent_engine", wer=0.01)],
        )
        config_path = tmp_path / "config.yaml"
        original_text = "judge_backend: heuristic\nprimary_engine: nougat\n"
        config_path.write_text(original_text, encoding="utf-8")

        runner = CliRunner()
        result = runner.invoke(
            cli,
            [
                "benchmark",
                "calibrate",
                "--results-file",
                str(results_path),
                "--apply",
                str(config_path),
            ],
        )

        assert result.exit_code != 0
        assert "no calibrated" in result.output.lower()
        assert config_path.read_text(encoding="utf-8") == original_text

    def test_atomic_replace_failure_leaves_existing_config_intact(self, tmp_path: Path) -> None:
        results_path = _write_results(
            tmp_path / "results.json",
            [_make_scored_run("paper_1", "gemini", wer=0.05)],
        )
        config_path = tmp_path / "config.yaml"
        original_text = "judge_backend: heuristic\nprimary_engine: nougat\n"
        config_path.write_text(original_text, encoding="utf-8")

        runner = CliRunner()
        with patch("socr.cli_benchmark.os.replace", side_effect=OSError("disk full")):
            result = runner.invoke(
                cli,
                [
                    "benchmark",
                    "calibrate",
                    "--results-file",
                    str(results_path),
                    "--apply",
                    str(config_path),
                ],
            )

        assert result.exit_code != 0
        assert config_path.read_text(encoding="utf-8") == original_text
        assert list(tmp_path.glob("*.tmp")) == []
        assert list(tmp_path.glob(".*.tmp")) == []


def test_calibrate_apply_preserves_symlink_and_file_mode(tmp_path: Path) -> None:
    """Fable/Astra P1: applying to a symlinked config writes through the symlink
    without detaching it, and preserves the existing file permissions."""
    import os

    results_path = _write_results(tmp_path / "results.json", [_make_scored_run("p1", "qwen", 0.02)])
    real_cfg = tmp_path / "real_config.yaml"
    real_cfg.write_text("judge_backend: heuristic\ncustom_flag: true\n", encoding="utf-8")
    os.chmod(real_cfg, 0o644)
    link_cfg = tmp_path / "config.yaml"
    link_cfg.symlink_to(real_cfg)

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["benchmark", "calibrate", "--results-file", str(results_path), "--apply", str(link_cfg)],
    )
    assert res.exit_code == 0, res.output
    assert link_cfg.is_symlink(), "symlink was replaced by a regular file"
    assert link_cfg.resolve() == real_cfg.resolve()
    assert (real_cfg.stat().st_mode & 0o777) == 0o644
    loaded = yaml.safe_load(real_cfg.read_text(encoding="utf-8"))
    assert loaded["judge_backend"] == "heuristic"
    assert loaded["custom_flag"] is True
    assert loaded["primary_engine"] == "qwen"


def test_calibrate_apply_refuses_valid_profile_with_unusable_chain(tmp_path: Path) -> None:
    """Fable/Astra P1: a valid profile paired with only unknown engines in
    recommended_chain must refuse cleanly without overwriting the user's file."""
    from socr.benchmark.calibrate import CalibrationReport, EngineProfile, RepairCalibrator

    results_path = _write_results(tmp_path / "results.json", [_make_scored_run("p1", "qwen", 0.02)])
    cfg_path = tmp_path / "config.yaml"
    original = "primary_engine: gemini\njudge_backend: heuristic\n"
    cfg_path.write_text(original, encoding="utf-8")

    bad_report = CalibrationReport(
        profiles=[
            EngineProfile(
                engine="qwen",
                category_wer={"printed": 0.05},
                avg_processing_time=1.0,
            )
        ],
        recommended_chain={"printed": ["nonexistent_engine_xyz"]},
    )
    runner = CliRunner()
    with patch.object(RepairCalibrator, "calibrate", return_value=bad_report):
        res = runner.invoke(
            cli,
            [
                "benchmark",
                "calibrate",
                "--results-file",
                str(results_path),
                "--apply",
                str(cfg_path),
            ],
        )
    assert res.exit_code != 0
    assert cfg_path.read_text(encoding="utf-8") == original
