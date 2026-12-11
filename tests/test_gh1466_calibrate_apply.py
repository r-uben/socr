"""Regression tests for GH-1466: ``socr benchmark calibrate --apply`` config preservation."""

from __future__ import annotations

import os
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
            "hpc": {"enabled": True, "vllm_url": "http://localhost:8000"},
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
        assert "primary_engine: nougat -> gemini" in result.output
        assert "fallback_chain: ['marker'] -> ['deepseek']" in result.output
        assert "without preserving comments" in result.output.lower()
        updated = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert updated["primary_engine"] == "gemini"
        assert updated["fallback_chain"] == ["deepseek"]
        assert updated["judge_backend"] == "heuristic"
        assert updated["native_only"] is True
        assert updated["qwen_model"] == "qwen3-vl:30b-a3b-instruct"
        assert updated["hpc"] == {"enabled": True, "vllm_url": "http://localhost:8000"}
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
            "123\n",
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
    results_path = _write_results(tmp_path / "results.json", [_make_scored_run("p1", "qwen", 0.02)])
    real_cfg = tmp_path / "real_config.yaml"
    real_cfg.write_text("judge_backend: heuristic\nnative_only: true\n", encoding="utf-8")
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
    assert loaded["native_only"] is True
    assert loaded["primary_engine"] == "qwen"


def test_calibrate_apply_accepts_valid_profile_with_unusable_chain(tmp_path: Path) -> None:
    """GH-1485 item 5: apply_to_config writes from profiles, not recommended_chain,
    so valid scored profiles apply cleanly even if recommended_chain has an odd value."""
    from socr.benchmark.calibrate import CalibrationReport, EngineProfile, RepairCalibrator

    results_path = _write_results(tmp_path / "results.json", [_make_scored_run("p1", "qwen", 0.02)])
    cfg_path = tmp_path / "config.yaml"
    original = "primary_engine: gemini\njudge_backend: heuristic\n"
    cfg_path.write_text(original, encoding="utf-8")

    report = CalibrationReport(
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
    with patch.object(RepairCalibrator, "calibrate", return_value=report):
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
    assert res.exit_code == 0, res.output
    assert "_all: gemini -> qwen" not in res.output
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert loaded["primary_engine"] == "qwen"
    assert loaded["fallback_chain"] == []
    assert loaded["judge_backend"] == "heuristic"


def _make_unscored_run(paper: str, engine: str) -> EngineRun:
    result = EngineResult(
        document_path=Path(f"/tmp/{paper}.pdf"),
        engine=engine,
        status=DocumentStatus.ERROR,
        failure_mode=FailureMode.CLI_ERROR,
        pages=[],
        processing_time=1.0,
    )
    return EngineRun(paper_name=paper, engine=engine, result=result, score=None)


def test_calibrate_apply_refuses_all_unscored_profiles(tmp_path: Path) -> None:
    """GH-1485 item 1: unscored profiles (empty category_wer) must be refused."""
    results_path = _write_results(
        tmp_path / "results.json",
        [_make_unscored_run("p1", "qwen"), _make_unscored_run("p1", "gemini")],
    )
    cfg_path = tmp_path / "config.yaml"
    original = "primary_engine: gemini\nfallback_chain:\n- marker\n"
    cfg_path.write_text(original, encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["benchmark", "calibrate", "--results-file", str(results_path), "--apply", str(cfg_path)],
    )
    assert res.exit_code != 0
    assert "no calibrated" in res.output.lower()
    assert cfg_path.read_text(encoding="utf-8") == original


def test_calibrate_apply_excludes_unscored_profiles_from_ranking(tmp_path: Path) -> None:
    """GH-1485 item 1: unscored profiles must not be ranked into fallback_chain."""
    results_path = _write_results(
        tmp_path / "results.json",
        [
            _make_scored_run("p1", "gemini", wer=0.05),
            _make_unscored_run("p1", "qwen"),
        ],
    )
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("primary_engine: nougat\n", encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["benchmark", "calibrate", "--results-file", str(results_path), "--apply", str(cfg_path)],
    )
    assert res.exit_code == 0, res.output
    assert "_all: gemini -> qwen" not in res.output
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert loaded["primary_engine"] == "gemini"
    assert loaded["fallback_chain"] == []


def test_calibrate_apply_refuses_fallback_wipe_without_flag_and_allows_with_flag(
    tmp_path: Path,
) -> None:
    """GH-1485 item 2: single-engine calibration must refuse wiping non-empty
    fallback_chain unless --allow-empty-fallback is passed, and prints old -> new."""
    results_path = _write_results(
        tmp_path / "results.json",
        [_make_scored_run("p1", "gemini", wer=0.05)],
    )
    cfg_path = tmp_path / "config.yaml"
    original = "primary_engine: nougat\nfallback_chain:\n- marker\n- deepseek\n"
    cfg_path.write_text(original, encoding="utf-8")

    runner = CliRunner()
    res_refused = runner.invoke(
        cli,
        ["benchmark", "calibrate", "--results-file", str(results_path), "--apply", str(cfg_path)],
    )
    assert res_refused.exit_code != 0
    assert "primary_engine: nougat -> gemini" in res_refused.output
    assert "fallback_chain: ['marker', 'deepseek'] -> []" in res_refused.output
    assert "--allow-empty-fallback" in res_refused.output
    assert cfg_path.read_text(encoding="utf-8") == original

    res_allowed = runner.invoke(
        cli,
        [
            "benchmark",
            "calibrate",
            "--results-file",
            str(results_path),
            "--apply",
            str(cfg_path),
            "--allow-empty-fallback",
        ],
    )
    assert res_allowed.exit_code == 0, res_allowed.output
    assert "primary_engine: nougat -> gemini" in res_allowed.output
    assert "fallback_chain: ['marker', 'deepseek'] -> []" in res_allowed.output
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert loaded["primary_engine"] == "gemini"
    assert loaded["fallback_chain"] == []


def test_calibrate_apply_refuses_readonly_config(tmp_path: Path) -> None:
    """GH-1485 item 3: a 0444 read-only config must not be silently replaced."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses os.access(W_OK)")

    results_path = _write_results(
        tmp_path / "results.json",
        [_make_scored_run("p1", "gemini", wer=0.05)],
    )
    cfg_path = tmp_path / "config.yaml"
    original = "primary_engine: nougat\n"
    cfg_path.write_text(original, encoding="utf-8")
    os.chmod(cfg_path, 0o444)
    inode_before = cfg_path.stat().st_ino

    try:
        runner = CliRunner()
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
        assert "not writable" in res.output.lower()
        assert cfg_path.stat().st_ino == inode_before
        assert cfg_path.read_text(encoding="utf-8") == original
        assert list(tmp_path.glob(".*.tmp")) == []
    finally:
        os.chmod(cfg_path, 0o644)


def test_calibrate_apply_warns_comments_in_help() -> None:
    """GH-1485 item 4: --apply help text warns about comment stripping."""
    runner = CliRunner()
    res = runner.invoke(cli, ["benchmark", "calibrate", "--help"])
    assert res.exit_code == 0, res.output
    assert "without preserving comments" in res.output.lower()


def test_calibrate_apply_refuses_fifo_without_blocking(tmp_path: Path) -> None:
    """GH-1485 item 6: special files like FIFOs must be refused before reading."""
    results_path = _write_results(
        tmp_path / "results.json",
        [_make_scored_run("p1", "gemini", wer=0.05)],
    )
    fifo_path = tmp_path / "config_fifo.yaml"
    os.mkfifo(fifo_path)

    orig_read_text = Path.read_text

    def _guard_read_text(self: Path, *args, **kwargs):
        if self == fifo_path:
            raise AssertionError("read_text must not be called on a FIFO")
        return orig_read_text(self, *args, **kwargs)

    runner = CliRunner()
    with patch.object(Path, "read_text", _guard_read_text):
        res = runner.invoke(
            cli,
            [
                "benchmark",
                "calibrate",
                "--results-file",
                str(results_path),
                "--apply",
                str(fifo_path),
            ],
        )
    assert res.exit_code != 0
    assert "not a regular file" in res.output.lower()


@pytest.mark.parametrize("raw_content", ["", "# comment only\n", "null\n"])
def test_calibrate_apply_handles_empty_or_comments_only_yaml(
    tmp_path: Path, raw_content: str
) -> None:
    """GH-1485 item 7: empty/comments-only/null YAML is treated as {} like PipelineConfig.from_file."""
    results_path = _write_results(
        tmp_path / "results.json",
        [
            _make_scored_run("p1", "gemini", wer=0.05),
            _make_scored_run("p1", "deepseek", wer=0.15),
        ],
    )
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(raw_content, encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["benchmark", "calibrate", "--results-file", str(results_path), "--apply", str(cfg_path)],
    )
    assert res.exit_code == 0, res.output
    assert "_all: gemini -> qwen" not in res.output
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert loaded == {"primary_engine": "gemini", "fallback_chain": ["deepseek"]}


def test_calibrate_apply_validates_merged_config_before_replace(tmp_path: Path) -> None:
    """GH-1485 item 8: merged YAML is validated with PipelineConfig.from_file(tmp_path)
    before os.replace; invalid configs fail cleanly without touching original or leaving tmp."""
    results_path = _write_results(
        tmp_path / "results.json",
        [
            _make_scored_run("p1", "gemini", wer=0.05),
            _make_scored_run("p1", "deepseek", wer=0.15),
        ],
    )
    cfg_path = tmp_path / "config.yaml"
    original = "primary_engine: nougat\nunknown_typo_key: true\n"
    cfg_path.write_text(original, encoding="utf-8")

    runner = CliRunner()
    with patch("socr.cli_benchmark.os.replace") as mock_replace:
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
    assert "validation" in res.output.lower()
    mock_replace.assert_not_called()
    assert cfg_path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []


def test_calibrate_apply_refuses_split_unscored_valid_and_scored_unknown(tmp_path: Path) -> None:
    """GH-1485 (Astra P1): an unscored valid engine paired with a scored unknown
    engine must still be refused without touching the config file."""
    from socr.benchmark.calibrate import CalibrationReport, EngineProfile

    results_path = _write_results(
        tmp_path / "results.json",
        [_make_scored_run("p1", "gemini", wer=0.05)],
    )
    cfg_path = tmp_path / "config.yaml"
    original = "primary_engine: nougat\n"
    cfg_path.write_text(original, encoding="utf-8")

    fake_report = CalibrationReport(
        profiles=[
            EngineProfile(engine="gemini", category_wer={}, avg_processing_time=1.0),
            EngineProfile(
                engine="unknown-future-engine",
                category_wer={"prose": 0.05},
                avg_processing_time=1.0,
            ),
        ],
        recommended_chain={"prose": ["gemini"]},
    )
    runner = CliRunner()
    with patch("socr.benchmark.calibrate.RepairCalibrator.calibrate", return_value=fake_report):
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
    assert "scored" in res.output.lower()
    assert cfg_path.read_text(encoding="utf-8") == original


def test_calibrate_apply_legacy_fallback_engine_preview_and_refusal(tmp_path: Path) -> None:
    """GH-1485 (Astra P1): legacy fallback_engine is shown in the preview and
    refused from being wiped without --allow-empty-fallback."""
    results_path = _write_results(
        tmp_path / "results.json",
        [_make_scored_run("p1", "gemini", wer=0.05)],
    )
    cfg_path = tmp_path / "config.yaml"
    original = "primary_engine: nougat\nfallback_engine: marker\n"
    cfg_path.write_text(original, encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        cli,
        ["benchmark", "calibrate", "--results-file", str(results_path), "--apply", str(cfg_path)],
    )
    assert res.exit_code != 0
    assert "['marker'] -> []" in res.output
    assert cfg_path.read_text(encoding="utf-8") == original
