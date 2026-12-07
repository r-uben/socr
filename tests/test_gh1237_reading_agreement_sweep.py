"""#1237: a change to ``tables.reading_agreement`` may not lose a dispute the baseline had.

#1227 needed three rounds, and two of them made a wrong number agree that ``main``
disputed (``$\\pi^* = (9 \\%)$``, then ``(9) \\%``); only a reviewer caught each. This
runs the comparator over the generated grid in ``socr.devtools.reading_agreement_sweep``
and compares it with the checked-in baseline:

* WRONG values (the layer prints another number): no reading may compare fewer numbers
  or raise fewer disputes than the baseline. A drop of a disputed value is a false
  agreement.
* RIGHT values (the layer prints the same value): a reading that now disputes more
  than the baseline must dispute exactly as its unspaced control does today, so a
  change can only move a spaced writing to where the unspaced one already is.

The baseline pins a DIFFERENCE, not a measured page outcome, and ``compare_numbers`` is
pure text, so this is the same with and without a provider. A change that is meant to
move these results regenerates the baseline (``socr-regenerate-reading-agreement-sweep``)
and the reviewed diff shows every reading it moved.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

import socr
from socr.devtools import reading_agreement_sweep as sweep
from socr.tables.reading_agreement import PROVENANCE_OWN_CHARACTERS, compare_numbers

ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT / sweep.FIXTURE).read_text())
COMPARE = functools.partial(compare_numbers, provenance=PROVENANCE_OWN_CHARACTERS)


def test_loaded_source_is_this_checkout() -> None:
    assert Path(socr.__file__).resolve().is_relative_to(ROOT / "src")


def test_baseline_covers_exactly_the_grid() -> None:
    """A grid edit that is not regenerated would silently stop checking readings."""
    for side, numbers in (("wrong", sweep.WRONG_NUMBERS), ("right", sweep.RIGHT_NUMBERS)):
        grid = {reading for _key, reading in sweep.readings(numbers)}
        assert set(BASELINE[side]["outcomes"]) == grid, side
    assert BASELINE["wrong"]["layer"] == sweep.WRONG_LAYER
    assert BASELINE["right"]["layer"] == sweep.RIGHT_LAYER


def test_no_wrong_value_loses_a_dispute_or_a_compared_number() -> None:
    now = sweep.outcomes(COMPARE, sweep.WRONG_LAYER, sweep.WRONG_NUMBERS)
    base = BASELINE["wrong"]["outcomes"]
    lost = [
        (reading, base[reading], result)
        for reading, result in now.items()
        if result[0] < base[reading][0] or result[1] < base[reading][1]
    ]
    assert not lost, f"{len(lost)} readings lost a dispute or a compared number: {lost[:10]}"


def test_a_new_right_value_dispute_matches_its_unspaced_control() -> None:
    now = sweep.outcomes(COMPARE, sweep.RIGHT_LAYER, sweep.RIGHT_NUMBERS)
    control = {
        key: now[reading]
        for key, reading in sweep.readings(sweep.RIGHT_NUMBERS)
        if reading == key[2].format(sweep.cell(key[0], "", key[1], key[3]))
    }
    base = BASELINE["right"]["outcomes"]
    new = [
        (reading, base[reading], now[reading], control[key])
        for key, reading in sweep.readings(sweep.RIGHT_NUMBERS)
        if now[reading][1] > base[reading][1] and now[reading] != control[key]
    ]
    assert not new, f"{len(new)} new false disputes: {new[:10]}"


class TestW106DevtoolsHermetic:
    """W1-06: shared stdlib-only root-finder and isolated child runner."""

    def test_find_checkout_root_walks_upward_and_raises_configured_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from socr.devtools import _hermetic

        marker = tmp_path / "repo"
        nested = marker / "a" / "b"
        nested.mkdir(parents=True)
        (marker / "pyproject.toml").write_text("", encoding="utf-8")
        (marker / "tests").mkdir()

        monkeypatch.chdir(nested)
        found = _hermetic.find_checkout_root(
            files=("pyproject.toml",),
            dirs=("tests",),
            error_type=SystemExit,
            error_message="missing root",
        )
        assert found == marker.resolve()

        other = tmp_path / "empty"
        other.mkdir()
        monkeypatch.chdir(other)
        with pytest.raises(RuntimeError, match="missing fixture"):
            _hermetic.find_checkout_root(
                files=("tests/p6_corpus_fixture.py",),
                error_type=RuntimeError,
                error_message="missing fixture",
            )

    def test_run_isolated_json_parameterizes_env_and_last_line(self) -> None:
        from socr.devtools import _hermetic

        runner = (
            "import json, os, sys; "
            "print('diagnostic banner'); "
            "print(json.dumps({'arg': sys.argv[1], 'env': os.environ.get('W106_TEST_VAR')}))"
        )
        custom = _hermetic.run_isolated_json(
            runner,
            "hello",
            env={"PATH": os.environ.get("PATH", os.defpath), "W106_TEST_VAR": "custom-val"},
            error_type=RuntimeError,
            label="test-capture",
            last_line_only=True,
        )
        assert custom == {"arg": "hello", "env": "custom-val"}

        with pytest.raises(RuntimeError, match="test-capture failed"):
            _hermetic.run_isolated_json(
                "import sys; sys.exit(3)",
                error_type=RuntimeError,
                label="test-capture",
            )

    def test_reading_agreement_sweep_and_regenerate_preserve_distinct_env_args(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from socr.devtools import _hermetic
        from socr.devtools import regenerate_p6_prechange as p6

        calls: list[dict[str, object]] = []

        def _fake_run(
            runner: str,
            *args: str,
            env=None,
            error_type=RuntimeError,
            label="capture",
            last_line_only=False,
        ) -> dict:
            calls.append(
                {
                    "args": args,
                    "env": env,
                    "error_type": error_type,
                    "last_line_only": last_line_only,
                }
            )
            return {"ok": True}

        monkeypatch.setattr(_hermetic, "run_isolated_json", _fake_run)
        assert sweep.capture_from(ROOT / "src") == {"ok": True}
        assert calls[-1]["env"] is None
        assert calls[-1]["args"] == (str(ROOT / "src"),)
        assert calls[-1]["error_type"] is SystemExit

        def _fake_subprocess_run(cmd, **kwargs):
            if cmd[:2] == ["git", "archive"]:
                import io
                import tarfile

                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w") as tar:
                    info = tarfile.TarInfo("src")
                    info.type = tarfile.DIRTYPE
                    tar.addfile(info)
                kwargs["stdout"].write(buf.getvalue())
                return subprocess.CompletedProcess(cmd, 0)
            raise AssertionError(f"unexpected subprocess.run: {cmd}")

        monkeypatch.chdir(ROOT)
        with patch.object(p6.subprocess, "run", side_effect=_fake_subprocess_run):
            assert p6.capture_at("HEAD") == {"ok": True}
        assert calls[-1]["env"] == p6._clean_environment()
        assert len(calls[-1]["args"]) == 2
        assert calls[-1]["error_type"] is RuntimeError
        assert calls[-1]["last_line_only"] is True


class TestW106BenchmarkCleanups:
    """W1-06: deleted dead aliases/flags and calibrate profile dedup."""

    def test_run_binding_coverage_alias_deleted(self) -> None:
        from socr.benchmark import binding_coverage

        assert not hasattr(binding_coverage, "run_binding_coverage")

    def test_replay_binding_cli_rejects_labels_flag(self) -> None:
        from socr.benchmark import replay_binding

        with pytest.raises(SystemExit) as exc_info:
            replay_binding.main(["corpus", "--labels", "labels.json"])
        assert exc_info.value.code == 2

    def test_calibrate_preserves_categories_recovery_and_serialization(
        self, tmp_path: Path
    ) -> None:
        from socr.benchmark.calibrate import CalibrationReport, RepairCalibrator
        from socr.benchmark.runner import BenchmarkResults, EngineRun
        from socr.benchmark.scorer import DocumentScore, PageScore
        from socr.core.result import (
            DocumentStatus,
            EngineResult,
            FailureMode,
            PageOutput,
            PageStatus,
        )

        def _result(engine: str, fm: FailureMode, elapsed: float) -> EngineResult:
            return EngineResult(
                document_path=tmp_path / "doc.pdf",
                engine=engine,
                status=DocumentStatus.SUCCESS if fm is FailureMode.NONE else DocumentStatus.ERROR,
                failure_mode=fm,
                pages=[
                    PageOutput(
                        page_num=1,
                        text="x",
                        status=PageStatus.SUCCESS,
                        engine=engine,
                        processing_time=elapsed,
                    )
                ],
                processing_time=elapsed,
            )

        def _score(paper: str, engine: str, wer: float) -> DocumentScore:
            return DocumentScore(
                paper_name=paper,
                engine=engine,
                pages=[
                    PageScore(
                        page_num=1,
                        word_error_rate=wer,
                        character_error_rate=wer / 2.0,
                        normalized_edit_similarity=1.0 - wer / 2.0,
                        word_count_ratio=1.0,
                    )
                ],
                overall_wer=wer,
                overall_cer=wer / 2.0,
                overall_nes=1.0 - wer / 2.0,
                processing_time=1.0,
            )

        runs = [
            EngineRun(
                "p1",
                "gemini",
                _result("gemini", FailureMode.TIMEOUT, 2.0),
                score=_score("p1", "gemini", 0.25),
            ),
            EngineRun(
                "p2",
                "gemini",
                _result("gemini", FailureMode.TIMEOUT, 4.0),
                score=_score("p2", "gemini", 0.75),
            ),
            EngineRun(
                "p_unmapped",
                "gemini",
                _result("gemini", FailureMode.NONE, 6.0),
                score=_score("p_unmapped", "gemini", 0.10),
            ),
            EngineRun(
                "p1",
                "qwen",
                _result("qwen", FailureMode.CLI_ERROR, 3.0),
                score=None,
            ),
        ]
        results = BenchmarkResults(runs=runs)
        calibrator = RepairCalibrator()

        plain = calibrator.calibrate(results)
        by_cat = calibrator.calibrate_with_categories(results, {"p1": "tables", "p2": "prose"})

        gem_plain = next(p for p in plain.profiles if p.engine == "gemini")
        gem_cat = next(p for p in by_cat.profiles if p.engine == "gemini")
        assert gem_plain.avg_processing_time == pytest.approx(4.0)
        assert gem_cat.avg_processing_time == pytest.approx(4.0)
        assert gem_plain.failure_mode_recovery == {"timeout": pytest.approx(0.5)}
        assert gem_cat.failure_mode_recovery == {"timeout": pytest.approx(0.5)}
        assert gem_plain.category_wer == {"_all": pytest.approx((0.25 + 0.75 + 0.10) / 3)}
        assert gem_cat.category_wer == {
            "tables": pytest.approx(0.25),
            "prose": pytest.approx(0.75),
            "_unknown": pytest.approx(0.10),
        }

        qwen_cat = next(p for p in by_cat.profiles if p.engine == "qwen")
        assert qwen_cat.category_wer == {}
        assert qwen_cat.failure_mode_recovery == {"cli_error": 0.0}
        assert qwen_cat.avg_processing_time == pytest.approx(3.0)

        out = tmp_path / "cal.json"
        by_cat.save(out)
        assert CalibrationReport.load(out) == by_cat
