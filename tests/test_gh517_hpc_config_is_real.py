"""GH-517 / 0a-07: fail-closed containment of ``--hpc-sequential``, ``hpc.enabled``,
and ``HPCPipeline.process``.

Previously, ``--hpc-sequential`` and ``hpc.enabled: true`` routed ``process``
into ``HPCPipeline``. ``HPCPipeline`` bypassed the agentic page-major
verification loop and suffered silent-loss defects, so it is now contained
fail-closed pending deletion:

- ``socr process`` (and ``socr preflight`` / ``socr batch`` / ``socr library``)
  refuse BOTH ``--hpc-sequential`` and config-only ``hpc.enabled: true`` with
  ``click.UsageError`` BEFORE model probes, preflight, output directory
  creation, or pipeline construction, pointing callers to the standard
  vLLM-backed agentic pipeline.
- ``HPCPipeline.process()`` raises ``RuntimeError`` immediately before loading
  models, rendering pages, running OCR, or writing any files.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from socr.cli import cli
from socr.core.config import EngineType, PipelineConfig


def _pdf(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    pdf = tmp_path / "d.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    return pdf


def _config(tmp_path: Path, body: str) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "socr.yaml"
    path.write_text(body)
    return path


def _run(tmp_path: Path, body: str, extra_args: list[str] | None = None):
    """Invoke `process` with a config file, capturing pipeline/probe/preflight calls."""
    built: list[str] = []
    probes: list[str] = []
    preflights: list[str] = []

    class _Recorder:
        def __init__(self, config):
            built.append(type(self).__name__)
            self.config = config

        def process(self, *_a, **_k):
            raise RuntimeError("stop here: the pipeline choice is what is measured")

    hpc = type("HPCPipeline", (_Recorder,), {})
    unified = type("UnifiedPipeline", (_Recorder,), {})

    def _record_probe(_cfg=None):
        probes.append("auto")
        return EngineType.QWEN

    def _record_preflight(*_a, **_k):
        preflights.append("preflight")
        return []

    out_dir = tmp_path / "out"
    args = [
        "process",
        str(_pdf(tmp_path)),
        "-o",
        str(out_dir),
        "--config",
        str(_config(tmp_path, body)),
    ]
    if extra_args:
        args.extend(extra_args)

    with (
        patch("socr.pipeline.hpc_pipeline.HPCPipeline", hpc),
        patch("socr.pipeline.orchestrator.UnifiedPipeline", unified),
        patch("socr.engines.registry.resolve_auto_engine_for_config", _record_probe),
        patch("socr.preflight.run_preflight", _record_preflight),
    ):
        result = CliRunner().invoke(cli, args)
    return built, probes, preflights, out_dir, result


@pytest.mark.parametrize(
    ("name", "yaml_body", "extra_args"),
    [
        ("enabled_seq", "hpc:\n  enabled: true\n  sequential: true\n", []),
        ("bare_enabled", "hpc:\n  enabled: true\n", []),
        ("non_seq", "hpc:\n  enabled: true\n  sequential: false\n", []),
        ("enabled_dry_run", "hpc:\n  enabled: true\n", ["--dry-run"]),
    ],
)
def test_config_only_hpc_enabled_refuses_fail_closed(
    tmp_path: Path, name: str, yaml_body: str, extra_args: list[str]
) -> None:
    """Config-only ``hpc.enabled: true`` refuses before probes, preflight, mkdir, or pipeline."""
    built, probes, preflights, out_dir, result = _run(tmp_path / name, yaml_body, extra_args)

    assert result.exit_code != 0, (
        f"hpc.enabled: true ({name}) was accepted (built {built}); HPCPipeline must fail closed"
    )
    assert "hpc.enabled" in result.output, result.output
    assert "vllm" in result.output.lower(), result.output
    assert "agentic" in result.output.lower(), result.output
    assert built == [], f"pipeline constructed before refusal: {built}"
    assert probes == [], f"model probes ran before refusal: {probes}"
    assert preflights == [], f"preflight ran before refusal: {preflights}"
    assert not out_dir.exists(), f"output dir created before refusal: {out_dir}"


def test_the_default_still_takes_the_agentic_pipeline(tmp_path: Path) -> None:
    """Control: a default config still selects UnifiedPipeline."""
    built, _probes, _preflights, _out_dir, _result = _run(tmp_path / "default", "quiet: true\n")

    assert built == ["UnifiedPipeline"], (
        f"a default config no longer takes the agentic path: {built}"
    )


def test_hpc_enabled_false_is_not_the_hpc_lane(tmp_path: Path) -> None:
    """Control: ``hpc.enabled: false`` still selects UnifiedPipeline."""
    built, _probes, _preflights, _out_dir, _result = _run(
        tmp_path / "off", "hpc:\n  enabled: false\n  sequential: true\n"
    )

    assert built == ["UnifiedPipeline"], f"hpc.enabled: false selected the HPC lane anyway: {built}"


def test_batch_refuses_an_hpc_config_rather_than_ignoring_it(tmp_path: Path) -> None:
    """``batch`` continues to refuse ``hpc.enabled: true`` without advising ``--hpc-sequential``."""
    tmp = tmp_path / "batch_hpc"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "d.pdf").write_bytes(b"%PDF-1.4\n")

    result = CliRunner().invoke(
        cli,
        [
            "batch",
            str(tmp),
            "--config",
            str(_config(tmp, "hpc:\n  enabled: true\n  sequential: true\n")),
        ],
    )

    assert result.exit_code != 0, (
        "batch accepted an HPC config and would have run the agentic pipeline "
        "while the config asked for HPC"
    )
    assert "hpc.enabled" in result.output, (
        f"the refusal does not name the setting that caused it: {result.output!r}"
    )
    assert "--hpc-sequential" not in result.output, (
        f"batch refusal must not recommend retired --hpc-sequential: {result.output!r}"
    )


def test_batch_still_works_without_an_hpc_config(tmp_path: Path) -> None:
    """Control: the refusal must be scoped to HPC configs, not to batch."""
    tmp = tmp_path / "batch_plain"
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "d.pdf").write_bytes(b"%PDF-1.4\n")

    built: list[str] = []

    class _Unified:
        def __init__(self, config):
            built.append("UnifiedPipeline")
            self.config = config
            from ocr_output_contract import RunOutcome

            self.last_outcome = RunOutcome()

        def process_batch(self, *_a, **_k):
            return []

    with (
        patch("socr.pipeline.orchestrator.UnifiedPipeline", _Unified),
        patch(
            "socr.engines.registry.resolve_auto_engine_for_config",
            lambda _cfg=None: EngineType.QWEN,
        ),
    ):
        result = CliRunner().invoke(
            cli, ["batch", str(tmp), "--config", str(_config(tmp, "quiet: true\n"))]
        )

    assert built == ["UnifiedPipeline"], (
        f"an ordinary batch no longer builds the agentic pipeline: {built}, "
        f"output={result.output!r}"
    )
    assert result.exit_code == 0, (
        f"an ordinary batch did not succeed (exit {result.exit_code}): {result.output!r}."
    )


@pytest.mark.parametrize("extra_args", [[], ["--dry-run"]])
def test_hpc_sequential_flag_refuses_fail_closed(tmp_path: Path, extra_args: list[str]) -> None:
    """``--hpc-sequential`` refuses before model probes, preflight, mkdir, or pipeline."""
    built: list[str] = []
    probes: list[str] = []
    preflights: list[str] = []

    class _Recorder:
        def __init__(self, config):
            built.append(type(self).__name__)
            self.config = config

        def process(self, *_a, **_k):
            raise RuntimeError("stop here: the pipeline choice is what is measured")

    hpc = type("HPCPipeline", (_Recorder,), {})
    unified = type("UnifiedPipeline", (_Recorder,), {})
    out_dir = tmp_path / "out"

    with (
        patch("socr.pipeline.hpc_pipeline.HPCPipeline", hpc),
        patch("socr.pipeline.orchestrator.UnifiedPipeline", unified),
        patch(
            "socr.engines.registry.resolve_auto_engine_for_config",
            lambda _cfg=None: probes.append("auto") or EngineType.QWEN,
        ),
        patch(
            "socr.preflight.run_preflight", lambda *_a, **_k: preflights.append("preflight") or []
        ),
    ):
        result = CliRunner().invoke(
            cli,
            [
                "process",
                str(_pdf(tmp_path / "flag")),
                "-o",
                str(out_dir),
                "--hpc-sequential",
                *extra_args,
            ],
        )

    assert result.exit_code != 0, f"--hpc-sequential was accepted: {result.output!r}"
    assert "--hpc-sequential" in result.output, result.output
    assert "vllm" in result.output.lower(), result.output
    assert "agentic" in result.output.lower(), result.output
    assert built == [], f"pipeline constructed before refusal: {built}"
    assert probes == [], f"model probes ran before refusal: {probes}"
    assert preflights == [], f"preflight ran before refusal: {preflights}"
    assert not out_dir.exists(), f"output dir created before refusal: {out_dir}"


def test_preflight_refuses_hpc_enabled_fail_closed(tmp_path: Path) -> None:
    """``socr preflight`` refuses ``hpc.enabled: true`` before probing models."""
    probes: list[str] = []
    preflights: list[str] = []
    cfg_path = _config(tmp_path / "pre", "hpc:\n  enabled: true\n")

    with (
        patch(
            "socr.engines.registry.resolve_auto_engine_for_config",
            lambda _cfg=None: probes.append("auto") or EngineType.QWEN,
        ),
        patch(
            "socr.preflight.run_preflight", lambda *_a, **_k: preflights.append("preflight") or []
        ),
    ):
        result = CliRunner().invoke(cli, ["preflight", "--config", str(cfg_path)])

    assert result.exit_code != 0, result.output
    assert "hpc.enabled" in result.output, result.output
    assert probes == [], f"model probes ran before refusal: {probes}"
    assert preflights == [], f"preflight ran before refusal: {preflights}"


def test_direct_hpc_pipeline_process_refuses_fail_closed(tmp_path: Path) -> None:
    """Direct ``HPCPipeline.process()`` fails closed before loading models, OCR, or writing."""
    from socr.pipeline.hpc_pipeline import HPCPipeline

    pdf = _pdf(tmp_path / "direct")
    out_dir = tmp_path / "direct_out"
    pipeline = HPCPipeline(PipelineConfig(quiet=True))

    with (
        patch(
            "socr.pipeline.hpc_pipeline.DocumentHandle.from_path",
            side_effect=AssertionError("DocumentHandle.from_path must not run"),
        ),
        patch.object(
            pipeline.server_manager,
            "start",
            side_effect=AssertionError("VLLMServerManager.start must not run"),
        ),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            pipeline.process(pdf, out_dir)

    msg = str(exc_info.value)
    assert "HPCPipeline" in msg, msg
    assert "UnifiedPipeline" in msg, msg
    assert "vllm" in msg.lower(), msg
    assert "retired" in msg.lower() or "disabled" in msg.lower(), msg
    assert not out_dir.exists(), f"output dir created despite fail-closed error: {out_dir}"
