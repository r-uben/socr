"""GH-1468 / W5-01: fail-closed retirement of the Stage-1 inline table-crop (D0) lane.

The Stage-1 inline dual-pass / OCRia table-crop lane was default-off and
superseded by Stage-2 offline table re-extraction (``socr-refinalize-tables``).
These tests pin:
  1. All 7 retired CLI flags fail closed with ``click.UsageError`` naming
     ``GH-1468`` and ``socr-refinalize-tables`` across ``process``, ``batch``,
     and ``preflight`` — before any model probe or output directory creation.
  2. YAML configs enabling any retired D0 field fail closed the same way.
  3. Explicit-off compatibility flags (``--no-dual-pass-tables``,
     ``--no-ocria-table-crops``) and default ``PipelineConfig(dual_pass_tables=False)``
     remain accepted.
  4. Direct ``UnifiedPipeline(PipelineConfig(...))`` AND post-init mutation before
     ``process()`` raise ``ValueError`` naming ``GH-1468`` and
     ``socr-refinalize-tables``.
  5. Historical D0 distrust audit event kinds remain in ``TABLE_DISTRUST_KINDS``
     and still mark pages untrusted on replay / refinalize.
  6. Shared Stage-2 / witness helpers remain importable while deleted D0
     modules/symbols are absent.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from click.testing import CliRunner

from socr.cli import build_config, cli
from socr.core.audit_log import AuditEvent
from socr.core.config import PipelineConfig
from socr.core.tables_trust import TABLE_DISTRUST_KINDS, build_tables_trust
from socr.pipeline.orchestrator import UnifiedPipeline


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--dual-pass-tables"],
        ["--auto-patch-tables"],
        ["--ocria-table-crops"],
        ["--ocria-model", "llamaindex/ocria-1:bf16"],
        ["--ocria-model", ""],
        ["--ocria-base-url", "http://127.0.0.1:8000/v1"],
        ["--ocria-second-reader-model", "glm-ocr"],
        ["--ocria-second-reader-base-url", "http://127.0.0.1:8001/v1"],
        ["--dual-pass-tables", "--no-dual-pass-tables"],
        ["--no-dual-pass-tables", "--dual-pass-tables"],
        ["--ocria-table-crops", "--no-ocria-table-crops"],
        ["--no-ocria-table-crops", "--ocria-table-crops"],
        ["--ocria-table-crops", "--no-dual-pass-tables"],
    ],
)
@pytest.mark.parametrize("subcommand", ["process", "batch", "preflight"])
def test_cli_refuses_retired_d0_flags_before_side_effects(
    subcommand: str,
    extra_args: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    out_dir = tmp_path / "must_not_be_created"

    def _forbid_probe(*_args, **_kwargs):
        raise AssertionError("retired D0 flag must fail before probing models or preflight")

    monkeypatch.setattr("socr.preflight.run_preflight", _forbid_probe)

    if subcommand == "process":
        args = ["process", str(pdf), "-o", str(out_dir), *extra_args]
    elif subcommand == "batch":
        args = ["batch", str(tmp_path), "-o", str(out_dir), *extra_args]
    else:
        args = ["preflight", *extra_args]

    result = CliRunner().invoke(cli, args)
    assert result.exit_code != 0, f"{subcommand} {extra_args} unexpectedly succeeded"
    output = result.output or ""
    assert "GH-1468" in output, f"missing ticket reference in {output!r}"
    assert "socr-refinalize-tables" in output, f"missing replacement hint in {output!r}"
    assert not out_dir.exists(), "output directory must not be created when D0 flag is refused"


@pytest.mark.parametrize(
    "yaml_line",
    [
        "dual_pass_tables: true",
        "auto_patch_tables: true",
        "ocria_table_crops: true",
        "ocria_model: llamaindex/ocria-1:bf16",
        "ocria_base_url: http://127.0.0.1:8000/v1",
        "ocria_second_reader_model: glm-ocr",
        "ocria_second_reader_base_url: http://127.0.0.1:8001/v1",
    ],
)
def test_yaml_enabling_retired_d0_field_fails_closed(yaml_line: str, tmp_path: Path) -> None:
    cfg_path = tmp_path / "retired.yaml"
    cfg_path.write_text(f"{yaml_line}\n", encoding="utf-8")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    result = CliRunner().invoke(cli, ["process", str(pdf), "--config", str(cfg_path)])
    assert result.exit_code != 0, f"YAML `{yaml_line}` was accepted silently"
    output = result.output or ""
    assert "GH-1468" in output
    assert "socr-refinalize-tables" in output


@pytest.mark.parametrize(
    ("yaml_line", "neg_flag"),
    [
        ("dual_pass_tables: true", "--no-dual-pass-tables"),
        ("ocria_table_crops: true", "--no-ocria-table-crops"),
    ],
)
def test_negative_cli_flag_cannot_mask_enabled_yaml_d0_setting(
    yaml_line: str, neg_flag: str, tmp_path: Path
) -> None:
    """Fail closed: `--no-dual-pass-tables` / `--no-ocria-table-crops` must not
    silently mask a stale YAML file that still enables the retired D0 lane."""
    cfg_path = tmp_path / "retired.yaml"
    cfg_path.write_text(f"{yaml_line}\n", encoding="utf-8")
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    result = CliRunner().invoke(
        cli, ["process", str(pdf), "--dry-run", "--config", str(cfg_path), neg_flag]
    )
    assert result.exit_code != 0, f"{neg_flag} masked YAML `{yaml_line}`"
    output = result.output or ""
    assert "GH-1468" in output
    assert "socr-refinalize-tables" in output


def test_explicit_off_compat_flags_and_default_config_remain_accepted(tmp_path: Path) -> None:
    import click

    cfg_false = build_config(dual_pass_tables=False, ocria_table_crops=False)
    assert cfg_false.dual_pass_tables is False
    assert cfg_false.ocria_table_crops is False
    # Positional signature compatibility: 6th positional arg is still auto_patch_tables.
    with pytest.raises(click.UsageError, match="GH-1468"):
        build_config(None, None, False, False, None, True)
    # UnifiedPipeline accepts explicit-off config cleanly.
    pipe = UnifiedPipeline(PipelineConfig(dual_pass_tables=False, ocria_table_crops=False))
    assert pipe.config.dual_pass_tables is False

    # CLI explicit-off flags pass build_config cleanly (verified with --dry-run).
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    result = CliRunner().invoke(
        cli,
        ["process", str(pdf), "--dry-run", "--no-dual-pass-tables", "--no-ocria-table-crops"],
    )
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dual_pass_tables": True},
        {"auto_patch_tables": True},
        {"ocria_table_crops": True},
        {"ocria_model": "llamaindex/ocria-1:bf16"},
        {"ocria_base_url": "http://127.0.0.1:8000/v1"},
        {"ocria_second_reader_model": "glm-ocr"},
        {"ocria_second_reader_base_url": "http://127.0.0.1:8001/v1"},
    ],
)
def test_unified_pipeline_refuses_retired_d0_config_direct_and_post_init(
    kwargs: dict, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="GH-1468"):
        UnifiedPipeline(PipelineConfig(**kwargs))

    pipe = UnifiedPipeline(PipelineConfig())
    for k, v in kwargs.items():
        setattr(pipe.config, k, v)
    with pytest.raises(ValueError, match="socr-refinalize-tables"):
        pipe.process(tmp_path / "does_not_exist.pdf")

    # process_batch must also fail closed on post-init mutation BEFORE resolving
    # engines or returning [] on an empty/dry-run batch.
    empty_dir = tmp_path / "empty_batch"
    empty_dir.mkdir(exist_ok=True)
    pipe_batch = UnifiedPipeline(PipelineConfig(dry_run=True))
    for k, v in kwargs.items():
        setattr(pipe_batch.config, k, v)
    pipe_batch._resolve_primary_engine = lambda: (_ for _ in ()).throw(  # type: ignore[method-assign]
        AssertionError("process_batch resolved primary engine before rejecting retired D0 config")
    )
    with pytest.raises(ValueError, match="GH-1468"):
        pipe_batch.process_batch(empty_dir)


@pytest.mark.parametrize(
    "kind",
    [
        "dualpass_flagged",
        "dualpass_crop_timeout",
        "dualpass_crop_failed",
        "table_crop_repair_unverifiable",
    ],
)
def test_historical_d0_distrust_events_still_mark_pages_untrusted_on_replay(kind: str) -> None:
    assert kind in TABLE_DISTRUST_KINDS
    trust = build_tables_trust(
        "historical.pdf",
        [AuditEvent(page_num=3, kind=kind, engine="qwen", detail="legacy sidecar")],
    )
    assert trust.untrusted_pages == [3]
    assert trust.pages[3].reasons == [kind]


def test_deleted_d0_symbols_absent_and_stage2_helpers_preserved() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("socr.tables.crop_repair")

    import socr.tables as tables_pkg
    import socr.tables.crop_ocr as crop_ocr
    import socr.tables.extract as extract
    import socr.tables.reconcile as reconcile

    for mod, dead in (
        (tables_pkg, "TableCropExtractor"),
        (tables_pkg, "reconcile_page_tables"),
        (extract, "TableCropExtractor"),
        (extract, "OllamaTableReader"),
        (extract, "VllmTableReader"),
        (extract, "make_table_reader"),
        (crop_ocr, "TwoReaderCropTableReader"),
        (crop_ocr, "verify_table_crop_two_readers"),
        (reconcile, "reconcile_page_tables"),
        (reconcile, "diff_grids"),
        (UnifiedPipeline, "_reread_page_tables"),
        (UnifiedPipeline, "_build_ocria_crop_extractor"),
        (UnifiedPipeline, "_resolve_crop_vlm_model"),
        (UnifiedPipeline, "_rejudge_crop_patched_page"),
        (UnifiedPipeline, "_refuse_crop_patch"),
        (UnifiedPipeline, "_route_page_table_escalation_signal"),
    ):
        assert not hasattr(mod, dead), f"{mod} still exposes retired D0 symbol {dead!r}"

    # Stage-2 refinalize & witness shared helpers remain importable.
    for mod, live in (
        (crop_ocr, "filter_chart_overlapping_boxes"),
        (crop_ocr, "normalize_html_table_for_comparison"),
        (crop_ocr, "extract_markdown_table_blocks"),
        (crop_ocr, "has_unclosed_markup"),
        (crop_ocr, "unfenced_if_closed"),
        (extract, "DEFAULT_CROP_DPI"),
        (extract, "CROP_PADDING_PT"),
        (extract, "probe_ollama_idle"),
        (extract, "probe_openai_server_idle"),
        (reconcile, "PATCH_ELIGIBLE_NOTE"),
        (reconcile, "find_table_blocks"),
        (reconcile, "table_emission_defect"),
    ):
        assert hasattr(mod, live), f"{mod} lost live shared symbol {live!r}"
