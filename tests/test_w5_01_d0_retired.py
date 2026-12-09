"""GH-1468 / W5-01: fail-closed retirement of the Stage-1 inline table-crop (D0) lane.

The Stage-1 inline dual-pass / OCRia table-crop lane was default-off and
removed in GH-1468 / W5-01 (with ``socr-refinalize-tables`` available as an
offline Stage-2 table-re-extraction alternative).
These tests pin:
  1. All 7 retired CLI flags fail closed with ``click.UsageError`` naming
     ``GH-1468`` and ``socr-refinalize-tables`` across ``process``, ``batch``,
     and ``preflight`` — before any model/engine probe or output directory creation.
  2. YAML configs enabling any retired D0 field fail closed the same way.
  3. Explicit-off compatibility flags (``--no-dual-pass-tables``,
     ``--no-ocria-table-crops``) and default ``PipelineConfig(dual_pass_tables=False)``
     remain accepted.
  4. Direct ``UnifiedPipeline(PipelineConfig(...))`` AND post-init mutation before
     ``process()`` / ``process_batch()`` raise ``ValueError`` naming ``GH-1468``
     and ``socr-refinalize-tables``.
  5. Historical D0 distrust audit event kinds on pre-W5-01 sidecars survive
     resume replay (``resume_policy._RESUME_REPLAYED``), keep pages untrusted in
     ``tables_trust.json`` at assemble and ``socr.refinalize.tables``, and still
     block ``_credential_admission_refusal`` (``CREDENTIAL_BLOCKING_EVENT_KINDS``).
  6. Outer ``_TimeoutJudge`` wraps drop late ``native_table_verifier_hard_fail``
     events from abandoned workers via ``_record_judge_event`` while the page
     still fails closed at ``UnifiedPipeline.process()``.
  7. Shared Stage-2 / witness helpers remain importable while deleted D0
     modules/symbols are absent.
"""

from __future__ import annotations

import importlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest
from click.testing import CliRunner

from socr.cli import build_config, cli
from socr.core.audit_log import AuditEvent
from socr.core.config import EngineType, PipelineConfig
from socr.core.credential_admission import _credential_admission_refusal
from socr.core.pass_trace import PageVerdict
from socr.core.providers import PROFILE_QWEN_LOCAL
from socr.core.result import JUDGE_OUTCOME_TIMEOUT, PageOutput, PageStatus
from socr.core.state import PageState
from socr.core.tables_trust import TABLE_DISTRUST_KINDS, build_tables_trust
from socr.judge.judge import PageJudgeTimeoutError
from socr.pipeline import orchestrator as orch
from socr.pipeline.agentic import AcceptDecision
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.refinalize.tables import _write_audit_and_trust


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
    monkeypatch.setattr("socr.engines.registry.resolve_auto_engine_for_config", _forbid_probe)
    monkeypatch.setattr(UnifiedPipeline, "_available_engines_for_agentic", _forbid_probe)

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


def _scan_pdf(path: Path) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 200), False)
    pix.set_rect(pix.irect, (235, 235, 235))
    page.insert_image(page.rect, pixmap=pix)
    doc.save(path)
    doc.close()
    return path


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


@pytest.mark.parametrize(
    "kind",
    [
        "dualpass_flagged",
        "dualpass_crop_timeout",
        "dualpass_crop_failed",
        "table_crop_repair_unverifiable",
    ],
)
def test_historical_d0_sidecar_replays_across_resume_credentials_and_refinalize(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real pre-W5-01 on-disk sidecar must preserve historical D0 distrust across:
    (1) ``UnifiedPipeline.process()`` resume replay (``resume_policy._RESUME_REPLAYED``),
    (2) ``_credential_admission_refusal`` (``CREDENTIAL_BLOCKING_EVENT_KINDS``), and
    (3) ``socr.refinalize.tables._write_audit_and_trust`` (``TABLE_DISTRUST_KINDS``).
    """
    from ocr_output_contract import doc_dir_for, relative_key, safe_checksum

    pdf = _scan_pdf(tmp_path / f"hist_{kind}.pdf")
    out_dir = tmp_path / f"out_{kind}"

    cfg = PipelineConfig(
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        quiet=True,
        judge_backend="heuristic",
        table_judge_ladder=False,
    )
    pipe = UnifiedPipeline(cfg)
    pipe._available_engines_for_agentic = lambda: [PROFILE_QWEN_LOCAL]  # type: ignore[method-assign]
    pipe._resolve_judge_model = lambda *a, **k: ""  # type: ignore[method-assign]

    doc_dir = doc_dir_for(out_dir, relative_key(pdf, pdf.parent))
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    body = "Historical summary.\n\n| Item | Value |\n| --- | --- |\n| Alpha | 12.3 |\n"
    (pages_dir / "00001.md").write_text(body, encoding="utf-8")

    winning = PageOutput(
        page_num=1,
        text=body,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=True,
    )
    sidecar = {
        "page_num": 1,
        "terminal": True,
        "run_fingerprint": pipe._run_fingerprint(),
        "input_checksum": safe_checksum(pdf),
        "verdict": PageVerdict(page_num=1).to_dict(),
        "winning_output": winning.to_dict(),
        "native_numeric_defects": [],
        "native_numeric_defect_scan_failed": False,
        "audit_events": [
            {
                "page_num": 1,
                "kind": kind,
                "engine": "qwen",
                "detail": "legacy pre-W5-01 D0 sidecar",
                "data": {},
            }
        ],
    }
    (pages_dir / "00001.json").write_text(json.dumps(sidecar), encoding="utf-8")

    def _forbid_ocr(*_args, **_kwargs):
        raise AssertionError("pre-W5-01 terminal sidecar must resume without re-OCR")

    monkeypatch.setattr(orch, "get_engine", _forbid_ocr)

    # 1. Resume replay + assemble boundary
    pipe.process(pdf, output_dir=out_dir)

    audit_log = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    replayed_kinds = [ev["kind"] for ev in audit_log.get("events", []) if ev.get("page_num") == 1]
    assert kind in replayed_kinds, (
        f"historical D0 kind {kind!r} dropped from audit_log.json on resume replay"
    )

    trust_after_resume = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust_after_resume["untrusted_pages"] == [1]
    assert kind in trust_after_resume["pages"]["1"]["reasons"]

    # 2. Credential admission boundary using the exact events replayed to disk
    replayed_events = [
        AuditEvent(
            page_num=int(ev["page_num"]),
            kind=str(ev["kind"]),
            engine=str(ev.get("engine") or ""),
            detail=str(ev.get("detail") or ""),
            data=dict(ev.get("data") or {}),
        )
        for ev in audit_log["events"]
    ]
    timed_out_candidate = PageOutput(
        page_num=1,
        text=body,
        status=PageStatus.WARNING,
        engine="qwen",
        audit_passed=False,
        judge_outcome=JUDGE_OUTCOME_TIMEOUT,
    )
    refusal = _credential_admission_refusal(
        SimpleNamespace(events=replayed_events),
        PageState(page_num=1),
        1,
        timed_out_candidate,
    )
    assert refusal, f"historical D0 kind {kind!r} failed to block credential admission"
    assert kind in refusal

    # 3. Stage-2 refinalize boundary (_write_audit_and_trust)
    trust_path = doc_dir / "tables_trust.json"
    trust_path.unlink()
    trust_refinalize = _write_audit_and_trust(
        doc_dir,
        {"key": pdf.name},
        [],
        label_unverified_pages=frozenset(),
        ditto_unresolved_pages=frozenset(),
    )
    assert trust_refinalize.untrusted_pages == [1]
    assert kind in trust_refinalize.pages[1].reasons
    written_trust = json.loads(trust_path.read_text(encoding="utf-8"))
    assert written_trust["untrusted_pages"] == [1]
    assert kind in written_trust["pages"]["1"]["reasons"]


def test_outer_timeout_judge_drops_late_hard_fail_without_shipping_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When ``_build_page_judge`` omits a leaf deadline so ``process()`` wraps it in
    the outer ``_TimeoutJudge``, a timed-out worker's late
    ``native_table_verifier_hard_fail`` is dropped by ``_record_judge_event``
    (``#1251`` token guard) AND the page still fails closed (never ships SUCCESS).
    """
    pdf = _scan_pdf(tmp_path / "outer_timeout.pdf")
    out_dir = tmp_path / "out_outer_timeout"

    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class _TableStubEngine:
        name = "qwen"

        def is_available(self) -> bool:
            return True

        def process_pages(self, pdf_path, page_nums, config, dpi, subprocess_timeout=None, **_kw):
            return [
                PageOutput(
                    page_num=n,
                    text="Results.\n\n| Item | Value |\n| --- | --- |\n| Alpha | 42.5 |\n",
                    status=PageStatus.SUCCESS,
                    engine=self.name,
                )
                for n in page_nums
            ]

    cfg = PipelineConfig(
        primary_engine=EngineType.QWEN,
        local_engine=EngineType.QWEN,
        quiet=True,
        judge_backend="heuristic",
        table_judge_ladder=False,
    )
    pipe = UnifiedPipeline(cfg)
    pipe._available_engines_for_agentic = lambda: [PROFILE_QWEN_LOCAL]  # type: ignore[method-assign]
    pipe._resolve_judge_model = lambda *a, **k: ""  # type: ignore[method-assign]
    pipe._page_judge_leaf_timeout_sec = lambda: 0.05  # type: ignore[method-assign]

    timeout_cls = UnifiedPipeline._TimeoutJudge

    class _ReleaseAfterOuterTimeout(timeout_cls):
        def assess(self, output, provider):
            try:
                return super().assess(output, provider)
            except PageJudgeTimeoutError:
                release.set()
                assert finished.wait(timeout=5.0)
                raise

    pipe._TimeoutJudge = _ReleaseAfterOuterTimeout  # type: ignore[assignment]

    def _build_no_leaf_deadline_judge(state):
        class _SlowInnerJudge:
            def assess(self, output, provider):
                entered.set()
                assert release.wait(timeout=5.0)
                pipe._record_judge_event(
                    state,
                    AuditEvent(
                        page_num=output.page_num,
                        kind="native_table_verifier_hard_fail",
                        engine=output.engine or "qwen",
                        detail="late abandoned-worker hard fail",
                    ),
                )
                finished.set()
                return AcceptDecision(accept=False, reason="late hard fail")

        return _SlowInnerJudge()

    pipe._build_page_judge = _build_no_leaf_deadline_judge  # type: ignore[method-assign]
    monkeypatch.setattr(orch, "get_engine", lambda _typ: _TableStubEngine())

    pipe.process(pdf, output_dir=out_dir)

    assert entered.is_set()
    assert finished.is_set()

    for audit_path in out_dir.rglob("audit_log.json"):
        audit_log = json.loads(audit_path.read_text(encoding="utf-8"))
        recorded_kinds = [ev["kind"] for ev in audit_log.get("events", [])]
        assert "native_table_verifier_hard_fail" not in recorded_kinds

    sidecar = json.loads(next(out_dir.rglob("pages/00001.json")).read_text(encoding="utf-8"))
    sidecar_kinds = [ev.get("kind") for ev in (sidecar.get("audit_events") or [])]
    assert "native_table_verifier_hard_fail" not in sidecar_kinds
    win = sidecar.get("winning_output") or {}
    assert win.get("status") != PageStatus.SUCCESS.value
    assert win.get("audit_passed") is False
    assert win.get("judge_outcome") == JUDGE_OUTCOME_TIMEOUT


def test_deleted_d0_symbols_absent_and_stage2_helpers_preserved() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("socr.tables.crop_repair")

    import socr.core.born_digital as born_digital
    import socr.core.native_extraction as native_extraction
    import socr.tables as tables_pkg
    import socr.tables.crop_ocr as crop_ocr
    import socr.tables.escalation_canary as escalation_canary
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
        (crop_ocr, "filter_chart_overlapping_boxes"),
        (crop_ocr, "DEFAULT_CHART_OVERLAP_MAX_IOU"),
        (crop_ocr, "DEFAULT_CHART_OVERLAP_MAX_COVER"),
        (escalation_canary, "table_acceptance"),
        (escalation_canary, "AcceptanceVerdict"),
        (born_digital, "detect_native_structure_loss"),
        (native_extraction, "detect_native_structure_loss"),
        (reconcile, "reconcile_page_tables"),
        (reconcile, "diff_grids"),
        (UnifiedPipeline, "_reread_page_tables"),
        (UnifiedPipeline, "_build_ocria_crop_extractor"),
        (UnifiedPipeline, "_resolve_crop_vlm_model"),
        (UnifiedPipeline, "_rejudge_crop_patched_page"),
        (UnifiedPipeline, "_refuse_crop_patch"),
        (UnifiedPipeline, "_route_page_table_escalation_signal"),
    ):
        assert not hasattr(mod, dead), f"{mod} still exposes retired symbol {dead!r}"

    # Stage-2 refinalize, live canary/presence, and shared helpers remain importable.
    for mod, live in (
        (born_digital, "LIST_MARKER_GLYPHS"),
        (escalation_canary, "judge_escalation"),
        (escalation_canary, "presence_verdict"),
        (escalation_canary, "presence_verdict_from_text"),
        (escalation_canary, "region_presence_verdict"),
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
