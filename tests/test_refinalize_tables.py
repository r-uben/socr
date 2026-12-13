"""Hermetic unit and end-to-end tests for ``socr-refinalize-tables`` and
``table_two_reader_verified`` resolution in ``tables_trust.py``."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from socr.core.audit_log import AuditEvent
from socr.core.tables_trust import (
    NON_RESOLVABLE_DISTRUST_KINDS,
    RESOLVING_KINDS,
    TABLE_TWO_READER_VERIFIED_KIND,
    build_tables_trust,
)
from socr.refinalize.tables import LOG_NAME, main, refinalize_document
from socr.tables.ditto import DITTO_UNRESOLVED_KIND

_HTML_REAL_TABLE = """\
```markdown
<page_header>-<page_number>5</page_number>-</page_header>

# Inflation Summary
<table>
  <tr><th>Series</th><th colspan="2">2000</th></tr>
  <tr><th></th><th>Q1</th><th>Q2</th></tr>
  <tr><td>PCE inflation</td><td>1.6</td><td>-0.1</td></tr>
  <tr><td>Core PCE</td><td>1.2</td><td>-0.3</td></tr>
</table>
```"""

_HTML_REAL_TABLE_EXPANDED = """\
# Inflation Summary
<table>
  <tr><th>Series</th><th>2000</th><th>2000</th></tr>
  <tr><th></th><th>Q1</th><th>Q2</th></tr>
  <tr><td>PCE inflation</td><td>1.6</td><td>-0.1</td></tr>
  <tr><td>Core PCE</td><td>1.2</td><td>-0.3</td></tr>
</table>"""

_HTML_SECOND_TABLE = """\
<table>
  <tr><th>Year</th><th>Second Series</th></tr>
  <tr><td>1976</td><td>99.9</td></tr>
  <tr><td>1977</td><td>88.8</td></tr>
</table>"""

_EXISTING_UNVERIFIED_MD = (
    "> [page 1 unchecked: source_evidence=UNKNOWN; scope=table:1; reason=unverified]\n\n"
    "| Series | 2000 |  |\n"
    "|---|---|---|\n"
    "|  | Q1 | Q2 |\n"
    "| PCE inflation | 1.6 | -0.1 |\n"
    "| Core PCE | 1.2 | -0.3 |"
)


def _snapshot_tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def _write_reading(
    readings_dir: Path,
    subdir: str,
    doc_name: str,
    page_num: int,
    *,
    text: str,
    model: str,
    finish_reason: str = "stop",
    checksum: str | None = "sha256:abc123",
    record_doc: str | None = None,
    record_page: int | None = None,
    nested_rel: str | None = None,
) -> None:
    d = readings_dir / subdir
    if nested_rel:
        target = d / nested_rel / f"{page_num:05d}.json"
    else:
        target = d / f"{doc_name}__p{page_num:05d}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    rec: dict[str, object] = {
        "png": f"{doc_name}__p{page_num:05d}.png",
        "doc": doc_name if record_doc is None else record_doc,
        "page": page_num if record_page is None else record_page,
        "model": model,
        "text": text,
        "finish_reason": finish_reason,
    }
    if checksum is not None:
        rec["input_checksum"] = checksum
    target.write_text(json.dumps(rec), encoding="utf-8")


def _make_finished_doc(
    root: Path,
    doc_name: str,
    *,
    page_text: str,
    status: str,
    failure_mode: str,
    clauses: list[dict],
    audit_events: list[dict],
    trust_reasons: list[str],
    figure_refs: list[dict] | None = None,
    checksum: str = "sha256:abc123",
    tables_meta: dict | None = None,
    engine: str = "qwen",
    provider_model: str = "",
    provider_id: str = "",
    meta_pages: int = 1,
    meta_error: str | None = "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)",
    extra_meta: dict | None = None,
    extra_win: dict | None = None,
) -> Path:
    doc_dir = root / doc_name
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / "cache").mkdir(parents=True, exist_ok=True)

    (pages_dir / "00001.md").write_text(page_text, encoding="utf-8")
    (doc_dir / f"{doc_name}.md").write_text(f"## Page 1\n\n{page_text}\n", encoding="utf-8")

    win: dict[str, object] = {
        "page_num": 1,
        "text": page_text,
        "status": status,
        "engine": engine,
        "failure_mode": failure_mode,
        "audit_passed": False,
    }
    if provider_model:
        win["provider_model"] = provider_model
    if provider_id:
        win["provider_id"] = provider_id
    if extra_win:
        win.update(extra_win)

    sidecar = {
        "page_num": 1,
        "terminal": True,
        "status": status,
        "failure_mode": failure_mode,
        "audit_passed": False,
        "engine": engine,
        "input_checksum": checksum,
        "figure_refs": figure_refs or [],
        "verdict": {"page_num": 1, "clauses": clauses},
        "winning_output": win,
        "audit_events": audit_events,
    }
    (pages_dir / "00001.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    (doc_dir / "manifest.json").write_text(
        json.dumps({"entries": {"1": {"blob_ref": "old-ref"}}}, indent=2), encoding="utf-8"
    )
    (doc_dir / "audit_log.json").write_text(
        json.dumps(
            {
                "pdf_filename": f"{doc_name}.pdf",
                "event_count": len(audit_events),
                "counts": {},
                "events": audit_events,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (doc_dir / "tables_trust.json").write_text(
        json.dumps(
            {
                "pdf_filename": f"{doc_name}.pdf",
                "untrusted_page_count": 1 if trust_reasons else 0,
                "untrusted_pages": [1] if trust_reasons else [],
                "table_flags_n": len(trust_reasons),
                "counts_by_kind": {k: 1 for k in trust_reasons},
                "resolved_by_escalation": [],
                "patch_eligible_pages": [],
                "pages": (
                    {
                        "1": {
                            "flagged": True,
                            "reasons": trust_reasons,
                            "patch_eligible": False,
                            "details": [],
                        }
                    }
                    if trust_reasons
                    else {}
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    meta: dict[str, object] = {
        "version": "1",
        "key": f"{doc_name}.pdf",
        "status": "partial",
        "checksum": checksum,
        "pages": meta_pages,
        "error": meta_error,
        "tables": tables_meta
        or {"shipped_text": 0, "verified_text": 0, "unverified_text": 0, "withheld": 1},
    }
    if extra_meta:
        meta.update(extra_meta)
    (doc_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return doc_dir


def test_withheld_table_recovered_promotes_page_and_doc_with_dry_run_and_idempotence(
    tmp_path: Path,
) -> None:
    doc_name = "fed-sample-withheld"
    page_text = (
        "[page 1 failed: unverifiable table — see image]\n\n"
        "![Failed table page 1](figures/failed_table_p1.png)"
    )
    events = [{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}]
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"}
        ],
        audit_events=events,
        trust_reasons=["table_ladder_withheld"],
    )
    readings = tmp_path / "readings"
    _write_reading(
        readings, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="llamaindex/OCRia-1"
    )
    _write_reading(
        readings,
        "out_lighton",
        doc_name,
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lightonai/LightOnOCR-2-1B",
    )

    # 1. Dry-run (default) verifies without mutating a single byte anywhere under doc_dir.
    before_dry = _snapshot_tree(doc_dir)
    dry_res = refinalize_document(doc_dir, readings, apply=False)
    assert len(dry_res) == 1 and dry_res[0].outcome == "verified"
    assert dry_res[0].after_status == "success"
    assert _snapshot_tree(doc_dir) == before_dry
    assert not (doc_dir / LOG_NAME).exists()

    # 2. Apply recovers the table and updates every artifact cleanly.
    applied = refinalize_document(doc_dir, readings, apply=True)
    assert len(applied) == 1 and applied[0].outcome == "verified"

    new_md = (doc_dir / "pages" / "00001.md").read_text()
    assert "| PCE inflation | 1.6 | -0.1 |" in new_md
    assert "| Core PCE | 1.2 | -0.3 |" in new_md
    # Furniture tags AND their inner running-head text are dropped.
    assert "<page_header>" not in new_md
    assert "-5-" not in new_md
    assert "[page 1 failed:" not in new_md
    assert "failed_table_p1.png" not in new_md
    assert "| PCE inflation | 1.6 | -0.1 |" in (doc_dir / f"{doc_name}.md").read_text()

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text())
    assert sc["status"] == "success"
    assert sc["failure_mode"] == "none"
    assert sc["audit_passed"] is True
    assert sc["engine"] == "vllm"
    assert sc["winning_output"]["provider_model"] == "llamaindex/OCRia-1"
    assert any(e["kind"] == TABLE_TWO_READER_VERIFIED_KIND for e in sc["audit_events"])

    trust = json.loads((doc_dir / "tables_trust.json").read_text())
    assert trust["untrusted_pages"] == []
    assert trust["resolved_by_escalation"] == [1]

    meta = json.loads((doc_dir / "metadata.json").read_text())
    assert meta["status"] == "completed"
    assert meta["error"] is None
    assert meta["tables"] == {
        "shipped_text": 1,
        "verified_text": 1,
        "unverified_text": 0,
        "withheld": 0,
    }
    manifest = json.loads((doc_dir / "manifest.json").read_text())
    assert manifest["entries"]["1"]["blob_ref"] != "old-ref"
    assert (doc_dir / LOG_NAME).is_file()

    # 3. Idempotent: second --apply skips the already-verified page.
    verified = _snapshot_tree(doc_dir)
    again = refinalize_document(doc_dir, readings, apply=True)
    assert again == []
    assert _snapshot_tree(doc_dir) == verified


def test_non_table_clauses_and_failure_modes_are_never_restamped_success(tmp_path: Path) -> None:
    """P0 silent-data-loss guard: table verification must NEVER erase page-wide clauses
    (``page_judge``, ``prior_ocr_layer``, ``figure_text``) or non-table failure modes."""
    # Case A: page_judge=FAIL + prior_ocr_layer=UNKNOWN on a withheld table page.
    doc_a = _make_finished_doc(
        tmp_path / "out_a",
        "fed-page-judge-fail",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"},
            {"check": "page_judge", "result": "FAIL", "scope": "page", "reason": "bad paragraph"},
            {"check": "prior_ocr_layer", "result": "UNKNOWN", "scope": "page", "reason": "1 read"},
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_a = tmp_path / "r_a"
    _write_reading(
        r_a, "out_ocria", "fed-page-judge-fail", 1, text=_HTML_REAL_TABLE, model="ocria-1"
    )
    _write_reading(
        r_a,
        "out_lighton",
        "fed-page-judge-fail",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
    )
    res_a = refinalize_document(doc_a, r_a, apply=True)
    assert len(res_a) == 1 and res_a[0].outcome == "verified"
    sc_a = json.loads((doc_a / "pages" / "00001.json").read_text())
    assert sc_a["status"] != "success"
    assert sc_a["audit_passed"] is False
    kept_checks = {c["check"] for c in sc_a["verdict"]["clauses"]}
    assert kept_checks == {"page_judge", "prior_ocr_layer"}
    md_a = (doc_a / "pages" / "00001.md").read_text()
    assert "page_judge=FAIL" in md_a
    assert "prior_ocr_layer=UNKNOWN" in md_a
    assert json.loads((doc_a / "metadata.json").read_text())["status"] == "partial"

    # Case B: figure_text=UNKNOWN + synthetic VLM placeholder image stripping + clean alt text.
    doc_b = _make_finished_doc(
        tmp_path / "out_b",
        "fed-mixed-chart-table",
        page_text=(
            "[page 1 failed: unverifiable table — see image]\n\n"
            "![Failed table page 1](figures/failed_table_p1.png)"
        ),
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {
                "check": "figure_text",
                "result": "UNKNOWN",
                "scope": "figure:1",
                "reason": "uncaptioned chart shown as full-page image",
            },
            {"check": "source_evidence", "result": "FAIL", "scope": "table", "reason": "disputed"},
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_b = tmp_path / "r_b"
    ocria_with_dead_imgs = (
        _HTML_REAL_TABLE
        + "\n\n![image](image_1.png)"
        + "\n\n![chart: Real GDP](https://i.imgur.com/placeholder.png)"
    )
    _write_reading(
        r_b, "out_ocria", "fed-mixed-chart-table", 1, text=ocria_with_dead_imgs, model="ocria-1"
    )
    _write_reading(
        r_b,
        "out_lighton",
        "fed-mixed-chart-table",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
    )
    res_b = refinalize_document(doc_b, r_b, apply=True)
    assert len(res_b) == 1 and res_b[0].after_status == "warning"
    md_b = (doc_b / "pages" / "00001.md").read_text()
    assert "| PCE inflation | 1.6 | -0.1 |" in md_b
    # Dead VLM image tags AND VLM-invented alt text are stripped completely.
    assert "image_1.png" not in md_b
    assert "imgur.com" not in md_b
    assert "Real GDP" not in md_b
    assert "figure_text=UNKNOWN" in md_b
    assert "![Page 1 image](figures/failed_table_p1.png)" in md_b
    assert "Failed table page" not in md_b
    assert json.loads((doc_b / "tables_trust.json").read_text())["untrusted_pages"] == []

    # Case C: non-table failure_mode ("hallucination") is carried forward, never cleared to NONE.
    doc_c = _make_finished_doc(
        tmp_path / "out_c",
        "fed-non-table-fm",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="hallucination",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_c = tmp_path / "r_c"
    _write_reading(r_c, "out_ocria", "fed-non-table-fm", 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r_c, "out_lighton", "fed-non-table-fm", 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    res_c = refinalize_document(doc_c, r_c, apply=True)
    assert len(res_c) == 1 and res_c[0].outcome == "verified"
    assert "| PCE inflation | 1.6 | -0.1 |" in (doc_c / "pages" / "00001.md").read_text()
    sc_c = json.loads((doc_c / "pages" / "00001.json").read_text())
    assert sc_c["status"] == "error"
    assert sc_c["failure_mode"] == "hallucination"
    assert sc_c["audit_passed"] is False

    # Case D: unrecognized failure_mode fails closed (never mapped to NONE / SUCCESS).
    doc_d = _make_finished_doc(
        tmp_path / "out_d",
        "fed-unknown-fm",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="warning",
        failure_mode="future_non_table_fault",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_d = tmp_path / "r_d"
    _write_reading(r_d, "out_ocria", "fed-unknown-fm", 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r_d, "out_lighton", "fed-unknown-fm", 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    res_d = refinalize_document(doc_d, r_d, apply=True)
    assert len(res_d) == 1 and res_d[0].outcome == "verified"
    sc_d = json.loads((doc_d / "pages" / "00001.json").read_text())
    assert sc_d["status"] != "success"
    assert sc_d["failure_mode"] != "none"
    assert sc_d["audit_passed"] is False


def test_table_label_unverified_survives_replacement_and_stays_untrusted(tmp_path: Path) -> None:
    """Value-only two-reader agreement never compares table labels, so ``Check.TABLE_LABEL``,
    ``table_label_unverified``, and ``source_evidence_table_label_unverified`` MUST survive
    on a replacement page."""
    doc_dir = _make_finished_doc(
        tmp_path / "out_lbl",
        "fed-label-unverified",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"},
            {"check": "table_label", "result": "UNKNOWN", "scope": "table", "reason": "unverified"},
        ],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}},
            {"page_num": 1, "kind": "source_evidence_table_label_unverified", "data": {}},
        ],
        trust_reasons=["table_ladder_withheld", "source_evidence_table_label_unverified"],
        extra_win={"table_label_unverified": "unconfirmed row label"},
    )
    r_lbl = tmp_path / "r_lbl"
    _write_reading(
        r_lbl, "out_ocria", "fed-label-unverified", 1, text=_HTML_REAL_TABLE, model="ocria-1"
    )
    _write_reading(
        r_lbl,
        "out_lighton",
        "fed-label-unverified",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
    )
    res = refinalize_document(doc_dir, r_lbl, apply=True)
    assert len(res) == 1 and res[0].outcome == "verified"
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text())
    assert sc["winning_output"]["table_label_unverified"] == "unconfirmed row label"
    assert [c["check"] for c in sc["verdict"]["clauses"]] == ["table_label"]
    assert sc["audit_passed"] is False
    assert "table_label=UNKNOWN" in (doc_dir / "pages" / "00001.md").read_text()
    assert json.loads((doc_dir / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc_dir / "metadata.json").read_text())["status"] == "partial"


def test_non_resolvable_distrust_never_cleared_and_page_stays_marked(tmp_path: Path) -> None:
    """``table_two_reader_verified`` resolves standard distrust chronologically, NEVER
    clears ``NON_RESOLVABLE_DISTRUST_KINDS`` (such as #1267 row-binding distrust), and
    keeps every layer honest when binding distrust is present."""
    assert TABLE_TWO_READER_VERIFIED_KIND in RESOLVING_KINDS
    assert "table_row_binding_unverifiable" in NON_RESOLVABLE_DISTRUST_KINDS
    assert "table_row_binding_contradicted" in NON_RESOLVABLE_DISTRUST_KINDS

    # 1. Standard distrust IS cleared chronologically, not retroactively.
    std_cleared = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(page_num=1, kind="table_ladder_withheld"),
            AuditEvent(page_num=1, kind=TABLE_TWO_READER_VERIFIED_KIND),
        ],
    )
    assert std_cleared.untrusted_pages == []
    later_std = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(page_num=1, kind=TABLE_TWO_READER_VERIFIED_KIND),
            AuditEvent(page_num=1, kind="table_ladder_unverified"),
        ],
    )
    assert later_std.untrusted_pages == [1]

    # 2. NON_RESOLVABLE_DISTRUST_KINDS is NEVER cleared by table_two_reader_verified.
    for nr_kind in ("table_row_binding_unverifiable", "table_row_binding_contradicted"):
        still_untrusted = build_tables_trust(
            "doc.pdf",
            [
                AuditEvent(page_num=1, kind=nr_kind),
                AuditEvent(page_num=1, kind=TABLE_TWO_READER_VERIFIED_KIND),
            ],
        )
        assert still_untrusted.untrusted_pages == [1]

    # 3. End-to-end withheld page with row-binding distrust stays marked WARNING & partial.
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        "fed-binding-withheld",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"}
        ],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}},
            {"page_num": 1, "kind": "table_row_binding_unverifiable", "data": {"table_id": "t0"}},
        ],
        trust_reasons=["table_ladder_withheld", "table_row_binding_unverifiable"],
    )
    readings = tmp_path / "readings"
    _write_reading(
        readings, "out_ocria", "fed-binding-withheld", 1, text=_HTML_REAL_TABLE, model="ocria-1"
    )
    _write_reading(
        readings,
        "out_lighton",
        "fed-binding-withheld",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
    )
    refinalize_document(doc_dir, readings, apply=True)
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text())
    assert sc["status"] == "warning"
    assert sc["audit_passed"] is False
    assert "native_table_verifier=UNKNOWN" in (doc_dir / "pages" / "00001.md").read_text()
    assert json.loads((doc_dir / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc_dir / "metadata.json").read_text())["status"] == "partial"

    # 4. Unverified page whose ONLY distrust reason is non-resolvable is skipped cleanly.
    doc_nr_only = _make_finished_doc(
        tmp_path / "out_nr",
        "fed-nr-only",
        page_text=_EXISTING_UNVERIFIED_MD,
        status="warning",
        failure_mode="none",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_row_binding_unverifiable", "data": {"table_id": "t0"}}
        ],
        trust_reasons=["table_row_binding_unverifiable"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
    )
    assert refinalize_document(doc_nr_only, readings, apply=True) == []


def test_lost_tables_and_extra_tables_fail_closed(tmp_path: Path) -> None:
    """Reject tableless agreeing prose, under-counted tables, and any subset-table drop
    even when the page carries figure references."""
    # Case A: both readers omit the table and agree on prose -> MUST stay unresolved.
    doc_no_tbl = _make_finished_doc(
        tmp_path / "out_notbl",
        "fed-no-tbl",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_notbl = tmp_path / "r_notbl"
    prose_only = "Economic activity expanded by 2.4 percent in the third quarter."
    _write_reading(r_notbl, "out_ocria", "fed-no-tbl", 1, text=prose_only, model="ocria-1")
    _write_reading(r_notbl, "out_lighton", "fed-no-tbl", 1, text=prose_only, model="lighton-2")
    assert refinalize_document(doc_no_tbl, r_notbl, apply=True)[0].outcome == "unresolved"

    # Case B: 2 withheld tables, both readers emit only 1 table -> MUST stay unresolved.
    doc_two = _make_finished_doc(
        tmp_path / "out_two",
        "fed-two-tbl",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}},
            {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t1"}},
        ],
        trust_reasons=["table_ladder_withheld"],
        tables_meta={"shipped_text": 0, "verified_text": 0, "unverified_text": 0, "withheld": 2},
    )
    r_two = tmp_path / "r_two"
    _write_reading(r_two, "out_ocria", "fed-two-tbl", 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r_two, "out_lighton", "fed-two-tbl", 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    assert refinalize_document(doc_two, r_two, apply=True)[0].outcome == "unresolved"

    # Case C: page WITH figure_refs where OCRia has 2 tables and LightOn/Gemini has 1 ->
    # NEVER silently drop the second table via subset matching.
    doc_fig = _make_finished_doc(
        tmp_path / "out_fig",
        "fed-fig-two",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}},
            {"page_num": 1, "kind": "chart_region_preserved", "data": {}},
        ],
        trust_reasons=["table_ladder_withheld"],
        figure_refs=[{"path": "figures/chart_region_p1_1.png", "caption": "Chart 1"}],
    )
    r_fig_lo = tmp_path / "r_fig_lo"
    _write_reading(
        r_fig_lo,
        "out_ocria",
        "fed-fig-two",
        1,
        text=_HTML_REAL_TABLE + "\n\n" + _HTML_SECOND_TABLE,
        model="ocria-1",
    )
    _write_reading(
        r_fig_lo,
        "out_lighton",
        "fed-fig-two",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
    )
    assert refinalize_document(doc_fig, r_fig_lo, apply=True)[0].outcome == "unresolved"

    r_fig_gem = tmp_path / "r_fig_gem"
    _write_reading(
        r_fig_gem,
        "out_ocria",
        "fed-fig-two",
        1,
        text=_HTML_REAL_TABLE + "\n\n" + _HTML_SECOND_TABLE,
        model="ocria-1",
    )
    _write_reading(
        r_fig_gem,
        "out_gemini",
        "fed-fig-two",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="gemini-4-hydrogen",
    )
    assert refinalize_document(doc_fig, r_fig_gem, apply=True)[0].outcome == "unresolved"


def test_unverified_splicing_and_two_way_withheld_prose_corroboration(tmp_path: Path) -> None:
    """Unverified pages splice ONLY the verified table block(s) into the existing body so
    prose, footnotes, equations, and winner metadata survive byte-for-byte; withheld pages
    require exact two-way non-table corroboration (zero dropped words, zero hallucinated
    prose or numbers)."""
    prose_block = (
        "Consumer spending decelerated sharply in the fourth quarter following tighter credit "
        "conditions and lower household wealth. "
        "Footnote 1: benchmark revision adds 42.5 points.\n\n"
        "$$y_t = \\alpha + \\beta x_t$$"
    )
    page_text = _EXISTING_UNVERIFIED_MD + "\n\n" + prose_block
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        "fed-prose-guard",
        page_text=page_text,
        status="warning",
        failure_mode="none",
        clauses=[
            {
                "check": "source_evidence",
                "result": "UNKNOWN",
                "scope": "table:1",
                "reason": "unverified",
            }
        ],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
        ],
        trust_reasons=["table_ladder_unverified"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine="native",  # force external two-reader path, not existing+*
        extra_win={
            "provider_id": "local-vlm",
            "audit_notes": ["retained-note"],
            "cost_usd": 0.012,
        },
    )

    # 1. Unverified page: even when both VLMs emit ONLY the table (no prose/math),
    #    splicing keeps 100% of existing prose, footnote 42.5, equation, AND winner metadata!
    r_splice = tmp_path / "r_splice"
    _write_reading(
        r_splice, "out_ocria", "fed-prose-guard", 1, text=_HTML_REAL_TABLE, model="ocria-1"
    )
    _write_reading(
        r_splice,
        "out_lighton",
        "fed-prose-guard",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
    )
    res = refinalize_document(doc_dir, r_splice, apply=True)
    assert len(res) == 1 and res[0].outcome == "verified"
    spliced_md = (doc_dir / "pages" / "00001.md").read_text()
    assert prose_block in spliced_md
    assert "| PCE inflation | 1.6 | -0.1 |" in spliced_md
    assert "source_evidence=UNKNOWN" not in spliced_md
    win = json.loads((doc_dir / "pages" / "00001.json").read_text())["winning_output"]
    assert win["provider_id"] == "local-vlm"
    assert win["audit_notes"] == ["retained-note"]
    assert win["cost_usd"] == 0.012

    # 2. Withheld page: reader A hallucinates an extra non-table number OR prose sentence
    #    that partner B did not read -> MUST fail closed!
    doc_wh = _make_finished_doc(
        tmp_path / "out_wh",
        "fed-wh-prose",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_halluc_num = tmp_path / "r_halluc_num"
    _write_reading(
        r_halluc_num,
        "out_ocria",
        "fed-wh-prose",
        1,
        text=_HTML_REAL_TABLE + "\n\nNote: revised by 99.5 percent.",
        model="ocria-1",
    )
    _write_reading(
        r_halluc_num,
        "out_lighton",
        "fed-wh-prose",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
    )
    assert refinalize_document(doc_wh, r_halluc_num, apply=True)[0].outcome == "unresolved"

    r_halluc_word = tmp_path / "r_halluc_word"
    _write_reading(
        r_halluc_word,
        "out_ocria",
        "fed-wh-prose",
        1,
        text=_HTML_REAL_TABLE + "\n\nFabricated commentary about inflation.",
        model="ocria-1",
    )
    _write_reading(
        r_halluc_word,
        "out_lighton",
        "fed-wh-prose",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
    )
    assert refinalize_document(doc_wh, r_halluc_word, apply=True)[0].outcome == "unresolved"

    # 3. Regional withheld page carrying existing prose: dropping even ONE 4+-letter word
    #    ("decelerated") from existing prose MUST fail closed (zero silent word loss).
    doc_reg = _make_finished_doc(
        tmp_path / "out_reg",
        "fed-reg-wh",
        page_text="[page 1 failed: unverifiable table — see image]\n\n" + prose_block,
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    dropped_one_word = prose_block.replace("decelerated ", "")
    r_drop_one = tmp_path / "r_drop_one"
    _write_reading(
        r_drop_one,
        "out_ocria",
        "fed-reg-wh",
        1,
        text=_HTML_REAL_TABLE + "\n\n" + dropped_one_word,
        model="ocria-1",
    )
    _write_reading(
        r_drop_one,
        "out_lighton",
        "fed-reg-wh",
        1,
        text=_HTML_REAL_TABLE_EXPANDED + "\n\n" + dropped_one_word,
        model="lighton-2",
    )
    assert refinalize_document(doc_reg, r_drop_one, apply=True)[0].outcome == "unresolved"


def test_fail_closed_identity_independence_and_native_only(tmp_path: Path, monkeypatch) -> None:
    """Enforces checksum, doc/page identity, truncation, unclosed markup, strict model
    independence, vision-engine allowlist, and ``--native-only`` skip."""
    doc_name = "fed-fail-closed"
    page_text = "[page 1 failed: unverifiable table — see image]"
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )

    bad_cases = [
        ("disagree", _HTML_REAL_TABLE, _HTML_REAL_TABLE_EXPANDED.replace("1.6", "1.9"), {}),
        ("truncated", _HTML_REAL_TABLE, _HTML_REAL_TABLE_EXPANDED, {"finish_reason": "length"}),
        ("bad_chk", _HTML_REAL_TABLE, _HTML_REAL_TABLE_EXPANDED, {"checksum": "sha256:BAD"}),
        ("missing_chk", _HTML_REAL_TABLE, _HTML_REAL_TABLE_EXPANDED, {"checksum": None}),
        (
            "unclosed",
            _HTML_REAL_TABLE,
            "<table><tr><td>PCE inflation</td><td>1.6</td><td>-0.1</td></tr>",
            {},
        ),
        ("wrong_doc", _HTML_REAL_TABLE, _HTML_REAL_TABLE_EXPANDED, {"record_doc": "other-doc"}),
        ("wrong_page", _HTML_REAL_TABLE, _HTML_REAL_TABLE_EXPANDED, {"record_page": 99}),
        ("empty_model", _HTML_REAL_TABLE, _HTML_REAL_TABLE_EXPANDED, {"model": ""}),
        (
            "same_model",
            _HTML_REAL_TABLE,
            _HTML_REAL_TABLE_EXPANDED,
            {"model": "llamaindex/OCRia-1"},
        ),
    ]
    for label, txt_a, txt_b, kw_b in bad_cases:
        rd = tmp_path / f"r_{label}"
        _write_reading(rd, "out_ocria", doc_name, 1, text=txt_a, model="llamaindex/OCRia-1")
        kwargs = {"model": "lightonai/LightOnOCR-2-1B", **kw_b}
        _write_reading(rd, "out_lighton", doc_name, 1, text=txt_b, **kwargs)
        assert refinalize_document(doc_dir, rd, apply=True)[0].outcome == "unresolved", label
    assert (doc_dir / "pages" / "00001.md").read_text() == page_text

    # Existing-body vision-engine allowlist: reject native, native+math, marker, bare vllm,
    # and vllm serving Qwen paired with qwen3vl; accept independent vision pairings.
    for idx, (eng, pmodel, reader_sub, reader_model) in enumerate(
        [
            ("native", "", "out_ocria", "ocria-1"),
            ("native+math", "", "out_ocria", "ocria-1"),
            ("marker", "", "out_ocria", "ocria-1"),
            ("vllm", "", "out_qwen3vl", "Qwen/Qwen3-VL-30B-A3B-Instruct"),
            ("vllm", "marker-ocr", "out_ocria", "ocria-1"),
            (
                "vllm",
                "Qwen/Qwen3-VL-30B-A3B-Instruct",
                "out_qwen3vl",
                "Qwen/Qwen3-VL-30B-A3B-Instruct",
            ),
            ("qwen", "", "out_ocria", "llamaindex/OCRia-1"),
            ("qwen", "", "out_qwen3vl", "Qwen/Qwen3-VL-30B-A3B-Instruct"),
            ("gemini", "", "out_gemini", "gemini-4-hydrogen"),
        ]
    ):
        d_ex = _make_finished_doc(
            tmp_path / f"ex_{idx}",
            f"fed-ex-{idx}",
            page_text=_EXISTING_UNVERIFIED_MD,
            status="warning",
            failure_mode="none",
            clauses=[],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_unverified"],
            tables_meta={
                "shipped_text": 1,
                "verified_text": 0,
                "unverified_text": 1,
                "withheld": 0,
            },
            engine=eng,
            provider_model=pmodel,
        )
        r_ex = tmp_path / f"r_ex_{idx}"
        _write_reading(
            r_ex, reader_sub, f"fed-ex-{idx}", 1, text=_HTML_REAL_TABLE, model=reader_model
        )
        assert refinalize_document(d_ex, r_ex, apply=True)[0].outcome == "unresolved", (eng, pmodel)

    # OCRia-1 (Qwen3.5 base) + Qwen3-VL share the Qwen base family -> MUST stay unresolved.
    r_ocria_qwen = tmp_path / "r_ocria_qwen"
    _write_reading(
        r_ocria_qwen, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="llamaindex/OCRia-1"
    )
    _write_reading(
        r_ocria_qwen,
        "out_qwen3vl",
        doc_name,
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    assert refinalize_document(doc_dir, r_ocria_qwen, apply=True)[0].outcome == "unresolved"

    # --native-only documents are skipped whether flagged by metadata["native_only"] (as
    # written by UnifiedPipeline under --native-only) or by native_only_table_distrusted.
    doc_no = _make_finished_doc(
        tmp_path / "out_native_only",
        "fed-native-only",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "native_only_table_distrusted", "data": {"native_only": True}}
        ],
        trust_reasons=["table_ladder_withheld"],
    )
    r_no = tmp_path / "r_no"
    _write_reading(r_no, "out_ocria", "fed-native-only", 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r_no, "out_lighton", "fed-native-only", 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    skipped: Counter = Counter()
    before_skip = _snapshot_tree(doc_no)
    assert refinalize_document(doc_no, r_no, apply=True, skipped=skipped) == []
    assert skipped["document was run with --native-only"] == 1
    assert _snapshot_tree(doc_no) == before_skip

    # Pin real pipeline --native-only metadata write + refinalize skip end-to-end.
    import fitz

    from socr.core.config import EngineType, PipelineConfig
    from socr.pipeline.orchestrator import UnifiedPipeline

    pdf_path = tmp_path / "native_only_sample.pdf"
    pdf_doc = fitz.open()
    pg = pdf_doc.new_page()
    pg.insert_text((72, 72), "Simple native-only page with clean born-digital text.")
    pdf_doc.save(str(pdf_path))
    pdf_doc.close()

    no_out = tmp_path / "native_only_run"
    pipeline = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.GEMINI,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.GEMINI, EngineType.QWEN],
            judge_backend="heuristic",
            native_only=True,
            quiet=True,
        )
    )
    monkeypatch.setattr(pipeline, "_available_engines_for_agentic", lambda: [])
    monkeypatch.setattr(pipeline, "_resolve_judge_model", lambda: "")
    pipeline.process(pdf_path, no_out)
    run_doc_dir = no_out / "native_only_sample"
    run_meta = json.loads((run_doc_dir / "metadata.json").read_text())
    assert run_meta.get("native_only") is True
    # Force a withheld count so the fast-skip does not mask the --native-only check.
    run_meta["tables"] = {
        "shipped_text": 0,
        "verified_text": 0,
        "unverified_text": 0,
        "withheld": 1,
    }
    (run_doc_dir / "metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    skipped_real: Counter = Counter()
    assert refinalize_document(run_doc_dir, r_no, apply=True, skipped=skipped_real) == []
    assert skipped_real["document was run with --native-only"] == 1


def test_medium_guards_partial_pages_event_order_ditto_and_nested_lookup(tmp_path: Path) -> None:
    """Pins all medium review findings: partial-run page count check, non-trust error
    preservation, no event reordering on re-run, live ditto preservation, and nested lookup."""
    # 1a. Missing sidecars (meta["pages"] == 3, only 1 sidecar, trust-only error) MUST NOT
    #     flip to completed even once the trust note clears.
    doc_missing = _make_finished_doc(
        tmp_path / "out_missing",
        "fed-missing-pages",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
        meta_pages=3,
    )
    r_m = tmp_path / "r_m"
    _write_reading(r_m, "out_ocria", "fed-missing-pages", 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r_m,
        "out_lighton",
        "fed-missing-pages",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
    )
    refinalize_document(doc_missing, r_m, apply=True)
    assert json.loads((doc_missing / "metadata.json").read_text())["status"] == "partial"

    # 1b. Non-trust error part on a 1/1 doc MUST NOT be wiped or flipped to completed.
    doc_partial = _make_finished_doc(
        tmp_path / "out_partial",
        "fed-partial",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
        meta_pages=1,
        meta_error=(
            "unshipped figures on page 1; "
            "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)"
        ),
    )
    r_p = tmp_path / "r_p"
    _write_reading(r_p, "out_ocria", "fed-partial", 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r_p, "out_lighton", "fed-partial", 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    refinalize_document(doc_partial, r_p, apply=True)
    meta_p = json.loads((doc_partial / "metadata.json").read_text())
    assert meta_p["status"] == "partial"
    assert "unshipped figures on page 1" in (meta_p["error"] or "")
    assert "untrusted tables" not in (meta_p["error"] or "")

    # 2. Re-run after a distrust event appended AFTER table_two_reader_verified MUST NOT
    #    reorder events or clear the later distrust.
    audit_path = doc_partial / "audit_log.json"
    audit = json.loads(audit_path.read_text())
    audit["events"].append(
        {"page_num": 1, "kind": "dualpass_flagged", "detail": "later check", "data": {}}
    )
    audit["event_count"] = len(audit["events"])
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    # Force metadata back to withheld=1 so crash-recovery path runs on second --apply.
    meta_p["tables"]["withheld"] = 1
    (doc_partial / "metadata.json").write_text(json.dumps(meta_p, indent=2), encoding="utf-8")
    refinalize_document(doc_partial, r_p, apply=True)
    events_after = json.loads(audit_path.read_text())["events"]
    kinds = [e["kind"] for e in events_after]
    assert kinds.index(TABLE_TWO_READER_VERIFIED_KIND) < kinds.index("dualpass_flagged")
    assert json.loads((doc_partial / "tables_trust.json").read_text())["untrusted_pages"] == [1]

    # 3. Existing-body page with live table_ditto_columns keeps DITTO_UNRESOLVED_KIND untrusted.
    doc_ditto = _make_finished_doc(
        tmp_path / "out_ditto",
        "fed-ditto",
        page_text=_EXISTING_UNVERIFIED_MD,
        status="warning",
        failure_mode="none",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}},
            {"page_num": 1, "kind": DITTO_UNRESOLVED_KIND, "data": {}},
        ],
        trust_reasons=["table_ladder_unverified", DITTO_UNRESOLVED_KIND],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine="qwen",
        extra_win={"table_ditto_columns": ["col1"]},
    )
    r_ditto = tmp_path / "r_ditto"
    _write_reading(r_ditto, "out_lighton", "fed-ditto", 1, text=_HTML_REAL_TABLE, model="lighton-2")
    res_d = refinalize_document(doc_ditto, r_ditto, apply=True)
    assert len(res_d) == 1 and res_d[0].outcome == "verified"
    assert json.loads((doc_ditto / "tables_trust.json").read_text())["untrusted_pages"] == [1]

    # 4. Nested output tree looks up readings under subdir/<rel_doc>/00001.json.
    nested_root = tmp_path / "out_nested" / "sub_a"
    doc_nested = _make_finished_doc(
        nested_root,
        "shared-stem",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_nest = tmp_path / "r_nest"
    _write_reading(
        r_nest,
        "out_ocria",
        "shared-stem",
        1,
        text=_HTML_REAL_TABLE,
        model="ocria-1",
        nested_rel="sub_a/shared-stem",
    )
    _write_reading(
        r_nest,
        "out_lighton",
        "shared-stem",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
        nested_rel="sub_a/shared-stem",
    )
    res_n = refinalize_document(doc_nested, r_nest, apply=True, rel_doc="sub_a/shared-stem")
    assert len(res_n) == 1 and res_n[0].outcome == "verified"


def test_all_active_tiers_and_cli_dry_run(tmp_path: Path, capsys) -> None:
    """Pins tiers 2a, 2b, 2c, 2d, 3b, 3d, 4, 5a, 5b, 5c, 5d, 5e and CLI dry-run default."""
    tier_specs = [
        (
            "2a_ocria_paddleocr_agree",
            "withheld",
            "qwen",
            [("out_ocria", "ocria-1"), ("out_paddleocr", "PaddlePaddle/PaddleOCR-VL-1.8")],
        ),
        (
            "2b_lighton_paddleocr_agree",
            "withheld",
            "qwen",
            [("out_lighton", "lighton-2"), ("out_paddleocr", "PaddlePaddle/PaddleOCR-VL-1.8")],
        ),
        (
            "2c_qwen3vl_paddleocr_agree",
            "withheld",
            "qwen",
            [("out_qwen3vl", "qwen3-vl-30b"), ("out_paddleocr", "PaddlePaddle/PaddleOCR-VL-1.8")],
        ),
        (
            "2d_existing_paddleocr_agree",
            "unverified",
            "qwen",
            [("out_paddleocr", "PaddlePaddle/PaddleOCR-VL-1.8")],
        ),
        (
            "3b_lighton_qwen3vl_agree",
            "withheld",
            "qwen",
            [("out_lighton", "lighton-2"), ("out_qwen3vl", "qwen3-vl-30b")],
        ),
        ("3d_existing_qwen3vl_agree", "unverified", "gemini", [("out_qwen3vl", "qwen3-vl-30b")]),
        ("4_existing_agrees", "unverified", "qwen", [("out_lighton", "lighton-2")]),
        (
            "5a_gemini_ocria_agree",
            "withheld",
            "qwen",
            [("out_gemini", "gemini-4"), ("out_ocria", "ocria-1")],
        ),
        (
            "5b_gemini_lighton_agree",
            "withheld",
            "qwen",
            [("out_gemini", "gemini-4"), ("out_lighton", "lighton-2")],
        ),
        (
            "5c_gemini_qwen3vl_agree",
            "withheld",
            "qwen",
            [("out_gemini", "gemini-4"), ("out_qwen3vl", "qwen3-vl-30b")],
        ),
        (
            "5d_gemini_paddleocr_agree",
            "withheld",
            "qwen",
            [("out_gemini", "gemini-4"), ("out_paddleocr", "PaddlePaddle/PaddleOCR-VL-1.8")],
        ),
        ("5e_gemini_existing_agree", "unverified", "qwen", [("out_gemini", "gemini-4")]),
    ]
    for tier, bucket, eng, readers in tier_specs:
        doc_name = f"fed-{tier}"
        is_wh = bucket == "withheld"
        d = _make_finished_doc(
            tmp_path / f"out_{tier}",
            doc_name,
            page_text=(
                "[page 1 failed: unverifiable table — see image]"
                if is_wh
                else _EXISTING_UNVERIFIED_MD
            ),
            status="error" if is_wh else "warning",
            failure_mode="table_withheld" if is_wh else "none",
            clauses=[],
            audit_events=[
                {
                    "page_num": 1,
                    "kind": "table_ladder_withheld" if is_wh else "table_ladder_unverified",
                    "data": {"table_id": "t0"},
                }
            ],
            trust_reasons=["table_ladder_withheld" if is_wh else "table_ladder_unverified"],
            tables_meta=(
                {"shipped_text": 0, "verified_text": 0, "unverified_text": 0, "withheld": 1}
                if is_wh
                else {"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0}
            ),
            engine=eng,
        )
        r = tmp_path / f"r_{tier}"
        for sub, model in readers:
            _write_reading(r, sub, doc_name, 1, text=_HTML_REAL_TABLE, model=model)
        res = refinalize_document(d, r, apply=False)
        assert len(res) == 1 and res[0].outcome == "verified" and res[0].tier == tier

    # CLI dry-run exits 0 and prints summary.
    cli_out = tmp_path / "cli_out"
    _make_finished_doc(
        cli_out,
        "fed-cli-test",
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    cli_r = tmp_path / "cli_r"
    _write_reading(cli_r, "out_ocria", "fed-cli-test", 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        cli_r, "out_lighton", "fed-cli-test", 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    rc = main([str(cli_out), "--readings-dir", str(cli_r)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY-RUN" in out
    assert "Total verified: 1" in out


def test_crash_safe_write_order_and_post_sidecar_recovery(tmp_path: Path, monkeypatch) -> None:
    """``audit_log.json``, ``tables_trust.json``, and ``refinalized_tables.json`` must be
    written strictly BEFORE sidecars (the commit point), and ``metadata.json`` strictly
    AFTER; a rerun after a simulated crash right after sidecar commit must still reconcile
    ``metadata.json`` to ``completed``."""
    import socr.refinalize.tables as tables_mod

    doc_name = "fed-crash-safe"
    page_text = "[page 1 failed: unverifiable table — see image]"
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[{"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    readings = tmp_path / "readings"
    _write_reading(readings, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        readings, "out_lighton", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )

    writes: list[str] = []
    interrupted = tmp_path / "interrupted" / doc_name
    shutil.copytree(doc_dir, interrupted)
    real_write_json = tables_mod._write_json

    def _recording_write_json(path: Path, data) -> None:
        writes.append(path.name)
        real_write_json(path, data)

    monkeypatch.setattr(tables_mod, "_write_json", _recording_write_json)
    res = refinalize_document(doc_dir, readings, apply=True)
    assert len(res) == 1 and res[0].outcome == "verified"

    sc_idx = writes.index("00001.json")
    assert writes.index("manifest.json") < sc_idx
    assert writes.index("audit_log.json") < sc_idx
    assert writes.index("tables_trust.json") < sc_idx
    assert writes.index(LOG_NAME) < sc_idx
    assert writes.index("metadata.json") > sc_idx

    def _interrupt_after_sidecar(path: Path, data) -> None:
        real_write_json(path, data)
        if path == interrupted / "pages/00001.json":
            raise OSError("interrupted after sidecar commit")

    monkeypatch.setattr(tables_mod, "_write_json", _interrupt_after_sidecar)
    with pytest.raises(OSError, match="interrupted after sidecar commit"):
        refinalize_document(interrupted, readings, apply=True)
    assert json.loads((interrupted / "metadata.json").read_text())["status"] == "partial"
    assert json.loads((interrupted / "pages/00001.json").read_text())["status"] == "success"
    monkeypatch.setattr(tables_mod, "_write_json", real_write_json)
    assert refinalize_document(interrupted, readings, apply=True) == []
    assert _snapshot_tree(interrupted) == _snapshot_tree(doc_dir)
    reconciled = json.loads((interrupted / "metadata.json").read_text())
    assert reconciled["status"] == "completed"
    assert reconciled["error"] is None
    assert reconciled["tables"]["withheld"] == 0
    assert reconciled["tables"]["verified_text"] == 1


def _add_clean_page(doc_dir: Path, page_num: int, page_text: str) -> None:
    """Append a clean terminal sidecar page so multi-page recurrence can be tested."""
    pages_dir = doc_dir / "pages"
    (pages_dir / f"{page_num:05d}.md").write_text(page_text, encoding="utf-8")
    sidecar = {
        "page_num": page_num,
        "terminal": True,
        "status": "success",
        "failure_mode": "none",
        "audit_passed": True,
        "engine": "native",
        "input_checksum": "sha256:abc123",
        "figure_refs": [],
        "verdict": {"page_num": page_num, "clauses": []},
        "winning_output": {
            "page_num": page_num,
            "text": page_text,
            "status": "success",
            "engine": "native",
            "failure_mode": "none",
            "audit_passed": True,
        },
        "audit_events": [],
    }
    (pages_dir / f"{page_num:05d}.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    md_path = next(doc_dir.glob("*.md"))
    md_path.write_text(
        md_path.read_text(encoding="utf-8") + f"\n\n## Page {page_num}\n\n{page_text}\n",
        encoding="utf-8",
    )
    meta_path = doc_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["pages"] = max(int(meta.get("pages") or 0), page_num)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def test_withheld_prose_recovery_banners_and_running_headers_do_not_block_recovery(
    tmp_path: Path,
) -> None:
    """Real withheld pages carry socr's prose-recovery banners, line-order notices, bare
    ``[page image](...)`` links, auto-generated ``**Figure N** (page P)`` headers, chart
    placement callouts, and running headers/footers that recur across >= 2 other pages;
    all of those clear cleanly while preserving chart callouts and sanitizing alt text."""
    from socr.core.manifest import (
        BORN_DIGITAL_KEEP_SENTENCES_FLAG,
        LINE_ORDER_NOTICE,
        SCANNED_PROSE_RECOVERED_FLAG,
    )
    from socr.figures.chart_regions import unresolved_placement_note

    body_prose = "Consumer spending rose moderately while inventory investment stabilized."
    placement_line = unresolved_placement_note(1, [1])
    old_page = "\n\n".join(
        [
            BORN_DIGITAL_KEEP_SENTENCES_FLAG.format(page_num=1),
            LINE_ORDER_NOTICE.format(page_num=1),
            "Domestic Developments I-5",
            "[page 1 failed: unverifiable table — see image]",
            "[page image](figures/failed_table_p1.png)",
            body_prose,
            "**Figure 3** (page 1)",
            placement_line,
            "Risks & Uncertainty",
        ]
    )
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        "fed-banners-and-header",
        page_text=old_page,
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"},
            {"check": "chart_region", "result": "FAIL", "scope": "page", "reason": "unplaced"},
        ],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}},
            {"page_num": 1, "kind": "chart_region_preserved", "data": {}},
        ],
        trust_reasons=["table_ladder_withheld"],
        figure_refs=[
            {
                "figure_num": 1,
                "page_num": 1,
                "description": "chart [region 1]\nsecond line",
                "image_path": "figures/chart_region_p1_1.png",
            }
        ],
    )
    # With only 1 other page repeating the running header/footer, non-slot residue MUST fail closed.
    _add_clean_page(
        doc_dir,
        2,
        "Domestic Developments I-7\n\nBody text on page two.\n\n"
        "Page 78 of 96 | Risks & Uncertainty",
    )
    ocria_text = (
        "```markdown\n"
        "<page_header>*Domestic Developments* <page_number>I-5</page_number></page_header>\n\n"
        "# Inflation Summary\n"
        "<table>\n"
        '  <tr><th>Series</th><th colspan="2">2000</th></tr>\n'
        "  <tr><th></th><th>Q1</th><th>Q2</th></tr>\n"
        "  <tr><td>PCE inflation</td><td>1.6</td><td>-0.1</td></tr>\n"
        "  <tr><td>Core PCE</td><td>1.2</td><td>-0.3</td></tr>\n"
        "</table>\n\n"
        f"{body_prose}\n\n"
        "<page_footer>"
        "Page <page_number>77</page_number> of 96 | Risks & Uncertainty"
        "</page_footer>\n"
        "```"
    )
    lighton_text = _HTML_REAL_TABLE_EXPANDED + f"\n\n{body_prose}"

    readings = tmp_path / "readings"
    _write_reading(
        readings, "out_ocria", "fed-banners-and-header", 1, text=ocria_text, model="ocria-1"
    )
    _write_reading(
        readings, "out_lighton", "fed-banners-and-header", 1, text=lighton_text, model="lighton-2"
    )
    res_one_other = refinalize_document(doc_dir, readings, apply=False)
    assert len(res_one_other) == 1 and res_one_other[0].outcome == "unresolved"

    # Once >= 2 other pages carry the same edge running header/footer, recovery succeeds cleanly.
    _add_clean_page(
        doc_dir,
        3,
        "Domestic Developments I-9\n\nBody text on page three.\n\n"
        "Page 79 of 96 | Risks & Uncertainty",
    )
    res = refinalize_document(doc_dir, readings, apply=True)
    assert len(res) == 1 and res[0].outcome == "verified"
    assert res[0].after_status == "warning"  # chart_region=FAIL must never restamp SUCCESS

    new_md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "| PCE inflation | 1.6 | -0.1 |" in new_md
    assert body_prose in new_md
    assert "unverified extraction" not in new_md
    assert "band reading order" not in new_md
    assert "<page_header>" not in new_md
    assert "chart_region=FAIL" in new_md
    assert placement_line in new_md
    assert r"![chart \[region 1\] second line](figures/chart_region_p1_1.png)" in new_md

    # Scanned prose-recovery banner + pure page/date/stamp furniture works on a 1-page doc.
    doc_scan = _make_finished_doc(
        tmp_path / "out_scan",
        "fed-scan-banner",
        page_text=(
            f"{SCANNED_PROSE_RECOVERED_FLAG.format(page_num=1)}\n\n"
            "Class II FOMC - Restricted (FR) June 10, 2015\n\n"
            "[page 1 failed: unverifiable table — see image]\n\n"
            f"{body_prose}\n\n"
            "Page 3 of 96"
        ),
        status="error",
        failure_mode="table_withheld",
        clauses=[{"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    ocria_pure_stamp = (
        "<page_header>Class II FOMC - Restricted (FR) June 10, 2015</page_header>\n\n"
        f"{_HTML_REAL_TABLE}\n\n{body_prose}\n\n"
        "<page_footer>Page <page_number>3</page_number> of 96</page_footer>"
    )
    r_scan = tmp_path / "r_scan"
    _write_reading(
        r_scan, "out_ocria", "fed-scan-banner", 1, text=ocria_pure_stamp, model="ocria-1"
    )
    _write_reading(
        r_scan, "out_lighton", "fed-scan-banner", 1, text=lighton_text, model="lighton-2"
    )
    res_scan = refinalize_document(doc_scan, r_scan, apply=True)
    assert len(res_scan) == 1 and res_scan[0].outcome == "verified"
    assert res_scan[0].after_status == "success"


def test_furniture_tags_cannot_hide_dropped_body_prose_footnotes_or_math(tmp_path: Path) -> None:
    """P0 silent-data-loss guard: wrapping captions, sources, notes, units, data integers,
    watermarked lines, split paragraphs, interior lines, or off-page scaffolding into
    furniture tags MUST fail closed."""
    from socr.core.manifest import BORN_DIGITAL_KEEP_SENTENCES_FLAG

    # 1. Single-page (<=4-line edge) attacks that MUST stay unresolved.
    single_page_cases = [
        (
            "prose-sentence",
            "Consumer spending decelerated sharply in the fourth quarter.",
            "<page_header>"
            "Consumer spending decelerated sharply in the fourth quarter."
            "</page_header>",
        ),
        (
            "table-caption",
            "Table 3. Selected Balance Sheet Items",
            "<page_header>Table 3. Selected Balance Sheet Items</page_header>",
        ),
        (
            "sources-plural",
            "Sources: Federal Reserve Board; Bureau of Economic Analysis",
            "<page_footer>"
            "Sources: Federal Reserve Board; Bureau of Economic Analysis"
            "</page_footer>",
        ),
        (
            "asterisk-note",
            "* Seasonally adjusted annual rate excluding motor vehicles",
            "<page_footer>* Seasonally adjusted annual rate excluding motor vehicles</page_footer>",
        ),
        (
            "numbered-note-no-period",
            "1 Excludes food and energy components",
            "<page_footer>1 Excludes food and energy components</page_footer>",
        ),
        (
            "short-heading",
            "Consumer Spending and Housing Investment",
            "<page_header>Consumer Spending and Housing Investment</page_header>",
        ),
        (
            "integer-data-line",
            "Total households 1,234 2,345 3,456",
            "<page_footer>Total households 1,234 2,345 3,456</page_footer>",
        ),
        (
            "unemployment-integer",
            "Unemployment rate rose to 6 per cent",
            "<page_footer>Unemployment rate rose to 6 per cent</page_footer>",
        ),
        (
            "split-three-headers",
            "Real spending grew steadily\nwhile core inflation remained\nsubdued in Q4.",
            "<page_header>Real spending grew steadily</page_header>\n"
            "<page_header>while core inflation remained</page_header>\n"
            "<page_header>subdued in Q4.</page_header>",
        ),
        (
            "marker-plus-units",
            "Page 3 | All figures in billions of dollars",
            "<page_footer>Page 3 | All figures in billions of dollars</page_footer>",
        ),
        (
            "marker-plus-source",
            "Page 4 | Source: Haver Analytics",
            "<page_footer>Page 4 | Source: Haver Analytics</page_footer>",
        ),
        (
            "confidential-plus-note",
            "Confidential - Note: shaded areas are recessions",
            "<page_footer>Confidential - Note: shaded areas are recessions</page_footer>",
        ),
        (
            "marker-plus-2045-data",
            "Page 3 | Reserve balances 2045",
            "<page_header>Page 3 | Reserve balances 2045</page_header>",
        ),
        (
            "watermark-units",
            "All figures in billions of dollars",
            "<watermark>All figures in billions of dollars</watermark>",
        ),
        (
            "display-math",
            "$$y_t = \\alpha + \\beta x_t$$",
            "<page_header>$$y_t = \\alpha + \\beta x_t$$</page_header>",
        ),
    ]
    for label, old_content, wrapped_furniture in single_page_cases:
        doc_name = f"fed-hide-{label}"
        old_page = (
            f"{BORN_DIGITAL_KEEP_SENTENCES_FLAG.format(page_num=1)}\n\n"
            "[page 1 failed: unverifiable table — see image]\n\n"
            f"{old_content}"
        )
        doc_dir = _make_finished_doc(
            tmp_path / f"out_{label}",
            doc_name,
            page_text=old_page,
            status="error",
            failure_mode="table_withheld",
            clauses=[
                {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}
            ],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_withheld"],
        )
        readings = tmp_path / f"r_{label}"
        _write_reading(
            readings,
            "out_ocria",
            doc_name,
            1,
            text=f"{wrapped_furniture}\n\n{_HTML_REAL_TABLE}",
            model="ocria-1",
        )
        _write_reading(
            readings,
            "out_lighton",
            doc_name,
            1,
            text=_HTML_REAL_TABLE_EXPANDED,
            model="lighton-2",
        )
        res = refinalize_document(doc_dir, readings, apply=True)
        assert len(res) == 1 and res[0].outcome == "unresolved", f"Case {label} failed open!"

    # 2. Single-trigger disqualifier & multi-line & non-slot-digit pins EVEN when the line
    #    recurs on >= 2 other pages of the document (kills each individual disqualifier mutant).
    recurring_forbidden = [
        (
            "rec-source",
            "Page 4 | Source: Haver Analytics",
            "<page_footer>Page 4 | Source: Haver Analytics</page_footer>",
        ),
        (
            "rec-note",
            "Confidential - Note: shaded areas are recessions",
            "<page_footer>Confidential - Note: shaded areas are recessions</page_footer>",
        ),
        (
            "rec-star-bullet",
            "* Seasonally adjusted annual rate",
            "<page_footer>* Seasonally adjusted annual rate</page_footer>",
        ),
        (
            "rec-numbered-dot",
            "1. Seasonally adjusted series",
            "<page_footer>1. Seasonally adjusted series</page_footer>",
        ),
        (
            "rec-table-ref",
            "Page 3 | Table 3 Summary",
            "<page_header>Page 3 | Table 3 Summary</page_header>",
        ),
        (
            "rec-bare-year-data",
            "Page 3 | Reserve balances 2045",
            "<page_header>Page 3 | Reserve balances 2045</page_header>",
        ),
        (
            "rec-multiline-block",
            "Domestic Developments I-5\nSecondary line",
            "<page_header>Domestic Developments I-5\nSecondary line</page_header>",
        ),
    ]
    for label, line_txt, wrapped in recurring_forbidden:
        doc_name = f"fed-{label}"
        doc_dir = _make_finished_doc(
            tmp_path / f"out_{label}",
            doc_name,
            page_text=(
                f"{BORN_DIGITAL_KEEP_SENTENCES_FLAG.format(page_num=1)}\n\n"
                "[page 1 failed: unverifiable table — see image]\n\n"
                f"{line_txt}"
            ),
            status="error",
            failure_mode="table_withheld",
            clauses=[
                {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}
            ],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_withheld"],
        )
        _add_clean_page(doc_dir, 2, f"{line_txt}\n\nOther page two prose.")
        _add_clean_page(doc_dir, 3, f"{line_txt}\n\nOther page three prose.")
        r_dir = tmp_path / f"r_{label}"
        _write_reading(
            r_dir,
            "out_ocria",
            doc_name,
            1,
            text=f"{wrapped}\n\n{_HTML_REAL_TABLE}",
            model="ocria-1",
        )
        _write_reading(
            r_dir, "out_lighton", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
        )
        res = refinalize_document(doc_dir, r_dir, apply=True)
        assert len(res) == 1 and res[0].outcome == "unresolved", f"Recurring {label} failed open!"

    # 3. Interior body line smuggled into a recurring running header MUST fail closed.
    interior_lines = [
        "Lead line one",
        "Lead line two",
        "Domestic Developments",
        "Tail line one",
        "Tail line two",
    ]
    doc_int = _make_finished_doc(
        tmp_path / "out_interior",
        "fed-hide-interior",
        page_text=(
            f"{BORN_DIGITAL_KEEP_SENTENCES_FLAG.format(page_num=1)}\n\n"
            "[page 1 failed: unverifiable table — see image]\n\n" + "\n".join(interior_lines)
        ),
        status="error",
        failure_mode="table_withheld",
        clauses=[{"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    _add_clean_page(doc_int, 2, "Domestic Developments I-7\n\nPage two body.")
    _add_clean_page(doc_int, 3, "Domestic Developments I-9\n\nPage three body.")
    kept_edges = "\n".join(interior_lines[:2] + interior_lines[3:])
    r_int = tmp_path / "r_interior"
    _write_reading(
        r_int,
        "out_ocria",
        "fed-hide-interior",
        1,
        text=(
            "<page_header>Domestic Developments I-5</page_header>\n\n"
            f"{_HTML_REAL_TABLE}\n\n{kept_edges}"
        ),
        model="ocria-1",
    )
    _write_reading(
        r_int,
        "out_lighton",
        "fed-hide-interior",
        1,
        text=f"{_HTML_REAL_TABLE_EXPANDED}\n\n{kept_edges}",
        model="lighton-2",
    )
    res_int = refinalize_document(doc_int, r_int, apply=True)
    assert len(res_int) == 1 and res_int[0].outcome == "unresolved"

    # 4. Page-scoping pins: off-page figure stub and off-page failed-table link on page 1
    #    MUST remain in old_prose and fail closed when omitted by the replacement.
    for label, off_page_line in (
        ("off-page-figure-stub", "**Figure 3** (page 2)"),
        ("off-page-failed-link", "[page image](figures/failed_table_p2.png)"),
    ):
        doc_off = _make_finished_doc(
            tmp_path / f"out_{label}",
            f"fed-{label}",
            page_text=f"[page 1 failed: unverifiable table — see image]\n\n{off_page_line}",
            status="error",
            failure_mode="table_withheld",
            clauses=[
                {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}
            ],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_withheld"],
        )
        r_off = tmp_path / f"r_{label}"
        _write_reading(
            r_off, "out_ocria", f"fed-{label}", 1, text=_HTML_REAL_TABLE, model="ocria-1"
        )
        _write_reading(
            r_off,
            "out_lighton",
            f"fed-{label}",
            1,
            text=_HTML_REAL_TABLE_EXPANDED,
            model="lighton-2",
        )
        res_off = refinalize_document(doc_off, r_off, apply=True)
        assert len(res_off) == 1 and res_off[0].outcome == "unresolved", f"{label} was stripped!"


def test_preserve_figure_links_relativizes_and_deduplicates_absolute_paths(tmp_path: Path) -> None:
    """``sidecar["figure_refs"][i]["image_path"]`` holds absolute Stage 1 paths
    (e.g. ``/scratch/.../doc/figures/figure_14_page1.png``). Refinalizing must
    normalize verified same-doc paths to doc-relative paths, preserve non-file URIs
    (including ``data:`` and protocol-relative ``//``), unwrap ``file:///``, and
    refuse to fabricate dead or cross-document links."""
    doc_name = "fed-abs-fig"
    out_root = tmp_path / "out"
    doc_dir_expected = out_root / doc_name
    local_abs_fig15 = str(doc_dir_expected / "figures" / "figure_15_page1.png")
    local_custom_subdir = str(doc_dir_expected / "charts" / "custom_p1.png")
    cluster_abs_fig14 = (
        f"/scratch/3179349/fed-full-5870/out/docs/p2k-09/w11/{doc_name}/figures/figure_14_page1.png"
    )
    file_url_chart = f"file:///scratch/3179349/old-run/{doc_name}/figures/file_url_p1.png"
    other_doc_fig14 = "/scratch/3179349/old-run/other-doc/figures/figure_14_page1.png"
    missing_same_doc = f"/scratch/3179349/old-run/{doc_name}/figures/does_not_exist.png"
    unrelated_abs = "/tmp/unrelated/ghost.png"
    data_uri = "data:image/png;base64,iVBOR//AA=="
    old_page = (
        "[page 1 failed: unverifiable table — see image]\n\n"
        "Note. Quarterly data.\n\n"
        "![Figure 14](figures/figure_14_page1.png)\n\n"
        f"![Legacy chart](/scratch/3179349/old-run/{doc_name}/figures/chart_p1.png)\n\n"
        f"![File URL chart]({file_url_chart})\n\n"
        f"![Custom subdir]({local_custom_subdir})\n\n"
        f"![Inline data]({data_uri})\n\n"
        "![CDN chart](//cdn.example/chart.png)"
    )
    doc_dir = _make_finished_doc(
        out_root,
        doc_name,
        page_text=old_page,
        status="error",
        failure_mode="table_withheld",
        clauses=[{"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}},
        ],
        trust_reasons=["table_ladder_withheld"],
        figure_refs=[
            {
                "figure_num": 14,
                "page_num": 1,
                "description": "",
                "image_path": cluster_abs_fig14,
            },
            {
                "figure_num": 15,
                "page_num": 1,
                "description": "",
                "image_path": local_abs_fig15,
            },
        ],
    )
    # Create the real on-disk assets belonging to this doc.
    (doc_dir / "figures").mkdir(parents=True, exist_ok=True)
    for fname in ("figure_14_page1.png", "figure_15_page1.png", "chart_p1.png", "file_url_p1.png"):
        (doc_dir / "figures" / fname).write_bytes(b"PNG")
    (doc_dir / "charts").mkdir(parents=True, exist_ok=True)
    (doc_dir / "charts" / "custom_p1.png").write_bytes(b"PNG")

    readings = tmp_path / "readings"
    body_note = "Note. Quarterly data."
    _write_reading(
        readings,
        "out_ocria",
        doc_name,
        1,
        text=f"{_HTML_REAL_TABLE}\n\n{body_note}",
        model="ocria-1",
    )
    _write_reading(
        readings,
        "out_lighton",
        doc_name,
        1,
        text=f"{_HTML_REAL_TABLE_EXPANDED}\n\n{body_note}",
        model="lighton-2",
    )

    res = refinalize_document(doc_dir, readings, apply=True)
    assert len(res) == 1 and res[0].outcome == "verified"

    frag_md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    doc_md = (doc_dir / f"{doc_name}.md").read_text(encoding="utf-8")
    sidecar_text = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))[
        "winning_output"
    ]["text"]

    for label, text in (("page_md", frag_md), ("doc_md", doc_md), ("sidecar", sidecar_text)):
        assert "/scratch/" not in text, f"cluster path leaked into {label}: {text}"
        assert str(tmp_path) not in text, f"local absolute path leaked into {label}: {text}"
        assert text.count("figures/figure_14_page1.png") == 1, f"duplicate in {label}: {text}"
        assert "![Figure 14](figures/figure_14_page1.png)" in text
        assert "![Figure on page 1](figures/figure_15_page1.png)" in text
        assert "![Legacy chart](figures/chart_p1.png)" in text
        assert "![File URL chart](figures/file_url_p1.png)" in text
        # Non-asset subdir under doc_dir pins doc_dir plumbing through refinalize_document.
        assert "![Custom subdir](charts/custom_p1.png)" in text
        # data: URI (containing //) and protocol-relative URL preserved verbatim.
        assert f"![Inline data]({data_uri})" in text
        assert "![CDN chart](//cdn.example/chart.png)" in text

    # Fail-closed checks: cross-doc path (even with colliding filename), missing same-doc
    # file, and unrelated absolute path must NOT be fabricated into figures/... links.
    from socr.refinalize.tables import _normalize_figure_target

    assert _normalize_figure_target(other_doc_fig14, doc_dir=doc_dir) == other_doc_fig14
    assert _normalize_figure_target(missing_same_doc, doc_dir=doc_dir) == missing_same_doc
    assert _normalize_figure_target(unrelated_abs, doc_dir=doc_dir) == unrelated_abs
    assert _normalize_figure_target("./figures/figure_14_page1.png", doc_dir=doc_dir) == (
        "./figures/figure_14_page1.png"
    )


def test_preserve_figure_links_rewrites_absolute_target_inside_new_body(tmp_path: Path) -> None:
    """When ``new_body`` itself carries an absolute host path (for instance on an
    unverified page whose existing body is spliced/kept), ``_preserve_figure_links``
    must rewrite the target in ``new_body`` rather than only normalizing it for
    deduplication."""
    doc_name = "fed-body-abs"
    out_root = tmp_path / "out"
    abs_path = f"/scratch/3179349/run/{doc_name}/figures/spliced_chart_p1.png"
    old_page = (
        f"{_EXISTING_UNVERIFIED_MD}\n\n"
        f"![Spliced chart]({abs_path})\n\n"
        "![CDN chart](//cdn.example/spliced.png)"
    )
    doc_dir = _make_finished_doc(
        out_root,
        doc_name,
        page_text=old_page,
        status="warning",
        failure_mode="table_unverified",
        clauses=[
            {"check": "source_evidence", "result": "UNKNOWN", "scope": "table", "reason": "x"}
        ],
        audit_events=[
            {"page_num": 1, "kind": "table_unverified_witness", "data": {"table_id": "t0"}},
        ],
        trust_reasons=["table_unverified_witness"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
    )
    (doc_dir / "figures").mkdir(parents=True, exist_ok=True)
    (doc_dir / "figures" / "spliced_chart_p1.png").write_bytes(b"PNG")
    readings = tmp_path / "readings"
    _write_reading(readings, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        readings, "out_lighton", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )

    res = refinalize_document(doc_dir, readings, apply=True)
    assert len(res) == 1 and res[0].outcome == "verified"

    frag_md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    doc_md = (doc_dir / f"{doc_name}.md").read_text(encoding="utf-8")
    sidecar_text = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))[
        "winning_output"
    ]["text"]

    for label, text in (("page_md", frag_md), ("doc_md", doc_md), ("sidecar", sidecar_text)):
        assert "/scratch/" not in text, f"host path leaked in {label}: {text}"
        assert "![Spliced chart](figures/spliced_chart_p1.png)" in text
        assert "![CDN chart](//cdn.example/spliced.png)" in text

    # Also pin _preserve_figure_links directly when new_body itself carries an absolute target.
    from socr.refinalize.tables import _preserve_figure_links

    rebuilt = _preserve_figure_links(
        f"Summary.\n\n![Body chart]({abs_path})\n\n![CDN](//cdn.example/a.png)",
        old_text="",
        sidecar={"page_num": 1, "figure_refs": [{"image_path": abs_path}]},
        keep_failed_table_image=False,
        doc_dir=doc_dir,
    )
    assert "/scratch/" not in rebuilt
    assert rebuilt.count("figures/spliced_chart_p1.png") == 1
    assert "![Body chart](figures/spliced_chart_p1.png)" in rebuilt
    assert "![CDN](//cdn.example/a.png)" in rebuilt


def test_paddleocr_tiers_ship_full_page_partner_body_and_preserve_provenance(
    tmp_path: Path,
) -> None:
    """PaddleOCR-VL-1.8 tiers (2a, 2b, 2c, 5d) must ship the clean single-pass full-page
    partner's body rather than PaddleOCR's 2-stage layout-cropped body (which can duplicate
    overlapping footnote regions), while recording PaddleOCR as reader_b in provenance."""
    clean_partner = f"{_HTML_REAL_TABLE}\n\nNote 1. Seasonally adjusted annual rate."
    # Simulate 2-stage PP-DocLayoutV4 overlapping footnote box duplicating the footnote line.
    paddle_with_dup = (
        f"{_HTML_REAL_TABLE_EXPANDED}\n\n"
        "Note 1. Seasonally adjusted annual rate.\n\n"
        "Note 1. Seasonally adjusted annual rate."
    )
    cases = [
        (
            "2a_ocria_paddleocr_agree",
            "out_ocria",
            "llamaindex/OCRia-1",
            "ocria",
            "ocria+paddleocr",
            "vllm",
        ),
        (
            "2b_lighton_paddleocr_agree",
            "out_lighton",
            "lightonai/LightOnOCR-2-1B",
            "lighton",
            "lighton+paddleocr",
            "vllm",
        ),
        (
            "2c_qwen3vl_paddleocr_agree",
            "out_qwen3vl",
            "Qwen/Qwen3-VL-30B-A3B-Instruct",
            "qwen3vl",
            "qwen3vl+paddleocr",
            "vllm",
        ),
        (
            "5d_gemini_paddleocr_agree",
            "out_gemini",
            "gemini-4-neon",
            "gemini",
            "gemini+paddleocr",
            "gemini",
        ),
    ]
    for tier, partner_sub, partner_model, expected_source, expected_pair, expected_eng in cases:
        doc_name = f"fed-{tier}"
        doc_dir = _make_finished_doc(
            tmp_path / f"out_{tier}",
            doc_name,
            page_text=(
                "[page 1 failed: unverifiable table — see image]\n\n"
                "Note 1. Seasonally adjusted annual rate."
            ),
            status="error",
            failure_mode="table_withheld",
            clauses=[],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_withheld"],
            tables_meta={
                "shipped_text": 0,
                "verified_text": 0,
                "unverified_text": 0,
                "withheld": 1,
            },
        )
        r = tmp_path / f"r_{tier}"
        _write_reading(r, partner_sub, doc_name, 1, text=clean_partner, model=partner_model)
        _write_reading(
            r,
            "out_paddleocr",
            doc_name,
            1,
            text=paddle_with_dup,
            model="PaddlePaddle/PaddleOCR-VL-1.8",
        )

        res = refinalize_document(doc_dir, r, apply=True)
        assert len(res) == 1
        assert res[0].outcome == "verified", tier
        assert res[0].tier == tier
        assert res[0].winner_pair == expected_pair

        frag_md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
        doc_md = (doc_dir / f"{doc_name}.md").read_text(encoding="utf-8")
        sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
        # Clean partner body shipped (footnote appears once, not duplicated by layout crops).
        assert frag_md.count("Seasonally adjusted annual rate.") == 1, tier
        assert doc_md.count("Seasonally adjusted annual rate.") == 1, tier
        assert sc["winning_output"]["engine"] == expected_eng, tier
        assert sc["winning_output"]["provider_model"] == partner_model, tier
        ev = next(e for e in sc["audit_events"] if e.get("kind") == "table_two_reader_verified")
        assert ev["data"]["winner_source"] == expected_source
        assert ev["data"]["winner_pair"] == expected_pair
        assert ev["data"]["reader_a_model"] == partner_model
        assert ev["data"]["reader_b_model"] == "PaddlePaddle/PaddleOCR-VL-1.8"


def test_paddleocr_family_independence_tier_priority_and_prose_gate(tmp_path: Path) -> None:
    """Pins ERNIE family independence (blocking paddleocr+ernie and paddleocr+paddleocr),
    tier priority (1_strict_ab > 2a_ocria_paddleocr_agree > 5a_gemini_ocria_agree),
    2d_existing_paddleocr_agree apply path, and fail-closed prose gate on paddleocr pairs."""
    doc_name = "fed-paddle-guard"
    withheld_body = (
        "[page 1 failed: unverifiable table — see image]\n\nNote 1. Excludes Alaska 17.4 percent."
    )

    def _make_withheld(subdir: str) -> Path:
        return _make_finished_doc(
            tmp_path / subdir,
            doc_name,
            page_text=withheld_body,
            status="error",
            failure_mode="table_withheld",
            clauses=[],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_withheld"],
            tables_meta={
                "shipped_text": 0,
                "verified_text": 0,
                "unverified_text": 0,
                "withheld": 1,
            },
        )

    full_ok = f"{_HTML_REAL_TABLE}\n\nNote 1. Excludes Alaska 17.4 percent."
    full_ok_exp = f"{_HTML_REAL_TABLE_EXPANDED}\n\nNote 1. Excludes Alaska 17.4 percent."
    bad_table = _HTML_REAL_TABLE.replace("1.6", "99.9")
    assert bad_table != _HTML_REAL_TABLE

    # 1. Same-family ERNIE pairs, unrecognized custom serving aliases, and misplaced models
    #    MUST fail closed (both via reader-dir family check AND via _models_independent on
    #    existing vision pages).
    for label, sub_a, mod_a, sub_b, mod_b in (
        (
            "ernie_vs_paddleocr",
            "out_ocria",
            "baidu/ERNIE-4.5-VL-28B",
            "out_paddleocr",
            "PaddlePaddle/PaddleOCR-VL-1.8",
        ),
        (
            "paddle16_vs_paddle18",
            "out_lighton",
            "PaddlePaddle/PaddleOCR-VL-1.6",
            "out_paddleocr",
            "PaddlePaddle/PaddleOCR-VL-1.8",
        ),
        (
            "misplaced_qwen_in_paddleocr",
            "out_ocria",
            "llamaindex/OCRia-1",
            "out_paddleocr",
            "Qwen/Qwen3-VL-30B-A3B-Instruct",
        ),
        (
            "misplaced_lighton_in_paddleocr",
            "out_ocria",
            "llamaindex/OCRia-1",
            "out_paddleocr",
            "lightonai/LightOnOCR-2-1B",
        ),
        (
            "unrecognized_alias_in_paddleocr",
            "out_ocria",
            "llamaindex/OCRia-1",
            "out_paddleocr",
            "custom-vllm-serving-alias",
        ),
        (
            "unrelated_paddlenlp_in_paddleocr",
            "out_ocria",
            "llamaindex/OCRia-1",
            "out_paddleocr",
            "PaddleNLP/uie-base",
        ),
    ):
        d = _make_withheld(f"ind_{label}")
        r = tmp_path / f"r_ind_{label}"
        _write_reading(r, sub_a, doc_name, 1, text=full_ok, model=mod_a)
        _write_reading(r, sub_b, doc_name, 1, text=full_ok_exp, model=mod_b)
        assert refinalize_document(d, r, apply=True)[0].outcome == "unresolved", label

    # Recognized PaddleOCR / PP-OCR / PP-Structure / ERNIE aliases in out_paddleocr succeed
    # against ocria (positively pinning every ERNIE token in _MODEL_FAMILY_MAP).
    for alias in (
        "paddle-ocr-vl-1.8",
        "PP-OCRv5",
        "PPOCRv5",
        "PP-StructureV3",
        "baidu/ERNIE-4.5-VL-28B",
    ):
        d_al = _make_withheld(f"alias_{alias.replace('/', '_')}")
        r_al = tmp_path / f"r_alias_{alias.replace('/', '_')}"
        _write_reading(r_al, "out_ocria", doc_name, 1, text=full_ok, model="llamaindex/OCRia-1")
        _write_reading(r_al, "out_paddleocr", doc_name, 1, text=full_ok_exp, model=alias)
        res_al = refinalize_document(d_al, r_al, apply=True)
        assert res_al[0].outcome == "verified", alias
        assert res_al[0].tier == "2a_ocria_paddleocr_agree", alias
        assert res_al[0].after_status == "success", alias

    # Existing paddleocr/ERNIE page paired with out_paddleocr (or unrecognized vllm alias)
    # MUST stay unresolved via _models_independent / _existing_vision_identity.
    for idx, (eng, pmodel, rmod) in enumerate(
        (
            ("paddleocr", "", "PaddlePaddle/PaddleOCR-VL-1.8"),
            ("paddleocr", "", "baidu/ERNIE-4.5-VL-28B"),
            ("vllm", "baidu/ERNIE-4.5-VL-28B", "PaddlePaddle/PaddleOCR-VL-1.8"),
            ("vllm", "PaddlePaddle/PaddleOCR-VL-1.8", "PaddlePaddle/PaddleOCR-VL-1.6"),
            ("vllm", "PP-OCRv5", "paddle-ocr-vl-1.8"),
            ("vllm", "custom-vllm-serving-alias", "PaddlePaddle/PaddleOCR-VL-1.8"),
        )
    ):
        d_ex = _make_finished_doc(
            tmp_path / f"ex_pad_{idx}",
            f"fed-ex-pad-{idx}",
            page_text=_EXISTING_UNVERIFIED_MD,
            status="warning",
            failure_mode="none",
            clauses=[],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_unverified"],
            tables_meta={
                "shipped_text": 1,
                "verified_text": 0,
                "unverified_text": 1,
                "withheld": 0,
            },
            engine=eng,
            provider_model=pmodel,
        )
        r_ex = tmp_path / f"r_ex_pad_{idx}"
        _write_reading(
            r_ex, "out_paddleocr", f"fed-ex-pad-{idx}", 1, text=_HTML_REAL_TABLE, model=rmod
        )
        assert refinalize_document(d_ex, r_ex, apply=True)[0].outcome == "unresolved", (eng, pmodel)

    # 2. Tier priority:
    #    - 1_strict_ab > 2a_ocria_paddleocr_agree > 5a_gemini_ocria_agree
    #    - 2a_ocria_paddleocr_agree > 2c_qwen3vl_paddleocr_agree (ships ocria, not qwen3vl)
    #    - 2b_lighton_paddleocr_agree > 3b_lighton_qwen3vl_agree (ships lighton, not qwen3vl)
    #    - 2c_qwen3vl_paddleocr_agree > 3d_existing_qwen3vl_agree on unverified gemini page
    #    - 2b_lighton_paddleocr_agree > 4_existing_agrees on unverified qwen page
    d_prio_free = _make_withheld("prio_free")
    r_prio_free = tmp_path / "r_prio_free"
    _write_reading(r_prio_free, "out_ocria", doc_name, 1, text=full_ok, model="llamaindex/OCRia-1")
    _write_reading(
        r_prio_free, "out_lighton", doc_name, 1, text=bad_table, model="lightonai/LightOnOCR-2-1B"
    )
    _write_reading(
        r_prio_free,
        "out_paddleocr",
        doc_name,
        1,
        text=full_ok_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(r_prio_free, "out_gemini", doc_name, 1, text=full_ok, model="gemini-4-neon")
    res_free = refinalize_document(d_prio_free, r_prio_free, apply=True)
    assert res_free[0].outcome == "verified"
    assert res_free[0].tier == "2a_ocria_paddleocr_agree"
    assert res_free[0].after_status == "warning"
    assert res_free[0].dissenting_count == 1

    d_prio_t1 = _make_withheld("prio_t1")
    r_prio_t1 = tmp_path / "r_prio_t1"
    _write_reading(r_prio_t1, "out_ocria", doc_name, 1, text=full_ok, model="llamaindex/OCRia-1")
    _write_reading(
        r_prio_t1, "out_lighton", doc_name, 1, text=full_ok_exp, model="lightonai/LightOnOCR-2-1B"
    )
    _write_reading(
        r_prio_t1,
        "out_paddleocr",
        doc_name,
        1,
        text=full_ok_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    res_t1 = refinalize_document(d_prio_t1, r_prio_t1, apply=True)
    assert res_t1[0].outcome == "verified"
    assert res_t1[0].tier == "1_strict_ab"
    assert res_t1[0].after_status == "success"
    assert res_t1[0].dissenting_count == 0

    # 2a beats 2c inside Tier 2 (ships ocria rather than qwen3vl).
    d_2a_vs_2c = _make_withheld("prio_2a_vs_2c")
    r_2a_vs_2c = tmp_path / "r_2a_vs_2c"
    _write_reading(r_2a_vs_2c, "out_ocria", doc_name, 1, text=full_ok, model="llamaindex/OCRia-1")
    _write_reading(
        r_2a_vs_2c,
        "out_qwen3vl",
        doc_name,
        1,
        text=full_ok_exp,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    _write_reading(
        r_2a_vs_2c,
        "out_paddleocr",
        doc_name,
        1,
        text=full_ok_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    res_2a_2c = refinalize_document(d_2a_vs_2c, r_2a_vs_2c, apply=True)
    assert res_2a_2c[0].tier == "2a_ocria_paddleocr_agree"
    sc_2a_2c = json.loads((d_2a_vs_2c / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_2a_2c["winning_output"]["provider_model"] == "llamaindex/OCRia-1"
    assert sc_2a_2c["status"] == "success"

    # Tier 2b beats Tier 3b (ships lighton rather than qwen3vl).
    d_2b_vs_3b = _make_withheld("prio_2b_vs_3b")
    r_2b_vs_3b = tmp_path / "r_2b_vs_3b"
    _write_reading(
        r_2b_vs_3b, "out_lighton", doc_name, 1, text=full_ok, model="lightonai/LightOnOCR-2-1B"
    )
    _write_reading(
        r_2b_vs_3b,
        "out_paddleocr",
        doc_name,
        1,
        text=full_ok_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_2b_vs_3b,
        "out_qwen3vl",
        doc_name,
        1,
        text=full_ok_exp,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    res_2b_3b = refinalize_document(d_2b_vs_3b, r_2b_vs_3b, apply=True)
    assert res_2b_3b[0].tier == "2b_lighton_paddleocr_agree"
    sc_2b_3b = json.loads((d_2b_vs_3b / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_2b_3b["winning_output"]["provider_model"] == "lightonai/LightOnOCR-2-1B"
    assert sc_2b_3b["status"] == "success"

    # Tier 2c beats Tier 3d on an unverified gemini page when paddleocr and qwen3vl both agree.
    d_2c_vs_3d = _make_finished_doc(
        tmp_path / "prio_2c_vs_3d",
        "fed-2c-3d",
        page_text=_EXISTING_UNVERIFIED_MD,
        status="warning",
        failure_mode="none",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
        ],
        trust_reasons=["table_ladder_unverified"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine="gemini",
        provider_model="gemini-4-neon",
    )
    r_2c_vs_3d = tmp_path / "r_2c_vs_3d"
    _write_reading(
        r_2c_vs_3d,
        "out_paddleocr",
        "fed-2c-3d",
        1,
        text=_HTML_REAL_TABLE,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_2c_vs_3d,
        "out_qwen3vl",
        "fed-2c-3d",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    res_2c_vs_3d = refinalize_document(d_2c_vs_3d, r_2c_vs_3d, apply=True)
    assert res_2c_vs_3d[0].tier == "2c_qwen3vl_paddleocr_agree"
    # GH-1500: qwen3vl winners preserve extracted table text as WARNING (never SUCCESS).
    assert res_2c_vs_3d[0].after_status == "warning"

    # Tier 2b beats Tier 4 (4_existing_agrees) on an unverified qwen page when lighton and
    # paddleocr both agree with existing.

    d_2b_vs_4 = _make_finished_doc(
        tmp_path / "prio_2b_vs_4",
        "fed-2b-4",
        page_text=_EXISTING_UNVERIFIED_MD,
        status="warning",
        failure_mode="none",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
        ],
        trust_reasons=["table_ladder_unverified"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine="qwen",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    r_2b_vs_4 = tmp_path / "r_2b_vs_4"
    _write_reading(
        r_2b_vs_4,
        "out_lighton",
        "fed-2b-4",
        1,
        text=_HTML_REAL_TABLE,
        model="lightonai/LightOnOCR-2-1B",
    )
    _write_reading(
        r_2b_vs_4,
        "out_paddleocr",
        "fed-2b-4",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    res_2b_4 = refinalize_document(d_2b_vs_4, r_2b_vs_4, apply=True)
    assert res_2b_4[0].tier == "2b_lighton_paddleocr_agree"
    assert res_2b_4[0].after_status == "success"

    # 3. Fail-closed prose gate on 2a_ocria_paddleocr_agree: dropping footnote number 17.4
    #    from shipped body must fail closed even when both tables agree.
    d_drop = _make_withheld("prose_drop")
    r_drop = tmp_path / "r_prose_drop"
    _write_reading(
        r_drop, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="llamaindex/OCRia-1"
    )
    _write_reading(
        r_drop,
        "out_paddleocr",
        doc_name,
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    assert refinalize_document(d_drop, r_drop, apply=True)[0].outcome == "unresolved"

    # 4. 2d_existing_paddleocr_agree apply path keeps existing vision body & engine verbatim.
    d_2d = _make_finished_doc(
        tmp_path / "apply_2d",
        "fed-2d",
        page_text=_EXISTING_UNVERIFIED_MD,
        status="warning",
        failure_mode="none",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
        ],
        trust_reasons=["table_ladder_unverified"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine="qwen",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    r_2d = tmp_path / "r_apply_2d"
    _write_reading(
        r_2d,
        "out_paddleocr",
        "fed-2d",
        1,
        text=_HTML_REAL_TABLE,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    res_2d = refinalize_document(d_2d, r_2d, apply=True)
    assert res_2d[0].outcome == "verified" and res_2d[0].tier == "2d_existing_paddleocr_agree"
    sc_2d = json.loads((d_2d / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_2d["winning_output"]["engine"] == "qwen"
    assert sc_2d["winning_output"]["provider_model"] == "qwen3-vl:30b-a3b-instruct"

    # 5. Existing pure-vision paddleocr page IS eligible when paired with independent ocria.
    d_ex_ok = _make_finished_doc(
        tmp_path / "ex_pad_ok",
        "fed-ex-pad-ok",
        page_text=_EXISTING_UNVERIFIED_MD,
        status="warning",
        failure_mode="none",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
        ],
        trust_reasons=["table_ladder_unverified"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine="paddleocr",
        provider_model="",
    )
    r_ex_ok = tmp_path / "r_ex_pad_ok"
    _write_reading(
        r_ex_ok, "out_ocria", "fed-ex-pad-ok", 1, text=_HTML_REAL_TABLE, model="llamaindex/OCRia-1"
    )
    res_ex_ok = refinalize_document(d_ex_ok, r_ex_ok, apply=True)
    assert res_ex_ok[0].outcome == "verified" and res_ex_ok[0].tier == "4_existing_agrees"


def test_dissenting_readers_surface_warning_and_block_trust_clearance(
    tmp_path: Path, capsys
) -> None:
    """P0 correlated-error guard: when two readers agree bidirectionally while another valid
    loaded reader (or an independent existing vision reading being replaced) disagrees, the
    consensus table still ships as WARNING (never SUCCESS) with a canonical
    ``second_reader_numbers`` mark, structured ``dissenting_readers`` metadata, preserved
    failed-table image link, and unresolved ``tables_trust.json``."""
    # 1. tables_trust unit guard: unanimous table_two_reader_verified clears prior distrust;
    #    a dissenting event does NOT clear prior distrust.
    trust_clean = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(page_num=1, kind="table_ladder_withheld", data={"table_id": "t0"}),
            AuditEvent(
                page_num=1,
                kind=TABLE_TWO_READER_VERIFIED_KIND,
                data={"tier": "2a_ocria_paddleocr_agree"},
            ),
        ],
    )
    assert trust_clean.untrusted_pages == []
    assert trust_clean.resolved_pages == [1]

    trust_dissent = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(page_num=1, kind="table_ladder_withheld", data={"table_id": "t0"}),
            AuditEvent(
                page_num=1,
                kind=TABLE_TWO_READER_VERIFIED_KIND,
                data={
                    "tier": "2a_ocria_paddleocr_agree",
                    "dissenting_readers": [
                        {
                            "reader": "gemini",
                            "model": "gemini-4-neon",
                            "outcome": "disagree",
                            "diff_count": 2,
                        }
                    ],
                },
            ),
        ],
    )
    assert trust_dissent.untrusted_pages == [1]
    assert trust_dissent.resolved_pages == []

    # 2a. Contested 2-vs-2 split MUST fail closed (unresolved): when ocria + paddleocr agree
    #     on "1,600" while an independent pair lighton + gemini agree on "1.6", neither side
    #     may win by tier order or lock the page.
    corrupted_table = _HTML_REAL_TABLE.replace("1.6", "1,600")
    corrupted_exp = _HTML_REAL_TABLE_EXPANDED.replace("1.6", "1,600")
    third_distinct_exp = _HTML_REAL_TABLE_EXPANDED.replace("1.6", "1.9")
    assert corrupted_table != _HTML_REAL_TABLE and third_distinct_exp != _HTML_REAL_TABLE_EXPANDED

    page_text = (
        "[page 1 failed: unverifiable table — see image]\n\n"
        "![Failed table page 1](figures/failed_table_p1.png)"
    )
    d_2v2 = _make_finished_doc(
        tmp_path / "out_contested_2v2",
        "fed-contested-2v2",
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"}
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_2v2 = tmp_path / "r_contested_2v2"
    _write_reading(
        r_2v2, "out_ocria", "fed-contested-2v2", 1, text=corrupted_table, model="llamaindex/OCRia-1"
    )
    _write_reading(
        r_2v2,
        "out_paddleocr",
        "fed-contested-2v2",
        1,
        text=corrupted_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_2v2,
        "out_lighton",
        "fed-contested-2v2",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lightonai/LightOnOCR-2-1B",
    )
    _write_reading(
        r_2v2, "out_gemini", "fed-contested-2v2", 1, text=_HTML_REAL_TABLE, model="gemini-4-neon"
    )
    before_contested = _snapshot_tree(d_2v2)
    res_2v2 = refinalize_document(d_2v2, r_2v2, apply=True)
    assert len(res_2v2) == 1 and res_2v2[0].outcome == "unresolved"
    assert _snapshot_tree(d_2v2) == before_contested
    assert (d_2v2 / "pages" / "00001.md").read_text(encoding="utf-8") == page_text
    assert "1,600" not in (d_2v2 / "fed-contested-2v2.md").read_text(encoding="utf-8")

    # Contested 2-vs-2 on an unverified page: existing (qwen) + lighton agree on 1.6 while
    # ocria + paddleocr agree on 1,600 -> MUST stay unresolved and leave existing page intact.
    d_ex_2v2 = _make_finished_doc(
        tmp_path / "out_ex_2v2",
        "fed-ex-2v2",
        page_text=_EXISTING_UNVERIFIED_MD,
        status="warning",
        failure_mode="none",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
        ],
        trust_reasons=["table_ladder_unverified"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine="qwen",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    r_ex_2v2 = tmp_path / "r_ex_2v2"
    _write_reading(
        r_ex_2v2, "out_ocria", "fed-ex-2v2", 1, text=corrupted_table, model="llamaindex/OCRia-1"
    )
    _write_reading(
        r_ex_2v2,
        "out_paddleocr",
        "fed-ex-2v2",
        1,
        text=corrupted_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_ex_2v2,
        "out_lighton",
        "fed-ex-2v2",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lightonai/LightOnOCR-2-1B",
    )
    assert refinalize_document(d_ex_2v2, r_ex_2v2, apply=True)[0].outcome == "unresolved"
    assert (d_ex_2v2 / "pages" / "00001.md").read_text(encoding="utf-8") == _EXISTING_UNVERIFIED_MD

    # Same-family dissenters (ocria + qwen3vl both Qwen) do NOT form an independent competing
    # pair against lighton + paddleocr -> ships WARNING with both dissenters recorded.
    d_same_fam = _make_finished_doc(
        tmp_path / "out_same_fam_dis",
        "fed-same-fam-dis",
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_same_fam = tmp_path / "r_same_fam_dis"
    _write_reading(
        r_same_fam,
        "out_lighton",
        "fed-same-fam-dis",
        1,
        text=corrupted_table,
        model="lightonai/LightOnOCR-2-1B",
    )
    _write_reading(
        r_same_fam,
        "out_paddleocr",
        "fed-same-fam-dis",
        1,
        text=corrupted_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_same_fam,
        "out_ocria",
        "fed-same-fam-dis",
        1,
        text=_HTML_REAL_TABLE,
        model="llamaindex/OCRia-1",
    )
    _write_reading(
        r_same_fam,
        "out_qwen3vl",
        "fed-same-fam-dis",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    res_sf = refinalize_document(d_same_fam, r_same_fam, apply=True)
    assert res_sf[0].outcome == "verified"
    assert res_sf[0].tier == "2b_lighton_paddleocr_agree"
    assert res_sf[0].after_status == "warning"
    assert res_sf[0].dissenting_count == 2

    # 2b. Non-contested split (2-vs-1-vs-1): ocria + paddleocr agree on "1,600", while lighton
    #     reads "1.9" and gemini reads "1.6" (reproducing 1995-05-23-greenbook-supplement p15
    #     where lighton and gemini also disagreed with each other).
    doc_name = "fed-dissent-withheld"
    d_out = tmp_path / "out_dissent"
    doc_dir = _make_finished_doc(
        d_out,
        doc_name,
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"}
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_dis = tmp_path / "r_dissent"
    _write_reading(
        r_dis, "out_ocria", doc_name, 1, text=corrupted_table, model="llamaindex/OCRia-1"
    )
    _write_reading(
        r_dis,
        "out_paddleocr",
        doc_name,
        1,
        text=corrupted_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_dis,
        "out_lighton",
        doc_name,
        1,
        text=third_distinct_exp,
        model="lightonai/LightOnOCR-2-1B",
    )
    _write_reading(r_dis, "out_gemini", doc_name, 1, text=_HTML_REAL_TABLE, model="gemini-4-neon")

    # CLI dry-run surfaces error -> warning and dissenting reader count.
    rc = main([str(d_out), "--readings-dir", str(r_dis)])
    assert rc == 0
    cli_out = capsys.readouterr().out
    assert "status error -> warning: 1" in cli_out
    assert "with dissenting reader(s) (marked warning): 1" in cli_out

    res = refinalize_document(doc_dir, r_dis, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "verified"
    assert res[0].tier == "2a_ocria_paddleocr_agree"
    assert res[0].after_status == "warning"
    assert res[0].dissenting_count == 2

    frag_md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    doc_md = (doc_dir / f"{doc_name}.md").read_text(encoding="utf-8")
    for text in (frag_md, doc_md):
        assert "second_reader_numbers=FAIL" in text
        assert "gemini (gemini-4-neon" in text
        assert "lighton (lightonai/LightOnOCR-2-1B" in text
        assert "| PCE inflation | 1,600 | -0.1 |" in text
        # Failed-table image preserved so a human can visually check the disputed numbers.
        assert "figures/failed_table_p1.png" in text

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "warning"
    assert sc["failure_mode"] == "numbers_disagree_with_second_reader"
    assert sc["audit_passed"] is False
    assert sc["table_ladder_disposition"] == "table_unverified"
    assert sc["disposition"]["primary_reason"] == "two_reader_table_verified_with_dissent"
    assert any(
        c.get("check") == "second_reader_numbers" and c.get("result") == "FAIL"
        for c in sc["verdict"]["clauses"]
    )
    ev = next(e for e in sc["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND)
    dissents = ev["data"]["dissenting_readers"]
    assert [d["reader"] for d in dissents] == ["gemini", "lighton"]
    assert all(d["outcome"] == "disagree" and d["diff_count"] > 0 for d in dissents)

    trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust["untrusted_pages"] == [1]
    assert trust["resolved_by_escalation"] == []

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] != "completed"
    assert meta["error"] and "untrusted tables" in meta["error"]
    assert meta["tables"] == {
        "shipped_text": 1,
        "verified_text": 0,
        "unverified_text": 0,
        "withheld": 0,
    }

    log = json.loads((doc_dir / LOG_NAME).read_text(encoding="utf-8"))
    assert [d["reader"] for d in log["pages"]["1"]["dissenting_readers"]] == ["gemini", "lighton"]
    assert log["pages"]["1"]["after"]["status"] == "warning"

    # Idempotent: second apply does nothing.
    warning = _snapshot_tree(doc_dir)
    assert refinalize_document(doc_dir, r_dis, apply=True) == []
    assert _snapshot_tree(doc_dir) == warning

    # 3. Contrast: an INVALID/truncated 3rd reader (finish_reason="length") does NOT emit
    #    a spurious dissent; clean 2-reader consensus still promotes to SUCCESS.
    d_trunc = _make_finished_doc(
        tmp_path / "out_trunc_3rd",
        "fed-trunc-3rd",
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_trunc = tmp_path / "r_trunc_3rd"
    _write_reading(
        r_trunc, "out_ocria", "fed-trunc-3rd", 1, text=_HTML_REAL_TABLE, model="llamaindex/OCRia-1"
    )
    _write_reading(
        r_trunc,
        "out_paddleocr",
        "fed-trunc-3rd",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_trunc,
        "out_lighton",
        "fed-trunc-3rd",
        1,
        text=corrupted_exp,
        model="lightonai/LightOnOCR-2-1B",
        finish_reason="length",
    )
    res_trunc = refinalize_document(d_trunc, r_trunc, apply=True)
    assert res_trunc[0].after_status == "success"
    assert res_trunc[0].dissenting_count == 0
    sc_trunc = json.loads((d_trunc / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_trunc["audit_passed"] is True
    ev_trunc = next(
        e for e in sc_trunc["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert "dissenting_readers" not in ev_trunc["data"]

    # 4. Unverified existing vision page: when existing (qwen) disagrees with replacement pair
    #    lighton + paddleocr, existing is recorded as dissenting (never silently overwritten as
    #    SUCCESS); and on _try_existing (2d), a dissenting lighton reader also marks WARNING.
    d_ex_dis = _make_finished_doc(
        tmp_path / "out_ex_dis",
        "fed-ex-dis",
        page_text=_EXISTING_UNVERIFIED_MD,
        status="warning",
        failure_mode="none",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
        ],
        trust_reasons=["table_ladder_unverified"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine="qwen",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    r_ex_dis = tmp_path / "r_ex_dis"
    _write_reading(
        r_ex_dis,
        "out_lighton",
        "fed-ex-dis",
        1,
        text=corrupted_table,
        model="lightonai/LightOnOCR-2-1B",
    )
    _write_reading(
        r_ex_dis,
        "out_paddleocr",
        "fed-ex-dis",
        1,
        text=corrupted_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    res_ex_dis = refinalize_document(d_ex_dis, r_ex_dis, apply=True)
    assert res_ex_dis[0].tier == "2b_lighton_paddleocr_agree"
    assert res_ex_dis[0].after_status == "warning"
    sc_ex_dis = json.loads((d_ex_dis / "pages" / "00001.json").read_text(encoding="utf-8"))
    ev_ex_dis = next(
        e for e in sc_ex_dis["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert ev_ex_dis["data"]["dissenting_readers"][0]["reader"] == "existing"
    assert ev_ex_dis["data"]["dissenting_readers"][0]["model"] == "qwen3-vl:30b-a3b-instruct"

    d_2d_dis = _make_finished_doc(
        tmp_path / "out_2d_dis",
        "fed-2d-dis",
        page_text=_EXISTING_UNVERIFIED_MD,
        status="warning",
        failure_mode="none",
        clauses=[],
        audit_events=[
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
        ],
        trust_reasons=["table_ladder_unverified"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine="qwen",
        provider_model="qwen3-vl:30b-a3b-instruct",
    )
    r_2d_dis = tmp_path / "r_2d_dis"
    _write_reading(
        r_2d_dis,
        "out_paddleocr",
        "fed-2d-dis",
        1,
        text=_HTML_REAL_TABLE,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_2d_dis,
        "out_lighton",
        "fed-2d-dis",
        1,
        text=corrupted_exp,
        model="lightonai/LightOnOCR-2-1B",
    )
    res_2d_dis = refinalize_document(d_2d_dis, r_2d_dis, apply=True)
    assert res_2d_dis[0].tier == "2d_existing_paddleocr_agree"
    assert res_2d_dis[0].after_status == "warning"
    sc_2d_dis = json.loads((d_2d_dis / "pages" / "00001.json").read_text(encoding="utf-8"))
    ev_2d_dis = next(
        e for e in sc_2d_dis["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert ev_2d_dis["data"]["dissenting_readers"][0]["reader"] == "lighton"

    # 5. Pre-existing non-table failure mode + dissenting reader: preserves the existing
    #    non-table failure mode and clause while ALSO adding second_reader_numbers=FAIL.
    d_combo = _make_finished_doc(
        tmp_path / "out_combo_dis",
        "fed-combo-dis",
        page_text=page_text,
        status="warning",
        failure_mode="low_word_count",
        clauses=[
            {
                "check": "page_judge",
                "result": "FAIL",
                "scope": "page",
                "reason": "judge rejected prose",
            }
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_combo = tmp_path / "r_combo_dis"
    _write_reading(
        r_combo, "out_ocria", "fed-combo-dis", 1, text=corrupted_table, model="llamaindex/OCRia-1"
    )
    _write_reading(
        r_combo,
        "out_paddleocr",
        "fed-combo-dis",
        1,
        text=corrupted_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_combo,
        "out_lighton",
        "fed-combo-dis",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lightonai/LightOnOCR-2-1B",
    )
    res_combo = refinalize_document(d_combo, r_combo, apply=True)
    assert res_combo[0].after_status == "warning"
    sc_combo = json.loads((d_combo / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_combo["failure_mode"] == "low_word_count"
    checks_combo = {c.get("check") for c in sc_combo["verdict"]["clauses"]}
    assert {"page_judge", "second_reader_numbers"}.issubset(checks_combo)
    frag_combo = (d_combo / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "page_judge=FAIL" in frag_combo and "second_reader_numbers=FAIL" in frag_combo

    # 6. Pre-existing weaker second_reader_numbers=UNKNOWN clause is upgraded to FAIL (and
    #    second_reader_unusable -> numbers_disagree_with_second_reader) on active dissent.
    d_upg = _make_finished_doc(
        tmp_path / "out_upg_dis",
        "fed-upg-dis",
        page_text=page_text,
        status="warning",
        failure_mode="second_reader_unusable",
        clauses=[
            {
                "check": "second_reader_numbers",
                "result": "UNKNOWN",
                "scope": "page",
                "reason": "earlier second reading was unusable",
            }
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_upg = tmp_path / "r_upg_dis"
    _write_reading(
        r_upg, "out_ocria", "fed-upg-dis", 1, text=corrupted_table, model="llamaindex/OCRia-1"
    )
    _write_reading(
        r_upg,
        "out_paddleocr",
        "fed-upg-dis",
        1,
        text=corrupted_exp,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_upg,
        "out_lighton",
        "fed-upg-dis",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lightonai/LightOnOCR-2-1B",
    )
    res_upg = refinalize_document(d_upg, r_upg, apply=True)
    assert res_upg[0].after_status == "warning"
    sc_upg = json.loads((d_upg / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_upg["failure_mode"] == "numbers_disagree_with_second_reader"
    sr_clauses = [
        c for c in sc_upg["verdict"]["clauses"] if c.get("check") == "second_reader_numbers"
    ]
    assert len(sr_clauses) == 1 and sr_clauses[0]["result"] == "FAIL"
    frag_upg = (d_upg / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "second_reader_numbers=FAIL" in frag_upg
    assert "second_reader_numbers=UNKNOWN" not in frag_upg

    # 7. Clean table-shortfall reader (dropped the table while finishing cleanly with stop)
    #    counts as an UNKNOWN dissent -> demotes SUCCESS to WARNING with
    #    second_reader_numbers=UNKNOWN, failure_mode="second_reader_unusable", and keeps
    #    tables_trust.json untrusted.
    d_drop_tbl = _make_finished_doc(
        tmp_path / "out_shortfall_dis",
        "fed-shortfall-dis",
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    r_drop_tbl = tmp_path / "r_shortfall_dis"
    _write_reading(
        r_drop_tbl,
        "out_ocria",
        "fed-shortfall-dis",
        1,
        text=_HTML_REAL_TABLE,
        model="llamaindex/OCRia-1",
    )
    _write_reading(
        r_drop_tbl,
        "out_paddleocr",
        "fed-shortfall-dis",
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    _write_reading(
        r_drop_tbl,
        "out_lighton",
        "fed-shortfall-dis",
        1,
        text="# Inflation Summary\n\nNarrative commentary without any table.",
        model="lightonai/LightOnOCR-2-1B",
    )
    res_sf_tbl = refinalize_document(d_drop_tbl, r_drop_tbl, apply=True)
    assert res_sf_tbl[0].outcome == "verified"
    assert res_sf_tbl[0].after_status == "warning"
    assert res_sf_tbl[0].dissenting_count == 1
    sc_sf_tbl = json.loads((d_drop_tbl / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_sf_tbl["status"] == "warning"
    assert sc_sf_tbl["audit_passed"] is False
    assert sc_sf_tbl["failure_mode"] == "second_reader_unusable"
    assert any(
        c.get("check") == "second_reader_numbers" and c.get("result") == "UNKNOWN"
        for c in sc_sf_tbl["verdict"]["clauses"]
    )
    ev_sf_tbl = next(
        e for e in sc_sf_tbl["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert ev_sf_tbl["data"]["dissenting_readers"] == [
        {
            "reader": "lighton",
            "model": "lightonai/LightOnOCR-2-1B",
            "outcome": "unknown",
            "diff_count": 0,
            "reason": "dropped table(s): found 0 < 1",
        }
    ]
    trust_sf_tbl = json.loads((d_drop_tbl / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust_sf_tbl["untrusted_pages"] == [1]
    assert "second_reader_numbers=UNKNOWN" in (d_drop_tbl / "pages" / "00001.md").read_text(
        encoding="utf-8"
    )


def test_finish_reason_allowlist_fails_closed_on_non_stop_values(tmp_path: Path) -> None:
    """``_valid_reading`` rejects any non-empty ``finish_reason`` other than ``"stop"``
    (case-insensitive), while accepting ``"stop"``, ``"STOP"``, ``""``, and missing/``None``."""
    doc_name = "fed-fr-guard"
    doc_dir = _make_finished_doc(
        tmp_path / "out_fr",
        doc_name,
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    for bad_fr in (
        "length",
        "error",
        "timeout",
        "content_filter",
        "partial_crop_error",
        "MAX_TOKENS",
    ):
        r = tmp_path / f"r_bad_{bad_fr}"
        _write_reading(
            r, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="llamaindex/OCRia-1"
        )
        _write_reading(
            r,
            "out_paddleocr",
            doc_name,
            1,
            text=_HTML_REAL_TABLE_EXPANDED,
            model="PaddlePaddle/PaddleOCR-VL-1.8",
            finish_reason=bad_fr,
        )
        assert refinalize_document(doc_dir, r, apply=False)[0].outcome == "unresolved", bad_fr

    for good_fr in ("stop", "STOP", "", None):
        r = tmp_path / f"r_good_{good_fr or 'none'}"
        _write_reading(
            r, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="llamaindex/OCRia-1"
        )
        _write_reading(
            r,
            "out_paddleocr",
            doc_name,
            1,
            text=_HTML_REAL_TABLE_EXPANDED,
            model="PaddlePaddle/PaddleOCR-VL-1.8",
            finish_reason="stop",
        )
        # Patch finish_reason directly for None/empty/uppercase test cases.
        p = r / "out_paddleocr" / f"{doc_name}__p00001.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        if good_fr is None:
            rec.pop("finish_reason", None)
        else:
            rec["finish_reason"] = good_fr
        p.write_text(json.dumps(rec), encoding="utf-8")
        assert refinalize_document(doc_dir, r, apply=False)[0].outcome == "verified", repr(good_fr)


def test_gh1434_units_colonless_notes_and_bare_dates_do_not_clear_as_furniture(
    tmp_path: Path,
) -> None:
    """GH-1434: recurring units/stub lines, colonless notes, and bare date lines without
    recurrence MUST stay unresolved under ``refinalize_document(..., apply=True)``."""
    from socr.core.manifest import BORN_DIGITAL_KEEP_SENTENCES_FLAG

    body_prose = "Real spending expanded moderately in the first half."

    def _run_case(
        label: str,
        *,
        edge_line: str,
        tagged_furniture: str,
        other_pages: tuple[str, ...] = (),
    ) -> list:
        doc_name = f"fed-1434-{label}"
        doc_dir = _make_finished_doc(
            tmp_path / f"out_{label}",
            doc_name,
            page_text=(
                f"{BORN_DIGITAL_KEEP_SENTENCES_FLAG.format(page_num=1)}\n\n"
                "[page 1 failed: unverifiable table — see image]\n\n"
                f"{edge_line}\n\n"
                f"{body_prose}"
            ),
            status="error",
            failure_mode="table_withheld",
            clauses=[
                {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}
            ],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_withheld"],
        )
        for idx, other_edge in enumerate(other_pages, start=2):
            _add_clean_page(doc_dir, idx, f"{other_edge}\n\nOther page {idx} prose.")
        before = _snapshot_tree(doc_dir)
        r_dir = tmp_path / f"r_{label}"
        _write_reading(
            r_dir,
            "out_ocria",
            doc_name,
            1,
            text=f"{tagged_furniture}\n\n{_HTML_REAL_TABLE}\n\n{body_prose}",
            model="ocria-1",
        )
        _write_reading(
            r_dir,
            "out_lighton",
            doc_name,
            1,
            text=f"{_HTML_REAL_TABLE_EXPANDED}\n\n{body_prose}",
            model="lighton-2",
        )
        res = refinalize_document(doc_dir, r_dir, apply=True)
        assert len(res) == 1
        if res[0].outcome == "unresolved":
            assert res[0].after_status != "success"
            assert _snapshot_tree(doc_dir) == before
        return res

    # 1. Recurring units/stub lines (>= 3 pages total) tagged <page_header> -> unresolved.
    for idx, unit_line in enumerate(
        (
            "Billions of dollars",
            "Percent",
            "Percent change, annual rate",
            "SAAR",
            "Basis points",
            "Percentage points",
            "Index",
            "Ratio",
            "Share",
            "Millions of dollars",
            "Thousands",
        )
    ):
        res = _run_case(
            f"unit-{idx}",
            edge_line=unit_line,
            tagged_furniture=f"<page_header>{unit_line}</page_header>",
            other_pages=(unit_line, unit_line),
        )
        assert res[0].outcome == "unresolved", unit_line

    # 2. Colonless notes recurring on >= 3 pages and tagged -> unresolved.
    for idx, note_line in enumerate(
        (
            "Note shaded areas are recessions",
            "Notes shaded areas are recessions",
            "Footnote excludes motor vehicles",
        )
    ):
        res = _run_case(
            f"note-{idx}",
            edge_line=note_line,
            tagged_furniture=f"<page_footer>{note_line}</page_footer>",
            other_pages=(note_line, note_line),
        )
        assert res[0].outcome == "unresolved", note_line

    # 3. Bare date line with no recurrence -> unresolved in <page_footer> or <page_header>.
    for tag in ("page_footer", "page_header"):
        res_none = _run_case(
            f"date-no-rec-{tag}",
            edge_line="June 10, 2015",
            tagged_furniture=f"<{tag}>June 10, 2015</{tag}>",
        )
        assert res_none[0].outcome == "unresolved", tag

    res_one = _run_case(
        "date-one-other",
        edge_line="June 10, 2015",
        tagged_furniture="<page_footer>June 10, 2015</page_footer>",
        other_pages=("June 10, 2015",),
    )
    assert res_one[0].outcome == "unresolved"

    # 3b. Astra P0: a non-date slot embedded between date components must NOT
    # coalesce into a date match across the gap (leaves "2015" unresolved).
    res_split_date = _run_case(
        "date-split-by-page-num",
        edge_line="June 10, Page 2 2015",
        tagged_furniture="<page_footer>June 10, Page 2 2015</page_footer>",
    )
    assert res_split_date[0].outcome == "unresolved"

    # Positive control: a bare date recurring as an edge line on >= 2 other pages clears.
    res_rec = _run_case(
        "date-recurring",
        edge_line="June 10, 2015",
        tagged_furniture="<page_footer>June 10, 2015</page_footer>",
        other_pages=("June 10, 2015", "June 10, 2015"),
    )
    assert res_rec[0].outcome == "verified"
    assert res_rec[0].after_status == "success"


def test_gh1500_refinalize_qwen3vl_winner_with_swapped_headers_never_ships_success(
    tmp_path: Path,
) -> None:
    """GH-1500 (gitty real-caller pin): when ``refinalize_document(..., apply=True)``
    matches ``qwen3vl`` + ``paddleocr`` on numeric values (tier ``2c_qwen3vl_paddleocr_agree``,
    ``winner_source="qwen3vl"``) while ``qwen3vl`` swaps ``Assets June`` / ``July^e``
    headers, the page preserves the extracted table text as ``warning`` (never ``success``),
    emits ``qwen3vl_table_header_unverified`` in both sidecar and ``audit_log.json``,
    and keeps ``tables_trust.json`` unresolved (``untrusted_pages == [1]``) and
    ``metadata.json`` ``status == "partial"``. Fails on ``main``."""
    from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
    from socr.core.result import FailureMode

    p64_swapped = (
        "Net Flows into Long-Term Mutual Funds\n"
        "(Billions of dollars, monthly rates)\n\n"
        "| Fund Type | 2000 | 2001 | May | Assets June | July^e |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -28.9 | 4,434 |\n"
        "| Equity | 25.8 | 2.7 | 4.8 | -54.0 | 3,089 |\n"
        "| Hybrid | -2.6 | 0.8 | 1.3 | -4.8 | 341 |\n"
        "| Bond | -4.1 | 7.1 | 11.7 | 29.9 | 1,004 |\n"
    )
    p64_correct = p64_swapped.replace(
        "| Fund Type | 2000 | 2001 | May | Assets June | July^e |",
        "| Fund Type | 2000 | 2001 | May | July^e | Assets June |",
    )
    assert p64_correct != p64_swapped, "the header swap did not happen (stale source text)"
    doc_dir = _make_finished_doc(
        tmp_path / "out_gh1500_refinalize",
        "fed-meetings-2002-08-13-greenbook-part2",
        page_text=(
            "[page 1 failed: unverifiable table — see image]\n\n"
            "![Failed table page 1](figures/failed_table_p1.png)"
        ),
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"}
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    readings_dir = tmp_path / "readings_gh1500"
    _write_reading(
        readings_dir,
        "out_qwen3vl",
        "fed-meetings-2002-08-13-greenbook-part2",
        1,
        text=p64_swapped,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    _write_reading(
        readings_dir,
        "out_paddleocr",
        "fed-meetings-2002-08-13-greenbook-part2",
        1,
        text=p64_correct,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )

    res = refinalize_document(doc_dir, readings_dir, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "verified"
    assert res[0].tier == "2c_qwen3vl_paddleocr_agree"
    assert res[0].after_status == "warning"

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "warning"
    assert sc["audit_passed"] is False
    assert sc["failure_mode"] == FailureMode.TABLE_UNVERIFIED.value
    assert "Total Long-Term Funds" in sc["winning_output"]["text"]
    assert any(e.get("kind") == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for e in sc["audit_events"])

    alog = json.loads((doc_dir / "audit_log.json").read_text(encoding="utf-8"))
    assert any(
        e.get("kind") == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for e in alog.get("events", [])
    )

    trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust["untrusted_pages"] == [1]
    assert QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in trust["pages"]["1"]["reasons"]

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"


def test_gh1501_refinalize_lighton_shifted_spanning_year_header_never_ships_success(
    tmp_path: Path,
) -> None:
    """GH-1501: when LightOn shifts spanning year super-headers (``2006`` over
    ``[Q4, Q1, Q2]``, rolling backward Q4 -> Q1, or ``2007`` over trailing blank
    columns) and emits ``<div style="...">`` sidebar wrappers, ``refinalize_document``:
      * keeps the page at ``warning`` (NEVER clean ``success``) with ``audit_passed is False``,
      * leaves ``tables_trust.json`` unresolved (``untrusted_pages == [1]``) and
        ``metadata.json`` at ``partial``,
      * preserves extracted table text while stripping ``<div>``/``<!-- Sidebar -->`` tags,
      * still fires even when a 3rd reader agrees on the values, and
      * leaves ``--native-only`` documents untouched.
    """
    from socr.refinalize.table_readers import _table_header_alignment_reason

    doc_name = "fed-meetings-2007-09-18-greenbook-part2"
    shifted_table_md = (
        "| Indicator | 2006 |  |  | 2007 |  |  | 2007 |  |  |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
        "|  | Q4 | Q1 | Q2 | May | June | July | Aug. |  |  |\n"
        "| Housing starts | 3.4 | -4.6 | 1.2 | -10.6 | 17.3 | -30.1 | n.a. |  |  |\n"
    )
    lighton_raw = (
        "<!-- Sidebar -->\n"
        '<div style="position: absolute; left: 24px; top: 40px;">'
        "Domestic Econ Devel & Outlook</div>\n\n"
        f"{shifted_table_md}"
    )
    aligned_table_md = (
        "| Indicator | 2006 | 2007 |  | 2007 |  |  |  |\n"
        "|---|---|---|---|---|---|---|---|\n"
        "|  | Q4 | Q1 | Q2 | May | June | July | Aug. |\n"
        "| Housing starts | 3.4 | -4.6 | 1.2 | -10.6 | 17.3 | -30.1 | n.a. |\n"
    )
    paddleocr_raw = f"Domestic Econ Devel & Outlook\n\n{aligned_table_md}"

    withheld_text = (
        "[page 1 failed: unverifiable table — see image]\n\n"
        "![Failed table page 1](figures/failed_table_p1.png)"
    )
    doc_dir = _make_finished_doc(
        tmp_path / "out_gh1501",
        doc_name,
        page_text=withheld_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"}
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    readings_dir = tmp_path / "readings_gh1501"
    _write_reading(
        readings_dir,
        "out_lighton",
        doc_name,
        1,
        text=lighton_raw,
        model="lightonai/LightOnOCR-2-1B",
    )
    _write_reading(
        readings_dir,
        "out_paddleocr",
        doc_name,
        1,
        text=paddleocr_raw,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    # 3rd agreeing reader (gemini) must NOT vote away the deterministic structure guard.
    _write_reading(
        readings_dir,
        "out_gemini",
        doc_name,
        1,
        text=lighton_raw,
        model="gemini-4-neon",
    )

    res = refinalize_document(doc_dir, readings_dir, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "verified"
    assert res[0].tier == "2b_lighton_paddleocr_agree"
    assert res[0].after_status == "warning"
    assert res[0].dissenting_count == 2

    frag_md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    doc_md = (doc_dir / f"{doc_name}.md").read_text(encoding="utf-8")
    for text in (frag_md, doc_md):
        assert "Housing starts" in text
        assert "-10.6" in text
        assert "Domestic Econ Devel & Outlook" in text
        assert "<div" not in text
        assert "</div>" not in text
        assert "<!-- Sidebar -->" not in text

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "warning"
    assert sc["audit_passed"] is False
    ev = next(e for e in sc["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND)
    assert ev["data"]["dissenting_readers"] == [
        {
            "reader": "header_alignment_guard",
            "model": "deterministic",
            "outcome": "unknown",
            "diff_count": 0,
            "reason": "spanning year '2006' rolls backward across sub-headers 'Q4' -> 'Q1'",
        },
        {
            "reader": "header_attribution_guard",
            "model": "deterministic",
            "outcome": "unknown",
            "diff_count": 0,
            "reason": "table 1: column count differs (A: 10, B: 8)",
        },
    ]

    trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust["untrusted_pages"] == [1]

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial"

    # Unit checks for Check A and Check B independently (HTML <table>, months, half-years).
    rollover_only = (
        "| Indicator | 2006 |  |  |\n"
        "|---|---|---|---|\n"
        "|  | Q4 | Q1^e | Q2 |\n"
        "| Housing starts | 3.4 | -4.6 | 1.2 |\n"
    )
    assert "rolls backward" in (_table_header_alignment_reason(rollover_only) or "")

    month_rollover_html = (
        "<table>"
        "<tr><th>Indicator</th><th colspan='2'>2006</th></tr>"
        "<tr><th></th><th>Dec.</th><th>Jan.</th></tr>"
        "<tr><td>Housing starts</td><td>3.4</td><td>-4.6</td></tr>"
        "</table>"
    )
    assert "rolls backward" in (_table_header_alignment_reason(month_rollover_html) or "")

    half_rollover = (
        "| Indicator | 2006 |  |\n|---|---|---|\n|  | H2 | H1 |\n| Housing starts | 3.4 | -4.6 |\n"
    )
    assert "rolls backward" in (_table_header_alignment_reason(half_rollover) or "")

    trailing_blank_only = (
        "| Indicator | 2007 |  |  |\n"
        "|---|---|---|---|\n"
        "|  | Aug. |  |  |\n"
        "| Housing starts | n.a. |  |  |\n"
    )
    assert "trailing blank" in (_table_header_alignment_reason(trailing_blank_only) or "")

    # --native-only documents must remain completely untouched.
    native_doc = _make_finished_doc(
        tmp_path / "out_gh1501_native",
        doc_name,
        page_text=withheld_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "native_only_table_distrusted", "data": {}}],
        trust_reasons=["native_only_table_distrusted"],
        extra_meta={"native_only": True},
    )
    snap_before = _snapshot_tree(native_doc)
    skipped: Counter = Counter()
    assert refinalize_document(native_doc, readings_dir, apply=True, skipped=skipped) == []
    assert skipped["document was run with --native-only"] == 1
    assert _snapshot_tree(native_doc) == snap_before


def test_gh1501_positive_control_aligned_spanning_headers_and_div_sidebar_strip(
    tmp_path: Path,
) -> None:
    """GH-1501 positive control: properly aligned spanning year headers with no trailing
    blank columns promote cleanly to ``success`` and clear ``tables_trust.json``, while
    ``_clean_reading_for_ship`` and ``refinalize_document`` strip ``<div style="...">`` /
    ``</div>`` / ``<!-- Sidebar -->`` and preserve sidebar text verbatim."""
    from socr.refinalize.table_preservation import _clean_reading_for_ship

    raw_sidebar = (
        "<!-- Sidebar -->\n"
        '<div style="position: absolute; left: 18px; top: 120px;">'
        "Domestic Econ Devel & Outlook</div>\n\n"
        "<div>1.2</div><div>3.4</div>\n"
        "1<div>2</div>3\n"
        "<div>12</div>34\n"
        "<div><div>1</div>2</div>\n"
        "12<!-- Sidebar -->34"
    )
    cleaned_sidebar = _clean_reading_for_ship(raw_sidebar)
    assert cleaned_sidebar == ("Domestic Econ Devel & Outlook\n\n1.2 3.4\n1 2 3\n12 34\n1 2\n12 34")

    doc_name = "fed-meetings-2007-09-18-greenbook-p89-aligned"
    aligned_table_md = (
        "| Indicator | 2006 | 2007 |  | 2007 |  |  |  |\n"
        "|---|---|---|---|---|---|---|---|\n"
        "|  | Q4 | Q1 | Q2 | May | June | July | Aug. |\n"
        "| Housing starts | 3.4 | -4.6 | 1.2 | -10.6 | 17.3 | -30.1 | n.a. |\n"
    )
    lighton_raw = (
        "<!-- Sidebar -->\n"
        '<div style="position: absolute; left: 18px; top: 120px;">'
        "Domestic Econ Devel & Outlook</div>\n\n"
        f"{aligned_table_md}"
    )
    paddleocr_raw = f"Domestic Econ Devel & Outlook\n\n{aligned_table_md}"

    doc_dir = _make_finished_doc(
        tmp_path / "out_gh1501_ok",
        doc_name,
        page_text=(
            "[page 1 failed: unverifiable table — see image]\n\n"
            "![Failed table page 1](figures/failed_table_p1.png)"
        ),
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"}
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    readings_dir = tmp_path / "readings_gh1501_ok"
    _write_reading(
        readings_dir,
        "out_lighton",
        doc_name,
        1,
        text=lighton_raw,
        model="lightonai/LightOnOCR-2-1B",
    )
    _write_reading(
        readings_dir,
        "out_paddleocr",
        doc_name,
        1,
        text=paddleocr_raw,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )

    res = refinalize_document(doc_dir, readings_dir, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "verified"
    assert res[0].tier == "2b_lighton_paddleocr_agree"
    assert res[0].after_status == "success"
    assert res[0].dissenting_count == 0

    frag_md = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    assert "Domestic Econ Devel & Outlook" in frag_md
    assert "<div" not in frag_md
    assert "</div>" not in frag_md
    assert "<!-- Sidebar -->" not in frag_md
    assert "Housing starts" in frag_md

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "success"
    assert sc["audit_passed"] is True

    trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
    assert trust["untrusted_pages"] == []
    assert trust["resolved_by_escalation"] == [1]

    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "completed"

    # Positive control: ordinary data row containing a 4-digit year followed by an empty
    # notes column MUST NOT false-fire the spanning-year header guard.
    notes_table_md = (
        "| Category | Value | Notes |\n|---|---|---|\n| A | 2006 |  |\n| B | 2007 |  |\n"
    )
    notes_doc = _make_finished_doc(
        tmp_path / "out_gh1501_notes_ok",
        "fed-gh1501-notes-ok",
        page_text=(
            "[page 1 failed: unverifiable table — see image]\n\n"
            "![Failed table page 1](figures/failed_table_p1.png)"
        ),
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "withheld"}
        ],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    notes_readings = tmp_path / "readings_gh1501_notes_ok"
    _write_reading(
        notes_readings,
        "out_lighton",
        "fed-gh1501-notes-ok",
        1,
        text=notes_table_md,
        model="lightonai/LightOnOCR-2-1B",
    )
    _write_reading(
        notes_readings,
        "out_paddleocr",
        "fed-gh1501-notes-ok",
        1,
        text=notes_table_md,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )
    notes_res = refinalize_document(notes_doc, notes_readings, apply=True)
    assert len(notes_res) == 1
    assert notes_res[0].after_status == "success"
    assert notes_res[0].dissenting_count == 0


def test_gh1501_two_reader_only_title_row_and_trailing_blank_shipping_boundaries(
    tmp_path: Path,
) -> None:
    """GH-1501 boundary coverage:
    1. Two-reader-only path (LightOn + Paddle, no 3rd reader) still runs the guard.
    2. A title row above the spanning year row (rows 1 & 2) does not bypass the guard.
    3. A trailing-blank-only spanning year (monotonic periods, no rollover) still demotes
       at the ``refinalize_document`` shipping boundary.
    """
    withheld_text = (
        "[page 1 failed: unverifiable table — see image]\n\n"
        "![Failed table page 1](figures/failed_table_p1.png)"
    )

    cases = [
        (
            "two_reader_only",
            (
                "| Indicator | 2006 |  | 2007 |\n"
                "|---|---|---|---|\n"
                "|  | Q4 | Q1 | Q2 |\n"
                "| Housing starts | 3.4 | -4.6 | 1.2 |\n"
            ),
            (
                "| Indicator | 2006 | 2007 |  |\n"
                "|---|---|---|---|\n"
                "|  | Q4 | Q1 | Q2 |\n"
                "| Housing starts | 3.4 | -4.6 | 1.2 |\n"
            ),
            "rolls backward",
        ),
        (
            "title_row_above_years",
            (
                "| Percent change from preceding period |  |  |  |\n"
                "|---|---|---|---|\n"
                "| Indicator | 2006 |  | 2007 |\n"
                "|  | Q4 | Q1 | Q2 |\n"
                "| Housing starts | 3.4 | -4.6 | 1.2 |\n"
            ),
            (
                "| Percent change from preceding period |  |  |  |\n"
                "|---|---|---|---|\n"
                "| Indicator | 2006 | 2007 |  |\n"
                "|  | Q4 | Q1 | Q2 |\n"
                "| Housing starts | 3.4 | -4.6 | 1.2 |\n"
            ),
            "rolls backward",
        ),
        (
            "trailing_blank_only",
            (
                "| Indicator | 2007 |  |  |\n"
                "|---|---|---|---|\n"
                "|  | Q1 | Q2 |  |\n"
                "| Housing starts | 3.4 | -4.6 |  |\n"
            ),
            (
                "| Indicator | 2007 |  |\n"
                "|---|---|---|\n"
                "|  | Q1 | Q2 |\n"
                "| Housing starts | 3.4 | -4.6 |\n"
            ),
            "trailing blank",
        ),
    ]

    for slug, lighton_md, paddle_md, expected_substr in cases:
        doc_name = f"fed-gh1501-{slug}"
        doc_dir = _make_finished_doc(
            tmp_path / f"out_{slug}",
            doc_name,
            page_text=withheld_text,
            status="error",
            failure_mode="table_withheld",
            clauses=[
                {
                    "check": "table_structure",
                    "result": "FAIL",
                    "scope": "table",
                    "reason": "withheld",
                }
            ],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_withheld"],
        )
        readings_dir = tmp_path / f"readings_{slug}"
        _write_reading(
            readings_dir,
            "out_lighton",
            doc_name,
            1,
            text=lighton_md,
            model="lightonai/LightOnOCR-2-1B",
        )
        _write_reading(
            readings_dir,
            "out_paddleocr",
            doc_name,
            1,
            text=paddle_md,
            model="PaddlePaddle/PaddleOCR-VL-1.8",
        )

        res = refinalize_document(doc_dir, readings_dir, apply=True)
        assert len(res) == 1, slug
        assert res[0].outcome == "verified", slug
        assert res[0].after_status == "warning", slug
        assert res[0].dissenting_count == 2, slug

        sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
        assert sc["status"] == "warning", slug
        assert sc["audit_passed"] is False, slug
        ev = next(e for e in sc["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND)
        readers = {d["reader"]: d["reason"] for d in ev["data"]["dissenting_readers"]}
        assert expected_substr in readers["header_alignment_guard"], slug
        assert "header_attribution_guard" in readers, slug

        trust = json.loads((doc_dir / "tables_trust.json").read_text(encoding="utf-8"))
        assert trust["untrusted_pages"] == [1], slug
        meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
        assert meta["status"] == "partial", slug


def test_header_attribution_guard_shipping_boundaries_and_controls(tmp_path: Path) -> None:
    """Real shipping-boundary tests via ``refinalize_document(..., apply=True)`` for
    ``header_attribution_guard`` wired into ``socr.refinalize.table_readers``:

    1. GH-1500 fixture (swapped ``Assets June`` / ``July^e`` via ``colspan="2"`` +
       ``rowspan="2"``) blocks clean ``SUCCESS`` even when ``winner_source`` is NOT
       ``qwen3vl`` (``lighton`` + ``paddleocr``), preserving extracted table text as
       ``warning`` / ``audit_passed=False`` / unresolved ``tables_trust.json`` / ``partial``.
    2. GH-1501 fixture (shifted spanning year ``2006`` over ``Q4, Q1, Q2``) blocks clean
       ``SUCCESS`` via ``header_attribution_guard`` on ``1_strict_ab`` (``ocria`` +
       ``lighton``), preserving extracted table text.
    3. Positive control (aligned spanned vs repeated-year headers) ships clean ``SUCCESS``
       with ``dissenting_count == 0`` and ``metadata.status == "completed"``.
    4. Flattened Gemini 1-tier Markdown vs multi-tier HTML returns ``UNVERIFIABLE`` and
       stays clean ``SUCCESS`` (``UNVERIFIABLE`` is not marked/blocked).
    """
    from socr.tables.header_attribution import AttributionOutcome, compare_header_structure

    fix_dir = Path(__file__).parent / "fixtures" / "column_attribution"
    withheld_text = (
        "[page 1 failed: unverifiable table — see image]\n\n"
        "![Failed table page 1](figures/failed_table_p1.png)"
    )

    def _withheld_doc(subdir: str, doc_name: str, checksum: str) -> Path:
        return _make_finished_doc(
            tmp_path / subdir,
            doc_name,
            page_text=withheld_text,
            status="error",
            failure_mode="table_withheld",
            clauses=[
                {"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}
            ],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_withheld"],
            checksum=checksum,
        )

    # 1. GH-1500 fixture on non-qwen3vl pair (lighton + paddleocr) so GH-1500's
    #    winner_source=="qwen3vl" guard is not what demotes it: header_attribution_guard
    #    alone must block SUCCESS while preserving the extracted table text.
    f1500 = json.loads((fix_dir / "gh1500_qwen3vl_swapped_headers.json").read_text())
    chk_1500 = f1500["input_checksum"]
    doc_1500 = _withheld_doc("out_1500", f1500["doc"], chk_1500)
    r_1500 = tmp_path / "r_1500"
    _write_reading(
        r_1500,
        "out_lighton",
        f1500["doc"],
        1,
        text=f1500["readings"]["reference"]["text"],
        model="lightonai/LightOnOCR-2-1B",
        checksum=chk_1500,
    )
    _write_reading(
        r_1500,
        "out_paddleocr",
        f1500["doc"],
        1,
        text=f1500["readings"]["defective_qwen3vl"]["text"],
        model="PaddlePaddle/PaddleOCR-VL-1.8",
        checksum=chk_1500,
    )
    res_1500 = refinalize_document(doc_1500, r_1500, apply=True)
    assert len(res_1500) == 1
    assert res_1500[0].outcome == "verified"
    assert res_1500[0].tier == "2b_lighton_paddleocr_agree"
    assert res_1500[0].after_status == "warning"
    assert res_1500[0].dissenting_count == 1
    sc_1500 = json.loads((doc_1500 / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_1500["status"] == "warning"
    assert sc_1500["audit_passed"] is False
    assert "Category Total" in sc_1500["winning_output"]["text"]
    assert "4,434" in (doc_1500 / "pages" / "00001.md").read_text(encoding="utf-8")
    ev_1500 = next(
        e for e in sc_1500["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert [d["reader"] for d in ev_1500["data"]["dissenting_readers"]] == [
        "header_attribution_guard"
    ]
    assert json.loads((doc_1500 / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc_1500 / "metadata.json").read_text())["status"] == "partial"

    # 2. GH-1501 fixture on 1_strict_ab (ocria + lighton)
    f1501 = json.loads((fix_dir / "gh1501_lighton_shifted_spanning_years.json").read_text())
    chk_1501 = f1501["input_checksum"]
    doc_1501 = _withheld_doc("out_1501", f1501["doc"], chk_1501)
    r_1501 = tmp_path / "r_1501"
    _write_reading(
        r_1501,
        "out_ocria",
        f1501["doc"],
        1,
        text=f1501["readings"]["reference"]["text"],
        model="llamaindex/OCRia-1",
        checksum=chk_1501,
    )
    _write_reading(
        r_1501,
        "out_lighton",
        f1501["doc"],
        1,
        text=f1501["readings"]["defective_lighton"]["text"],
        model="lightonai/LightOnOCR-2-1B",
        checksum=chk_1501,
    )
    res_1501 = refinalize_document(doc_1501, r_1501, apply=True)
    assert len(res_1501) == 1
    assert res_1501[0].outcome == "verified"
    assert res_1501[0].tier == "1_strict_ab"
    assert res_1501[0].after_status == "warning"
    assert res_1501[0].dissenting_count == 1
    sc_1501 = json.loads((doc_1501 / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_1501["status"] == "warning"
    assert sc_1501["audit_passed"] is False
    assert "Series A" in sc_1501["winning_output"]["text"]
    ev_1501 = next(
        e for e in sc_1501["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert [d["reader"] for d in ev_1501["data"]["dissenting_readers"]] == [
        "header_attribution_guard"
    ]
    assert json.loads((doc_1501 / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc_1501 / "metadata.json").read_text())["status"] == "partial"

    # 3. Positive control: aligned headers (using GH-1500 reference on both readers) ship SUCCESS.
    doc_ok = _withheld_doc("out_ok_1500", "anon-doc-aligned", "sha256:aligned")
    r_ok = tmp_path / "r_ok_1500"
    _write_reading(
        r_ok,
        "out_ocria",
        "anon-doc-aligned",
        1,
        text=f1500["readings"]["reference"]["text"],
        model="llamaindex/OCRia-1",
        checksum="sha256:aligned",
    )
    _write_reading(
        r_ok,
        "out_lighton",
        "anon-doc-aligned",
        1,
        text=f1500["readings"]["reference"]["text"],
        model="lightonai/LightOnOCR-2-1B",
        checksum="sha256:aligned",
    )
    res_ok = refinalize_document(doc_ok, r_ok, apply=True)
    assert len(res_ok) == 1
    assert res_ok[0].after_status == "success"
    assert res_ok[0].dissenting_count == 0
    assert json.loads((doc_ok / "pages" / "00001.json").read_text())["audit_passed"] is True
    assert json.loads((doc_ok / "tables_trust.json").read_text())["untrusted_pages"] == []
    assert json.loads((doc_ok / "metadata.json").read_text())["status"] == "completed"

    # 4. Positive control: flattened Gemini 1-tier MD vs multi-tier HTML returns UNVERIFIABLE
    #    and MUST stay clean SUCCESS (do not mark or block on UNVERIFIABLE).
    multi_tier_html = (
        "<table>"
        '<tr><th>Item</th><th colspan="2">(Projected)</th><th colspan="2">(Annual rate)</th></tr>'
        "<tr><th></th><th>Q1</th><th>Q2</th><th>Q3</th><th>Q4</th></tr>"
        "<tr><td>Total GDP</td><td>1.1</td><td>2.2</td><td>3.3</td><td>4.4</td></tr>"
        "</table>"
    )
    flat_gemini_md = (
        "| Item | (Projected) Q1 | (Projected) Q2 | (Annual rate) Q3 | (Annual rate) Q4 |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        "| Total GDP | 1.1 | 2.2 | 3.3 | 4.4 |\n"
    )
    assert (
        compare_header_structure(flat_gemini_md, multi_tier_html).outcome
        is AttributionOutcome.UNVERIFIABLE
    )
    doc_flat = _withheld_doc("out_flat", "anon-doc-flat", "sha256:flat")
    r_flat = tmp_path / "r_flat"
    _write_reading(
        r_flat,
        "out_gemini",
        "anon-doc-flat",
        1,
        text=flat_gemini_md,
        model="gemini-4-hydrogen",
        checksum="sha256:flat",
    )
    _write_reading(
        r_flat,
        "out_ocria",
        "anon-doc-flat",
        1,
        text=multi_tier_html,
        model="llamaindex/OCRia-1",
        checksum="sha256:flat",
    )
    res_flat = refinalize_document(doc_flat, r_flat, apply=True)
    assert len(res_flat) == 1
    assert res_flat[0].tier == "5a_gemini_ocria_agree"
    assert res_flat[0].after_status == "success"
    assert res_flat[0].dissenting_count == 0
    assert json.loads((doc_flat / "pages" / "00001.json").read_text())["audit_passed"] is True
    assert json.loads((doc_flat / "tables_trust.json").read_text())["untrusted_pages"] == []
    assert json.loads((doc_flat / "metadata.json").read_text())["status"] == "completed"

    # 5. Matched-table pair entry point (chart-stripped path) via _find_dissenting_readers:
    #    extra chart table in raw text is bypassed when matched_table_pairs is supplied.
    from socr.refinalize.table_readers import _find_dissenting_readers

    chart_plus_ref = (
        "| Chart | X | Y |\n| --- | --- | --- |\n| A | 1 | 2 |\n\n"
        + f1501["readings"]["reference"]["text"]
    )
    contested_ok, dissents_ok = _find_dissenting_readers(
        f1501["readings"]["reference"]["text"],
        {},
        used_keys=frozenset({"ocria", "lighton"}),
        ship_raw=chart_plus_ref,
        partner_raw=f1501["readings"]["reference"]["text"],
        matched_table_pairs=[
            (f1501["readings"]["reference"]["text"], f1501["readings"]["reference"]["text"])
        ],
    )
    assert contested_ok is False and dissents_ok == ()

    contested_bad, dissents_bad = _find_dissenting_readers(
        f1501["readings"]["reference"]["text"],
        {},
        used_keys=frozenset({"ocria", "lighton"}),
        ship_raw=chart_plus_ref,
        partner_raw=f1501["readings"]["defective_lighton"]["text"],
        matched_table_pairs=[
            (f1501["readings"]["reference"]["text"], f1501["readings"]["defective_lighton"]["text"])
        ],
    )
    assert contested_bad is False
    assert [d["reader"] for d in dissents_bad] == ["header_attribution_guard"]


def test_header_attribution_guard_existing_reader_tiers(tmp_path: Path) -> None:
    """GH-1523: pin ``header_attribution_guard`` on ``existing+<reader>`` tiers
    (``_try_existing`` passing ``ship_raw=stripped_existing, partner_raw=raw_rk``):

    1. GH-1501 defective reading as the existing unverified page (``lighton``) paired with
       ``ocria`` (tier ``4_existing_agrees``, ``existing+ocria``) drops off ``SUCCESS``
       with ``header_attribution_guard`` in ``dissenting_readers``.
    2. GH-1500 shifted-header reading as the existing unverified page (``lighton``, so
       neither ``qwen3vl`` nor ``header_alignment_guard`` fires) paired with ``paddleocr``
       (tier ``2d_existing_paddleocr_agree``, ``existing+paddleocr``) drops off
       ``SUCCESS`` SOLELY due to ``header_attribution_guard`` (status flips to ``success``
       if ``ship_raw``/``partner_raw`` in ``_try_existing`` are reverted).
    3. Positive control: aligned GH-1501 reference as existing + ``ocria`` ships clean
       ``SUCCESS`` with ``dissenting_count == 0``.
    """
    fix_dir = Path(__file__).parent / "fixtures" / "column_attribution"
    f1501 = json.loads((fix_dir / "gh1501_lighton_shifted_spanning_years.json").read_text())
    f1500 = json.loads((fix_dir / "gh1500_qwen3vl_swapped_headers.json").read_text())

    def _unverified_existing_doc(subdir: str, doc_name: str, text: str, checksum: str) -> Path:
        from socr.refinalize.table_preservation import _clean_reading_for_ship

        return _make_finished_doc(
            tmp_path / subdir,
            doc_name,
            page_text=(
                "> [page 1 unchecked: source_evidence=UNKNOWN; scope=table:1; "
                "reason=unverified]\n\n" + _clean_reading_for_ship(text)
            ),
            status="warning",
            failure_mode="table_unverified",
            clauses=[
                {"check": "source_evidence", "result": "UNKNOWN", "scope": "table:1", "reason": "x"}
            ],
            audit_events=[
                {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}}
            ],
            trust_reasons=["table_ladder_unverified"],
            checksum=checksum,
            tables_meta={
                "shipped_text": 1,
                "verified_text": 0,
                "unverified_text": 1,
                "withheld": 0,
            },
            engine="lighton",
            provider_model="lightonai/LightOnOCR-2-1B",
        )

    # 1. GH-1501 defective reading as existing page + ocria reference (4_existing_agrees).
    chk_1501 = f1501["input_checksum"]
    doc_1501 = _unverified_existing_doc(
        "out_ex_1501",
        f1501["doc"],
        f1501["readings"]["defective_lighton"]["text"],
        chk_1501,
    )
    r_1501 = tmp_path / "r_ex_1501"
    _write_reading(
        r_1501,
        "out_ocria",
        f1501["doc"],
        1,
        text=f1501["readings"]["reference"]["text"],
        model="llamaindex/OCRia-1",
        checksum=chk_1501,
    )
    res_1501 = refinalize_document(doc_1501, r_1501, apply=True)
    assert len(res_1501) == 1
    assert res_1501[0].outcome == "verified"
    assert res_1501[0].tier == "4_existing_agrees"
    assert res_1501[0].winner_pair == "existing+ocria"
    assert res_1501[0].after_status == "warning"
    sc_1501 = json.loads((doc_1501 / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_1501["status"] == "warning"
    assert sc_1501["audit_passed"] is False
    ev_1501 = next(
        e for e in sc_1501["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert "header_attribution_guard" in [
        d["reader"] for d in ev_1501["data"]["dissenting_readers"]
    ]
    assert json.loads((doc_1501 / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc_1501 / "metadata.json").read_text())["status"] == "partial"

    # 2. GH-1500 shifted header as existing (lighton) + paddleocr reference
    #    (2d_existing_paddleocr_agree).
    chk_1500 = f1500["input_checksum"]
    doc_1500 = _unverified_existing_doc(
        "out_ex_1500",
        f1500["doc"],
        f1500["readings"]["defective_qwen3vl"]["text"],
        chk_1500,
    )
    r_1500 = tmp_path / "r_ex_1500"
    _write_reading(
        r_1500,
        "out_paddleocr",
        f1500["doc"],
        1,
        text=f1500["readings"]["reference"]["text"],
        model="PaddlePaddle/PaddleOCR-VL-1.8",
        checksum=chk_1500,
    )
    res_1500 = refinalize_document(doc_1500, r_1500, apply=True)
    assert len(res_1500) == 1
    assert res_1500[0].outcome == "verified"
    assert res_1500[0].tier == "2d_existing_paddleocr_agree"
    assert res_1500[0].winner_pair == "existing+paddleocr"
    assert res_1500[0].after_status == "warning"
    assert res_1500[0].dissenting_count == 1
    sc_1500 = json.loads((doc_1500 / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_1500["audit_passed"] is False
    ev_1500 = next(
        e for e in sc_1500["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert [d["reader"] for d in ev_1500["data"]["dissenting_readers"]] == [
        "header_attribution_guard"
    ]
    assert json.loads((doc_1500 / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc_1500 / "metadata.json").read_text())["status"] == "partial"

    # 3. Positive control: aligned existing + ocria ships clean SUCCESS.
    doc_ok = _unverified_existing_doc(
        "out_ex_ok",
        "anon-doc-ex-ok",
        f1501["readings"]["reference"]["text"],
        "sha256:ex-ok",
    )
    r_ok = tmp_path / "r_ex_ok"
    _write_reading(
        r_ok,
        "out_ocria",
        "anon-doc-ex-ok",
        1,
        text=f1501["readings"]["reference"]["text"],
        model="llamaindex/OCRia-1",
        checksum="sha256:ex-ok",
    )
    res_ok = refinalize_document(doc_ok, r_ok, apply=True)
    assert len(res_ok) == 1
    assert res_ok[0].tier == "4_existing_agrees"
    assert res_ok[0].after_status == "success"
    assert res_ok[0].dissenting_count == 0
    assert json.loads((doc_ok / "pages" / "00001.json").read_text())["audit_passed"] is True
    assert json.loads((doc_ok / "tables_trust.json").read_text())["untrusted_pages"] == []
    assert json.loads((doc_ok / "metadata.json").read_text())["status"] == "completed"
