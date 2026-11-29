"""Hermetic unit and end-to-end tests for ``socr-refinalize-tables`` and
``table_two_reader_verified`` resolution in ``tables_trust.py``.

Covers:
  1. Withheld table page (``[page 1 failed: unverifiable table — see image]`` +
     ``table_ladder_withheld`` + non-resolvable ``table_row_binding_unverifiable``)
     recovered cleanly when two independent vision readers agree bidirectionally:
     promotes to ``SUCCESS``/``audit_passed=True``, updates ``pages/00001.md``,
     ``<doc>.md``, ``cache/`` + ``manifest.json``, ``audit_log.json``,
     ``tables_trust.json``, and ``metadata.json`` (``withheld: 1 -> 0``,
     ``verified_text: 0 -> 1``, ``status: partial -> completed``).
  2. P0 silent-data-loss guard: an unverified table page carrying a non-table
     ``figure_text=UNKNOWN`` clause recovers its table and clears ``tables_trust``,
     while PRESERVING the ``figure_text=UNKNOWN`` mark, figure image link,
     ``WARNING`` status, ``audit_passed=False``, and ``partial`` document status.
  3. Chart+table page where OCRia-1 hallucinates an extra chart ``<table>`` while
     LightOnOCR-2 emits only the real table: ships LightOnOCR-2's real table only
     (ZERO hallucinated chart numbers in output).
  4. Fail-closed guards: disagreement, truncation (``finish_reason="length"``),
     unclosed markup, and mismatched ``input_checksum`` leave the page untouched.
  5. Dry-run by default (no bytes changed without ``--apply``) and idempotence
     (second ``--apply`` changes 0 pages).
  6. Chronological ``tables_trust.py`` resolution: ``table_two_reader_verified``
     clears earlier ``table_row_binding_unverifiable`` without clearing a later
     distrust event, while ``table_escalation_accepted`` still never clears
     ``NON_RESOLVABLE_DISTRUST_KINDS``.
"""

from __future__ import annotations

import json
from pathlib import Path

from socr.core.audit_log import AuditEvent
from socr.core.tables_trust import (
    NON_RESOLVABLE_DISTRUST_KINDS,
    RESOLVING_KINDS,
    TABLE_TWO_READER_VERIFIED_KIND,
    build_tables_trust,
)
from socr.refinalize.tables import LOG_NAME, main, refinalize_document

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
-5-

# Inflation Summary
<table>
  <tr><th>Series</th><th>2000</th><th>2000</th></tr>
  <tr><th></th><th>Q1</th><th>Q2</th></tr>
  <tr><td>PCE inflation</td><td>1.6</td><td>-0.1</td></tr>
  <tr><td>Core PCE</td><td>1.2</td><td>-0.3</td></tr>
</table>"""

_HTML_CHART_HALLUCINATION = """\
<table>
  <tr><th>Year</th><th>Chart Series</th></tr>
  <tr><td>1976</td><td>99.9</td></tr>
  <tr><td>1977</td><td>88.8</td></tr>
</table>"""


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
) -> None:
    d = readings_dir / subdir
    d.mkdir(parents=True, exist_ok=True)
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
    (d / f"{doc_name}__p{page_num:05d}.json").write_text(json.dumps(rec), encoding="utf-8")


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
) -> Path:
    doc_dir = root / doc_name
    pages_dir = doc_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / "cache").mkdir(parents=True, exist_ok=True)

    (pages_dir / "00001.md").write_text(page_text, encoding="utf-8")
    (doc_dir / f"{doc_name}.md").write_text(f"## Page 1\n\n{page_text}\n", encoding="utf-8")

    sidecar = {
        "page_num": 1,
        "terminal": True,
        "status": status,
        "failure_mode": failure_mode,
        "audit_passed": False,
        "engine": "qwen",
        "input_checksum": checksum,
        "figure_refs": figure_refs or [],
        "verdict": {"page_num": 1, "clauses": clauses},
        "winning_output": {
            "page_num": 1,
            "text": page_text,
            "status": status,
            "engine": "qwen",
            "failure_mode": failure_mode,
            "audit_passed": False,
        },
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
    meta = {
        "version": "1",
        "key": f"{doc_name}.pdf",
        "status": "partial",
        "checksum": checksum,
        "pages": 1,
        "error": "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)",
        "tables": tables_meta
        or {"shipped_text": 0, "verified_text": 0, "unverified_text": 0, "withheld": 1},
    }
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
    events = [
        {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}},
        {"page_num": 1, "kind": "table_row_binding_unverifiable", "data": {"table_id": "t0"}},
    ]
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {"check": "table_structure", "result": "FAIL", "scope": "page", "reason": "withheld"},
            {"check": "prior_ocr_layer", "result": "UNKNOWN", "scope": "page", "reason": "1 read"},
        ],
        audit_events=events,
        trust_reasons=["table_ladder_withheld", "table_row_binding_unverifiable"],
    )
    readings = tmp_path / "readings"
    _write_reading(readings, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        readings, "out_lighton", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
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
    assert "<page_header>" not in new_md
    assert "[page 1 failed:" not in new_md
    assert "failed_table_p1.png" not in new_md
    assert "| PCE inflation | 1.6 | -0.1 |" in (doc_dir / f"{doc_name}.md").read_text()

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text())
    assert sc["status"] == "success"
    assert sc["failure_mode"] == "none"
    assert sc["audit_passed"] is True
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
    again = refinalize_document(doc_dir, readings, apply=True)
    assert again == []


def test_non_table_clauses_and_figure_links_are_never_silently_dropped(tmp_path: Path) -> None:
    """P0 silent-data-loss guard: recovering a table on a page that also carries
    ``figure_text=UNKNOWN`` must keep the non-table mark, chart image, ``WARNING``
    status, ``audit_passed=False``, and ``partial`` document status."""
    doc_name = "fed-mixed-chart-table"
    page_text = (
        "[page 1 failed: unverifiable table — see image]\n\n"
        "![Failed table page 1](figures/failed_table_p1.png)"
    )
    events = [
        {"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}},
        {"page_num": 1, "kind": "chart_region_preserved", "data": {}},
    ]
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[
            {
                "check": "figure_text",
                "result": "UNKNOWN",
                "scope": "figure:1",
                "reason": "uncaptioned chart shown as full-page image",
            },
            {"check": "source_evidence", "result": "FAIL", "scope": "page", "reason": "disputed"},
        ],
        audit_events=events,
        trust_reasons=["table_ladder_withheld"],
    )
    readings = tmp_path / "readings"
    # OCRia-1 hallucinates an extra chart table; LightOnOCR-2 emits ONLY the real table
    # plus synthetic dead image placeholders that must be stripped before shipping.
    _write_reading(
        readings,
        "out_ocria",
        doc_name,
        1,
        text=_HTML_REAL_TABLE + "\n\n" + _HTML_CHART_HALLUCINATION,
        model="ocria-1",
    )
    lighton_with_placeholders = (
        _HTML_REAL_TABLE_EXPANDED
        + "\n\n![image](image_1.png)"
        + "\n\n![chart: Real GDP](https://i.imgur.com/placeholder.png)"
    )
    _write_reading(
        readings, "out_lighton", doc_name, 1, text=lighton_with_placeholders, model="lighton-2"
    )

    res = refinalize_document(doc_dir, readings, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "verified"
    assert res[0].tier == "2_ocria_extra_chart_stripped"
    assert res[0].after_status == "warning"

    new_md = (doc_dir / "pages" / "00001.md").read_text()
    # Real table shipped; hallucinated chart table and dead VLM image links stripped!
    assert "| PCE inflation | 1.6 | -0.1 |" in new_md
    assert "99.9" not in new_md and "88.8" not in new_md
    assert "image_1.png" not in new_md
    assert "imgur.com" not in new_md
    assert "[chart: Real GDP]" in new_md
    # Non-table figure_text mark and full-page image preserved with clean non-misleading alt text!
    assert "figure_text=UNKNOWN" in new_md
    assert "![Page 1 image](figures/failed_table_p1.png)" in new_md
    assert "Failed table page" not in new_md

    sc = json.loads((doc_dir / "pages" / "00001.json").read_text())
    assert sc["status"] == "warning"
    assert sc["audit_passed"] is False
    assert [c["check"] for c in sc["verdict"]["clauses"]] == ["figure_text"]

    trust = json.loads((doc_dir / "tables_trust.json").read_text())
    assert trust["untrusted_pages"] == []
    assert trust["resolved_by_escalation"] == [1]

    meta = json.loads((doc_dir / "metadata.json").read_text())
    assert meta["status"] == "partial"
    assert meta["tables"]["withheld"] == 0
    assert meta["tables"]["unverified_text"] == 0
    assert meta["tables"]["shipped_text"] == 1


def test_fail_closed_on_disagreement_truncation_unclosed_checksum_and_identity(
    tmp_path: Path,
) -> None:
    doc_name = "fed-fail-closed"
    page_text = "[page 1 failed: unverifiable table — see image]"
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text=page_text,
        status="error",
        failure_mode="table_withheld",
        clauses=[{"check": "source_evidence", "result": "FAIL", "scope": "page", "reason": "x"}],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )

    # 1. Digit disagreement -> unresolved, untouched.
    r1 = tmp_path / "r_disagree"
    _write_reading(r1, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r1,
        "out_lighton",
        doc_name,
        1,
        text=_HTML_REAL_TABLE_EXPANDED.replace("1.6", "1.9"),
        model="lighton-2",
    )
    assert refinalize_document(doc_dir, r1, apply=True)[0].outcome == "unresolved"

    # 2. Truncated finish_reason="length" -> unresolved, untouched.
    r2 = tmp_path / "r_trunc"
    _write_reading(r2, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r2,
        "out_lighton",
        doc_name,
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
        finish_reason="length",
    )
    assert refinalize_document(doc_dir, r2, apply=True)[0].outcome == "unresolved"

    # 3. Checksum mismatch AND missing input_checksum -> unresolved, untouched.
    r3 = tmp_path / "r_chk"
    _write_reading(
        r3, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1", checksum="sha256:BAD"
    )
    _write_reading(
        r3,
        "out_lighton",
        doc_name,
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
        checksum="sha256:abc123",
    )
    assert refinalize_document(doc_dir, r3, apply=True)[0].outcome == "unresolved"

    r3b = tmp_path / "r_missing_chk"
    _write_reading(
        r3b, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1", checksum=None
    )
    _write_reading(
        r3b,
        "out_lighton",
        doc_name,
        1,
        text=_HTML_REAL_TABLE_EXPANDED,
        model="lighton-2",
        checksum="sha256:abc123",
    )
    assert refinalize_document(doc_dir, r3b, apply=True)[0].outcome == "unresolved"

    # 4. Unclosed HTML table markup -> unresolved, untouched.
    r4 = tmp_path / "r_unclosed"
    _write_reading(r4, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r4,
        "out_lighton",
        doc_name,
        1,
        text="<table><tr><td>PCE inflation</td><td>1.6</td><td>-0.1</td></tr>",
        model="lighton-2",
    )
    assert refinalize_document(doc_dir, r4, apply=True)[0].outcome == "unresolved"

    # 5. Misplaced reading (wrong doc or wrong page inside JSON) -> unresolved, untouched.
    r5 = tmp_path / "r_wrong_doc"
    _write_reading(
        r5,
        "out_ocria",
        doc_name,
        1,
        text=_HTML_REAL_TABLE,
        model="ocria-1",
        record_doc="other-doc",
    )
    _write_reading(
        r5, "out_lighton", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    assert refinalize_document(doc_dir, r5, apply=True)[0].outcome == "unresolved"

    r6 = tmp_path / "r_wrong_page"
    _write_reading(
        r6,
        "out_ocria",
        doc_name,
        1,
        text=_HTML_REAL_TABLE,
        model="ocria-1",
        record_page=99,
    )
    _write_reading(
        r6, "out_lighton", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    assert refinalize_document(doc_dir, r6, apply=True)[0].outcome == "unresolved"

    # 6. Tier 5d subset match MUST fail closed when the page has no chart/figure evidence
    #    (so Gemini omitting a second real table on a pure-table page is never accepted).
    r7 = tmp_path / "r_5d_no_chart"
    _write_reading(
        r7,
        "out_ocria",
        doc_name,
        1,
        text=_HTML_REAL_TABLE + "\n\n" + _HTML_CHART_HALLUCINATION,
        model="ocria-1",
    )
    _write_reading(
        r7, "out_gemini", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="gemini-4-hydrogen"
    )
    assert refinalize_document(doc_dir, r7, apply=True)[0].outcome == "unresolved"
    assert (doc_dir / "pages" / "00001.md").read_text() == page_text


def test_existing_match_never_clears_binding_distrust_or_same_family_and_preserves_winner_metadata(
    tmp_path: Path,
) -> None:
    """``existing+*`` must not clear ``NON_RESOLVABLE_DISTRUST_KINDS`` or pair a model with
    its own family, and rebuilding ``winning_output`` must preserve existing winner metadata."""
    doc_name = "fed-existing-guard"
    existing_md = (
        "> [page 1 unchecked: source_evidence=UNKNOWN; scope=table:1; reason=unverified]\n\n"
        "| Series | 2000 |  |\n"
        "|---|---|---|\n"
        "|  | Q1 | Q2 |\n"
        "| PCE inflation | 1.6 | -0.1 |\n"
        "| Core PCE | 1.2 | -0.3 |"
    )
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text=existing_md,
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
            {"page_num": 1, "kind": "table_ladder_unverified", "data": {"table_id": "t0"}},
            {"page_num": 1, "kind": "table_row_binding_unverifiable", "data": {"table_id": "t0"}},
        ],
        trust_reasons=["table_ladder_unverified", "table_row_binding_unverifiable"],
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
    )
    # Attach non-table metadata to winning_output to verify _rebuild_page preserves it.
    sc_path = doc_dir / "pages" / "00001.json"
    sc = json.loads(sc_path.read_text())
    sc["winning_output"]["provider_id"] = "qwen3-vl-local"
    sc["winning_output"]["provider_model"] = "qwen3-vl:30b-a3b-instruct"
    sc["winning_output"]["audit_notes"] = ["retained-note"]
    sc["winning_output"]["cost_usd"] = 0.012
    sc_path.write_text(json.dumps(sc, indent=2), encoding="utf-8")

    # 1. Single external reader matching existing text CANNOT clear row-binding distrust.
    r_single = tmp_path / "r_single"
    _write_reading(r_single, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    assert refinalize_document(doc_dir, r_single, apply=True)[0].outcome == "unresolved"

    # 2. Same-family existing(qwen)+qwen3vl stays unresolved even without binding distrust,
    #    whereas an independent external reader (ocria) DOES verify existing+ocria.
    doc_same_family = _make_finished_doc(
        tmp_path / "out_sf",
        "fed-same-family",
        page_text=existing_md,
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
    )
    r_sf = tmp_path / "r_sf"
    _write_reading(
        r_sf,
        "out_qwen3vl",
        "fed-same-family",
        1,
        text=_HTML_REAL_TABLE,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    assert refinalize_document(doc_same_family, r_sf, apply=True)[0].outcome == "unresolved"
    r_indep = tmp_path / "r_indep"
    _write_reading(
        r_indep, "out_ocria", "fed-same-family", 1, text=_HTML_REAL_TABLE, model="ocria-1"
    )
    res_indep = refinalize_document(doc_same_family, r_indep, apply=True)
    assert len(res_indep) == 1 and res_indep[0].outcome == "verified"
    assert res_indep[0].tier == "4_existing_agrees"

    # 3. Two independent vision readers DO recover the binding-distrust page AND preserve
    #    non-table metadata from old winning_output.
    r_two = tmp_path / "r_two"
    _write_reading(r_two, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        r_two, "out_lighton", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    res = refinalize_document(doc_dir, r_two, apply=True)
    assert len(res) == 1 and res[0].outcome == "verified"
    updated_sc = json.loads(sc_path.read_text())
    win = updated_sc["winning_output"]
    assert win["provider_id"] == "qwen3-vl-local"
    assert win["provider_model"] == "qwen3-vl:30b-a3b-instruct"
    assert win["audit_notes"] == ["retained-note"]
    assert win["cost_usd"] == 0.012
    assert json.loads((doc_dir / "tables_trust.json").read_text())["untrusted_pages"] == []


def test_tables_trust_two_reader_verified_is_chronological_and_preserves_escalation_invariant() -> (
    None
):
    assert TABLE_TWO_READER_VERIFIED_KIND in RESOLVING_KINDS
    assert "table_row_binding_unverifiable" in NON_RESOLVABLE_DISTRUST_KINDS

    # Generic table_escalation_accepted still NEVER clears NON_RESOLVABLE_DISTRUST_KINDS.
    esc_only = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(page_num=1, kind="table_row_binding_unverifiable"),
            AuditEvent(page_num=1, kind="table_escalation_accepted"),
        ],
    )
    assert esc_only.untrusted_pages == [1]

    # table_two_reader_verified WITHOUT two_vision_readers=True (e.g. existing+reader)
    # must NOT clear NON_RESOLVABLE_DISTRUST_KINDS.
    existing_only = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(page_num=1, kind="table_row_binding_unverifiable"),
            AuditEvent(
                page_num=1,
                kind=TABLE_TWO_READER_VERIFIED_KIND,
                data={"two_vision_readers": False, "winner_source": "existing"},
            ),
        ],
    )
    assert existing_only.untrusted_pages == [1]

    # Chronologically later table_two_reader_verified with two_vision_readers=True clears
    # prior binding distrust.
    verified = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(page_num=1, kind="table_row_binding_unverifiable"),
            AuditEvent(
                page_num=1,
                kind=TABLE_TWO_READER_VERIFIED_KIND,
                data={"two_vision_readers": True},
            ),
        ],
    )
    assert verified.untrusted_pages == []

    # A distrust event recorded AFTER table_two_reader_verified is NOT cleared.
    later_distrust = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(
                page_num=1,
                kind=TABLE_TWO_READER_VERIFIED_KIND,
                data={"two_vision_readers": True},
            ),
            AuditEvent(page_num=1, kind="table_row_binding_unverifiable"),
        ],
    )
    assert later_distrust.untrusted_pages == [1]


def test_cli_main_dry_run_default_exit_zero(tmp_path: Path, capsys) -> None:
    doc_name = "fed-cli-test"
    _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text="[page 1 failed: unverifiable table — see image]",
        status="error",
        failure_mode="table_withheld",
        clauses=[],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    readings = tmp_path / "readings"
    _write_reading(readings, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        readings, "out_lighton", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )
    rc = main([str(tmp_path / "out"), "--readings-dir", str(readings)])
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
        clauses=[{"check": "table_structure", "result": "FAIL", "scope": "page", "reason": "x"}],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    readings = tmp_path / "readings"
    _write_reading(readings, "out_ocria", doc_name, 1, text=_HTML_REAL_TABLE, model="ocria-1")
    _write_reading(
        readings, "out_lighton", doc_name, 1, text=_HTML_REAL_TABLE_EXPANDED, model="lighton-2"
    )

    writes: list[str] = []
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

    # Simulate a crash right after sidecar write: roll back metadata.json to stale state
    # and verify that a second --apply reconciles metadata.json cleanly from committed sidecars.
    stale_meta = json.loads((doc_dir / "metadata.json").read_text())
    stale_meta["status"] = "partial"
    stale_meta["tables"] = {
        "shipped_text": 0,
        "verified_text": 0,
        "unverified_text": 0,
        "withheld": 1,
    }
    stale_meta["error"] = "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)"
    (doc_dir / "metadata.json").write_text(json.dumps(stale_meta, indent=2), encoding="utf-8")

    monkeypatch.setattr(tables_mod, "_write_json", real_write_json)
    refinalize_document(doc_dir, readings, apply=True)
    reconciled = json.loads((doc_dir / "metadata.json").read_text())
    assert reconciled["status"] == "completed"
    assert reconciled["error"] is None
    assert reconciled["tables"]["withheld"] == 0
    assert reconciled["tables"]["verified_text"] == 1
