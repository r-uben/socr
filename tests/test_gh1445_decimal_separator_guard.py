"""End-to-end pins for GH-1445: two small readers agreeing on the wrong decimal
separator (``9.399`` -> ``9,399``) must not ship as ``SUCCESS`` without a third
independent reader.

The mixed-separator guard in ``socr.refinalize.table_readers`` appends an
``UNKNOWN`` ``decimal_separator_guard`` dissent (a deterministic ``UNKNOWN``
``second_reader_numbers`` mark -> ``WARNING``) when the agreeing pair shares a
separator-ambiguous token with ``.``-decimal peers in the same column, a
malformed thousands group, or an existing reading that differs only on the
separator. Clean thousands-only columns never fire.
"""

from __future__ import annotations

import json
from pathlib import Path

from socr.core.tables_trust import TABLE_TWO_READER_VERIFIED_KIND
from socr.refinalize.tables import refinalize_document

# A column of d.ddd decimals whose last cell was written with a comma: 9,399
# reads as the thousands value 9399 or the decimal 9.399 -- a factor of 1000.
_MIXED = "| Item | GDP |\n| --- | --- |\n| A | 8.712 |\n| B | 9.104 |\n| C | 9,399 |"

# Clean integer-with-thousands columns: no .ddd decimal peers -> must not fire.
_CLEAN = "| Item | GDP |\n| --- | --- |\n| A | 1,234 |\n| B | 2,567 |\n| C | 9,399 |"

_MALFORMED = "| Item | GDP |\n| --- | --- |\n| A | 12,34 |\n| B | 5,678 |"


def _write_reading(
    readings_dir: Path,
    subdir: str,
    doc_name: str,
    page_num: int,
    *,
    text: str,
    model: str,
    checksum: str,
    finish_reason: str = "stop",
) -> None:
    target = readings_dir / subdir / f"{doc_name}__p{page_num:05d}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "png": f"{doc_name}__p{page_num:05d}.png",
        "doc": doc_name,
        "page": page_num,
        "model": model,
        "text": text,
        "finish_reason": finish_reason,
        "input_checksum": checksum,
    }
    target.write_text(json.dumps(rec), encoding="utf-8")


def _make_doc(
    root: Path,
    doc_name: str,
    *,
    page_text: str,
    status: str,
    failure_mode: str,
    clauses: list[dict],
    audit_events: list[dict],
    trust_reasons: list[str],
    checksum: str,
    tables_meta: dict[str, int],
    extra_meta: dict | None = None,
    engine: str = "qwen",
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
    sidecar = {
        "page_num": 1,
        "terminal": True,
        "status": status,
        "failure_mode": failure_mode,
        "audit_passed": False,
        "engine": engine,
        "input_checksum": checksum,
        "figure_refs": [],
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
        "pages": 1,
        "error": "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)",
        "tables": tables_meta,
    }
    if extra_meta:
        meta.update(extra_meta)
    (doc_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return doc_dir


def _withheld_doc(root: Path, doc_name: str, checksum: str) -> Path:
    return _make_doc(
        root,
        doc_name,
        page_text=(
            "[page 1 failed: unverifiable table — see image]\n\n"
            "![Failed table page 1](figures/failed_table_p1.png)"
        ),
        status="error",
        failure_mode="table_withheld",
        clauses=[{"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}],
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
        checksum=checksum,
        tables_meta={"shipped_text": 0, "verified_text": 0, "unverified_text": 0, "withheld": 1},
    )


def _write_pair(r_dir: Path, doc_name: str, checksum: str, text: str) -> None:
    _write_reading(
        r_dir,
        "out_ocria",
        doc_name,
        1,
        text=text,
        model="llamaindex/OCRia-1",
        checksum=checksum,
    )
    _write_reading(
        r_dir,
        "out_lighton",
        doc_name,
        1,
        text=text,
        model="lightonai/LightOnOCR-2-1B",
        checksum=checksum,
    )


def test_gh1445_mixed_decimal_and_comma_column_never_ships_success(tmp_path: Path) -> None:
    """Two readers agree on ``9,399`` in a column of ``d.ddd`` decimals with the third
    reader missing: page is ``warning`` (``UNKNOWN`` ``second_reader_numbers``),
    trust stays unresolved. Fails (flips to ``success``) when the guard line is
    reverted.
    """
    chk = "sha256:gh1445-mixed"
    doc = _withheld_doc(tmp_path / "out_mixed", "anon-doc-gh1445-mixed", chk)
    r_dir = tmp_path / "r_mixed"
    _write_pair(r_dir, "anon-doc-gh1445-mixed", chk, _MIXED)

    res = refinalize_document(doc, r_dir, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "verified"
    assert res[0].tier == "1_strict_ab"
    assert res[0].after_status == "warning"
    assert res[0].dissenting_count == 1

    sc = json.loads((doc / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["audit_passed"] is False
    ev = next(e for e in sc["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND)
    dissents = ev["data"]["dissenting_readers"]
    assert [d["reader"] for d in dissents] == ["decimal_separator_guard"]
    assert dissents[0]["outcome"] == "unknown"
    assert dissents[0]["model"] == "deterministic"
    assert "9,399" in dissents[0]["reason"]
    clauses = sc["verdict"]["clauses"]
    assert any(c["check"] == "second_reader_numbers" and c["result"] == "UNKNOWN" for c in clauses)
    assert json.loads((doc / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc / "metadata.json").read_text())["status"] == "partial"


def test_gh1445_clean_thousands_column_still_ships_success(tmp_path: Path) -> None:
    """Control: clean thousands columns (no ``.ddd`` peers, no native disagreement)
    must NOT false-fire the guard.
    """
    chk = "sha256:gh1445-clean"
    doc = _withheld_doc(tmp_path / "out_clean", "anon-doc-gh1445-clean", chk)
    r_dir = tmp_path / "r_clean"
    _write_pair(r_dir, "anon-doc-gh1445-clean", chk, _CLEAN)

    res = refinalize_document(doc, r_dir, apply=True)
    assert len(res) == 1
    assert res[0].after_status == "success"
    assert res[0].dissenting_count == 0
    assert json.loads((doc / "pages" / "00001.json").read_text())["audit_passed"] is True
    assert json.loads((doc / "tables_trust.json").read_text())["untrusted_pages"] == []
    assert json.loads((doc / "metadata.json").read_text())["status"] == "completed"


def test_gh1445_malformed_group_with_truncated_third_reader(tmp_path: Path) -> None:
    """A malformed thousands group (``12,34``) with a truncated third reader stays
    off ``success``.
    """
    chk = "sha256:gh1445-malformed"
    doc = _withheld_doc(tmp_path / "out_malformed", "anon-doc-gh1445-malformed", chk)
    r_dir = tmp_path / "r_malformed"
    _write_pair(r_dir, "anon-doc-gh1445-malformed", chk, _MALFORMED)
    _write_reading(
        r_dir,
        "out_paddleocr",
        "anon-doc-gh1445-malformed",
        1,
        text=_MALFORMED,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
        checksum=chk,
        finish_reason="length",
    )

    res = refinalize_document(doc, r_dir, apply=True)
    assert len(res) == 1
    assert res[0].after_status == "warning"
    assert res[0].dissenting_count == 1
    sc = json.loads((doc / "pages" / "00001.json").read_text(encoding="utf-8"))
    ev = next(e for e in sc["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND)
    assert [d["reader"] for d in ev["data"]["dissenting_readers"]] == ["decimal_separator_guard"]
    assert json.loads((doc / "tables_trust.json").read_text())["untrusted_pages"] == [1]


def test_gh1445_third_agreeing_reader_corroborates(tmp_path: Path) -> None:
    """Control: a third independent reader agreeing on the same token settles the
    ambiguity; the guard stays silent and the page ships ``success``.
    """
    chk = "sha256:gh1445-third"
    doc = _withheld_doc(tmp_path / "out_third", "anon-doc-gh1445-third", chk)
    r_dir = tmp_path / "r_third"
    _write_pair(r_dir, "anon-doc-gh1445-third", chk, _MIXED)
    _write_reading(
        r_dir,
        "out_paddleocr",
        "anon-doc-gh1445-third",
        1,
        text=_MIXED,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
        checksum=chk,
    )

    res = refinalize_document(doc, r_dir, apply=True)
    assert len(res) == 1
    assert res[0].after_status == "success"
    assert res[0].dissenting_count == 0
    assert json.loads((doc / "pages" / "00001.json").read_text())["audit_passed"] is True
    assert json.loads((doc / "metadata.json").read_text())["status"] == "completed"


def test_gh1445_existing_reading_disagrees_only_on_separator(tmp_path: Path) -> None:
    """The existing/native reading carries ``9.399`` while the pair writes ``9,399``
    (and nothing else differs): the guard fires. Same separator on both sides
    stays silent.
    """
    from socr.refinalize.table_readers import _decimal_separator_reason

    dotted_existing = "| Item | GDP |\n| --- | --- |\n| A | 1,234 |\n| B | 9.399 |"
    assert _decimal_separator_reason(_CLEAN, existing_norm=dotted_existing) is not None
    assert _decimal_separator_reason(_CLEAN, existing_norm=_CLEAN) is None
    # Different scale peers (123.456 vs 9,399) do not count as comparable scale.
    off_scale = "| Item | GDP |\n| --- | --- |\n| A | 123.456 |\n| B | 9,399 |"
    assert _decimal_separator_reason(off_scale) is None


def test_gh1445_native_only_stays_untouched(tmp_path: Path) -> None:
    """``--native-only`` documents are skipped before verification; the guard can
    never touch them.
    """
    chk = "sha256:gh1445-native"
    doc = _make_doc(
        tmp_path / "out_native",
        "anon-doc-gh1445-native",
        page_text=(
            "[page 1 failed: unverifiable table — see image]\n\n"
            "![Failed table page 1](figures/failed_table_p1.png)"
        ),
        status="error",
        failure_mode="table_withheld",
        clauses=[{"check": "table_structure", "result": "FAIL", "scope": "table", "reason": "x"}],
        audit_events=[
            {"page_num": 1, "kind": "native_only_table_distrusted", "data": {"native_only": True}}
        ],
        trust_reasons=["native_only_table_distrusted"],
        checksum=chk,
        tables_meta={"shipped_text": 0, "verified_text": 0, "unverified_text": 0, "withheld": 1},
        extra_meta={"native_only": True},
    )
    r_dir = tmp_path / "r_native"
    _write_pair(r_dir, "anon-doc-gh1445-native", chk, _MIXED)

    assert refinalize_document(doc, r_dir, apply=True) == []
