"""Shipping-boundary tests for GH-1524: ``matched_table_pairs`` wired into
``socr.refinalize.table_readers`` so ``compare_single_table_header_structure``
catches header shifts even when one reader keeps an extra chart table and the
other drops it.
"""

from __future__ import annotations

import json
from pathlib import Path

from socr.core.tables_trust import TABLE_TWO_READER_VERIFIED_KIND
from socr.refinalize.table_preservation import _clean_reading_for_ship
from socr.refinalize.tables import refinalize_document

_CHART_LEGEND_MD = (
    "| Chart | Series | Unit |\n"
    "| --- | --- | --- |\n"
    "| Solid line | Real GDP | Percent |\n"
    "| Dashed line | Potential | Percent |"
)

_CHART_LEGEND_HTML = (
    "<table>"
    "<tr><th>Chart</th><th>Series</th><th>Unit</th></tr>"
    "<tr><td>Solid line</td><td>Real GDP</td><td>Percent</td></tr>"
    "<tr><td>Dashed line</td><td>Potential</td><td>Percent</td></tr>"
    "</table>"
)


def _write_reading(
    readings_dir: Path,
    subdir: str,
    doc_name: str,
    page_num: int,
    *,
    text: str,
    model: str,
    checksum: str,
) -> None:
    target = readings_dir / subdir / f"{doc_name}__p{page_num:05d}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "png": f"{doc_name}__p{page_num:05d}.png",
        "doc": doc_name,
        "page": page_num,
        "model": model,
        "text": text,
        "finish_reason": "stop",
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
    engine: str = "qwen",
    provider_model: str = "",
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
    meta = {
        "version": "1",
        "key": f"{doc_name}.pdf",
        "status": "partial",
        "checksum": checksum,
        "pages": 1,
        "error": "untrusted tables on 1 page(s), 1 flag(s) (see tables_trust.json)",
        "tables": tables_meta,
    }
    (doc_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return doc_dir


def _withheld_doc(tmp_path: Path, subdir: str, doc_name: str, checksum: str) -> Path:
    return _make_doc(
        tmp_path / subdir,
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


def _unverified_doc(
    tmp_path: Path,
    subdir: str,
    doc_name: str,
    table_text: str,
    checksum: str,
    *,
    engine: str = "lighton",
    provider_model: str = "lightonai/LightOnOCR-2-1B",
) -> Path:
    return _make_doc(
        tmp_path / subdir,
        doc_name,
        page_text=(
            "> [page 1 unchecked: source_evidence=UNKNOWN; scope=table:1; reason=unverified]\n\n"
            + _clean_reading_for_ship(table_text)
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
        tables_meta={"shipped_text": 1, "verified_text": 0, "unverified_text": 1, "withheld": 0},
        engine=engine,
        provider_model=provider_model,
    )


def test_gh1524_try_pair_catches_header_shift_with_extra_chart_table(tmp_path: Path) -> None:
    """When one reader keeps an extra chart table and the other drops it, ``_try_pair``
    must derive ``matched_table_pairs`` and run ``compare_single_table_header_structure``
    instead of letting ``compare_header_structure`` abstain as ``UNVERIFIABLE``.
    Fails (flips to ``success``) if ``matched_table_pairs`` wiring in ``_try_pair`` is reverted.
    """
    fix_dir = Path(__file__).parent / "fixtures" / "column_attribution"
    f1500 = json.loads((fix_dir / "gh1500_qwen3vl_swapped_headers.json").read_text())
    f1501 = json.loads((fix_dir / "gh1501_lighton_shifted_spanning_years.json").read_text())

    # 1. Withheld page on 1_strict_ab (ocria + lighton): ocria (ship) has only the real
    #    table (GH-1500 reference); lighton (partner) keeps an extra chart table + the
    #    shifted header. GH-1500 does not trigger header_alignment_guard, so
    #    header_attribution_guard via matched_table_pairs is the sole blocker of SUCCESS.
    chk_1500 = f1500["input_checksum"]
    doc_pair = _withheld_doc(tmp_path, "out_pair_1500", f1500["doc"], chk_1500)
    r_pair = tmp_path / "r_pair_1500"
    _write_reading(
        r_pair,
        "out_ocria",
        f1500["doc"],
        1,
        text=f1500["readings"]["reference"]["text"],
        model="llamaindex/OCRia-1",
        checksum=chk_1500,
    )
    _write_reading(
        r_pair,
        "out_lighton",
        f1500["doc"],
        1,
        text=_CHART_LEGEND_MD + "\n\n" + f1500["readings"]["defective_qwen3vl"]["text"],
        model="lightonai/LightOnOCR-2-1B",
        checksum=chk_1500,
    )
    res_pair = refinalize_document(doc_pair, r_pair, apply=True)
    assert len(res_pair) == 1
    assert res_pair[0].outcome == "verified"
    assert res_pair[0].tier == "1_strict_ab"
    assert res_pair[0].after_status == "warning"
    assert res_pair[0].dissenting_count == 1
    sc_pair = json.loads((doc_pair / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_pair["audit_passed"] is False
    ev_pair = next(
        e for e in sc_pair["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert [d["reader"] for d in ev_pair["data"]["dissenting_readers"]] == [
        "header_attribution_guard"
    ]
    assert json.loads((doc_pair / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc_pair / "metadata.json").read_text())["status"] == "partial"

    # 2. Reverse direction (partner keeps extra HTML chart table + GH-1501 defective header,
    #    ship reader drops chart table and has GH-1501 reference).
    chk_1501 = f1501["input_checksum"]
    doc_rev = _withheld_doc(tmp_path, "out_pair_rev", f1501["doc"], chk_1501)
    r_rev = tmp_path / "r_pair_rev"
    _write_reading(
        r_rev,
        "out_ocria",
        f1501["doc"],
        1,
        text=f1501["readings"]["reference"]["text"],
        model="llamaindex/OCRia-1",
        checksum=chk_1501,
    )
    _write_reading(
        r_rev,
        "out_lighton",
        f1501["doc"],
        1,
        text=_CHART_LEGEND_HTML + "\n\n" + f1501["readings"]["defective_lighton"]["text"],
        model="lightonai/LightOnOCR-2-1B",
        checksum=chk_1501,
    )
    res_rev = refinalize_document(doc_rev, r_rev, apply=True)
    assert len(res_rev) == 1
    assert res_rev[0].tier == "1_strict_ab"
    assert res_rev[0].after_status == "warning"
    assert res_rev[0].dissenting_count == 1
    sc_rev = json.loads((doc_rev / "pages" / "00001.json").read_text(encoding="utf-8"))
    ev_rev = next(
        e for e in sc_rev["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert [d["reader"] for d in ev_rev["data"]["dissenting_readers"]] == [
        "header_attribution_guard"
    ]

    # 3. Unverified splice path via _try_pair (2b_lighton_paddleocr_agree): ship reader matches
    #    existing 1-table splice count while partner carries an extra chart table + shift.
    doc_unv = _unverified_doc(
        tmp_path,
        "out_pair_unv",
        "anon-doc-unv-1524",
        f1500["readings"]["reference"]["text"],
        "sha256:unv-1524",
    )
    r_unv = tmp_path / "r_pair_unv"
    _write_reading(
        r_unv,
        "out_lighton",
        "anon-doc-unv-1524",
        1,
        text=f1500["readings"]["reference"]["text"],
        model="lightonai/LightOnOCR-2-1B",
        checksum="sha256:unv-1524",
    )
    _write_reading(
        r_unv,
        "out_paddleocr",
        "anon-doc-unv-1524",
        1,
        text=_CHART_LEGEND_HTML + "\n\n" + f1500["readings"]["defective_qwen3vl"]["text"],
        model="PaddlePaddle/PaddleOCR-VL-1.8",
        checksum="sha256:unv-1524",
    )
    res_unv = refinalize_document(doc_unv, r_unv, apply=True)
    assert len(res_unv) == 1
    assert res_unv[0].tier == "2b_lighton_paddleocr_agree"
    assert res_unv[0].after_status == "warning"
    assert res_unv[0].dissenting_count == 1
    sc_unv = json.loads((doc_unv / "pages" / "00001.json").read_text(encoding="utf-8"))
    ev_unv = next(
        e for e in sc_unv["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert [d["reader"] for d in ev_unv["data"]["dissenting_readers"]] == [
        "header_attribution_guard"
    ]


def test_gh1524_try_existing_catches_header_shift_with_extra_chart_table(tmp_path: Path) -> None:
    """When ``_try_existing`` pairs an existing page against a reader that kept an extra chart
    table, ``matched_table_pairs`` must still catch a shifted header in the real table.
    Fails (flips to ``success``) if ``matched_table_pairs`` wiring in ``_try_existing`` is reverted.
    """
    fix_dir = Path(__file__).parent / "fixtures" / "column_attribution"
    f1500 = json.loads((fix_dir / "gh1500_qwen3vl_swapped_headers.json").read_text())

    doc_ex = _unverified_doc(
        tmp_path,
        "out_ex_1524",
        "anon-doc-ex-1524",
        f1500["readings"]["defective_qwen3vl"]["text"],
        "sha256:ex-1524",
        engine="lighton",
        provider_model="lightonai/LightOnOCR-2-1B",
    )
    r_ex = tmp_path / "r_ex_1524"
    _write_reading(
        r_ex,
        "out_ocria",
        "anon-doc-ex-1524",
        1,
        text=_CHART_LEGEND_MD + "\n\n" + f1500["readings"]["reference"]["text"],
        model="llamaindex/OCRia-1",
        checksum="sha256:ex-1524",
    )
    res_ex = refinalize_document(doc_ex, r_ex, apply=True)
    assert len(res_ex) == 1
    assert res_ex[0].outcome == "verified"
    assert res_ex[0].tier == "4_existing_agrees"
    assert res_ex[0].winner_pair == "existing+ocria"
    assert res_ex[0].after_status == "warning"
    assert res_ex[0].dissenting_count == 1
    sc_ex = json.loads((doc_ex / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_ex["audit_passed"] is False
    ev_ex = next(
        e for e in sc_ex["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert [d["reader"] for d in ev_ex["data"]["dissenting_readers"]] == [
        "header_attribution_guard"
    ]
    assert json.loads((doc_ex / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc_ex / "metadata.json").read_text())["status"] == "partial"


def test_gh1524_extra_chart_table_controls_preserve_success(tmp_path: Path) -> None:
    """Positive & safety controls for ``matched_table_pairs``:

    1. Aligned real table + extra chart table on one reader ships clean ``SUCCESS``.
    2. Split-vs-merged tables (1 combined table vs 2 split panel tables with identical
       rows/numbers) must NOT pair partial tables against a merged table — stays
       ``UNVERIFIABLE`` and ships clean ``SUCCESS`` with no false ``CONTRADICT``.
    """
    fix_dir = Path(__file__).parent / "fixtures" / "column_attribution"
    f1500 = json.loads((fix_dir / "gh1500_qwen3vl_swapped_headers.json").read_text())

    # 1. Aligned table + extra chart table on partner -> clean SUCCESS.
    doc_ok = _withheld_doc(tmp_path, "out_ctrl_ok", "anon-doc-ctrl-ok", "sha256:ctrl-ok")
    r_ok = tmp_path / "r_ctrl_ok"
    _write_reading(
        r_ok,
        "out_ocria",
        "anon-doc-ctrl-ok",
        1,
        text=f1500["readings"]["reference"]["text"],
        model="llamaindex/OCRia-1",
        checksum="sha256:ctrl-ok",
    )
    _write_reading(
        r_ok,
        "out_lighton",
        "anon-doc-ctrl-ok",
        1,
        text=_CHART_LEGEND_MD + "\n\n" + f1500["readings"]["reference"]["text"],
        model="lightonai/LightOnOCR-2-1B",
        checksum="sha256:ctrl-ok",
    )
    res_ok = refinalize_document(doc_ok, r_ok, apply=True)
    assert len(res_ok) == 1
    assert res_ok[0].after_status == "success"
    assert res_ok[0].dissenting_count == 0
    assert json.loads((doc_ok / "pages" / "00001.json").read_text())["audit_passed"] is True
    assert json.loads((doc_ok / "tables_trust.json").read_text())["untrusted_pages"] == []
    assert json.loads((doc_ok / "metadata.json").read_text())["status"] == "completed"

    # 2. Split-vs-merged table (1 table vs 2 tables with matching rows) -> UNVERIFIABLE,
    #    no false header_attribution_guard CONTRADICT.
    merged = (
        "<table>"
        "<tr><th>Series</th><th>Col A</th><th>Col B</th></tr>"
        "<tr><td>Panel A</td><td>1.1</td><td>2.2</td></tr>"
        "<tr><td>Panel B</td><td>3.3</td><td>4.4</td></tr>"
        "</table>"
    )
    split = (
        "<table>"
        "<tr><th>Series</th><th>Col A</th><th>Col B</th></tr>"
        "<tr><td>Panel A</td><td>1.1</td><td>2.2</td></tr>"
        "</table>\n\n"
        "<table>"
        "<tr><th>Series</th><th>Col A</th><th>Col B</th></tr>"
        "<tr><td>Panel B</td><td>3.3</td><td>4.4</td></tr>"
        "</table>"
    )
    doc_split = _withheld_doc(
        tmp_path, "out_ctrl_split", "anon-doc-ctrl-split", "sha256:ctrl-split"
    )
    r_split = tmp_path / "r_ctrl_split"
    _write_reading(
        r_split,
        "out_ocria",
        "anon-doc-ctrl-split",
        1,
        text=merged,
        model="llamaindex/OCRia-1",
        checksum="sha256:ctrl-split",
    )
    _write_reading(
        r_split,
        "out_lighton",
        "anon-doc-ctrl-split",
        1,
        text=split,
        model="lightonai/LightOnOCR-2-1B",
        checksum="sha256:ctrl-split",
    )
    res_split = refinalize_document(doc_split, r_split, apply=True)
    assert len(res_split) == 1
    assert res_split[0].after_status == "success"
    assert res_split[0].dissenting_count == 0
    assert json.loads((doc_split / "pages" / "00001.json").read_text())["audit_passed"] is True
    assert json.loads((doc_split / "metadata.json").read_text())["status"] == "completed"


def test_gh1524_derive_matched_table_pairs_rejects_partial_split_crossing_and_ship_extra() -> None:
    """``_derive_matched_table_pairs`` invariants:

    1. 3-vs-2 split/merge (``ship = [A, B1, B2]``, ``partner = [A, B]``) MUST return
       ``None`` instead of returning a partial subset ``[(A, A)]`` that skips ``B1``/``B2``.
    2. Crossing order (``ship = [A, B]``, ``partner = [B, A]``) MUST return ``None``
       (monotonic document order, no crossing pairs).
    3. Unmatched extra chart table on the ``ship`` side (``[chart, A]`` vs ``[A]``) MUST
       return ``None`` (unmatched chart tables allowed on the partner side ONLY).
    4. Multi-table partner-chart positive control (``ship = [A, B]``,
       ``partner = [chart, A, chart, B]``) returns ``((A, A), (B, B))``.
    """
    from socr.refinalize.table_readers import _derive_matched_table_pairs

    tbl_a = (
        "<table>"
        "<tr><th>Item</th><th>2020</th><th>2021</th></tr>"
        "<tr><td>Alpha</td><td>1.1</td><td>2.2</td></tr>"
        "</table>"
    )
    tbl_b = (
        "<table>"
        "<tr><th>Series</th><th>Col A</th><th>Col B</th></tr>"
        "<tr><td>Panel B1</td><td>3.3</td><td>4.4</td></tr>"
        "<tr><td>Panel B2</td><td>5.5</td><td>6.6</td></tr>"
        "</table>"
    )
    tbl_b1 = (
        "<table>"
        "<tr><th>Series</th><th>Col A</th><th>Col B</th></tr>"
        "<tr><td>Panel B1</td><td>3.3</td><td>4.4</td></tr>"
        "</table>"
    )
    tbl_b2 = (
        "<table>"
        "<tr><th>Series</th><th>Col A</th><th>Col B</th></tr>"
        "<tr><td>Panel B2</td><td>5.5</td><td>6.6</td></tr>"
        "</table>"
    )

    # 1. 3-vs-2 split/merge: ship=[A, B1, B2], partner=[A, B] -> None (never partial [(A, A)]).
    assert (
        _derive_matched_table_pairs(f"{tbl_a}\n\n{tbl_b1}\n\n{tbl_b2}", f"{tbl_a}\n\n{tbl_b}")
        is None
    )

    # 2. Crossing pairs: ship=[A, B], partner=[B, A] -> None (monotonic index required).
    assert _derive_matched_table_pairs(f"{tbl_a}\n\n{tbl_b}", f"{tbl_b}\n\n{tbl_a}") is None

    # 3. Numberless chart legend on the ship side goes unmatched; the numbered real
    #    table still pairs ((#1536): _bi_agree's row rule ignores numberless rows).
    assert _derive_matched_table_pairs(f"{_CHART_LEGEND_MD}\n\n{tbl_a}", tbl_a) == ((tbl_a, tbl_a),)

    # 4. Unmatched extra chart tables on partner side -> matches [(A, A), (B, B)].
    pairs = _derive_matched_table_pairs(
        f"{tbl_a}\n\n{tbl_b}",
        f"{_CHART_LEGEND_MD}\n\n{tbl_a}\n\n{_CHART_LEGEND_HTML}\n\n{tbl_b}",
    )
    assert pairs == ((tbl_a, tbl_a), (tbl_b, tbl_b))

    # 5. Unmatched NUMBERED extra table on the ship side still returns None.
    tbl_x = (
        "<table>"
        "<tr><th>Group</th><th>Val A</th><th>Val B</th></tr>"
        "<tr><td>Gamma</td><td>7.7</td><td>8.8</td></tr>"
        "</table>"
    )
    assert _derive_matched_table_pairs(f"{tbl_x}\n\n{tbl_a}", tbl_a) is None


def test_gh1536_derive_rejects_ambiguous_and_pairs_numberless_multi_table() -> None:
    """Ambiguous numeric matches are rejected, and a numberless real table does not
    make the helper return ``None`` when a partner carries an extra chart (#1536 cubic P2s).
    """
    from socr.refinalize.table_readers import _derive_matched_table_pairs

    tbl_a = (
        "<table>"
        "<tr><th>Item</th><th>2020</th><th>2021</th></tr>"
        "<tr><td>Alpha</td><td>1.1</td><td>2.2</td></tr>"
        "</table>"
    )
    tbl_dup = (
        "<table>"
        "<tr><th>ChartKey</th><th>2020</th><th>2021</th></tr>"
        "<tr><td>Alpha</td><td>1.1</td><td>2.2</td></tr>"
        "</table>"
    )
    # A chart whose numeric rows are identical to the real table's rows makes the
    # ship table match two partner tables -> ambiguous -> None.
    assert _derive_matched_table_pairs(tbl_a, f"{tbl_dup}\n\n{tbl_a}") is None

    # A numberless real (label-only) table pairs by skip, not by None, when the
    # partner carries an extra chart table.
    label_only = (
        "<table>"
        "<tr><th>Item</th><th>Note</th></tr>"
        "<tr><td>Alpha</td><td>see footnote</td></tr>"
        "</table>"
    )
    assert _derive_matched_table_pairs(
        f"{tbl_a}\n\n{label_only}",
        f"{_CHART_LEGEND_MD}\n\n{tbl_a}\n\n{label_only}",
    ) == ((tbl_a, tbl_a),)


def test_gh1536_ship_side_chart_drops_page_off_success(tmp_path: Path) -> None:
    """Ship = chart + defective table, partner = reference -> ``warning`` (fails on revert
    of the ship-side skip: without it the helper returns ``None``, the fallback abstains
    as ``UNVERIFIABLE`` and the page ships clean ``SUCCESS``).
    """
    fix_dir = Path(__file__).parent / "fixtures" / "column_attribution"
    f1500 = json.loads((fix_dir / "gh1500_qwen3vl_swapped_headers.json").read_text())
    chk = f1500["input_checksum"]
    doc = _withheld_doc(tmp_path, "out_ship_chart", f1500["doc"], chk)
    r_dir = tmp_path / "r_ship_chart"
    _write_reading(
        r_dir,
        "out_ocria",
        f1500["doc"],
        1,
        text=_CHART_LEGEND_MD + "\n\n" + f1500["readings"]["defective_qwen3vl"]["text"],
        model="llamaindex/OCRia-1",
        checksum=chk,
    )
    _write_reading(
        r_dir,
        "out_lighton",
        f1500["doc"],
        1,
        text=f1500["readings"]["reference"]["text"],
        model="lightonai/LightOnOCR-2-1B",
        checksum=chk,
    )
    res = refinalize_document(doc, r_dir, apply=True)
    assert len(res) == 1
    assert res[0].outcome == "verified"
    assert res[0].tier == "1_strict_ab"
    assert res[0].after_status == "warning"
    assert res[0].dissenting_count == 1
    sc = json.loads((doc / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["audit_passed"] is False
    ev = next(e for e in sc["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND)
    assert [d["reader"] for d in ev["data"]["dissenting_readers"]] == ["header_attribution_guard"]
    assert json.loads((doc / "tables_trust.json").read_text())["untrusted_pages"] == [1]
    assert json.loads((doc / "metadata.json").read_text())["status"] == "partial"


_TBL_B = (
    "<table>"
    "<tr><th>Series</th><th>Col A</th><th>Col B</th></tr>"
    "<tr><td>Panel B1</td><td>3.3</td><td>4.4</td></tr>"
    "<tr><td>Panel B2</td><td>5.5</td><td>6.6</td></tr>"
    "</table>"
)
_TBL_B1 = (
    "<table>"
    "<tr><th>Series</th><th>Col A</th><th>Col B</th></tr>"
    "<tr><td>Panel B1</td><td>3.3</td><td>4.4</td></tr>"
    "</table>"
)
_TBL_B2 = (
    "<table>"
    "<tr><th>Series</th><th>Col A</th><th>Col B</th></tr>"
    "<tr><td>Panel B2</td><td>5.5</td><td>6.6</td></tr>"
    "</table>"
)


def test_gh1536_split_and_crossing_invariants_at_shipping_boundary(tmp_path: Path) -> None:
    """3-vs-2 split and crossing pairs pinned at ``refinalize_document(apply=True)``:

    1. ship = [A_defective, B1, B2], partner = [A_reference, B] -> helper returns
       ``None`` -> fallback abstains (table-count UNVERIFIABLE) -> clean SUCCESS.
       (A partial ``[(A, A)]`` return would CONTRADICT A and ship WARNING instead.)
    2. ship = [A, B], partner = [B, A] (identical content, crossed) -> helper
       returns ``None`` -> fallback index-compare CONTRADICTs -> WARNING.
       (Pairing across the crossing would AGREE and ship SUCCESS instead.)
    """
    fix_dir = Path(__file__).parent / "fixtures" / "column_attribution"
    f1500 = json.loads((fix_dir / "gh1500_qwen3vl_swapped_headers.json").read_text())
    chk = f1500["input_checksum"]

    # 1. Split-vs-merged through refinalize: abstains, no false header CONTRADICT.
    doc_split = _withheld_doc(tmp_path, "out_32_refin", f1500["doc"], chk)
    r_split = tmp_path / "r_32_refin"
    _write_reading(
        r_split,
        "out_ocria",
        f1500["doc"],
        1,
        text=f1500["readings"]["defective_qwen3vl"]["text"] + "\n\n" + _TBL_B1 + "\n\n" + _TBL_B2,
        model="llamaindex/OCRia-1",
        checksum=chk,
    )
    _write_reading(
        r_split,
        "out_lighton",
        f1500["doc"],
        1,
        text=f1500["readings"]["reference"]["text"] + "\n\n" + _TBL_B,
        model="lightonai/LightOnOCR-2-1B",
        checksum=chk,
    )
    res_split = refinalize_document(doc_split, r_split, apply=True)
    assert len(res_split) == 1
    assert res_split[0].outcome == "verified"
    assert res_split[0].after_status == "success"
    assert res_split[0].dissenting_count == 0
    assert json.loads((doc_split / "pages" / "00001.json").read_text())["audit_passed"] is True
    assert json.loads((doc_split / "metadata.json").read_text())["status"] == "completed"

    # 2. Crossing order through refinalize: indexed fallback CONTRADICTs.
    doc_cross = _withheld_doc(tmp_path, "out_cross_refin", f1500["doc"], chk)
    r_cross = tmp_path / "r_cross_refin"
    _write_reading(
        r_cross,
        "out_ocria",
        f1500["doc"],
        1,
        text=f1500["readings"]["reference"]["text"] + "\n\n" + _TBL_B,
        model="llamaindex/OCRia-1",
        checksum=chk,
    )
    _write_reading(
        r_cross,
        "out_lighton",
        f1500["doc"],
        1,
        text=_TBL_B + "\n\n" + f1500["readings"]["reference"]["text"],
        model="lightonai/LightOnOCR-2-1B",
        checksum=chk,
    )
    res_cross = refinalize_document(doc_cross, r_cross, apply=True)
    assert len(res_cross) == 1
    assert res_cross[0].outcome == "verified"
    assert res_cross[0].after_status == "warning"
    assert res_cross[0].dissenting_count == 1
    sc_cross = json.loads((doc_cross / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc_cross["audit_passed"] is False
    ev_cross = next(
        e for e in sc_cross["audit_events"] if e.get("kind") == TABLE_TWO_READER_VERIFIED_KIND
    )
    assert [d["reader"] for d in ev_cross["data"]["dissenting_readers"]] == [
        "header_attribution_guard"
    ]
