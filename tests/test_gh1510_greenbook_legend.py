"""GH-1510: the greenbook p.89 ``CPI`` / ``Core*`` legend must never ship clean.

``fed-meetings-2007-09-18-greenbook-part2`` p.89 (``IV-22 Japan``) carries a
born-digital chart whose legend labels (``CPI``, ``Core*``) live inside a
``chart_region_bboxes`` box. Three holes shipped it as clean ``SUCCESS`` with
``audit_passed: true``:

1. ``engine_is_model_reading`` did not know the legacy refinalize labels
   (``lighton``/``ocria``/``paddleocr``), so ``socr-refinalize-own-text``
   skipped refinalized model-read pages entirely.
2. ``text_layer_words`` ignored words shorter than 4 letters, so a dropped
   ``CPI`` (3 letters) passed vacuously whenever no figure picture shipped.
3. ``socr-refinalize-tables`` copied the failure-marker page's pass trace
   verbatim (``text_layer_words: NOT_RUN`` -- "this page ships socr's failure
   marker") onto the model reading that replaced it, and stamped clean
   SUCCESS on chart-skeleton bodies that ship no picture.

These pins drive the real shipping boundaries (``process()``, the three
offline refinalize tools) and fail on the pre-fix code.
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

from socr.core.result import FailureMode, PageOutput, PageStatus

_TITLE = "Consumer Price Inflation"
_BODY_LINE = "The estimated effect of the policy change on output is reported above, 4.2."


def _greenbook_chart_pdf(path: Path) -> Path:
    """One born-digital page: prose around a line chart whose legend labels are
    ``CPI`` and ``Core*``, drawn inside the axis frame. No tables.

    The chart is a thick BLACK polyline: chart-region clustering boxes it (the
    thick-stroke mark), but the figure locator -- coloured-fill-or-thick-stroke
    with a neutral-colour carve-out -- does not locate it, so no lane in the
    live run ships a picture of it. That is the greenbook state the P0 ran on:
    the legend lived only in the layer, and the shipped reading owed it."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 72), _TITLE, fontname="helv", fontsize=11)
    for k in range(6):
        page.insert_text((72, 460 + k * 14), _BODY_LINE, fontname="helv", fontsize=10)
    page.insert_text((110, 130), "CPI", fontname="helv", fontsize=10)
    page.insert_text((110, 146), "Core*", fontname="helv", fontsize=10)
    page.insert_text((480, 146), "1998", fontname="helv", fontsize=10)
    page.insert_text((480, 162), "2006", fontname="helv", fontsize=10)
    shape = page.new_shape()
    shape.draw_rect(fitz.Rect(100, 120, 500, 420))
    shape.finish(color=(0, 0, 0), width=1)
    pts = [
        (120, 380),
        (170, 340),
        (220, 360),
        (270, 280),
        (320, 300),
        (370, 220),
        (420, 250),
        (470, 180),
    ]
    shape.draw_polyline([fitz.Point(x, y) for x, y in pts])
    shape.finish(color=(0, 0, 0), width=2.5)
    shape.commit()
    doc.save(path)
    doc.close()
    return path


def _shipped(*, keep_cpi: bool, keep_core: bool) -> str:
    """What the stub model reads: the page's own words, minus the dropped labels.

    The axis years are NOT shipped as loose numbers: they live inside the chart
    box, so their digits are the figure's own (compared by the figure checks,
    not as body numbers) -- a reading that printed them bare would dispute the
    layer's numbers instead of the legend."""
    lines = [_TITLE, *([_BODY_LINE] * 6)]
    if keep_cpi:
        lines.append("CPI")
    if keep_core:
        lines.append("Core*")
    return "\n".join(lines)


class _Reader:
    """The stub model reading. ``BODY`` is the one thing each arm changes."""

    name = "qwen"
    BODY = ""

    def is_available(self) -> bool:
        return True

    def process_pages(self, pdf_path, page_nums, config, dpi, subprocess_timeout=None, **_kw):
        return [
            PageOutput(page_num=n, text=self.BODY, status=PageStatus.SUCCESS, engine="qwen")
            for n in page_nums
        ]


class _Judge:
    def assess(self, output, provider):
        from socr.pipeline.agentic import AcceptDecision

        return AcceptDecision(accept=True, reason="")


def _process(tmp_path: Path, monkeypatch, *, body: str, ladder: bool, reads: list[int]) -> dict:
    """The real ``process()`` on the chart page. Hermetic: engine, judge and
    ladder stubbed; engines pinned (CLAUDE.md, CI has no provider)."""
    from socr.core.config import EngineType, PipelineConfig
    from socr.core.providers import PROFILE_QWEN_LOCAL
    from socr.pipeline import orchestrator as orch
    from socr.pipeline.orchestrator import UnifiedPipeline

    pdf = _greenbook_chart_pdf(tmp_path / "p89.pdf")
    out = tmp_path / "out"

    class _TrackingReader(_Reader):
        def process_pages(self, pdf_path, page_nums, config, dpi, subprocess_timeout=None, **_kw):
            reads.extend(page_nums)
            return _Reader.process_pages(
                self, pdf_path, page_nums, config, dpi, subprocess_timeout=subprocess_timeout
            )

    with monkeypatch.context() as m:
        m.setattr(orch, "get_engine", lambda engine_type: _TrackingReader())
        _Reader.BODY = body
        m.setattr(UnifiedPipeline, "_is_chart_asset_page", lambda self, *a, **k: False)
        m.setattr(UnifiedPipeline, "_is_agentic_trusted_native", lambda self, *a, **k: False)
        pipe = UnifiedPipeline(
            PipelineConfig(
                agentic=True,
                quiet=True,
                primary_engine=EngineType.QWEN,
                local_engine=EngineType.QWEN,
                enabled_engines=[EngineType.QWEN],
                native_first=True,
                write_manifest=False,
                judge_backend="heuristic",
                dual_pass_tables=False,
                detect_equations=False,
                save_figures=False,
            )
        )
        pipe._available_engines_for_agentic = lambda: [PROFILE_QWEN_LOCAL] if ladder else []
        pipe._build_page_judge = lambda state: _Judge()
        pipe._resolve_crop_vlm_model = lambda: None
        pipe._resolve_judge_model = lambda *a, **k: ""
        pipe.process(pdf, output_dir=out)
    sidecar = json.loads(next(iter(out.rglob("pages/00001.json"))).read_text())
    text = next(iter(out.rglob("pages/00001.md"))).read_text()
    return {"sidecar": sidecar, "text": text, "out": out}


@pytest.mark.parametrize(
    ("body", "expected_missing"),
    [
        pytest.param(_shipped(keep_cpi=True, keep_core=True), (), id="keeper"),
        pytest.param(_shipped(keep_cpi=False, keep_core=True), ("cpi",), id="cpi-alone"),
        pytest.param(_shipped(keep_cpi=False, keep_core=False), ("core", "cpi"), id="both"),
    ],
)
@pytest.mark.parametrize("ladder", [True, False], ids=["provider", "no provider"])
def test_chart_legend_dropped_by_the_model_never_ships_clean(
    tmp_path: Path, monkeypatch, *, body: str, expected_missing: tuple[str, ...], ladder: bool
) -> None:
    """The live pin (a difference, CLAUDE.md): CPI/Core* sit inside
    chart_region_bboxes in the page's own layer and no lane ships a picture of
    the chart. With a provider the model reads the page, so dropping the legend
    must demote to WARNING (words_missing_from_page) naming the dropped labels
    -- never clean SUCCESS / audit_passed=True. Without one nothing reads, and
    the arms ship identically (the native text carries its own words)."""
    reads: list[int] = []
    got = _process(tmp_path, monkeypatch, body=body, ladder=ladder, reads=reads)
    sc = got["sidecar"]
    if not ladder:
        assert not reads, "fixture premise: with no provider nothing reads the page"
        assert (sc["status"], sc["failure_mode"], sc["audit_passed"]) == (
            PageStatus.SUCCESS.value,
            FailureMode.NONE.value,
            True,
        )
        return
    assert 1 in reads, "fixture premise: with a provider the model reads the page"
    # No lane ships a picture of the chart: the figure words were owed, not excused.
    assert "![" not in got["text"]
    if not expected_missing:
        assert (sc["status"], sc["failure_mode"], sc["audit_passed"]) == (
            PageStatus.SUCCESS.value,
            FailureMode.NONE.value,
            True,
        )
        return
    assert sc["status"] != PageStatus.SUCCESS.value
    assert sc["audit_passed"] is False
    assert sc["failure_mode"] == FailureMode.WORDS_MISSING_FROM_PAGE.value
    assert (sc.get("text_layer_words") or {}).get("missing") == len(expected_missing)
    clause = next(
        c
        for c in (sc.get("verdict") or {}).get("clauses") or []
        if c["check"] == "text_layer_words"
    )
    for word in expected_missing:
        assert word in clause["reason"], (expected_missing, clause)


def test_engine_is_model_reading_recognises_legacy_refinalize_labels() -> None:
    """Fix 1 at the unit seam: the labels the Nov-28 refinalize run wrote are
    model readings, so the offline tools never skip such a page."""
    from socr.core.layer_checks import engine_is_model_reading

    for label in ("lighton", "ocria", "paddleocr"):
        assert engine_is_model_reading(label) is True, label
    assert engine_is_model_reading("native") is False
    assert engine_is_model_reading("") is False


def _own_text_doc(tmp_path: Path, *, body: str) -> Path:
    """A finished one-page doc shipping *body* (a ``lighton`` reading) beside the
    chart PDF its layer is checked against."""
    from ocr_output_contract import safe_checksum

    pdf = _greenbook_chart_pdf(tmp_path / "p89.pdf")
    doc_dir = tmp_path / "out89" / "greenbook"
    (doc_dir / "pages").mkdir(parents=True)
    win = {
        "page_num": 1,
        "text": body,
        "status": "success",
        "engine": "lighton",
        "failure_mode": "none",
        "audit_passed": True,
    }
    sidecar = {
        "page_num": 1,
        "terminal": True,
        "status": "success",
        "failure_mode": "none",
        "audit_passed": True,
        "engine": "lighton",
        "input_checksum": safe_checksum(pdf),
        "figure_refs": [],
        "verdict": {"page_num": 1, "clauses": []},
        "winning_output": win,
        "audit_events": [],
    }
    (doc_dir / "pages" / "00001.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    (doc_dir / "pages" / "00001.md").write_text(body, encoding="utf-8")
    (doc_dir / "greenbook.md").write_text(f"## Page 1\n\n{body}\n", encoding="utf-8")
    (doc_dir / "metadata.json").write_text(
        json.dumps(
            {
                "version": "1",
                "key": pdf.name,
                "status": "completed",
                "checksum": safe_checksum(pdf),
                "pages": 1,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (doc_dir / "audit_log.json").write_text(
        json.dumps({"pdf_filename": pdf.name, "event_count": 0, "counts": {}, "events": []}),
        encoding="utf-8",
    )
    return doc_dir


def test_own_text_refinalize_never_skips_a_lighton_page(tmp_path: Path) -> None:
    """The refinalize pin: a sidecar stamped ``engine: "lighton"`` that drops
    CPI/Core* must be re-checked (not skipped) and demoted to WARNING naming the
    dropped labels. Pre-fix, the tool skipped it and the clean SUCCESS stood."""
    from socr.refinalize import own_text

    doc_dir = _own_text_doc(tmp_path, body=_shipped(keep_cpi=False, keep_core=False))
    changes = own_text.refinalize_document(doc_dir, tmp_path)
    assert changes, "the lighton page was skipped (engine_is_model_reading said no)"
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    assert sc["status"] == "warning"
    assert sc["audit_passed"] is False
    assert sc["failure_mode"] == FailureMode.WORDS_MISSING_FROM_PAGE.value


def test_tables_refinalize_does_not_carry_the_failure_marker_trace(tmp_path: Path) -> None:
    """The stale-trace pin: replacing a ``structure_class_ladder_exhausted``
    failure-marker page must not leave the old page's ``text_layer_words:
    NOT_RUN`` ("this page ships socr's failure marker") on the sidecar."""
    from test_refinalize_tables import _make_finished_doc, _write_reading

    from socr.core.layer_checks import FAILED_MARKER_REASON
    from socr.refinalize.tables import refinalize_document

    doc_name = "fed-meetings-2007-09-18-greenbook-part2"
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text=(
            "[page 1 failed: unverifiable table — see image]\n\n"
            "![Failed table page 1](figures/failed_table_p1.png)"
        ),
        status="error",
        failure_mode="structure_class_ladder_exhausted",
        clauses=[
            {
                "check": "table_structure",
                "result": "FAIL",
                "scope": "table",
                "reason": "withheld",
            }
        ],
        audit_events=[
            {
                "page_num": 1,
                "kind": "structure_class_ladder_exhausted_floor",
                "data": {},
            }
        ],
        trust_reasons=["structure_class_ladder_exhausted_floor"],
    )
    side_path = doc_dir / "pages" / "00001.json"
    side = json.loads(side_path.read_text(encoding="utf-8"))
    side["checks"] = [
        {
            "check": "text_layer_words",
            "result": "NOT_RUN",
            "scope": "page",
            "reason": FAILED_MARKER_REASON,
        },
        {
            "check": "text_layer_numbers",
            "result": "NOT_RUN",
            "scope": "page",
            "reason": FAILED_MARKER_REASON,
        },
    ]
    side_path.write_text(json.dumps(side, indent=2), encoding="utf-8")

    readings_dir = tmp_path / "readings"
    swapped = (
        "| Fund Type | 2000 | 2001 | May | Assets June | July^e |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -28.9 | 4,434 |\n"
    )
    correct = (
        "| Fund Type | 2000 | 2001 | May | July^e | Assets June |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -28.9 | 4,434 |\n"
    )
    assert correct != swapped, "the header swap did not happen (stale source text)"
    _write_reading(
        readings_dir,
        "out_qwen3vl",
        doc_name,
        1,
        text=swapped,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    _write_reading(
        readings_dir,
        "out_paddleocr",
        doc_name,
        1,
        text=correct,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )

    res = refinalize_document(doc_dir, readings_dir, apply=True)
    assert len(res) == 1 and res[0].outcome == "verified"
    sc = json.loads(side_path.read_text(encoding="utf-8"))
    stale = [e for e in (sc.get("checks") or []) if e.get("reason") == FAILED_MARKER_REASON]
    assert stale == [], f"stale failure-marker checks left behind: {stale}"


def test_tables_refinalize_demotes_a_chart_skeleton_with_no_picture(tmp_path: Path) -> None:
    """The chart-preservation pin: replacing a failure-marker page with a model
    body that carries a chart axis (an evenly spaced run of years) and ships no
    picture must NOT ship clean SUCCESS -- the chart's values are unread by
    anything, so the page ships WARNING (figure_not_shown) with the
    chart-skeleton mark, and no stale failure-marker trace."""
    from test_refinalize_tables import _make_finished_doc, _write_reading

    from socr.figures.unshipped_figures import CHART_SKELETON_KIND
    from socr.refinalize.tables import refinalize_document

    doc_name = "fed-meetings-2007-09-18-greenbook-part2"
    # A plain verified table (lighton winner, so the qwen demotion does not
    # apply) -- with the bare axis line in one arm only: the one difference.
    table = (
        "| Fund Type | 2000 | 2001 | May | Assets June | July^e |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -28.9 | 4,434 |\n"
    )
    arms: dict[str, dict] = {}
    for name, body in (("plain", table), ("axis", table + "\n1996 1998 2000 2002 2004\n")):
        sub = tmp_path / f"out_{name}"
        doc = _make_finished_doc(
            sub,
            doc_name,
            page_text=(
                "[page 1 failed: unverifiable table — see image]\n\n"
                "![Failed table page 1](figures/failed_table_p1.png)"
            ),
            status="error",
            failure_mode="structure_class_ladder_exhausted",
            clauses=[
                {
                    "check": "table_structure",
                    "result": "FAIL",
                    "scope": "table",
                    "reason": "withheld",
                }
            ],
            audit_events=[
                {
                    "page_num": 1,
                    "kind": "structure_class_ladder_exhausted_floor",
                    "data": {},
                }
            ],
            trust_reasons=["structure_class_ladder_exhausted_floor"],
        )
        readings_dir = tmp_path / f"r_{name}"
        _write_reading(readings_dir, "out_lighton", doc_name, 1, text=body, model="lighton-2")
        _write_reading(
            readings_dir,
            "out_paddleocr",
            doc_name,
            1,
            text=body,
            model="PaddlePaddle/PaddleOCR-VL-1.8",
        )
        res = refinalize_document(doc, readings_dir, apply=True)
        assert len(res) == 1 and res[0].outcome == "verified"
        arms[name] = json.loads((doc / "pages" / "00001.json").read_text(encoding="utf-8"))

    plain, axis = arms["plain"], arms["axis"]
    # Without the axis the verified table ships clean (fixture premise).
    assert (plain["status"], plain["failure_mode"], plain["audit_passed"]) == (
        "success",
        "none",
        True,
    )
    # With it, the same page demotes to the chart-skeleton mark.
    assert (axis["status"], axis["audit_passed"]) == ("warning", False)
    assert axis["failure_mode"] == FailureMode.FIGURE_NOT_SHOWN.value
    assert axis["unshipped_figure_kind"] == CHART_SKELETON_KIND
    assert any(
        c.get("check") == "figure_text" for c in (axis.get("verdict") or {}).get("clauses") or []
    )


def test_qwen_winner_emits_one_header_clause_per_table(tmp_path: Path) -> None:
    """#1506 item 3 pin: a multi-table ``qwen3vl`` winner distrusts EVERY
    table's headers (``table:1`` and ``table:2``), not only the first."""
    from test_refinalize_tables import _make_finished_doc, _write_reading

    from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
    from socr.core.finalization import QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL
    from socr.refinalize.tables import refinalize_document

    doc_name = "fed-meetings-2002-08-13-greenbook-part2"
    doc_dir = _make_finished_doc(
        tmp_path / "out",
        doc_name,
        page_text=(
            "[page 1 failed: unverifiable table — see image]\n\n"
            "![Failed table page 1](figures/failed_table_p1.png)"
        ),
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
        audit_events=[{"page_num": 1, "kind": "table_ladder_withheld", "data": {"table_id": "t0"}}],
        trust_reasons=["table_ladder_withheld"],
    )
    swapped = (
        "| Fund Type | 2000 | 2001 | May | Assets June | July^e |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -28.9 | 4,434 |\n"
        "\n"
        "| Bond Type | 2000 | 2001 | May | June | July^e |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Bond Funds | -4.1 | 7.1 | 11.7 | 29.9 | 1,004 |\n"
    )
    correct = (
        "| Fund Type | 2000 | 2001 | May | July^e | Assets June |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Total Long-Term Funds | 19.1 | 10.6 | 17.8 | -28.9 | 4,434 |\n"
        "\n"
        "| Bond Type | 2000 | 2001 | May | July^e | June |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| Bond Funds | -4.1 | 7.1 | 11.7 | 29.9 | 1,004 |\n"
    )
    assert correct != swapped, "the header swap did not happen (stale source text)"
    readings_dir = tmp_path / "readings"
    _write_reading(
        readings_dir,
        "out_qwen3vl",
        doc_name,
        1,
        text=swapped,
        model="Qwen/Qwen3-VL-30B-A3B-Instruct",
    )
    _write_reading(
        readings_dir,
        "out_paddleocr",
        doc_name,
        1,
        text=correct,
        model="PaddlePaddle/PaddleOCR-VL-1.8",
    )

    res = refinalize_document(doc_dir, readings_dir, apply=True)
    assert len(res) == 1 and res[0].outcome == "verified"
    sc = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    scopes = sorted(
        c["scope"]
        for c in (sc.get("verdict") or {}).get("clauses") or []
        if c.get("check") == "table_structure"
        and c.get("reason") == QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL
    )
    assert scopes == ["table:1", "table:2"], scopes
    assert any(e.get("kind") == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND for e in sc["audit_events"])
