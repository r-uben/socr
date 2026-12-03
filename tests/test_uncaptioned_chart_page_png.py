"""Regression tests: uncaptioned chart-skeleton pages ship a whole-page PNG while staying marked.

Hermetic: no live provider or ollama. Drives ``decide()``, real ``UnifiedPipeline.process()``
(including the chart-region lane and ``save_figures=True`` on a PDF with a drawn chart), and
``socr-refinalize-unshipped-figures`` upgrade from legacy mark-only ``CHART_SKELETON_KIND``
sidecars (including older banner wording).
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
from test_gh1187_unshipped_figure_pages import (
    _Engine,
    _Judge,
    _pdf_with_a_figure,
    _run_dir,
    _tree,
)
from test_gh1225_uncaptioned_chart_skeleton import NO_TICKS, SKELETON, _pdf_holding

from socr.core.config import EngineType, PipelineConfig
from socr.core.marks import (
    Check,
    CheckResult,
    leading_mark_blocks,
    page_unchecked_clause_mark,
)
from socr.core.providers import PROFILE_QWEN_LOCAL
from socr.core.result import FailureMode
from socr.figures.unshipped_figures import (
    CHART_SKELETON_KIND,
    CHART_SKELETON_LABEL,
    UNCAPTIONED_CROP_KIND,
    clause_records,
    decide,
)
from socr.pipeline import orchestrator as orch
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.refinalize import unshipped_figures as tool

_PAGE = [(0.0, 0.0, 612.0, 792.0)]


def _pdf_with_drawn_chart_no_caption(path: Path) -> Path:
    """Single-page PDF with an actual drawn vector bar chart and prose (no figure caption)."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    y = 600
    for _ in range(6):
        page.insert_text(
            (72, y),
            "Quarterly inflation and real activity remained near trend throughout the year. ",
            fontname="helv",
            fontsize=10,
        )
        y += 14
    shape = page.new_shape()
    shape.draw_rect(fitz.Rect(100, 120, 500, 420))
    shape.finish(color=(0, 0, 0), width=1.5)
    for i in range(8):
        x = 120 + i * 45
        shape.draw_rect(fitz.Rect(x, 400 - (i + 1) * 30, x + 30, 410))
        shape.finish(color=(0.8, 0.1, 0.1), fill=(0.8, 0.1, 0.1), width=1.5)
    shape.commit()
    doc.save(path)
    doc.close()
    return path


def _run_process(
    tmp_path: Path,
    monkeypatch,
    pdf: Path,
    name: str,
    body: str,
    *,
    save_figures: bool = False,
    force_table_signal: bool = False,
) -> tuple[dict, str, dict, Path, dict]:
    out = tmp_path / f"out-{name}"
    with monkeypatch.context() as m:
        m.setattr(_Engine, "BODY", body)
        m.setattr(orch, "get_engine", lambda engine_type: _Engine())
        m.setattr(UnifiedPipeline, "_is_chart_asset_page", lambda self, *a, **k: False)
        m.setattr(UnifiedPipeline, "_is_agentic_trusted_native", lambda self, *a, **k: False)
        if force_table_signal:
            m.setattr(UnifiedPipeline, "_page_has_tables", lambda self, *a, **k: True)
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
                save_figures=save_figures,
            )
        )
        pipe._available_engines_for_agentic = lambda: [PROFILE_QWEN_LOCAL]
        pipe._build_page_judge = lambda state: _Judge()
        pipe._resolve_crop_vlm_model = lambda: None
        pipe._resolve_judge_model = lambda *a, **k: ""
        pipe.process(pdf, output_dir=out)
    doc_dir = out / pdf.stem
    side = json.loads((doc_dir / "pages" / "00001.json").read_text(encoding="utf-8"))
    text = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    meta = json.loads((doc_dir / "metadata.json").read_text(encoding="utf-8"))
    audit_path = doc_dir / "audit_log.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    return side, text, meta, doc_dir, audit


def test_skeleton_ships_whole_page_png_without_locator_and_falls_back_cleanly() -> None:
    def boom():
        raise AssertionError("tick-skeleton branch must not call locator")

    seen_boxes: list[list] = []

    def ok_render(boxes):
        seen_boxes.append(list(boxes))
        return ["figures/unshipped_figure_p1_1.png"]

    pictured = decide(SKELETON, boom, ok_render, page_box=lambda: _PAGE)
    assert pictured is not None
    assert pictured.kind == UNCAPTIONED_CROP_KIND
    assert pictured.refs == ("figures/unshipped_figure_p1_1.png",)
    assert pictured.unlocated == (CHART_SKELETON_LABEL,)
    assert pictured.marks
    assert seen_boxes == [_PAGE]

    # Render failure falls back cleanly to mark-only CHART_SKELETON_KIND (never claims a picture).
    failed = decide(SKELETON, boom, lambda _b: [], page_box=lambda: _PAGE)
    assert failed is not None
    assert failed.kind == CHART_SKELETON_KIND
    assert failed.refs == ()
    assert failed.marks

    # Missing page_box also falls back cleanly to mark-only CHART_SKELETON_KIND.
    no_box = decide(SKELETON, boom, ok_render, page_box=None)
    assert no_box is not None
    assert no_box.kind == CHART_SKELETON_KIND
    assert no_box.refs == ()

    # When chart-region lane or --save-figures owns the page, skeleton stays mark-only
    # (no unshipped_figure_refs that would displace the owning lane's crops).
    owned = decide(
        SKELETON,
        boom,
        ok_render,
        page_box=lambda: _PAGE,
        chart_region_owns=True,
        chart_region_crops=True,
    )
    assert owned is not None
    assert owned.kind == CHART_SKELETON_KIND
    assert owned.refs == ()

    # Captioned cross-reference branch (loose caption, 0 located regions) stays mark-only:
    # must NOT attach a loose caption name to a whole-page UNCAPTIONED_CROP_KIND picture.
    xref_body = f"Chart 3 Selected yields\n\n{SKELETON}"
    xref_dec = decide(xref_body, lambda: [], ok_render, page_box=lambda: _PAGE)
    assert xref_dec is not None
    assert xref_dec.kind == CHART_SKELETON_KIND
    assert xref_dec.refs == ()


def test_process_without_owning_lane_ships_whole_page_png_and_stays_warning(
    tmp_path: Path, monkeypatch
) -> None:
    """When no other figure lane owns the page (default ``save_figures=False`` and no table
    signal), a model-read uncaptioned chart-skeleton page ships a whole-page PNG, stays WARNING
    (``figure_text=UNKNOWN``), and never restamps SUCCESS."""
    pdf = _pdf_holding(tmp_path / "fed_chart.pdf", SKELETON)
    skel_side, skel_text, skel_meta, skel_dir, _ = _run_process(
        tmp_path, monkeypatch, pdf, "skel", SKELETON, save_figures=False
    )
    plain_side, plain_text, _plain_meta, _plain_dir, _ = _run_process(
        tmp_path, monkeypatch, pdf, "plain", NO_TICKS, save_figures=False
    )

    assert skel_side["unshipped_figure_kind"] == UNCAPTIONED_CROP_KIND
    assert len(skel_side["unshipped_figure_refs"]) == 1
    ref = skel_side["unshipped_figure_refs"][0]
    assert f"]({ref})" in skel_text
    assert (skel_dir / ref).is_file(), "whole-page chart PNG must exist on disk"
    assert skel_side["status"] == "warning"
    assert skel_side["failure_mode"] == FailureMode.FIGURE_NOT_SHOWN.value
    fig_clauses = [
        c for c in skel_side["verdict"]["clauses"] if c["check"] == Check.FIGURE_TEXT.value
    ]
    assert len(fig_clauses) == 1 and fig_clauses[0]["result"] == CheckResult.UNKNOWN.value
    assert skel_meta["status"] == "partial"

    assert not plain_side.get("unshipped_figure_kind")
    assert plain_side["unshipped_figure_refs"] == []
    assert "![" not in plain_text


def test_process_does_not_displace_chart_region_lane_on_table_plus_chart_page(
    tmp_path: Path, monkeypatch
) -> None:
    """Blocker 1a: on a page with a drawn chart and a table signal, the chart-region lane owns
    the page and must ship its own ``chart_region_p1_*`` asset + ``chart_region_preserved`` event
    rather than being skipped by ``unshipped_figure_refs``."""
    pdf = _pdf_with_drawn_chart_no_caption(tmp_path / "table_chart.pdf")
    table_and_skeleton = (
        "| Series | 2001 | 2002 |\n|---|---|---|\n| GDP | 1.2 | 2.4 |\n\n" + SKELETON
    )
    side_owned, text_owned, _meta_owned, dir_owned, audit_owned = _run_process(
        tmp_path,
        monkeypatch,
        pdf,
        "owned-table",
        table_and_skeleton,
        save_figures=False,
        force_table_signal=True,
    )
    side_free, text_free, _meta_free, dir_free, _ = _run_process(
        tmp_path,
        monkeypatch,
        pdf,
        "free-no-table",
        SKELETON,
        save_figures=False,
        force_table_signal=False,
    )

    # Owned by chart-region lane: chart_region_p1_* ships, no unshipped_figure_p1_*.png.
    assert "chart_region_p1_1.png" in text_owned
    assert list((dir_owned / "figures").glob("chart_region_p1_*.png"))
    assert not list((dir_owned / "figures").glob("unshipped_figure_p1_*.png"))
    assert "unshipped_figure_p1_" not in text_owned
    assert side_owned["unshipped_figure_refs"] == []
    ev_kinds = {e.get("kind") for e in audit_owned.get("events", [])}
    assert "chart_region_preserved" in ev_kinds

    # Difference arm (no table signal): unshipped_figure whole-page PNG ships instead.
    assert "unshipped_figure_p1_1.png" in text_free
    assert list((dir_free / "figures").glob("unshipped_figure_p1_*.png"))
    assert side_free["unshipped_figure_kind"] == UNCAPTIONED_CROP_KIND


def test_process_does_not_suppress_save_figures_phase_on_drawn_chart_page(
    tmp_path: Path, monkeypatch
) -> None:
    """Blocker 1b/2: with ``save_figures=True`` on a PDF containing a real drawn chart, the
    figure phase must extract and ship its own figure asset rather than being skipped via
    ``skip_pages`` by ``unshipped_figure_refs``."""
    pdf = _pdf_with_drawn_chart_no_caption(tmp_path / "drawn_save_figs.pdf")

    side_on, text_on, _meta_on, dir_on, _ = _run_process(
        tmp_path, monkeypatch, pdf, "save-on", SKELETON, save_figures=True
    )
    side_off, text_off, _meta_off, dir_off, _ = _run_process(
        tmp_path, monkeypatch, pdf, "save-off", SKELETON, save_figures=False
    )

    # save_figures=True: ordinary figure phase ships its own figure_1_page1.png asset,
    # and NO unshipped_figure_p1_*.png is written.
    fig_pngs = list((dir_on / "figures").glob("figure_*_page1.png"))
    assert fig_pngs, f"figure phase must ship its own crop under --save-figures; text={text_on}"
    assert f"](figures/{fig_pngs[0].name})" in text_on
    assert not list((dir_on / "figures").glob("unshipped_figure_p1_*.png"))
    assert "unshipped_figure_p1_" not in text_on
    assert side_on["unshipped_figure_refs"] == []
    # Running socr-refinalize-unshipped-figures on the save_figures=True output must also
    # be a 0-change no-op (never adding unshipped_figure_p1_* beside the figure-phase asset).
    before_tool = _tree(dir_on)
    assert tool.refinalize_document(dir_on, pdf_dir=tmp_path) == []
    assert _tree(dir_on) == before_tool
    assert not list((dir_on / "figures").glob("unshipped_figure_p1_*.png"))

    # Difference arm (save_figures=False): unshipped_figure whole-page PNG ships instead.
    assert list((dir_off / "figures").glob("unshipped_figure_p1_*.png"))
    assert "unshipped_figure_p1_1.png" in text_off
    assert side_off["unshipped_figure_kind"] == UNCAPTIONED_CROP_KIND


def test_save_figures_zero_extracted_figures_live_defers_and_refinalize_upgrades(
    tmp_path: Path, monkeypatch
) -> None:
    """Medium pin (Greenbook 2004-09 p12 shape): on a ``save_figures=True`` run where the
    figure extractor finds 0 figures, the live path intentionally stays mark-only
    (``CHART_SKELETON_KIND``, ``refs=[]``) during ``_phase_agentic`` so it never suppresses
    the figure phase. Afterwards, because neither the body nor ``figure_refs`` carries a
    picture, ``socr-refinalize-unshipped-figures`` upgrades the page to ``UNCAPTIONED_CROP_KIND``
    with one whole-page PNG while keeping ``warning`` / ``partial`` (never restamping SUCCESS).
    Also pins that a sidecar carrying ``figure_refs`` with no inline markdown link is left untouched."""
    pdf = _pdf_holding(tmp_path / "no_regions_save_figs.pdf", SKELETON)
    side_live, text_live, _meta_live, dir_live, _ = _run_process(
        tmp_path, monkeypatch, pdf, "save-zero-figs", SKELETON, save_figures=True
    )

    # Live path with save_figures=True defers to the figure phase (mark-only, no PNG).
    assert side_live["unshipped_figure_kind"] == CHART_SKELETON_KIND
    assert side_live["unshipped_figure_refs"] == []
    assert not side_live.get("figure_refs")
    assert "![" not in text_live

    # Pin belt-and-braces figure_refs guard: if sidecar["figure_refs"] is non-empty even
    # without an inline markdown image in body, refinalize_page refuses to add a second PNG.
    side_with_ref = dict(side_live)
    side_with_ref["figure_refs"] = [{"figure_num": 1, "image_path": "figures/figure_1_page1.png"}]
    assert tool.refinalize_page(side_with_ref, pdf, dir_live / "figures", 3, render=False) is None

    # With 0 extracted figures, refinalize upgrades the refless CHART_SKELETON page to a
    # whole-page PNG, replaces the banner, and stays WARNING / partial.
    changes = tool.refinalize_document(dir_live, pdf_dir=tmp_path)
    assert len(changes) == 1
    assert changes[0].kind == UNCAPTIONED_CROP_KIND and changes[0].crops == 1

    frag_after = (dir_live / "pages" / "00001.md").read_text(encoding="utf-8")
    side_after = json.loads((dir_live / "pages" / "00001.json").read_text(encoding="utf-8"))
    meta_after = json.loads((dir_live / "metadata.json").read_text(encoding="utf-8"))
    pngs = list((dir_live / "figures").glob("unshipped_figure_p1_*.png"))
    assert len(pngs) == 1 and f"](figures/{pngs[0].name})" in frag_after
    assert side_after["unshipped_figure_kind"] == UNCAPTIONED_CROP_KIND
    assert side_after["status"] == "warning"
    assert meta_after["status"] == "partial"
    fig_marks = [m for m in leading_mark_blocks(frag_after, 1) if "figure_text=UNKNOWN" in m]
    assert len(fig_marks) == 1 and "picture of the full page" in fig_marks[0]


def test_refinalize_upgrades_legacy_chart_skeleton_sidecar_including_older_wording(
    tmp_path: Path,
) -> None:
    """A finished run that previously recorded mark-only ``CHART_SKELETON_KIND`` with no refs
    (even under an older banner/clause wording differing from today's ``_CLAUSE_REASON``) is
    upgraded by ``socr-refinalize-unshipped-figures`` to ``UNCAPTIONED_CROP_KIND`` with a
    whole-page PNG, replacing the stale banner and clause cleanly and idempotently."""
    pdf = _pdf_with_a_figure(tmp_path / "legacy.pdf", draw_figure=False)
    # Deliberately differ by wording from current _CLAUSE_REASON[CHART_SKELETON_KIND]
    # to pin scope/prefix-based replacement rather than brittle exact-string matching.
    old_clause = dict(clause_records(1, (CHART_SKELETON_LABEL,), CHART_SKELETON_KIND)[0])
    old_clause["reason"] = (
        "uncaptioned chart: axis ticks present; legacy wording with no picture shipped"
    )
    old_banner = page_unchecked_clause_mark(
        1, old_clause["check"], old_clause["result"], old_clause["scope"], old_clause["reason"]
    )
    unaccepted_banner = "> [page unaccepted: prior model output was unverified]"
    legacy_body = f"{unaccepted_banner}\n\n{old_banner}\n\n{SKELETON}"

    out, doc_dir = _run_dir(tmp_path, pdf, legacy_body)
    side_path = doc_dir / "pages" / "00001.json"
    side = json.loads(side_path.read_text(encoding="utf-8"))
    side.update(
        status="warning",
        failure_mode=FailureMode.FIGURE_NOT_SHOWN.value,
        unshipped_figure_kind=CHART_SKELETON_KIND,
        unshipped_figure_refs=[],
        unshipped_figure_captions=[],
        unshipped_figure_unlocated=[CHART_SKELETON_LABEL],
        verdict={"page_num": 1, "clauses": [old_clause]},
        audit_events=[
            {
                "kind": CHART_SKELETON_KIND,
                "engine": "",
                "detail": "legacy mark-only skeleton",
                "data": {
                    "captions": [],
                    "regions": 0,
                    "rendered": 0,
                    "unlocated": [CHART_SKELETON_LABEL],
                },
            }
        ],
    )
    side_path.write_text(json.dumps(side, indent=2), encoding="utf-8")
    before = _tree(out)

    dry = tool.refinalize_document(doc_dir, dry_run=True, pdf_dir=tmp_path)
    assert [c.kind for c in dry] == [UNCAPTIONED_CROP_KIND] and dry[0].crops == 1
    assert _tree(out) == before, "dry-run must write 0 bytes"

    applied = tool.refinalize_document(doc_dir, pdf_dir=tmp_path)
    assert [c.kind for c in applied] == [UNCAPTIONED_CROP_KIND] and applied[0].crops == 1

    frag = (doc_dir / "pages" / "00001.md").read_text(encoding="utf-8")
    assert unaccepted_banner in frag, "non-canonical leading banner must survive"
    assert old_banner not in frag, "superseded legacy banner must be removed"
    canonical_marks = [m for m in leading_mark_blocks(frag, 1) if "figure_text=UNKNOWN" in m]
    assert len(canonical_marks) == 1
    assert "picture of the full page" in canonical_marks[0]
    assert SKELETON in frag
    pngs = list((doc_dir / "figures").glob("*.png"))
    assert len(pngs) == 1 and f"](figures/{pngs[0].name})" in frag

    new_side = json.loads(side_path.read_text(encoding="utf-8"))
    assert new_side["unshipped_figure_kind"] == UNCAPTIONED_CROP_KIND
    assert new_side["unshipped_figure_refs"] == [f"figures/{pngs[0].name}"]
    assert new_side["status"] == "warning"
    fig_clauses = [
        c for c in new_side["verdict"]["clauses"] if c["check"] == Check.FIGURE_TEXT.value
    ]
    assert len(fig_clauses) == 1 and "picture of the full page" in fig_clauses[0]["reason"]

    after = _tree(out)
    assert tool.refinalize_document(doc_dir, pdf_dir=tmp_path) == []
    assert _tree(out) == after, "second run must change 0 bytes"
