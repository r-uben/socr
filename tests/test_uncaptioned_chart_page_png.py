"""Regression tests: uncaptioned chart-skeleton pages ship a whole-page PNG while staying marked.

Hermetic: no live provider or ollama. Drives both ``decide()``, real ``UnifiedPipeline.process()``
(including ``save_figures=True``), and ``socr-refinalize-unshipped-figures`` upgrade from legacy
mark-only ``CHART_SKELETON_KIND`` sidecars.
"""

from __future__ import annotations

import json
from pathlib import Path

from test_gh1187_unshipped_figure_pages import (
    _Engine,
    _Judge,
    _pdf_with_a_figure,
    _run_dir,
    _tree,
)
from test_gh1225_uncaptioned_chart_skeleton import NO_TICKS, SKELETON, _pdf_holding

from socr.core.config import EngineType, PipelineConfig
from socr.core.marks import Check, CheckResult, leading_marks, page_unchecked_clause_mark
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


def test_skeleton_ships_whole_page_png_without_locator_and_falls_back_on_render_failure() -> None:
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


def test_process_with_save_figures_ships_one_whole_page_png_and_stays_warning(
    tmp_path: Path, monkeypatch
) -> None:
    """With ``--save-figures`` on, a model-read uncaptioned chart-skeleton page (Fed p8 shape)
    ships exactly one whole-page PNG, stays WARNING (figure_text=UNKNOWN), and never restamps
    SUCCESS. Difference check against identical PDF with no ticks."""
    pdf = _pdf_holding(tmp_path / "fed_chart.pdf", SKELETON)

    def run_arm(name: str, body: str) -> tuple[dict, str, dict, Path]:
        out = tmp_path / f"out-{name}"
        with monkeypatch.context() as m:
            m.setattr(_Engine, "BODY", body)
            m.setattr(orch, "get_engine", lambda engine_type: _Engine())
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
                    save_figures=True,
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
        return side, text, meta, doc_dir

    skel_side, skel_text, skel_meta, skel_dir = run_arm("skel", SKELETON)
    plain_side, plain_text, _plain_meta, _plain_dir = run_arm("plain", NO_TICKS)

    assert skel_side["unshipped_figure_kind"] == UNCAPTIONED_CROP_KIND
    assert len(skel_side["unshipped_figure_refs"]) == 1
    ref = skel_side["unshipped_figure_refs"][0]
    assert f"]({ref})" in skel_text
    assert (skel_dir / ref).is_file(), "whole-page chart PNG must exist on disk"
    img_lines = [ln for ln in skel_text.splitlines() if ln.lstrip().startswith("![")]
    assert len(img_lines) == 1, f"must not duplicate image under --save-figures: {img_lines}"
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


def test_refinalize_upgrades_legacy_chart_skeleton_sidecar_cleanly(tmp_path: Path) -> None:
    """A finished run that previously recorded mark-only ``CHART_SKELETON_KIND`` with no refs
    is upgraded by ``socr-refinalize-unshipped-figures`` to ``UNCAPTIONED_CROP_KIND`` with a
    whole-page PNG, replacing the stale banner/clause cleanly and idempotently."""
    pdf = _pdf_with_a_figure(tmp_path / "legacy.pdf", draw_figure=False)
    old_clause = clause_records(1, (CHART_SKELETON_LABEL,), CHART_SKELETON_KIND)[0]
    old_banner = page_unchecked_clause_mark(
        1, old_clause["check"], old_clause["result"], old_clause["scope"], old_clause["reason"]
    )
    legacy_body = f"{old_banner}\n\n{SKELETON}"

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
    assert old_banner not in frag, "superseded 'no picture ships' banner must be removed"
    assert len(leading_marks(frag, 1)) == 1
    assert "picture of the full page" in leading_marks(frag, 1)[0]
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
