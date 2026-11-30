"""Numeric defects must invalidate layer agreement and follow shipped provenance."""

import pytest

from socr.core.manifest import BORN_DIGITAL_PROSE_RECOVERED_FLAG, page_failed_marker
from socr.core.marks import Check, CheckResult
from socr.core.result import PageOutput, PageStatus
from socr.core.state import PageState
from socr.core.verdict import (
    output_ships_native_numeric_layer,
    prior_ocr_layer_agreement,
    silent_success_clauses,
)


@pytest.mark.parametrize("failed", [False, True])
def test_defective_layer_cannot_agree_with_matching_model_read(failed):
    text = "Output fell by 0.5 percent."
    output = PageOutput(page_num=1, text=text, status=PageStatus.SUCCESS, engine="qwen")
    page = PageState(page_num=1)
    page.prior_ocr_layer_suspect = True
    page.prior_ocr_layer = True
    page.text_hidden_layer_ink_accounted = True
    page.native_text = text
    page.best_output = output
    assert prior_ocr_layer_agreement(output, page)
    if failed:
        page.native_numeric_defect_scan_failed = True
    else:
        page.native_numeric_defects = [
            {
                "code": "detached_sign_unary",
                "disposition": "unresolved",
                "locator": "1",
                "detail": "-0.5",
            }
        ]
    assert not prior_ocr_layer_agreement(output, page)


def test_model_labelled_native_floor_and_splice_are_marked_but_bare_marker_is_not():
    page = PageState(page_num=1, is_born_digital=True)
    page.native_numeric_defects = [{"code": "detached_sign_unary", "disposition": "unresolved"}]
    floor = PageOutput(
        page_num=1,
        engine="qwen",
        status=PageStatus.ERROR,
        scanned_prose_recovered=True,
        text=BORN_DIGITAL_PROSE_RECOVERED_FLAG.format(page_num=1) + "\n\nNative 0.5",
    )
    assert output_ships_native_numeric_layer(floor, page)
    assert any(
        c.check is Check.NATIVE_NUMERIC_DEFECT and c.result is CheckResult.FAIL
        for c in silent_success_clauses(floor, page)
    )
    model = PageOutput(page_num=1, engine="qwen", status=PageStatus.SUCCESS, text="model output")
    assert not output_ships_native_numeric_layer(model, page)
    page.native_text_spliced = True
    assert output_ships_native_numeric_layer(model, page)
    marker = PageOutput(
        page_num=1,
        engine="native",
        status=PageStatus.ERROR,
        text=page_failed_marker(1) + "\n\n![page](page.png)",
    )
    assert not output_ships_native_numeric_layer(marker, page)


@pytest.mark.parametrize("accepted", [True, False])
def test_equation_attachment_marks_only_real_native_splice(tmp_path, monkeypatch, accepted):
    from unittest.mock import MagicMock

    from socr.core.audit_log import AuditEvent
    from socr.core.config import PipelineConfig
    from socr.core.state import DocumentState
    from socr.math.equation_latex import EquationLatexResult, build_equation_sidecar
    from socr.pipeline.orchestrator import UnifiedPipeline

    crop = tmp_path / "equation.png"
    crop.write_bytes(b"fakepng")
    config = PipelineConfig(recover_clean_equations=True, detect_equations=True)
    pipe = UnifiedPipeline(config)
    handle = MagicMock()
    handle.path = tmp_path / "doc.pdf"
    state = DocumentState(handle=handle)
    page = PageState(page_num=1, is_born_digital=True, native_text="native .5")
    page.native_numeric_defects = [{"code": "detached_sign_unary", "disposition": "unresolved"}]
    state.pages[1] = page
    state.events.append(
        AuditEvent(
            page_num=1,
            kind="equation_region_detected",
            engine="detect_equations",
            detail="",
            data={"crop_path": str(crop), "source_text": "native .5"},
        )
    )
    output = PageOutput(page_num=1, text="corrected -0.5", status=PageStatus.SUCCESS, engine="qwen")
    block, attached = build_equation_sidecar(
        crop_path=str(crop),
        native_text="native .5",
        raw_latex="x=y",
        validation_ok=accepted,
        validation_reason="test",
    )
    result = EquationLatexResult(
        region_index=0,
        page_num=1,
        crop_path=str(crop),
        raw_latex="x=y",
        validation_ok=accepted,
        validation_reason="test",
        latex_attached=attached,
        model_id="stub",
        sidecar_block=block,
    )
    monkeypatch.setattr("socr.math.equation_latex.process_equation_region", lambda **kwargs: result)
    pipe._attach_equation_latex_sidecars(state, [output])
    assert page.native_text_spliced is not accepted
    clauses = silent_success_clauses(output, page)
    assert any(c.check is Check.NATIVE_NUMERIC_DEFECT for c in clauses) is not accepted


@pytest.mark.parametrize("with_words", [False, True])
def test_finalized_floor_provenance_matches_shipped_body(tmp_path, with_words):
    from socr.core.manifest import finalized_page_records, is_page_failed_marker
    from test_gh649_scanned_prose_recovery import _page
    from test_gh659_label_unverified_finalization import _state

    state = _state(tmp_path, page_count=1)
    page = _page(with_words=with_words)
    page.d3_floor_png_ref = "![page](page.png)"
    page.native_numeric_defects = [
        {
            "code": "detached_sign_unary",
            "disposition": "unresolved",
            "locator": "1",
            "detail": "-0.5",
        }
    ]
    state.pages[1] = page
    record = finalized_page_records(state)[0]
    output = record.output
    assert output.engine == "nougat"
    assert output.scanned_prose_recovered is with_words
    clauses = [
        c for c in silent_success_clauses(output, page) if c.check is Check.NATIVE_NUMERIC_DEFECT
    ]
    if with_words:
        assert "policy directive" in output.text
        assert "unverifiable table" in output.text
        assert clauses and clauses[0].result is CheckResult.FAIL
    else:
        assert is_page_failed_marker(output.text)
        assert "![page](page.png)" in output.text
        assert not clauses
