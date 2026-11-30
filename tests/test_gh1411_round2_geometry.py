"""Regression cases for detached signs and retained math hybrids."""

import fitz
import pytest

from socr.core.audit_log import AuditEvent
from socr.core.document import DocumentHandle
from socr.core.manifest import SelectionProvenance, finalized_page_record
from socr.core.result import FailureMode, PageOutput, PageStatus
from socr.core.state import DocumentState
from test_gh960_garbled_math import CONTROL, _e2e, _page_text, _sidecar


@pytest.mark.parametrize("split_lines", [False, True])
def test_zero_width_decimal_at_native_only_terminal(tmp_path, monkeypatch, split_lines):
    import test_gh960_garbled_math as template

    make_pdf = template._page_pdf

    def pdf_with_zero_width_dot(path, line, **kwargs):
        make_pdf(path, line, **kwargs)
        with fitz.open(path) as doc:
            page = doc[0]
            if split_lines:
                page.insert_text((105, 250), ". ", fontsize=10)
                page.insert_text((300, 300), "Separate line", fontsize=10)
                page.insert_text((105, 250), "5", fontsize=10)
            else:
                page.insert_text((105, 250), ".5", fontsize=10)
            minus_width = fitz.get_text_length("-", fontname="helv", fontsize=10)
            page.insert_text((105 - minus_width, 250), "-", fontsize=10)
            font_xref = page.get_fonts()[0][0]
            widths = [
                round(fitz.get_text_length(chr(c), fontname="helv", fontsize=1000))
                if c != 46
                else 0
                for c in range(32, 127)
            ]
            doc.xref_set_key(font_xref, "FirstChar", "32")
            doc.xref_set_key(font_xref, "LastChar", "126")
            doc.xref_set_key(font_xref, "Widths", "[" + " ".join(map(str, widths)) + "]")
            doc.saveIncr()
        with fitz.open(path) as doc:
            lines = [
                line
                for block in doc[0].get_text("rawdict")["blocks"]
                for line in block.get("lines", [])
            ]
            chars = [char for line in lines for span in line["spans"] for char in span["chars"]]
            dot = next(c for c in chars if c["c"] == "." and c["origin"][1] == 250)
            five = next(c for c in chars if c["c"] == "5" and c["origin"][1] == 250)
            assert dot["bbox"][0] == dot["bbox"][2] == five["origin"][0] == 105
            dot_line = next(
                i
                for i, line in enumerate(lines)
                if any(dot is c for s in line["spans"] for c in s["chars"])
            )
            five_line = next(
                i
                for i, line in enumerate(lines)
                if any(five is c for s in line["spans"] for c in s["chars"])
            )
            assert (dot_line != five_line) is split_lines
        return path

    monkeypatch.setattr(template, "_page_pdf", pdf_with_zero_width_dot)
    result, engine = _e2e(
        tmp_path, "zero", monkeypatch, provider=False, native_only=True, line=CONTROL
    )
    side = _sidecar(tmp_path, "zero")
    assert engine.calls == 0
    assert side["status"] != "success"
    assert side["failure_mode"] == "native_numeric_defect"
    assert "native_numeric_defect=FAIL" in _page_text(tmp_path, "zero")
    assert result.status.value != "success"


def test_existing_math_hybrid_retains_crop_and_both_clauses(tmp_path):
    path = tmp_path / "page.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((54, 72), "Native text with a numeric value.")
    doc.save(path)
    doc.close()
    state = DocumentState(handle=DocumentHandle.from_path(path))
    page = state.pages[1]
    page.is_born_digital = True
    page.native_text = "Native text with a numeric value."
    hybrid = PageOutput(
        page_num=1,
        text="Native prose\n\n![equation crop](equation.png)",
        status=PageStatus.WARNING,
        engine="native+math",
        audit_passed=False,
        failure_mode=FailureMode.AUDIT_FAILED,
    )
    page.attempts.append(hybrid)
    page.best_output = hybrid
    page.corrupt_math_hybrid = hybrid
    state.events.append(
        AuditEvent(page_num=1, kind="equation_latex_accepted", engine="qwen", detail="")
    )
    clean = finalized_page_record(state, 1)
    assert clean.selection_provenance is SelectionProvenance.CORRUPT_MATH_HYBRID
    page.native_numeric_defect_scan_failed = True
    flagged = finalized_page_record(state, 1)
    assert flagged.selection_provenance is SelectionProvenance.CORRUPT_MATH_HYBRID
    assert hybrid.text in flagged.output.text
    assert "equation_fidelity=UNKNOWN" in flagged.output.text
    assert "native_numeric_defect=UNKNOWN" in flagged.output.text
