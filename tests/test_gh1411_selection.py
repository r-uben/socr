"""Numeric defect demotion preserves selected native edits across finalization."""

import fitz

from socr.core.document import DocumentHandle
from socr.core.manifest import finalized_page_record
from socr.core.result import FailureMode, PageOutput, PageStatus
from socr.core.state import DocumentState


def test_modified_native_winner_survives_repeated_finalization(tmp_path):
    path = tmp_path / "page.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((54, 72), "Native text with a numeric value.")
    doc.save(path)
    doc.close()
    state = DocumentState(handle=DocumentHandle.from_path(path))
    p = state.pages[1]
    p.is_born_digital = True
    p.native_text = "Native text with a numeric value."
    p.native_numeric_defects = [
        {
            "code": "detached_sign_unary",
            "disposition": "unresolved",
            "locator": "p1",
            "detail": "sign",
        }
    ]
    body = "Native text with corrected equation.\n\n![equation crop](equation.png)"
    winner = PageOutput(
        page_num=1,
        text=body,
        status=PageStatus.SUCCESS,
        engine="native+equations",
        audit_passed=True,
    )
    p.attempts.append(winner)
    p.best_output = winner
    first = finalized_page_record(state, 1).output
    assert first.status is PageStatus.WARNING
    assert first.failure_mode is FailureMode.NATIVE_NUMERIC_DEFECT
    assert first.audit_passed
    assert body in first.text
    assert first.text.count("native_numeric_defect=FAIL") == 1
    p.best_output = first
    second = finalized_page_record(state, 1).output
    assert body in second.text
    assert second.text.count("native_numeric_defect=FAIL") == 1
    assert second.status is PageStatus.WARNING
    assert second.failure_mode is FailureMode.NATIVE_NUMERIC_DEFECT
