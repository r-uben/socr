"""Page disposition contract: how a page ended and why.

Split out of ``socr.core.manifest`` (W3-02), which re-exports every name here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from socr.core.page_predicates import SelectionProvenance
from socr.core.pass_trace import TraceEntry
from socr.core.result import PageOutput
from socr.core.verdict import PageVerdict


class PageEnding(str, Enum):
    """Normalized ending vocabulary for what actually ships on a page.

    DEMOTED_NATIVE is the panel-approved temporary deviation from the
    three-ending ruling. Exit criterion: enumerate corpus pages by
    needs_ocr_enhancement, chart_asset_render_failed, text_grid_rejected,
    and residual native-table-defect trigger; hand-check each trigger's
    fidelity; assign each trigger independently to N or F in a later ticket.
    """

    NATIVE_PROSE = "native_prose"
    MODEL_OUTPUT = "model_output"
    FAIL_CLOSED_MARKER = "fail_closed_marker"
    #: DEMOTED_NATIVE is the panel-approved temporary deviation from the
    #: three-ending ruling. Exit criterion: enumerate corpus pages by
    #: needs_ocr_enhancement, chart_asset_render_failed, text_grid_rejected,
    #: and residual native-table-defect trigger; hand-check each trigger's
    #: fidelity; assign each trigger independently to N or F in a later ticket.
    DEMOTED_NATIVE = "demoted_native"


class PagePrimaryReason(str, Enum):
    """Normalized primary cause vocabulary explaining why a page received its ending."""

    CORRUPT_MATH_HYBRID = "corrupt_math_hybrid"
    ACCEPTED_OUTPUT = "accepted_output"
    SCANNED_TABLE_UNVERIFIABLE = "scanned_table_unverifiable"
    NATIVE_TABLE_UNVERIFIABLE = "native_table_unverifiable"
    ROTATED_NATIVE_TEXT_SHREDDED = "rotated_native_text_shredded"
    #: #1027: a scan whose only native text is an invisible OCR layer, and no model
    #: reading was accepted: fail-closed marker plus page image.
    INVISIBLE_SCAN_UNREAD = "invisible_scan_unread"
    #: #1156: a scan whose text layer is an EARLIER OCR run, with no independent reading
    #: of the page to check it against: fail-closed marker plus page image. The layer
    #: itself is retained in the sidecar, unshipped.
    PRIOR_OCR_LAYER_UNREAD = "prior_ocr_layer_unread"
    #: #1156 Part B: the same page kind, when the layer READS: its prose ships, every
    #: number in it withheld, under its mark, with the page image.
    PRIOR_OCR_LAYER_MASKED = "prior_ocr_layer_masked"
    NATIVE_TABLE_DISTRUST = "native_table_distrust"
    STRUCTURE_CLASS = "structure_class"
    DEMOTED_NATIVE_RECOVERY_EXHAUSTION = "demoted_native_recovery_exhaustion"
    CLEAN_NATIVE_PROSE = "clean_native_prose"
    WHOLE_DOCUMENT_SECTION = "whole_document_section"
    UNACCEPTED_OUTPUT_KEPT = "unaccepted_output_kept"
    NO_USABLE_OUTPUT = "no_usable_output"
    INVALID_TABLE_EMISSION = "invalid_table_emission"
    #: P1 (owner ruling Q2): the page shipped a fail-closed marker in place of a
    #: table because the readers rejected it and a blind cell transcription read
    #: different tokens out of the same cells (a blind MISMATCH, not merely a
    #: guard that could not clear it -- see GH-575).
    #: Distinct from SHIPPED_FAILURE_MARKER, which means socr cannot attribute
    #: the marker it is looking at; here it can, exactly.
    TABLE_JUDGE_WITHHELD = "table_judge_withheld"
    #: The shipped bytes are a recognised failure marker that selection did not
    #: account for. The page shipped no content, and socr will not name a cause it
    #: cannot read off the bytes.
    SHIPPED_FAILURE_MARKER = "shipped_failure_marker"


@dataclass(frozen=True)
class PageDisposition:
    """Public, finalization-aware page outcome (ending + normalized primary cause)."""

    ending: PageEnding
    primary_reason: PagePrimaryReason

    def to_dict(self) -> dict[str, str]:
        return {
            "ending": self.ending.value,
            "primary_reason": self.primary_reason.value,
        }

    @classmethod
    def from_dict(cls, d: dict) -> PageDisposition:
        ending_val = d["ending"]
        ending = PageEnding(ending_val) if isinstance(ending_val, str) else ending_val
        reason_val = d["primary_reason"]
        reason = PagePrimaryReason(reason_val) if isinstance(reason_val, str) else reason_val
        return cls(ending=ending, primary_reason=reason)


_PROVENANCE_TO_DISPOSITION: dict[SelectionProvenance, PageDisposition] = {
    SelectionProvenance.CORRUPT_MATH_HYBRID: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.CORRUPT_MATH_HYBRID
    ),
    SelectionProvenance.PASSING_BEST_OUTPUT: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.ACCEPTED_OUTPUT
    ),
    SelectionProvenance.UNVERIFIABLE_TABLE_SCANNED: PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.SCANNED_TABLE_UNVERIFIABLE
    ),
    SelectionProvenance.UNVERIFIABLE_TABLE_MODEL_KEPT: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.NATIVE_TABLE_UNVERIFIABLE
    ),
    SelectionProvenance.UNVERIFIABLE_TABLE_NATIVE: PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.NATIVE_TABLE_UNVERIFIABLE
    ),
    SelectionProvenance.ROTATED_TEXT_SHREDDED: PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.ROTATED_NATIVE_TEXT_SHREDDED
    ),
    SelectionProvenance.INVISIBLE_SCAN_UNREAD: PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.INVISIBLE_SCAN_UNREAD
    ),
    #: #1156: the same ending as #1027 -- the marker and the page image, nothing of the
    #: layer -- under its own reason, because the operator action differs: these pages
    #: have readable prose waiting in the sidecar for Part B to recover.
    SelectionProvenance.PRIOR_OCR_LAYER_UNREAD: PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.PRIOR_OCR_LAYER_UNREAD
    ),
    #: #1156 Part B: the layer's own prose ships (so the ending is native, demoted), its
    #: numbers withheld and the original retained in the sidecar.
    SelectionProvenance.PRIOR_OCR_LAYER_MASKED: PageDisposition(
        PageEnding.DEMOTED_NATIVE, PagePrimaryReason.PRIOR_OCR_LAYER_MASKED
    ),
    SelectionProvenance.FLAGGED_MODEL_KEPT: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.NATIVE_TABLE_DISTRUST
    ),
    SelectionProvenance.STRUCTURE_CLASS_GRID_CORROBORATED: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.STRUCTURE_CLASS
    ),
    SelectionProvenance.STRUCTURE_CLASS_GRID_PASSING: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.STRUCTURE_CLASS
    ),
    SelectionProvenance.STRUCTURE_CLASS_GRID_FLAGGED: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.STRUCTURE_CLASS
    ),
    # #713 round 2: the same public disposition as the fresh credentialed
    # ending, deliberately -- it is the same page, shipped again from the ledger.
    SelectionProvenance.STRUCTURE_CLASS_JUDGE_TIMEOUT_RESTORED: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.STRUCTURE_CLASS
    ),
    SelectionProvenance.STRUCTURE_CLASS_JUDGE_TIMEOUT_CREDENTIALED: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.STRUCTURE_CLASS
    ),
    SelectionProvenance.STRUCTURE_CLASS_FLOOR: PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.STRUCTURE_CLASS
    ),
    # #713: the SAME public disposition as the ordinary floor, deliberately.
    # The floor's document-level surfacing (the failed-page list, the
    # ``structure_class_floor_pages`` bucket, the tables-trust entry, the
    # AUDIT_FAILED contribution) is keyed on this pair, and a timed-out floor is
    # every bit as fail-closed as a refused one -- moving it out of that bucket
    # would DELETE surfacing in the name of adding some. The new fact rides on
    # the page's own ``failure_mode`` and on this provenance tag, both of which
    # assemble reads to emit the timeout-specific event and CLI line.
    SelectionProvenance.STRUCTURE_CLASS_PAGE_JUDGE_TIMEOUT_FLOOR: PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.STRUCTURE_CLASS
    ),
    # #714 round 2: same reasoning as #713's entry directly above -- the public
    # disposition stays the floor's, so every existing document-level surfacing
    # keyed on this pair keeps counting this page, and the new fact rides on the
    # page's ``failure_mode`` and this provenance tag.
    SelectionProvenance.STRUCTURE_CLASS_TEXT_TABLE_FLOOR: PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.STRUCTURE_CLASS
    ),
    SelectionProvenance.GLYPH_SHORT_MODEL_KEPT: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.UNACCEPTED_OUTPUT_KEPT
    ),
    SelectionProvenance.JUDGE_REJECTED_MODEL_KEPT: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.UNACCEPTED_OUTPUT_KEPT
    ),
    SelectionProvenance.NATIVE_FALLBACK: PageDisposition(
        PageEnding.DEMOTED_NATIVE, PagePrimaryReason.DEMOTED_NATIVE_RECOVERY_EXHAUSTION
    ),
    # #1004: same public disposition as NATIVE_FALLBACK (native demoted); the new fact
    # rides on the page's ``failure_mode`` and this provenance tag.
    SelectionProvenance.NATIVE_UNTRUSTED_JUDGE_TIMEOUT: PageDisposition(
        PageEnding.DEMOTED_NATIVE, PagePrimaryReason.DEMOTED_NATIVE_RECOVERY_EXHAUSTION
    ),
    SelectionProvenance.NATIVE_CLEAN: PageDisposition(
        PageEnding.NATIVE_PROSE, PagePrimaryReason.CLEAN_NATIVE_PROSE
    ),
    SelectionProvenance.WHOLE_DOC_SECTION: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.WHOLE_DOCUMENT_SECTION
    ),
    SelectionProvenance.BEST_OUTPUT_UNVERIFIED: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.UNACCEPTED_OUTPUT_KEPT
    ),
    SelectionProvenance.BEST_ATTEMPT_FLAGGED: PageDisposition(
        PageEnding.MODEL_OUTPUT, PagePrimaryReason.UNACCEPTED_OUTPUT_KEPT
    ),
    SelectionProvenance.NO_TEXT_MARKER: PageDisposition(
        PageEnding.FAIL_CLOSED_MARKER, PagePrimaryReason.NO_USABLE_OUTPUT
    ),
}


def provenance_to_disposition(provenance: SelectionProvenance) -> PageDisposition:
    """Total mapping from every private selection provenance member to its base PageDisposition."""
    return _PROVENANCE_TO_DISPOSITION[provenance]


@dataclass(frozen=True)
class _FinalizedPageRecord:
    """Authoritative per-page outcome combining output, disposition, and selection provenance."""

    output: PageOutput
    disposition: PageDisposition
    selection_provenance: SelectionProvenance
    #: #1145: why this page is not CHECKED, and the marks that say so. ``None`` only on
    #: records built outside the seam; the seam always sets it.
    verdict: PageVerdict | None = None
    #: #1183: the page's pass trace (``core.pass_trace``): every check's own outcome, PASS
    #: included. A record, never an input: nothing reads it to decide a status, a mode or a byte
    #: of the ``.md``. ``None`` only on records built outside the seam.
    checks: tuple[TraceEntry, ...] | None = None


FinalizedPageRecord = _FinalizedPageRecord
