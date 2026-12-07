"""Pure derivation of the orthogonal assemble-time page buckets and table-ladder terminals.

W4-02 (T0): moved verbatim out of ``orchestrator.py``, which re-exports every name here.
``_phase_assemble`` calls these through the facade's globals, so a test that rebinds
``orchestrator._derive_orthogonal_assemble_buckets`` still changes what a run does.

``_derive_disposition_buckets`` stays in ``orchestrator.py``: two tests parse that file for
its definition (``test_gh292_hybrid_bucket_matches_the_tag.py``,
``test_p6_stage_c_bucket_contract.py``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from socr.core.manifest import PageDisposition, PageEnding
from socr.core.result import FailureMode

if TYPE_CHECKING:
    from socr.core.state import DocumentState


#: GH-353: the two table judge ladder terminals. Local to this module,
#: deliberately not imported from ``core.manifest``'s
#: ``_LADDER_TERMINAL_FAILURE_MODES`` -- that name is private to C3's guard
#: and this predicate reads a different (pre-guard) surface, see
#: ``_table_ladder_terminal`` below.
_LADDER_TERMINAL_MODES = (
    FailureMode.TABLE_REJECTED,
    FailureMode.TABLE_UNVERIFIED,
    # P1 (owner ruling Q2): the fourth terminal. Listed FIRST-class here,
    # not folded into TABLE_REJECTED, because the bucket a page lands in is
    # what the CLI summary and the document status derivation read.
    FailureMode.TABLE_WITHHELD,
)


def _table_ladder_terminal(p) -> FailureMode | None:
    """GH-353 C2 review fix: the ladder terminal a page carries, disposition-first.

    C3's decision log (``docs/log/2026-08-30_ticket-c3.md``) contracts B1 to
    set ``PageState.table_ladder_disposition`` and rely on
    ``_apply_ladder_disposition_guard`` (``core/manifest.py``) to enforce it.
    That guard demotes only the finalized COPY it returns from
    ``_winning_page_output``/``finalized_page_outputs`` -- it deliberately
    never mutates ``best_output`` in place (the #252 round-1 rule: flipping a
    shipped attempt's ``audit_passed``/``failure_mode`` in place would make
    assemble discard the page's text). So reading only
    ``best_output.failure_mode`` here is blind to every ladder terminal
    whenever no OTHER, more specific guard already demoted the kept attempt
    -- exactly the silent-miss this ticket exists to prevent. ``PageState``
    is the durable, pre-guard signal (mirrors every other bucket in
    ``_phase_assemble``, which all read ``PageState`` flags rather than
    re-deriving from a finalized copy), so it is read FIRST here; the
    finalized-output failure_mode is kept as a belt-and-braces fallback for
    the case where the disposition attribute is unset but a more specific
    caller already stamped the terminal directly onto ``best_output``. A
    page can therefore land in exactly one bucket: when both are set, the
    disposition wins.
    """
    disposition = getattr(p, "table_ladder_disposition", None)
    if disposition in _LADDER_TERMINAL_MODES:
        return disposition
    fm = p.best_output.failure_mode if p.best_output else None
    return fm if fm in _LADDER_TERMINAL_MODES else None


def _recorded_table_ladder_verdicts(
    ps, disposition: PageDisposition | None, page_events: list[dict]
) -> tuple[str | None, str | None]:
    """``(table_ladder_disposition, table_ladder_superseded)`` for a page record.

    The ladder judges a model reading. When the page then ends on the fail-closed
    marker, that reading never ships and its verdict describes bytes that are not in
    the page: the scope3 harvest read ``table_unverified`` on dozens of marker-only
    pages, and on others a ``table_ladder_accepted`` event with no disposition, which
    it took for "table checked". On such a page the record's verdict is ``None`` (no
    table text ships) and the ladder's verdict moves to ``table_ladder_superseded``
    (``"accepted"`` when only accepted events stand), so it is kept but cannot be read
    as the page's. ``table_rejected`` and ``table_withheld`` stay where they are: both
    are true of a marker page, and both are content terminals the resume gate reads.
    ``table_unverified`` grants no resume skip, so dropping it changes no resume.
    In memory nothing changes; this is the record only.
    """
    current = getattr(ps, "table_ladder_disposition", None) if ps else None
    recorded = current.value if current is not None else None
    if disposition is None or disposition.ending is not PageEnding.FAIL_CLOSED_MARKER:
        return recorded, None
    if current in (FailureMode.TABLE_REJECTED, FailureMode.TABLE_WITHHELD):
        return recorded, None
    if recorded is not None:
        return None, recorded
    from socr.judge.table_verdict import TABLE_LADDER_ACCEPTED_KIND

    if any(ev.get("kind") == TABLE_LADDER_ACCEPTED_KIND for ev in page_events):
        return None, "accepted"
    return None, None


_ORTHOGONAL_ASSEMBLE_BUCKET_NAMES = (
    "native_only_distrust_pages",
    "value_drift_pages",
    "fabricated_ref_pages",
    "text_grid_rejected_pages",
    "chart_detection_failed_pages",
    "table_rejected_pages",
    "table_unverified_pages",
    "table_withheld_pages",
)


def _derive_orthogonal_assemble_buckets(state: DocumentState) -> dict[str, list[int]]:
    """Derive the assemble buckets that are orthogonal to page selection.

    These predicates intentionally remain based on configuration, page flags,
    events, and ladder terminals.  The helper is an observation seam only: it
    does not mutate ``state`` or invoke any extraction, chart, verifier, ladder,
    selector, reconstruction, or emission code.

    ``_phase_assemble`` supplies the current pipeline config on the private
    assemble-state context because ``native_only`` is pipeline configuration,
    not a property of ``DocumentState`` itself.  States created without that
    context use the normal ``False`` default, matching ``PipelineConfig``.
    """
    config = getattr(state, "_assemble_config", None)
    native_only = bool(getattr(config, "native_only", False))

    native_only_distrust_pages = [
        n
        for n, p in sorted(state.pages.items())
        if p.is_born_digital
        and p.native_text
        and native_only
        and getattr(p, "native_table_unverifiable", False)
        and not p.native_table_structure_failed
        and p.attempts
        and all((a.engine or "").startswith("native") for a in p.attempts)
        and not (p.best_output and p.best_output.audit_passed)
    ]
    value_drift_pages = sorted(
        {
            getattr(e, "page_num", 0)
            for e in state.events
            if getattr(e, "kind", "") == "table_value_drift_unadjudicated"
            and getattr(e, "page_num", 0)
        }
    )
    fabricated_ref_pages = sorted(
        n for n, p in state.pages.items() if getattr(p, "fabricated_image_refs", 0)
    )
    text_grid_rejected_pages = sorted(
        n for n, p in state.pages.items() if getattr(p, "text_grid_rejected", False)
    )
    chart_detection_failed_pages = sorted(
        n for n, p in state.pages.items() if getattr(p, "chart_asset_detection_failed", False)
    )
    table_rejected_pages = sorted(
        n for n, p in state.pages.items() if _table_ladder_terminal(p) == FailureMode.TABLE_REJECTED
    )
    table_unverified_pages = sorted(
        n
        for n, p in state.pages.items()
        if _table_ladder_terminal(p) == FailureMode.TABLE_UNVERIFIED
    )
    # P1: mutually exclusive with the other two by construction --
    # ``_table_ladder_terminal`` returns exactly one mode per page, and the
    # page reducer's precedence (WITHHELD > REJECTED > UNVERIFIED) decides
    # which one a mixed page carries.
    table_withheld_pages = sorted(
        n for n, p in state.pages.items() if _table_ladder_terminal(p) == FailureMode.TABLE_WITHHELD
    )

    return {
        "native_only_distrust_pages": native_only_distrust_pages,
        "value_drift_pages": value_drift_pages,
        "fabricated_ref_pages": fabricated_ref_pages,
        "text_grid_rejected_pages": text_grid_rejected_pages,
        "chart_detection_failed_pages": chart_detection_failed_pages,
        "table_rejected_pages": table_rejected_pages,
        "table_unverified_pages": table_unverified_pages,
        "table_withheld_pages": table_withheld_pages,
    }


def _shipped_blank_pages(state: DocumentState) -> list[int]:
    """Pages whose final disposition is the blank note, not detection-time ``is_blank``."""
    from socr.core.blank_page import blank_page_marker

    note = blank_page_marker()
    return [
        n
        for n, p in sorted(state.pages.items())
        if p.best_output and (p.best_output.text or "").strip() == note
    ]
