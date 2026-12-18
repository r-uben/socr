"""GH-95: consumer-visible table distrust (tables_trust.json + doc-level note).

The complaint: dual-pass detects untrusted tables and records them in
``audit_log.json``, but the assembled markdown looks clean and ``metadata.json``
named exactly one page on a run where 19 carried table flags. These tests pin the
derivation, the top-level summary a consumer gates on, and the guarantee that a
clean run produces nothing.

Hermetic: everything here is a pure derivation over ``AuditEvent`` objects. No
engine, no provider ladder, no ollama - so no need to patch
``_available_engines_for_agentic``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import fitz

from socr.core.audit_log import AuditEvent
from socr.core.config import PipelineConfig
from socr.core.result import PageOutput, PageStatus
from socr.core.tables_trust import (
    RESOLVING_KINDS,
    TABLE_DISTRUST_KINDS,
    TRUST_NOTE_PREFIX,
    WHOLE_PAGE_RESOLVING_KINDS,
    build_tables_trust,
    trust_note,
)
from socr.pipeline.orchestrator import UnifiedPipeline
from socr.tables.reconcile import PATCH_ELIGIBLE_NOTE


def _flagged(page: int, note: str | None = None) -> AuditEvent:
    return AuditEvent(
        page_num=page,
        kind="dualpass_flagged",
        engine="qwen",
        detail=f"table 0: mismatch on p{page}",
        data={"note": note} if note else {},
    )


# ----------------------------------------------------------------------
# Derivation
# ----------------------------------------------------------------------


def test_clean_run_yields_an_empty_index_and_no_note():
    """Prose-only pages stay unmarked - the issue's second acceptance clause."""
    events = [
        AuditEvent(page_num=1, kind="native_fallback"),
        AuditEvent(page_num=2, kind="native_table_verifier_exact_pass"),
        AuditEvent(page_num=3, kind="figure_cap_reached"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.pages == {}
    assert trust.untrusted_pages == []
    assert trust.flag_count == 0
    assert trust.summary_line() == ""
    assert trust_note(trust) is None


def test_a_resolved_disagreement_is_not_distrust():
    """A patched table ships corrected, so it must not be flagged as untrusted."""
    events = [
        AuditEvent(page_num=7, kind="dualpass_patched"),
        AuditEvent(page_num=8, kind="table_header_repair"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.pages == {}


def test_page_failed_alone_does_not_enter_the_table_index():
    """page_failed is not table-specific and is already surfaced elsewhere."""
    trust = build_tables_trust("doc.pdf", [AuditEvent(page_num=46, kind="page_failed")])

    assert trust.pages == {}


def test_a_failed_closed_table_page_is_still_captured():
    """Page 46 of the reference run carried table_region_unverifiable too."""
    events = [
        AuditEvent(page_num=46, kind="page_failed"),
        AuditEvent(page_num=46, kind="table_region_unverifiable"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [46]
    assert trust.pages[46].reasons == ["table_region_unverifiable"]


def test_multiple_reasons_on_one_page_collapse_to_one_entry():
    events = [
        _flagged(13),
        AuditEvent(page_num=13, kind="native_table_verifier_warn"),
        AuditEvent(page_num=13, kind="value_guard_row_count_warning"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [13]
    assert trust.flag_count == 3  # flags count events, not pages
    assert trust.pages[13].to_dict()["reasons"] == [
        "dualpass_flagged",
        "native_table_verifier_warn",
        "value_guard_row_count_warning",
    ]


def test_patch_eligibility_is_read_from_the_named_constant():
    """Not parsed out of prose - the note is a shared constant."""
    trust = build_tables_trust("doc.pdf", [_flagged(13, PATCH_ELIGIBLE_NOTE)])

    assert trust.pages[13].patch_eligible is True
    assert trust.to_dict()["patch_eligible_pages"] == [13]


def test_a_non_patchable_flag_is_not_marked_eligible():
    trust = build_tables_trust(
        "doc.pdf",
        [_flagged(13, "crop reading malformed or column count differs — not patched")],
    )

    assert trust.pages[13].patch_eligible is False
    assert trust.to_dict()["patch_eligible_pages"] == []


def test_repetition_truncation_counts_as_distrust():
    """GH-97's event belongs in the trust index: the table was altered."""
    trust = build_tables_trust(
        "doc.pdf", [AuditEvent(page_num=62, kind="table_row_repetition_truncated")]
    )

    assert trust.untrusted_pages == [62]


# ----------------------------------------------------------------------
# The consumer contract: gate on top-level keys, not by walking pages
# ----------------------------------------------------------------------


def test_top_level_summary_is_enough_to_gate_on():
    events = [_flagged(13, PATCH_ELIGIBLE_NOTE), _flagged(51), _flagged(51)]

    payload = build_tables_trust("efo.pdf", events).to_dict()

    assert payload["pdf_filename"] == "efo.pdf"
    assert payload["untrusted_page_count"] == 2
    assert payload["untrusted_pages"] == [13, 51]
    assert payload["table_flags_n"] == 3
    assert payload["counts_by_kind"] == {"dualpass_flagged": 3}
    assert payload["patch_eligible_pages"] == [13]


def test_sidecar_is_json_serialisable_with_string_page_keys():
    payload = build_tables_trust("doc.pdf", [_flagged(13)]).to_dict()

    round_tripped = json.loads(json.dumps(payload))

    assert "13" in round_tripped["pages"]
    assert round_tripped["pages"]["13"]["flagged"] is True


def test_saved_sidecar_matches_the_built_payload(tmp_path):
    trust = build_tables_trust("doc.pdf", [_flagged(13), _flagged(46)])
    path = tmp_path / "nested" / "tables_trust.json"

    trust.save(path)

    assert json.loads(path.read_text(encoding="utf-8")) == trust.to_dict()


# ----------------------------------------------------------------------
# Document-level note
# ----------------------------------------------------------------------


def test_doc_level_note_reports_counts_and_points_at_the_sidecar():
    note = trust_note(build_tables_trust("doc.pdf", [_flagged(13), _flagged(46)]))

    assert note is not None
    assert note.startswith(TRUST_NOTE_PREFIX)
    assert "2 page(s)" in note
    assert "tables_trust.json" in note


def _trust_note_pipe() -> UnifiedPipeline:
    pipe = object.__new__(UnifiedPipeline)
    pipe.config = PipelineConfig()
    return pipe


def test_orchestrator_note_helper_derives_from_state_events():
    state = SimpleNamespace(handle=SimpleNamespace(filename="doc.pdf"), events=[_flagged(13)])

    note = _trust_note_pipe()._tables_trust_note(state)

    assert note is not None
    assert "1 page(s)" in note


def test_orchestrator_note_helper_is_none_on_a_clean_state():
    state = SimpleNamespace(handle=SimpleNamespace(filename="doc.pdf"), events=[])

    assert _trust_note_pipe()._tables_trust_note(state) is None


def test_orchestrator_note_helper_survives_a_malformed_state():
    """Non-fatal: a note that cannot be derived must not fail the run."""

    class _Broken:
        @property
        def events(self):
            raise RuntimeError("boom")

    assert _trust_note_pipe()._tables_trust_note(_Broken()) is None


# ----------------------------------------------------------------------
# Taxonomy sanity: the kinds we claim to watch must be kinds the code emits
# ----------------------------------------------------------------------


def test_watched_kinds_are_real_emitted_kinds():
    """Guards against a typo silently disabling a distrust signal.

    Three documented exceptions:
      - ``dualpass_flagged`` is built as f"dualpass_{action}" with
        action="flagged", so it is not a literal anywhere in the source.
      - ``table_row_repetition_truncated`` is emitted by GH-97, which ships on its
        own branch. Watching it here is forward-compatible (an unemitted kind
        simply never matches) and avoids a follow-up edit once #97 merges.
      - ``table_ladder_rejected`` / ``table_ladder_unverified`` (GH-353) are
        registered by TICKET-B2 ahead of TICKET-B1 (the gate), which is what
        actually emits them.
    """
    import pathlib
    import re

    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "socr"
    literals = set()
    for path in src.rglob("*.py"):
        # #262: ``[a-z_]+`` could not see a kind with a DIGIT in its name
        # (``d3_floor_model_table_kept``), so a real, emitted kind read as
        # "never emitted anywhere" and the guard fired on its own blind spot.
        # Widened, never relaxed: the assertion below is unchanged.
        literals.update(re.findall(r'kind="([a-z0-9_]+)"', path.read_text(encoding="utf-8")))

    dynamic = {"dualpass_flagged"}
    # GH-1468 / W5-01: retired Stage-1 inline D0 table-crop kinds are retained
    # in TABLE_DISTRUST_KINDS so historical sidecars produced before W5-01
    # still surface as untrusted on replay and Stage-2 refinalize.
    retired_d0 = {
        "dualpass_crop_timeout",
        "dualpass_crop_failed",
        "table_crop_repair_unverifiable",
    }
    # GH-97 ships on its own branch. Listing it here is forward-compatible in both
    # directions: before that merge the kind is never emitted (and simply never
    # matches an event), after it the kind becomes a literal and drops out of
    # ``literals`` subtraction harmlessly. Deliberately NOT a tripwire that fails
    # once #97 lands - a stale comment is cheaper than a red build on main.
    # GH-353 TICKET-B2: the ladder terminals are registered ahead of B1 (the
    # gate), which is the ticket that actually emits ``AuditEvent(kind=...)``
    # for them. Same forward-compatible shape as ``table_row_repetition_truncated``.
    pending = {
        "table_row_repetition_truncated",
        "table_ladder_rejected",
        "table_ladder_unverified",
        # P1 (owner ruling Q2): emitted by the gate through the shared
        # ``TABLE_LADDER_WITHHELD_KIND`` constant, exactly like the two
        # terminals above, so it is not a ``kind="..."`` literal in the source.
        "table_ladder_withheld",
        # #1267: emitted by ``UnifiedPipeline._run_row_binding_check`` through a local ``kind``
        # chosen from the shared ``TABLE_ROW_BINDING_*_KIND`` constants, like the per-cell kinds.
        "table_row_binding_contradicted",
        "table_row_binding_unverifiable",
        # GH-609 round 3: emitted by
        # ``UnifiedPipeline._record_unresolved_binding_boundary`` through the
        # shared ``TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND`` constant, same
        # shape as the ladder terminals above.
        "table_binding_boundary_unresolved",
        # #625: emitted by ``_phase_assemble``'s ditto retire-then-readd block
        # through the shared ``DITTO_UNRESOLVED_KIND`` constant, same shape as
        # the ladder terminals above.
        "table_ditto_unresolved",
        "native_cell_check_contradicted",
        "native_cell_check_ambiguous",
        "native_cell_check_skipped",
        # GH-1500: emitted via ``QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND`` constant
        # in ``socr.core.finalization._append_qwen3vl_table_header_event``.
        "qwen3vl_table_header_unverified",
    }
    unknown = TABLE_DISTRUST_KINDS - literals - dynamic - retired_d0 - pending

    assert unknown == set(), f"watched kinds never emitted anywhere: {sorted(unknown)}"


def test_doc_level_note_is_bounded_regardless_of_document_size():
    """The reference run flagged 20 of 20 table pages; the field must not grow
    with the page count."""
    many = [_flagged(n) for n in range(1, 201)]

    note = trust_note(build_tables_trust("doc.pdf", many))

    assert note is not None
    assert len(note) < 100
    assert "200 page(s)" in note


def test_doc_level_note_is_well_formed_prose():
    """Regression: the note read "untrusted tables on page(s) 4 page(s), 11 flag(s)".

    TRUST_NOTE_PREFIX ended in "on page(s)" from when the note enumerated pages;
    switching it to counts left the stale fragment behind. Only a live run
    surfaced it, because every earlier test asserted on substrings rather than
    the whole string.
    """
    note = trust_note(build_tables_trust("doc.pdf", [_flagged(1), _flagged(2)]))

    assert note == "untrusted tables on 2 page(s), 2 flag(s) (see tables_trust.json)"
    assert "page(s) 2 page(s)" not in note


def test_an_accepted_escalation_clears_the_page_from_the_index():
    """GH-96: distrust recorded against text the pipeline has since replaced.

    On the reference run a page was taken from 39.1% to 100.0% by escalation and
    still listed as untrusted, so a consumer gating on the sidecar would keep
    steering away from a page that is now perfect.

    The resolving event is emitted AFTER the distrust events it resolves, so it
    cannot be handled by ordering alone.
    """
    events = [
        _flagged(1),
        AuditEvent(page_num=1, kind="native_table_verifier_warn"),
        AuditEvent(page_num=1, kind="table_escalation_accepted"),
        _flagged(2),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [2], "the resolved page must leave the index"
    assert trust.to_dict()["resolved_by_escalation"] == [1]


def test_a_rejected_escalation_leaves_the_page_untrusted():
    """The suspect table still ships, so the distrust stands."""
    events = [_flagged(1), AuditEvent(page_num=1, kind="table_escalation_rejected")]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [1]
    assert trust.to_dict()["resolved_by_escalation"] == []


# ----------------------------------------------------------------------
# #123 TICKET-C1: not-scorable pages and unexplained lanes surface too
# ----------------------------------------------------------------------


def test_a_not_scorable_page_is_visible_at_the_document_level():
    """B1's grid gate used to make a page (e.g. OBR p54) disappear silently.

    It previously reported a loud, wrong 0.0%; now it must appear on the
    document-level trust surface instead of vanishing without a trace.
    """
    events = [
        AuditEvent(
            page_num=54,
            kind="table_not_scorable",
            detail=(
                "native text layer parsed 5 row(s) that do not form a grid; "
                "not scorable against ground truth"
            ),
        )
    ]

    trust = build_tables_trust("obr_efo_2022_11.pdf", events)
    payload = trust.to_dict()

    assert trust.untrusted_pages == [54]
    assert payload["counts_by_kind"] == {"table_not_scorable": 1}
    assert "table_not_scorable" in payload["pages"]["54"]["reasons"]


def test_unexplained_lanes_are_a_named_distrust_kind():
    trust = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(
                page_num=13,
                kind="table_unexplained_lanes",
                detail="1 native lane(s) carry values in matched rows but map to no emitted column",
                data={"unexplained_lanes": 1},
            )
        ],
    )

    assert trust.untrusted_pages == [13]
    assert "table_unexplained_lanes" in TABLE_DISTRUST_KINDS


# ----------------------------------------------------------------------
# GH-151 TICKET-B1 review: a structural-gate page is not silently trusted
# ----------------------------------------------------------------------


def test_structural_gate_failure_is_a_named_distrust_kind():
    """B1's structural gate (ragged / detached-label grid) demotes the shipped
    page to WARNING/audit_passed=False; the trust file must agree, not still
    call the page trusted while the audit log says its table structure
    failed.

    Load-bearing: removing ``table_structure_failed`` from
    ``TABLE_DISTRUST_KINDS`` (as it was before this fix) makes this fail,
    because ``build_tables_trust`` would then silently drop the event.
    """
    trust = build_tables_trust(
        "doc.pdf",
        [
            AuditEvent(
                page_num=26,
                kind="table_structure_failed",
                engine="native",
                detail=(
                    "native table grid structurally defective (ragged widths "
                    "and/or a detached label row); the native attempt is "
                    "demoted to flagged WARNING and can no longer pass as a "
                    "trusted native page (a non-native winner, if any, is "
                    "unaffected)"
                ),
            )
        ],
    )
    payload = trust.to_dict()

    assert trust.untrusted_pages == [26]
    assert "table_structure_failed" in TABLE_DISTRUST_KINDS
    assert "table_structure_failed" in payload["pages"]["26"]["reasons"]


# ----------------------------------------------------------------------
# #123 TICKET-C2: the same events must surface with no escalation lane
# ----------------------------------------------------------------------


def test_a_not_scorable_page_surfaces_with_no_escalation_provider(tmp_path):
    """C1's surfacing lived entirely inside `_table_page_needs_escalation`, only
    reached from `_escalate_table_page` — which never runs unless a non-local
    provider is configured. socr is local-first by design, so a local-only run
    (no cloud provider, --strict-local, or a cost cap) must not lose this
    signal. This drives the escalation-independent call site directly: no
    provider is passed anywhere.

    GH-655 TICKET-E2: this fixture is two lines of numeric prose, not a table —
    the same shape the census measured over-flagging every prose page of a
    transcript (3/3). `has_tables=True` alone (the lane-cooccupancy heuristic)
    is no longer enough to emit `table_not_scorable`; the independent
    region-detector count must also be positive. With it left at the default
    (0, no detected table), no event fires — see
    `test_the_same_page_surfaces_once_a_table_is_actually_detected` below for
    the pinned difference when a table IS detected.
    """
    doc = fitz.open()
    pg = doc.new_page()
    y = 200.0
    for label, value in [("November", "2022"), ("CP", "749")]:
        pg.insert_text((60.0, y), label, fontsize=9)
        pg.insert_text((300.0, y), value, fontsize=9)
        y += 18.0
    pg.draw_line(fitz.Point(50, 190), fitz.Point(470, 190))
    pg.draw_line(fitz.Point(50, y), fitz.Point(470, y))
    path = tmp_path / "prose.pdf"
    doc.save(path)
    doc.close()

    pipe = object.__new__(UnifiedPipeline)
    pipe.config = PipelineConfig()
    state = SimpleNamespace(events=[], handle=SimpleNamespace(path=path))
    ps = SimpleNamespace(has_tables=True, detected_table_count=0)
    bo = PageOutput(page_num=1, text="some text", status=PageStatus.SUCCESS, engine="qwen")

    pipe._surface_table_scoring(state, 1, ps, bo)

    assert state.events == []

    trust = build_tables_trust("obr_efo_2022_11.pdf", state.events)
    payload = trust.to_dict()
    assert trust.untrusted_pages == []
    assert payload["pages"] == {}


def test_the_same_page_surfaces_once_a_table_is_actually_detected(tmp_path):
    """GH-655 TICKET-E2: pins the difference against the test above.

    Identical fixture and call, changing only `detected_table_count` from 0 to
    1 — the independent region detector actually found a table on this page.
    The event must still fire in that case; scoping the emitter must not
    suppress a real not-scorable table, only the false-positive prose case.
    """
    doc = fitz.open()
    pg = doc.new_page()
    y = 200.0
    for label, value in [("November", "2022"), ("CP", "749")]:
        pg.insert_text((60.0, y), label, fontsize=9)
        pg.insert_text((300.0, y), value, fontsize=9)
        y += 18.0
    pg.draw_line(fitz.Point(50, 190), fitz.Point(470, 190))
    pg.draw_line(fitz.Point(50, y), fitz.Point(470, y))
    path = tmp_path / "prose.pdf"
    doc.save(path)
    doc.close()

    pipe = object.__new__(UnifiedPipeline)
    pipe.config = PipelineConfig()
    state = SimpleNamespace(events=[], handle=SimpleNamespace(path=path))
    ps = SimpleNamespace(has_tables=True, detected_table_count=1)
    bo = PageOutput(page_num=1, text="some text", status=PageStatus.SUCCESS, engine="qwen")

    pipe._surface_table_scoring(state, 1, ps, bo)

    assert [e.kind for e in state.events] == ["table_not_scorable"]

    trust = build_tables_trust("obr_efo_2022_11.pdf", state.events)
    payload = trust.to_dict()
    assert trust.untrusted_pages == [1]
    assert "table_not_scorable" in payload["pages"]["1"]["reasons"]


# ----------------------------------------------------------------------
# GH-353 TICKET-B2: table-scoped ladder events
# ----------------------------------------------------------------------


def _ladder_event(
    page: int, kind: str, table_id: str, detail: str = "", **extra_data
) -> AuditEvent:
    return AuditEvent(
        page_num=page, kind=kind, detail=detail, data={"table_id": table_id, **extra_data}
    )


def test_one_pass_and_one_fail_the_fail_survives_the_pass():
    """The bug this ticket fixes: page-number-only resolution let one table's
    PASS erase another table's REJECTED. A table-scoped resolve must not."""
    events = [
        _ladder_event(5, "table_ladder_accepted", table_id="0"),
        _ladder_event(5, "table_ladder_rejected", table_id="1", detail="WRONG_BINDING on row 3"),
    ]

    trust = build_tables_trust("doc.pdf", events)
    payload = trust.to_dict()

    assert trust.untrusted_pages == [5]
    assert "table_ladder_rejected" in payload["pages"]["5"]["reasons"]
    assert trust.resolved_pages == [], "a per-table resolve must not clear the page"


def test_one_pass_and_one_unverified_the_unverified_survives_the_pass():
    events = [
        _ladder_event(9, "table_ladder_accepted", table_id="0"),
        _ladder_event(9, "table_ladder_unverified", table_id="1"),
    ]

    trust = build_tables_trust("doc.pdf", events)
    payload = trust.to_dict()

    assert trust.untrusted_pages == [9]
    assert "table_ladder_unverified" in payload["pages"]["9"]["reasons"]
    assert trust.resolved_pages == []


def test_a_table_scoped_accept_still_resolves_its_own_table():
    """A table that WAS previously flagged and is later accepted by the ladder,
    with a matching table id, must leave the trust index -- table-scoped
    resolution still resolves, it just no longer over-resolves the page."""
    events = [
        _ladder_event(5, "table_ladder_rejected", table_id="0"),
        _ladder_event(5, "table_ladder_accepted", table_id="0"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == []


def test_a_page_wide_ladder_accept_with_no_table_id_is_a_no_op():
    """Reviewer repro (6543c1c review): a table-scoped REJECTED for one table
    must not be silently erased by a page-wide accept (no ``table_id``) for a
    DIFFERENT table. Unlike ``table_escalation_accepted``, a
    ``table_ladder_accepted`` with no ``table_id`` clears nothing -- treating
    every ``RESOLVING_KINDS`` member the same in the no-table_id branch made
    B1's discipline (always attach table_id) load-bearing for correctness
    with no contract enforcing it. Fail closed: no-op, not erase.
    """
    events = [
        _ladder_event(5, "table_ladder_rejected", table_id="1", detail="WRONG_BINDING row 3"),
        AuditEvent(page_num=5, kind="table_ladder_accepted"),  # no table_id
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [5], "a no-table_id accept must not clear a different table"
    assert "table_ladder_rejected" in trust.to_dict()["pages"]["5"]["reasons"]
    assert trust.resolved_pages == []


def test_native_cell_distrust_survives_table_escalation_accepted():
    """Native per-cell flags must not be erased by a later page-wide escalation accept."""
    events = [
        AuditEvent(page_num=3, kind="native_cell_check_ambiguous", data={"table_id": "1"}),
        AuditEvent(page_num=3, kind="table_escalation_accepted"),
    ]
    trust = build_tables_trust("doc.pdf", events)
    assert trust.untrusted_pages == []
    assert 3 in trust.advisory_native_cell_pages
    detail = trust.to_dict()["native_cell_advisory"]["pages_detail"]["3"]
    assert "native_cell_check_ambiguous" in detail["reasons"]


def test_table_escalation_accepted_keeps_its_legacy_whole_page_clear():
    """``table_escalation_accepted`` is the one kind allowed to clear a whole
    page with no ``table_id`` -- it is the only kind with a real emit site
    that never carries one, and was always page-wide by design (GH-96).
    Regression guard for the fix above: the allowlist must not also silence
    this legacy behavior.
    """
    events = [
        _flagged(7),
        AuditEvent(page_num=7, kind="table_escalation_accepted"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == []
    assert trust.resolved_pages == [7]


def test_all_three_ladder_terminals_are_registered():
    assert "table_ladder_rejected" in TABLE_DISTRUST_KINDS
    assert "table_ladder_unverified" in TABLE_DISTRUST_KINDS
    assert "table_ladder_accepted" not in TABLE_DISTRUST_KINDS, (
        "accept is a resolving event, not a distrust signal"
    )


def test_terminal_wording_falls_back_when_the_event_carries_no_detail():
    """A gate that forgets to pass ``detail`` still gets readable prose, not a
    bare kind token. REJECTED has one fixed, never-retryable sentence."""
    events = [_ladder_event(3, "table_ladder_rejected", table_id="0", detail="")]

    trust = build_tables_trust("doc.pdf", events)

    detail_text = " ".join(trust.pages[3].details)
    assert "not retryable" in detail_text


def test_unverified_fallback_reads_the_events_own_latch_not_a_fixed_string():
    """GH-581 cold review round 7, finding 1. UNVERIFIED has no single fixed
    sentence -- "infra problem, retryable on resume" is exactly the false
    promise this ticket removes everywhere else, and the empty-detail floor
    must not reintroduce it. Paired difference: two otherwise-identical
    empty-detail events, differing only in ``data["latched"]``."""
    events_latched = [
        _ladder_event(
            4,
            "table_ladder_unverified",
            table_id="0",
            detail="",
            cause="rung_unavailable",
            latched=True,
        )
    ]
    trust_latched = build_tables_trust("doc.pdf", events_latched)
    detail_latched = " ".join(trust_latched.pages[4].details)
    assert "retryable on resume" in detail_latched

    events_unlatched = [
        _ladder_event(
            5,
            "table_ladder_unverified",
            table_id="0",
            detail="",
            cause="rung_not_accepted",
            latched=False,
        )
    ]
    trust_unlatched = build_tables_trust("doc.pdf", events_unlatched)
    detail_unlatched = " ".join(trust_unlatched.pages[5].details)
    assert "retryable" not in detail_unlatched

    # A legacy event with NEITHER field at all: neutral wording, no retry claim.
    events_legacy = [_ladder_event(6, "table_ladder_unverified", table_id="0", detail="")]
    trust_legacy = build_tables_trust("doc.pdf", events_legacy)
    detail_legacy = " ".join(trust_legacy.pages[6].details)
    assert "retryable" not in detail_legacy


def test_ladder_kinds_match_judge_table_verdict():
    """Drift guard: the literal strings duplicated here (to avoid a core ->
    judge import, see the comment in ``core/tables_trust.py``) must match the
    owned contract in ``socr.judge.table_verdict`` exactly."""
    from socr.judge.table_verdict import (
        TABLE_LADDER_ACCEPTED_KIND,
        TABLE_LADDER_EVENT_KINDS,
        TABLE_LADDER_REJECTED_KIND,
        TABLE_LADDER_UNVERIFIED_KIND,
        TABLE_LADDER_WITHHELD_KIND,
    )

    assert TABLE_LADDER_ACCEPTED_KIND == "table_ladder_accepted"
    assert TABLE_LADDER_REJECTED_KIND == "table_ladder_rejected"
    assert TABLE_LADDER_UNVERIFIED_KIND == "table_ladder_unverified"
    # P1 (owner ruling Q2, 2026-09-03): widened from three terminals to four,
    # deliberately. The drift guard's job is to catch a terminal added by
    # accident; this one is added by ruling and recorded in
    # docs/log/2026-09-03_p1-ladder-flip.md.
    assert TABLE_LADDER_WITHHELD_KIND == "table_ladder_withheld"
    assert TABLE_LADDER_EVENT_KINDS == {
        "table_ladder_accepted",
        "table_ladder_rejected",
        "table_ladder_unverified",
        "table_ladder_withheld",
    }
    assert TABLE_LADDER_ACCEPTED_KIND in RESOLVING_KINDS
    assert TABLE_LADDER_ACCEPTED_KIND not in WHOLE_PAGE_RESOLVING_KINDS, (
        "table_ladder_accepted must stay table-scoped-only; no whole-page opt-in"
    )
    assert TABLE_LADDER_REJECTED_KIND in TABLE_DISTRUST_KINDS
    assert TABLE_LADDER_UNVERIFIED_KIND in TABLE_DISTRUST_KINDS


# ---------------------------------------------------------------------------
# GH-609 round 3 (Astra P1): the binder's boundary-unresolved signal must
# reach tables_trust.json, and must NOT be cleared by a later ladder
# acceptance of the same table -- a guard accepting the table's content does
# not put back a word the geometry predicate excluded.
# ---------------------------------------------------------------------------


def test_boundary_unresolved_is_a_distrust_kind_and_carries_the_word_detail():
    from socr.judge.table_verdict import TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND

    events = [
        _ladder_event(
            5,
            TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
            table_id="0",
            detail=(
                "table 0: 1 boundary word(s) rejected by region membership "
                "but not confidently external"
            ),
            words=[{"text": "0.51", "bbox": [390.0, 100.0, 440.0, 110.0]}],
        ),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [5]
    page = trust.to_dict()["pages"]["5"]
    assert TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND in page["reasons"]
    assert any("boundary word" in d for d in page["details"])


def test_boundary_unresolved_survives_a_later_ladder_accept_on_the_same_table():
    """The named requirement: a ``table_ladder_accepted`` for the SAME
    table_id resolves the ladder's content verdict but must NOT clear the
    boundary-unresolved signal -- the excluded word is still excluded."""
    from socr.judge.table_verdict import TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND

    events = [
        _ladder_event(5, TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND, table_id="0"),
        _ladder_event(5, "table_ladder_accepted", table_id="0"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [5], "an accepted ladder must not clear the boundary signal"
    assert TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND in trust.to_dict()["pages"]["5"]["reasons"]


def test_boundary_unresolved_survives_table_escalation_accepted_too():
    """The whole-page legacy resolver must not clear it either -- same rule,
    the page-wide escalation accept resolves content, not coverage."""
    from socr.judge.table_verdict import TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND

    events = [
        AuditEvent(page_num=7, kind=TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND, data={"table_id": "0"}),
        AuditEvent(page_num=7, kind="table_escalation_accepted"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [7]


def test_an_ordinary_distrust_kind_alongside_it_still_gets_cleared_normally():
    """Regression control: making the new kind non-resolvable must not make
    every OTHER distrust kind on the same table non-resolvable too."""
    events = [
        _ladder_event(5, "table_ladder_rejected", table_id="0"),
        _ladder_event(5, "table_ladder_accepted", table_id="0"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [], "the ordinary distrust kind must still resolve as before"


# ---------------------------------------------------------------------------
# GH-609 round 4 (Astra P2): the only evidence that clears
# TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND is a matching, word-keyed
# TABLE_BINDING_BOUNDARY_RESOLVED_KIND event -- never a generic ACCEPTED
# (already pinned above) and never merely an absent current unresolved event.
# ---------------------------------------------------------------------------

_BOUNDARY_WORD = {"text": "0.51", "bbox": [390.0, 100.0, 440.0, 110.0]}
_OTHER_WORD = {"text": "1.23", "bbox": [0.0, 0.0, 1.0, 1.0]}


def _boundary_event(page: int, kind: str, table_id: str, words: list) -> AuditEvent:
    return AuditEvent(page_num=page, kind=kind, data={"table_id": table_id, "words": words})


def test_a_matching_resolution_event_clears_the_boundary_signal():
    from socr.judge.table_verdict import (
        TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
        TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
    )

    events = [
        _boundary_event(5, TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND, "0", [_BOUNDARY_WORD]),
        _boundary_event(5, TABLE_BINDING_BOUNDARY_RESOLVED_KIND, "0", [_BOUNDARY_WORD]),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [], "the matching word-keyed resolution must clear the table"


def test_a_resolution_event_for_a_different_word_does_not_clear_it():
    """The resolution must name the SAME word -- a resolution for a
    different word on the same table is not evidence about this one."""
    from socr.judge.table_verdict import (
        TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
        TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
    )

    events = [
        _boundary_event(5, TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND, "0", [_BOUNDARY_WORD]),
        _boundary_event(5, TABLE_BINDING_BOUNDARY_RESOLVED_KIND, "0", [_OTHER_WORD]),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [5]


def test_a_resolution_for_another_table_does_not_clear_this_one():
    """A clean binding / resolution on a DIFFERENT table_id on the same page
    must not clear this table's boundary distrust."""
    from socr.judge.table_verdict import (
        TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
        TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
    )

    events = [
        _boundary_event(5, TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND, "0", [_BOUNDARY_WORD]),
        _boundary_event(5, TABLE_BINDING_BOUNDARY_RESOLVED_KIND, "1", [_BOUNDARY_WORD]),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [5]
    assert "table_binding_boundary_unresolved" in trust.to_dict()["pages"]["5"]["reasons"]


def test_a_new_unresolved_word_reopens_distrust_after_an_earlier_word_resolved():
    """A table that resolves word A but later reports word B unresolved must
    stay distrusted -- ``unresolved <= resolved`` per table, not "some
    resolution event exists for this table_id"."""
    from socr.judge.table_verdict import (
        TABLE_BINDING_BOUNDARY_RESOLVED_KIND,
        TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND,
    )

    events = [
        _boundary_event(5, TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND, "0", [_BOUNDARY_WORD]),
        _boundary_event(5, TABLE_BINDING_BOUNDARY_RESOLVED_KIND, "0", [_BOUNDARY_WORD]),
        _boundary_event(5, TABLE_BINDING_BOUNDARY_UNRESOLVED_KIND, "0", [_OTHER_WORD]),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [5]


def test_resolution_kind_is_not_itself_a_distrust_kind():
    from socr.judge.table_verdict import TABLE_BINDING_BOUNDARY_RESOLVED_KIND

    assert TABLE_BINDING_BOUNDARY_RESOLVED_KIND not in TABLE_DISTRUST_KINDS


# ----------------------------------------------------------------------
# Pre-ladder page-level distrust clearance on table_ladder_accepted
# ----------------------------------------------------------------------


def test_ladder_accepted_clears_prior_page_level_pre_ladder_flags():
    """Pre-ladder / earlier-rung page-level (table_id=None) flags are superseded
    when table-scoped table_ladder_accepted lands later with zero unresolved
    ladder-blocking events on the page."""
    from socr.core.tables_trust import (
        LADDER_ACCEPTED_CLEARS_PAGE_LEVEL_KINDS,
        NON_RESOLVABLE_DISTRUST_KINDS,
    )

    assert LADDER_ACCEPTED_CLEARS_PAGE_LEVEL_KINDS.isdisjoint(NON_RESOLVABLE_DISTRUST_KINDS)

    events = [
        AuditEvent(page_num=64, kind="native_table_verifier_hard_fail"),
        AuditEvent(page_num=64, kind="value_guard_row_count_warning"),
        AuditEvent(page_num=64, kind="native_table_verifier_warn"),
        AuditEvent(page_num=64, kind="table_not_scorable"),
        AuditEvent(page_num=64, kind="table_structure_failed"),
        AuditEvent(page_num=64, kind="table_escalation_refused"),
        _ladder_event(64, "table_ladder_accepted", table_id="p64-t0"),
        _ladder_event(64, "table_ladder_accepted", table_id="p64-t1"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == []
    assert trust.resolved_pages == [], "per-table accepts still do not enter resolved_pages"


def test_ladder_accepted_does_not_clear_page_level_flags_when_sibling_is_unverified():
    """If another table on the page is unverified/rejected/withheld, prior
    page-level flags must stay active."""
    events = [
        AuditEvent(page_num=66, kind="native_table_verifier_warn"),
        AuditEvent(page_num=66, kind="table_not_scorable"),
        _ladder_event(66, "table_ladder_accepted", table_id="p66-t0"),
        _ladder_event(66, "table_ladder_unverified", table_id="p66-t1"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [66]
    reasons = set(trust.to_dict()["pages"]["66"]["reasons"])
    assert {
        "native_table_verifier_warn",
        "table_not_scorable",
        "table_ladder_unverified",
    } <= reasons


def test_ladder_accepted_does_not_clear_later_page_level_flags():
    """Chronological guard: a page-level flag emitted AFTER table_ladder_accepted
    must not be cleared."""
    events = [
        _ladder_event(12, "table_ladder_accepted", table_id="p12-t0"),
        AuditEvent(page_num=12, kind="native_table_verifier_warn"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [12]
    assert trust.to_dict()["pages"]["12"]["reasons"] == ["native_table_verifier_warn"]


def test_ladder_accepted_never_clears_non_resolvable_page_level_flags():
    """NON_RESOLVABLE_DISTRUST_KINDS (e.g. row-binding doubt) are never cleared
    by table_ladder_accepted, even when table_id is None."""
    events = [
        AuditEvent(page_num=61, kind="table_row_binding_unverifiable"),
        _ladder_event(61, "table_ladder_accepted", table_id="p61-t0"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [61]
    assert "table_row_binding_unverifiable" in trust.to_dict()["pages"]["61"]["reasons"]


def test_no_table_id_ladder_accepted_does_not_clear_page_level_flags():
    """GH-353 TICKET-B2 invariant: a table_ladder_accepted without table_id is a
    strict no-op and must not clear page-level flags either."""
    events = [
        AuditEvent(page_num=5, kind="native_table_verifier_warn"),
        AuditEvent(page_num=5, kind="table_ladder_accepted"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [5]
    assert trust.to_dict()["pages"]["5"]["reasons"] == ["native_table_verifier_warn"]


def test_floor_override_blocks_clearing_prior_page_level_flags():
    """If the structure floor overrode the ladder, prior table_structure_failed
    must remain visible."""
    events = [
        AuditEvent(page_num=7, kind="table_structure_failed"),
        _ladder_event(7, "table_ladder_accepted", table_id="p7-t0"),
        AuditEvent(page_num=7, kind="structure_floor_overrode_ladder"),
    ]

    trust = build_tables_trust("doc.pdf", events)

    assert trust.untrusted_pages == [7]
    reasons = set(trust.to_dict()["pages"]["7"]["reasons"])
    assert {"table_structure_failed", "structure_floor_overrode_ladder"} <= reasons
