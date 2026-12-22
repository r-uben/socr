"""#1183, #1222, #1249 (C2 part 1): the per-page pass trace.

A verdict lists the checks that did NOT pass. A page whose list is empty therefore says
nothing about which checks ran: on run ``fed_rerun_51270eb5_words`` all 8,017 native success
pages carried an empty verdict, and a reader could not tell "every check passed" from "no
check ran". The trace is the other half of the record: one entry per check outcome, whatever
the outcome, so the absence of an entry can never be read as a pass.

Three rules, all about not inventing assurance:

* **Each check reports its own outcome.** ``PASS`` means the check ran on this page and found
  nothing. ``NOT_APPLICABLE`` means it does not apply here, and says why. ``NOT_RUN`` means it
  could have applied and did not run (no provider, a failed scan, an earlier-OCR layer, a
  resumed page that recorded no trace). A trace is never derived from "no clause" (see
  ``core.verdict.CheckOutcome``, which every check function returns).
* **Scope is kept.** An entry names the region it is about exactly as a clause does
  (``page``, ``table:2``, ``figure:1``). A table-scope pass says nothing about the rest of the
  page (#1181), so a table pass never reads as a page pass.
* **A PASS names the text it was computed on.** A page-scope PASS carries ``text_sha`` (the
  digest of the shipped page text) and a ``row_binding`` ``table:N`` PASS carries ``table_sha``
  (the digest of that shipped table block). Wherever the trace is written, a PASS whose digest
  is not the digest of the text being shipped now, or that carries none, is NOT_RUN: a
  recorded negative is never kept for bytes it did not see (``core.verdict.verify_pass_digests``).
* **It is a record, not an input.** The trace never changes a status, a failure mode,
  ``audit_passed`` or one byte of the ``.md``, and it is not part of the run fingerprint.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from socr.core.marks import SCOPE_PAGE, Check, CheckResult, page_unchecked_clause_mark, region_scope

logger = logging.getLogger("socr.core.verdict")


class TraceResult(str, Enum):
    """One check's outcome on one scope of one page."""

    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_RUN = "NOT_RUN"


@dataclass(frozen=True)
class TraceEntry:
    """``{check, result, scope, reason}``. ``check`` is a string and not a ``Check`` member
    because a check can be traced without being a verdict check (``row_binding`` is a table
    check whose failures surface as table marks, not as ``Check`` clauses)."""

    check: str
    result: TraceResult
    scope: str = SCOPE_PAGE
    reason: str = ""
    #: sha256 of the shipped page text a PASS was computed on (every PASS but a table's own).
    text_sha: str = ""
    #: sha256 of the shipped table block a ``row_binding`` ``table:N`` PASS was computed on.
    table_sha: str = ""

    def to_dict(self) -> dict[str, str]:
        d = {
            "check": self.check,
            "result": self.result.value,
            "scope": self.scope,
            "reason": self.reason,
        }
        # A digest says "the check passed on these bytes": it is written for a PASS only, so an
        # entry that is not a PASS always keeps the four-key shape, whatever it carries in memory.
        if self.result is TraceResult.PASS:
            if self.text_sha:
                d["text_sha"] = self.text_sha
            if self.table_sha:
                d["table_sha"] = self.table_sha
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TraceEntry:
        # Strict: an entry is read only when every field is the string the writer wrote. A
        # missing scope is not "page" (a table pass would then read as a page pass), and a
        # coerced non-string would report assurance for a check that never existed.
        check, scope, reason = d["check"], d["scope"], d["reason"]
        if not all(isinstance(v, str) for v in (check, scope, reason)) or not check or not scope:
            raise TypeError("a trace entry's check, scope and reason must be strings")
        digests = (d.get("text_sha", ""), d.get("table_sha", ""))
        if not all(isinstance(v, str) for v in digests):
            raise TypeError("a trace entry's digests must be strings")
        return cls(
            check=check,
            result=TraceResult(d["result"]),
            scope=scope,
            reason=reason,
            text_sha=digests[0],
            table_sha=digests[1],
        )


def trace_to_dicts(entries: tuple[TraceEntry, ...] | list[TraceEntry]) -> list[dict[str, str]]:
    return [e.to_dict() for e in entries]


def trace_from_dicts(raw: Any) -> tuple[TraceEntry, ...] | None:
    """A stored trace, or ``None`` when *raw* is not one (absent key, wrong type, or any
    unreadable entry: one malformed entry makes the whole trace unreadable, so a valid PASS beside
    it is never reported). ``None`` and ``()`` differ: ``()`` is a recorded empty trace."""
    if not isinstance(raw, list):
        return None
    try:
        return tuple(TraceEntry.from_dict(d) for d in raw)
    except (KeyError, ValueError, TypeError):
        return None


@dataclass(frozen=True)
class VerdictClause:
    """One check that did not pass, and the region it is about."""

    check: Check
    result: CheckResult
    scope: str = SCOPE_PAGE
    reason: str = ""

    def mark(self, page_num: int) -> str:
        return page_unchecked_clause_mark(
            page_num, self.check, self.result, self.scope, self.reason
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "check": self.check.value,
            "result": self.result.value,
            "scope": self.scope,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> VerdictClause:
        return cls(
            check=Check(d["check"]),
            result=CheckResult(d["result"]),
            scope=str(d.get("scope") or SCOPE_PAGE),
            reason=str(d.get("reason") or ""),
        )


@dataclass(frozen=True)
class CheckOutcome:
    """What one check did on one scope of one page (#1183 pass trace).

    ``clause`` is the verdict clause the check found, or ``None``; ``entry`` is the trace entry
    and is ALWAYS present, so a check cannot answer "nothing to report" without also saying
    whether that is a pass (it ran and found nothing), not applicable, or not run. A check
    function that returns ``None`` for "no clause" and leaves the reader to infer which of the
    three it meant is the defect this type exists to prevent.
    """

    entry: TraceEntry
    clause: VerdictClause | None = None


_CLAUSE_TRACE_RESULT = {
    CheckResult.PASS: TraceResult.PASS,
    CheckResult.FAIL: TraceResult.FAIL,
    CheckResult.UNKNOWN: TraceResult.UNKNOWN,
}


def _check_name(check: Check | str) -> str:
    return check.value if isinstance(check, Check) else str(check)


def entry_from_clause(clause: VerdictClause) -> TraceEntry:
    """The trace entry that states *clause*: same check, scope and reason, same result."""
    return TraceEntry(
        _check_name(clause.check),
        _CLAUSE_TRACE_RESULT[clause.result],
        clause.scope,
        clause.reason,
    )


def _found(clause: VerdictClause) -> CheckOutcome:
    return CheckOutcome(entry_from_clause(clause), clause)


def _passed(check: Check | str, scope: str = SCOPE_PAGE, reason: str = "") -> CheckOutcome:
    return CheckOutcome(TraceEntry(_check_name(check), TraceResult.PASS, scope, reason))


def _not_applicable(check: Check | str, reason: str, scope: str = SCOPE_PAGE) -> CheckOutcome:
    return CheckOutcome(TraceEntry(_check_name(check), TraceResult.NOT_APPLICABLE, scope, reason))


def _not_run(check: Check | str, reason: str, scope: str = SCOPE_PAGE) -> CheckOutcome:
    return CheckOutcome(TraceEntry(_check_name(check), TraceResult.NOT_RUN, scope, reason))


CHECKED_TEXT_CHANGED_REASON = "checked text changed after the check"
ROW_BINDING_OFF_TABLE_REASON = (
    "a row_binding pass is about one table block; this one names no table, so it is not a "
    "pass of any block of the shipped text"
)
PASS_WITHOUT_DIGEST_REASON = (
    "this pass carries no digest of the text it was computed on, so it cannot be tied to the "
    "text that ships"
)


def page_text_digest(text: str) -> str:
    """The digest a page-scope PASS carries: the sidecar's own text digest (``sha256:`` over the
    UTF-8 bytes), so the trace and the sidecar normalise the page identically."""
    from socr.core.page_credential import sha256_text

    return sha256_text(text or "")


def table_block_digests(text: str) -> list[str]:
    """The digest of each table block of *text*, in order (ordinal k is index k-1): over the
    block's own lines, so a mark put above the body, or a table added elsewhere on the page, does
    not change another table's digest."""
    from socr.core.page_credential import sha256_text
    from socr.tables.reconcile import find_table_blocks

    lines = (text or "").splitlines()
    return [
        sha256_text("\n".join(lines[b.start : b.end + 1])) for b in find_table_blocks(text or "")
    ]


def table_block_digest(text: str, table_index: int) -> str:
    """The digest of the 0-based *table_index*-th table block of *text*, ``""`` when it has none."""
    digests = table_block_digests(text)
    return digests[table_index] if 0 <= table_index < len(digests) else ""


def stamp_text_digest(entry: TraceEntry, text: str) -> TraceEntry:
    """*entry* with the digest of *text* when it is a PASS that carries none: a check that has just
    run on *text* names it. A PASS that already carries a digest (a replayed or table entry) is
    left alone, and so is every result that is not a PASS."""
    if entry.result is not TraceResult.PASS or entry.text_sha or entry.table_sha:
        return entry
    return replace(entry, text_sha=page_text_digest(text))


def verify_pass_digests(entries: Iterable[TraceEntry], text: str) -> list[TraceEntry]:
    """*entries* with every PASS that was not computed on *text* made NOT_RUN.

    A page-scope PASS must carry ``text_sha`` equal to the digest of *text*; a ``row_binding``
    ``table:N`` PASS must carry ``table_sha`` equal to the digest of the N-th table block of
    *text*. A PASS with no digest, or a different one, states nothing about the bytes that ship
    (the text changed after the check: a figure caption, a table inserted above the bound one, a
    failure marker an assembly guard wrote, a refinalize tool's rewrite). Every other result is
    returned as it is."""
    page_digest = page_text_digest(text)
    tables = table_block_digests(text)
    out: list[TraceEntry] = []
    for e in entries:
        if e.result is not TraceResult.PASS:
            out.append(e)
            continue
        kind, _, ordinal = e.scope.partition(":")
        if e.check == ROW_BINDING_CHECK:
            if kind != "table" or not ordinal.isdigit():
                # Row binding binds one table block. A PASS of it at page scope (or any scope
                # that names no table) is about no block of this text: no writer produces it.
                out.append(
                    TraceEntry(e.check, TraceResult.NOT_RUN, e.scope, ROW_BINDING_OFF_TABLE_REASON)
                )
                continue
            k = int(ordinal)
            have, want = e.table_sha, tables[k - 1] if 1 <= k <= len(tables) else ""
        else:
            have, want = e.text_sha, page_digest
        if have and have == want:
            out.append(e)
            continue
        reason = CHECKED_TEXT_CHANGED_REASON if have else PASS_WITHOUT_DIGEST_REASON
        out.append(TraceEntry(e.check, TraceResult.NOT_RUN, e.scope, reason))
    return out


@dataclass(frozen=True)
class PageVerdict:
    """Every check that did not pass on one page. Empty clauses means CHECKED."""

    page_num: int
    clauses: tuple[VerdictClause, ...] = ()

    @property
    def checked(self) -> bool:
        return not self.clauses

    def marks(self) -> tuple[str, ...]:
        """Every clause rendered, ordered by ``(check, scope)`` so the bytes are stable.

        A stable order is not cosmetic: the fragment is compared byte-for-byte against the
        assembled document and against the previous run on resume, so an order that
        depended on dict iteration would make those comparisons flap.

        This is the FULL set. What a given page still needs written at its top is
        :func:`marks_to_write`, which drops the clauses a mark already there states.
        """
        ordered = sorted(self.clauses, key=lambda c: (c.check.value, c.scope))
        return tuple(c.mark(self.page_num) for c in ordered)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_num": self.page_num,
            "clauses": [c.to_dict() for c in self.clauses],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PageVerdict:
        raw = d.get("clauses") or []
        return cls(
            page_num=int(d.get("page_num") or 0),
            clauses=tuple(VerdictClause.from_dict(c) for c in raw if isinstance(c, dict)),
        )


#: #1381: the owner's ruling (2026-11-18). Agreement of an independent fresh reading with the
#: earlier OCR layer settles the clause; the layer is not evidence on its own, and two readings can
#: agree and both be wrong, which is why the reason says so.
#: Known limit (#1383): see :func:`prior_ocr_layer_agreement`: ink under a layer box is not checked.
PRIOR_OCR_AGREEMENT_REASON = (
    "a fresh reading of the page image agrees word for word and number for number with the "
    "earlier OCR layer (two readings can agree and both be wrong)"
)

#: #1183: the scope of every NON-clause ``text_layer_drops`` entry. The check compares the
#: numbers of the layer's TABLE ROWS and nothing else (#1218), so a PASS names that region and
#: never reads as a page pass (#1181). The FAIL clause keeps its page scope: it is a verdict
#: clause and the verdict is not changed by the trace.
SCOPE_TABLE_ROWS = "table_rows"


def independent_page_evidence(entries: Iterable[TraceEntry], text: str) -> bool:
    """Does a pass trace hold an independent confirmation of the page text *text*?

    Yes only when, after every PASS not computed on *text* is dropped
    (:func:`verify_pass_digests`): the words check passed at page scope, the numbers check passed
    at page scope or does not apply, and no entry of any check is a FAIL or UNKNOWN. The words
    and numbers checks compare the shipped page with the page's OWN text layer, which no model
    wrote; a table-scope pass (row binding) says nothing about the rest of the page (#1181), and a
    NOT_RUN is an absence of evidence, so neither counts. Pure over the entries: it reads no
    judge field, so a reworded judge reason cannot move it."""
    checked = verify_pass_digests(entries, text)
    # #1346: the reading-dispute entry says which READING shipped, not whether the page text was
    # compared with anything, so it is no evidence either way and must not erase the words and
    # numbers passes that are.
    if any(
        e.result in (TraceResult.FAIL, TraceResult.UNKNOWN)
        for e in checked
        if e.check != Check.READING_DISPUTE.value
    ):
        return False

    def at_page(check: Check, *wanted: TraceResult) -> bool:
        return any(
            e.check == check.value and e.scope == SCOPE_PAGE and e.result in wanted for e in checked
        )

    # #1381 (owner ruling 2026-11-18): the one other independent confirmation. A scan's earlier OCR
    # layer cannot be the words/numbers reference (it is suspect, so those checks do not run), but
    # an exact two-way agreement of an independent fresh reading with it is the evidence the ruling
    # accepts. Keyed on the entry's own reason, which only :func:`_prior_ocr_layer_outcome` emits,
    # and (like every PASS above) only when computed on this very text.
    if any(
        e.check == Check.PRIOR_OCR_LAYER.value
        and e.scope == SCOPE_PAGE
        and e.result is TraceResult.PASS
        and e.reason == PRIOR_OCR_AGREEMENT_REASON
        for e in checked
    ):
        return True
    return at_page(Check.TEXT_LAYER_WORDS, TraceResult.PASS) and at_page(
        Check.TEXT_LAYER_NUMBERS, TraceResult.PASS, TraceResult.NOT_APPLICABLE
    )


# --- the pass trace (#1183) ---------------------------------------------------------------

#: The trace name of the focused row-binding check (#1267). It is a TABLE check whose failures
#: surface as table marks and withheld tables, not as ``Check`` clauses, so it is traced by
#: name. Its entries carry ``table:N`` scopes (N is the mark's own 1-based ordinal).
ROW_BINDING_CHECK = "row_binding"

ROW_BINDING_NO_TABLE_REASON = "this page ships no markdown table to bind"
ROW_BINDING_NATIVE_REASON = (
    "this table is the layer's own text; the check binds model-read tables to the layer"
)
ROW_BINDING_NOT_RUN_REASON = (
    "the check recorded no result for this model-read table (a layer it may not judge, a "
    "native-only run, or a page that did not load)"
)
ROW_BINDING_PASS_REASON = (
    "every row label of this table sits on the text-layer line that prints its values"
)
ROW_BINDING_FAIL_REASON = "row labels of this table do not bind to the page's text-layer values"
ROW_BINDING_UNKNOWN_REASON = "row binding of this table could not be settled on the text layer"
STAR_MISMATCH_REASON = "significance stars of this table differ from the page's text layer"
_ROW_BINDING_RESULTS = {
    "bound": (TraceResult.PASS, ROW_BINDING_PASS_REASON),
    "contradicted": (TraceResult.FAIL, ROW_BINDING_FAIL_REASON),
    "unverifiable": (TraceResult.UNKNOWN, ROW_BINDING_UNKNOWN_REASON),
}


def row_binding_record_entries(records: dict) -> list[TraceEntry]:
    """One trace entry per table record of the row-binding check (``PageState.row_binding``, or
    the sidecar's ``row_binding``): PASS for bound, FAIL for contradicted, UNKNOWN for
    unverifiable, at the table's own ``table:N`` scope (N is the mark's 1-based ordinal)."""
    entries: list[TraceEntry] = []
    for table_id, record in sorted(records.items(), key=lambda kv: str(kv[0])):
        if not isinstance(record, dict):
            continue
        try:
            scope = region_scope("table", int(record.get("table_index")) + 1)
        except (TypeError, ValueError):
            logger.warning("#1183: unreadable row-binding record for %r", table_id)
            continue
        result, reason = _ROW_BINDING_RESULTS.get(
            str(record.get("outcome")), (TraceResult.UNKNOWN, ROW_BINDING_UNKNOWN_REASON)
        )
        if record.get("stars") and result is TraceResult.UNKNOWN:
            reason = STAR_MISMATCH_REASON
        sha = record.get("table_sha")
        entries.append(
            TraceEntry(
                ROW_BINDING_CHECK,
                result,
                scope,
                reason,
                table_sha=sha if isinstance(sha, str) else "",
            )
        )
    return entries


#: The slots of every traced check except ``row_binding`` (its entries are per table, at the
#: shipped text's own ``table:N`` scopes, so there is no page slot for it). A page restored from
#: a sidecar that recorded no trace states each of them NOT_RUN: its checks did not run on this
#: run, and the run that did them left no record of the outcome.
PASS_TRACE_SLOTS: tuple[tuple[str, str], ...] = (
    (Check.TEXT_LAYER_NUMBERS.value, SCOPE_PAGE),
    (Check.TEXT_LAYER_DROPS.value, SCOPE_TABLE_ROWS),
    (Check.TEXT_LAYER_WORDS.value, SCOPE_PAGE),
    (Check.CONTROL_BYTES.value, SCOPE_PAGE),
    (Check.PRIOR_OCR_LAYER.value, SCOPE_PAGE),
    (Check.EQUATION_FIDELITY.value, SCOPE_PAGE),
    (Check.FIGURE_TEXT.value, SCOPE_PAGE),
    (Check.PAGE_JUDGE.value, SCOPE_PAGE),
)
RESUMED_WITHOUT_TRACE_REASON = (
    "this page was restored from a sidecar that recorded no pass trace; its checks were "
    "not run again and their outcomes were not recorded"
)

REFINALIZED_CLAUSE_REMOVED_REASON = (
    "re-finalized offline: the clause this entry recorded is no longer on the page, and the "
    "check was not run again"
)


REFINALIZED_TEXT_CHANGED_REASON = (
    "re-finalized offline, not run on the new text: the shipped text changed after this check "
    "passed on the old one"
)


def reconcile_pass_trace(
    old_raw: Any,
    verdict: PageVerdict,
    row_binding_records: Any = None,
    recomputed: tuple[TraceEntry, ...] = (),
    text_changed: bool = False,
    text: str | None = None,
) -> list[dict[str, str]] | None:
    """The trace of a sidecar an OFFLINE re-finalize tool rewrote, kept consistent with the
    verdict the tool wrote (#1183).

    The tools change a page's clauses without running the page's checks again, so the trace the
    original run recorded can no longer be replayed as it stands: a clause the tool added must
    be an entry, and an entry that recorded a clause the tool removed no longer states anything
    the page holds. Rules:

    * every clause of *verdict* is an entry, replacing any entry of the same check and scope;
    * an entry that recorded a clause (FAIL or UNKNOWN of a verdict ``Check``) which *verdict*
      no longer carries becomes NOT_RUN, with the reason above: it is not turned into a PASS;
    * *row_binding_records* (the sidecar's ``row_binding`` after the tool wrote it, when the tool
      runs that check): the row-binding entries are the records' own, replacing the old ones;
    * *recomputed* (outcomes of checks the tool itself ran again on the page it rewrote): each
      replaces the old entries of the same check, unless a clause of *verdict* has it;
    * *text_changed* (the tool changed ``winning_output.text``): a kept PASS the tool did not
      recompute no longer states anything about the shipped text, so it becomes NOT_RUN with
      :data:`REFINALIZED_TEXT_CHANGED_REASON`;
    * a clause of *verdict* removes every old entry of its check that is not itself a clause, at
      ANY scope (a PASS at ``table_rows`` never stays beside a FAIL at ``page``);
    * a recomputed FAIL or UNKNOWN is kept as the recomputed entry even when *verdict* carries no
      clause for it: a finding is never dropped, and the check's slot never disappears;
    * *text* (the text the tool ships): every PASS, kept or recomputed, whose digest is not the
      digest of *text* becomes NOT_RUN (:func:`verify_pass_digests`); a recomputed PASS is first
      stamped with *text*. This is the structural rule and replaces *text_changed* wherever the
      tool passes the text it ships;
    * every other entry (a NOT_APPLICABLE, a NOT_RUN, a row-binding record) is kept.

    ``None`` when the old sidecar carries no readable trace: a tool never invents one."""
    from socr.core.pass_trace import trace_from_dicts, trace_to_dicts

    old = trace_from_dicts(old_raw)
    if old is None:
        return None
    entries: dict[tuple[str, str], TraceEntry] = {
        (_check_name(c.check), c.scope): entry_from_clause(c) for c in verdict.clauses
    }
    verdict_checks = {c.value for c in Check}
    records = row_binding_record_entries(row_binding_records) if row_binding_records else []
    for entry in records:
        entries[(entry.check, entry.scope)] = entry
    clause_checks = {_check_name(c.check) for c in verdict.clauses}
    for entry in recomputed:
        if text is not None:
            entry = stamp_text_digest(entry, text)
        # A recomputed FAIL or UNKNOWN the verdict lacks is KEPT: it is what the check found on
        # the text the tool ships, and dropping it would delete the check's slot.
        entries.setdefault((entry.check, entry.scope), entry)
    rerun_checks = {e.check for e in recomputed}
    for entry in old:
        key = (entry.check, entry.scope)
        if key in entries or (records and entry.check == ROW_BINDING_CHECK):
            continue
        is_clause = (
            entry.result in (TraceResult.FAIL, TraceResult.UNKNOWN)
            and entry.check in verdict_checks
        )
        if entry.check in clause_checks and not is_clause:
            # The verdict now states this check: an old pass or non-run of it, at any scope, no
            # longer stands beside the clause.
            continue
        if entry.check in rerun_checks:
            # The tool ran this check again: its outcomes are the check's, at whatever scope it
            # states them. An old entry at another scope (a FAIL clause the repair removed, which
            # sat at page scope while the pass sits at ``table_rows``) is not kept beside them.
            continue
        if (
            entry.result in (TraceResult.FAIL, TraceResult.UNKNOWN)
            and entry.check in verdict_checks
        ):
            entry = TraceEntry(
                entry.check, TraceResult.NOT_RUN, entry.scope, REFINALIZED_CLAUSE_REMOVED_REASON
            )
        elif text_changed and entry.result is TraceResult.PASS:
            entry = TraceEntry(
                entry.check, TraceResult.NOT_RUN, entry.scope, REFINALIZED_TEXT_CHANGED_REASON
            )
        entries[key] = entry
    final: list[TraceEntry] = list(entries.values())
    if text is not None:
        final = verify_pass_digests(final, text)
    return trace_to_dicts(sorted(final, key=lambda e: (e.check, e.scope)))


def write_reconciled_trace(out: dict, old_raw: Any, verdict: PageVerdict, **kwargs: Any) -> None:
    """Set ``out["checks"]`` to :func:`reconcile_pass_trace` of the sidecar's old trace. When the
    old trace is absent or malformed the key is DROPPED: an unreadable list is never left in a
    sidecar the tool rewrote, and no trace is invented."""
    checks = reconcile_pass_trace(old_raw, verdict, **kwargs)
    if checks is None:
        out.pop("checks", None)
    else:
        out["checks"] = checks
