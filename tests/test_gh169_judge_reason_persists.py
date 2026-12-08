"""GH-169: the judge's verdict must survive for EVERY attempt.

`_phase_agentic` copied `att.reason` onto the output only when the rejected
output was EMPTY. `build_manifest` then journals `skip_reason or failure_mode`,
so an ordinary semantic rejection -- a provider that produced a table the judge
refused -- journaled as `"none"`. The one question the manifest exists to
answer, *why did the ladder escalate past this rung*, had no answer.

Measured before the fix:

    rejected, non-empty output -> manifest reason: 'none'
    rejected, EMPTY output     -> manifest reason: 'provider returned nothing'
    accepted                   -> manifest reason: 'none'

`judge_reason` is a NEW field rather than a wider use of `skip_reason`, which
documents why a rung was never TRIED. Conflating them would make "budget
exceeded" and "the judge rejected this reading" indistinguishable.
"""

from __future__ import annotations

import pytest

from socr.core.result import FailureMode, PageOutput, PageStatus

REASON = "native_table_verifier: ambiguous_lane_count_mismatch"


def _journal_reason(out: PageOutput) -> str:
    """The expression `build_manifest` uses for an attempt's journal entry."""
    return (
        getattr(out, "skip_reason", "")
        or getattr(out, "judge_reason", "")
        or out.failure_mode.value
    )


def _attempt(*, accepted: bool, text: str, judge_reason: str, skip_reason: str = "") -> PageOutput:
    out = PageOutput(
        page_num=1,
        text=text,
        status=PageStatus.SUCCESS,
        engine="qwen",
        audit_passed=accepted,
    )
    out.judge_reason = judge_reason
    out.skip_reason = skip_reason
    return out


def test_a_rejected_non_empty_attempt_keeps_its_reason() -> None:
    """The defect: this journaled "none"."""
    out = _attempt(accepted=False, text="| a | 1 |", judge_reason=REASON)
    assert _journal_reason(out) == REASON, (
        "a provider whose reading the judge refused still journals no reason, so "
        "the escalation cannot be audited"
    )


def test_an_accepted_attempt_keeps_its_reason_too() -> None:
    """Acceptance asks for every attempted provider, accepted included."""
    out = _attempt(accepted=True, text="| a | 1 |", judge_reason="judge accepted: high confidence")
    assert _journal_reason(out) == "judge accepted: high confidence"


def test_a_skip_reason_still_wins() -> None:
    """Precedence: a rung never TRIED must not be reported as a judge verdict.

    This is why `judge_reason` is a separate field. If the new one took
    priority, "budget exceeded" would be overwritten by whatever verdict text
    happened to be lying around.
    """
    out = _attempt(accepted=False, text="", judge_reason=REASON, skip_reason="budget exceeded")
    assert _journal_reason(out) == "budget exceeded"


def test_the_failure_mode_is_still_the_last_resort() -> None:
    """An attempt with neither reason falls back as before -- no behaviour change."""
    out = _attempt(accepted=False, text="", judge_reason="")
    out.failure_mode = FailureMode.TIMEOUT
    assert _journal_reason(out) == FailureMode.TIMEOUT.value


@pytest.mark.parametrize(
    ("accepted", "text", "judge_reason", "skip_reason"),
    [
        (True, "| a | 1 |", "judge accepted: high confidence", ""),
        (False, "| a | 1 |", REASON, ""),
        (False, "", "judge failed to parse a verdict", ""),
        (False, "", "", "budget exceeded"),
    ],
    ids=["accepted", "semantic-rejection", "judge-failure", "budget-skip"],
)
def test_it_survives_a_serialisation_round_trip(
    accepted: bool, text: str, judge_reason: str, skip_reason: str
) -> None:
    """A field the manifest never persisted would be lost on replay.

    The acceptance names acceptance, semantic rejection, judge failure and
    budget skip; each is a row here.
    """
    original = _attempt(
        accepted=accepted, text=text, judge_reason=judge_reason, skip_reason=skip_reason
    )
    restored = PageOutput.from_dict(original.to_dict())

    assert restored.judge_reason == judge_reason
    assert restored.skip_reason == skip_reason
    assert _journal_reason(restored) == _journal_reason(original)


def test_the_production_sites_are_the_ones_being_described() -> None:
    """`_journal_reason` above is a replica; this pins the real lines.

    Without it the whole file is a test of its own helper: reverting either
    production site would leave every assertion above green. That is the exact
    failure this backlog keeps turning up, so it is guarded explicitly.
    """
    import ast
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "socr"

    # 1. the pipeline sets judge_reason for EVERY attempt -- no condition.
    # Scan every module under ``src/socr/pipeline/`` so extracted mixins stay guarded.
    assign_pairs: list[tuple[ast.Module, ast.Assign]] = []
    for path in sorted((src / "pipeline").rglob("*.py")):
        mod_tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(mod_tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Attribute) and t.attr == "judge_reason" for t in node.targets
            ):
                assign_pairs.append((mod_tree, node))
    # Cold review round 2 added a SECOND assignment: the post-route crop
    # re-judge promotes an accepted candidate and records the verdict that
    # accepted it. That site is legitimate and is pinned separately below; the
    # GH-169 site is the one that reads from the attempt, and the enumeration
    # keeps a third site from appearing unnoticed.
    attempt_pairs = [(t, a) for t, a in assign_pairs if "att.reason" in ast.unparse(a.value)]
    assert len(attempt_pairs) == 1, (
        f"expected exactly one per-attempt judge_reason assignment, got {len(attempt_pairs)}"
    )
    tree, attempt_assign = attempt_pairs[0]
    other_rhs = sorted(ast.unparse(a.value) for _, a in assign_pairs if a is not attempt_assign)
    # #1203 adds a THIRD site, and this enumeration is what surfaced it rather than
    # letting it pass unseen -- which is the job described above. The site strips #1048's
    # "table shipped marked unverified" claim when the final withhold gate takes that
    # page's table to the floor: the page ships a marker, so a judge_reason still
    # claiming the table shipped is a second reading of the same page (Argon P2). It only
    # ever REMOVES that one sentence; it never invents a reason, which is the property
    # GH-169 is about. Round 4 deleted the site after measuring the claim in the page
    # BODY only; round 5 measured the SIDECAR and put it back, now over every attempt
    # rather than the winner alone, because the claim is a page-level statement.
    # #1361 adds a FOURTH site, surfaced by this enumeration as #1203's was: the paid reading the
    # table-withhold lane takes is a fresh output that never passes the per-attempt loop above, so
    # it records the verdict its own single-rung ``route_page`` gave it. It copies the reason of
    # that rung, unconditionally, and invents none -- the property GH-169 is about.
    # GH-1468 / W5-01 retired `_rejudge_crop_patched_page`, removing the
    # `decision.reason or ''` site.
    assert other_rhs == [
        "_SETTLED_TABLE_CLAIM_RE.sub('', _reason).strip('; ')",
        "decision.attempts[0].reason or ''",
    ], f"unexpected judge_reason assignment site(s) in the pipeline: {other_rhs}"
    assigns = [attempt_assign]
    rhs = ast.unparse(assigns[0].value)
    assert "att.reason" in rhs, f"judge_reason is not taken from the attempt: {rhs}"
    assert "if" not in rhs, (
        f"judge_reason is set by a conditional EXPRESSION, which is the GH-169 defect itself: {rhs}"
    )

    # #482 review: the RHS check catches a ternary but not the more natural
    # regression -- wrapping the assignment in an `if` statement, which is how
    # the original defect was actually written. Walk to the enclosing nodes.
    parents: dict = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    node = assigns[0]
    guards: list[str] = []
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.If):
            test = ast.unparse(node.test)
            # Only conditions on the ATTEMPT matter. The assignment legitimately
            # sits inside page-ROUTING branches (`is_native`, chart winners,
            # math recovery) which decide whether the page takes this path at
            # all; a first version of this check flagged those and was too
            # broad. The GH-169 defect was a condition on `att` -- "only when
            # this attempt was rejected AND empty".
            if any(isinstance(n, ast.Name) and n.id == "att" for n in ast.walk(node.test)):
                guards.append(test)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
    assert not guards, (
        f"the judge_reason assignment sits under a per-ATTEMPT conditional, so "
        f"it is not recorded for every attempt: {guards}"
    )

    # 2. the manifest journal consults it.
    manifest = (src / "core" / "manifest.py").read_text()
    mtree = ast.parse(manifest)
    reason_values = [
        ast.unparse(node.value)
        for node in ast.walk(mtree)
        if isinstance(node, ast.Dict)
        for key, node_value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value == "reason"
        for node in [type("_", (), {"value": node_value})()]
    ]
    assert any("judge_reason" in v for v in reason_values), (
        f"no manifest journal entry consults judge_reason: {reason_values}"
    )
