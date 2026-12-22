"""GH-1645: a table-judge verdict that cost money must survive its own accounting.

``DocumentState.total_cost`` is a read-only property. The gate assigned to it after a
paid rung answered, so the ``AttributeError`` landed in the gate's broad handler and the
verdict was replaced by UNVERIFIED: a table the judge REJECTED shipped instead of being
withheld.

Each test drives the real gate (or ``process()``) with a real ``DocumentState``. The
outcomes are compared against the same run with a free rung, so what is pinned is that
the price changes nothing but the spend.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from test_table_judge_gate import (
    _TABLE_MD,
    _bo,
    _events_of_kind,
    _fail_verdict,
    _make_pipeline,
    _make_state,
    _pass_verdict,
    _QueueRung,
    _route_page_returning,
    _ruled_pdf,
)

from socr.core.config import EngineType
from socr.core.providers import PROFILE_QWEN_LOCAL
from socr.core.result import EngineResult, FailureMode
from socr.core.state import DocumentState
from socr.judge.table_verdict import (
    TABLE_LADDER_ACCEPTED_KIND,
    TABLE_LADDER_UNVERIFIED_KIND,
    TABLE_LADDER_WITHHELD_KIND,
    RungResult,
    TableJudgeVerdict,
)

_COST = 0.002


def _rung(verdict: TableJudgeVerdict, cost: float) -> _QueueRung:
    return _QueueRung([RungResult(rung="gemini", ok=True, verdict=verdict, cost_usd=cost)])


def _run_gate(
    tmp_path: Path,
    rungs: list[_QueueRung],
    *,
    prior_run_cost: float | None = 0.0,
) -> DocumentState:
    state = _make_state(_ruled_pdf(tmp_path))
    state.record_engine_run(
        EngineResult(document_path=state.handle.path, engine="qwen", cost=prior_run_cost),
        page_nums=[1],
    )
    _make_pipeline()._run_table_judge_gate(state, 1, state.pages[1], _bo(_TABLE_MD), rungs)
    return state


def _outcome(state: DocumentState) -> tuple[FailureMode | None, list[tuple[str, dict]]]:
    return state.pages[1].table_ladder_disposition, [(e.kind, e.data) for e in state.events]


@pytest.mark.parametrize(
    ("verdict", "disposition", "kind"),
    [
        (_pass_verdict(), None, TABLE_LADDER_ACCEPTED_KIND),
        (_fail_verdict(), FailureMode.TABLE_WITHHELD, TABLE_LADDER_WITHHELD_KIND),
    ],
    ids=["accept", "reject"],
)
def test_a_paid_verdict_ends_where_the_free_one_does(
    tmp_path: Path,
    verdict: TableJudgeVerdict,
    disposition: FailureMode | None,
    kind: str,
) -> None:
    free = _run_gate(tmp_path / "free", [_rung(verdict, 0.0)])
    paid = _run_gate(tmp_path / "paid", [_rung(verdict, _COST)])

    assert paid.pages[1].table_ladder_disposition == disposition
    assert len(_events_of_kind(paid, kind)) == 1
    assert _events_of_kind(paid, TABLE_LADDER_UNVERIFIED_KIND) == []
    assert _outcome(paid) == _outcome(free)


def test_paid_judge_spend_is_charged_once_to_document_and_page(tmp_path: Path) -> None:
    state = _run_gate(tmp_path, [_rung(_pass_verdict(), _COST)], prior_run_cost=0.01)

    assert state.total_cost == pytest.approx(0.01 + _COST)
    assert state.pages[1].page_cost_usd == pytest.approx(0.01 + _COST)


def test_every_paid_rung_of_a_ladder_is_charged(tmp_path: Path) -> None:
    """An escalation pays twice, and the rung that did not settle the table still billed."""
    state = _run_gate(
        tmp_path, [_rung(_pass_verdict("low"), _COST), _rung(_pass_verdict(), 2 * _COST)]
    )

    assert state.pages[1].table_ladder_disposition is None
    assert state.total_cost == pytest.approx(3 * _COST)
    assert state.pages[1].page_cost_usd == pytest.approx(3 * _COST)


def test_judge_spend_does_not_claim_an_ocr_engine_ran(tmp_path: Path) -> None:
    """The rung id is ``gemini``, which is also an OCR engine: journaling under it would
    put an engine that never read the page into the manifest's determinants."""
    state = _run_gate(tmp_path, [_rung(_pass_verdict(), _COST)])

    judge_runs = [run for run in state.engine_runs if run.cost]
    assert len(judge_runs) == 1
    assert judge_runs[0].engine not in {engine.value for engine in EngineType}
    assert judge_runs[0].model_version == "gemini"


def test_unknown_earlier_spend_stays_unknown_and_keeps_the_verdict(tmp_path: Path) -> None:
    state = _run_gate(tmp_path, [_rung(_fail_verdict(), _COST)], prior_run_cost=None)

    assert state.pages[1].table_ladder_disposition == FailureMode.TABLE_WITHHELD
    assert state.total_cost is None
    assert state.pages[1].page_cost_usd is None


def test_process_withholds_a_paid_rejection_and_reports_its_cost(tmp_path: Path) -> None:
    def _process(label: str, cost: float):
        pdf_path = _ruled_pdf(tmp_path / label)
        out_dir = tmp_path / f"{label}_out"
        pipeline = _make_pipeline()
        with (
            patch(
                "socr.pipeline.orchestrator.route_page",
                side_effect=_route_page_returning(_TABLE_MD),
            ),
            patch.object(
                pipeline, "_available_engines_for_agentic", return_value=[PROFILE_QWEN_LOCAL]
            ),
            patch.object(pipeline, "_resolve_judge_model", return_value=""),
            patch.object(
                pipeline,
                "_build_table_judge_rungs",
                return_value=[_rung(_fail_verdict(), cost)],
            ),
        ):
            result = pipeline.process(pdf_path, out_dir)
        (sidecar,) = out_dir.rglob("pages/*.json")
        return result, json.loads(sidecar.read_text(encoding="utf-8"))

    free_result, free_page = _process("free", 0.0)
    paid_result, paid_page = _process("paid", _COST)

    assert "table_withheld" in (paid_result.error or "")
    assert paid_result.status == free_result.status
    assert paid_page["failure_mode"] == free_page["failure_mode"]
    assert paid_result.cost - free_result.cost == pytest.approx(_COST)
    assert paid_page["page_cost_usd"] - free_page["page_cost_usd"] == pytest.approx(_COST)
