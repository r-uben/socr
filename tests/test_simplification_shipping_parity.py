"""Contracts for the files consumed by resume, refinalizers, and citation readers."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from ocr_output_contract import RootIndex, Status

from socr.core.audit_log import PROVIDER_EMPTY_RESPONSE_KIND, AuditEvent
from socr.core.config import EngineType
from socr.core.providers import PROFILE_GEMINI
from socr.core.result import DocumentStatus, EngineResult
from socr.pipeline.orchestrator import UnifiedPipeline
from test_p0_data_integrity import _hermetic_pipeline
from test_pp5_resume_ledger import (
    _PAGE_TEXTS,
    _bd_assessment,
    _born_digital_layer,
    _make_config,
    _real_pdf,
    _run,
)


def _native_first_pipeline(page_count, **overrides):
    pipe = _hermetic_pipeline(**overrides)
    pipe.bd_detector = MagicMock()
    pipe.bd_detector.detect.return_value = _bd_assessment(page_count, born_digital_pages={1})
    pipe._build_table_judge_rungs = lambda: []
    return pipe


def test_mixed_pages_ship_consistent_artifacts(tmp_path: Path):
    pdf = _real_pdf(tmp_path, 2)
    table = "| Year | Sales |\n| --- | --- |\n| 2020 | 19 |\n| 2021 | 23 |"
    pipe = _native_first_pipeline(2)
    calls = []
    result = _run(pipe, pdf, tmp_path, calls, {2: _PAGE_TEXTS[2] + "\n\n" + table})
    assert calls == [2]
    assert result.status == DocumentStatus.AUDIT_FAILED

    doc = tmp_path / pdf.stem
    pages = doc / "pages"
    meta = json.loads((doc / "metadata.json").read_bytes())
    manifest = json.loads((doc / "manifest.json").read_bytes())
    trust = json.loads((doc / "tables_trust.json").read_bytes())
    audit = json.loads((doc / "audit_log.json").read_bytes())
    assert meta["pages"] == manifest["page_count"] == 2
    root = RootIndex(tmp_path).files[pdf.name]
    assert root["status"] == meta["status"] == Status.PARTIAL.value
    assert root["error"] == meta["error"]
    assert "page(s) 2: table_unverified" in meta["error"]
    assert meta["tables"] == dict(shipped_text=1, verified_text=0, unverified_text=1, withheld=0)
    assert trust["untrusted_pages"] == [2]
    assert trust["pages"]["2"]["reasons"] == ["table_ladder_unverified"]

    fragments = sorted(pages.glob("*.md"))
    assert (
        [p.stem for p in fragments]
        == [p.stem for p in sorted(pages.glob("*.json"))]
        == ["00001", "00002"]
    )
    assert set(manifest["entries"]) == {"1", "2"}
    sections = []
    for n, fragment in enumerate(fragments, start=1):
        sidecar = json.loads(fragment.with_suffix(".json").read_bytes())
        entry = manifest["entries"][str(n)]
        assert sidecar["page_num"] == entry["page_num"] == n
        assert sidecar["terminal"] is True
        assert (
            sidecar["input_checksum"] == meta["checksum"] == "sha256:" + manifest["pdf_file_hash"]
        )
        ref = entry["blob_ref"]
        assert sidecar["page_fingerprint"] == "sha256:" + ref
        cached = json.loads((doc / "cache" / ref[:2] / (ref + ".json")).read_bytes())
        assert cached == sidecar["winning_output"]
        body = fragment.read_bytes()
        assert body == cached["text"].encode()
        assert sidecar["status"] == cached["status"]
        assert sidecar["failure_mode"] == cached["failure_mode"]
        assert sidecar["audit_passed"] == (n == 1)
        assert entry["disposition"] == sidecar["disposition"]
        logged = [e for e in audit["events"] if e["page_num"] == n]
        assert logged == [dict(e, page_num=n) for e in sidecar["audit_events"]]
        if n == 1:
            assert sidecar["engine"] == "native"
            assert (
                body == pipe.bd_detector.detect.return_value.pages[0].native_text.strip().encode()
            )
            assert sidecar["status"] == "success"
        else:
            assert table.encode() in body and _PAGE_TEXTS[2].encode() in body
            assert b"[table unverified:" in body
            assert sidecar["status"] == "warning"
            assert sidecar["failure_mode"] == "table_unverified"
            assert any(e["kind"] == "table_ladder_unverified" for e in logged)
        sections.append(f"## Page {n}\n\n".encode() + body)

    stitched = b"\n\n".join(sections) + b"\n"
    assert Path(meta["output_path"]) == doc / "doc.md"
    assert (doc / "doc.md").read_bytes() == result.markdown.encode() == stitched


def test_interrupted_rerun_invalidates_completed_root_before_replacement(tmp_path: Path):
    pdf = _real_pdf(tmp_path, 1)
    fresh = _run(_native_first_pipeline(1), pdf, tmp_path, [])
    assert fresh.status == DocumentStatus.SUCCESS
    assert RootIndex(tmp_path).files[pdf.name]["status"] == Status.COMPLETED.value
    assert _run(_native_first_pipeline(1), pdf, tmp_path, []).status == DocumentStatus.SKIPPED

    doc = tmp_path / pdf.stem
    original = {p: p.read_bytes() for p in doc.rglob("*") if p.is_file()}
    rerun = _native_first_pipeline(1, reprocess=True)
    with (
        patch.object(rerun, "_phase_analyze", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        _run(rerun, pdf, tmp_path, [])
    assert {p: p.read_bytes() for p in doc.rglob("*") if p.is_file()} == original
    assert RootIndex(tmp_path).files[pdf.name]["status"] == Status.FAILED.value

    retry = _run(_native_first_pipeline(1), pdf, tmp_path, [])
    assert retry.status == fresh.status
    assert retry.markdown == fresh.markdown
    assert RootIndex(tmp_path).files[pdf.name]["status"] == Status.COMPLETED.value


def test_resume_replays_audit_spend_and_retry_latch(tmp_path, monkeypatch):
    pdf = _real_pdf(tmp_path, page_count=1)
    out = tmp_path / "out"
    text = _PAGE_TEXTS[1] + " The estimate is 4.25."
    event = AuditEvent(
        page_num=1,
        kind=PROVIDER_EMPTY_RESPONSE_KIND,
        engine="gemini",
        detail="Empty answer before a successful retry",
        data={"retried": True},
    )

    def pipeline(*, reprocess=False):
        config = _make_config(
            primary_engine=EngineType.DEEPSEEK,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.GEMINI],
            reprocess=reprocess,
        )
        instance = UnifiedPipeline(config)
        assessment = _born_digital_layer(_bd_assessment(1, own_layers={1: text}))
        monkeypatch.setattr(instance.bd_detector, "detect", lambda *a, **kw: assessment)
        monkeypatch.setattr(instance, "_resolve_judge_model", lambda *a, **kw: "")
        monkeypatch.setattr(instance, "_table_judge_rung_available_now", lambda *a, **kw: False)
        return instance

    fresh = pipeline()
    run_agentic = fresh._phase_agentic

    def record_provider_outcome(state, output_dir):
        run_agentic(state, output_dir)
        # Supply the provider's outcome only on the live run, before the real terminal write.
        state.record_engine_run(
            EngineResult(
                document_path=pdf,
                engine=event.engine,
                cost=PROFILE_GEMINI.cost_per_page_usd,
                status=DocumentStatus.AUDIT_FAILED,
            ),
            page_nums=[1],
        )
        state.events.append(event)
        state.pages[1].table_judge_retry_pending = True
        state.pages[1].table_judge_retry_rungs = ["gemini"]

    monkeypatch.setattr(fresh, "_phase_agentic", record_provider_outcome)
    calls = []
    first = _run(fresh, pdf, out, calls, texts={1: text})
    assert calls == [1]
    assert first.cost > 0

    def assert_shipped(result):
        sidecar = json.loads((out / "doc/pages/00001.json").read_text())
        audit_path = out / "doc/audit_log.json"
        assert audit_path.is_file(), (
            "expected the persisted provider event in the shipped audit log"
        )
        audit = json.loads(audit_path.read_bytes())
        events = [e for e in audit["events"] if e["kind"] == event.kind]
        assert events == [event.to_dict()]
        assert [e for e in sidecar["audit_events"] if e["kind"] == event.kind] == [
            {key: value for key, value in event.to_dict().items() if key != "page_num"}
        ]
        assert sidecar["terminal"] is True
        assert result.cost > sidecar["cost_usd"]
        assert sidecar["page_cost_usd"] == result.cost == first.cost
        for record in (sidecar, RootIndex(out).files[pdf.name]):
            assert record["table_judge_retry_pending"] is True
            assert record["table_judge_retry_rungs"] == ["gemini"]

    assert_shipped(first)
    calls.clear()
    skipped = _run(pipeline(), pdf, out, calls, texts={1: text})
    assert skipped.status == DocumentStatus.SKIPPED
    assert calls == []

    # Remove the prior receiving artifact. The page ledger must repopulate it from disk.
    (out / "doc/audit_log.json").unlink()
    replay = _run(pipeline(reprocess=True), pdf, out, calls, texts={1: text})
    assert calls == []
    assert_shipped(replay)


# --- W4-02: orchestrator.py T0 split (_shared / assemble_buckets / run_identity / resume_policy) ---

_SRC = Path(__file__).resolve().parents[1] / "src" / "socr"
_T0_MODULES = ("_shared", "assemble_buckets", "run_identity", "resume_policy")
_FACADE = "socr.pipeline.orchestrator"


def _t0_tree(name: str):
    import ast

    return ast.parse((_SRC / "pipeline" / f"{name}.py").read_text())


def _names_rebound_on_orchestrator(source: str) -> set[str]:
    """Attributes of ``socr.pipeline.orchestrator`` a test file rebinds."""
    import ast

    tree = ast.parse(source)
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(a.asname for a in node.names if a.name == _FACADE and a.asname)
        elif isinstance(node, ast.ImportFrom) and node.module == "socr.pipeline":
            aliases.update(a.asname or a.name for a in node.names if a.name == "orchestrator")

    def is_facade(expr) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id in aliases
        return isinstance(expr, ast.Attribute) and ast.unparse(expr) == _FACADE

    rebinders = {"setattr", "delattr", "patch", "_patch", "object"}
    rebound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if ast.unparse(node.func).rsplit(".", 1)[-1] not in rebinders:
                continue
            args = node.args
            if args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
                # ``orchestrator.X`` rebinds the facade's global. ``orchestrator.X.attr``
                # changes the object ``X`` itself, which every module that holds it sees.
                rest = args[0].value[len(_FACADE) + 1 :]
                if args[0].value.startswith(_FACADE + ".") and "." not in rest:
                    rebound.add(rest)
            elif len(args) >= 2 and is_facade(args[0]) and isinstance(args[1], ast.Constant):
                rebound.add(str(args[1].value))
        elif isinstance(node, ast.Assign | ast.AugAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            rebound.update(
                t.attr for t in targets if isinstance(t, ast.Attribute) and is_facade(t.value)
            )
    return rebound


@pytest.mark.parametrize("name", _T0_MODULES)
def test_w4_02_orchestrator_reexports_every_name_of_a_t0_module(name: str) -> None:
    """``socr.pipeline.orchestrator.X`` stays the same object as the definition that moved."""
    import importlib

    from test_package_layering import _own_top_level_names

    facade = importlib.import_module(_FACADE)
    module = importlib.import_module(f"socr.pipeline.{name}")
    own = _own_top_level_names(_t0_tree(name))
    assert own, f"pipeline/{name}.py defines nothing"
    missing = object()

    def unwrapped(obj):
        # conftest's autouse P6 guard wraps the two bucket helpers on the facade.
        return getattr(obj, "__wrapped__", obj)

    drifted = sorted(
        n for n in own if unwrapped(getattr(facade, n, missing)) is not getattr(module, n)
    )
    assert not drifted, f"{_FACADE} does not re-export from pipeline/{name}.py: {drifted}"
    if hasattr(module, "logger"):
        assert module.logger.name == _FACADE


@pytest.mark.parametrize("name", _T0_MODULES)
def test_w4_02_t0_module_does_not_import_the_facade(name: str) -> None:
    """The facade sits on top. A T0 module importing it at import time is a cycle."""
    from test_package_layering import _module_scope_imports

    imports = _module_scope_imports(_t0_tree(name))
    assert _FACADE not in imports and "socr.pipeline.orchestrator" not in {
        i.rsplit(".", 1)[0] for i in imports
    }, f"pipeline/{name}.py imports the facade"
    assert "socr.pipeline" not in imports, f"pipeline/{name}.py imports the package (the facade)"


@pytest.mark.parametrize("name", (*_T0_MODULES, "orchestrator"))
def test_w4_02_t0_module_imports_first_in_a_fresh_interpreter(name: str) -> None:
    """No entry order may hit a half-initialised sibling."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": str(_SRC.parent)}
    done = subprocess.run(
        [sys.executable, "-c", f"import socr.pipeline.{name}"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_w4_02_names_tests_rebind_on_orchestrator_have_no_reader_in_a_t0_module() -> None:
    """A test that patches ``socr.pipeline.orchestrator.X`` changes the facade's global only.

    A function that reads ``X`` and lives in a T0 module would keep reading the real ``X``:
    the patch goes inert and the test passes without testing anything. So every reader of
    such a name stays in ``orchestrator.py``: ``_socr_source_digest`` (reads and writes
    ``_SOURCE_DIGEST_CACHE``), ``_pages_not_success`` (reads ``published_audit_passed``) and
    ``_under_page_ladder_budget`` (reads ``console``).

    (``_derive_disposition_buckets`` also stays, for a different reason: two tests parse
    ``orchestrator.py`` for its definition.)
    """
    import ast

    rebound: set[str] = set()
    for path in sorted(Path(__file__).resolve().parent.rglob("*.py")):
        source = path.read_text()
        if "orchestrator" in source:
            rebound |= _names_rebound_on_orchestrator(source)
    known = {"_SOURCE_DIGEST_CACHE", "_resume_skippable", "_RESUME_REPLAYED", "route_page"}
    assert known <= rebound, f"the scan missed known patches: {sorted(known - rebound)}"

    readers: dict[str, list[str]] = {}
    for name in _T0_MODULES:
        for node in _t0_tree(name).body:
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            read = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & rebound
            read.discard(node.name)
            if read:
                readers[f"pipeline/{name}.py::{node.name}"] = sorted(read)
    assert not readers, f"readers of names that tests patch on {_FACADE}: {readers}"


class _FacadeCanary(Exception):
    """Raised by a sentinel patched onto the facade; reaching it proves the patch is live."""


def _raise_canary(*args, **kwargs):
    raise _FacadeCanary


@pytest.mark.parametrize(
    "name", ["_manifest_versions", "_socr_source_digest", "_page_judge_prompt_digest"]
)
def test_w4_02_fingerprint_reads_the_facade_binding(monkeypatch, name: str) -> None:
    """A raising sentinel on ``orchestrator.<name>`` reaches the real ``_run_fingerprint``."""
    from socr.core.config import PipelineConfig
    from socr.pipeline import orchestrator as orch

    # A VLM page judge, so the fingerprint includes the page-judge prompt digest.
    pipe = UnifiedPipeline(
        PipelineConfig(
            primary_engine=EngineType.QWEN,
            local_engine=EngineType.QWEN,
            enabled_engines=[EngineType.QWEN],
        )
    )
    monkeypatch.setattr(pipe, "_resolve_judge_model", lambda *a, **k: "some-vlm-judge:1b")
    pipe._run_fingerprint()  # the unpatched call works
    monkeypatch.setattr(orch, name, _raise_canary)
    with pytest.raises(_FacadeCanary):
        pipe._run_fingerprint()


def test_w4_02_resume_allowlist_reads_the_facade_binding(monkeypatch) -> None:
    """Rebinding ``orchestrator._RESUME_REPLAYED`` changes what a resumed page replays."""
    from socr.pipeline import orchestrator as orch

    before = UnifiedPipeline.resume_restore_kinds()
    assert PROVIDER_EMPTY_RESPONSE_KIND in before
    monkeypatch.setattr(orch, "_RESUME_REPLAYED", {})
    assert PROVIDER_EMPTY_RESPONSE_KIND not in UnifiedPipeline.resume_restore_kinds()


def test_w4_02_source_digest_cache_reset_on_the_facade_is_live(monkeypatch) -> None:
    """``orchestrator._SOURCE_DIGEST_CACHE = None`` still forces a recomputation."""
    from socr.core import page_files
    from socr.pipeline import orchestrator as orch

    orch._socr_source_digest()  # the cache is filled
    resets = []
    real_reset = page_files.reset_source_digest_cache
    monkeypatch.setattr(
        page_files, "reset_source_digest_cache", lambda: (resets.append(1), real_reset())[1]
    )
    orch._socr_source_digest()
    assert resets == [], "a filled cache must not recompute"
    monkeypatch.setattr(orch, "_SOURCE_DIGEST_CACHE", None)
    assert len(orch._socr_source_digest()) == 64
    assert resets == [1], "the reset assigned on the facade was not seen by the reader"


def test_w4_02_a_real_run_reads_the_facade_bindings(tmp_path: Path, monkeypatch) -> None:
    """One real ``process()``: every patched module-level helper is called through the facade."""
    from socr.pipeline import orchestrator as orch

    called: set[str] = set()

    def spy(name: str):
        real = getattr(orch, name)

        def wrapper(*args, **kwargs):
            called.add(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(orch, name, wrapper)

    names = (
        "_resume_skippable",
        "_derive_disposition_buckets",
        "_derive_orthogonal_assemble_buckets",
        "_pages_not_success",
        "_PageStageClock",
    )
    for name in names:
        spy(name)
    pdf = _real_pdf(tmp_path, 1)
    _run(_native_first_pipeline(1), pdf, tmp_path, [])
    assert called == set(names), f"not read through the facade: {sorted(set(names) - called)}"
