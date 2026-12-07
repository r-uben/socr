"""W0b-01: AST surface-identity guard for the simplification refactor.

The refactor moves code out of the megafiles without changing it. This file pins,
against ``tests/fixtures/refactor_surface/baseline.json``:

1. The exact ``UnifiedPipeline`` attribute surface: every name defined by a class in
   its MRO (``object`` excluded) with its descriptor kind, and the rule that a name is
   defined by AT MOST ONE class of that MRO, so lane mixins cannot shadow each other.
2. A SHA-256 of ``ast.dump(node, include_attributes=False)`` for every top-level
   function and class method of the megafiles in ``MEGAFILES``.
3. That ``socr`` is imported from this checkout's ``src/`` tree (G0, inside pytest).

A pure move stays GREEN, any body edit turns RED. A baseline symbol missing from its
home file is located, in this order:

* ``SYMBOL_MAP`` (explicit rename or relocation), which must then match exactly;
* for ``UnifiedPipeline`` methods, the class of ``UnifiedPipeline.__mro__`` that now
  defines the name;
* otherwise any definition under ``src/socr`` with the same terminal name. The hash
  must be found among them.

The hash covers decorators, signature, docstring and body. It does not cover comments,
formatting, module-level statements or class-level assignments (only the name and kind
of the latter are pinned, for ``UnifiedPipeline``).

Updating the baseline (intentional non-pure-move tickets only, e.g. a dead-code
deletion): the ``--update-baseline`` helper is an environment variable, because a
pytest command-line flag can only be registered from ``conftest.py``::

    SOCR_REFACTOR_SURFACE_UPDATE_BASELINE=1 \
        ~/venvs/socr/bin/pytest -q tests/test_refactor_surface.py

That run rewrites the JSON and then FAILS ``test_baseline_was_not_rewritten_by_this_run``
on purpose, so a leaked variable can never produce a green, vacuous run. Re-run without
the variable, review the JSON diff, and commit it with the change that caused it.

Hermetic: stdlib ``ast`` plus one import of ``socr.pipeline.orchestrator``. No provider,
no pipeline run.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import sys
import types
from collections.abc import Callable, Mapping

import pytest

import socr
from socr.pipeline.orchestrator import UnifiedPipeline

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BASELINE_PATH = ROOT / "tests" / "fixtures" / "refactor_surface" / "baseline.json"
UPDATE_ENV = "SOCR_REFACTOR_SURFACE_UPDATE_BASELINE"

MEGAFILES = (
    "src/socr/pipeline/orchestrator.py",
    "src/socr/pipeline/agentic.py",
    "src/socr/core/manifest.py",
    "src/socr/core/verdict.py",
    "src/socr/core/born_digital.py",
    "src/socr/tables/reconstruct.py",
    "src/socr/tables/binding.py",
    "src/socr/figures/chart_reader.py",
    "src/socr/refinalize/tables.py",
    "src/socr/cli.py",
)

#: Explicit relocations the name-based search cannot follow (a rename, or a move that
#: also changes the owning class): ``(old file, old qualname) -> (new file, new qualname)``.
#: The hash at the destination must equal the baseline hash.
SYMBOL_MAP: dict[tuple[str, str], tuple[str, str]] = {}

_PIPELINE_HOME = "src/socr/pipeline/orchestrator.py"
_PIPELINE_PREFIX = "UnifiedPipeline."

#: Names the interpreter writes into every class namespace. Each mixin has its own, so
#: they are neither surface nor shadowing.
_CLASS_MACHINERY = frozenset(
    {"__module__", "__qualname__", "__doc__", "__dict__", "__weakref__", "__annotations__"}
)

Index = dict[str, dict[str, str]]


def _python_tag() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _function_hashes(source: str) -> dict[str, str]:
    """``qualname -> sha256`` for every function reachable without entering a function.

    Functions nested inside a function are part of their parent's dump. A qualname
    defined more than once (a property and its setter, an ``if``/``else`` pair) hashes
    the definitions together, in source order.
    """
    dumps: dict[str, list[str]] = {}

    def visit(owner: ast.AST, prefix: str) -> None:
        for node in ast.iter_child_nodes(owner):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                dumps.setdefault(prefix + node.name, []).append(
                    ast.dump(node, include_attributes=False)
                )
            elif isinstance(node, ast.ClassDef):
                visit(node, f"{prefix}{node.name}.")
            else:
                visit(node, prefix)

    visit(ast.parse(source), "")
    return {
        name: hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
        for name, parts in dumps.items()
    }


def _rel(path: pathlib.Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _build_index() -> Index:
    return {
        _rel(path): _function_hashes(path.read_text(encoding="utf-8"))
        for path in sorted((SRC / "socr").rglob("*.py"))
    }


def _terminal(qualname: str) -> str:
    return qualname.rsplit(".", 1)[-1]


def _mro_classes(cls: type) -> tuple[type, ...]:
    return tuple(c for c in cls.__mro__ if c is not object)


def _kind(value: object) -> str:
    if isinstance(value, staticmethod):
        return "staticmethod"
    if isinstance(value, classmethod):
        return "classmethod"
    if isinstance(value, property):
        return "property"
    if isinstance(value, types.FunctionType):
        return "function"
    return f"attribute:{type(value).__name__}"


def _definers(cls: type) -> dict[str, list[type]]:
    """Each surface name -> the MRO classes whose own namespace defines it."""
    out: dict[str, list[type]] = {}
    for klass in _mro_classes(cls):
        for name in vars(klass):
            if name not in _CLASS_MACHINERY:
                out.setdefault(name, []).append(klass)
    return out


def _surface(cls: type) -> dict[str, str]:
    return {name: _kind(vars(owners[0])[name]) for name, owners in _definers(cls).items()}


def _multiply_defined(cls: type) -> dict[str, list[str]]:
    return {
        name: [o.__qualname__ for o in owners]
        for name, owners in _definers(cls).items()
        if len(owners) > 1
    }


def _pipeline_mro_locator(name: str) -> tuple[str, str] | None:
    """Where ``UnifiedPipeline.<name>`` is defined now: ``(file, qualname)``."""
    owners = _definers(UnifiedPipeline).get(name)
    if not owners:
        return None
    owner = owners[0]
    module_file = sys.modules[owner.__module__].__file__
    assert module_file is not None, owner
    return _rel(pathlib.Path(module_file)), f"{owner.__qualname__}.{name}"


def _hash_problems(
    baseline: Mapping[str, Mapping[str, str]],
    index: Index,
    *,
    symbol_map: Mapping[tuple[str, str], tuple[str, str]],
    mro_locator: Callable[[str], tuple[str, str] | None],
) -> list[str]:
    """Every way the current tree departs from the baseline hashes. Empty == identical."""
    problems: list[str] = []
    by_terminal: dict[str, set[str]] = {}
    for hashes in index.values():
        for qualname, digest in hashes.items():
            by_terminal.setdefault(_terminal(qualname), set()).add(digest)

    for file, expected in baseline.items():
        for qualname, digest in expected.items():
            where = f"{file}::{qualname}"
            mapped = symbol_map.get((file, qualname))
            if mapped is not None:
                found = index.get(mapped[0], {}).get(mapped[1])
                if found != digest:
                    state = "is missing" if found is None else "has a different body"
                    problems.append(
                        f"AST hash mismatch: {where} -> SYMBOL_MAP {mapped[0]}::{mapped[1]} {state}"
                    )
                continue
            found = index.get(file, {}).get(qualname)
            if found is not None:
                if found != digest:
                    problems.append(f"AST hash mismatch: {where} body changed")
                continue
            method = qualname.removeprefix(_PIPELINE_PREFIX)
            if file == _PIPELINE_HOME and method != qualname and "." not in method:
                located = mro_locator(method)
                found = index.get(located[0], {}).get(located[1]) if located else None
                if found is None:
                    problems.append(f"AST hash mismatch: {where} is gone from the MRO")
                elif found != digest:
                    problems.append(
                        f"AST hash mismatch: {where} moved to {located[0]}::{located[1]} "
                        "with a different body"
                    )
                continue
            if digest not in by_terminal.get(_terminal(qualname), set()):
                problems.append(
                    f"AST hash mismatch: {where} left its file and no definition named "
                    f"{_terminal(qualname)!r} under src/socr has the baseline body"
                )

    known = {(_terminal(q), d) for expected in baseline.values() for q, d in expected.items()}
    mapped_targets = set(symbol_map.values())
    for file, expected in baseline.items():
        for qualname, digest in index.get(file, {}).items():
            if qualname in expected or (file, qualname) in mapped_targets:
                continue
            if (_terminal(qualname), digest) not in known:
                problems.append(f"AST hash mismatch: {file}::{qualname} is not in the baseline")
    return problems


def _current_baseline() -> dict[str, object]:
    index = _build_index()
    return {
        "python": _python_tag(),
        "unified_pipeline": dict(sorted(_surface(UnifiedPipeline).items())),
        "functions": {file: dict(sorted(index[file].items())) for file in MEGAFILES},
    }


def _write_baseline() -> None:
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(
        json.dumps(_current_baseline(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@pytest.fixture(scope="module")
def baseline() -> dict:
    if os.environ.get(UPDATE_ENV):
        _write_baseline()
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def _report(problems: list[str]) -> str:
    return (
        f"{len(problems)} problem(s). A pure move must not change a body; for an intended "
        f"change see the module docstring ({UPDATE_ENV}).\n" + "\n".join(problems)
    )


def test_socr_is_imported_from_this_checkout(request: pytest.FixtureRequest) -> None:
    imported = pathlib.Path(socr.__file__).resolve()
    rootdir_src = (request.config.rootpath / "src").resolve()
    assert imported.is_relative_to(rootdir_src), (imported, rootdir_src)
    assert imported.is_relative_to(SRC), (imported, SRC)


def test_baseline_was_not_rewritten_by_this_run() -> None:
    assert not os.environ.get(UPDATE_ENV), (
        f"{UPDATE_ENV} is set: the baseline was rewritten. Re-run without it."
    )


def test_baseline_covers_every_megafile(baseline: dict) -> None:
    assert sorted(baseline["functions"]) == sorted(MEGAFILES)
    assert all(baseline["functions"][file] for file in MEGAFILES)


def test_unified_pipeline_attribute_surface_is_identical(baseline: dict) -> None:
    expected: dict[str, str] = baseline["unified_pipeline"]
    current = _surface(UnifiedPipeline)
    problems = [f"removed: {n} ({expected[n]})" for n in sorted(expected.keys() - current.keys())]
    problems += [f"added: {n} ({current[n]})" for n in sorted(current.keys() - expected.keys())]
    problems += [
        f"kind changed: {n} {expected[n]} -> {current[n]}"
        for n in sorted(expected.keys() & current.keys())
        if expected[n] != current[n]
    ]
    assert not problems, _report(problems)


def test_unified_pipeline_names_have_one_definer() -> None:
    assert _multiply_defined(UnifiedPipeline) == {}


def test_megafile_function_bodies_are_identical(baseline: dict) -> None:
    assert baseline["python"] == _python_tag(), (
        f"baseline hashed on Python {baseline['python']}, running {_python_tag()}: "
        "ast.dump output is version-specific"
    )
    problems = _hash_problems(
        baseline["functions"],
        _build_index(),
        symbol_map=SYMBOL_MAP,
        mro_locator=_pipeline_mro_locator,
    )
    assert not problems, _report(problems)


# --- The guard's own logic, on synthetic inputs -------------------------------------

_BODY_A = "def f(x):\n    return x + 1\n"
_BODY_B = "def f(x):\n    return x + 2\n"
_HASH_A = _function_hashes(_BODY_A)["f"]
_HASH_B = _function_hashes(_BODY_B)["f"]


def _problems(baseline: dict, index: Index, **kwargs) -> list[str]:
    kwargs.setdefault("symbol_map", {})
    kwargs.setdefault("mro_locator", lambda name: None)
    return _hash_problems(baseline, index, **kwargs)


def test_hash_ignores_layout_and_comments_but_not_the_body() -> None:
    assert _function_hashes("def f(x):  # note\n\n    return (x + 1)\n")["f"] == _HASH_A
    assert _HASH_A != _HASH_B


def test_hash_keys_methods_by_class_and_joins_redefinitions() -> None:
    source = (
        "class C:\n"
        "    @property\n"
        "    def p(self):\n"
        "        return 1\n"
        "    @p.setter\n"
        "    def p(self, v):\n"
        "        pass\n"
        "if True:\n"
        "    def g():\n"
        "        def inner():\n"
        "            pass\n"
    )
    assert sorted(_function_hashes(source)) == ["C.p", "g"]
    assert (
        _function_hashes(source)["C.p"] != _function_hashes(source.replace("pass", "v", 1))["C.p"]
    )


def test_unchanged_tree_has_no_problems() -> None:
    assert _problems({"a.py": {"f": _HASH_A}}, {"a.py": {"f": _HASH_A}}) == []


def test_body_edit_in_place_is_a_problem() -> None:
    assert len(_problems({"a.py": {"f": _HASH_A}}, {"a.py": {"f": _HASH_B}})) == 1


def test_pure_move_to_another_module_is_not_a_problem() -> None:
    index = {"a.py": {}, "pkg/b.py": {"f": _HASH_A}}
    assert _problems({"a.py": {"f": _HASH_A}}, index) == []


def test_move_with_a_body_edit_or_a_deletion_is_a_problem() -> None:
    baseline = {"a.py": {"f": _HASH_A}}
    assert len(_problems(baseline, {"a.py": {}, "pkg/b.py": {"f": _HASH_B}})) == 1
    assert len(_problems(baseline, {"a.py": {}})) == 1
    # Same body under another name is a rename, which needs SYMBOL_MAP.
    assert len(_problems(baseline, {"a.py": {}, "pkg/b.py": {"g": _HASH_A}})) == 1


def test_symbol_map_follows_a_rename_and_still_checks_the_body() -> None:
    baseline = {"a.py": {"f": _HASH_A}}
    symbol_map = {("a.py", "f"): ("pkg/b.py", "g")}
    assert (
        _problems(baseline, {"a.py": {}, "pkg/b.py": {"g": _HASH_A}}, symbol_map=symbol_map) == []
    )
    assert (
        len(_problems(baseline, {"a.py": {}, "pkg/b.py": {"g": _HASH_B}}, symbol_map=symbol_map))
        == 1
    )


def test_pipeline_method_is_followed_through_the_mro_only() -> None:
    baseline = {_PIPELINE_HOME: {"UnifiedPipeline.f": _HASH_A}}
    index = {_PIPELINE_HOME: {}, "lane.py": {"Lane.f": _HASH_A}, "other.py": {"f": _HASH_A}}

    def to_lane(name: str) -> tuple[str, str]:
        return "lane.py", f"Lane.{name}"

    assert _problems(baseline, index, mro_locator=to_lane) == []
    # An identical body somewhere outside the MRO does not count.
    assert len(_problems(baseline, index)) == 1
    index["lane.py"] = {"Lane.f": _HASH_B}
    assert len(_problems(baseline, index, mro_locator=to_lane)) == 1


def test_new_function_in_a_megafile_is_a_problem_unless_it_moved_in() -> None:
    baseline = {"a.py": {"f": _HASH_A}, "b.py": {"h": _HASH_B}}
    moved_in = {"a.py": {"f": _HASH_A, "h": _HASH_B}, "b.py": {}}
    assert _problems(baseline, moved_in) == []
    brand_new = {"a.py": {"f": _HASH_A, "h": _HASH_A}, "b.py": {"h": _HASH_B}}
    assert len(_problems(baseline, brand_new)) == 1


def test_shadowed_name_and_descriptor_kinds_are_reported() -> None:
    class LaneA:
        def run(self) -> None: ...

        @staticmethod
        def helper() -> None: ...

    class LaneB:
        def run(self) -> None: ...

        @classmethod
        def build(cls) -> None: ...

        @property
        def size(self) -> int:
            return 0

        limit = 3

    class Pipeline(LaneA, LaneB):
        pass

    assert list(_multiply_defined(Pipeline)) == ["run"]
    assert _surface(Pipeline) == {
        "run": "function",
        "helper": "staticmethod",
        "build": "classmethod",
        "size": "property",
        "limit": "attribute:int",
    }
