"""W0b-01: AST surface-identity guard for the simplification refactor.

The refactor moves code out of the megafiles without changing it. This file pins,
against ``tests/fixtures/refactor_surface/baseline.json``:

1. The exact ``UnifiedPipeline`` attribute surface: every name defined by a class in
   its MRO (``object`` excluded) with its descriptor kind, and the rule that a name is
   defined by AT MOST ONE class of that MRO, so lane mixins cannot shadow each other.
2. For every top-level function and class method of the megafiles in ``MEGAFILES``, a
   ``<descriptor>:<sha256>`` pair. The hash is over the function's AST (decorators other
   than ``staticmethod``/``classmethod``, signature, docstring up to its indentation,
   body). The descriptor
   (``staticmethod``, ``classmethod`` or ``function``) is pinned separately, so a static
   method may become a plain module function behind a ``staticmethod(mod.fn)`` alias.
3. That ``socr`` is imported from this checkout's ``src/`` tree (G0, inside pytest).

A pure move stays GREEN, any body edit turns RED. A baseline symbol with no ``def`` left
in its home file must resolve to the implementation that actually replaced it:

* through its original address at runtime: the home module is imported and the qualname
  is looked up statically, which follows a re-export, a mixin in the MRO, and a
  ``staticmethod``/``classmethod``/``property`` alias down to the function behind it;
* failing that, through an explicit ``SYMBOL_MAP`` entry.

The baseline hash must be found at that destination and the descriptor at the original
address must be unchanged. A definition that merely has the same name somewhere else
does not count: with no alias and no map entry the symbol is reported as gone.

Not covered: comments, formatting, module-level statements, class-level assignments
(only the name and kind of the latter are pinned, for ``UnifiedPipeline``).

The AST text is this file's own canonical form, not ``ast.dump``: fields that are
``None`` or an empty list are omitted, which is the only difference between the node
layouts of the supported interpreters (3.12 adds an empty ``type_params``). One baseline
therefore serves Python 3.11 and 3.12.

Updating the baseline (intentional non-pure-move tickets only, e.g. a dead-code
deletion): the ``--update-baseline`` helper is an environment variable, because a
pytest command-line flag can only be registered from ``conftest.py``::

    SOCR_REFACTOR_SURFACE_UPDATE_BASELINE=1 \\
        ~/venvs/socr/bin/pytest -q tests/test_refactor_surface.py

That run rewrites the JSON and then FAILS ``test_baseline_was_not_rewritten_by_this_run``
on purpose, so a leaked variable can never produce a green, vacuous run. Re-run without
the variable, review the JSON diff, and commit it with the change that caused it. An
update keeps every relocated symbol that still resolves, under its original key, so a
function that already moved out of a megafile stays guarded.

Hermetic: stdlib ``ast`` plus imports of ``socr`` modules. No provider, no pipeline run.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import inspect
import json
import os
import pathlib
import sys
import textwrap
import types
from collections.abc import Mapping
from dataclasses import dataclass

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

Location = tuple[str, str]  # (file relative to the tree root, qualname)

#: Relocations that leave nothing behind at the original address (every caller was
#: repointed, so there is no re-export or alias to follow): ``old location -> new
#: location``. The body at the destination must equal the baseline body.
SYMBOL_MAP: dict[Location, Location] = {}

#: Decorators that are a property of the class slot, not of the implementation.
_DESCRIPTORS = ("staticmethod", "classmethod")

#: Names the interpreter writes into every class namespace. Each mixin has its own, so
#: they are neither surface nor shadowing.
_CLASS_MACHINERY = frozenset(
    {"__module__", "__qualname__", "__doc__", "__dict__", "__weakref__", "__annotations__"}
)

_MISSING = object()

Symbols = dict[str, str]  # qualname -> "<descriptor>:<sha256>"
Index = dict[str, Symbols]


@dataclass(frozen=True)
class Tree:
    """A source tree: ``root/src_dir/package``. Baseline paths are relative to ``root``."""

    root: pathlib.Path
    package: str
    src_dir: str = "src"

    def rel(self, path: str | pathlib.Path) -> str | None:
        try:
            return pathlib.Path(path).resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return None

    def module_name(self, file: str) -> str:
        parts = list(pathlib.PurePosixPath(file).relative_to(self.src_dir).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts)


SOCR_TREE = Tree(ROOT, "socr")


# --- AST side: what is written in the files ------------------------------------------


def _canonical(node: object) -> str:
    """Version-stable text of an AST: no positions, no ``None`` or empty-list fields."""
    if isinstance(node, ast.AST):
        fields = ", ".join(
            f"{name}={_canonical(value)}"
            for name, value in ast.iter_fields(node)
            if value is not None and value != []
        )
        return f"{type(node).__name__}({fields})"
    if isinstance(node, list):
        return "[" + ", ".join(_canonical(item) for item in node) + "]"
    return repr(node)


def _is_descriptor(decorator: ast.expr) -> bool:
    return isinstance(decorator, ast.Name) and decorator.id in _DESCRIPTORS


def _clean_docstring(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
    """Replace a docstring by its ``inspect.cleandoc`` form, in place.

    A method that becomes a module function is dedented, and the continuation lines of
    its docstring with it. That changes the raw string and nothing else.
    """
    first = node.body[0]
    if (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        first.value.value = inspect.cleandoc(first.value.value)


def _symbols(source: str) -> Symbols:
    """``qualname -> "<descriptor>:<sha256>"`` for every function not nested in a function.

    Functions nested inside a function are part of their parent's hash. A qualname
    defined more than once (a property and its setter, an ``if``/``else`` pair) hashes
    the definitions together, in source order.
    """
    found: dict[str, tuple[str, list[str]]] = {}

    def visit(owner: ast.AST, prefix: str) -> None:
        for node in ast.iter_child_nodes(owner):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                kinds = [d.id for d in node.decorator_list if _is_descriptor(d)]
                bare = copy.copy(node)
                bare.decorator_list = [d for d in node.decorator_list if not _is_descriptor(d)]
                entry = found.setdefault(
                    prefix + node.name, (kinds[0] if kinds else "function", [])
                )
                entry[1].append(_canonical(bare))
            elif isinstance(node, ast.ClassDef):
                visit(node, f"{prefix}{node.name}.")
            else:
                visit(node, prefix)

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            _clean_docstring(node)
    visit(tree, "")
    return {
        name: f"{kind}:{hashlib.sha256(chr(10).join(parts).encode('utf-8')).hexdigest()}"
        for name, (kind, parts) in found.items()
    }


def _build_index(tree: Tree) -> Index:
    package = tree.root / tree.src_dir / tree.package
    index: Index = {}
    for path in sorted(package.rglob("*.py")):
        rel = tree.rel(path)
        assert rel is not None, path
        index[rel] = _symbols(path.read_text(encoding="utf-8"))
    return index


def _digest(pinned: str) -> str:
    return pinned.partition(":")[2]


# --- Runtime side: what a name is bound to -------------------------------------------


def _slot_kind(raw: object) -> str:
    if isinstance(raw, staticmethod):
        return "staticmethod"
    if isinstance(raw, classmethod):
        return "classmethod"
    return "function"


def _implementations(raw: object) -> list[types.FunctionType]:
    """The plain functions behind whatever a name is bound to (empty if not functions)."""
    if isinstance(raw, staticmethod | classmethod):
        candidates: list[object] = [raw.__func__]
    elif isinstance(raw, property):
        candidates = [f for f in (raw.fget, raw.fset, raw.fdel) if f is not None]
    elif not isinstance(raw, types.FunctionType) and callable(getattr(raw, "callback", None)):
        candidates = [raw.callback]  # a click command wraps its function as ``callback``
    else:
        candidates = [raw]
    functions = [inspect.unwrap(c) if callable(c) else c for c in candidates]
    if not functions or not all(isinstance(f, types.FunctionType) for f in functions):
        return []
    return functions  # type: ignore[return-value]


def _facade(tree: Tree, file: str, qualname: str) -> tuple[str, Location] | None:
    """Follow the ORIGINAL address at runtime: ``(descriptor there, implementation location)``.

    ``None`` when the address no longer leads to exactly one function definition inside
    the tree: the module or name is gone, or it is bound to something else.
    """
    try:
        module = importlib.import_module(tree.module_name(file))
    except ImportError:
        return None
    first, *rest = qualname.split(".")
    raw = vars(module).get(first, _MISSING)
    for part in rest:
        if not isinstance(raw, type):
            return None
        raw = inspect.getattr_static(raw, part, _MISSING)
    locations = {
        (tree.rel(function.__code__.co_filename), function.__qualname__)
        for function in _implementations(raw)
    }
    if len(locations) != 1:
        return None
    location = locations.pop()
    if location[0] is None:
        return None
    return _slot_kind(raw), (location[0], location[1])


def _resolve(
    tree: Tree, file: str, qualname: str, symbol_map: Mapping[Location, Location]
) -> tuple[str | None, Location] | None:
    """Where a symbol that left its home file lives now, and the descriptor left behind."""
    facade = _facade(tree, file, qualname)
    if facade is not None:
        return facade
    mapped = symbol_map.get((file, qualname))
    return (None, mapped) if mapped is not None else None


# --- Comparison and regeneration -----------------------------------------------------


def _problems(
    tree: Tree, baseline: Mapping[str, Mapping[str, str]], symbol_map: Mapping[Location, Location]
) -> list[str]:
    """Every way the current tree departs from the baseline. Empty == identical."""
    index = _build_index(tree)
    problems: list[str] = []
    destinations: set[Location] = set()

    for file, expected in baseline.items():
        here = index.get(file, {})
        for qualname, pinned in expected.items():
            where = f"AST hash mismatch: {file}::{qualname}"
            if qualname in here:
                if here[qualname] != pinned:
                    problems.append(f"{where} body or descriptor changed")
                continue
            resolved = _resolve(tree, file, qualname, symbol_map)
            if resolved is None:
                problems.append(
                    f"{where} is gone: no def in its file, its original address does not "
                    "lead to a function, and SYMBOL_MAP has no entry"
                )
                continue
            slot_kind, destination = resolved
            destinations.add(destination)
            to = f"{destination[0]}::{destination[1]}"
            found = index.get(destination[0], {}).get(destination[1])
            if found is None:
                problems.append(f"{where} resolves to {to}, which defines no function")
            elif _digest(found) != _digest(pinned):
                problems.append(f"{where} moved to {to} with a different body")
            elif slot_kind is not None and slot_kind != pinned.partition(":")[0]:
                problems.append(
                    f"{where} descriptor changed {pinned.partition(':')[0]} -> {slot_kind}"
                )

    for file, expected in baseline.items():
        for qualname in index.get(file, {}):
            if qualname not in expected and (file, qualname) not in destinations:
                problems.append(f"AST hash mismatch: {file}::{qualname} is not in the baseline")
    return problems


def _snapshot(
    tree: Tree,
    files: tuple[str, ...],
    previous: Mapping[str, Mapping[str, str]],
    symbol_map: Mapping[Location, Location],
) -> dict[str, Symbols]:
    """Current symbols of ``files``, plus every ``previous`` symbol that moved out and
    still resolves, re-pinned at its destination under its original key."""
    index = _build_index(tree)
    out: dict[str, Symbols] = {}
    for file in files:
        current = dict(index.get(file, {}))
        for qualname, pinned in previous.get(file, {}).items():
            if qualname in current:
                continue
            resolved = _resolve(tree, file, qualname, symbol_map)
            if resolved is None:
                continue
            slot_kind, destination = resolved
            found = index.get(destination[0], {}).get(destination[1])
            if found is not None:
                kind = slot_kind or pinned.partition(":")[0]
                current[qualname] = f"{kind}:{_digest(found)}"
        out[file] = dict(sorted(current.items()))
    return out


# --- UnifiedPipeline surface ---------------------------------------------------------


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
    for klass in cls.__mro__:
        if klass is object:
            continue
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


# --- Baseline file -------------------------------------------------------------------


def _write_baseline() -> None:
    previous = {}
    if BASELINE_PATH.exists():
        previous = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))["functions"]
    document = {
        "unified_pipeline": dict(sorted(_surface(UnifiedPipeline).items())),
        "functions": _snapshot(SOCR_TREE, MEGAFILES, previous, SYMBOL_MAP),
    }
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@pytest.fixture
def unpatched(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo the patches ``conftest.py`` autouse fixtures put on ``socr`` for every test.

    The guard reads what names are really bound to. ``conftest.py`` replaces
    ``UnifiedPipeline._figure_description_ask`` (and sets it on ``UnifiedPipeline``
    itself, which would read as shadowing once that method lives in a mixin). Nothing
    here runs a pipeline, so the protections those patches provide are not needed.
    """
    monkeypatch.undo()


_REWRITTEN: list[bool] = []


@pytest.fixture
def baseline(unpatched: None) -> dict:
    if os.environ.get(UPDATE_ENV) and not _REWRITTEN:
        _write_baseline()
        _REWRITTEN.append(True)
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def _report(problems: list[str]) -> str:
    return (
        f"{len(problems)} problem(s). A pure move must not change a body; for an intended "
        f"change see the module docstring ({UPDATE_ENV}).\n" + "\n".join(problems)
    )


# --- The guard -----------------------------------------------------------------------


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


def test_unified_pipeline_names_have_one_definer(unpatched: None) -> None:
    assert _multiply_defined(UnifiedPipeline) == {}


def test_megafile_function_bodies_are_identical(baseline: dict) -> None:
    problems = _problems(SOCR_TREE, baseline["functions"], SYMBOL_MAP)
    assert not problems, _report(problems)


def test_runtime_lookup_finds_every_baseline_symbol_where_the_ast_does(baseline: dict) -> None:
    """The locator a moved symbol depends on, proven on the real code before any move:
    each symbol still defined in its home file must be found there, with the same
    descriptor, by following its address at runtime."""
    index = _build_index(SOCR_TREE)
    wrong = []
    checked = 0
    for file, expected in baseline["functions"].items():
        for qualname, pinned in expected.items():
            if qualname not in index.get(file, {}):
                continue
            checked += 1
            if _facade(SOCR_TREE, file, qualname) != (pinned.partition(":")[0], (file, qualname)):
                wrong.append(f"{file}::{qualname} -> {_facade(SOCR_TREE, file, qualname)}")
    assert checked
    assert not wrong, "\n".join(wrong)


# --- The guard's own logic, on a real package written to disk ------------------------


def test_canonical_text_is_pinned_and_free_of_version_specific_fields() -> None:
    # 3.12 gives FunctionDef an empty ``type_params``; 3.11 has no such field. The literal
    # below is what both must produce.
    node = ast.parse("def f(x):\n    return x\n").body[0]
    assert _canonical(node) == (
        "FunctionDef(name='f', args=arguments(args=[arg(arg='x')]), "
        "body=[Return(value=Name(id='x', ctx=Load()))])"
    )


def test_hash_ignores_layout_and_comments_but_not_the_body() -> None:
    plain = _symbols("def f(x):\n    return x + 1\n")["f"]
    assert _symbols("def f(x):  # note\n\n    return (x + 1)\n")["f"] == plain
    assert _symbols("def f(x):\n    return x + 2\n")["f"] != plain


def test_hash_separates_the_descriptor_from_the_implementation() -> None:
    static = _symbols("class C:\n    @staticmethod\n    def f(x):\n        return x\n")["C.f"]
    plain = _symbols("def f(x):\n    return x\n")["f"]
    assert (static.split(":")[0], plain.split(":")[0]) == ("staticmethod", "function")
    assert _digest(static) == _digest(plain)
    cached = _symbols("@cache\ndef f(x):\n    return x\n")["f"]
    assert _digest(cached) != _digest(plain)


def test_hash_ignores_docstring_indentation_but_not_docstring_text() -> None:
    method = (
        'class C:\n    def f(x):\n        """One.\n\n        Two.\n        """\n        return x\n'
    )
    function = 'def f(x):\n    """One.\n\n    Two.\n    """\n    return x\n'
    assert _digest(_symbols(method)["C.f"]) == _digest(_symbols(function)["f"])
    assert _symbols(function)["f"] != _symbols(function.replace("Two", "Three"))["f"]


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
    assert sorted(_symbols(source)) == ["C.p", "g"]
    assert _symbols(source)["C.p"] != _symbols(source.replace("pass", "v", 1))["C.p"]


class _Package:
    """A throwaway importable package whose files a test rewrites between checks."""

    def __init__(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.name = f"surfacepkg_{tmp_path.name.replace('-', '_')}"
        self.tree = Tree(tmp_path, self.name)
        self._dir = tmp_path / "src" / self.name
        self._dir.mkdir(parents=True)
        self._monkeypatch = monkeypatch
        monkeypatch.syspath_prepend(str(tmp_path / "src"))
        monkeypatch.setattr(sys, "dont_write_bytecode", True)

    def path(self, module: str) -> str:
        return f"src/{self.name}/{module}.py"

    def write(self, **modules: str | None) -> None:
        """Write (or, with ``None``, delete) modules, then forget every imported copy."""
        (self._dir / "__init__.py").touch()
        for module, source in modules.items():
            target = self._dir / f"{module}.py"
            if source is None:
                target.unlink()
            else:
                target.write_text(textwrap.dedent(source).replace("PKG", self.name))
        for loaded in [m for m in sys.modules if m.split(".")[0] == self.name]:
            self._monkeypatch.delitem(sys.modules, loaded)
        importlib.invalidate_caches()

    def snapshot(self, *modules: str, previous: Mapping | None = None) -> dict[str, Symbols]:
        return _snapshot(self.tree, tuple(self.path(m) for m in modules), previous or {}, {})

    def problems(self, baseline: Mapping, symbol_map: Mapping | None = None) -> list[str]:
        return _problems(self.tree, baseline, symbol_map or {})


@pytest.fixture
def pkg(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> _Package:
    return _Package(tmp_path, monkeypatch)


_MEGA = """
    def keep(x):
        return x

    def f(x):
        return x + 1

    class Pipeline:
        def run(self):
            return 1

        @staticmethod
        def note(x):
            '''Summary line.

            A continuation line, re-indented when the method leaves its class.
            '''
            return x

        @classmethod
        def build(cls, x):
            return cls, x
"""
#: ``_MEGA`` without ``f``.
_MEGA_NO_F = _MEGA.replace("    def f(x):\n        return x + 1\n\n", "")
#: A different module that happens to define an identical ``f``.
_UNRELATED_TWIN = "def f(x):\n    return x + 1\n"
#: ``_MEGA`` with the static and class methods replaced by aliases to module functions.
_MEGA_ALIASED = """
    from PKG import notes

    def keep(x):
        return x

    def f(x):
        return x + 1

    class Pipeline:
        def run(self):
            return 1

        note = staticmethod(notes.note)
        build = classmethod(notes.build)
"""
_NOTES = """
    def note(x):
        '''Summary line.

        A continuation line, re-indented when the method leaves its class.
        '''
        return x

    def build(cls, x):
        return cls, x
"""


def test_unchanged_tree_has_no_problems(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    assert pkg.problems(pkg.snapshot("mega")) == []


def test_body_edit_in_place_is_a_problem(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    baseline = pkg.snapshot("mega")
    pkg.write(mega=_MEGA.replace("return x + 1", "return x + 2"))
    assert len(pkg.problems(baseline)) == 1


def test_deletion_is_a_problem_even_with_an_identical_unrelated_definition(pkg: _Package) -> None:
    pkg.write(mega=_MEGA, other=_UNRELATED_TWIN)
    baseline = pkg.snapshot("mega")
    pkg.write(mega=_MEGA_NO_F)
    problems = pkg.problems(baseline)
    assert len(problems) == 1 and "::f is gone" in problems[0]


def test_function_moved_behind_a_reexport_is_followed_to_its_body(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    baseline = pkg.snapshot("mega")
    reexporting = "from PKG.moved import f\n" + textwrap.dedent(_MEGA_NO_F)
    pkg.write(mega=reexporting, moved=_UNRELATED_TWIN)
    assert pkg.problems(baseline) == []
    pkg.write(moved=_UNRELATED_TWIN.replace("x + 1", "x + 2"))
    problems = pkg.problems(baseline)
    assert len(problems) == 1 and "different body" in problems[0]
    # The re-export decides: an identical body in a module it does not point to is not it.
    pkg.write(other=_UNRELATED_TWIN)
    assert len(pkg.problems(baseline)) == 1


def test_move_without_a_reexport_needs_symbol_map_and_still_checks_the_body(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    baseline = pkg.snapshot("mega")
    pkg.write(mega=_MEGA_NO_F, moved=_UNRELATED_TWIN)
    assert len(pkg.problems(baseline)) == 1
    symbol_map = {(pkg.path("mega"), "f"): (pkg.path("moved"), "f")}
    assert pkg.problems(baseline, symbol_map) == []
    pkg.write(moved=_UNRELATED_TWIN.replace("x + 1", "x + 2"))
    assert len(pkg.problems(baseline, symbol_map)) == 1
    pkg.write(moved=None)
    assert len(pkg.problems(baseline, symbol_map)) == 1


def test_method_moved_to_a_mixin_is_followed_through_the_mro(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    baseline = pkg.snapshot("mega")
    lane = "class Lane:\n    def run(self):\n        return 1\n"
    mixed = textwrap.dedent(_MEGA).replace(
        "class Pipeline:\n    def run(self):\n        return 1\n\n", "class Pipeline(Lane):\n"
    )
    assert mixed != textwrap.dedent(_MEGA)
    pkg.write(mega="from PKG.lane import Lane\n" + mixed, lane=lane)
    assert pkg.problems(baseline) == []
    pkg.write(lane=lane.replace("return 1", "return 2"))
    assert len(pkg.problems(baseline)) == 1


def test_static_and_class_methods_extracted_behind_aliases_are_a_pure_move(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    baseline = pkg.snapshot("mega")
    pkg.write(mega=_MEGA_ALIASED, notes=_NOTES)
    assert pkg.problems(baseline) == []


def test_extracted_method_with_an_edited_body_is_a_problem(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    baseline = pkg.snapshot("mega")
    pkg.write(mega=_MEGA_ALIASED, notes=_NOTES.replace("return x\n", "return x or 0\n"))
    problems = pkg.problems(baseline)
    assert len(problems) == 1 and "Pipeline.note moved to" in problems[0]


def test_alias_pointed_at_another_function_is_a_problem(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    baseline = pkg.snapshot("mega")
    # ``notes.note`` is intact; the alias now leads to a same-named impostor.
    impostor = "def note(x):\n    return None\n"
    retargeted = _MEGA_ALIASED.replace(
        "staticmethod(notes.note)", "staticmethod(impostor.note)"
    ).replace("from PKG import notes", "from PKG import impostor, notes")
    pkg.write(mega=retargeted, notes=_NOTES, impostor=impostor)
    problems = pkg.problems(baseline)
    assert len(problems) == 1 and "impostor.py::note with a different body" in problems[0]


def test_alias_with_the_wrong_descriptor_is_a_problem(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    baseline = pkg.snapshot("mega")
    pkg.write(mega=_MEGA_ALIASED.replace("staticmethod(notes.note)", "notes.note"), notes=_NOTES)
    problems = pkg.problems(baseline)
    assert len(problems) == 1 and "descriptor changed staticmethod -> function" in problems[0]


def test_baseline_update_keeps_guarding_a_function_that_already_moved(pkg: _Package) -> None:
    pkg.write(mega=_MEGA)
    baseline = pkg.snapshot("mega")
    # 1. Pure move of the static and class methods.
    pkg.write(mega=_MEGA_ALIASED, notes=_NOTES)
    assert pkg.problems(baseline) == []
    # 2. Unrelated intentional deletion of ``f``, then the documented regeneration.
    pkg.write(mega=_MEGA_ALIASED.replace("    def f(x):\n        return x + 1\n\n", ""))
    assert len(pkg.problems(baseline)) == 1
    updated = pkg.snapshot("mega", previous=baseline)
    home = updated[pkg.path("mega")]
    assert sorted(home) == ["Pipeline.build", "Pipeline.note", "Pipeline.run", "keep"]
    assert home["Pipeline.note"] == baseline[pkg.path("mega")]["Pipeline.note"]
    assert pkg.problems(updated) == []
    # 3. Editing the moved body is still caught.
    pkg.write(notes=_NOTES.replace("return x\n", "return x or 0\n"))
    assert len(pkg.problems(updated)) == 1


def test_new_function_in_a_megafile_is_a_problem_unless_it_moved_in(pkg: _Package) -> None:
    pkg.write(mega=_MEGA, second="def h():\n    return 0\n")
    baseline = pkg.snapshot("mega", "second")
    pkg.write(
        mega=textwrap.dedent(_MEGA) + "\ndef h():\n    return 0\n",
        second="from PKG.mega import h\n",
    )
    assert pkg.problems(baseline) == []
    pkg.write(
        mega=textwrap.dedent(_MEGA) + "\ndef brand_new():\n    return 0\n",
        second="def h():\n    return 0\n",
    )
    problems = pkg.problems(baseline)
    assert len(problems) == 1 and "brand_new is not in the baseline" in problems[0]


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
