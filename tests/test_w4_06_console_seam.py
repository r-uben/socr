"""W4-06: the console seam survives moving methods out of ``orchestrator.py``.

The suite intercepts pipeline console output by patching
``socr.pipeline.orchestrator.console`` (rebinding the module global) or
``socr.pipeline.orchestrator.console.print`` (patching the instance). A method
that moved into a lane mixin resolves the bare name ``console`` in its NEW
module, so a lane module holding its own ``Console()`` would leave every such
patch in place and intercepting nothing: the tests would keep passing while
asserting on output they no longer see.

These canaries use a sentinel that RAISES, so an inert patch cannot pass.
"""

from __future__ import annotations

import ast
import importlib
import pathlib
from types import SimpleNamespace

import pytest

import socr.pipeline.orchestrator as orchestrator
from socr.pipeline import _console

_PIPELINE_DIR = pathlib.Path(orchestrator.__file__).resolve().parent

# The two modules allowed to hold a console that is not the proxy: the seam the
# tests patch, and the proxy's own home.
_SEAM_OWNERS = {"orchestrator.py", "_console.py"}


class _Intercepted(Exception):
    """Raised by the sentinel: proof the patched seam was the one consulted."""


def _raise(*_args: object, **_kwargs: object) -> None:
    raise _Intercepted


def _reads_global_console(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.Name) and node.id == "console" and isinstance(node.ctx, ast.Load)
        for node in ast.walk(tree)
    )


def _console_using_lane_modules() -> list[str]:
    names = []
    for path in sorted(_PIPELINE_DIR.glob("*.py")):
        if path.name in _SEAM_OWNERS:
            continue
        if _reads_global_console(ast.parse(path.read_text(encoding="utf-8"))):
            names.append(path.stem)
    return names


_LANE_MODULES = _console_using_lane_modules()


def test_some_lane_module_prints() -> None:
    """Guard the guard: an empty parametrisation below would pass vacuously."""
    assert _LANE_MODULES, "no pipeline lane module reads `console`; the scan is broken"
    assert "page_artifacts" in _LANE_MODULES


@pytest.mark.parametrize("stem", _LANE_MODULES)
def test_lane_module_takes_console_from_the_seam_module(stem: str) -> None:
    """Every lane module's ``console`` is the proxy, bound by import, never rebuilt."""
    tree = ast.parse((_PIPELINE_DIR / f"{stem}.py").read_text(encoding="utf-8"))
    imported = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "socr.pipeline._console"
        and any(alias.name == "console" and alias.asname is None for alias in node.names)
    ]
    assert imported, f"{stem}.py reads `console` without importing it from socr.pipeline._console"
    rebinds = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if isinstance(target, ast.Name) and target.id == "console"
    ]
    assert not rebinds, f"{stem}.py rebinds `console` at lines {rebinds}"
    module = importlib.import_module(f"socr.pipeline.{stem}")
    assert module.console is _console.console


@pytest.mark.parametrize("stem", _LANE_MODULES)
def test_rebinding_orchestrator_console_reaches_the_lane_module(
    stem: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module(f"socr.pipeline.{stem}")
    monkeypatch.setattr(orchestrator, "console", SimpleNamespace(print=_raise))
    with pytest.raises(_Intercepted):
        module.console.print("x")


@pytest.mark.parametrize("stem", _LANE_MODULES)
def test_patching_orchestrator_console_print_reaches_the_lane_module(
    stem: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = importlib.import_module(f"socr.pipeline.{stem}")
    monkeypatch.setattr(orchestrator.console, "print", _raise)
    with pytest.raises(_Intercepted):
        module.console.print("x")


def _moved_method_prints() -> None:
    """Drive a method W4-06 moved into ``PageArtifactsMixin`` until it prints."""
    method = orchestrator.UnifiedPipeline._print_ran_without
    assert method.__module__ == "socr.pipeline.page_artifacts", (
        "this canary must drive a method that lives outside orchestrator.py"
    )
    method(SimpleNamespace(ran_without=["tesseract"]))


def test_moved_method_is_intercepted_by_rebinding_orchestrator_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(orchestrator, "console", SimpleNamespace(print=_raise))
    with pytest.raises(_Intercepted):
        _moved_method_prints()


def test_moved_method_is_intercepted_by_patching_orchestrator_console_print(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(orchestrator.console, "print", _raise)
    with pytest.raises(_Intercepted):
        _moved_method_prints()


def test_moved_method_prints_through_the_unpatched_console(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The difference the two tests above rely on: unpatched, it prints and returns."""
    _moved_method_prints()
    assert "tesseract" in capsys.readouterr().out
