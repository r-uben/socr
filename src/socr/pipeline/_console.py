"""The shared console seam for ``socr.pipeline`` lane mixins.

W4-06 (T3-01). ``socr.pipeline.orchestrator.console`` is the seam the test
suite patches, two ways: by rebinding the module global
(``orchestrator.console = Console(file=...)``) and by patching a method on the
instance (``patch.object(orchestrator.console, "print")``). A method that moved
out of ``orchestrator.py`` resolves the bare name ``console`` in its new
module's globals, so a plain ``console = Console()`` there would make every
such patch silently inert for the moved code.

Every lane module therefore imports ``console`` from here. It is a proxy that
looks up ``socr.pipeline.orchestrator.console`` on EVERY attribute access, so
both patch styles keep intercepting. The lookup goes through ``sys.modules``,
not an import, because ``orchestrator`` imports the lane modules.
"""

from __future__ import annotations

import sys
from typing import Any

from rich.console import Console

_ORCHESTRATOR_MODULE = "socr.pipeline.orchestrator"

# Used only when a lane module prints before ``orchestrator`` was ever imported
# (a mixin exercised on its own). One instance, so such output shares a console.
_standalone_console = Console()


class _OrchestratorConsoleProxy:
    """Delegate every attribute to the live ``socr.pipeline.orchestrator.console``."""

    def __getattr__(self, name: str) -> Any:
        orch = sys.modules.get(_ORCHESTRATOR_MODULE)
        target = getattr(orch, "console", None) if orch is not None else None
        if target is None:
            target = _standalone_console
        return getattr(target, name)


console: Any = _OrchestratorConsoleProxy()
