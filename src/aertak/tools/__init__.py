"""The tools the studio can run, found by looking: every module here, and every ``.py`` file in
``~/.aertak/tools``, that holds a ``TOOL``."""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil

from aertak.tools.base import (ALIGN, DSM, ORTHO, PRODUCTS, REFINE, STEP_TITLES, STEPS, TRAIN, Setting,
                               Tool)

__all__ = ["ALIGN", "DSM", "ORTHO", "PRODUCTS", "REFINE", "STEPS", "STEP_TITLES", "TRAIN", "Setting",
           "Tool", "all_tools", "tool", "tools_for"]

_found: dict[str, Tool] = {}


def all_tools(reload: bool = False) -> dict[str, Tool]:
    if _found and not reload:
        return _found
    from aertak.config import HOME
    _found.clear()
    modules = [importlib.import_module(f"{__name__}.{m.name}")
               for m in pkgutil.iter_modules(__path__) if m.name != "base"]
    for path in sorted((HOME / "tools").glob("*.py")):
        spec = importlib.util.spec_from_file_location(f"aertak_tool_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as error:                     # noqa: BLE001 - a broken add-on is left out
            print(f"[tools] {path.name} could not be loaded: {error}", flush=True)
            continue
        modules.append(module)
    for module in modules:
        for item in getattr(module, "TOOLS", None) or [getattr(module, "TOOL", None)]:
            if isinstance(item, Tool):
                _found[item.name] = item
    return _found


def tool(name: str) -> Tool:
    try:
        return all_tools()[name]
    except KeyError:
        raise ValueError(f"no tool called {name!r}; there are {', '.join(all_tools())}") from None


def tools_for(step: str) -> list[Tool]:
    return [t for t in all_tools().values() if t.step == step]
