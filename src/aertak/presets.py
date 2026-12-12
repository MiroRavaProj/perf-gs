"""Processing presets: the steps of a pipeline, each with a tool and its settings."""
from __future__ import annotations

from aertak import config
from aertak.tools import STEPS, tool


def _p(title: str, about: str, *steps) -> dict:
    return {"title": title, "about": about, "steps": [{"tool": t, "settings": s} for t, s in steps]}


ALIGN = ("keystone", {})
BUILT_IN = {
    "fast-ortho": _p("Fast ortho", "Orthophoto, quickly.",
                     ALIGN, ("perfgs", {"quality": "ultrafast"}), ("ortho", {})),
    "fast-dsm": _p("Fast DSM", "Surface model (heights), quickly.",
                   ALIGN, ("perfgs", {"quality": "ultrafast"}), ("dsm", {})),
    "high-res-ortho": _p("High-res ortho", "Orthophoto as sharp as the photos.",
                         ALIGN, ("perfgs", {"quality": "balanced"}),
                         ("refine", {"photos": "2x", "quality": "balanced"}),
                         ("ortho", {"detail": "full"})),
    "high-res-dsm": _p("High-res DSM", "Surface model as fine as the photos allow.",
                       ALIGN, ("perfgs", {"quality": "balanced"}),
                       ("refine", {"photos": "2x", "quality": "balanced"}),
                       ("dsm", {"detail": "full"})),
    "fast-gs": _p("Fast GS", "A 3D model in minutes.", ALIGN, ("perfgs", {"quality": "ultrafast"})),
    "medium-gs": _p("Medium GS", "A 3D model with more detail.",
                    ALIGN, ("perfgs", {"quality": "balanced"})),
    "balanced": _p("Balanced", "3D model, orthophoto and surface model.",
                   ALIGN, ("perfgs", {"quality": "balanced"}), ("ortho", {}), ("dsm", {})),
    "high-res-gs": _p("High-res GS", "A detailed 3D model, refined on sharper photos.",
                      ALIGN, ("perfgs", {"quality": "quality"}),
                      ("refine", {"photos": "2x", "quality": "quality"})),
    "maximum": _p("Maximum", "Everything, as detailed as possible. Slow.",
                  ALIGN, ("perfgs", {"quality": "quality+"}),
                  ("refine", {"photos": "full", "quality": "quality"}),
                  ("ortho", {"detail": "full"}), ("dsm", {"detail": "full"})),
    "align": _p("Align only", "Finds where every photo was taken from.", ALIGN),
}
DEFAULT = "balanced"


def _file():
    return config.HOME / "presets.json"


def presets() -> dict[str, dict]:
    mine = config.read_json(_file()) or {}
    return {**{k: {**v, "built_in": True} for k, v in BUILT_IN.items()},
            **{k: {**v, "built_in": False} for k, v in mine.items() if k not in BUILT_IN}}


def preset(name: str) -> dict:
    every = presets()
    for key, value in every.items():
        if name.lower() in (key, value["title"].lower()):
            return {"name": key, **value}
    raise ValueError(f"no preset called {name!r}; there are {', '.join(every)}")


def clean_steps(steps: list[dict]) -> list[dict]:
    """``steps`` made complete and checked: known tools, valid settings, in a possible order."""
    out = []
    for given in steps:
        t = tool(str(given.get("tool", "")))
        out.append({"step": t.step, "tool": t.name, "settings": t.clean(given.get("settings"))})
    order = [STEPS.index(s["step"]) for s in out]
    if not out or order != sorted(set(order)):
        raise ValueError("a pipeline needs steps in the order align, train, refine, orthophoto, "
                         "surface model, each at most once")
    return out


def save(title: str, steps: list[dict], about: str = "") -> str:
    from aertak.projects import slug
    key = slug(title)
    if not key or key in BUILT_IN:
        raise ValueError("choose another name for the preset")
    mine = config.read_json(_file()) or {}
    mine[key] = {"title": title, "about": about, "steps": [
        {"tool": s["tool"], "settings": s["settings"]} for s in clean_steps(steps)]}
    config.write_json(_file(), mine)
    return key


def remove(name: str) -> None:
    mine = config.read_json(_file()) or {}
    if mine.pop(name, None) is None:
        raise ValueError("only your own presets can be removed")
    config.write_json(_file(), mine)
