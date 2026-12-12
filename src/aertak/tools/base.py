"""What a tool tells the studio about itself.

A tool is one module with a ``TOOL`` in it: in this package, or in ``~/.aertak/tools``. It does
one step of a pipeline. Its settings become the panels, the web form and the command line's
options; nothing else has to be edited to add one."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

ALIGN, TRAIN, REFINE, ORTHO, DSM = "align", "train", "refine", "ortho", "dsm"
STEPS = (ALIGN, TRAIN, REFINE, ORTHO, DSM)
PRODUCTS = (ORTHO, DSM)
STEP_TITLES = {ALIGN: "Align photos", TRAIN: "Train model", REFINE: "Refine details",
               ORTHO: "Orthophoto", DSM: "Surface model"}


@dataclass(frozen=True)
class Setting:
    key: str
    title: str
    default: Any
    choices: tuple = ()
    names: tuple = ()
    minimum: float | None = None
    maximum: float | None = None
    about: str = ""
    advanced: bool = False

    @property
    def kind(self) -> str:
        if self.choices:
            return "choice"
        if isinstance(self.default, bool):
            return "bool"
        return {int: "int", float: "float"}.get(type(self.default), "text")

    def clean(self, value: Any) -> Any:
        """``value`` made valid; ValueError when it cannot be."""
        kind = self.kind
        if kind == "choice":
            for choice in self.choices:
                if str(choice) == str(value):
                    return choice
            raise ValueError(f"{self.title}: choose one of {', '.join(map(str, self.choices))}")
        if kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if kind == "text":
            return str(value)
        try:
            number = (int if kind == "int" else float)(value)
        except (TypeError, ValueError):
            raise ValueError(f"{self.title}: {value!r} is not a number") from None
        if self.minimum is not None:
            number = max(type(number)(self.minimum), number)
        if self.maximum is not None:
            number = min(type(number)(self.maximum), number)
        return number

    def to_json(self) -> dict:
        return {**asdict(self), "kind": self.kind}


@dataclass(frozen=True)
class Tool:
    name: str
    title: str
    step: str
    run: Callable
    about: str = ""
    licence: str = ""
    version: str = ""
    settings: tuple[Setting, ...] = field(default_factory=tuple)
    installed: Callable[[], str] = lambda: ""
    gpu_gb: Callable[[dict], float] = lambda facts: 0.0

    def clean(self, values: dict | None) -> dict:
        """This tool's settings with ``values`` applied; ValueError names a bad one."""
        known = {s.key: s for s in self.settings}
        unknown = [k for k in values or {} if k not in known]
        if unknown:
            raise ValueError(f"{self.title} has no setting called {unknown[0]!r}")
        return {k: s.clean((values or {}).get(k, s.default)) for k, s in known.items()}

    def to_json(self) -> dict:
        return {"name": self.name, "title": self.title, "step": self.step, "about": self.about,
                "licence": self.licence, "version": self.version, "missing": self.installed(),
                "settings": [s.to_json() for s in self.settings]}
