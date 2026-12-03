# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""PERF-GS project files (``.perfgs``): a dataset, its trained model and the work done on it.

A project is a small JSON document next to the trained model it points at::

    figino.perfgs          the project (this module)
    figino.model.ply       the trained splats, written on save (3DGS .ply)
    figino.model.origin.json  geo-offset sidecar when the scene is georeferenced

It records the dataset folder, the training settings, the georeference (origin + CRS), the
camera, viewport preferences, measurements, saved views and the clip box. Paths are stored
relative to the project when they sit below it, so a project folder can be moved or shared.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_SUFFIX = ".perfgs"
PROJECT_FORMAT = "perf-gs-project"
PROJECT_VERSION = 1
RECENT_FILE = Path.home() / ".perfgs" / "recent.json"
MAX_RECENT = 8


@dataclass
class SavedView:
    """A named camera (a bookmark)."""

    name: str
    eye: tuple[float, float, float]
    forward: tuple[float, float, float]
    up: tuple[float, float, float]
    pivot_dist: float = 1.0
    fovy: float = 45.0

    @classmethod
    def from_json(cls, d: dict) -> SavedView:
        return cls(name=str(d.get("name", "View")),
                   eye=tuple(map(float, d["eye"])), forward=tuple(map(float, d["forward"])),
                   up=tuple(map(float, d["up"])), pivot_dist=float(d.get("pivot_dist", 1.0)),
                   fovy=float(d.get("fovy", 45.0)))


@dataclass
class Project:
    dataset: str = ""                   # the folder the user opened (images or COLMAP)
    scene_dir: str = ""                 # the COLMAP scene trained on
    model: str = ""                     # trained .ply
    setup: dict = field(default_factory=dict)
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    crs: str = "local"
    camera: SavedView | None = None
    views: list[SavedView] = field(default_factory=list)
    measurements: dict = field(default_factory=dict)
    viewport: dict = field(default_factory=dict)
    clip: dict = field(default_factory=dict)
    basemap: dict = field(default_factory=dict)
    notes: str = ""
    created: float = 0.0
    saved: float = 0.0

    # ---- (de)serialisation -------------------------------------------------------------------

    def to_json(self, base: Path) -> dict:
        def rel(p: str) -> str:
            return _relative(p, base) if p else ""
        return {
            "format": PROJECT_FORMAT, "version": PROJECT_VERSION,
            "dataset": rel(self.dataset), "scene_dir": rel(self.scene_dir), "model": rel(self.model),
            "setup": self.setup, "origin": [float(v) for v in self.origin], "crs": self.crs,
            "camera": asdict(self.camera) if self.camera else None,
            "views": [asdict(v) for v in self.views],
            "measurements": self.measurements, "viewport": self.viewport, "clip": self.clip,
            "basemap": self.basemap, "notes": self.notes,
            "created": self.created or time.time(), "saved": time.time(),
        }

    @classmethod
    def from_json(cls, data: dict, base: Path) -> Project:
        if data.get("format") != PROJECT_FORMAT:
            raise ValueError("not a PERF-GS project file")
        if int(data.get("version", 0)) > PROJECT_VERSION:
            raise ValueError(f"project version {data.get('version')} is newer than this PERF-GS")

        def resolve(p: str) -> str:
            if not p:
                return ""
            path = Path(p)
            return str(path if path.is_absolute() else (base / path).resolve())
        cam = data.get("camera")
        origin = data.get("origin") or (0.0, 0.0, 0.0)
        return cls(
            dataset=resolve(data.get("dataset", "")), scene_dir=resolve(data.get("scene_dir", "")),
            model=resolve(data.get("model", "")), setup=dict(data.get("setup") or {}),
            origin=tuple(float(v) for v in origin[:3]), crs=str(data.get("crs", "local")),
            camera=SavedView.from_json(cam) if cam else None,
            views=[SavedView.from_json(v) for v in data.get("views", [])],
            measurements=dict(data.get("measurements") or {}),
            viewport=dict(data.get("viewport") or {}), clip=dict(data.get("clip") or {}),
            basemap=dict(data.get("basemap") or {}), notes=str(data.get("notes", "")),
            created=float(data.get("created", 0.0)), saved=float(data.get("saved", 0.0)))


def _relative(path: str, base: Path) -> str:
    """``path`` relative to ``base`` when it lies below it, else absolute (POSIX separators)."""
    p = Path(path).resolve()
    try:
        return p.relative_to(base.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.suffix.lower() == PROJECT_SUFFIX else path.with_name(path.name + PROJECT_SUFFIX)


def model_path_for(project: str | Path) -> Path:
    """Where a project's trained model is written: ``name.perfgs`` -> ``name.model.ply``."""
    p = project_path(project)
    return p.with_name(p.stem + ".model.ply")


def save_project(project: Project, path: str | Path) -> Path:
    """Write ``project`` atomically (a crash never leaves half a file)."""
    path = project_path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = project.to_json(path.parent)
    project.created = data["created"]
    project.saved = data["saved"]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    remember_recent(path)
    return path


def load_project(path: str | Path) -> Project:
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    project = Project.from_json(data, path.parent)
    remember_recent(path)
    return project


# ---- recent projects -------------------------------------------------------------------------

def recent_projects(store: Path = RECENT_FILE) -> list[str]:
    try:
        items = json.loads(store.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [p for p in items if isinstance(p, str) and Path(p).is_file()][:MAX_RECENT]


def remember_recent(path: str | Path, store: Path = RECENT_FILE) -> None:
    p = str(Path(path).resolve())
    items = [x for x in recent_projects(store) if x != p]
    try:
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps([p, *items][:MAX_RECENT]), encoding="utf-8")
    except OSError:
        pass        # a read-only home only loses the recent list
