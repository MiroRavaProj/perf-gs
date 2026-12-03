# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The hub's project and file commands: save / open ``.perfgs`` projects, open a trained
``.ply`` on its own, and export measurements (CSV / GeoJSON).

Kept apart from :mod:`trainer.frontend.hub` so the training lifecycle stays readable; the hub
owns one :class:`ProjectController` and forwards the commands to it.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING

from trainer.frontend.geo import guess_crs
from trainer.frontend.project import (
    PROJECT_SUFFIX,
    Project,
    load_project,
    model_path_for,
    project_path,
    save_project,
)
from trainer.frontend.reporting.error_log import report_exception
from trainer.frontend.viewer.session import ERROR, KIND_COLMAP, OK, WARN, Confirm

if TYPE_CHECKING:
    from trainer.frontend.hub import TrainingHub


def _dialog(kind: str, filters: list[tuple[str, str]]):
    """A native open/save dialog (main thread only); None when cancelled."""
    from slangpy import platform
    flt = [platform.FileDialogFilter(name, pattern) for name, pattern in filters]
    return platform.open_file_dialog(flt) if kind == "open" else platform.save_file_dialog(flt)


def read_origin_sidecar(ply: Path) -> tuple[float, float, float] | None:
    from trainer.backend.export import origin_sidecar
    side = origin_sidecar(ply)
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
        return tuple(float(v) for v in data["origin"][:3])
    except (OSError, ValueError, KeyError, TypeError):
        return None


#: Positions beyond this (metres) are world coordinates: float32 rendering needs them recentred.
RECENTRE_ABOVE = 1.0e4


def _write_origin(model: Path, origin) -> None:
    from trainer.backend.export import origin_sidecar
    sidecar = origin_sidecar(model)
    if origin is not None and any(origin):
        sidecar.write_text(json.dumps({"origin": [float(v) for v in origin],
                                       "note": "add to every splat position to georeference"}))
    else:
        sidecar.unlink(missing_ok=True)


def recentre_offset(means) -> tuple[float, float, float] | None:
    """A whole-metre offset that brings a model stored in world coordinates (e.g. LV95, ~2.7e6)
    back near the origin, or None when it is already local. float32 cannot render (or pick)
    at 1e6 m: splats jitter and blur, so such files are shifted on load and the shift becomes
    part of the georeference."""
    import numpy as np
    means = np.asarray(means, dtype=np.float64).reshape(-1, 3)
    if not len(means):
        return None
    sample = means[:: max(1, len(means) // 100_000)]
    centre = np.median(sample, axis=0)
    if float(np.max(np.abs(centre))) < RECENTRE_ABOVE:
        return None
    return tuple(float(v) for v in np.round(centre))


def filter_ply_file(src: Path, dst: Path, keep) -> int:
    """Copy a 3DGS .ply keeping the vertices for which ``keep(means) -> bool[]`` holds."""
    import numpy as np
    from plyfile import PlyData, PlyElement
    ply = PlyData.read(str(src))
    verts = ply["vertex"].data
    means = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1).astype(np.float64)
    mask = np.asarray(keep(means), dtype=bool)
    out = PlyData([PlyElement.describe(verts[mask], "vertex")], text=False,
                  comments=list(ply.comments))
    out.write(str(dst))
    return int(len(mask) - mask.sum())


class ProjectController:
    def __init__(self, hub: TrainingHub) -> None:
        self.hub = hub
        self.path: Path | None = None
        self.model_file: str = ""       # the .ply holding the displayed model, if saved
        self.model_live = False         # the model exists only in the training pipeline
        self._pending_open: Path | None = None
        self.model_shift: tuple[float, float, float] | None = None   # file -> displayed frame
        self.created = 0.0
        import threading
        from trainer.frontend.autosave import Autosaver
        self._path_lock = threading.Lock()
        self.autosave = Autosaver(self._autosave_capture, log=self._log)

    # ---- plumbing ------------------------------------------------------------------------

    @property
    def app(self):
        return self.hub.app

    @property
    def state(self):
        return self.app._viewer.state

    @property
    def workspace(self):
        return getattr(self.app._viewer, "workspace", None)

    def _ask_path(self, kind: str, filters: list[tuple[str, str]]) -> Path | None:
        try:
            chosen = self.app._viewer.call_on_main_thread(lambda: _dialog(kind, filters))
        except (AttributeError, OSError, RuntimeError) as error:
            self.state.notify(f"File dialog unavailable: {error}", WARN)
            return None
        return Path(chosen) if chosen else None

    def _log(self, message: str) -> None:
        try:
            self.state.log(message)
        except Exception:       # noqa: BLE001 - logging must never fail a save
            print(message, flush=True)

    def trained(self) -> None:
        """A run finished: the model on screen is new; it is written in the background."""
        self.model_live = True       # model_file keeps the previous model until this one is written
        try:
            self.autosave_model()
        except Exception as error:                 # noqa: BLE001 - the manual save remains
            report_exception("[autosave] model snapshot failed", error, self.state)

    # ---- autosave ------------------------------------------------------------------------

    def _ensure_path(self, snap) -> Path | None:
        """The project file autosave writes: the open project, or a new one in
        outputs/projects once there is something worth keeping."""
        with self._path_lock:
            if self.path is not None:
                return self.path
            source = (snap.dataset.path or snap.dataset.scene_dir or self.model_file or "")
            if not source and not self.model_live:
                return None
            from trainer.frontend.autosave import auto_project_path
            name = Path(source).stem if source else "untitled"
            self.path = auto_project_path(name)
            self.created = time.time()
            from trainer.frontend.project import remember_recent
            remember_recent(self.path)
            self.state.notify(f"Autosaving the project to {self.path.name}", OK)
            self._log(f"[autosave] this session is saved continuously to {self.path}")
            return self.path

    def _project(self, snap, path: Path) -> Project:
        project = Project(
            dataset=snap.dataset.path or "", scene_dir=snap.dataset.scene_dir or "",
            model=self.model_file or "",
            setup=self.state.setup.values() if self.state.setup is not None else {},
            viewport=asdict(self.app._viewer._viewer.view_settings),
            created=self.created)
        if self.workspace is not None:
            self.workspace.to_project(project)
        return project

    def _capture_on_ui(self):
        snap = self.state.snapshot()
        path = self._ensure_path(snap)
        if path is None:
            return None
        project = self._project(snap, path)
        return path, json.dumps(project.to_json(path.parent), indent=2)

    def _autosave_capture(self):
        """Runs on the autosave thread: the snapshot itself is taken on the UI thread, so it
        never sees a list half-way through an edit."""
        return self.app._viewer.call_on_main_thread(self._capture_on_ui)

    def autosave_model(self) -> None:
        """Write the live model next to the project, off the hub thread."""
        if self.app.pipeline is None:
            return
        path = self._ensure_path(self.state.snapshot())
        if path is None:
            return
        from trainer.frontend.hub import _pipeline_model
        data = _pipeline_model(self.app._pipeline)     # one short GPU read-back
        origin = self.workspace.georef.origin if self.workspace is not None else None
        target = model_path_for(path)
        pipeline = self.app.pipeline

        def write(tmp: Path) -> None:
            from trainer.data.ply import write_snapshot_ply
            write_snapshot_ply(data, tmp)
            _write_origin(target, origin)

        def done(written: Path) -> None:
            if self.app.pipeline is pipeline and self.model_live:   # still this model
                self.model_file = str(written)
                self.model_live = False
        self._log(f"[autosave] writing the model ({len(data['means']):,} splats) in the "
                  "background ...")
        self.autosave.save_model(write, target, done)

    def scene_loaded(self, dataset) -> None:
        """A dataset was previewed: take its geo-offset (and guess its CRS)."""
        ws = self.workspace
        if ws is None:
            return
        origin = tuple(getattr(dataset, "origin", (0.0, 0.0, 0.0)))
        ws.set_georef(origin, guess_crs(origin) if ws.georef.crs == "local" else ws.georef.crs)
        ws.image_dir = str(getattr(dataset, "image_dir", "") or "")

    def cleared(self) -> None:
        self.autosave.wait_model()
        self.created = 0.0
        self.path = None
        self.model_file = ""
        self.model_live = False
        self.model_shift = None

    def title(self) -> str:
        return self.path.name if self.path else ""

    # ---- save ----------------------------------------------------------------------------

    def save(self, *, as_new: bool = False) -> bool:
        state = self.state
        snap = state.snapshot()
        if snap.training_live:
            state.notify("Stop or finish training before saving the project", WARN)
            return False
        path = self.path
        if as_new or path is None:
            chosen = self._ask_path("save", [("PERF-GS project", f"*{PROJECT_SUFFIX}")])
            if chosen is None:
                return False
            path = project_path(chosen)
        state.begin_activity(f"Saving {path.name}")
        self.autosave.wait_model()       # an autosave may be writing the model right now
        self.app.viewer.suspend_rendering()
        try:
            model = self._save_model(path)
            if not self.created:
                self.created = time.time()
            project = self._project(snap, path)
            project.model = model
            saved = save_project(project, path)
        except Exception as error:                 # noqa: BLE001
            state.end_activity()
            state.notify("Could not save the project", ERROR)
            report_exception("[project] save failed", error, state)
            return False
        finally:
            self.app.viewer.resume_rendering()
        state.end_activity()
        self.path = saved
        state.notify(f"Project saved: {saved.name}", OK)
        state.log(f"[project] saved {saved}")
        return True

    def _save_model(self, project: Path) -> str:
        """The model's .ply for ``project``: written from the GPU if it only exists there."""
        target = model_path_for(project)
        if self.model_live and self.app.pipeline is not None:
            from trainer.backend.export import save_ply
            origin = self.workspace.georef.origin if self.workspace is not None else None
            self.state.log(f"[project] writing the model to {target.name} …")
            save_ply(self.app._pipeline, target, origin=origin)
            self.model_live = False
            self.model_file = str(target)
            return str(target)
        if self.model_file and Path(self.model_file).is_file():
            # Saving under a new name keeps pointing at the existing model (no copy of GBs).
            return self.model_file
        return ""

    # ---- open ----------------------------------------------------------------------------

    def ask_open(self, path: Path | None = None) -> None:
        """Choose a project, confirming first if an unsaved model would be lost."""
        if path is None:
            path = self._ask_path("open", [("PERF-GS project", f"*{PROJECT_SUFFIX}"),
                                           ("Gaussian model", "*.ply")])
            if path is None:
                return
        self._pending_open = Path(path)
        snap = self.state.snapshot()
        if snap.has_result and self.model_live:
            self.state.ask(Confirm(
                key="project", title="Discard the current model?",
                body=f"Opening {self._pending_open.name} replaces the model in memory. "
                     "Save the project first to keep it.",
                command="open_confirmed", confirm_label="Open anyway"))
            return
        self.open_pending()

    def open_pending(self) -> None:
        path, self._pending_open = self._pending_open, None
        if path is None:
            return
        if path.suffix.lower() == ".ply":
            self.open_model(path)
        else:
            self.open_project(path)

    def open_project(self, path: Path) -> None:
        state = self.state
        self.autosave.tick()             # the current project keeps its last edits
        try:
            project = load_project(path)
        except Exception as error:                 # noqa: BLE001
            state.notify(f"Not a readable project: {path.name}", ERROR)
            report_exception(f"[project] cannot open {path}", error, state)
            return
        self.autosave.enabled = False    # no capture of the half-opened project
        try:
            self._open_project(path, project)
        finally:
            self.autosave.enabled = True

    def _open_project(self, path: Path, project: Project) -> None:
        state, hub = self.state, self.hub
        hub._hub_clear_session(notify=False)
        self.cleared()
        self.created = project.created
        started = time.time()
        scene_dir = Path(project.scene_dir) if project.scene_dir else None
        dataset = Path(project.dataset) if project.dataset else None
        if scene_dir is not None and scene_dir.is_dir():
            state.dataset_inspecting(str(dataset or scene_dir))
            state.dataset_detected(KIND_COLMAP, scene_dir=str(scene_dir))
            hub._hub_preview_scene(str(scene_dir))
        elif dataset is not None and dataset.is_dir():
            hub._hub_load_dataset(str(dataset))
        elif project.dataset or project.scene_dir:
            state.notify("The project's dataset folder is missing; showing the model only", WARN)
        if state.setup is not None and project.setup:
            skipped = state.setup.restore(project.setup)
            if skipped:
                state.log(f"[project] ignored unknown settings: {', '.join(skipped)}")
        if project.model:
            if not self._show_model_file(Path(project.model)):
                state.notify("The project's model file is missing", WARN)
        viewer = self.app._viewer._viewer
        for f in fields(viewer.view_settings):
            if f.name in project.viewport:
                try:
                    setattr(viewer.view_settings, f.name, type(getattr(viewer.view_settings, f.name))(
                        project.viewport[f.name]))
                except (TypeError, ValueError):
                    pass
        if self.workspace is not None:
            self.workspace.from_project(project)
        self.path = path.resolve()
        state.notify(f"Opened {path.name}", OK)
        state.log(f"[project] opened {path} in {time.time() - started:.1f} s")

    def open_model(self, path: Path) -> None:
        """A bare .ply: show it (no dataset, so no training) and measure / export it."""
        self.autosave.tick()
        self.autosave.enabled = False
        try:
            self._open_model(path)
        finally:
            self.autosave.enabled = True

    def _open_model(self, path: Path) -> None:
        self.hub._hub_clear_session(notify=False)
        self.cleared()
        if self._show_model_file(path):
            origin = read_origin_sidecar(path)
            if self.model_shift is not None:
                base = origin or (0.0, 0.0, 0.0)
                origin = tuple(b + s for b, s in zip(base, self.model_shift))
            if origin is not None and self.workspace is not None:
                self.workspace.set_georef(origin, guess_crs(origin))
            self.app._viewer._viewer._rig.frame_scene()
            self.state.notify(f"Opened {path.name}", OK)

    def _show_model_file(self, path: Path) -> bool:
        from trainer.data.ply import load_ply
        state = self.state
        if not path.is_file():
            return False
        state.begin_activity(f"Loading {path.name}")
        self.app.viewer.suspend_rendering()
        try:
            data = load_ply(path)
            shift = recentre_offset(data["means"])
            if shift is not None:
                import numpy as np
                data["means"] = (np.asarray(data["means"], dtype=np.float64)
                                 - np.asarray(shift)).astype(np.float32)
                state.log(f"[project] {path.name} is in world coordinates; shown recentred by "
                          f"({shift[0]:,.0f}, {shift[1]:,.0f}, {shift[2]:,.0f})")
            count = self.app.viewer.show_model(data)
        except Exception as error:                 # noqa: BLE001
            state.end_activity()
            state.notify(f"Could not load {path.name}", ERROR)
            report_exception(f"[project] cannot load {path}", error, state)
            return False
        finally:
            self.app.viewer.resume_rendering()
        state.end_activity()
        state.result_loaded(str(path.resolve()), path.stat().st_size / 1024 ** 2, count)
        self.model_shift = shift
        self.model_file = str(path.resolve())
        self.model_live = False
        state.log(f"[project] showing {count:,} splats from {path.name}")
        return True

    # ---- exports -------------------------------------------------------------------------

    def export_saved_model(self, dst: Path, *, cleanup: bool) -> int:
        """Export the displayed model when it came from a file (no live pipeline)."""
        import numpy as np
        src = Path(self.model_file)
        ws = self.workspace
        keep = None
        if ws is not None and ws.clip.enabled and ws.clip.export_crop:
            up = ws.vertical()
            shift = self.model_shift or (0.0, 0.0, 0.0)
            keep = lambda means: ws.clip.mask(means - np.asarray(shift), up)     # noqa: E731
        if cleanup:
            from trainer.backend.export import floater_mask
            from plyfile import PlyData
            verts = PlyData.read(str(src))["vertex"].data
            means = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1)
            clean = floater_mask(means, np.asarray(verts["opacity"]))
            crop = keep
            keep = lambda m: clean & (crop(m) if crop else True)     # noqa: E731
        if keep is None:
            shutil.copyfile(src, dst)
            removed = 0
        else:
            removed = filter_ply_file(src, dst, keep)
        from trainer.backend.export import origin_sidecar
        if origin_sidecar(src).exists():
            shutil.copyfile(origin_sidecar(src), origin_sidecar(dst))
        return removed

    def export_measurements(self) -> None:
        ws = self.workspace
        state = self.state
        if ws is None or not ws.measures.items:
            state.notify("No measurements to export", WARN)
            return
        path = self._ask_path("save", [("GeoJSON", "*.geojson"), ("CSV table", "*.csv")])
        if path is None:
            return
        if path.suffix.lower() not in (".csv", ".geojson", ".json"):
            path = path.with_name(path.name + ".geojson")
        up = ws.vertical()
        try:
            text = (ws.measures.to_csv(ws.georef, up) if path.suffix.lower() == ".csv"
                    else ws.measures.to_geojson(ws.georef, up))
            path.write_text(text, encoding="utf-8")
        except OSError as error:
            state.notify(f"Could not write {path.name}", ERROR)
            report_exception("[project] measurement export failed", error, state)
            return
        state.notify(f"Exported {len(ws.measures.items)} measurements to {path.name}", OK)
