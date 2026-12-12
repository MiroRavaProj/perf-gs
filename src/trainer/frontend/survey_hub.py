# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Survey mode in the hub: folders of geotagged drone photos to a georeferenced project, in three
steps that run together or one at a time (Studio buttons, ``--survey-steps``):

* align: the engine (:class:`trainer.survey.engine.EngineProcess`) aligns every photo together in
  its own process while the window shows its progress and the cameras as they are placed;
* train: the aligned scene, in spatial tiles past 250 photos (large-scene preset), saved as a
  ``.perfgs`` project; training it again goes through the same tiles;
* ortho: an orthophoto and a DSM per site from the trained project.

Each step reads what the previous one left in the survey folder (``survey.json``, ``_survey/``)."""
from __future__ import annotations

import shutil
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from trainer.frontend.reporting.error_log import report_exception
from trainer.frontend.viewer.session import ERROR, OK, WARN
from trainer.survey import colmap_io as io
from trainer.survey import products as P
from trainer.survey.engine import EngineProcess, SurveyOptions, folders_of
from trainer.survey.photos import list_photos
from trainer.survey.status import SurveyStatus

if TYPE_CHECKING:
    from trainer.frontend.hub import TrainingHub

ORTHO_MAX_PX = 16384
STEPS = ("align", "train", "ortho")


def sh_degree(data: dict) -> int:
    """The spherical harmonics degree of a load_ply-style model."""
    rest = data.get("features_rest")
    return 0 if rest is None or not rest.size else int(round((rest.shape[1] / 3 + 1) ** 0.5)) - 1


def survey_folder(path: str | Path) -> Path | None:
    """The survey folder ``path`` belongs to (the folder itself or its ``_survey/scene``)."""
    path = Path(path)
    for out in (path, path.parent.parent if path.parent.name == "_survey" else None):
        if out is not None and (out / "survey.json").is_file() and (out / "_survey").is_dir():
            return out
    return None


def _describe(folders, names: bool = False) -> str:
    folders = [Path(f) for f in folders]
    if len(folders) == 1:
        return folders[0].name if names else str(folders[0])
    shown = ", ".join(f.name if names else str(f) for f in folders[:3])
    return shown + (f" and {len(folders) - 3} more" if len(folders) > 3 else "")


def default_out(folders: list[Path]) -> Path:
    """Where a survey of ``folders`` goes unless told: beside the first one, or the survey
    folder the first one already is."""
    first = Path(folders[0])
    return survey_folder(first) or first.with_name(first.name + "_survey")


def project_path(out: Path) -> Path:
    return out / f"{out.name}.perfgs"


class SurveyController:
    def __init__(self, hub: TrainingHub) -> None:
        self.hub = hub
        self.engine: EngineProcess | None = None
        self.status: SurveyStatus | None = None
        self.out: Path | None = None
        self.pending: list[Path] = []
        self.counts: dict[Path, tuple[int, float]] = {}
        self.load_s = 0.0

    @property
    def app(self):
        return self.hub.app

    @property
    def state(self):
        return self.hub.app._viewer.state

    @property
    def viewer(self):
        return self.hub.app._viewer._viewer

    def options_from_args(self) -> SurveyOptions:
        a, ws = self.app.args, self.app.viewer.workspace
        return SurveyOptions(image_size=a.survey_image_size, video_stride=a.survey_video_stride,
                             aligner=(ws.survey_aligner if ws is not None else "") or a.survey_aligner,
                             dense=a.survey_dense, refine=a.survey_refine,
                             exclude=tuple(a.survey_exclude))

    def run(self, folders: list[Path], out: Path, setup, steps=STEPS) -> None:
        """The chosen steps in order; a step that fails stops the ones after it."""
        if "align" in steps and not self.align(folders, out):
            return
        if "train" in steps and not self.train(out, setup):
            return
        if "refine" in steps and not self.refine(out, setup):
            return
        if "ortho" in steps:
            self.ortho(out)

    def add_pending(self, folders: list[Path]) -> None:
        """Photo folders waiting for Align, shown in the Survey panel; repeats are ignored."""
        known = {str(p).lower() for p in self.pending}
        for f in folders:
            f = Path(f)
            if f.is_dir() and str(f).lower() not in known:
                self.pending.append(f)
                known.add(str(f).lower())
        self._publish_pending()

    def remove_pending(self, index: int) -> None:
        if 0 <= index < len(self.pending):
            del self.pending[index]
        self._publish_pending()

    def clear_pending(self) -> None:
        self.pending, self.counts = [], {}
        self._publish_pending()

    def take_pending(self) -> list[Path]:
        folders, self.pending = self.pending, []
        self._publish_pending()
        return folders

    def out_for(self, folders: list[Path]) -> Path:
        """The survey folder of ``folders``: the open survey's when it is made of these photos."""
        mine = {str(f).lower() for f in folders_of(self.engine.result)} if self.engine else set()
        if self.out is not None and mine == {str(f).lower() for f in folders}:
            return self.out
        return default_out(folders)

    def trained_here(self) -> bool:
        """Whether the model on screen is the open survey's."""
        return (self.status is not None and self.status.trained and not self.status.running
                and self.out is not None and self.hub.projects.path == project_path(self.out).resolve())

    def detach(self) -> None:
        """Forget the open survey, unless one of its steps is running."""
        if self.status is None or self.status.running:
            return
        self.engine, self.status, self.out = None, None, None
        self._publish()

    def left_for(self, dataset: str) -> None:
        """``dataset`` is being opened: drop the survey when it is not its scene."""
        if self.out is not None and survey_folder(dataset) != self.out:
            self.detach()

    def align_again(self) -> None:
        """Offer the open survey's photo folders for another alignment."""
        if self.engine is not None:
            self.add_pending([Path(f) for f in folders_of(self.engine.result)])

    def _size_presets(self) -> None:
        """Show the Large presets sized to what trains at once: the biggest tile."""
        setup = getattr(self.hub, "_setup", None)
        if setup is None or self.engine is None or not self.engine.result:
            return
        result = self.engine.result
        tiles = result.get("tiles") or [{"photos": result["registered"],
                                         "points": result.get("points", 0)}]
        self._size_setup(setup, max(int(t["photos"]) for t in tiles),
                         max(int(t["points"]) for t in tiles))

    def _size_setup(self, setup, photos: int, points: int) -> None:
        """Size the presets to one training run; values the user chose are kept."""
        from trainer.data.stereo import DEFAULT_SEED_LIMIT
        from trainer.frontend.settings import LARGE, SCENE_SIZE, SceneScale
        setup.set(SCENE_SIZE, LARGE)
        if getattr(self.app.args, "stereo_init", False):
            points += DEFAULT_SEED_LIMIT
        setup.set_scene(SceneScale(images=photos, points=points))

    def _publish_pending(self) -> None:
        ws = self.app.viewer.workspace
        if ws is not None:
            exclude = tuple(self.app.args.survey_exclude)
            for f in self.pending:
                if f not in self.counts:
                    started = time.perf_counter()
                    self.counts[f] = len(list_photos(f, exclude)), time.perf_counter() - started
            ws.survey_counts = [self.counts[f][0] for f in self.pending]
            if self.pending:
                ws.survey_load_s = self.load_s = sum(self.counts[f][1] for f in self.pending)
            ws.survey_aligner = ws.survey_aligner or self.app.args.survey_aligner
            ws.survey_pending = ([str(f) for f in self.pending],
                                 str(self.out_for(self.pending)) if self.pending else "")

    @contextmanager
    def _log(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        with (out / "survey.log").open("a", encoding="utf-8") as f:
            def log(message: str) -> None:
                print(message, flush=True)
                self.state.log(message)
                f.write(f"{time.strftime('%H:%M:%S')} {message}\n")
                f.flush()
            yield log

    def attach(self, path: str | Path) -> bool:
        """Show the Survey panel (and its Train / Orthophoto buttons) for the survey ``path``
        belongs to; False when it is not one."""
        out = survey_folder(path)
        busy = self.status is not None and not (self.status.finished or self.status.failed)
        if out is not None and busy and out == self.out:
            self._publish()
            return True
        engine = EngineProcess.saved(out, print) if out is not None else None
        if engine is None:
            return False
        self._idle(out, engine)
        return True

    @staticmethod
    def _ortho_files(out: Path) -> list[str]:
        """The survey's rasters, unless its model was trained again since."""
        from trainer.frontend.project import model_path_for
        model = model_path_for(project_path(out))
        made = model.stat().st_mtime if model.is_file() else 0.0
        return sorted(str(p) for p in (out / "ortho").glob("*.tif") if p.stat().st_mtime >= made)

    def _idle(self, out: Path, engine: EngineProcess, step: str = "") -> SurveyStatus:
        r = engine.result
        status = SurveyStatus(engine, _describe(folders_of(r)), str(out), step=step)
        status.timings = {k: v for k, v in r.get("timings", {}).items()
                          if k in ("loading", "training", "refining details", "orthophoto")}
        status.splats = int(r.get("splats", 0) or 0)
        status.trained = project_path(out).is_file()
        status.ortho = self._ortho_files(out)
        status.finished = status.started
        self.engine, self.status, self.out = engine, status, out
        self._size_presets()
        self._publish()
        return status

    def align(self, folders: list[Path], out: Path, options: SurveyOptions | None = None) -> bool:
        """Align every photo below ``folders`` together into ``out`` and show the aligned scene,
        ready to train."""
        from trainer.frontend.reconstruction import ReconTools
        state = self.state
        tools = ReconTools(colmap_bin=self.app.args.colmap_bin, glomap_bin=self.app.args.glomap_bin,
                           recon_cuda=self.app.args.recon_cuda)
        colmap = tools.resolve("colmap")
        if colmap is None:
            state.notify("Survey mode needs COLMAP: install the reconstruction tools first", ERROR)
            return False
        self.hub._hub_clear_session(notify=False)
        self.hub.projects.cleared()
        with self._log(out) as log:
            engine = EngineProcess(folders, out, colmap, options or self.options_from_args(), log)
            self.engine, self.out = engine, out
            status = self.status = SurveyStatus(engine, _describe(folders), str(out), step="alignment")
            status.timings["loading"] = round(self.load_s, 1)
            self._publish()
            log(f"[survey] aligning {_describe(folders)} -> {out}")
            state.notify(f"Survey: aligning {_describe(folders, names=True)}", OK)
            engine.start()
            if not self._wait(engine):
                status.fail("stopped")
                return False
            if engine.error is not None:
                engine.stop()
                status.fail(str(engine.error))
                state.notify(f"Survey stopped: {engine.error}", ERROR)
                return False
            engine.result["folders"] = [str(f) for f in folders]
            engine.result["folder"] = str(folders[0])
            status.finished = time.time()
            self._report(out, engine, status)
            state.notify(f"Aligned {engine.result['registered']:,} photos in "
                         f"{status.elapsed / 60:.1f} min", OK)
        self.hub._hub_load_dataset(engine.result["scene"])
        self._size_presets()
        self._publish()
        return True

    def train(self, out: Path, setup) -> bool:
        """Train the aligned survey in ``out`` (tile by tile) and save it as its project."""
        engine = EngineProcess.saved(out, print)
        if engine is None:
            self.state.notify(f"{out} has no aligned survey: align it first", WARN)
            return False
        status = self._idle(out, engine, step="training")
        status.started, status.finished = time.time(), 0.0
        with self._log(out) as log:
            engine._log = log
            tiles = len(engine.result.get("tiles") or [])
            log(f"[survey] training {out.name}" + (f" in {tiles} tiles" if tiles else ""))
            return self._train_and_save(engine, out, setup, log) is not None

    def train_scene(self, scene_dir: str, setup) -> bool:
        """"Train again" on a survey's scene goes through its tiles; False when it is no survey."""
        out = survey_folder(scene_dir)
        if out is None or Path(scene_dir).parent.name != "_survey":
            return False
        self.train(out, setup)
        return True

    def ortho(self, out: Path) -> bool:
        """The orthophoto and DSM of the trained survey in ``out``."""
        from trainer.data.ply import load_ply
        from trainer.frontend.project import model_path_for
        engine = EngineProcess.saved(out, print)
        project = project_path(out)
        if engine is None or not project.is_file():
            self.state.notify(f"{out.name} has no trained model yet: train it first", WARN)
            return False
        if self.hub.projects.path != project.resolve():
            self.hub.projects.open_project(project)
        status = self._idle(out, engine, step="orthophoto")
        status.started, status.finished, status.stage = time.time(), 0.0, "orthophoto"
        with self._log(out) as log:
            try:
                self.state.begin_activity("Survey: reading the model")
                try:
                    means = load_ply(model_path_for(project))["means"]
                finally:
                    self.state.end_activity()
                self._orthophotos(out, engine, {"means": means})
            except Exception as error:                 # noqa: BLE001
                status.fail(str(error))
                report_exception("[survey] orthophoto failed", error, self.state)
                return False
            status.ortho = self._ortho_files(out)
            status.timings["orthophoto"] = round(time.time() - status.started, 1)
            status.stage, status.finished = "", time.time()
            self._report(out, engine, status)
            log(f"[survey] orthophoto and DSM in {status.elapsed:.0f} s -> {out / 'ortho'}")
            self.state.notify(f"Orthophoto ready in {status.elapsed / 60:.1f} min", OK)
        return True

    def _train_and_save(self, engine, out: Path, setup, log) -> Path | None:
        state, status, result = self.state, self.status, engine.result
        status.stage = "training"
        t = time.perf_counter()
        try:
            if result.get("tiles"):
                data = self._train_tiles(result["tiles"], setup, log)
            else:
                self._size_setup(setup, result["registered"], result.get("points", 0))
                data = self._train(result["scene"], setup, log)
        except Exception as error:                     # noqa: BLE001
            status.fail(str(error))
            report_exception("[survey] training failed", error, state)
            return None
        if data is None:
            status.fail("training stopped")
            return None
        status.detail = ""
        status.splats = int(len(data["means"]))
        project = self._save(out, engine, data, [Path(f) for f in folders_of(result)] or [out])
        status.timings["training"] = round(time.perf_counter() - t, 1)
        status.timings.pop("refining details", None)
        status.ortho = self._ortho_files(out)
        status.trained = True
        status.stage, status.finished = "", time.time()
        self._show(out, engine, status)
        log(f"[survey] trained in {status.elapsed:.0f} s: {status.splats:,} splats -> {project}")
        state.notify(f"Survey trained in {status.elapsed / 60:.1f} min", OK)
        return project

    def _show(self, out: Path, engine: EngineProcess, status: SurveyStatus) -> None:
        """Save a finished step's figures and show them (opening the project showed the old ones)."""
        self._report(out, engine, status)
        engine.result["splats"], engine.result["timings"] = status.splats, status.all_timings()
        self.engine, self.status, self.out = engine, status, out
        self._publish()

    def _publish(self) -> None:
        ws = self.app.viewer.workspace
        if ws is not None:
            ws.survey = self.status

    def _wait(self, engine: EngineProcess) -> bool:
        """Until the alignment ends; False when the window closed or the survey was stopped."""
        while not engine.done.wait(0.2):
            if not self.app._viewer.is_alive():
                engine.stop()
                return False
            if self.state.take_command() == "survey_stop":
                engine.stop()
                self.state.notify("Survey stopped", WARN)
                return False
        return True

    def _train_tiles(self, tiles: list[dict], setup, log) -> dict | None:
        """Train every tile in turn and keep each one's splats above its own ground."""
        from trainer.survey import tiles as T
        tiles = [T.Tile.from_json(t) for t in tiles]
        parts = []
        for k, tile in enumerate(tiles):
            self.status.part = k / len(tiles)
            self.status.detail = f"tile {k + 1} of {len(tiles)} ({tile.photos} photos)"
            self.state.notify(f"Survey: training tile {k + 1} of {len(tiles)}", OK)
            self._size_setup(setup, tile.photos, tile.points)
            data = self._train(tile.scene, setup, log)
            if data is None or self.app.viewer.stop_requested():
                return None
            keep = T.owner(np.asarray(data["means"])[:, :2], tiles) == k
            parts.append(T.crop(data, keep))
            log(f"[survey] tile {k + 1} of {len(tiles)}: kept {int(keep.sum()):,} of "
                f"{len(keep):,} splats")
        return T.concat(parts)

    def refine(self, out: Path, setup) -> bool:
        """Continue the trained survey's model on sharper photos, tile by tile."""
        from trainer.data.ply import load_ply
        from trainer.frontend.project import model_path_for
        engine = EngineProcess.saved(out, print)
        project = project_path(out)
        if engine is None or not project.is_file():
            self.state.notify(f"{out.name} has no trained model yet: train it first", WARN)
            return False
        opts = replace(self.app.viewer.workspace.refine)
        status = self._idle(out, engine, step="refining")
        status.started, status.finished, status.stage = time.time(), 0.0, "refining"
        self.app.viewer.clear_stop_request()
        model = model_path_for(project)
        with self._log(out) as log:
            try:
                data = load_ply(model)
                refined = self._refine_tiles(out, engine, data, opts, setup, log)
                if refined is None:
                    raise InterruptedError("stopped")
                self.state.begin_activity("Saving the refined model")
                backup = model.with_name(f"{project.stem}.before_refine.ply")
                shutil.copyfile(model, backup)
                status.detail, status.splats = "", int(len(refined["means"]))
                self._save(out, engine, refined, [Path(f) for f in folders_of(engine.result)] or [out])
            except Exception as error:                 # noqa: BLE001
                self.state.end_activity()
                stopped = isinstance(error, InterruptedError)
                status.fail("stopped" if stopped else str(error))
                if stopped:
                    self.state.notify("Refining stopped; the model is unchanged", WARN)
                else:
                    report_exception("[survey] refining failed", error, self.state)
                    self.state.notify("Refining failed; the model is unchanged", ERROR)
                failed = status.failed
                self.hub.projects.open_project(project)
                self.status.step = "refining"
                self.status.fail(failed)
                return False
            self.state.end_activity()
            status.timings["refining details"] = round(
                status.timings.get("refining details", 0.0) + time.time() - status.started, 1)
            status.trained, status.ortho = True, self._ortho_files(out)
            status.stage, status.finished = "", time.time()
            self._show(out, engine, status)
            self.hub.products.last_refine_backup = str(backup)
            log(f"[survey] refined in {status.elapsed:.0f} s: {status.splats:,} splats -> {project}")
            self.state.notify(f"Details refined in {status.elapsed / 60:.1f} min", OK)
        return True

    def _refine_tiles(self, out: Path, engine: EngineProcess, data: dict, opts, setup, log):
        """``data`` with the splats above each tile's ground replaced by its refined ones; None
        when stopped before the first tile ended."""
        from trainer.frontend.app import host_memory_bytes
        from trainer.frontend.reconstruction import ReconTools
        from trainer.frontend.refine import merge_models, refine_overrides
        from trainer.survey import sharp
        from trainer.survey import tiles as T
        status, result = self.status, engine.result
        tiles = [T.Tile.from_json(t) for t in result.get("tiles") or []] or [
            T.Tile((-T.INF, -T.INF), (T.INF, T.INF), result["registered"], result["registered"],
                   result.get("points", 0), result["scene"])]
        folders = folders_of(result)
        size = sharp.size_for(opts.resolution, max(t.photos for t in tiles),
                              sharp.largest_photo(folders), host_memory_bytes())
        tools = ReconTools(colmap_bin=self.app.args.colmap_bin, glomap_bin=self.app.args.glomap_bin,
                           recon_cuda=self.app.args.recon_cuda)
        photos = sharp.SharpPhotos(out, size, tools.resolve("colmap") or "", folders)
        photos.on_progress = lambda what, part: self._sharp_progress(photos, what, part)
        status.detail = f"preparing sharper photos ({size:,} px)"
        self.state.begin_activity("Preparing sharper photos")
        try:
            if not photos.ready and not photos.colmap.exe:
                raise RuntimeError("refining needs COLMAP: install the reconstruction tools first")
            photos.prepare()
        except RuntimeError:
            if self.app.viewer.stop_requested():
                return None
            raise
        finally:
            self.state.end_activity()
        log(f"[survey] refining on {size:,} px photos (trained on 1,600 px)")
        means = np.asarray(data["means"])
        mine = T.owner(means[:, :2], tiles)
        box, seen = self._refine_box(opts, photos.scene)
        target = box(means) if box else np.ones(len(means), dtype=bool)
        info = result.get("tiling") or {}
        reach = float(info.get("margin", 0.0)) + 0.5 * float(info.get("footprint", 0.0))
        degree = sh_degree(data)
        jobs = []
        for k, tile in enumerate(tiles):
            names = set(io.read_model(Path(tile.scene) / "sparse" / "0").names)
            names = names & seen if seen is not None else names
            if names and (target & (mine == k)).any():
                jobs.append((k, tile, names))
        if not jobs:
            raise RuntimeError("no photo sees the region")
        parts = []
        for i, (k, tile, names) in enumerate(jobs):
            status.part, status.count = i / len(jobs), len(jobs)
            status.detail = f"refining tile {i + 1} of {len(jobs)} ({len(names)} photos)"
            self.state.notify(f"Refining tile {i + 1} of {len(jobs)}", OK)
            seed = T.crop(data, T.inside(means[:, :2], tile.lo, tile.hi, reach))
            overrides = refine_overrides(opts, current_splats=len(seed["means"]), downsample=1)
            own = int((target & (mine == k)).sum())
            overrides["max_splats"] = len(seed["means"]) + int(own * max(0.0, opts.growth - 1.0))
            overrides |= {"image_residency": "stream", "sh_degree": degree}
            scene = photos.part(f"tile_{k + 1}", names, tile.scene)
            new = self._train(scene, setup, log, seed=seed, overrides=overrides)
            if new is None or self.app.viewer.stop_requested():
                break
            at = np.asarray(new["means"])
            keep = T.owner(at[:, :2], tiles) == k
            if box:
                keep &= box(at)
            parts.append((target & (mine == k), T.crop(new, keep)))
            log(f"[survey] refined tile {i + 1} of {len(jobs)}: "
                f"{own:,} -> {int(keep.sum()):,} splats")
        return merge_models(data, parts) if parts else None

    def _sharp_progress(self, photos, what: str, part: float | None) -> None:
        if part is None:
            self.state.begin_activity(what)
        else:
            self.state.set_progress(what, part)
        if self.app.viewer.stop_requested() or self.state.take_command() in ("survey_stop", "cancel"):
            photos.colmap.stop()
            raise InterruptedError("stopped")

    def _refine_box(self, opts, scene: Path):
        """(whether each point is in the clip box, the photos that see it); (None, None) when the
        whole model is refined."""
        if opts.region != "box":
            return None, None
        from trainer.data.colmap import load_colmap
        from trainer.frontend.refine import box_samples, cameras_seeing_box
        ws = self.app.viewer.workspace
        if ws is None or not ws.clip.enabled:
            raise RuntimeError("turn on the region around the area to refine")
        centre, half = np.asarray(ws.clip.center, float), np.asarray(ws.clip.half, float)
        axes = np.asarray(ws.clip.axes(ws.vertical()), float)
        images = load_colmap(scene).images
        seen = cameras_seeing_box([im.camera for im in images], range(len(images)),
                                  box_samples(centre, axes, half))
        return (lambda p: np.all(np.abs((np.asarray(p, float) - centre) @ axes.T) <= half, axis=1),
                {images[i].image_name for i in seen})

    def _train(self, scene_dir: str, setup, log, seed: dict | None = None,
               overrides: dict | None = None) -> dict | None:
        """Train the whole scene in the window; its splats in the site frame. ``seed`` (splats in
        that frame) continues a model instead of starting from the points."""
        import contextlib
        from trainer.data.colmap import load_colmap
        with contextlib.ExitStack() as stack:
            prepared = None
            if seed is not None:
                prepared = load_colmap(scene_dir, init_opacity=self.app.args.init_opacity)
                stack.callback(self.hub._end_refine)
                seed = P.shifted(seed, -np.asarray(prepared.origin))
            return self._train_prepared(scene_dir, setup, log, seed, overrides or {}, prepared,
                                        stack)

    def _train_prepared(self, scene_dir, setup, log, seed, overrides, prepared,
                        stack) -> dict | None:
        from trainer.frontend.hub import _pipeline_model
        from trainer.frontend.refine import overridden
        from trainer.frontend.settings import LARGE, SCENE_SIZE
        app, state = self.app, self.state
        setup.set(SCENE_SIZE, LARGE)
        state.reset_for_new_run()
        state.training_initializing(overrides.get("iters") or setup.get("iters"))
        state.begin_activity("Survey: loading the aligned photos")
        if seed is None:
            app.viewer.clear_stop_request()
        app.viewer.suspend_rendering()
        try:
            app._begin_repeat_run()
            self.hub._apply_hub_setup(setup)
            app.args.downsample = 1
            app.args.eval_holdout = 0
            if seed is not None:
                stack.enter_context(overridden(app.args, overrides))
                app.refine_seed, app.refine_cameras = seed, None
                self.hub._reconfigure_viewer_model()
        finally:
            app.viewer.resume_rendering()
        app.prepare_scene_data(scene_dir, prepared)
        app.viewer.suspend_rendering()
        try:
            app.prepare_gpu()
        finally:
            app.viewer.resume_rendering()
        app.viewer.attach_scene(app._sceneContext.camera_sets(), snap=True)
        app.viewer.push_snapshot(app._pipeline)
        state.end_activity()
        started = time.perf_counter()
        summary = app.run_training_and_post(hold_viewer=False)
        if summary is None:
            return None
        app.viewer.suspend_rendering()
        try:
            data = _pipeline_model(app._pipeline)
            origin = getattr(app.scene_context.colmapScene, "origin", (0.0, 0.0, 0.0))
            app._release_run_resources()
        finally:
            app.viewer.resume_rendering()
        if origin is not None and any(origin):
            data = P.shifted(data, origin)
        log(f"[survey] trained: {summary.iterations:,} steps, {len(data['means']):,} splats in "
            f"{time.perf_counter() - started:.0f} s")
        return data

    def _save(self, out: Path, engine: EngineProcess, data: dict, folders: list[Path]) -> Path:
        """The georeferenced project, opened in the window."""
        from trainer.data.ply import write_snapshot_ply
        from trainer.frontend.project import Project, model_path_for, save_project
        from trainer.frontend.project_hub import _write_origin
        path = project_path(out)
        model = model_path_for(path)
        fresh = model.with_name(f"{path.stem}.saving.ply")
        write_snapshot_ply(data, fresh)
        fresh.replace(model)
        _write_origin(model, engine.frame.origin)
        r = engine.result
        notes = (f"Survey of {_describe(folders)}: {r['registered']:,} of {r['photos']:,} photos aligned "
                 f"({len(r['sites'])} site{'s' if len(r['sites']) != 1 else ''}). "
                 "Orthophoto and DSM: ortho/")
        save_project(Project(dataset=str(folders[0]), scene_dir=r["scene"], model=str(model),
                             origin=engine.frame.origin, crs=engine.frame.crs, notes=notes),
                     path)
        self.hub.projects.open_project(path)
        return path

    def _orthophotos(self, out: Path, engine: EngineProcess, data: dict) -> None:
        """An orthophoto and a DSM per site (separate sites are not one huge empty raster),
        plus GDAL mosaics of them."""
        from trainer.frontend.viewer import exports as X
        r = engine.result
        zlo, zhi = r["zrange"]
        frame = X.PlanFrame.of((0.0, 0.0, 1.0), True)
        means = np.asarray(data["means"], dtype=np.float64)
        ox, oy, _ = engine.frame.origin
        tiles, dems = [], []
        reach = max(2.0, 0.3 * r["height"])
        for k, site in enumerate(r["sites"]):
            look = engine.placed_looks()[engine.site_of == k]
            if not len(look):
                continue
            lo, hi = np.percentile(look, 1, axis=0), np.percentile(look, 99, axis=0)
            pad = max(reach, 0.1 * float(np.max(hi - lo)))
            x0, y0 = lo - pad
            x1, y1 = hi + pad
            inside = ((means[:, 0] >= x0) & (means[:, 0] <= x1)
                      & (means[:, 1] >= y0) & (means[:, 1] <= y1))
            if not inside.any():
                continue
            gsd = max(r["gsd"] * 1.5, max(x1 - x0, y1 - y0) / ORTHO_MAX_PX)
            extent = (float(x0), float(x1), float(y0), float(y1), zlo, zhi)
            self.state.begin_activity(f"Orthophoto of {site['label']}", 0.0)
            try:
                ortho = X.render_orthophoto(
                    lambda cam, w, h: self.viewer.render_image(cam, w, h, alpha=True), frame,
                    extent, gsd, progress=lambda label, f: self.state.set_progress(label, f))
                dem_cell = gsd * 4.0
                dem = X.elevation_model(means[inside], frame, extent, dem_cell)
                name = "orthophoto" if len(r["sites"]) == 1 else f"site_{k + 1}"
                path = out / "ortho" / f"{name}.tif"
                path.parent.mkdir(parents=True, exist_ok=True)
                X.save_ortho_and_dem(path, ortho, dem, extent, gsd, dem_cell, engine.frame.origin, True)
                dem_path = path.with_name(path.stem + "_dem.tif")
                for p in (path, dem_path):
                    P.write_prj(p, engine.frame.zone, engine.frame.south)
            finally:
                self.state.end_activity()
            tiles.append({"path": str(path), "x0": x0 + ox, "y1": y1 + oy, "gsd": gsd,
                          "width": ortho.shape[1], "height": ortho.shape[0]})
            dems.append({"path": str(dem_path), "x0": x0 + ox, "y1": y1 + oy, "gsd": dem_cell,
                         "width": dem.shape[1], "height": dem.shape[0]})
        if len(tiles) > 1:
            zone, south = engine.frame.zone, engine.frame.south
            P.write_mosaic(out / "ortho" / "orthophoto.vrt", tiles, zone, south)
            P.write_mosaic(out / "ortho" / "dsm.vrt", dems, zone, south, bands=1, dtype="Float32",
                           nodata=-9999.0)

    def _report(self, out: Path, engine: EngineProcess, status: SurveyStatus) -> None:
        r = dict(engine.result)
        r["timings"] = status.all_timings()
        r["splats"] = status.splats
        P.write_report(out / "survey.json", r)
