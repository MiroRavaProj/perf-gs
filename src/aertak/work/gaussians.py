"""Training and refining Gaussian splats with PERF-GS, without a window."""
from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from aertak.work.job import Job, Stopped

PREVIEW_S = 4.0
PREVIEW_SPLATS = 1_500_000


def _session(job: Job):
    """The trainer's link to the outside: stop requests in, progress and previews out."""
    from trainer.frontend.viewer.viewer_control import ViewerSession

    class Link(ViewerSession):
        def __init__(self) -> None:
            super().__init__(None)
            self.before, self.share, self.detail = 0.0, 1.0, ""
            self.shown = self.counted = time.monotonic()
            self.number = 0
            self.training = False
            self.origin = (0.0, 0.0, 0.0)

        def stop_requested(self) -> bool:
            return job.stop.is_set()

        def set_training_active(self, active: bool = True) -> None:
            self.training = active
            super().set_training_active(active)

        def push_snapshot(self, pipeline) -> None:
            now = time.monotonic()
            if now - self.counted > 1.0:
                self.counted = now
                with pipeline.runtime.queue_scope():
                    self.state.publish_training(gaussians=pipeline.primitives.count())
            if job.watch.is_set() and now - self.shown > PREVIEW_S:
                self.preview(pipeline)
                self.shown = time.monotonic()

        def preview(self, pipeline) -> None:
            with pipeline.runtime.queue_scope():
                pipeline.runtime.wait_for_idle()
                splats = pipeline.primitives.read()
            splats = splats[::max(1, -(-len(splats) // PREVIEW_SPLATS))]
            self.number += 1
            path = job.temp / f"preview_{self.number}.npy"
            np.save(path, splats)
            job.emit("preview", path=str(path), origin=list(self.origin))
            for k in range(max(1, self.number - 4), self.number - 1):
                with contextlib.suppress(OSError):
                    (job.temp / f"preview_{k}.npy").unlink(missing_ok=True)

        def tell(self) -> None:
            while True:
                if self.training:
                    s = self.state.snapshot().stats
                    job.progress(self.before + self.share * s.fraction, self.detail, step=s.step,
                                 steps=s.total, splats=s.gaussians, rate=round(s.it_per_s, 1))
                time.sleep(0.5)

    link = Link()
    threading.Thread(target=link.tell, daemon=True, name="aertak-progress").start()
    return link


class Trainer:
    """PERF-GS on one GPU device, for as many scenes as the step trains."""

    def __init__(self, job: Job) -> None:
        from trainer.frontend.app import TrainingApplication
        from trainer.frontend.cli import parse_args
        from trainer.frontend.settings import LARGE, PRESET, SCENE_SIZE, SETTINGS_MAP, TrainingSetup
        self.job = job
        sys.argv = sys.argv[:1]
        args = parse_args(["--no-viewer"])
        self.setup = TrainingSetup.from_args(args)
        self.setup.set(SCENE_SIZE, LARGE)
        s = dict(job.settings)
        self.setup.set_index(PRESET, SETTINGS_MAP[PRESET].choice_index(s.pop("quality", "balanced")))
        self.fixed = {k: v for k, v in s.items() if k in SETTINGS_MAP and v}
        self.app = TrainingApplication(args)
        self.link = self.app.viewer = _session(job)
        self.app._create_device()
        self._noise()

    def _noise(self) -> None:
        """The licence-free noise pattern, where the published one is not wanted or not there."""
        from aertak import config
        from trainer.backend.render import stbn_table
        from trainer.frontend.stbn_download import is_valid_nvidia_volume
        if config.settings()["free_noise"] or not is_valid_nvidia_volume(stbn_table.nvidia_volume_path()):
            self.app.args.stbn_source = stbn_table.SOURCE_WHITE

    def train(self, scene: str, photos: int, points: int, seed: dict | None = None,
              overrides: dict | None = None, region=None) -> dict:
        """The splats trained on ``scene`` in its site frame; ``seed`` continues a model.

        With a ``region``, photos that do not see it are left out, and what they show of the rest
        is ignored."""
        from dataclasses import replace

        from aertak.region import TrainingRegion
        from trainer.data.colmap import load_colmap
        from trainer.data.stereo import DEFAULT_SEED_LIMIT
        from trainer.frontend.hub import _pipeline_model
        from trainer.frontend.refine import overridden
        from trainer.frontend.settings import SceneScale
        from trainer.survey import products as P
        app = self.app
        with contextlib.ExitStack() as stack:
            prepared = None
            if seed is not None:
                prepared = load_colmap(scene, init_opacity=app.args.init_opacity)
                seed = P.shifted(seed, -np.asarray(prepared.origin))

            def end() -> None:
                app.refine_seed = app.refine_cameras = app.region = None
            stack.callback(end)
            if region is not None:
                prepared = prepared or load_colmap(scene, init_opacity=app.args.init_opacity)
                here = TrainingRegion(region.moved(-np.asarray(prepared.origin)))
                kept = here.photos(prepared.images)
                if not kept:
                    raise RuntimeError("no photo sees the reconstruction region")
                if len(kept) < len(prepared.images):
                    self.job.log(f"{len(kept)} of {len(prepared.images)} photos see the region")
                    photos = len(kept)
                prepared = replace(prepared, images=kept)
                app.region = here
            if getattr(app.args, "stereo_init", False):
                points += DEFAULT_SEED_LIMIT
            self.setup.set_scene(SceneScale(images=photos, points=points))
            app._begin_repeat_run()
            self.link.state.reset_for_new_run()
            self.setup.apply_to(app.args)
            for key, value in self.fixed.items():
                setattr(app.args, key, value)
            app.args.downsample, app.args.eval_holdout = 1, 0
            if seed is not None:
                stack.enter_context(overridden(app.args, overrides))
                app.refine_seed = seed
            app.prepare_run(scene, prepared)
            self.link.origin = getattr(app.scene_context.colmapScene, "origin", (0.0, 0.0, 0.0))
            self.job.check()
            summary = app.run_training_and_post(hold_viewer=False)
            self.link.training = False
            if summary is None or self.job.stop.is_set():
                raise Stopped("stopped")
            data = _pipeline_model(app._pipeline)
            origin = self.link.origin
            app._release_run_resources()
        return P.shifted(data, origin) if any(origin) else data


def _margin(result: dict) -> float:
    """How far around the region to train, so that its edge looks like the rest (metres)."""
    return min(10.0, 0.05 * float(result.get("height") or 20.0))


def _crop(data: dict, region) -> dict:
    from trainer.survey import tiles as T
    return data if region is None else T.crop(data, region.contains(np.asarray(data["means"])))


def tiles_of(result: dict):
    from trainer.survey import tiles as T
    return [T.Tile.from_json(t) for t in result.get("tiles") or []] or [
        T.Tile((-T.INF, -T.INF), (T.INF, T.INF), result["registered"], result["registered"],
               result.get("points", 0), result["scene"])]


def _parts(job: Job, jobs: list, keep, train) -> list[tuple[int, dict]]:
    """Every tile's splats: those finished before a restart read back, the others from ``train``."""
    from trainer.data.ply import load_ply, write_snapshot_ply
    parts = []
    stamp = job.temp / "tiles.json"
    want = json.dumps([job.settings, job.get("source"), job.get("region"), [(k, t.photos) for k, t, *_ in jobs]], default=str)
    if not (stamp.is_file() and stamp.read_text(encoding="utf-8") == want):
        for old in job.temp.glob("tile_*.ply"):
            old.unlink()
        stamp.write_text(want, encoding="utf-8")
    for i, (k, tile, *more) in enumerate(jobs):
        path = job.temp / f"tile_{k + 1}.ply"
        if len(jobs) > 1 and path.is_file():
            job.log(f"tile {i + 1} of {len(jobs)} was finished before")
            parts.append((k, load_ply(path)))
            continue
        job.check()
        data = keep(k, train(i, k, tile, *more))
        if len(jobs) > 1:
            fresh = path.with_name("saving.ply")
            write_snapshot_ply(data, fresh)
            fresh.replace(path)
        parts.append((k, data))
        job.log(f"tile {i + 1} of {len(jobs)}: {len(data['means']):,} splats")
    return parts


def _save(job: Job, data: dict, origin, **facts) -> None:
    from trainer.data.ply import write_snapshot_ply
    from trainer.frontend.project_hub import _write_origin
    folder = job.folder("model")
    folder.mkdir(parents=True, exist_ok=True)
    job.progress(1.0, "saving the model")
    fresh = folder / "saving.ply"
    write_snapshot_ply(data, fresh)
    fresh.replace(folder / "model.ply")
    _write_origin(folder / "model.ply", origin)
    for old in job.temp.glob("tile_*.ply"):
        old.unlink()
    for old in job.temp.glob("preview_*.npy"):
        with contextlib.suppress(OSError):
            old.unlink()
    job.result(splats=int(len(data["means"])), **facts)


def train(job: Job) -> None:
    """The aligned photos to a model, tile by tile."""
    from trainer.survey import tiles as T
    result = json.loads((job.folder("alignment") / "survey.json").read_text(encoding="utf-8"))
    tiles = tiles_of(result)
    region = job.region
    wide = region and region.grown(_margin(result))
    jobs = [(k, t) for k, t in enumerate(tiles) if region is None or region.meets(t.lo, t.hi)]
    if not jobs:
        raise RuntimeError("nothing of the survey lies in the reconstruction region")
    n = len(jobs)
    job.progress(0.0, "starting the trainer")
    trainer = Trainer(job)
    started = time.perf_counter()

    def one(i: int, k: int, tile) -> dict:
        trainer.link.before, trainer.link.share = i / n, 1.0 / n
        trainer.link.detail = f"tile {i + 1} of {n}" if n > 1 else "training"
        job.progress(i / n, f"tile {i + 1} of {n}: loading {tile.photos} photos" if n > 1
                     else f"loading {tile.photos} photos")
        return trainer.train(tile.scene, tile.photos, tile.points, region=wide)

    def keep(k: int, data: dict) -> dict:
        data = _crop(data, region)
        return T.crop(data, T.owner(np.asarray(data["means"])[:, :2], tiles) == k) if len(tiles) > 1 else data

    parts = _parts(job, jobs, keep, one)
    data = T.concat([p for _, p in parts])
    if not len(data["means"]):
        raise RuntimeError("nothing was found in the reconstruction region")
    _save(job, data, result["frame"]["origin"], seconds=round(time.perf_counter() - started, 1))


def refine(job: Job) -> None:
    """A trained model continued on sharper photos, tile by tile."""
    from aertak.work.alignment import colmap
    from trainer.data.ply import load_ply
    from trainer.frontend.app import host_memory_bytes
    from trainer.frontend.refine import RefineOptions, merge_models, refine_overrides
    from trainer.frontend.survey_hub import sh_degree
    from trainer.survey import colmap_io as io
    from trainer.survey import sharp
    from trainer.survey import tiles as T
    from trainer.survey.engine import folders_of
    out = job.folder("alignment")
    result = json.loads((out / "survey.json").read_text(encoding="utf-8"))
    tiles = tiles_of(result)
    folders = folders_of(result)
    s = job.settings
    size = sharp.size_for(s.get("photos", "2x"), max(t.photos for t in tiles),
                          sharp.largest_photo(folders), host_memory_bytes())
    prepared = 0.12
    exe = colmap()

    def preparing(what: str, part: float | None) -> None:
        job.progress(prepared * (part or 0.0), f"{what.lower()} ({size:,} px)")
        if job.stop.is_set():
            photos.colmap.stop()
            raise Stopped("stopped")

    photos = sharp.SharpPhotos(out, size, exe or "", folders, preparing)
    if not photos.ready and exe is None:
        raise RuntimeError("refining needs COLMAP")
    try:
        photos.prepare()
    except RuntimeError:
        job.check()
        raise
    job.progress(prepared, "reading the model")
    region = job.region
    wide = region and region.grown(_margin(result))
    data = _crop(load_ply(Path(job["source"])), region)
    if not len(data["means"]):
        raise RuntimeError("the model has nothing in the reconstruction region")
    means = np.asarray(data["means"])
    mine = T.owner(means[:, :2], tiles)
    info = result.get("tiling") or {}
    margin, half = float(info.get("margin", 0.0)), 0.5 * float(info.get("footprint", 0.0))
    opts = RefineOptions(resolution=s.get("photos", "2x"), steps=int(s.get("steps", 4000)),
                         growth=float(s.get("growth", 1.6)))
    jobs = []
    for k, tile in enumerate(tiles):
        names = set(io.read_model(Path(tile.scene) / "sparse" / "0").names)
        if names and (mine == k).any():
            jobs.append((k, tile, names))
    trainer = Trainer(job)
    started, n = time.perf_counter(), len(jobs)

    def one(i: int, k: int, tile, names: set[str]) -> dict:
        share = (1.0 - prepared) / n
        trainer.link.before, trainer.link.share = prepared + i * share, share
        trainer.link.detail = f"refining tile {i + 1} of {n}" if n > 1 else "refining"
        job.progress(trainer.link.before, f"{trainer.link.detail}: loading {len(names)} photos")
        scene = photos.part(f"tile_{k + 1}", names, tile.scene)
        for reach in (margin + half, margin + 0.4 * half, margin):
            seed = T.crop(data, T.inside(means[:, :2], tile.lo, tile.hi, reach))
            over = refine_overrides(opts, current_splats=len(seed["means"]), downsample=1)
            over["max_splats"] = len(seed["means"]) + int((mine == k).sum() * max(0.0, opts.growth - 1.0))
            over |= {"image_residency": "stream", "sh_degree": sh_degree(data)}
            try:
                return trainer.train(scene, tile.photos, tile.points, seed, over, wide)
            except RuntimeError as error:
                if "VRAM budget" not in str(error) or reach == margin:
                    raise
                job.log("too many splats around this tile for the GPU: using fewer")

    def keep(k: int, new: dict) -> dict:
        new = _crop(new, region)
        return T.crop(new, T.owner(np.asarray(new["means"])[:, :2], tiles) == k)

    parts = _parts(job, jobs, keep, one)
    new = merge_models(data, [(mine == k, p) for k, p in parts])
    _save(job, new, result["frame"]["origin"], photo_px=size,
          seconds=round(time.perf_counter() - started, 1))
