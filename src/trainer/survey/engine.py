# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The survey engine: geotagged photos to one georeferenced, undistorted COLMAP scene.

All photos are aligned together in one pass: working copies at the feature size, SIFT features
on the GPU, matching of the pairs chosen from the photos' GPS look points
(:mod:`trainer.survey.pairs`), then Keystone's GPU adjustment from the photos' own poses
(:mod:`trainer.survey.keystone`), or COLMAP's global mapper where it cannot run. When the photos
cover separate sites there is one model per site; each is placed in the site frame
by its GPS (:mod:`trainer.survey.align`) and they are merged into one scene."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from trainer.survey import align as A
from trainer.survey import colmap_io as io
from trainer.survey import keystone as K
from trainer.survey.frame import SiteFrame
from trainer.survey.pairs import PhotoSet
from trainer.survey.photos import labelled, list_photos, read_photo
from trainer.survey.sfm import FEATURE_SIZE, Colmap

Log = Callable[[str], None]

STAGES = ("reading photos", "preparing photos", "features", "matching", "mapping",
          "refining", "placing", "undistorting", "tiling")
MIN_MODEL = 8


@dataclass
class SurveyOptions:
    image_size: int = 1600
    video_stride: int = 2
    dense: bool = False
    refine: bool = True
    aligner: str = "keystone"
    chunk_photos: int = K.CHUNK_PHOTOS
    memory_gb: float = 0.0
    exclude: tuple[str, ...] = ()
    cache: str = ""


class SurveyEngine(threading.Thread):
    """The alignment itself. In the studio it runs in its own process (:class:`EngineProcess`):
    its Python work then never waits on the viewer's render thread."""

    def __init__(self, roots: list[Path], out: Path, colmap_exe: str | Path,
                 options: SurveyOptions, log: Log) -> None:
        super().__init__(daemon=True, name="survey-engine")
        self.roots = [Path(r) for r in roots]
        self.out, self.opts, self._log = Path(out), options, log
        self.work = self.out / "_survey"
        keep = Path(options.cache) if options.cache else self.work
        keep.mkdir(parents=True, exist_ok=True)
        self.images = keep / "images"
        self.scene = self.work / "scene"
        self.colmap = Colmap(colmap_exe, self.images, self.work, self.log)
        self.colmap.database = keep / "database.db"
        self.keystone = K.Keystone(self.work, self.images, self.colmap.database, self.log,
                                   options.chunk_photos, options.memory_gb)
        self.photos = PhotoSet(video_stride=options.video_stride)
        self.frame: SiteFrame | None = None
        self.stage = ""
        self.timings: dict[str, float] = {}
        self.photo_count = 0
        self.unusable = 0
        self.pair_count = 0
        self.aligner = options.aligner
        self.count = (0, 0)
        self.colmap.on_progress = self._counted
        self.sites: list[dict] = []
        self.eyes = np.zeros((0, 3))
        self.dirs = np.zeros((0, 3))
        self.site_of = np.zeros(0, dtype=int)
        self.placed_names: list[str] = []
        self.result: dict = {}
        self.error: Exception | None = None
        self.done = threading.Event()
        self._cancel = threading.Event()
        self.on_change: Callable[[], None] = lambda: None

    @property
    def used(self) -> int:
        return len(self.photos.kept)

    def placed_looks(self) -> np.ndarray:
        return np.array([self.photos.look[n] for n in self.placed_names]).reshape(-1, 2)

    def log(self, message: str) -> None:
        self._log(f"[survey] {message}")

    def _counted(self, done: int, total: int) -> None:
        if (done, total) != self.count:
            self.count = (done, total)
            self.on_change()

    def stop(self) -> None:
        self._cancel.set()
        self.colmap.stop()
        self.keystone.stop()

    def run(self) -> None:
        try:
            self._run()
        except Exception as error:                     # noqa: BLE001 - reported to the hub
            self.error = error
            self.log(f"stopped: {error}")
        finally:
            self.stage = ""
            self.on_change()
            self.done.set()

    def _step(self, stage: str, work: Callable[[], object]):
        if self._cancel.is_set():
            raise RuntimeError("cancelled")
        self.stage, self.count = stage, (0, 0)
        self.on_change()
        started = time.perf_counter()
        out = work()
        self.timings[stage] = round(time.perf_counter() - started, 1)
        self.on_change()
        return out

    def _run(self) -> None:
        self.work.mkdir(parents=True, exist_ok=True)
        self._step("reading photos", self._read)
        names = self.photos.kept
        if len(names) < 3:
            raise RuntimeError(f"only {len(names)} usable geotagged photos")
        self._step("preparing photos", lambda: self._shrink(names))
        self._step("features", lambda: self.colmap.extract(
            {n: self.photos.photos[n].camera for n in names}))
        missing = self.colmap.missing(names)
        if missing:
            self.log(f"{len(missing):,} of {len(names):,} photos gave no features "
                     f"({', '.join(missing[:3])}...); see colmap.log")
        pairs = self.photos.pairs()
        self.pair_count = len(pairs)
        self.on_change()
        self.log(f"{len(pairs):,} photo pairs to match ({len(pairs) / len(names):.1f} per photo)")
        self._step("matching", lambda: self.colmap.match(pairs))
        sparse = self.work / "sparse"
        shutil.rmtree(sparse, ignore_errors=True)
        models = self._align_keystone(names, sparse) if self.opts.aligner == "keystone" else None
        if models is None:
            self.aligner = "colmap"
            self._step("mapping", lambda: self.colmap.map(names, sparse, dense=self.opts.dense))
            if self.opts.refine:
                self._step("refining", lambda: self._refine(sparse))
            models = self._step("placing", lambda: self._place(sparse))
        self._step("undistorting", lambda: self._undistort(models))
        tiles, info = self._step("tiling", self._tile)
        self.result = self._describe()
        self.result["tiles"] = [t.to_json() for t in tiles]
        self.result["tiling"] = info
        (self.work / "alignment.json").write_text(json.dumps(self.result, indent=1))
        self.log(f"aligned in {sum(self.timings.values()):.0f} s: "
                 + ", ".join(f"{k} {v:.0f} s" for k, v in self.timings.items()))

    def _read(self) -> None:
        jobs = [(p, root, label) for root, label in labelled(self.roots)
                for p in list_photos(root, self.opts.exclude)]
        with ThreadPoolExecutor(16) as pool:
            photos = list(pool.map(lambda j: read_photo(*j), jobs))
        good = [p for p in photos if p is not None]
        self.photo_count, self.unusable = len(jobs), len(jobs) - len(good)
        if not good:
            raise RuntimeError("no geotagged photos in " + ", ".join(map(str, self.roots)))
        first = min(good, key=lambda p: (p.stream, p.order))
        self.frame = SiteFrame.around(first.lat, first.lon, first.alt)
        for p in good:
            p.xyz = self.frame.to_site(p.lat, p.lon, p.alt)
        self.photos.add(good)
        self.log(f"{len(jobs):,} photos" + (f" in {len(self.roots)} folders" if len(self.roots) > 1 else "")
                 + f", {len(self.photos.kept):,} used"
                 + (f" ({self.photos.skipped:,} video frames thinned)" if self.photos.skipped else "")
                 + (f", {self.unusable} without GPS" if self.unusable else "")
                 + f"; site frame {self.frame.crs}, origin {self.frame.origin}")

    def _shrink(self, names: list[str]) -> None:
        """Working copies at the feature size (see :mod:`trainer.survey.shrink`); COLMAP's
        features and undistortion then never decode the full-size originals."""
        size = max(FEATURE_SIZE, self.opts.image_size)
        listing = self.work / "shrink.txt"
        listing.write_text("".join(f"{self.photos.photos[n].path}\t{self.images / n}\n"
                                   for n in names), encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        done = subprocess.run([sys.executable, "-m", "trainer.survey.shrink", str(size), str(listing)],
                              capture_output=True, text=True, creationflags=flags)
        if done.returncode != 0:
            raise RuntimeError(f"preparing the photos failed: {done.stderr.strip()[-400:]}")

    def _align_keystone(self, names: list[str], sparse: Path):
        """The placed models from Keystone; None to align with COLMAP's mapper instead."""
        if K.python() is None:
            self.log("Keystone is not installed (python -m trainer.survey.keystone): using COLMAP")
            return None
        photos = [self.photos.photos[n] for n in names]
        if not K.can_start(photos):
            self.log("some photos do not record where the camera looked: using COLMAP")
            return None
        try:
            rots, centres = self._step("mapping", lambda: K.start_poses(photos, self.frame.zone))
            looks = np.array([self.photos.look[n] for n in names])
            self._step("refining", lambda: self.keystone.refine(names, rots, centres, looks, sparse))
            return self._step("placing", lambda: self._place(sparse))
        except (RuntimeError, OSError, ValueError, KeyError) as error:
            if self._cancel.is_set():
                raise
            self.log(f"Keystone could not align these photos ({error}): using COLMAP")
            self.sites, self.placed_names = [], []
            self.eyes, self.dirs = np.zeros((0, 3)), np.zeros((0, 3))
            self.site_of = np.zeros(0, dtype=int)
            shutil.rmtree(sparse, ignore_errors=True)
            return None

    def _refine(self, sparse: Path) -> None:
        for d in sorted(p for p in sparse.iterdir() if p.is_dir() and (p / "images.bin").exists()):
            if len(io.read_model(d).names) >= MIN_MODEL:
                self.colmap.refine(d)

    def _place(self, sparse: Path) -> list[tuple[Path, A.Fit]]:
        """Every sub-model the mapper returned that agrees with its GPS, with its placement."""
        placed = []
        dirs = sorted(p for p in sparse.iterdir() if p.is_dir() and (p / "images.bin").exists())
        for d in dirs:
            model = io.read_model(d)
            if len(model.names) < MIN_MODEL:
                continue
            gps = np.array([self.photos.photos[n].xyz for n in model.names])
            fit = A.fit(model.centres, model.rotations, gps)
            label = f"site {len(self.sites) + 1}"
            if not fit.trusted:
                self.log(f"{len(model.names)} photos aligned together do not agree with their GPS "
                         f"({fit.summary()}); left out")
                continue
            self.sites.append({"label": label, "photos": len(model.names), "fit": fit.summary(),
                               "used": fit.used})
            placed.append((d, fit))
            moved = io.transformed(io.subset(model, fit.inliers), fit.scale, fit.rotation, fit.shift)
            self.dirs = np.vstack([self.dirs, moved.rotations[:, 2, :]])
            self.site_of = np.r_[self.site_of, np.full(len(moved.names), len(self.sites) - 1)]
            self.eyes = np.vstack([self.eyes, moved.centres])
            self.placed_names += moved.names
            self.on_change()
            self.log(f"{label}: {int(fit.inliers.sum())} photos placed; {fit.summary()}")
        if not placed:
            raise RuntimeError("the alignment does not agree with the photos' GPS")
        return placed

    def _undistort(self, models: list[tuple[Path, A.Fit]]) -> None:
        """One undistorted scene from all placed sub-models, in the site frame."""
        shutil.rmtree(self.scene, ignore_errors=True)
        (self.scene / "images").mkdir(parents=True)
        parts = []
        for k, (d, fit) in enumerate(models):
            out = self.work / f"undist_{k}"
            shutil.rmtree(out, ignore_errors=True)
            self.colmap.undistort(d, out, self.opts.image_size)
            model = io.read_model(out / "sparse")
            inliers = {n for n, ok in zip(io.read_model(d).names, fit.inliers) if ok}
            keep = np.array([n in inliers for n in model.names])
            model = io.subset(model, keep)
            parts.append(io.transformed(model, fit.scale, fit.rotation, fit.shift))
            for name in model.names:
                dst = self.scene / "images" / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                (out / "images" / name).replace(dst)
            shutil.rmtree(out, ignore_errors=True)
        io.write_model(io.merge(parts), self.scene / "sparse" / "0")

    def _tile(self):
        """Spatial tiles to train in turn, when there are more photos than one tile holds."""
        from trainer.survey import tiles as T
        model = io.read_model(self.scene / "sparse" / "0")
        if len(model.names) <= T.TILE_PHOTOS:
            return [], {}
        tiles, info = T.plan(self.scene, self.work / "tiles")
        self.log(f"{len(tiles)} tiles of at most {T.TILE_PHOTOS} photos, each trained with the "
                 f"photos looking within {info['margin']:.0f} m of it: "
                 + ", ".join(f"{t.core}+{t.photos - t.core}" for t in tiles))
        return tiles, info

    def _describe(self) -> dict:
        from trainer.data.colmap import _parse_cameras_bin
        model = io.read_model(self.scene / "sparse" / "0")
        cams = _parse_cameras_bin(self.scene / "sparse" / "0" / "cameras.bin")
        fx = float(np.median([c["fx"] for c in cams.values()])) if cams else 1000.0
        z = model.points[:, 2] if len(model.points) else model.centres[:, 2] - 10.0
        lo, hi = (float(v) for v in np.percentile(z, [1.0, 99.0]))
        height = max(0.5, float(np.median(model.centres[:, 2]) - np.median(z)))
        pad = max(2.0, 0.1 * (hi - lo))
        return {"scene": str(self.scene), "registered": len(model.names),
                "used": len(self.photos.kept), "photos": self.photo_count,
                "points": len(model.points), "sites": self.sites, "pairs": self.pair_count,
                "zrange": (lo - pad, hi + pad), "gsd": height / fx, "height": height,
                "frame": self.frame.to_json(), "timings": self.timings,
                "aligner": self.aligner}


class EngineProcess:
    """:class:`SurveyEngine` run as ``python -m trainer.survey.engine`` in its own process.

    Exposes what the studio reads (stage, timings, counts, placed cameras, result, error) as
    the child reports it: one JSON line per change on its stdout, the cameras in an ``.npz``."""

    def __init__(self, roots: list[Path], out: Path, colmap_exe: str | Path,
                 options: SurveyOptions, log: Log) -> None:
        self.roots = [Path(r) for r in roots]
        self.out, self.opts, self._log = Path(out), options, log
        self.work = self.out / "_survey"
        self.exe = str(colmap_exe)
        self.frame: SiteFrame | None = None
        self.stage = ""
        self.timings: dict[str, float] = {}
        self.photo_count = self.unusable = self.used = self.pair_count = 0
        self.aligner = options.aligner
        self.count = (0, 0)
        self.eyes = np.zeros((0, 3))
        self.dirs = np.zeros((0, 3))
        self.site_of = np.zeros(0, dtype=int)
        self.looks = np.zeros((0, 2))
        self.result: dict = {}
        self.error: Exception | None = None
        self.done = threading.Event()
        self.proc: subprocess.Popen | None = None
        self._cams = 0

    def placed_looks(self) -> np.ndarray:
        return self.looks

    @classmethod
    def saved(cls, out: Path, log: Log) -> "EngineProcess | None":
        """A finished survey read back from its folder, to train it again; None if ``out`` holds none."""
        out = Path(out)
        try:
            result = json.loads((out / "survey.json").read_text(encoding="utf-8"))
            with np.load(out / "_survey" / "cameras.npz") as z:
                looks, dirs, site_of, eyes = z["looks"], z["dirs"], z["site_of"], z["eyes"]
        except (OSError, ValueError, KeyError):
            return None
        e = cls(folders_of(result), out, "", SurveyOptions(), log)
        e.result, e.frame = result, SiteFrame.from_json(result["frame"])
        e.timings = {k: v for k, v in result.get("timings", {}).items() if k in STAGES}
        e.photo_count, e.used, e.pair_count = result["photos"], result["used"], result["pairs"]
        e.looks, e.dirs, e.site_of, e.eyes = looks, dirs, site_of, eyes
        e.aligner = result.get("aligner") or (
            "colmap" if e.timings.get("mapping", 0.0) > 2.0 else "keystone")
        e.done.set()
        return e

    def start(self) -> None:
        self.work.mkdir(parents=True, exist_ok=True)
        opts = json.dumps(self.opts.__dict__)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "trainer.survey.engine",
             json.dumps([str(r) for r in self.roots]), str(self.out),
             self.exe, opts], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace", creationflags=flags)
        threading.Thread(target=self._pump, daemon=True, name="survey-engine-pipe").start()

    def stop(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            return
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.proc.pid)],
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
        else:
            self.proc.terminate()

    def _pump(self) -> None:
        try:
            for line in self.proc.stdout:
                if not line.startswith("{"):
                    if line.strip():
                        self._log(line.rstrip())
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if "log" in msg:
                    self._log(msg["log"])
                if "state" in msg:
                    try:
                        self._apply(msg["state"])
                    except (OSError, KeyError, ValueError) as error:
                        self._log(f"[survey] could not read the alignment's progress: {error}")
            code = self.proc.wait()
            if code != 0 and self.error is None and not self.result:
                self.error = RuntimeError(f"the alignment process stopped (exit {code})")
        except Exception as error:                     # noqa: BLE001
            self.error = error
        finally:
            self.stage = ""
            self.done.set()

    def _apply(self, st: dict) -> None:
        for key in ("stage", "timings", "photo_count", "unusable", "used", "pair_count", "result",
                    "aligner", "count"):
            setattr(self, key, st[key])
        if st["frame"] and self.frame is None:
            self.frame = SiteFrame.from_json(st["frame"])
        if st["error"]:
            self.error = RuntimeError(st["error"])
        if st["cameras"] != self._cams and (self.work / "cameras.npz").exists():
            with np.load(self.work / "cameras.npz") as z:
                looks, dirs, site_of, eyes = z["looks"], z["dirs"], z["site_of"], z["eyes"]
            self.looks, self.dirs, self.site_of = looks, dirs, site_of
            self.eyes = eyes
            self._cams = st["cameras"]


def folders_of(result: dict) -> list[str]:
    """The photo folders a survey's ``result`` was aligned from."""
    return list(result.get("folders") or ([result["folder"]] if result.get("folder") else []))


def replace_file(new: Path, old: Path, patience: float = 3.0) -> bool:
    """Put ``new`` in place of ``old``; Windows refuses while another program reads ``old``."""
    until = time.monotonic() + patience
    while True:
        try:
            new.replace(old)
            return True
        except PermissionError:
            if time.monotonic() > until:
                return False
            time.sleep(0.02)


def _serve(roots: str, out: str, exe: str, options: str) -> None:
    lock = threading.Lock()

    def emit(obj: dict) -> None:
        with lock:
            sys.stdout.write(json.dumps(obj, default=float) + "\n")
            sys.stdout.flush()

    engine = SurveyEngine([Path(r) for r in json.loads(roots)], Path(out), exe, SurveyOptions(**{
        k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(options).items()}),
        lambda m: emit({"log": m}))
    sent = {"cameras": 0}

    def changed() -> None:
        if len(engine.placed_names) != sent["cameras"]:
            np.savez(engine.work / "cameras.tmp.npz", eyes=engine.eyes, dirs=engine.dirs,
                     site_of=engine.site_of, looks=engine.placed_looks())
            if replace_file(engine.work / "cameras.tmp.npz", engine.work / "cameras.npz"):
                sent["cameras"] = len(engine.placed_names)
        emit({"state": {
            "stage": engine.stage, "timings": engine.timings, "photo_count": engine.photo_count,
            "unusable": engine.unusable, "used": engine.used, "pair_count": engine.pair_count,
            "aligner": engine.aligner, "count": engine.count,
            "result": engine.result, "frame": engine.frame.to_json() if engine.frame else None,
            "error": str(engine.error) if engine.error else "", "cameras": sent["cameras"]}})

    engine.on_change = changed
    engine.run()


if __name__ == "__main__":
    _serve(*sys.argv[1:5])
