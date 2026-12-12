# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Sharper photos of an aligned survey, for refining its model.

The survey trains on photos reduced to 1600 pixels. Refining needs more detail than that, so the
original photos are undistorted again at a larger size, with the lens the alignment found; the
cameras stay exactly where the alignment put them."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from trainer.survey import colmap_io as io
from trainer.survey.photos import labelled, list_photos, safe_name
from trainer.survey.sfm import Colmap
from trainer.survey.tiles import _link

SINGLE_FOCAL = (0, 2, 3, 8, 9)
BYTES_PER_PIXEL = 17
RAM_FRACTION = 0.6
SIZE = 3200


def sources(folders: list[str]) -> dict[str, Path]:
    """The original photo of every working name."""
    out = {}
    for root, label in labelled([Path(f) for f in folders]):
        for path in list_photos(root):
            rel = path.relative_to(root)
            out[safe_name((Path(label) / rel if label else rel).as_posix())] = path
    return out


def scaled_cameras(cameras, sizes: dict[int, tuple[int, int]]):
    """``cameras`` (see :func:`colmap_io.read_cameras`) for photos of the given sizes."""
    out = []
    for cid, model, w, h, params in cameras:
        nw, nh = sizes.get(cid, (w, h))
        sx, sy = nw / w, nh / h
        head = ((sx, sx, sy) if model in SINGLE_FOCAL else (sx, sy, sx, sy))
        scaled = tuple(p * k for p, k in zip(params, head)) + tuple(params[len(head):])
        out.append((cid, model, nw, nh, scaled))
    return out


def size_for(wanted: str, photos: int, largest: int, ram_bytes: int | None) -> int:
    """The photo size (longest side) ``wanted`` asks for that fits in memory."""
    size = largest if wanted == "full" else min(SIZE, largest)
    if ram_bytes is not None:
        fits = (RAM_FRACTION * ram_bytes / (max(1, photos) * 0.75 * BYTES_PER_PIXEL)) ** 0.5
        size = min(size, int(fits) // 100 * 100)
    return size


def largest_photo(folders: list[str]) -> int:
    """The longest side of the largest photo, from one photo of each folder."""
    from PIL import Image
    found = [0]
    for folder in folders:
        for path in list_photos(Path(folder))[:1]:
            with Image.open(path) as im:
                found.append(max(im.size))
    return max(found)


def with_cameras(model: io.Model, cameras: dict[str, tuple]) -> io.Model:
    """``model`` keeping the photos of ``cameras``, each with its record from there."""
    model = io.subset(model, np.array([n in cameras for n in model.names]))
    ids, out = {}, []
    for name in model.names:
        _, kind, w, h, params = cameras[name]
        key = (kind, w, h, params)
        if key not in ids:
            ids[key] = len(ids) + 1
            out.append((ids[key], *key))
    model.camera_ids = [ids[cameras[n][1:]] for n in model.names]
    model.cameras_bin = io.write_cameras(out)
    return model


class SharpPhotos:
    """The survey in ``out`` with its photos at ``size``, in ``_survey/sharp``."""

    def __init__(self, out: Path, size: int, colmap_exe: str | Path, folders: list[str],
                 on_progress: Callable[[str, float | None], None] = lambda what, part: None) -> None:
        self.work = Path(out) / "_survey"
        self.root = self.work / "sharp"
        self.scene = self.root / "scene"
        self.size, self.folders, self.on_progress = int(size), folders, on_progress
        self.colmap = Colmap(colmap_exe, self.root / "photos", self.root, lambda _: None)

    def _stamp(self) -> dict:
        images = self.work / "scene" / "sparse" / "0" / "images.bin"
        return {"size": self.size, "aligned": images.stat().st_mtime_ns}

    @property
    def ready(self) -> bool:
        try:
            return json.loads((self.root / "done.json").read_text()) == self._stamp()
        except (OSError, ValueError):
            return False

    def prepare(self) -> None:
        if self.ready:
            return
        shutil.rmtree(self.root, ignore_errors=True)
        model = io.read_model(self.work / "scene" / "sparse" / "0")
        self._copy(model.names)
        cameras: dict[str, tuple] = {}
        for d in sorted((self.work / "sparse").iterdir()):
            if (d / "images.bin").is_file():
                cameras |= self._undistort(d, set(model.names) - set(cameras))
        missing = len(model.names) - len(cameras)
        if missing:
            raise RuntimeError(f"{missing:,} photos could not be prepared at {self.size:,} pixels")
        io.write_model(with_cameras(model, cameras), self.scene / "sparse" / "0")
        shutil.rmtree(self.root / "photos", ignore_errors=True)
        (self.root / "done.json").write_text(json.dumps(self._stamp()))

    def _copy(self, names: list[str]) -> None:
        self.on_progress("Preparing sharper photos", None)
        found = sources(self.folders)
        missing = [n for n in names if n not in found]
        if missing:
            raise RuntimeError(f"{len(missing):,} of the original photos are missing "
                               f"(for example {missing[0]})")
        self.root.mkdir(parents=True, exist_ok=True)
        listing = self.root / "photos.txt"
        listing.write_text("".join(f"{found[n]}\t{self.root / 'photos' / n}\n" for n in names),
                           encoding="utf-8")
        done = subprocess.run([sys.executable, "-m", "trainer.survey.shrink", str(self.size),
                               str(listing)], capture_output=True, text=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if done.returncode != 0:
            raise RuntimeError(f"preparing the photos failed: {done.stderr.strip()[-400:]}")

    def _undistort(self, sparse: Path, wanted: set[str]) -> dict[str, tuple]:
        """Undistort one aligned model's photos; the camera record of each wanted one."""
        from PIL import Image
        lens, flat = self.root / "lens", self.root / "undistorted"
        shutil.rmtree(lens, ignore_errors=True)
        shutil.rmtree(flat, ignore_errors=True)
        shutil.copytree(sparse, lens)
        model = io.read_model(sparse)
        sizes = {}
        for name, cid in zip(model.names, model.camera_ids):
            path = self.root / "photos" / name
            if cid not in sizes and path.is_file():
                with Image.open(path) as im:
                    sizes[cid] = im.size
        (lens / "cameras.bin").write_bytes(
            io.write_cameras(scaled_cameras(io.read_cameras(model.cameras_bin), sizes)))
        self.colmap.on_progress = lambda k, n: self.on_progress("Undistorting sharper photos",
                                                                k / max(1, n))
        self.colmap.undistort(lens, flat, self.size)
        model = io.read_model(flat / "sparse")
        records = {c[0]: c for c in io.read_cameras(model.cameras_bin)}
        out = {}
        for name, cid in zip(model.names, model.camera_ids):
            if name in wanted and (flat / "images" / name).is_file():
                target = self.scene / "images" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                (flat / "images" / name).replace(target)
                out[name] = records[cid]
        shutil.rmtree(lens, ignore_errors=True)
        shutil.rmtree(flat, ignore_errors=True)
        return out

    def part(self, key: str, names: set[str], points_from: str) -> str:
        """A scene of only ``names``, with the points of the scene at ``points_from``."""
        model = io.read_model(self.scene / "sparse" / "0")
        model = io.subset(model, np.array([n in names for n in model.names]))
        have = io.read_model(Path(points_from) / "sparse" / "0")
        model.points, model.colours = have.points, have.colours
        target = self.root / "parts" / key
        io.write_model(model, target / "sparse" / "0")
        _link(self.scene / "images", target / "images")
        return str(target)
