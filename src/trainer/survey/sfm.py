# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""COLMAP for surveys: one shared database that grows as photos arrive, matching only the
pairs the planner chooses, and a GLOMAP-style global mapping per chunk.

Mapping settings trade the dense point count for speed (measured on 705 photos: 816 s with
COLMAP's defaults, 81 s with these): the global positioner and bundle adjustment run on a few
hundred well-spread tracks per photo. :meth:`Colmap.refine` then rebuilds every point from all
matches and runs one full bundle adjustment (campogalliano, 928 photos: 0.84 -> 0.59 px, GPS
fit 2.25 -> 0.93 m, +0.7 dB in training for ~4 min; the mapper's own full settings take 27 min)."""
from __future__ import annotations

import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

Log = Callable[[str], None]

FEATURE_SIZE = 2000
MAX_FEATURES = 6000
HARD_MAX_FEATURES = 9000


PROGRESS = re.compile(rb"(?:Processed file|Processing block|Undistorting image) \[(\d+)/(\d+)\]")


class ColmapError(RuntimeError):
    pass


class Colmap:
    def __init__(self, exe: str | Path, root: Path, work: Path, log: Log) -> None:
        self.exe, self.root, self.work, self.log = str(exe), Path(root), Path(work), log
        self.work.mkdir(parents=True, exist_ok=True)
        self.database = self.work / "database.db"
        self.proc: subprocess.Popen | None = None
        self.on_progress: Callable[[int, int], None] = lambda done, total: None
        self._before = self._total = 0

    def run(self, args: list[str], what: str) -> float:
        started = time.perf_counter()
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        log = self.work / "colmap.log"
        with log.open("a", encoding="utf-8") as f:
            f.write(f"\n=== {what}: {' '.join(args)}\n")
            f.flush()
            start = f.tell()
            self.proc = subprocess.Popen([self.exe, *args], stdout=f, stderr=subprocess.STDOUT,
                                         creationflags=flags)
            seen = start
            while True:
                try:
                    code = self.proc.wait(0.3)
                    break
                except subprocess.TimeoutExpired:
                    seen = self._progress(log, seen)
        self.proc = None
        if code != 0:
            with log.open("rb") as f:
                f.seek(start)
                tail = f.read().decode("utf-8", "replace").splitlines()
            raise ColmapError(f"{what} failed (exit {code}): " + " | ".join(tail[-4:]))
        return time.perf_counter() - started

    def _progress(self, log: Path, start: int) -> int:
        """Report how far COLMAP's log says it is; where to read the log from next."""
        with log.open("rb") as f:
            f.seek(start)
            text = f.read()
        found = PROGRESS.findall(text)
        if found:
            done, total = int(found[-1][0]), int(found[-1][1])
            self.on_progress(self._before + done, self._total or total)
        cut = text.rfind(b"\n") + 1
        return start + cut

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()

    def _list(self, name: str, lines) -> Path:
        path = self.work / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def extract(self, cameras: dict[str, str]) -> float:
        """Features of every photo in ``cameras`` (photo name -> camera key); COLMAP refuses
        photos of different sizes under one camera, so each key gets a run of its own."""
        before = self._with_features()
        groups: dict[str, list[str]] = {}
        for name, key in cameras.items():
            groups.setdefault(key, []).append(name)
        started = time.perf_counter()
        self._total = len(cameras)
        for names in groups.values():
            self._extract(names)
            self._before += len(names)
        self._before = self._total = 0
        self._trim(before)
        return time.perf_counter() - started

    def _with_features(self) -> set[str]:
        if not self.database.exists():
            return set()
        db = sqlite3.connect(f"file:{self.database.as_posix()}?mode=ro", uri=True)
        try:
            return {row[0] for row in db.execute(
                "select name from images join keypoints using (image_id) where rows > 0")}
        except sqlite3.OperationalError:
            return set()
        finally:
            db.close()

    def missing(self, names: list[str]) -> list[str]:
        """The photos without features."""
        done = self._with_features()
        return [n for n in names if n not in done]

    def _trim(self, keep: set[str]) -> None:
        """Cut photos over ``HARD_MAX_FEATURES`` down to their largest features: COLMAP counts
        whole detail levels, so a busy photo overshoots its limit several times over. Photos in
        ``keep`` may already be matched, and matches refer to features by position."""
        db = sqlite3.connect(self.database)
        try:
            over = db.execute("select image_id, name, rows, cols, data from images "
                              "join keypoints using (image_id) where rows > ?",
                              (HARD_MAX_FEATURES,)).fetchall()
            for image, name, rows, cols, data in over:
                if name in keep or cols not in (4, 6):
                    continue
                points = np.frombuffer(data, np.float32).reshape(rows, cols)
                size = (points[:, 2] if cols == 4 else
                        np.abs(points[:, 2] * points[:, 5] - points[:, 3] * points[:, 4]))
                best = np.sort(np.argsort(-size, kind="stable")[:HARD_MAX_FEATURES])
                (blob,) = db.execute("select data from descriptors where image_id = ?",
                                     (image,)).fetchone()
                described = np.frombuffer(blob, np.uint8).reshape(rows, -1)
                for table, kept in (("keypoints", points[best]), ("descriptors", described[best])):
                    db.execute(f"update {table} set rows = ?, data = ? where image_id = ?",
                               (len(best), kept.tobytes(), image))
            db.commit()
        finally:
            db.close()

    def _extract(self, names: list[str]) -> float:
        lst = self._list("extract.txt", names)
        return self.run(["feature_extractor", "--database_path", str(self.database),
                         "--image_path", str(self.root), "--image_list_path", str(lst),
                         "--ImageReader.camera_model", "OPENCV",
                         "--ImageReader.single_camera", "1",
                         "--FeatureExtraction.max_image_size", str(FEATURE_SIZE),
                         "--SiftExtraction.max_num_features", str(MAX_FEATURES)],
                        f"features for {len(names)} photos")

    def match(self, pairs: list[tuple[str, str]]) -> float:
        lst = self._list("pairs.txt", (f"{a} {b}" for a, b in pairs))
        return self.run(["matches_importer", "--database_path", str(self.database),
                         "--match_list_path", str(lst), "--match_type", "pairs"],
                        f"matching {len(pairs)} pairs")

    def map(self, names: list[str], out: Path, dense: bool = False) -> float:
        out.mkdir(parents=True, exist_ok=True)
        lst = self._list(f"map_{out.parent.name}.txt", names)
        args = ["global_mapper", "--database_path", str(self.database),
                "--image_path", str(self.root), "--output_path", str(out),
                "--GlobalMapper.image_list_path", str(lst),
                "--GlobalMapper.track_required_tracks_per_view", "300",
                "--GlobalMapper.ba_num_iterations", "1"]
        if not dense:
            args += ["--GlobalMapper.skip_retriangulation", "1"]
        return self.run(args, f"mapping {len(names)} photos")

    def refine(self, model: Path) -> float:
        """Every point rebuilt from all matches with the mapped poses, then one full bundle
        adjustment of poses, intrinsics and points; ``model`` is replaced in place."""
        tri, ba = model.with_name(model.name + "_tri"), model.with_name(model.name + "_ba")
        for d in (tri, ba):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        took = self.run(["point_triangulator", "--database_path", str(self.database),
                         "--image_path", str(self.root), "--input_path", str(model),
                         "--output_path", str(tri), "--Mapper.ba_use_gpu", "1"],
                        "rebuilding the points")
        took += self.run(["bundle_adjuster", "--input_path", str(tri), "--output_path", str(ba),
                          "--BundleAdjustmentCeres.use_gpu", "1",
                          "--BundleAdjustmentCeres.max_num_iterations", "50"],
                         "bundle adjustment")
        shutil.rmtree(model)
        shutil.rmtree(tri)
        ba.rename(model)
        return took

    def undistort(self, model: Path, out: Path, max_size: int) -> float:
        return self.run(["image_undistorter", "--image_path", str(self.root),
                         "--input_path", str(model), "--output_path", str(out),
                         "--output_type", "COLMAP", "--max_image_size", str(int(max_size))],
                        "undistorting")
