"""The reconstruction region: the upright box everything is made inside of.

Unless the user changes it, it is the smallest turned rectangle around the cameras, widened
on its four sides until it holds most of the aligned points. That suits a high flight and a close-up
alike, unlike a fixed distance. It lies in the alignment's own metres, like the cameras and the models."""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from aertak import config
from aertak.config import read_json, write_json

BUFFER_M = 30.0              # without points to go by
LEAST_BUFFER = 0.2           # of how far the cameras are from what they see
FEW_POINTS = 100
FILE = "region.json"
NEAR_M = 0.3
LEAST_SEEN = 0.01


@dataclass(frozen=True)
class Region:
    center: np.ndarray
    half: np.ndarray
    yaw_deg: float = 0.0
    # The heights between which there is something to see, for masking photos.
    ground: tuple[float, float] | None = field(default=None, compare=False)

    @classmethod
    def from_json(cls, data: dict) -> Region:
        center, half = (np.asarray(data[k], np.float64).reshape(3) for k in ("center", "half"))
        yaw = float(data.get("yaw_deg", 0.0))
        if not (np.isfinite(center).all() and np.isfinite(half).all() and (half > 0).all() and math.isfinite(yaw)):
            raise ValueError("not a region")
        ground = data.get("ground")
        return cls(center, half, yaw, (float(ground[0]), float(ground[1])) if ground else None)

    def to_json(self) -> dict:
        out = {"center": [round(float(v), 3) for v in self.center],
               "half": [round(float(v), 3) for v in self.half], "yaw_deg": round(float(self.yaw_deg), 3)}
        return {**out, "ground": list(self.ground)} if self.ground else out

    def moved(self, offset) -> Region:
        offset = np.asarray(offset, np.float64)
        ground = self.ground and (self.ground[0] + offset[2], self.ground[1] + offset[2])
        return Region(self.center + offset, self.half, self.yaw_deg, ground)

    def grown(self, by: float) -> Region:
        return Region(self.center, self.half + by, self.yaw_deg, self.ground)

    @property
    def _turn(self) -> np.ndarray:
        t = math.radians(self.yaw_deg)
        return np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])

    def covers(self, xy: np.ndarray) -> np.ndarray:
        """Which plan positions are in it, whatever their height."""
        local = (np.asarray(xy, np.float64)[:, :2] - self.center[:2]) @ self._turn.T
        return (np.abs(local) <= self.half[:2]).all(axis=1)

    def contains(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, np.float64)
        return self.covers(points) & (np.abs(points[:, 2] - self.center[2]) <= self.half[2])

    def corners(self) -> np.ndarray:
        """The four plan corners, in order round it."""
        local = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * self.half[:2]
        return local @ self._turn + self.center[:2]

    def bounds(self) -> tuple[float, float, float, float]:
        """x0, x1, y0, y1."""
        (x0, y0), (x1, y1) = self.corners().min(axis=0), self.corners().max(axis=0)
        return float(x0), float(x1), float(y0), float(y1)

    def meets(self, lo, hi) -> bool:
        """Whether it shares ground with the plan rectangle from ``lo`` to ``hi``."""
        poly = _cut(self.corners(), [((1, 0), -lo[0]), ((-1, 0), hi[0]), ((0, 1), -lo[1]), ((0, -1), hi[1])])
        if len(poly) < 3:
            return False
        x, y = (poly - poly[0]).T
        return 0.5 * abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) > 1e-3

    def pixels(self, camera) -> np.ndarray | None:
        """Which pixels of a photo can show it (None when all can)."""
        import cv2
        width, height = (int(v) for v in camera.image_size)
        view, proj = (np.asarray(m, np.float64) for m in (camera.view_matrix, camera.proj_matrix))
        low, high = self.center[2] - self.half[2], self.center[2] + self.half[2]
        if self.ground:
            low, high = max(low, self.ground[0]), min(high, self.ground[1])
            if high <= low:
                low, high = self.center[2] - self.half[2], self.center[2] + self.half[2]
        plan = self.corners()
        world = np.concatenate([np.c_[plan, np.full(4, z), np.ones(4)] for z in (low, high)])
        seen = (world @ view.T)[:, :3]
        edges = [(k, (k + 1) % 4) for k in range(4)]
        edges += [(a + 4, b + 4) for a, b in edges] + [(k, k + 4) for k in range(4)]
        front = seen[:, 2] > NEAR_M
        points = [seen[front]]
        for a, b in edges:
            if front[a] != front[b]:
                t = (NEAR_M - seen[a, 2]) / (seen[b, 2] - seen[a, 2])
                points.append((seen[a] + t * (seen[b] - seen[a]))[None])
        points = np.concatenate(points)
        mask = np.zeros((height, width), np.uint8)
        if len(points) >= 3:
            uv = (points[:, :2] / points[:, 2:] * [proj[0, 0], proj[1, 1]] + proj[:2, 2] + 1.0) * 0.5
            hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(np.float64)
            e = 1e-3
            hull = _cut(hull, [((1, 0), e), ((-1, 0), 1 + e), ((0, 1), e), ((0, -1), 1 + e)])
            if len(hull) >= 3:
                cv2.fillConvexPoly(mask, np.rint(hull * [width, height]).astype(np.int32), 1)
        return None if mask.all() else mask.astype(bool)


def _cut(poly: np.ndarray, planes) -> np.ndarray:
    """A convex polygon cut to where every ``normal . p + offset >= 0``."""
    points = [np.asarray(p, np.float64) for p in poly]
    for normal, offset in planes:
        if not math.isfinite(offset) or abs(offset) > 1e30:
            continue
        normal, out = np.asarray(normal, np.float64), []
        for a, b in zip(points, points[1:] + points[:1]):
            da, db = float(a @ normal) + offset, float(b @ normal) + offset
            if da >= 0:
                out.append(a)
            if (da >= 0) != (db >= 0):
                out.append(a + (b - a) * (da / (da - db)))
        points = out
        if not points:
            break
    return np.array(points).reshape(-1, 2)


def around(eyes: np.ndarray, zrange=None, points=None, share: float = 90.0) -> Region:
    """The smallest turned rectangle around the cameras, its sides moved out until it holds ``share``
    percent of the aligned points."""
    import cv2
    eyes = np.asarray(eyes, np.float64).reshape(-1, 3)
    if not len(eyes):
        raise ValueError("no cameras")
    middle = eyes[:, :2].mean(axis=0)
    box = cv2.boxPoints(cv2.minAreaRect((eyes[:, :2] - middle).astype(np.float32))).astype(np.float64)
    a, b = box[1] - box[0], box[2] - box[1]
    long = a if np.linalg.norm(a) >= np.linalg.norm(b) else b
    yaw = math.degrees(math.atan2(long[1], long[0])) if np.linalg.norm(long) > 1e-6 else 0.0
    yaw = (yaw + 45.0) % 90.0 - 45.0
    turn = Region(np.zeros(3), np.ones(3), yaw)._turn
    local = (eyes[:, :2] - middle) @ turn.T
    lo, hi = local.min(axis=0), local.max(axis=0)
    least = BUFFER_M
    if points is not None and len(points) >= FEW_POINTS:
        points = np.asarray(points, np.float64)
        least = LEAST_BUFFER * _distance(eyes, points)
        lo, hi = lo - least, hi + least
        plan = (points[:, :2] - middle) @ turn.T
        inner, outer = lo, hi
        keep, drop = 0.0, 50.0
        for _ in range(12):
            left_out = 0.5 * (keep + drop)
            lo = np.minimum(inner, np.percentile(plan, left_out, axis=0))
            hi = np.maximum(outer, np.percentile(plan, 100.0 - left_out, axis=0))
            enough = ((plan >= lo) & (plan <= hi)).all(axis=1).mean() * 100.0 >= share
            keep, drop = (left_out, drop) if enough else (keep, left_out)
        if share >= 100.0:
            keep = 0.0
        lo = np.minimum(inner, np.percentile(plan, keep, axis=0))
        hi = np.maximum(outer, np.percentile(plan, 100.0 - keep, axis=0))
    else:
        lo, hi = lo - least, hi + least
    xy = (lo + hi) * 0.5 @ turn + middle
    low = min(float(zrange[0]) if zrange else float(eyes[:, 2].min()), float(eyes[:, 2].min())) - least
    high = max(float(eyes[:, 2].max()), float(zrange[1]) if zrange else -math.inf) + least
    ground = None
    if zrange:
        spare = max(least, 0.5 * (float(zrange[1]) - float(zrange[0])))
        ground = (float(zrange[0]) - spare, float(zrange[1]) + spare)
    return Region(np.array([*xy, 0.5 * (low + high)]),
                  np.array([*((hi - lo) * 0.5), 0.5 * (high - low)]), yaw, ground)


def _distance(eyes: np.ndarray, points: np.ndarray) -> float:
    """How far a camera typically is from the nearest thing it sees."""
    from scipy.spatial import cKDTree
    some = points[::max(1, len(points) // 50_000)]
    return float(np.median(cKDTree(some).query(eyes, k=5)[0][:, -1]))


def default(place: Path) -> Region | None:
    """The region a new alignment whose results are in ``place`` would get now."""
    try:
        share = float(config.settings()["region_points"])
        return _default(Path(place), share, (Path(place) / "survey.json").stat().st_mtime_ns)
    except (OSError, ValueError, KeyError):
        return None


@lru_cache(maxsize=64)
def _default(place: Path, share: float, _changed: int) -> Region:
    from trainer.survey.colmap_io import read_points
    with np.load(place / "_survey" / "cameras.npz") as z:
        eyes = z["eyes"]
    report = json.loads((place / "survey.json").read_text(encoding="utf-8"))
    points = None
    if report.get("scene"):
        try:
            points = read_points(Path(report["scene"]) / "sparse" / "0" / "points3D.bin")[0]
        except (OSError, struct.error):
            pass
    return around(eyes, report.get("zrange"), points, share)


def of(place: Path, folder: Path) -> Region | None:
    """The region of an alignment, kept in ``folder``: the default of when it was first needed,
    unless the user changed it since."""
    saved = read_json(Path(folder) / FILE)
    if saved:
        try:
            return Region.from_json(saved)
        except (KeyError, TypeError, ValueError):
            pass
    found = default(place)
    if found is not None:
        try:
            save(folder, found)
        except OSError as error:
            print(f"[region] {error}", flush=True)
    return found


def save(folder: Path, region: Region) -> None:
    write_json(Path(folder) / FILE, region.to_json())


def forget(folder: Path) -> None:
    (Path(folder) / FILE).unlink(missing_ok=True)


def of_item(project, alignment: dict) -> Region | None:
    return of(project.alignment_folder(alignment), project.item_folder(alignment["chunk"], alignment["id"]))


class TrainingRegion:
    """What the trainer needs to keep to a region: which points to start from, and which pixels of
    each photo to learn from."""

    def __init__(self, region: Region) -> None:
        self.region = region

    def contains(self, points) -> np.ndarray:
        return self.region.contains(points)

    def pixels(self, camera) -> np.ndarray | None:
        return self.region.pixels(camera)

    def photos(self, images: list) -> list:
        """The photos that see the region."""
        def sees(entry) -> bool:
            mask = self.region.pixels(entry.camera)
            return mask is None or float(mask.mean()) >= LEAST_SEEN
        from trainer.data.parallel import map_ordered
        return [e for e, ok in zip(images, map_ordered(sees, images)) if ok]
