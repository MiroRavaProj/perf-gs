"""Spatial tiles of an aligned survey, for training large sites in parts.

Cameras are split by where they look on the ground: the set is halved across its longer side
until every tile has at most ``TILE_PHOTOS`` photos, so tiles stay about square and balanced,
and together they cover the whole plane (outer tiles reach to infinity). A tile trains on its
own photos and on every photo looking within a margin of it (the overlap), then keeps only the
splats above its own ground: the kept parts fit together without gaps or doubles."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from trainer.survey import colmap_io as io

TILE_PHOTOS = 250
INF = float("inf")


@dataclass
class Tile:
    lo: tuple[float, float]
    hi: tuple[float, float]
    core: int
    photos: int
    points: int
    scene: str

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "Tile":
        return Tile(tuple(d["lo"]), tuple(d["hi"]), d["core"], d["photos"], d["points"], d["scene"])


def look_points(model: io.Model) -> np.ndarray:
    """Where each camera's optical axis meets the ground (median height of the points)."""
    c = model.centres
    dirs = model.rotations[:, 2, :]
    ground = float(np.median(model.points[:, 2])) if len(model.points) else float(np.median(c[:, 2])) - 50.0
    h = np.maximum(c[:, 2] - ground, 1.0)
    t = np.minimum(h / np.maximum(-dirs[:, 2], 0.25), 4.0 * h)
    return c[:, :2] + dirs[:, :2] * t[:, None]


def split(looks: np.ndarray, cap: int = TILE_PHOTOS) -> list[tuple[np.ndarray, tuple, tuple]]:
    """(photo indices, lower corner, upper corner) of every tile; the rectangles tile the plane."""
    leaves = []

    def go(idx: np.ndarray, lo: tuple, hi: tuple) -> None:
        if len(idx) <= cap:
            leaves.append((idx, lo, hi))
            return
        pts = looks[idx]
        a = int(np.argmax(np.ptp(pts, axis=0)))
        order = idx[np.argsort(pts[:, a], kind="stable")]
        m = len(order) // 2
        cut = 0.5 * float(looks[order[m - 1], a] + looks[order[m], a])
        left_hi, right_lo = list(hi), list(lo)
        left_hi[a] = right_lo[a] = cut
        go(order[:m], lo, tuple(left_hi))
        go(order[m:], tuple(right_lo), hi)

    go(np.arange(len(looks)), (-INF, -INF), (INF, INF))
    return leaves


def inside(xy: np.ndarray, lo, hi, margin: float = 0.0) -> np.ndarray:
    return ((xy[:, 0] >= lo[0] - margin) & (xy[:, 0] < hi[0] + margin)
            & (xy[:, 1] >= lo[1] - margin) & (xy[:, 1] < hi[1] + margin))


def owner(xy: np.ndarray, tiles: list[Tile]) -> np.ndarray:
    """Index of the tile whose ground each point lies above."""
    out = np.full(len(xy), -1, dtype=np.int32)
    for k, t in enumerate(tiles):
        out[(out < 0) & inside(xy, t.lo, t.hi)] = k
    return out


def footprint(model: io.Model) -> float:
    """Median ground width one photo covers."""
    cams = {c[0]: c for c in io.read_cameras(model.cameras_bin)}
    widths = [cams[c][2] / cams[c][4][0] for c in model.camera_ids if c in cams]
    ground = float(np.median(model.points[:, 2])) if len(model.points) else float(np.median(model.centres[:, 2])) - 50.0
    height = max(1.0, float(np.median(model.centres[:, 2])) - ground)
    return height * (float(np.median(widths)) if widths else 1.0)


def spacing(looks: np.ndarray) -> float:
    """Median distance from a look point to its nearest neighbour."""
    if len(looks) < 2:
        return 1.0
    from scipy.spatial import cKDTree
    d, _ = cKDTree(looks).query(looks, k=2)
    return max(0.1, float(np.median(d[:, 1])))


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True,
                       capture_output=True)
    else:
        dst.symlink_to(src, target_is_directory=True)


def plan(scene: Path, out: Path, cap: int = TILE_PHOTOS) -> tuple[list[Tile], dict]:
    """Write one COLMAP scene per tile under ``out`` (sharing ``scene``'s images)."""
    model = io.read_model(scene / "sparse" / "0")
    looks = look_points(model)
    foot = footprint(model)
    margin = max(2.0 * spacing(looks), 0.15 * foot)
    point_margin = margin + 0.5 * foot
    shutil.rmtree(out, ignore_errors=True)
    tiles = []
    for k, (idx, lo, hi) in enumerate(split(looks, cap)):
        keep = inside(looks, lo, hi, margin)
        part = io.subset(model, keep)
        pts = inside(model.points[:, :2], lo, hi, point_margin)
        part.points, part.colours = model.points[pts], model.colours[pts]
        d = out / f"tile_{k + 1}"
        io.write_model(part, d / "sparse" / "0")
        _link((scene / "images").resolve(), d / "images")
        tiles.append(Tile(lo, hi, len(idx), int(keep.sum()), int(pts.sum()), str(d)))
    return tiles, {"margin": margin, "footprint": foot}


def concat(parts: list[dict]) -> dict:
    """One splat dict from several (per-splat arrays joined, the rest from the first)."""
    first = parts[0]
    n = len(first["means"])
    out = {}
    for key, value in first.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == n:
            out[key] = np.concatenate([p[key] for p in parts], axis=0)
        else:
            out[key] = value
    return out


def crop(data: dict, mask: np.ndarray) -> dict:
    n = len(data["means"])
    return {k: (v[mask] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v)
            for k, v in data.items()}
