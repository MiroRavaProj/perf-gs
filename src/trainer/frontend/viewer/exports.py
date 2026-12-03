# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Products rendered from the model: orthophoto and elevation model (with world files), a
video of the saved-view tour, and a per-photo quality check.

All of it renders through :meth:`Viewer.render_image` (offscreen, on the viewer's pipeline),
so it runs on a worker thread while the window stays responsive between frames.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trainer.data.dataset import Camera, build_projection_matrix
from trainer.frontend.viewer.measure import plane_basis
from trainer.frontend.viewer.tools import FlyTo, view_matrix

Progress = Callable[[str, float], None]
TILE_PX = 1024
NODATA = -9999.0


def _noop(_label: str, _fraction: float) -> None:
    return None


# ---- plan frame ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class PlanFrame:
    """Plan axes of the export: east/north when georeferenced, else the horizontal basis."""

    right: np.ndarray     # image +x
    north: np.ndarray     # image -y
    up: np.ndarray

    @classmethod
    def of(cls, up, georeferenced: bool) -> PlanFrame:
        up = np.asarray(up, dtype=np.float64)
        up = up / np.linalg.norm(up)
        if georeferenced:
            return cls(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        a, b = plane_basis(up)
        return cls(a, b, up)

    def plan(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(pts, dtype=np.float64)
        return pts @ self.right, pts @ self.north, pts @ self.up


def plan_extent(points: np.ndarray, frame: PlanFrame, clip=None) -> tuple[float, float, float, float,
                                                                         float, float]:
    """(x0, x1, y0, y1, zmin, zmax) of the model (or of the clip box when it is on)."""
    if clip is not None and clip.enabled:
        axes = clip.axes(frame.up)
        c, h = np.asarray(clip.center), np.asarray(clip.half)
        corners = np.array([c + axes[0] * sx * h[0] + axes[1] * sy * h[1] + axes[2] * sz * h[2]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        x, y, z = frame.plan(corners)
        if points is not None and len(points):
            inside = clip.mask(points, frame.up)
            if inside.any():
                _, _, zz = frame.plan(points[inside])
                z = np.r_[np.percentile(zz, 0.5), np.percentile(zz, 99.5)]
        return float(x.min()), float(x.max()), float(y.min()), float(y.max()), float(z.min()), float(z.max())
    x, y, z = frame.plan(points)
    lo = [np.percentile(v, 0.5) for v in (x, y, z)]
    hi = [np.percentile(v, 99.5) for v in (x, y, z)]
    return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), float(lo[2]), float(hi[2])


def world_file(path: Path, x0: float, y1: float, gsd: float) -> Path:
    """An ESRI world file beside ``path`` (.tfw for .tif, .pgw for .png, ...): pixel size and
    the centre of the upper-left pixel in world coordinates."""
    ext = path.suffix.lower()
    wf_ext = {".tif": ".tfw", ".tiff": ".tfw", ".png": ".pgw", ".jpg": ".jgw", ".jpeg": ".jgw"}.get(ext, ".wld")
    wf = path.with_suffix(wf_ext)
    wf.write_text("\n".join(f"{v:.10f}" for v in (gsd, 0.0, 0.0, -gsd, x0 + gsd * 0.5, y1 - gsd * 0.5))
                  + "\n", encoding="ascii")
    return wf


def topdown_camera(frame: PlanFrame, cx: float, cy: float, ztop: float, zbottom: float,
                   width_m: float, height_m: float, px_w: int, px_h: int) -> Camera:
    """A near-orthographic camera looking straight down on the plan rectangle centred at
    (cx, cy): far enough above that heights barely change the scale (< 0.5 %)."""
    relief = max(ztop - zbottom, 1e-3)
    dist = max(relief * 200.0, max(width_m, height_m) * 20.0)
    centre = frame.right * cx + frame.north * cy + frame.up * ztop
    eye = centre + frame.up * dist
    fovy = 2.0 * math.atan(height_m * 0.5 / dist)
    view = view_matrix(eye, -frame.up, -frame.north).astype(np.float32)
    proj = build_projection_matrix(fovy, width_m / height_m, dist * 0.5, dist + relief * 2.0 + 1.0)
    return Camera(view_matrix=view, proj_matrix=proj.astype(np.float32), image_size=(int(px_w), int(px_h)))


def render_orthophoto(render: Callable[[Camera, int, int], np.ndarray | None], frame: PlanFrame,
                      extent, gsd: float, *, progress: Progress = _noop,
                      cancelled: Callable[[], bool] = lambda: False) -> np.ndarray:
    """RGBA uint8 orthophoto of ``extent`` at ``gsd`` scene units per pixel, tile by tile."""
    x0, x1, y0, y1, zmin, zmax = extent
    W = max(1, int(math.ceil((x1 - x0) / gsd)))
    H = max(1, int(math.ceil((y1 - y0) / gsd)))
    out = np.zeros((H, W, 4), dtype=np.uint8)
    tiles = [(tx, ty) for ty in range(0, H, TILE_PX) for tx in range(0, W, TILE_PX)]
    for k, (tx, ty) in enumerate(tiles):
        if cancelled():
            break
        tw, th = min(TILE_PX, W - tx), min(TILE_PX, H - ty)
        cx = x0 + (tx + tw * 0.5) * gsd
        cy = y1 - (ty + th * 0.5) * gsd
        cam = topdown_camera(frame, cx, cy, zmax, zmin, tw * gsd, th * gsd, tw, th)
        img = render(cam, tw, th)
        if img is not None:
            rgba = np.clip(img, 0.0, 1.0)
            if rgba.shape[2] == 4:
                a = rgba[..., 3:4]
                rgb = np.where(a > 1e-4, rgba[..., :3] / np.maximum(a, 1e-4), 0.0)
                rgba = np.concatenate([np.clip(rgb, 0, 1), a], axis=2)
            else:
                rgba = np.concatenate([rgba, np.ones_like(rgba[..., :1])], axis=2)
            out[ty:ty + th, tx:tx + tw] = (rgba * 255.0 + 0.5).astype(np.uint8)
        progress(f"orthophoto tile {k + 1}/{len(tiles)}", (k + 1) / len(tiles))
    return out


def elevation_model(points: np.ndarray, frame: PlanFrame, extent, cell: float,
                    clip=None) -> np.ndarray:
    """Float32 surface heights (top of the splat centres per cell, 90th percentile), NODATA
    where empty. Rows run north to south like the orthophoto."""
    x0, x1, y0, y1, _, _ = extent
    pts = np.asarray(points, dtype=np.float64)
    if clip is not None and clip.enabled:
        pts = pts[clip.mask(pts, frame.up)]
    x, y, z = frame.plan(pts)
    W = max(1, int(math.ceil((x1 - x0) / cell)))
    H = max(1, int(math.ceil((y1 - y0) / cell)))
    col = np.floor((x - x0) / cell).astype(np.int64)
    row = np.floor((y1 - y) / cell).astype(np.int64)
    ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    col, row, z = col[ok], row[ok], z[ok]
    dem = np.full((H, W), NODATA, dtype=np.float32)
    if len(z) == 0:
        return dem
    key = row * W + col
    order = np.lexsort((z, key))
    key_s, z_s = key[order], z[order]
    starts = np.r_[0, np.flatnonzero(np.diff(key_s)) + 1]
    ends = np.r_[starts[1:], len(key_s)]
    top = z_s[np.minimum(starts + ((ends - starts - 1) * 0.9).astype(np.int64), ends - 1)]
    dem.reshape(-1)[key_s[starts]] = top.astype(np.float32)
    return dem


def save_ortho_and_dem(path: Path, ortho: np.ndarray | None, dem: np.ndarray | None,
                       extent, gsd: float, dem_cell: float, origin=(0.0, 0.0, 0.0),
                       georeferenced: bool = False) -> list[Path]:
    """Write ``<name>.tif`` (orthophoto) and ``<name>_dem.tif`` with world files.

    World coordinates are plan coordinates + the georeference origin (E/N metres in the
    survey CRS when georeferenced)."""
    from PIL import Image
    x0, _, _, y1, _, _ = extent
    ox, oy, oz = (float(v) for v in origin) if georeferenced else (0.0, 0.0, 0.0)
    path = Path(path)
    if path.suffix.lower() not in (".tif", ".tiff", ".png"):
        path = path.with_suffix(".tif")
    written = []
    if ortho is not None:
        Image.fromarray(ortho, "RGBA").save(path)
        written += [path, world_file(path, x0 + ox, y1 + oy, gsd)]
    if dem is not None:
        dem_path = path.with_name(path.stem + "_dem.tif")
        heights = np.where(dem == NODATA, NODATA, dem + oz).astype(np.float32)
        Image.fromarray(heights, "F").save(dem_path)
        written += [dem_path, world_file(dem_path, x0 + ox, y1 + oy, dem_cell)]
    return written


# ---- tour video -----------------------------------------------------------------------------

def tour_poses(views, fps: float, fly_s: float, hold_s: float):
    """Camera poses (eye, forward, up, fovy) of a fly-through of ``views``: hold, fly, ..."""
    poses = []
    hold = max(0, int(round(hold_s * fps)))
    for i, v in enumerate(views):
        poses += [(np.asarray(v.eye), np.asarray(v.forward), np.asarray(v.up), v.fovy)] * hold
        if i + 1 < len(views):
            nxt = views[i + 1]
            fly = FlyTo((v.eye, v.forward, v.up, v.pivot_dist),
                        (nxt.eye, nxt.forward, nxt.up, nxt.pivot_dist), fly_s)
            frames = max(1, int(round(fly_s * fps)))
            for f in range(frames):
                eye, fwd, up, _ = fly.step(fly_s / frames)
                t = (f + 1) / frames
                poses.append((eye, fwd, up, v.fovy + (nxt.fovy - v.fovy) * t))
    return poses


def pose_camera(eye, forward, up, fovy_deg: float, width: int, height: int,
                near: float, far: float) -> Camera:
    view = view_matrix(eye, forward, up).astype(np.float32)
    proj = build_projection_matrix(math.radians(fovy_deg), width / height, near, far)
    return Camera(view_matrix=view, proj_matrix=proj.astype(np.float32),
                  image_size=(int(width), int(height)))


def write_video(path: Path, frames, size: tuple[int, int], fps: float) -> Path:
    """Encode RGB float frames (an iterable) to MP4 (H.264 if available, else MPEG-4)."""
    import cv2
    path = Path(path)
    if path.suffix.lower() not in (".mp4", ".avi", ".mov"):
        path = path.with_suffix(".mp4")
    writer = None
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), float(fps), size)
        if writer.isOpened():
            break
        writer.release()
        writer = None
    if writer is None:
        raise RuntimeError("no MP4 encoder available")
    try:
        for frame in frames:
            if frame is None:
                continue
            rgb = (np.clip(frame[..., :3], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            writer.write(np.ascontiguousarray(rgb[..., ::-1]))
    finally:
        writer.release()
    return path


# ---- per-photo quality --------------------------------------------------------------------------

def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else -10.0 * math.log10(mse)


def photo_quality(render, cameras, load_photo, *, max_size: int = 480,
                  progress: Progress = _noop, cancelled: Callable[[], bool] = lambda: False
                  ) -> dict[str, float]:
    """PSNR (dB) of the model rendered from each photo's camera against the photo, at a small
    size: low values flag views the model reproduces badly (missing detail, floaters,
    unreconstructed areas). ``cameras`` are (name, Camera); ``load_photo(name, w, h)`` returns
    float RGB in 0..1 or None."""
    out: dict[str, float] = {}
    total = max(1, len(cameras))
    for k, (name, cam) in enumerate(cameras):
        if cancelled():
            break
        w0, h0 = cam.image_size
        s = min(1.0, max_size / max(w0, h0))
        w, h = max(8, int(round(w0 * s))), max(8, int(round(h0 * s)))
        photo = load_photo(name, w, h)
        if photo is not None:
            small = Camera(view_matrix=cam.view_matrix, proj_matrix=cam.proj_matrix, image_size=(w, h))
            img = render(small, w, h)
            if img is not None:
                out[name] = psnr(img[..., :3], photo)
        progress(f"quality check {k + 1}/{total}", (k + 1) / total)
    return out


def quality_color(db: float, lo: float, hi: float) -> tuple[float, float, float]:
    """Red (worst) -> yellow -> green (best) for a PSNR between ``lo`` and ``hi``."""
    t = 0.5 if hi <= lo else min(1.0, max(0.0, (db - lo) / (hi - lo)))
    if t < 0.5:
        return 1.0, 0.25 + 1.3 * t, 0.2
    return 1.0 - 1.4 * (t - 0.5), 0.9, 0.25
