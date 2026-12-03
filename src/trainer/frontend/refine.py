# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Detail refinement: a second, short training pass that starts from the finished model and
trains on sharper photos.

Why a model can look great from afar and soft up close: it was trained on photos downsampled
(typically 1/4) to fit the run in time and memory, so nothing finer than one *training* pixel
was ever asked of it. Refinement keeps everything the model already knows and continues
training on 2x (or full) resolution photos:

* the trained splats are the starting point (no SfM init, no stereo seeding),
* no warm-ups: full SH degree and the final extinction hardness from the first step,
* a low, decaying position learning rate (the geometry is already right),
* densification early in the pass, so splats split where the sharper photos show missing
  detail; no opacity resets (they would wipe the converged model),
* optionally only the cameras that see the clip box: a *region* refinement. Fewer photos
  means full resolution fits in memory and a minute of training is spent where you look.

Pure logic here (GPU-free, testable); the hub runs the pass (:meth:`TrainingHub._hub_refine`).
"""
from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

RESOLUTIONS = ("2x", "full")
REGIONS = ("all", "box")
#: Peak host bytes per training pixel (float32 targets + packed copies), as the presets assume.
BYTES_PER_PIXEL = 17
RAM_FRACTION = 0.6


@dataclass
class RefineOptions:
    resolution: str = "2x"          # "2x" the training resolution, or "full" (original photos)
    steps: int = 4000
    region: str = "all"             # "all" cameras, or only those that see the clip "box"
    growth: float = 1.6             # splat budget: current count x growth
    densify: bool = True
    lr_scale: float = 0.15          # position LR start, relative to a fresh run's
    chunks: str = "auto"            # "auto": tile the scene when it would not fit; "off"

    def label(self) -> str:
        where = "clip box" if self.region == "box" else "whole scene"
        return f"{self.resolution} resolution, {self.steps:,} steps, {where}"


@dataclass(frozen=True)
class RefinePlan:
    downsample: int                 # the photos' downsample factor for the pass
    cameras: tuple[int, ...] | None  # training camera indices (None: all training cameras)
    overrides: dict
    note: str = ""                  # why the resolution was lowered, if it was


def target_downsample(current: int, resolution: str) -> int:
    """The downsample factor ``resolution`` asks for, from the run's ``current`` one."""
    current = max(1, int(current))
    if resolution == "full":
        return 1
    return max(1, current // 2)


def fit_downsample(wanted: int, current: int, images: int, width: int, height: int,
                   ram_bytes: int | None) -> tuple[int, str]:
    """The sharpest factor between ``wanted`` and ``current`` whose photos fit in RAM.

    ``width``/``height`` are the training image size at the ``current`` factor."""
    ds = max(1, int(wanted))
    while ds < current:
        factor = current / ds
        need = images * width * height * factor * factor * BYTES_PER_PIXEL
        if ram_bytes is None or need <= RAM_FRACTION * ram_bytes:
            break
        ds *= 2
    ds = min(ds, current)
    note = ""
    if ds != wanted:
        note = (f"1/{wanted} resolution photos would not fit in RAM; refining at 1/{ds} "
                "(limit the region to the clip box to go sharper)")
    return ds, note


def cameras_seeing_box(cameras: Sequence, indices: Sequence[int], corners: np.ndarray,
                       *, min_inside: int = 1) -> list[int]:
    """The camera indices whose image shows at least ``min_inside`` of the box's points.

    ``cameras[i]`` has ``view_matrix`` / ``proj_matrix`` (row-major, world -> clip)."""
    pts = np.c_[np.asarray(corners, dtype=np.float64).reshape(-1, 3), np.ones(len(corners))]
    keep = []
    for i in indices:
        cam = cameras[i]
        view = np.asarray(cam.view_matrix, dtype=np.float64)
        proj = np.asarray(cam.proj_matrix, dtype=np.float64)
        v = pts @ view.T
        clip = v @ proj.T
        w = clip[:, 3]
        front = (v[:, 2] > 1e-6) & (np.abs(w) > 1e-9)
        ndc = clip[:, :2] / np.where(np.abs(w) > 1e-9, w, 1.0)[:, None]
        inside = front & np.all(np.abs(ndc) <= 1.0, axis=1)
        if int(inside.sum()) >= min_inside:
            keep.append(int(i))
    return keep


def box_samples(center, axes, half, n: int = 3) -> np.ndarray:
    """A grid of points through the box (corners, faces, inside), for visibility tests:
    a box larger than a photo's footprint has no corner in it yet is plainly seen."""
    t = np.linspace(-1.0, 1.0, n)
    g = np.stack(np.meshgrid(t, t, t, indexing="ij"), axis=-1).reshape(-1, 3)
    return (np.asarray(center, dtype=np.float64)
            + (g * np.asarray(half, dtype=np.float64)) @ np.asarray(axes, dtype=np.float64))


def refine_overrides(opts: RefineOptions, *, current_splats: int, downsample: int,
                     max_capacity: int | None = None) -> dict:
    """The run arguments of a refinement pass (applied on top of the run's own settings)."""
    steps = max(200, int(opts.steps))
    budget = int(max(current_splats, 1) * max(1.0, opts.growth))
    if max_capacity:
        budget = min(budget, int(max_capacity))
    budget = max(budget, int(current_splats))
    overrides = {
        "iters": steps,
        "downsample": int(downsample),
        "width": None,
        "height": None,
        "auto_scale": False,            # the preset must not resize this run
        "stereo_init": False,           # the model is the initialisation
        "max_splats": budget,
        "reset_every": 0,               # an opacity reset would erase the converged model
        "extinction_hardness_warmup": -1,   # the model was trained at the final hardness
        "sh_band_interval": 1,          # all SH bands from the start
        "stbn_warmup_iters": 0,
        "prune_blend_weight": 0.0,
        "position_lr_start_scale": float(opts.lr_scale),
        "position_lr_max_steps": steps,
    }
    if opts.densify:
        overrides.update(densify_from=min(100, steps // 10), densify_to=int(steps * 0.6))
    else:
        overrides.update(densify_from=steps + 1, densify_to=steps + 1)
    return overrides


@contextlib.contextmanager
def overridden(args, overrides: dict) -> Iterator[dict]:
    """Set ``overrides`` on ``args`` for the duration; the previous values come back after
    (a later normal run must not inherit the refinement's schedule)."""
    missing = object()
    saved = {k: getattr(args, k, missing) for k in overrides}
    try:
        for k, v in overrides.items():
            setattr(args, k, v)
        yield saved
    finally:
        for k, v in saved.items():
            if v is missing:
                with contextlib.suppress(AttributeError):
                    delattr(args, k)
            else:
                setattr(args, k, v)


# ---- chunked refinement ------------------------------------------------------------------------
#
# A whole-scene refinement at 2x or full resolution needs every photo decoded at that size
# (tens of GB of RAM) and the whole model plus its optimiser state on the GPU. Chunking trains
# the scene one plan tile at a time: each pass decodes only the photos that see its tile and
# trains only the splats of the tile plus a margin. The tile's own splats are kept from each
# pass; the margin gives the tile's edges their context and is discarded (the neighbouring
# pass owns it), so the seams do not show.

CHUNK_MODES = ("auto", "off")
OPTIONAL_KEYS = ("opacity_logits", "filter_3d")
CHUNK_MARGIN = 0.3          # each side, as a fraction of the tile's size
MAX_GRID = 8                # at most 8 x 8 tiles


@dataclass(frozen=True)
class Region:
    """An upright box (rows of ``axes``: two horizontal axes, then the vertical) cut into an
    ``na`` x ``nb`` grid of plan tiles."""
    center: np.ndarray
    axes: np.ndarray
    half: np.ndarray
    na: int = 1
    nb: int = 1

    def local(self, points) -> np.ndarray:
        return (np.asarray(points, dtype=np.float64) - self.center) @ self.axes.T

    def tile_of(self, points) -> np.ndarray:
        """Each point's tile index (row-major, ``a`` then ``b``), -1 outside the region.
        Every point of the region belongs to exactly one tile."""
        loc = self.local(points)
        inside = np.all(np.abs(loc) <= self.half, axis=1)
        ia = np.clip(((loc[:, 0] + self.half[0]) / (2 * self.half[0]) * self.na).astype(np.int64),
                     0, self.na - 1)
        ib = np.clip(((loc[:, 1] + self.half[1]) / (2 * self.half[1]) * self.nb).astype(np.int64),
                     0, self.nb - 1)
        return np.where(inside, ia * self.nb + ib, -1)

    def tile_box(self, k: int, margin: float = 0.0):
        """(center, axes, half) of tile ``k``, grown by ``margin`` x its size on each side
        (horizontally and vertically)."""
        ia, ib = divmod(int(k), self.nb)
        ta, tb = self.half[0] / self.na, self.half[1] / self.nb
        ca = -self.half[0] + (2 * ia + 1) * ta
        cb = -self.half[1] + (2 * ib + 1) * tb
        center = self.center + ca * self.axes[0] + cb * self.axes[1]
        half = np.array([ta * (1 + 2 * margin), tb * (1 + 2 * margin),
                         self.half[2] * (1 + margin)])
        return center, self.axes, half

    def in_tile(self, points, k: int, margin: float = 0.0) -> np.ndarray:
        center, axes, half = self.tile_box(k, margin)
        loc = (np.asarray(points, dtype=np.float64) - center) @ axes.T
        return np.all(np.abs(loc) <= half, axis=1)

    def grid(self, na: int, nb: int) -> Region:
        return Region(self.center, self.axes, self.half, max(1, na), max(1, nb))


@dataclass(frozen=True)
class Chunk:
    index: int                      # tile index in the region's grid
    cameras: tuple[int, ...]        # cameras that see the tile
    splats: int                     # splats in the tile plus its margin (the pass's seed)


def scene_region(means, up_axes: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> Region:
    """The box holding the bulk of the model (percentiles drop stray far splats; those, like
    everything outside the region, are kept unchanged)."""
    axes = np.asarray(up_axes, dtype=np.float64)
    loc = np.asarray(means, dtype=np.float64) @ axes.T
    a, b = np.percentile(loc, lo, axis=0), np.percentile(loc, hi, axis=0)
    half = np.maximum((b - a) * 0.5, 1e-3)
    return Region(((a + b) * 0.5) @ axes, axes, half)


def plan_chunks(region: Region, means, cameras: Sequence, indices: Sequence[int], *,
                photo_cap: int, splat_cap: int | None, margin: float = CHUNK_MARGIN,
                max_grid: int = MAX_GRID) -> tuple[Region, list[Chunk]]:
    """The coarsest grid of ``region`` whose every tile fits: at most ``photo_cap`` photos
    see it and at most ``splat_cap`` splats lie in it with its margin. Empty tiles are skipped.
    When even ``max_grid`` tiles a side do not fit, that finest grid is returned (a tile seen
    by every photo cannot be helped by chunking)."""
    means = np.asarray(means, dtype=np.float64)
    tiles = region.tile_of(means)
    in_region = means[tiles >= 0]
    best = None
    for g in range(1, max_grid + 1):
        long_a = region.half[0] >= region.half[1]
        ratio = max(region.half[0], region.half[1]) / max(1e-9, min(region.half[0], region.half[1]))
        other = max(1, min(g, int(round(g / ratio))))
        grid = region.grid(g, other) if long_a else region.grid(other, g)
        tiles = grid.tile_of(in_region)
        chunks, fits = [], True
        for k in range(grid.na * grid.nb):
            if not np.any(tiles == k):
                continue
            center, axes, half = grid.tile_box(k)
            seen = cameras_seeing_box(cameras, indices, box_samples(center, axes, half, n=4))
            if not seen:
                continue
            count = int(grid.in_tile(means, k, margin).sum())
            chunks.append(Chunk(k, tuple(seen), count))
            fits &= len(seen) <= photo_cap and (splat_cap is None or count <= splat_cap)
        best = (grid, chunks)
        if fits:
            break
    return best


def photo_cap(width: int, height: int, factor: float, ram_bytes: int | None) -> int:
    """How many photos of ``width`` x ``height`` scaled by ``factor`` fit in the RAM share."""
    per = max(1.0, width * height * factor * factor * BYTES_PER_PIXEL)
    if ram_bytes is None:
        return 1 << 30
    return max(1, int(RAM_FRACTION * ram_bytes // per))


def chunk_steps(steps: int, photos: int, total_photos: int) -> int:
    """A tile's steps: as many visits per photo as an unchunked pass would give."""
    share = photos / max(1, total_photos)
    return int(min(steps, max(1000, round(steps * share / 100.0) * 100)))


def subset(data: dict, mask) -> dict:
    """The splats of a load_ply-style dict under ``mask`` (scalars kept)."""
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    return {k: (v[mask] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v)
            for k, v in data.items()}


def merge_models(original: dict, parts: Sequence[tuple[np.ndarray, dict]]) -> dict:
    """``original`` with the splats under each mask replaced by the matching part.

    ``parts``: (``original``'s splats the part replaces as a bool mask, the part's splats).
    Per-splat arrays are concatenated; scalars come from ``original``."""
    n = len(np.asarray(original["means"]))
    replaced = np.zeros(n, dtype=bool)
    for mask, _ in parts:
        replaced |= np.asarray(mask, dtype=bool)
    keep = ~replaced
    out = dict(original)
    for key, value in original.items():
        if not (isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == n):
            continue
        pieces = [value[keep]]
        for _, part in parts:
            other = part.get(key)
            if other is None:
                if key in OPTIONAL_KEYS:       # derived data: dropped rather than invented
                    pieces = None
                    break
                raise ValueError(f"a refined chunk has no {key!r}")
            pieces.append(np.asarray(other, dtype=value.dtype))
        if pieces is None:
            out.pop(key, None)
            continue
        out[key] = np.concatenate(pieces, axis=0)
    return out
