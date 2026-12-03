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
