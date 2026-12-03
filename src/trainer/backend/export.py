# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Export trained Gaussians to PLY."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from trainer.backend.render.pipeline import TrainingPipeline
from trainer.data.ply import write_gaussian_ply


def origin_sidecar(path: str | Path) -> Path:
    """Where a .ply's geo-offset is recorded (``model.ply`` -> ``model.origin.json``)."""
    path = Path(path)
    return path.with_name(path.stem + ".origin.json")


MIN_VISIBLE_ALPHA = 1.0 / 255.0


def floater_mask(means: np.ndarray, opacity_logits: np.ndarray, *, neighbours: int = 8,
                 isolation: float = 6.0) -> np.ndarray:
    """True for splats to keep. Drops (a) splats too transparent to ever change an 8-bit pixel
    and (b) isolated splats: whose mean distance to their ``neighbours`` nearest splats is more
    than ``isolation`` times the median of that distance among those neighbours. Judging each
    splat against its own neighbourhood keeps sparse but coherent regions (distant background,
    sky domes) and removes lone blobs hanging in empty space."""
    alpha = 1.0 / (1.0 + np.exp(-opacity_logits.astype(np.float64)))
    keep = alpha >= MIN_VISIBLE_ALPHA
    index = np.flatnonzero(keep)
    if index.size <= neighbours + 1:
        return keep
    from scipy.spatial import cKDTree
    points = means[index].astype(np.float64)
    tree = cKDTree(points)
    dist, nbr = tree.query(points, k=neighbours + 1, workers=-1)
    spacing = dist[:, 1:].mean(axis=1)
    local = np.median(spacing[nbr[:, 1:]], axis=1)
    isolated = spacing > isolation * np.maximum(local, 1e-12)
    keep[index[isolated]] = False
    return keep


def save_ply(pipeline: TrainingPipeline, path: str | Path,
             origin: tuple[float, float, float] | None = None, *,
             remove_floaters: bool = False, keep_mask=None) -> int:
    """Export the live gaussians as a 3DGS-format .ply (inverse of ``load_ply``).

    Positions stay in the training frame: float32 cannot hold geo-referenced coordinates
    (~1e6 m) precisely. A nonzero ``origin`` (``ColmapDataset.origin``) is written beside the
    file as ``<name>.origin.json``; add it to every position to georeference the model.
    ``remove_floaters`` drops invisible and isolated splats (:func:`floater_mask`) from the file
    only; the live model is unchanged. ``keep_mask(means) -> bool[]`` crops the export further
    (the viewer's clip box). Returns how many splats were dropped."""
    gaussians = pipeline.primitives.read()
    if len(gaussians) == 0:
        raise ValueError("pipeline has 0 gaussians; nothing to save")
    features_rest = (pipeline.primitives.read_features_rest(len(gaussians))
                     if pipeline.buffers.sh_enabled else None)
    config = pipeline.rasterizer.config
    footprints = (pipeline.buffers.primitive.filter_3d.to_numpy().view(np.float32)[:len(gaussians)]
                  if config.mip_enabled else None)
    removed = 0
    keep = None
    if remove_floaters:
        keep = floater_mask(gaussians["mean"], gaussians["opacity"])
    if keep_mask is not None:
        crop = np.asarray(keep_mask(np.asarray(gaussians["mean"], dtype=np.float64)), dtype=bool)
        keep = crop if keep is None else keep & crop
    if keep is not None:
        removed = int(len(keep) - keep.sum())
        gaussians = gaussians[keep]
        features_rest = features_rest[keep] if features_rest is not None else None
        footprints = footprints[keep] if footprints is not None else None
    write_gaussian_ply(gaussians, path, features_rest=features_rest, filter_3d=footprints,
                       mip_kernel_size=config.kernel_size, active_sh_degree=pipeline.active_sh_degree,
                       natural_vignetting=pipeline.rasterizer.natural_vignetting)
    sidecar = origin_sidecar(path)
    if origin is not None and any(origin):
        sidecar.write_text(json.dumps({"origin": [float(v) for v in origin],
                                       "note": "add to every splat position to georeference"}))
    else:
        sidecar.unlink(missing_ok=True)
    return removed
