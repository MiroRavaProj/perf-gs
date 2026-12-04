# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Tiled detail refinement: grid partition, tile caps, stitching."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from trainer.data.ply import load_ply, write_snapshot_ply
from trainer.frontend.refine import (
    Region,
    chunk_steps,
    merge_models,
    photo_cap,
    plan_chunks,
    scene_region,
    subset,
)

UPRIGHT = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])


def _model(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    means = np.c_[rng.uniform(-10, 10, (n, 2)), rng.uniform(0, 2, n)].astype(np.float32)
    return {
        "means": means,
        "log_scales": np.full((n, 3), -2.0, np.float32),
        "rot_quats": np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        "opacities": np.full(n, 0.5, np.float32),
        "color_logits": rng.normal(size=(n, 3)).astype(np.float32),
        "features_rest": rng.normal(size=(n, 9)).astype(np.float32),
        "natural_vignetting": 0.0,
    }


def _nadir_cameras(spacing=4.0, height=12.0):
    """Down-looking cameras on a grid, each seeing a ~8 m footprint."""
    cams = []
    for x in np.arange(-10, 10.1, spacing):
        for y in np.arange(-10, 10.1, spacing):
            eye = np.array([x, y, height])
            fwd = np.array([0, 0, -1.0])
            right = np.array([1.0, 0, 0])
            down = np.cross(fwd, right)
            view = np.eye(4)
            view[0, :3], view[1, :3], view[2, :3] = right, down, fwd
            view[:3, 3] = -view[:3, :3] @ eye
            f = 1.0 / np.tan(np.radians(20))
            proj = np.array([[f, 0, 0, 0], [0, f, 0, 0], [0, 0, 1, -0.1], [0, 0, 1, 0]])
            cams.append(SimpleNamespace(view_matrix=view, proj_matrix=proj))
    return cams


def test_tiles_partition_the_region_exactly_once():
    region = Region(np.zeros(3), UPRIGHT, np.array([10.0, 10.0, 5.0])).grid(3, 2)
    pts = np.random.default_rng(1).uniform(-12, 12, (5000, 3))
    tiles = region.tile_of(pts)
    inside = np.all(np.abs(pts) <= [10, 10, 5], axis=1)
    assert np.all((tiles >= 0) == inside)
    assert set(np.unique(tiles[inside])) == set(range(6))
    for k in range(6):
        assert np.array_equal(region.in_tile(pts, k) & inside, tiles == k)


def test_margin_grows_the_tile():
    region = Region(np.zeros(3), UPRIGHT, np.array([10.0, 10.0, 5.0])).grid(2, 2)
    pts = np.array([[0.5, 0.5, 1.0], [-0.5, -0.5, 1.0]])
    assert region.in_tile(pts, 0).tolist() == [False, True]
    assert region.in_tile(pts, 0, margin=0.3).tolist() == [True, True]


def test_plan_chunks_refines_the_grid_until_tiles_fit():
    model = _model()
    cams = _nadir_cameras()
    region = scene_region(model["means"], UPRIGHT)
    grid, chunks = plan_chunks(region, model["means"], cams, range(len(cams)),
                               photo_cap=len(cams), splat_cap=None)
    assert (grid.na, grid.nb) == (1, 1) and len(chunks) == 1
    grid, chunks = plan_chunks(region, model["means"], cams, range(len(cams)),
                               photo_cap=12, splat_cap=1500)
    assert len(chunks) > 1
    assert all(len(c.cameras) <= 12 and c.splats <= 1500 for c in chunks)
    tiles = grid.tile_of(model["means"])
    assert set(np.unique(tiles[tiles >= 0])) <= {c.index for c in chunks}


def test_merge_replaces_only_the_refined_tiles():
    model = _model(1000)
    region = Region(np.zeros(3), UPRIGHT, np.array([5.0, 5.0, 5.0])).grid(2, 1)
    tiles = region.tile_of(model["means"])
    refined = []
    for k in (0, 1):
        part = subset(model, tiles == k)
        part = dict(part, means=part["means"] + np.float32(0.01))
        doubled = {key: (np.concatenate([v, v]) if isinstance(v, np.ndarray) else v)
                   for key, v in part.items()}
        refined.append((tiles == k, doubled))
    merged = merge_models(model, refined)
    outside = int((tiles < 0).sum())
    assert len(merged["means"]) == outside + 2 * int((tiles >= 0).sum())
    for key in ("log_scales", "rot_quats", "opacities", "color_logits", "features_rest"):
        assert len(merged[key]) == len(merged["means"])
    assert np.array_equal(merged["means"][:outside], model["means"][tiles < 0])


def test_chunk_steps_and_photo_cap():
    assert chunk_steps(4000, 400, 400) == 4000
    assert chunk_steps(4000, 40, 400) == 1000
    assert chunk_steps(8000, 200, 400) == 4000
    assert photo_cap(1000, 1000, 2.0, None) > 10 ** 6
    cap = photo_cap(1000, 1000, 2.0, 10 ** 9)
    assert cap == int(0.6 * 10 ** 9 // (4 * 10 ** 6 * 17))


def test_snapshot_ply_round_trip(tmp_path):
    model = _model(50)
    path = tmp_path / "m.ply"
    write_snapshot_ply(model, path)
    back = load_ply(path)
    np.testing.assert_allclose(back["means"], model["means"])
    np.testing.assert_allclose(back["opacities"], model["opacities"], rtol=1e-5)
    np.testing.assert_allclose(back["features_rest"], model["features_rest"])
    np.testing.assert_allclose(back["color_logits"], model["color_logits"])
