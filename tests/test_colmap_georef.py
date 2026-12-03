# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Geo-referenced COLMAP exports (LV95 / UTM metres, coordinates ~1e6) must keep float32
precision: the loader shifts them by the camera centroid in float64 before the cast."""

from __future__ import annotations

import numpy as np

from trainer.data.colmap import _quat_wxyz_to_rotmat, load_colmap, recentre_origin

OFFSET = np.array([2_713_455.757, 1_091_032.127, 304.9])


def _write_scene(root, offset: np.ndarray) -> tuple[np.ndarray, list]:
    rng = np.random.default_rng(3)
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    (root / "images").mkdir()
    (sparse / "cameras.txt").write_text("1 PINHOLE 400 300 350 350 200 150\n")
    points = rng.uniform(-20, 20, (200, 3)) * [1, 1, 0.1] + offset
    poses, lines = [], []
    for i in range(6):
        q = np.array([0.0, 1.0, 0.02 * i, 0.0]); q /= np.linalg.norm(q)  # looking down -z
        center = offset + [5.0 * i - 12.5, 3.0 * (i % 2), 60.0]
        R = _quat_wxyz_to_rotmat(q)
        t = -R @ center
        poses.append((R, t))
        lines += [f"{i + 1} {' '.join(map(str, q.tolist()))} {' '.join(map(str, t.tolist()))} 1 view_{i}.png", "100.0 100.0 -1"]
    (sparse / "images.txt").write_text("\n".join(lines) + "\n")
    (sparse / "points3D.txt").write_text("".join(
        f"{k + 1} {p[0]} {p[1]} {p[2]} 128 128 128 0.5\n" for k, p in enumerate(points)))
    return points, poses


def test_georeferenced_scene_is_recentred_without_moving_projections(tmp_path) -> None:
    points, poses = _write_scene(tmp_path, OFFSET)
    scene = load_colmap(tmp_path, width=400, height=300, downsample=1)
    origin = np.array(scene.origin)
    assert np.linalg.norm(origin - OFFSET) < 100.0
    means = scene.initial_points["means"]
    assert means.dtype == np.float32 and np.abs(means).max() < 100.0
    # Float64 truth vs what the float32 training frame projects: sub-millimetre camera-space error.
    for entry, (R, t) in zip(scene.images, poses):
        V = entry.camera.view_matrix
        truth = points @ R.T + t
        local = means @ V[:3, :3].T + V[:3, 3]
        assert np.abs(local - truth).max() < 1e-3


def test_centred_scene_is_left_unshifted(tmp_path) -> None:
    points, _ = _write_scene(tmp_path, np.zeros(3))
    scene = load_colmap(tmp_path, width=400, height=300, downsample=1)
    assert scene.origin == (0.0, 0.0, 0.0)
    np.testing.assert_array_equal(scene.initial_points["means"], points.astype(np.float32))


def test_recentre_threshold() -> None:
    assert not recentre_origin(np.array([3.0, 0, 0]), 4.0).any()
    np.testing.assert_array_equal(recentre_origin(OFFSET, 200.0), OFFSET)
