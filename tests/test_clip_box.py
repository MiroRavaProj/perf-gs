# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The viewer's clip box: CPU geometry, the GPU cull in bin_count, and cropped exports."""

from __future__ import annotations

import numpy as np

from _pipeline_testkit import TestPipeline
from trainer.data.dataset import simple_camera
from trainer.frontend.viewer.tools import ClipBox

UP = np.array([0.0, 0.0, 1.0])


def test_mask_fit_and_yaw() -> None:
    box = ClipBox(center=np.zeros(3), half=np.array([2.0, 1.0, 1.0]))
    pts = np.array([[1.9, 0, 0], [0, 1.5, 0], [0, 0, -0.9], [3, 0, 0]])
    assert box.mask(pts, UP).tolist() == [True, False, True, False]
    box.yaw_deg = 90.0                      # the long side now runs along y
    assert box.mask(pts, UP).tolist() == [False, True, True, False]
    rng = np.random.default_rng(0)
    cloud = np.c_[rng.uniform(-10, 10, (20000, 2)), rng.uniform(0, 5, 20000)]
    cloud = np.vstack([cloud, [[500.0, 500.0, 500.0]]])        # a far floater is ignored
    fitted = ClipBox()
    assert fitted.fit(cloud, UP)
    assert np.all(fitted.half < 11.0) and fitted.mask(cloud, UP).mean() > 0.9


def test_json_round_trip() -> None:
    box = ClipBox(enabled=True, center=np.array([1.0, 2.0, 3.0]), half=np.array([4.0, 5.0, 6.0]),
                  yaw_deg=15.0, export_crop=True)
    again = ClipBox()
    again.load_json(box.to_json())
    assert again.to_json() == box.to_json()
    assert ClipBox().raster(UP) is None
    center, axes, half = box.raster(UP)
    assert np.allclose(axes @ axes.T, np.eye(3)) and np.allclose(half, [4, 5, 6])


def test_gpu_clip_box_hides_splats_outside(gpu_device) -> None:
    n = 256
    pipeline = TestPipeline(device=gpu_device, width=128, height=128, max_splats=512)
    means = np.zeros((n, 3), dtype=np.float32)
    means[:, 0] = np.linspace(-1.0, 1.0, n)       # a row of splats across the view
    means[:, 2] = 5.0
    pipeline.set_primitive_from_numpy(
        means=means, log_scales=np.log(np.full((n, 3), 0.02, np.float32)),
        rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        opacities=np.full(n, 0.8, np.float32), color_logits=np.zeros((n, 3), np.float32))
    cam = simple_camera(width=128, height=128, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))

    def tile_counts():
        pipeline.rasterize(cam)
        pipeline.device.wait_for_idle()
        return pipeline.buffers.raster.tile_count_per_gaussian.to_numpy().view(np.uint32)[:n]

    assert np.all(tile_counts() > 0)
    box = ClipBox(enabled=True, center=np.array([0.0, 0.0, 5.0]), half=np.array([0.5, 1.0, 1.0]))
    pipeline.rasterizer.clip_box = box.raster(np.array([0.0, 1.0, 0.0]))
    counts = tile_counts()
    inside = box.mask(means, np.array([0.0, 1.0, 0.0]))
    assert inside.sum() not in (0, n)
    assert np.all(counts[inside] > 0) and np.all(counts[~inside] == 0)
    pipeline.rasterizer.clip_box = None
    assert np.all(tile_counts() > 0)


def test_filter_ply_file_crops_vertices(tmp_path) -> None:
    from trainer.data.ply import load_ply, write_gaussian_ply
    from trainer.frontend.project_hub import filter_ply_file
    n = 10
    g = np.zeros(n, dtype=[("mean", "<f4", 3), ("log_scale", "<f4", 3), ("rot_quat", "<f4", 4),
                           ("opacity", "<f4"), ("sh0", "<f4", 3)])
    g["mean"][:, 0] = np.arange(n)
    g["rot_quat"][:, 0] = 1.0
    src = tmp_path / "m.ply"
    write_gaussian_ply(g, src, natural_vignetting=1.0)
    removed = filter_ply_file(src, tmp_path / "c.ply", lambda m: m[:, 0] < 4)
    assert removed == 6
    cropped = load_ply(tmp_path / "c.ply")
    assert len(cropped["means"]) == 4
    assert cropped.get("natural_vignetting") == load_ply(src).get("natural_vignetting")
