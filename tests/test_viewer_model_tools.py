# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Viewer: showing a saved model, reading it back for picking, and the zoom-out fix.

The zoom-out bug: tile pairs are emitted front to back into a fixed sort buffer, so when the
whole model is on screen the pairs past the buffer -- the *farthest* splats -- were dropped and
the background vanished. The viewer now detects the overflow and grows the buffer, keeping the
splats it already holds.
"""

from __future__ import annotations

import numpy as np

from trainer.data.dataset import simple_camera
from trainer.frontend.viewer.viewer import Viewer


def _grid(n_side: int, z: float = 4.0) -> dict:
    xs = np.linspace(-1.5, 1.5, n_side, dtype=np.float32)
    gx, gy = np.meshgrid(xs, xs)
    n = gx.size
    means = np.c_[gx.ravel(), gy.ravel(), np.full(n, z, np.float32)].astype(np.float32)
    return dict(means=means, log_scales=np.log(np.full((n, 3), 0.08, np.float32)),
                rot_quats=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
                opacities=np.full(n, 0.9, np.float32), color_logits=np.ones((n, 3), np.float32),
                features_rest=None)


def test_show_model_and_read_back_means(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=16)
    data = _grid(12)
    count = viewer.show_model(data)
    gpu_device.wait_for_idle()
    assert count == 144 and viewer.max_splats >= 144 and viewer._has_data
    means = viewer._read_means()
    assert means.shape == (144, 3)
    assert np.allclose(np.sort(means[:, 0]), np.sort(data["means"][:, 0]))
    # The workspace picks on the model's own centres.
    assert viewer.workspace.points().shape == (144, 3)


def test_show_model_rebuilds_for_another_sh_degree(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=32, height=32, max_splats=8, sh_degree=0)
    data = _grid(3)
    data["features_rest"] = np.zeros((9, 9), np.float32)      # degree 1: 3 coeffs x RGB
    viewer.show_model(data)
    assert viewer.sh_degree == 1 and viewer._pipeline.buffers.sh_enabled


def test_sort_overflow_grows_the_buffer_and_keeps_the_splats(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=128, height=128, max_splats=4096, max_sort_pairs=256)
    data = _grid(40)                         # 1600 splats, each over >= 1 tile
    viewer.show_model(data)
    pipe = viewer._pipeline
    assert pipe.max_sort_pairs == 256
    pipe.rasterizer.set_frame_size(128, 128)
    cam = simple_camera(128, 128, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    pipe.rasterize(cam)
    gpu_device.wait_for_idle()
    assert viewer._check_sort_overflow()     # pairs were dropped -> grown
    assert viewer._pipeline.max_sort_pairs > 256
    # The splats survived the reallocation, and the next frame fits.
    assert viewer._pipeline.primitives.count() == 1600
    viewer._pipeline.rasterizer.set_frame_size(128, 128)
    viewer._pipeline.rasterize(cam)
    gpu_device.wait_for_idle()
    for _ in range(4):                        # at most a few growth steps
        if not viewer._check_sort_overflow():
            break
        viewer._pipeline.rasterizer.set_frame_size(128, 128)
        viewer._pipeline.rasterize(cam)
        gpu_device.wait_for_idle()
    assert not viewer._check_sort_overflow()
    stats = viewer._pipeline.buffers.sort.stats.to_numpy().view(np.uint32)
    assert stats[1] == 0
