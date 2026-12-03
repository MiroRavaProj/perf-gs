# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Viewer: showing a saved model, reading it back for picking, and the zoom-out fix.

The zoom-out bug: tile pairs are emitted front to back into a fixed sort buffer, so when the
whole model is on screen the pairs past the buffer -- the *farthest* splats -- were dropped and
the background vanished. The viewer now detects the overflow and grows the buffer, keeping the
splats it already holds.
"""

from __future__ import annotations

import numpy as np
import pytest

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


def test_lod_order_puts_visible_splats_first() -> None:
    from trainer.frontend.viewer.viewer import lod_order
    data = _grid(3)
    data["opacities"] = np.linspace(0.1, 0.9, 9).astype(np.float32)
    out = lod_order(data)
    assert np.all(np.diff(out["opacities"]) <= 0)
    assert sorted(map(tuple, out["means"])) == sorted(map(tuple, data["means"]))


def test_lod_count_only_with_importance_order(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=32, height=32, max_splats=16)
    viewer.show_model(_grid(4))
    assert viewer._lod_ready
    assert viewer._lod_count(moving=True) is None          # small model: always all of it
    viewer.workspace.lod_static = 0.5
    assert viewer._lod_count(moving=False) == 8
    viewer._lod_ready = False
    assert viewer._lod_count(moving=False) is None


def test_offscreen_render_compare_and_read_back(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=48, height=48, max_splats=16)
    data = _grid(6)
    viewer.show_model(data)
    cam = simple_camera(64, 40, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    img = viewer.render_image(cam, 64, 40)                  # grows past the 48x48 frame
    assert img.shape == (40, 64, 3) and img.max() > 0.05
    back = viewer.read_model()
    assert back["means"].shape == (36, 3)
    assert np.allclose(np.sort(back["opacities"]), np.sort(data["opacities"]), atol=1e-4)
    assert viewer.load_compare(back, "copy") == 36
    assert viewer.workspace.compare_split == 0.5
    viewer.clear_compare()
    assert viewer._compare is None and viewer.workspace.compare_split < 0


def test_orthophoto_renders_the_model_from_above(gpu_device) -> None:
    from trainer.frontend.viewer import exports as X
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=64)
    data = _grid(8, z=4.0)                   # a plane facing -z: "up" is -z here
    data["log_scales"] = np.log(np.full((64, 3), 0.3, np.float32))     # overlapping splats
    viewer.show_model(data)
    frame = X.PlanFrame.of(np.array([0.0, 0.0, -1.0]), georeferenced=False)
    extent = X.plan_extent(data["means"].astype(np.float64), frame)
    gsd = (extent[1] - extent[0]) / 40.0
    ortho = X.render_orthophoto(lambda c, w, h: viewer.render_image(c, w, h, alpha=True),
                                frame, extent, gsd)
    assert ortho.shape[2] == 4 and min(ortho.shape[:2]) >= 30
    assert (ortho[..., 3] > 128).mean() > 0.5          # mostly covered by the splats


def test_far_views_draw_fewer_splats_instead_of_growing_past_the_cap() -> None:
    """The sort buffer grew with every wider view until the VRAM was full; past its cap a
    model in importance order draws its most visible splats, and zooming in restores all."""
    import threading
    from types import SimpleNamespace

    class _Stats:
        def __init__(self):
            self.values = np.zeros(2, np.uint32)

        def to_numpy(self):
            return self.values.copy()

        def copy_from_numpy(self, data):
            self.values = np.asarray(data, np.uint32).copy()

    stats = _Stats()
    grown = []
    viewer = SimpleNamespace(
        _pipeline=SimpleNamespace(max_sort_pairs=1000,
                                  buffers=SimpleNamespace(sort=SimpleNamespace(stats=stats))),
        _pair_fraction=1.0, _pair_warned=False, _lod_ready=True, _scene_dirty=threading.Event(),
        _pair_cap=lambda: 1500, width=64, height=64, _explicit_sort_pairs=None,
        state=SimpleNamespace(notify=lambda *_a: None),
        _reallocate_keeping_splats=lambda w, h, pairs: grown.append(pairs))
    check = Viewer._check_sort_overflow

    stats.values[:] = (1200, 1)              # first overflow: grows, but only to the cap
    assert check(viewer) and grown == [1500]
    viewer._pipeline.max_sort_pairs = 1500
    stats.values[:] = (6000, 1)              # far view: needs 4x the cap
    assert check(viewer) and grown == [1500]  # no further growth
    assert viewer._pair_fraction == pytest.approx(0.85 * 1500 / 6000)
    stats.values[:] = (200, 0)               # zoomed in: the whole model would need ~940
    assert check(viewer) and viewer._pair_fraction == 1.0
    stats.values[:] = (800, 0)
    assert not check(viewer)
    assert stats.values.tolist() == [0, 0]   # per-frame figures
