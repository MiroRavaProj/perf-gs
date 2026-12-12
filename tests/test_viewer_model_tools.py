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
    assert viewer.workspace.points().shape == (144, 3)


def test_show_model_rebuilds_for_another_sh_degree(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=32, height=32, max_splats=8, sh_degree=0)
    data = _grid(3)
    data["features_rest"] = np.zeros((9, 9), np.float32)
    viewer.show_model(data)
    assert viewer.sh_degree == 1 and viewer._pipeline.buffers.sh_enabled


def test_sort_overflow_grows_the_buffer_and_keeps_the_splats(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=128, height=128, max_splats=4096, max_sort_pairs=256)
    data = _grid(40)
    viewer.show_model(data)
    pipe = viewer._pipeline
    assert pipe.max_sort_pairs == 256
    pipe.rasterizer.set_frame_size(128, 128)
    cam = simple_camera(128, 128, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    pipe.rasterize(cam)
    gpu_device.wait_for_idle()
    assert viewer._check_sort_overflow()
    assert viewer._pipeline.max_sort_pairs > 256
    assert viewer._pipeline.primitives.count() == 1600
    viewer._pipeline.rasterizer.set_frame_size(128, 128)
    viewer._pipeline.rasterize(cam)
    gpu_device.wait_for_idle()
    for _ in range(4):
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
    assert viewer._lod_count(moving=True) is None
    viewer.workspace.lod_static = 0.5
    assert viewer._lod_count(moving=False) == 8
    viewer._lod_ready = False
    assert viewer._lod_count(moving=False) is None


def test_view_cap_limits_splats_in_view_and_zooming_in_lifts_it(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=32, height=32, max_splats=1600)
    viewer.show_model(_grid(40))
    far = simple_camera(32, 32, eye=(0.0, 0.0, -1.0), target=(0.0, 0.0, 4.0))
    viewer.workspace.view_cap = 400
    assert 400 <= viewer._view_count(far) <= 440
    near = simple_camera(32, 32, eye=(0.0, 0.0, 3.0), target=(0.0, 0.0, 4.0))
    assert viewer._view_count(near) > 2 * viewer._view_count(far)
    viewer.workspace.view_cap = 0
    assert viewer._lod_count(False, far) is None


def test_floaters_are_hidden_but_kept_in_the_model(gpu_device) -> None:
    data = _grid(40)
    data["means"][-3:] += [[0, 0, -100], [0, 0, -200], [0, 0, -400]]
    viewer = Viewer(gpu_device, width=32, height=32, max_splats=1600)
    viewer.show_model(data)
    cam = simple_camera(32, 32, eye=(0.0, 0.0, -1.0), target=(0.0, 0.0, 4.0))
    assert viewer._lod_count(False, cam) == 1597
    assert len(viewer.read_model()["means"]) == 1600
    assert (viewer._read_means()[:, 2] > 0).all()
    assert viewer.render_image(cam, 32, 32).max() > 0.1
    viewer.workspace.hide_floaters = False
    assert viewer._lod_count(False, cam) is None


def test_offscreen_render_compare_and_read_back(gpu_device) -> None:
    viewer = Viewer(gpu_device, width=48, height=48, max_splats=16)
    data = _grid(6)
    viewer.show_model(data)
    cam = simple_camera(64, 40, eye=(0.0, 0.0, 0.0), target=(0.0, 0.0, 1.0))
    img = viewer.render_image(cam, 64, 40)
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
    data = _grid(8, z=4.0)
    data["log_scales"] = np.log(np.full((64, 3), 0.3, np.float32))
    viewer.show_model(data)
    frame = X.PlanFrame.of(np.array([0.0, 0.0, -1.0]), georeferenced=False)
    extent = X.plan_extent(data["means"].astype(np.float64), frame)
    gsd = (extent[1] - extent[0]) / 40.0
    ortho = X.render_orthophoto(lambda c, w, h: viewer.render_image(c, w, h, alpha=True),
                                frame, extent, gsd)
    assert ortho.shape[2] == 4 and min(ortho.shape[:2]) >= 30
    assert (ortho[..., 3] > 128).mean() > 0.5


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

    from trainer.frontend.viewer.viewer import PREFIX_PAIR_EXP

    stats = _Stats()
    grown = []
    cap = {"pairs": 1500}

    def grow(_w, _h, pairs):
        grown.append(pairs)
        viewer._pipeline.max_sort_pairs = pairs

    viewer = SimpleNamespace(
        _pipeline=SimpleNamespace(max_sort_pairs=1000,
                                  buffers=SimpleNamespace(sort=SimpleNamespace(stats=stats))),
        _pair_fraction=1.0, _pair_warned=False, _lod_ready=True, _scene_dirty=threading.Event(),
        _pair_cap=lambda: cap["pairs"], width=64, height=64, _explicit_sort_pairs=None,
        _pair_probe_s=0.0, state=SimpleNamespace(notify=lambda *_a: None),
        _reallocate_keeping_splats=grow, _prefix_fraction=Viewer._prefix_fraction)
    viewer._grow_pairs = lambda want, need: Viewer._grow_pairs(viewer, want, need)
    check = Viewer._check_sort_overflow

    stats.values[:] = (1200, 1)
    assert check(viewer) and grown == [1500]
    stats.values[:] = (6000, 1)
    assert check(viewer) and grown == [1500]
    expected = (0.85 * 1500 / 6000) ** (1 / PREFIX_PAIR_EXP)
    assert viewer._pair_fraction == pytest.approx(expected)
    # A closer view: the prefix's pairs say every splat fits again.
    stats.values[:] = (200, 0)
    assert check(viewer) and viewer._pair_fraction == 1.0
    stats.values[:] = (800, 0)
    assert not check(viewer)
    assert stats.values.tolist() == [0, 0]


def test_a_reduced_view_grows_back_when_vram_is_freed() -> None:
    """Training buffers released after the run: the next probe grows the sort buffer and
    draws every splat again instead of staying on the coarse prefix."""
    import threading
    from types import SimpleNamespace

    class _Stats:
        values = np.zeros(2, np.uint32)

        def to_numpy(self):
            return self.values.copy()

        def copy_from_numpy(self, data):
            self.values = np.asarray(data, np.uint32).copy()

    stats = _Stats()
    viewer = SimpleNamespace(
        _pipeline=SimpleNamespace(max_sort_pairs=1000,
                                  buffers=SimpleNamespace(sort=SimpleNamespace(stats=stats))),
        _pair_fraction=0.2, _pair_warned=True, _lod_ready=True, _scene_dirty=threading.Event(),
        _pair_cap=lambda: 10_000, width=64, height=64, _explicit_sort_pairs=None,
        _pair_probe_s=0.0, state=SimpleNamespace(notify=lambda *_a: None),
        _prefix_fraction=Viewer._prefix_fraction)

    def grow(_w, _h, pairs):
        viewer._pipeline.max_sort_pairs = pairs

    viewer._reallocate_keeping_splats = grow
    viewer._grow_pairs = lambda want, need: Viewer._grow_pairs(viewer, want, need)
    stats.values[:] = (900, 0)
    assert Viewer._check_sort_overflow(viewer)
    assert viewer._pipeline.max_sort_pairs > 1000
    assert viewer._pair_fraction == 1.0


def test_moving_keeps_every_splat_while_frames_are_fast() -> None:
    """Big models used to drop to 35% of their splats on every move, however fast the GPU;
    now the count only falls when frames miss the target, after a small resolution cut."""
    from types import SimpleNamespace

    from trainer.frontend.viewer.viewer import MOVING_SCALE_FLOOR, Rect

    settings = SimpleNamespace(render_scale=1.0, adaptive=True, target_fps=60)
    viewer = SimpleNamespace(view_settings=settings, workspace=SimpleNamespace(lod_moving=0.35),
                             _adaptive_scale=1.0, _moving_lod=1.0, _scene_cost_ms=8.0)
    viewer._full_scale = lambda: Viewer._full_scale(viewer)
    view = Rect(0.0, 0.0, 1000.0, 500.0)

    (w, _h), scale = Viewer._render_size(viewer, view, moving=True)
    assert scale == 1.0 and w == 1000
    assert Viewer._moving_fraction(viewer) == 1.0

    viewer._scene_cost_ms = 40.0
    for _ in range(40):
        Viewer._render_size(viewer, view, moving=True)
        if viewer._moving_lod < 1.0:
            break
    assert viewer._adaptive_scale == pytest.approx(MOVING_SCALE_FLOOR)
    assert viewer._moving_lod < 1.0
    for _ in range(40):
        Viewer._render_size(viewer, view, moving=True)
    assert Viewer._moving_fraction(viewer) == pytest.approx(0.35)

    settings.adaptive = False
    assert Viewer._moving_fraction(viewer) == 0.35
