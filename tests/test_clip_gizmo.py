# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Clip-box handles: moving, resizing (opposite face fixed) and rotating by dragging rays."""

from __future__ import annotations

import numpy as np
import pytest

from trainer.frontend.viewer import tools as T
from trainer.frontend.viewer.tools import ClipBox, ClipGizmo

UP = np.array([0.0, 0.0, 1.0])


def _box() -> ClipBox:
    return ClipBox(enabled=True, center=np.array([0.0, 0.0, 0.0]), half=np.array([2.0, 1.0, 0.5]))


def _down_ray(x: float, y: float, z: float = 0.0):
    """A ray straight down onto the plane z = 0 at (x, y) (the minimap's rays)."""
    return np.array([x, y, z + 50.0]), np.array([0.0, 0.0, -1.0])


def test_move_in_the_horizontal_plane() -> None:
    g = ClipGizmo(_box())
    assert g.begin(T.Handle(T.MOVE), *_down_ray(0.3, 0.2), UP)
    g.drag(*_down_ray(5.3, -1.8))
    assert np.allclose(g.clip.center, [5.0, -2.0, 0.0])
    assert np.allclose(g.clip.half, [2.0, 1.0, 0.5])


def test_vertical_move_with_shift() -> None:
    g = ClipGizmo(_box())
    eye = np.array([10.0, 0.0, 0.0])
    assert g.begin(T.Handle(T.MOVE), eye, np.array([-1.0, 0.0, 0.0]), UP)
    g.drag(eye, np.array([-1.0, 0.0, 0.0]), vertical=True)          # anchors the height
    g.drag(eye, np.array([-10.0, 0.0, 3.0]) / np.linalg.norm([-10.0, 0.0, 3.0]), vertical=True)
    assert g.clip.center[2] == pytest.approx(3.0, abs=1e-6)
    assert np.allclose(g.clip.center[:2], [0.0, 0.0])


def test_face_drag_keeps_the_opposite_face() -> None:
    g = ClipGizmo(_box())
    ax = g.clip.axes(UP)
    plus_a = T.Handle(T.FACE, 0, 1)
    x_face = float(ax[0] @ (g.clip.center + ax[0] * 2.0))
    assert g.begin(plus_a, *_down_ray(*(ax[0] * x_face)[:2]), UP)
    target = ax[0] * (x_face + 3.0)
    g.drag(*_down_ray(target[0], target[1]))
    lo = float(g.clip.center @ ax[0]) - g.clip.half[0]
    hi = float(g.clip.center @ ax[0]) + g.clip.half[0]
    assert lo == pytest.approx(-2.0) and hi == pytest.approx(5.0)
    assert g.clip.half[1] == pytest.approx(1.0)


def test_face_cannot_pass_the_opposite_face() -> None:
    g = ClipGizmo(_box())
    ax = g.clip.axes(UP)
    start = ax[0] * 2.0
    assert g.begin(T.Handle(T.FACE, 0, 1), *_down_ray(start[0], start[1]), UP)
    far = ax[0] * -20.0
    g.drag(*_down_ray(far[0], far[1]))
    assert g.clip.half[0] == pytest.approx(T.MIN_HALF)


def test_top_face_resizes_the_height_from_a_side_view() -> None:
    g = ClipGizmo(_box())
    eye = np.array([20.0, 0.0, 0.5])
    to = lambda z: (np.array([0.0, 0.0, z]) - eye) / np.linalg.norm(np.array([0.0, 0.0, z]) - eye)  # noqa: E731
    assert g.begin(T.Handle(T.FACE, 2, 1), eye, to(0.5), UP)
    g.drag(eye, to(2.5))
    assert g.clip.center[2] - g.clip.half[2] == pytest.approx(-0.5)      # bottom stays
    assert g.clip.center[2] + g.clip.half[2] == pytest.approx(2.5, abs=1e-6)


def test_rotate_and_snap() -> None:
    g = ClipGizmo(_box())
    knob = g.rotate_knob(UP)
    assert g.begin(T.Handle(T.ROTATE), *_down_ray(knob[0], knob[1]), UP)
    a0 = np.arctan2(knob[1], knob[0])
    r = np.hypot(knob[0], knob[1])
    p = r * np.array([np.cos(a0 + np.radians(37.0)), np.sin(a0 + np.radians(37.0))])
    g.drag(*_down_ray(*p))
    assert g.clip.yaw_deg == pytest.approx(37.0, abs=1e-6)
    g.drag(*_down_ray(*p), snap=True)
    assert g.clip.yaw_deg == pytest.approx(30.0)
    assert np.allclose(g.clip.center, 0.0)                             # rotates in place


def test_corner_resizes_two_sides() -> None:
    g = ClipGizmo(_box())
    ax = g.clip.axes(UP)
    corner = ax[0] * 2.0 + ax[1] * 1.0
    assert g.begin(T.Handle(T.CORNER, signs=(1, 1)), *_down_ray(corner[0], corner[1]), UP)
    moved = corner + ax[0] * 1.0 + ax[1] * 2.0
    g.drag(*_down_ray(moved[0], moved[1]))
    assert np.allclose(g.clip.half[:2], [2.5, 2.0])


def test_hit_prefers_the_nearest_handle_and_respects_the_radius() -> None:
    g = ClipGizmo(_box())
    screen = [(T.Handle(T.MOVE), (100.0, 100.0)), (T.Handle(T.FACE, 0, 1), (108.0, 100.0)),
              (T.Handle(T.ROTATE), None)]
    assert g.hit(screen, 106.0, 100.0, 12.0).kind == T.FACE
    assert g.hit(screen, 99.0, 100.0, 12.0).kind == T.MOVE
    assert g.hit(screen, 200.0, 200.0, 12.0) is None
