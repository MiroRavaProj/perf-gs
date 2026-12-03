# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Metashape-style navigation: the right-drag orbit keeps the horizon level.

The camera basis uses the image convention: ``up`` points screen-DOWN. A level view is one
whose ``right`` axis is perpendicular to the scene's gravity ("down") direction.
"""
from __future__ import annotations

import math

import numpy as np

from trainer.data.dataset import Camera
from trainer.frontend.viewer.camera import CameraRig, FlyCamera, scene_down_from_cameras


def _view(eye, fwd, down) -> np.ndarray:
    """World->camera matrix with rows (right, image-down, forward)."""
    f = np.asarray(fwd, float); f /= np.linalg.norm(f)
    d = np.asarray(down, float); d = d - f * np.dot(d, f); d /= np.linalg.norm(d)
    r = np.cross(d, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = r, d, f
    M[:3, 3] = -M[:3, :3] @ np.asarray(eye, float)
    return M


def _cam(eye, fwd, down) -> Camera:
    proj = np.zeros((4, 4)); proj[1, 1] = 1.0 / math.tan(math.radians(25)); proj[0, 0] = proj[1, 1]
    return Camera(view_matrix=_view(eye, fwd, down).astype(np.float32),
                  proj_matrix=proj.astype(np.float32), image_size=(64, 48))


GRAVITY = np.array([0.0, 0.0, -1.0])   # a z-up world: "down" is -z


def _nadir_grid() -> list[Camera]:
    """A drone lawn-mower grid looking straight down, heading flipping every row."""
    cams = []
    for row in range(4):
        heading = np.array([1.0, 0.0, 0.0]) if row % 2 == 0 else np.array([-1.0, 0.0, 0.0])
        for col in range(5):
            eye = (col * 2.0, row * 2.0, 30.0)
            # Nadir: forward = down; the image-down axis is the (back) heading, horizontal.
            cams.append(_cam(eye, GRAVITY + 0.05 * heading, -heading))
    return cams


def _orbit_ring() -> list[Camera]:
    """Hand-held ring around an object, photos upright, slightly looking down."""
    cams = []
    for k in range(12):
        a = 2 * math.pi * k / 12
        eye = np.array([5 * math.cos(a), 5 * math.sin(a), 1.5])
        cams.append(_cam(eye, -eye + np.array([0, 0, 1.5]) * 0.5, GRAVITY))
    return cams


def _level_error(cam: FlyCamera, down: np.ndarray = GRAVITY) -> float:
    return abs(float(np.dot(cam.right, down)))


def test_down_is_found_for_a_nadir_drone_grid() -> None:
    down = scene_down_from_cameras(_nadir_grid())
    assert down is not None
    assert np.dot(down, GRAVITY) > 0.99


def test_down_is_found_for_an_upright_orbit() -> None:
    down = scene_down_from_cameras(_orbit_ring())
    assert down is not None
    assert np.dot(down, GRAVITY) > 0.95


def _rig(cams) -> CameraRig:
    from trainer.frontend.scene import CameraSet
    sets = [CameraSet(label="eval", cameras=tuple((f"c{i}", c) for i, c in enumerate(cams)))]
    return CameraRig(fovy=50.0, render_size=(64, 48), camera_sets=sets)


def test_orbit_from_a_rolled_photo_levels_the_horizon() -> None:
    cams = _orbit_ring()
    # Roll the first photo by 30 degrees: the parked view is tilted ...
    eye, fwd = _view_eye(cams[0]), cams[0].view_matrix[2, :3].astype(np.float64)
    tilted_down = np.cos(math.radians(30)) * GRAVITY + np.sin(math.radians(30)) * np.cross(fwd, GRAVITY)
    cams[0] = _cam(eye, fwd, tilted_down)
    rig = _rig(cams)
    rig.snap_to(0)
    assert _level_error(rig.cam) > 0.3
    # ... and any orbit drag brings the horizon level and keeps it there.
    for dx, dy in ((10, 0), (0, 15), (-40, -20), (90, 60)):
        rig.cam.orbit(dx, dy)
        assert _level_error(rig.cam, rig.cam.world_down) < 1e-6
        assert _level_error(rig.cam) < 0.01    # the rolled photo does not bias it


def test_orbit_keeps_the_pivot_and_the_distance() -> None:
    rig = _rig(_orbit_ring())
    rig.snap_to(3)
    pivot, dist = rig.cam.pivot.copy(), rig.cam.pivot_dist
    for dx, dy in ((30, 0), (0, 20), (-50, -35)):
        rig.cam.orbit(dx, dy)
        np.testing.assert_allclose(rig.cam.pivot, pivot, atol=1e-9)
        assert math.isclose(float(np.linalg.norm(rig.cam.eye - pivot)), dist, rel_tol=1e-9)


def test_orbit_on_a_nadir_view_spins_around_the_vertical() -> None:
    rig = _rig(_nadir_grid())
    rig.snap_to(0)
    rig.cam.orbit(45, 0)          # horizontal drag: turntable yaw about the vertical
    assert _level_error(rig.cam) < 1e-6
    assert np.dot(rig.cam.forward, GRAVITY) > 0.99    # still looking down


def test_look_turns_in_place_and_stays_level() -> None:
    rig = _rig(_orbit_ring())
    rig.snap_to(2)
    eye = rig.cam.eye.copy()
    rig.cam.look(25, -10)
    np.testing.assert_allclose(rig.cam.eye, eye)
    assert _level_error(rig.cam) < 1e-6


def test_pan_moves_parallel_to_the_screen_and_zoom_keeps_the_pivot() -> None:
    cam = FlyCamera(eye=[0.0, 0.0, -5.0])
    cam.pivot_dist = 5.0
    fwd = cam.forward.copy()
    eye = cam.eye.copy()
    cam.pan(20, -10, viewport_h=500, fovy_deg=50)
    assert abs(float(np.dot(cam.eye - eye, fwd))) < 1e-9
    pivot = cam.pivot.copy()
    cam.zoom(2)
    np.testing.assert_allclose(cam.pivot, pivot, atol=1e-9)
    assert cam.pivot_dist < 5.0


def _view_eye(cam: Camera) -> np.ndarray:
    view = cam.view_matrix.astype(np.float64)
    R, t = view[:3, :3], view[:3, 3]
    return -R.T @ t


def _fixed_heading_oblique() -> list[Camera]:
    """A drone grid flown with a fixed heading and the gimbal 35 degrees down.

    The image-down axes all lean the same way, so their mean is tilted by the gimbal
    angle: only the (horizontal) right axes pin gravity down.
    """
    pitch = math.radians(35.0)
    north = np.array([0.0, 1.0, 0.0])
    fwd = math.cos(pitch) * north + math.sin(pitch) * GRAVITY
    cams = []
    for row in range(4):
        for col in range(6):
            cams.append(_cam((col * 3.0, row * 3.0, 40.0), fwd, GRAVITY))
    return cams


def test_down_is_found_for_a_fixed_heading_oblique_flight() -> None:
    down = scene_down_from_cameras(_fixed_heading_oblique())
    assert down is not None
    assert np.dot(down, GRAVITY) > 0.999


def test_look_stays_level_on_an_oblique_flight() -> None:
    rig = _rig(_fixed_heading_oblique())
    rig.snap_to(5)
    for dx, dy in ((40, 0), (0, -25), (-70, 30)):
        rig.cam.look(dx, dy)
        assert _level_error(rig.cam) < 1e-6


class _Viewport:
    x, y, w, h = 0.0, 0.0, 400.0, 300.0


def _ground_rig(height: float = 10.0) -> CameraRig:
    """A camera ``height`` above a flat point-cloud ground, looking straight down."""
    rig = CameraRig(fovy=50.0, render_size=(400, 300))
    g = np.random.default_rng(1).uniform(-50, 50, (40_000, 2))
    rig.set_scene_points(np.column_stack([g, np.zeros(len(g))]))
    rig.cam.set_world_down(GRAVITY)
    rig.cam.set_from_view_matrix(_view((0.0, 0.0, height), GRAVITY, (0.0, -1.0, 0.0)))
    return rig


def test_zoom_and_orbit_aim_at_the_surface() -> None:
    rig = _ground_rig(10.0)
    rig.cam.pivot_dist = 0.001        # e.g. after zooming through a previous pivot
    rig.before_zoom()
    assert abs(rig.cam.pivot_dist - 10.0) < 0.5
    rig.cam.pivot_dist = 123.0
    rig.begin_orbit()
    assert abs(rig.cam.pivot_dist - 10.0) < 0.5


def test_pan_grabs_the_surface_under_the_cursor() -> None:
    """A full-height drag moves the grabbed ground point by one full view height."""
    rig = _ground_rig(10.0)
    rig.cam.pivot_dist = 0.001        # a stale tiny pivot used to make pan crawl
    vp = _Viewport()
    rig.begin_pan(200.0, 150.0, vp)
    assert rig.nav.pan_depth is not None and abs(rig.nav.pan_depth - 10.0) < 0.5
    eye = rig.cam.eye.copy()
    rig.cam.pan(0.0, vp.h, vp.h, rig.fovy, rig.nav.pan_depth)
    view_height = 2.0 * 10.0 * math.tan(math.radians(rig.fovy) / 2)
    assert abs(float(np.linalg.norm(rig.cam.eye - eye)) - view_height) < 0.1 * view_height


def test_picking_without_points_keeps_the_pivot() -> None:
    rig = CameraRig(fovy=50.0, render_size=(64, 48))
    rig.cam.pivot_dist = 7.0
    rig.begin_orbit()
    rig.begin_pan(10.0, 10.0, _Viewport())
    assert rig.cam.pivot_dist == 7.0 and rig.nav.pan_depth is None
