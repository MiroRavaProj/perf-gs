# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Viewer camera: a fly camera with a pivot, plus the rig that parks it on dataset cameras.

Navigation follows photogrammetry tools (Metashape-style): the pivot is the point at the
centre of the screen, ``pivot_dist`` ahead of the eye.

* left drag    - pan (the point under the cursor follows it)
* wheel        - zoom towards / away from the pivot
* right drag   - orbit around the pivot
* ctrl + right - look around on the spot (grab the view and drag it)

Mouse input is accumulated and eased in over a few frames (``smoothing``), so motion stays
fluid even when the GPU renders slower than the mouse reports.

Screen axes: the rasterizer's image y grows with camera +y, so ``up`` (camera +y) points
*down* on screen and ``right`` points right.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np

from trainer.data.dataset import Camera

if TYPE_CHECKING:
    from trainer.frontend.scene import CameraSet


def _build_view_matrix(eye: np.ndarray, forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = forward / np.linalg.norm(forward)
    r = np.cross(up, f)
    r = r / np.linalg.norm(r)
    u = np.cross(f, r)
    M = np.eye(4, dtype=np.float32)
    M[0, :3] = r
    M[1, :3] = u
    M[2, :3] = f
    M[0, 3] = -np.dot(r, eye)
    M[1, 3] = -np.dot(u, eye)
    M[2, 3] = -np.dot(f, eye)
    return M


def _build_proj_matrix(fovy_deg: float, aspect: float,
                       z_near: float = 0.01, z_far: float = 100.0) -> np.ndarray:
    fovy = math.radians(fovy_deg)
    fy = 1.0 / math.tan(fovy * 0.5)
    fx = fy / aspect
    M = np.zeros((4, 4), dtype=np.float32)
    M[0, 0] = fx
    M[1, 1] = fy
    M[2, 2] = z_far / (z_far - z_near)
    M[2, 3] = -z_far * z_near / (z_far - z_near)
    M[3, 2] = 1.0
    return M


def _fovy_from_proj(proj: np.ndarray) -> float | None:
    """Vertical FOV (degrees) from the ``cot(fovy/2)`` (1,1) projection entry, or None if degenerate."""
    m11 = float(proj[1, 1])
    if m11 <= 1e-6:
        return None
    return math.degrees(2.0 * math.atan(1.0 / m11))


def camera_pose(view: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(eye, forward) of a world->camera view matrix."""
    view = np.asarray(view, dtype=np.float64)
    R, t = view[:3, :3], view[:3, 3]
    return -R.T @ t, R[2] / (np.linalg.norm(R[2]) + 1e-12)


def scene_bounds_from_points(means: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Robust (centre, radius) of a point cloud: the 5-95th percentile box ignores stray points."""
    means = np.asarray(means, dtype=np.float64).reshape(-1, 3)
    means = means[np.all(np.isfinite(means), axis=1)]
    if len(means) < 4:
        return None
    if len(means) > 200_000:      # percentiles of a subsample are just as robust and far cheaper
        means = means[:: len(means) // 200_000 + 1]
    lo, hi = np.percentile(means, 5, axis=0), np.percentile(means, 95, axis=0)
    radius = float(np.linalg.norm(hi - lo) * 0.5)
    if not math.isfinite(radius) or radius <= 1e-9:
        return None
    return (lo + hi) * 0.5, radius


def scene_bounds_from_cameras(cameras: Sequence[Camera]) -> tuple[np.ndarray, float] | None:
    """The point the cameras look at (least squares over their optical axes) and its distance.

    Forward-facing captures make the system ill-conditioned; then the centre is placed one
    camera-spread ahead of the mean camera.
    """
    poses = [camera_pose(c.view_matrix) for c in cameras]
    if not poses:
        return None
    eyes = np.array([e for e, _ in poses])
    fwds = np.array([f for _, f in poses])
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for e, f in zip(eyes, fwds):
        P = np.eye(3) - np.outer(f, f)
        A += P
        b += P @ e
    mean_eye = eyes.mean(axis=0)
    spread = float(np.median(np.linalg.norm(eyes - mean_eye, axis=1))) if len(eyes) > 1 else 0.0
    center = None
    if len(eyes) > 2 and np.linalg.cond(A) < 1e4:
        candidate = np.linalg.solve(A, b)
        # The solve must land in front of the cameras, or it is a degenerate fit.
        if float(np.mean(np.einsum("ij,ij->i", candidate - eyes, fwds))) > 0:
            center = candidate
    if center is None:
        mean_fwd = fwds.mean(axis=0)
        mean_fwd /= np.linalg.norm(mean_fwd) + 1e-12
        center = mean_eye + mean_fwd * max(spread, 1.0)
    radius = float(np.median(np.linalg.norm(eyes - center, axis=1))) * 0.6
    if not math.isfinite(radius) or radius <= 1e-9:
        radius = 1.0
    return center, radius


def scene_down_from_cameras(cameras: Sequence[Camera]) -> np.ndarray | None:
    """The scene's gravity direction (world "down"), estimated from the capture cameras.

    The viewer's camera basis has ``up`` pointing screen-DOWN (the COLMAP/OpenCV image y),
    so "down" is the vector the orbit keeps the horizon level against.

    * Hand-held / oblique captures keep their photos upright: the mean image-down axis is it.
    * Nadir drone grids fly back and forth, so those axes cancel out; the cameras then lie on
      a plane whose normal, oriented along the mean viewing direction, points down.
    """
    views = [np.asarray(c.view_matrix, dtype=np.float64)[:3, :3] for c in cameras]
    if not views:
        return None
    rights = np.array([R[0] for R in views])
    downs = np.array([R[1] for R in views])
    fwds = np.array([R[2] for R in views])

    def oriented(v: np.ndarray) -> np.ndarray:
        """Point ``v`` down: photos are upright (image-down) and cameras rarely look up."""
        v = v / (np.linalg.norm(v) + 1e-12)
        votes = float(np.sum(downs @ v)) + 0.5 * float(np.sum(np.clip(fwds @ v, 0.0, None)))
        return v if votes >= 0 else -v

    # Photos are (almost) never rolled, so every camera's right axis is horizontal: gravity
    # is the direction most perpendicular to all of them. A fixed-heading drone flight makes
    # the rights parallel; that leaves a plane of candidates, settled below.
    scatter = rights.T @ rights / len(rights)
    evals, evecs = np.linalg.eigh(scatter)                 # ascending
    if evals[1] > 0.02:
        down = evecs[:, 0]
        # Robust refit: drop the few rolled photos (right axis > ~5 deg off level) and redo.
        for _ in range(2):
            keep = np.abs(rights @ down) < math.sin(math.radians(5.0))
            if np.count_nonzero(keep) < max(3, len(rights) // 2):
                break
            kept = rights[keep]
            e, v = np.linalg.eigh(kept.T @ kept / len(kept))
            if e[1] <= 0.02:
                break
            down = v[:, 0]
        return oriented(down)
    candidates = evecs[:, :2]                              # both perpendicular to the rights
    if len(views) >= 3:
        eyes = np.array([camera_pose(c.view_matrix)[0] for c in cameras])
        centered = eyes - eyes.mean(axis=0)
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        if s[1] > 1e-9 and s[-1] < 0.35 * s[1]:           # flown on a plane: its normal
            normal = candidates @ (candidates.T @ vt[-1])
            if np.linalg.norm(normal) > 0.5:
                return oriented(normal)
    mean_down = candidates @ (candidates.T @ downs.mean(axis=0))
    if np.linalg.norm(mean_down) > 1e-6:
        return oriented(mean_down)
    return oriented(evecs[:, 0])


class FlyCamera:
    """Free camera with a pivot ``pivot_dist`` ahead of the eye (the orbit centre)."""

    def __init__(self, eye=None, yaw=0.0, pitch=0.0, roll=0.0, speed=1.0):
        self.eye = np.array(eye if eye is not None else [0.0, 0.0, -2.0], dtype=np.float64)
        self.speed = speed
        self.sensitivity = 0.2
        self.pivot_dist = 2.0
        self.min_dist = 1e-3
        self._set_basis_from_euler(yaw, pitch, roll)
        # Roll-free mouse-look reference: yaw rotates about it and right stays perpendicular; not world +Y.
        self._ref_up = self._up.copy()
        # The scene's "down" (screen-down convention): orbit and look keep the horizon level
        # against it, even after parking on a rolled dataset photo. None = use the view's own.
        self.world_down: np.ndarray | None = None

    def set_world_down(self, down: np.ndarray | None) -> None:
        """Set the scene's level reference; the next orbit / look levels the horizon to it."""
        if down is None:
            self.world_down = None
            return
        d = np.asarray(down, dtype=np.float64)
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            return
        self.world_down = d / n
        self._ref_up = self.world_down.copy()

    def _set_basis_from_euler(self, yaw: float, pitch: float, roll: float) -> None:
        """Seed the (right, up, forward) basis from Euler angles in the world-up (+Y) convention."""
        yaw_r = math.radians(yaw)
        pitch_r = math.radians(pitch)
        f = np.array([
            math.cos(pitch_r) * math.sin(yaw_r),
            -math.sin(pitch_r),
            math.cos(pitch_r) * math.cos(yaw_r),
        ], dtype=np.float64)
        world_up = np.array([0.0, 1.0, 0.0])
        r0 = np.cross(world_up, f)
        n = np.linalg.norm(r0)
        # Near-vertical forward leaves right ill-defined; fall back to +X so the basis stays finite.
        r0 = r0 / n if n > 1e-8 else np.array([1.0, 0.0, 0.0])
        u0 = np.cross(f, r0)
        a = math.radians(roll)
        self._fwd = f
        self._right = math.cos(a) * r0 + math.sin(a) * u0
        self._up = math.cos(a) * u0 - math.sin(a) * r0
        self._orthonormalize()

    def _orthonormalize(self) -> None:
        """Re-orthonormalize the basis (right x up = forward) from forward + right, removing float drift."""
        f = self._fwd / (np.linalg.norm(self._fwd) + 1e-12)
        r = self._right - f * np.dot(self._right, f)
        r = r / (np.linalg.norm(r) + 1e-12)
        u = np.cross(f, r)          # right x up = forward  ->  up = forward x right
        self._fwd, self._right, self._up = f, r, u

    def _rebuild_from_ref(self) -> None:
        """Rebuild (right, up) from forward, keeping right perpendicular to ``_ref_up`` (all roll lives there)."""
        f = self._fwd / (np.linalg.norm(self._fwd) + 1e-12)
        r = np.cross(self._ref_up, f)
        n = np.linalg.norm(r)
        if n < 1e-6:
            # forward ~parallel to ref_up: keep previous right, projected off f.
            r = self._right - f * np.dot(self._right, f)
            n = np.linalg.norm(r)
            if n < 1e-6:
                r = np.array([1.0, 0.0, 0.0]) - f * float(f[0])
                n = np.linalg.norm(r)
        r = r / (n + 1e-12)
        self._fwd, self._right, self._up = f, r, np.cross(f, r)

    @staticmethod
    def _rotate_about(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
        """Rodrigues rotation of ``v`` about unit ``axis`` by ``angle`` (rad)."""
        c, s = math.cos(angle), math.sin(angle)
        return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)

    @property
    def forward(self) -> np.ndarray:
        return self._fwd

    @property
    def right(self) -> np.ndarray:
        return self._right

    @property
    def up(self) -> np.ndarray:
        return self._up

    @property
    def pivot(self) -> np.ndarray:
        """The orbit centre: the point at the centre of the screen, ``pivot_dist`` ahead."""
        return self.eye + self._fwd * self.pivot_dist

    def roll_by(self, degrees: float) -> None:
        ref = self._rotate_about(self._ref_up, self._fwd, math.radians(degrees))
        self._ref_up = ref / (np.linalg.norm(ref) + 1e-12)
        self._rebuild_from_ref()

    def set_ref_up_to_current(self) -> None:
        """Adopt the current view's roll as the level horizon (it then survives snaps too)."""
        self._ref_up = self._up / (np.linalg.norm(self._up) + 1e-12)
        self.world_down = self._ref_up.copy()

    def move(self, keys: set, dt: float, boost: float = 1.0):
        vel = self.speed * dt * boost
        if "w" in keys:
            self.eye += self._fwd * vel
        if "s" in keys:
            self.eye -= self._fwd * vel
        if "a" in keys:
            self.eye -= self._right * vel
        if "d" in keys:
            self.eye += self._right * vel
        # Q/E translate along the current (roll-aware) up, so they track roll.
        if "q" in keys:
            self.eye += self._up * vel
        if "e" in keys:
            self.eye -= self._up * vel

    def adjust_speed(self, steps: float) -> None:
        if steps:
            self.speed *= 1.25 ** steps
            self.speed = float(max(1e-3, min(self.speed, 1e5)))

    def _turn(self, yaw_deg: float, pitch_deg: float) -> None:
        """Screen-relative yaw (positive = turn right) and pitch (positive = look up)."""
        yaw = math.radians(yaw_deg)
        pitch = math.radians(pitch_deg)
        f = self._rotate_about(self._fwd, self._ref_up, yaw)
        r = np.cross(self._ref_up, f)
        n = np.linalg.norm(r)
        r = r / n if n > 1e-6 else self._right
        f_pitched = self._rotate_about(f, r, pitch)
        # Stop pitch from crossing the ref_up pole (keeps right well-defined).
        if np.linalg.norm(np.cross(self._ref_up, f_pitched)) > math.sin(math.radians(0.5)):
            f = f_pitched
        self._fwd = f
        self._rebuild_from_ref()

    def rotate(self, dx: float, dy: float):
        """Fly mouse-look from a pixel delta: drag-right looks right, drag-up looks up."""
        self._turn(dx * self.sensitivity, -dy * self.sensitivity)

    def look(self, dx_deg: float, dy_deg: float) -> None:
        """Grab the view and drag it: the world follows the cursor while the eye stays put."""
        self._turn(-dx_deg, dy_deg)

    def orbit(self, dx_deg: float, dy_deg: float) -> None:
        """Turntable orbit around the pivot; the scene follows the cursor."""
        pivot = self.pivot
        self._turn(dx_deg, -dy_deg)
        self.eye = pivot - self._fwd * self.pivot_dist

    def world_per_pixel(self, viewport_h: float, fovy_deg: float,
                        depth: float | None = None) -> float:
        """World units per screen pixel at ``depth`` (default: the pivot depth)."""
        z = self.pivot_dist if depth is None else depth
        return (2.0 * z * math.tan(math.radians(fovy_deg) * 0.5)
                / max(1.0, float(viewport_h)))

    def pan(self, dx_px: float, dy_px: float, viewport_h: float, fovy_deg: float,
            depth: float | None = None) -> None:
        """Translate parallel to the screen so the point grabbed at ``depth`` follows the cursor."""
        wpp = self.world_per_pixel(viewport_h, fovy_deg, depth)
        # ``up`` is screen-down, so dragging down moves the eye along -up (screen-up).
        self.eye += (-self._right * dx_px - self._up * dy_px) * wpp

    def zoom(self, steps: float, factor: float = 0.85) -> None:
        """Dolly towards (steps > 0) or away from the pivot; pushes through it when very close."""
        if not steps:
            return
        pivot = self.pivot
        new = self.pivot_dist * factor ** steps
        if new < self.min_dist:
            # Dolly through: keep a minimum orbit radius and carry the pivot forward.
            self.eye += self._fwd * max(0.0, self.pivot_dist - new)
            self.pivot_dist = self.min_dist
            return
        self.pivot_dist = float(min(new, 1e6))
        self.eye = pivot - self._fwd * self.pivot_dist

    def look_at(self, target: np.ndarray, distance: float | None = None) -> None:
        """Aim at ``target`` (keeping the roll reference); optionally place the eye ``distance`` away."""
        target = np.asarray(target, dtype=np.float64)
        if distance is not None:
            self.eye = target - self._fwd * float(distance)
        d = target - self.eye
        n = float(np.linalg.norm(d))
        if n < 1e-9:
            return
        self._fwd = d / n
        self.pivot_dist = n
        self._rebuild_from_ref()

    def set_from_view_matrix(self, view: np.ndarray) -> None:
        view = np.asarray(view, dtype=np.float64)
        R = view[:3, :3]
        t = view[:3, 3]
        self.eye = (-R.T @ t).astype(np.float64)
        self._right = R[0].astype(np.float64)
        self._up = R[1].astype(np.float64)
        self._fwd = R[2].astype(np.float64)
        self._orthonormalize()
        # Keep the scene's level reference: the parked photo may be rolled, but orbiting
        # away from it must keep the horizon level.
        self._ref_up = self.world_down.copy() if self.world_down is not None else self._up.copy()

    def view_matrix(self) -> np.ndarray:
        return _build_view_matrix(
            self.eye.astype(np.float32),
            self._fwd.astype(np.float32),
            self._up.astype(np.float32),
        )

    def get_camera(self, width: int, height: int, fovy: float = 45.0,
                   aspect: float | None = None, z_near: float = 0.01,
                   z_far: float = 100.0) -> Camera:
        proj = _build_proj_matrix(fovy, aspect if aspect is not None else width / height,
                                  z_near=z_near, z_far=z_far)
        return Camera(view_matrix=self.view_matrix(), proj_matrix=proj, image_size=(width, height))


#: Key tags whose motion drops the "parked on a dataset camera" state.
MOVE_TAGS = frozenset({"w", "a", "s", "d", "q", "e", "r", "t"})
ROLL_SPEED_DEG_S = 60.0
PICK_POINTS = 200_000       # point-cloud sample used to find the surface under the cursor

# Navigation modes (what the current mouse drag does).
NAV_NONE = ""
NAV_PAN = "pan"
NAV_ORBIT = "orbit"
NAV_LOOK = "look"


class Navigation:
    """Pending mouse navigation, eased into the camera over a few frames.

    Events only accumulate here (cheap), and :meth:`apply` consumes a frame-rate independent
    fraction each frame: smoothing without lag build-up, whatever the render rate.
    """

    EPS_PX = 0.02
    EPS_ZOOM = 1e-4

    def __init__(self) -> None:
        self.orbit_deg_per_px = 0.25
        self.look_deg_per_px = 0.12
        self.zoom_factor = 0.85         # pivot distance per wheel notch
        self.smoothing = 0.5            # 0 = immediate, 1 = very soft (~120 ms)
        self.invert_zoom = False
        # Depth of the point grabbed by the current pan (None = the pivot depth).
        self.pan_depth: float | None = None
        self._orbit = np.zeros(2)
        self._look = np.zeros(2)
        self._pan = np.zeros(2)
        self._zoom = 0.0

    def add(self, mode: str, dx: float, dy: float) -> None:
        """Queue a drag delta (pixels) for ``mode``."""
        if mode == NAV_ORBIT:
            self._orbit += (dx, dy)
        elif mode == NAV_LOOK:
            self._look += (dx, dy)
        elif mode == NAV_PAN:
            self._pan += (dx, dy)

    def add_zoom(self, steps: float) -> None:
        self._zoom += -steps if self.invert_zoom else steps

    def clear(self) -> None:
        self._orbit[:] = 0.0
        self._look[:] = 0.0
        self._pan[:] = 0.0
        self._zoom = 0.0

    @property
    def pending(self) -> bool:
        return bool(np.any(np.abs(self._orbit) > self.EPS_PX) or np.any(np.abs(self._look) > self.EPS_PX)
                    or np.any(np.abs(self._pan) > self.EPS_PX) or abs(self._zoom) > self.EPS_ZOOM)

    def _fraction(self, dt: float) -> float:
        tau = 0.12 * max(0.0, min(1.0, self.smoothing))
        if tau <= 1e-4:
            return 1.0
        return 1.0 - math.exp(-max(dt, 0.0) / tau)

    def apply(self, cam: FlyCamera, dt: float, *, viewport_h: float, fovy: float) -> bool:
        """Advance the camera by this frame's share of the pending motion; True if it moved."""
        if not self.pending:
            self.clear()
            return False
        k = self._fraction(dt)
        moved = False
        if np.any(self._orbit):
            step, self._orbit = self._orbit * k, self._orbit * (1.0 - k)
            cam.orbit(step[0] * self.orbit_deg_per_px, step[1] * self.orbit_deg_per_px)
            moved = True
        if np.any(self._look):
            step, self._look = self._look * k, self._look * (1.0 - k)
            cam.look(step[0] * self.look_deg_per_px, step[1] * self.look_deg_per_px)
            moved = True
        if np.any(self._pan):
            step, self._pan = self._pan * k, self._pan * (1.0 - k)
            cam.pan(step[0], step[1], viewport_h, fovy, self.pan_depth)
            moved = True
        if self._zoom:
            step = self._zoom * k
            self._zoom -= step
            cam.zoom(step, self.zoom_factor)
            moved = True
        if not self.pending:
            self.clear()
        return moved


class CameraRig:
    """The fly camera, the dataset camera sets it can park on, and the scene bounds it frames."""

    def __init__(self, *, fovy: float, render_size: tuple[int, int],
                 camera_sets: Sequence[CameraSet] = (),
                 on_change: Callable[[], None] | None = None) -> None:
        self.cam = FlyCamera()
        self.nav = Navigation()
        self.fovy = float(fovy)
        self.default_fovy = float(fovy)
        self._render_size = render_size
        self.sets: tuple[CameraSet, ...] = tuple(camera_sets)
        self.set_index = 0              # the set the dropdown and C/V cycle through
        self.index = -1                 # -1 == free-fly
        self.exact: Camera | None = None  # rendered verbatim while parked
        self.center: np.ndarray | None = None
        self.radius: float = 1.0
        self._bounds_from_points = False
        self._pick: np.ndarray | None = None     # point-cloud sample for depth picking
        # Parked + training re-renders only on demand, so an unannounced snap would leave the old camera up.
        self._on_change = on_change or (lambda: None)
        if self.sets:
            self._bounds_from_sets()
            self._level_from_sets()

    def _level_from_sets(self) -> None:
        """Orbit around the scene's real vertical, not the (possibly rolled) photo's."""
        cams = [c for s in self.sets for _, c in s.cameras]
        down = scene_down_from_cameras(cams) if cams else None
        if down is not None:
            self.cam.set_world_down(down)

    # ---- camera sets -------------------------------------------------------------------------

    @property
    def cameras(self) -> Sequence[tuple[str, Camera]]:
        return self.sets[self.set_index].cameras if self.sets else ()

    @property
    def set_label(self) -> str:
        return self.sets[self.set_index].label if self.sets else ""

    def set_names(self) -> list[str]:
        return [f"{s.label}  ({len(s.cameras)})" for s in self.sets]

    def select_set(self, set_index: int) -> None:
        """List another set; the view stays where it is, in free-fly."""
        if set_index != self.set_index:
            self.set_index = set_index
            self.snap_to(-1)

    def names(self) -> list[str]:
        return ["Free-fly"] + [f"{i + 1:02d}  {name}"
                               for i, (name, _) in enumerate(self.cameras)]

    def selection(self) -> int:
        """Dropdown index: 0 == free-fly, k == camera k-1 of the listed set."""
        return self.index + 1

    def label(self) -> str:
        if self.index < 0 or not self.cameras:
            return "free-fly"
        name, _ = self.cameras[self.index]
        exact = "exact proj" if self.exact is not None else "fly proj"
        return (f"{self.set_label} cam {self.index + 1}/{len(self.cameras)}  "
                f"{name}  ({exact})")

    def set_camera_sets(self, camera_sets: Sequence[CameraSet], snap: bool = False) -> None:
        """Replace the sets, keeping the chosen one listed."""
        self.sets = tuple(camera_sets)
        self.set_index = min(self.set_index, max(len(self.sets) - 1, 0))
        if not self._bounds_from_points:
            self._bounds_from_sets()
        self._level_from_sets()
        self.snap_to(0 if snap and self.cameras else -1)

    def snap_to(self, index: int) -> None:
        """Park on camera ``index`` of the listed set (-1 => free-fly)."""
        self.nav.clear()
        if index < 0 or not self.cameras:
            self.index, self.exact = -1, None
            self._on_change()
            return
        index %= len(self.cameras)
        name, target = self.cameras[index]
        self.cam.set_from_view_matrix(target.view_matrix)  # navigation continues here
        fovy = _fovy_from_proj(target.proj_matrix)
        if fovy is not None:
            self.fovy = fovy
        self._pivot_from_bounds()
        self.index = index
        self.exact = (target if tuple(target.image_size) == self._render_size
                      else None)
        self._on_change()
        print(f"[Viewer] snapped to {self.set_label} cam {index + 1}/{len(self.cameras)} "
              f"({name}), exact_proj={self.exact is not None}, "
              f"fovy={self.fovy:.1f} deg")

    def step(self, delta: int) -> None:
        if not self.cameras:
            print("[Viewer] no cameras in the listed set to snap to")
            return
        self.snap_to((self.index + delta) % len(self.cameras))

    def leave(self) -> None:
        """Manual navigation drops the parked state (keeps the current pose)."""
        if self.index != -1:
            self.snap_to(-1)

    def current_name(self) -> str:
        if self.index < 0 or not self.cameras:
            return "(free-fly)"
        return self.cameras[self.index][0]

    # ---- scene bounds ------------------------------------------------------------------------

    def set_render_size(self, size: tuple[int, int]) -> None:
        self._render_size = tuple(size)

    def set_scene_points(self, means: np.ndarray) -> None:
        """Bounds from a point cloud (preferred over the camera estimate)."""
        bounds = scene_bounds_from_points(means)
        if bounds is not None:
            self._bounds_from_points = True
            self._apply_bounds(*bounds)
        pts = np.asarray(means, dtype=np.float32).reshape(-1, 3)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) > PICK_POINTS:
            pts = pts[np.random.default_rng(0).choice(len(pts), PICK_POINTS, replace=False)]
        self._pick = pts if len(pts) else None

    def clear_bounds(self) -> None:
        self.center, self.radius, self._bounds_from_points = None, 1.0, False
        self._pick = None

    # ---- depth picking (Metashape-style: navigate around what is under the cursor) -------------

    def ray(self, px: float, py: float, viewport) -> np.ndarray:
        """Unit world ray through viewport pixel (px, py) of the free camera."""
        w, h = max(1.0, float(viewport.w)), max(1.0, float(viewport.h))
        nx = 2.0 * (px - viewport.x) / w - 1.0
        ny = 2.0 * (py - viewport.y) / h - 1.0
        tan_half = math.tan(math.radians(self.fovy) * 0.5)
        cam = self.cam
        # ``up`` is screen-down, matching py growing downwards.
        d = cam.forward + cam.right * (nx * tan_half * w / h) + cam.up * (ny * tan_half)
        return d / (np.linalg.norm(d) + 1e-12)

    def surface_distance(self, direction: np.ndarray) -> float | None:
        """Distance along ``direction`` from the eye to the scene's front surface, if any."""
        pts = self._pick
        if pts is None:
            return None
        eye = self.cam.eye
        # float64 offsets: survey scenes live millions of units from the origin.
        v = pts.astype(np.float64) - eye
        t = v @ direction
        near = max(self.cam.min_dist, 1e-6)
        perp2 = np.einsum("ij,ij->i", v, v) - t * t
        for cone_deg in (0.75, 2.0, 5.0):
            tan_c = math.tan(math.radians(cone_deg))
            hit = (t > near) & (perp2 < (t * tan_c) ** 2)
            if np.count_nonzero(hit) >= 3:
                # The near side of the hits: the visible surface, robust to a few strays.
                return float(np.percentile(t[hit], 15))
        return None

    def begin_orbit(self) -> None:
        """Orbit around the surface at the screen centre (not a fixed depth)."""
        depth = self.surface_distance(self.cam.forward)
        if depth is not None:
            self.cam.pivot_dist = max(self.cam.min_dist, depth)

    def begin_pan(self, px: float, py: float, viewport) -> None:
        """Pan at the depth of the point under the cursor, so that point sticks to it."""
        direction = self.ray(px, py, viewport)
        dist = self.surface_distance(direction)
        if dist is None:
            dist = self.surface_distance(self.cam.forward)
        if dist is None:
            self.nav.pan_depth = None
            return
        self.nav.pan_depth = max(self.cam.min_dist, dist * float(np.dot(direction, self.cam.forward)))

    def before_zoom(self) -> None:
        """Zoom towards the surface at the screen centre: re-aim the pivot onto it first."""
        if abs(self.nav._zoom) > Navigation.EPS_ZOOM:     # mid-gesture: keep the target
            return
        self.begin_orbit()

    def _bounds_from_sets(self) -> None:
        cams = [c for s in self.sets for _, c in s.cameras]
        bounds = scene_bounds_from_cameras(cams) if cams else None
        if bounds is not None:
            self._apply_bounds(*bounds)

    def _apply_bounds(self, center: np.ndarray, radius: float) -> None:
        self.center = np.asarray(center, dtype=np.float64)
        self.radius = float(radius)
        self.cam.min_dist = max(1e-4, self.radius * 1e-3)
        self.cam.speed = max(1e-3, self.radius * 0.6)
        self._pivot_from_bounds()

    def _pivot_from_bounds(self) -> None:
        """Pivot at the scene centre's depth along the view (or a scene radius ahead)."""
        if self.center is None:
            return
        depth = float(np.dot(self.center - self.cam.eye, self.cam.forward))
        self.cam.pivot_dist = depth if depth > 0.05 * self.radius else self.radius

    def frame_scene(self) -> None:
        """Fit the scene bounds in view, looking at their centre from the current direction."""
        if self.center is None:
            return
        self.nav.clear()
        half = math.radians(max(5.0, self.fovy)) * 0.5
        dist = self.radius / math.sin(half) * 0.9
        self.cam.look_at(self.center, distance=dist)
        self.leave()
        self._on_change()

    def focus_center(self) -> None:
        """Aim at the scene centre without moving the eye, so it becomes the orbit pivot."""
        if self.center is None:
            return
        self.nav.clear()
        self.cam.look_at(self.center)
        self.leave()
        self._on_change()

    def reset_view(self) -> None:
        """The first dataset camera if there is one, otherwise the framed scene."""
        self.fovy = self.default_fovy
        if self.cameras:
            self.snap_to(0)
        else:
            self.frame_scene()

    # ---- per-frame ---------------------------------------------------------------------------

    def advance(self, held: set[str], dt: float, *, viewport_h: float = 540.0,
                boost: float = 1.0) -> bool:
        """Apply one frame of held-key motion and eased mouse navigation; True if the pose changed."""
        self.cam.move(held, dt, boost=boost)
        if "r" in held:
            self.cam.roll_by(+ROLL_SPEED_DEG_S * dt)
        if "t" in held:
            self.cam.roll_by(-ROLL_SPEED_DEG_S * dt)
        moved = bool(held & MOVE_TAGS)
        if self.nav.apply(self.cam, dt, viewport_h=viewport_h, fovy=self.fovy):
            moved = True
        if moved:
            self.leave()
        return moved

    def clip_planes(self) -> tuple[float, float]:
        """Near/far that keep the scene in range at any zoom (the fixed 0.01..100 clipped big scenes)."""
        if self.center is None:
            return 0.01, 100.0
        dist = float(np.linalg.norm(self.center - self.cam.eye))
        far = max(100.0, (dist + self.radius) * 20.0)
        near = max(1e-4, min(0.01, self.cam.pivot_dist * 0.01))
        return near, far

    def camera(self, width: int, height: int, aspect: float) -> Camera:
        if self.exact is not None and tuple(self.exact.image_size) == (width, height):
            return self.exact
        near, far = self.clip_planes()
        return self.cam.get_camera(width, height, self.fovy, aspect=aspect,
                                   z_near=near, z_far=far)
