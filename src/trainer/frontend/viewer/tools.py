# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Viewer scene tools: the clip box, camera fly-to animations and saved-view poses."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from trainer.frontend.viewer.measure import plane_basis


@dataclass
class ClipBox:
    """An upright box (yawed about the vertical) outside which splats are hidden.

    Use it to slice roofs off a building, isolate a site from a city-scale model, or crop
    floaters; :meth:`mask` applies the same test to an export.
    """

    enabled: bool = False
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    half: np.ndarray = field(default_factory=lambda: np.ones(3))   # (along a, along b, vertical)
    yaw_deg: float = 0.0
    export_crop: bool = False

    def axes(self, up) -> np.ndarray:
        """Rows: the box's two horizontal axes and the vertical."""
        a, b = plane_basis(up)
        t = math.radians(self.yaw_deg)
        ra = math.cos(t) * a + math.sin(t) * b
        rb = np.cross(np.asarray(up, dtype=np.float64) / np.linalg.norm(up), ra)
        return np.stack([ra, rb, np.asarray(up, dtype=np.float64) / np.linalg.norm(up)])

    def raster(self, up):
        """The rasterizer's ``clip_box`` tuple, or None when off."""
        if not self.enabled:
            return None
        return (np.asarray(self.center, dtype=np.float64), self.axes(up),
                np.maximum(np.asarray(self.half, dtype=np.float64), 1e-6))

    def mask(self, points: np.ndarray, up) -> np.ndarray:
        local = (np.asarray(points, dtype=np.float64) - self.center) @ self.axes(up).T
        return np.all(np.abs(local) <= self.half, axis=1)

    def fit(self, points: np.ndarray, up, lo: float = 1.0, hi: float = 99.0) -> bool:
        """Fit the box to the bulk of ``points`` (percentiles ignore stray floaters)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(pts) < 4:
            return False
        if len(pts) > 500_000:
            pts = pts[:: len(pts) // 500_000 + 1]
        axes = self.axes(up)
        local = pts @ axes.T
        a, b = np.percentile(local, lo, axis=0), np.percentile(local, hi, axis=0)
        self.center = ((a + b) * 0.5) @ axes
        self.half = np.maximum((b - a) * 0.5, 1e-3)
        return True

    def to_json(self) -> dict:
        return {"enabled": self.enabled, "center": [float(v) for v in self.center],
                "half": [float(v) for v in self.half], "yaw_deg": float(self.yaw_deg),
                "export_crop": self.export_crop}

    def load_json(self, data: dict | None) -> None:
        data = data or {}
        self.enabled = bool(data.get("enabled", False))
        self.center = np.asarray(data.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)[:3]
        self.half = np.asarray(data.get("half", (1.0, 1.0, 1.0)), dtype=np.float64)[:3]
        self.yaw_deg = float(data.get("yaw_deg", 0.0))
        self.export_crop = bool(data.get("export_crop", False))


def _smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.9995:
        v = a + (b - a) * t
    else:
        theta = math.acos(dot) * t
        rel = b - a * dot
        rel /= np.linalg.norm(rel) + 1e-12
        v = a * math.cos(theta) + rel * math.sin(theta)
    return v / (np.linalg.norm(v) + 1e-12)


def view_matrix(eye, forward, up) -> np.ndarray:
    """World->camera matrix of a pose (``up`` is the camera's +y, screen-down)."""
    f = np.asarray(forward, dtype=np.float64)
    f = f / np.linalg.norm(f)
    u0 = np.asarray(up, dtype=np.float64)
    r = np.cross(u0, f)
    r /= np.linalg.norm(r) + 1e-12
    u = np.cross(f, r)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = r, u, f
    eye = np.asarray(eye, dtype=np.float64)
    M[0, 3], M[1, 3], M[2, 3] = -r @ eye, -u @ eye, -f @ eye
    return M


class FlyTo:
    """A smooth camera move between two poses (saved views, minimap jumps)."""

    def __init__(self, start: tuple, end: tuple, duration: float = 0.9) -> None:
        self.start = tuple(np.asarray(v, dtype=np.float64) for v in start[:3])
        self.end = tuple(np.asarray(v, dtype=np.float64) for v in end[:3])
        self.pivot = (float(start[3]), float(end[3]))
        self.duration = max(1e-3, float(duration))
        self.t = 0.0

    @property
    def done(self) -> bool:
        return self.t >= self.duration

    def step(self, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Advance; the pose (eye, forward, up, pivot distance) for this frame."""
        self.t = min(self.duration, self.t + max(0.0, dt))
        k = _smooth(self.t / self.duration)
        eye = self.start[0] + (self.end[0] - self.start[0]) * k
        fwd = _slerp(self.start[1], self.end[1], k)
        up = _slerp(self.start[2], self.end[2], k)
        pivot = self.pivot[0] + (self.pivot[1] - self.pivot[0]) * k
        return eye, fwd, up, pivot


# ---- interactive clip-box editing (3D view and minimap) ------------------------------------------

MOVE = "move"            # drag in the horizontal plane (Shift: vertically)
ROTATE = "rotate"        # yaw about the vertical through the centre
FACE = "face"            # one face (axis k, side s): the opposite face stays put
CORNER = "corner"        # a horizontal corner (signs sa, sb): two faces at once (minimap)
MIN_HALF = 1e-3


@dataclass(frozen=True)
class Handle:
    kind: str
    axis: int = -1
    side: int = 0
    signs: tuple[int, int] = (0, 0)

    @property
    def key(self) -> str:
        return f"{self.kind}{self.axis}{self.side}{self.signs}"


def _ray_plane(origin, direction, point, normal) -> np.ndarray | None:
    denom = float(np.dot(direction, normal))
    if abs(denom) < 1e-9:
        return None
    t = float(np.dot(np.asarray(point) - origin, normal)) / denom
    if t <= 0:
        return None
    return np.asarray(origin) + np.asarray(direction) * t


def _line_param(origin, direction, point, axis) -> float | None:
    """Parameter along the line ``point + axis * s`` closest to the ray (None if parallel)."""
    d = np.asarray(direction, dtype=np.float64)
    w0 = np.asarray(point, dtype=np.float64) - np.asarray(origin, dtype=np.float64)
    a, b, c = float(axis @ axis), float(axis @ d), float(d @ d)
    dd, e = float(axis @ w0), float(d @ w0)
    den = a * c - b * b
    if abs(den) < 1e-9 * a * c:
        return None
    return (b * e - c * dd) / den


class ClipGizmo:
    """Handles on the clip box: grab one, drag the mouse ray, the box follows.

    Handles: the centre (move; Shift moves vertically), a knob beyond the +a face (rotate;
    Ctrl snaps to 15 deg), and the six face centres (resize, keeping the opposite face fixed).
    The minimap adds the four horizontal corners. All in the local scene frame; ``up`` is the
    world vertical the box stands on.
    """

    def __init__(self, clip: ClipBox) -> None:
        self.clip = clip
        self.active: Handle | None = None
        self.hover: Handle | None = None
        self._start: dict | None = None

    # -- handle positions ---------------------------------------------------------------------

    def positions(self, up, *, corners: bool = False) -> list[tuple[Handle, np.ndarray]]:
        c = np.asarray(self.clip.center, dtype=np.float64)
        h = np.asarray(self.clip.half, dtype=np.float64)
        ax = self.clip.axes(up)
        out = [(Handle(MOVE), c)]
        for k in range(3):
            for s in (-1, 1):
                out.append((Handle(FACE, k, s), c + ax[k] * s * h[k]))
        out.append((Handle(ROTATE), self.rotate_knob(up)))
        if corners:
            for sa in (-1, 1):
                for sb in (-1, 1):
                    out.append((Handle(CORNER, signs=(sa, sb)), c + ax[0] * sa * h[0] + ax[1] * sb * h[1]))
        return out

    def rotate_knob(self, up) -> np.ndarray:
        ax = self.clip.axes(up)
        h = np.asarray(self.clip.half, dtype=np.float64)
        reach = h[0] + max(0.25 * float(max(h[0], h[1])), 1e-3)
        return np.asarray(self.clip.center, dtype=np.float64) + ax[0] * reach + ax[2] * h[2]

    def hit(self, screen: list[tuple[Handle, tuple[float, float] | None]], x: float, y: float,
            radius: float) -> Handle | None:
        """The handle under (x, y): nearest within ``radius`` px; faces win over the centre."""
        best, best_d = None, radius * radius
        for handle, p in screen:
            if p is None:
                continue
            d = (p[0] - x) ** 2 + (p[1] - y) ** 2
            bias = 0.0 if handle.kind != MOVE else radius * radius * 0.25
            if d + bias <= best_d:
                best, best_d = handle, d + bias
        return best

    # -- dragging ------------------------------------------------------------------------------

    def begin(self, handle: Handle, origin, direction, up) -> bool:
        up = np.asarray(up, dtype=np.float64) / np.linalg.norm(up)
        c = np.asarray(self.clip.center, dtype=np.float64).copy()
        start = {"center": c, "half": np.asarray(self.clip.half, dtype=np.float64).copy(),
                 "yaw": float(self.clip.yaw_deg), "axes": self.clip.axes(up), "up": up}
        anchor = self._anchor(handle, origin, direction, start)
        if anchor is None and handle.kind != MOVE:
            return False
        start["mode"] = "h"
        start["anchor"] = anchor
        self._start, self.active = start, handle
        return True

    def drag(self, origin, direction, *, vertical: bool = False, snap: bool = False) -> bool:
        if self.active is None or self._start is None:
            return False
        s, h = self._start, self.active
        clip = self.clip
        if h.kind == MOVE:
            mode = "v" if vertical else "h"
            if s.get("mode") != mode:
                # Switching Shift mid-drag: continue from where the box is now.
                s["mode"], s["center"], s["anchor"] = mode, np.asarray(clip.center, dtype=np.float64).copy(), None
            if vertical:
                t = _line_param(origin, direction, s["center"], s["up"])
                if t is None:
                    return False
                if s["anchor"] is None:
                    s["anchor"] = t
                clip.center = s["center"] + s["up"] * (t - s["anchor"])
                return True
            p = _ray_plane(origin, direction, s["center"], s["up"])
            if p is None:
                return False
            if s["anchor"] is None:
                s["anchor"] = p
            clip.center = s["center"] + (p - s["anchor"])
            return True
        if h.kind == ROTATE:
            angle = self._angle(origin, direction, s)
            if angle is None:
                return False
            yaw = s["yaw"] + math.degrees(angle - s["anchor"])
            if snap:
                yaw = round(yaw / 15.0) * 15.0
            clip.yaw_deg = float((yaw + 180.0) % 360.0 - 180.0)
            return True
        if h.kind == FACE:
            t = self._face_param(h.axis, origin, direction, s)
            if t is None:
                return False
            self._resize_axis(h.axis, h.side, t - s["anchor"])
            return True
        if h.kind == CORNER:
            p = _ray_plane(origin, direction, s["center"], s["up"])
            if p is None:
                return False
            delta = p - s["anchor"]
            for k, sign in ((0, h.signs[0]), (1, h.signs[1])):
                self._resize_axis(k, sign, float(delta @ s["axes"][k]))
            return True
        return False

    def end(self) -> None:
        self.active, self._start = None, None

    # -- internals -----------------------------------------------------------------------------

    def _anchor(self, handle: Handle, origin, direction, s):
        if handle.kind in (MOVE, CORNER):
            return _ray_plane(origin, direction, s["center"], s["up"])
        if handle.kind == ROTATE:
            return self._angle(origin, direction, s)
        if handle.kind == FACE:
            return self._face_param(handle.axis, origin, direction, s)
        return None

    def _face_param(self, k: int, origin, direction, s) -> float | None:
        axis = s["axes"][k]
        if k < 2:
            # Horizontal faces: drag on the horizontal plane through the centre, robust when
            # looking straight down (the axis line and the ray are nearly perpendicular then).
            p = _ray_plane(origin, direction, s["center"], s["up"])
            if p is not None:
                return float((p - s["center"]) @ axis)
        return _line_param(origin, direction, s["center"], axis)

    def _angle(self, origin, direction, s) -> float | None:
        p = _ray_plane(origin, direction, s["center"], s["up"])
        if p is None:
            return None
        a, b = plane_basis(s["up"])
        d = p - s["center"]
        return math.atan2(float(d @ b), float(d @ a))

    def _resize_axis(self, k: int, side: int, delta: float) -> None:
        """Move face (k, side) by ``delta`` along axis k from the drag start; opposite face fixed."""
        s = self._start
        c0 = float(s["center"] @ s["axes"][k])
        h0 = float(s["half"][k])
        moving = c0 + side * h0 + delta
        fixed = c0 - side * h0
        if side > 0:
            moving = max(moving, fixed + 2 * MIN_HALF)
        else:
            moving = min(moving, fixed - 2 * MIN_HALF)
        new_c = (moving + fixed) * 0.5
        half = np.asarray(self.clip.half, dtype=np.float64).copy()
        half[k] = abs(moving - fixed) * 0.5
        self.clip.half = half
        centre = np.asarray(self.clip.center, dtype=np.float64)
        self.clip.center = centre + s["axes"][k] * (new_c - float(centre @ s["axes"][k]))
