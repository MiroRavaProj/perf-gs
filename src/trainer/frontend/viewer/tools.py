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
