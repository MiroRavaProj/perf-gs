# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Measurements on the reconstructed model: points, distances, polylines, areas and heights.

Points live in the model's local (recentred) frame; :class:`~trainer.frontend.geo.Georef`
turns them into world coordinates. Vertical is the scene's "up" (Z for a projected CRS, the
cameras' gravity estimate otherwise), so heights, slopes and plan areas mean what a surveyor
expects. Lengths are in metres when the scene is georeferenced or calibrated
(:attr:`MeasureSet.scale`), otherwise in scene units.

Pure numpy, no GPU: picking intersects the view ray with the model's splat centres.
"""
from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field

import numpy as np

from trainer.frontend.geo import Georef

POINT = "point"
DISTANCE = "distance"
POLYLINE = "polyline"
AREA = "area"
HEIGHT = "height"
KINDS = (POINT, DISTANCE, POLYLINE, AREA, HEIGHT)
LABELS = {POINT: "Point / note", DISTANCE: "Distance", POLYLINE: "Polyline",
          AREA: "Area", HEIGHT: "Height difference"}
#: Points that complete a measurement by themselves (None = finished by the user).
FIXED_POINTS = {POINT: 1, DISTANCE: 2, HEIGHT: 2, POLYLINE: None, AREA: None}
MIN_POINTS = {POINT: 1, DISTANCE: 2, HEIGHT: 2, POLYLINE: 2, AREA: 3}

#: Distinct, readable colours (RGB 0..1) cycled per measurement.
PALETTE = ((1.00, 0.76, 0.18), (0.35, 0.80, 1.00), (0.55, 0.95, 0.45), (1.00, 0.45, 0.55),
           (0.80, 0.60, 1.00), (1.00, 0.62, 0.30))


@dataclass
class Measurement:
    kind: str
    points: list[tuple[float, float, float]] = field(default_factory=list)
    label: str = ""
    ident: int = 0
    visible: bool = True

    @property
    def complete(self) -> bool:
        fixed = FIXED_POINTS[self.kind]
        return len(self.points) >= (fixed if fixed is not None else MIN_POINTS[self.kind])

    @property
    def color(self) -> tuple[float, float, float]:
        return PALETTE[self.ident % len(PALETTE)]

    def array(self) -> np.ndarray:
        return np.asarray(self.points, dtype=np.float64).reshape(-1, 3)

    def to_json(self) -> dict:
        return {"kind": self.kind, "label": self.label, "id": self.ident,
                "visible": self.visible, "points": [list(map(float, p)) for p in self.points]}

    @classmethod
    def from_json(cls, data: dict) -> Measurement:
        kind = str(data.get("kind", POINT))
        if kind not in KINDS:
            raise ValueError(f"unknown measurement kind {kind!r}")
        pts = [tuple(float(c) for c in p[:3]) for p in data.get("points", [])]
        return cls(kind=kind, points=pts, label=str(data.get("label", "")),
                   ident=int(data.get("id", 0)), visible=bool(data.get("visible", True)))


# ---- geometry --------------------------------------------------------------------------------

def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-300)


def plane_basis(up) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal horizontal axes for the plane normal to ``up``."""
    up = _unit(up)
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    a = _unit(ref - up * np.dot(ref, up))
    return a, np.cross(up, a)


def polygon_area_3d(pts: np.ndarray) -> float:
    """Area of a (near-)planar polygon in 3D (Newell's method)."""
    if len(pts) < 3:
        return 0.0
    c = pts.mean(axis=0)
    q = pts - c
    total = np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
    return 0.5 * float(np.linalg.norm(total))


def plan_area(pts: np.ndarray, up) -> float:
    """Area of the polygon projected on the horizontal plane (shoelace)."""
    if len(pts) < 3:
        return 0.0
    a, b = plane_basis(up)
    x, y = pts @ a, pts @ b
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def metrics(m: Measurement, up, scale: float = 1.0) -> dict[str, float]:
    """Numbers of one measurement, lengths x ``scale`` and areas x ``scale**2``."""
    pts = m.array()
    up = _unit(up)
    out: dict[str, float] = {}
    if len(pts) == 0:
        return out
    if m.kind == POINT:
        return out
    seg = np.diff(pts, axis=0)
    if len(seg):
        dz = seg @ up
        horiz = np.sqrt(np.maximum(np.einsum("ij,ij->i", seg, seg) - dz * dz, 0.0))
        length = np.linalg.norm(seg, axis=1)
    if m.kind == DISTANCE and len(pts) >= 2:
        d, h, z = float(length[0]), float(horiz[0]), float(dz[0])
        out.update(length=d * scale, horizontal=h * scale, vertical=z * scale,
                   slope_deg=math.degrees(math.atan2(abs(z), h)) if d > 0 else 0.0)
    elif m.kind == HEIGHT and len(pts) >= 2:
        out.update(vertical=float(dz[0]) * scale, horizontal=float(horiz[0]) * scale)
    elif m.kind == POLYLINE and len(pts) >= 2:
        out.update(length=float(length.sum()) * scale, horizontal=float(horiz.sum()) * scale,
                   rise=float(dz.sum()) * scale)
    elif m.kind == AREA and len(pts) >= 2:
        closing = pts[0] - pts[-1]
        perimeter = float(length.sum() + np.linalg.norm(closing))
        out.update(perimeter=perimeter * scale)
        if len(pts) >= 3:
            out.update(area=polygon_area_3d(pts) * scale ** 2,
                       plan_area=plan_area(pts, up) * scale ** 2)
    return out


def format_length(v: float, unit: str) -> str:
    a = abs(v)
    if unit == "m":
        if a >= 1000.0:
            return f"{v / 1000.0:,.3f} km"
        if a < 1.0:
            return f"{v * 100.0:.1f} cm"
        return f"{v:,.2f} m"
    return f"{v:,.3f} {unit}"


def format_area(v: float, unit: str) -> str:
    if unit == "m":
        return f"{v / 10_000.0:,.3f} ha" if v >= 10_000.0 else f"{v:,.2f} m²"
    return f"{v:,.3f} {unit}²"


def summary(m: Measurement, up, scale: float, unit: str) -> str:
    """The one-line value shown next to the measurement in 3D and in the list."""
    k = metrics(m, up, scale)
    if m.kind == DISTANCE and "length" in k:
        return (f"{format_length(k['length'], unit)}  (horiz {format_length(k['horizontal'], unit)},"
                f" Δh {format_length(k['vertical'], unit)}, {k['slope_deg']:.1f}°)")
    if m.kind == HEIGHT and "vertical" in k:
        return f"Δh {format_length(k['vertical'], unit)}"
    if m.kind == POLYLINE and "length" in k:
        return f"{format_length(k['length'], unit)} over {len(m.points) - 1} segments"
    if m.kind == AREA and "area" in k:
        return (f"{format_area(k['plan_area'], unit)} plan, {format_area(k['area'], unit)} surface,"
                f" perimeter {format_length(k['perimeter'], unit)}")
    return ""


# ---- picking ---------------------------------------------------------------------------------

def pick_surface(points: np.ndarray | None, eye, direction, *, pixel_angle: float,
                 min_dist: float = 0.0) -> float | None:
    """Distance along the ray to the first surface made of ``points``, or None.

    Points within a few pixels of the ray are candidates; the nearest dense layer of them
    (not the single nearest point, which may be a floater) is the surface.
    """
    if points is None or len(points) == 0:
        return None
    eye = np.asarray(eye, dtype=np.float64)
    direction = _unit(direction)
    v = points - eye.astype(points.dtype)
    t = v @ direction.astype(points.dtype)
    perp2 = np.einsum("ij,ij->i", v, v) - t * t
    for radius_px in (2.0, 5.0, 12.0):
        tan_c = math.tan(pixel_angle * radius_px)
        hit = (t > min_dist) & (perp2 < (t * tan_c) ** 2)
        n = int(np.count_nonzero(hit))
        if n >= 3:
            th = np.sort(t[hit].astype(np.float64))
            # The front layer: the first depth where several points agree.
            k = max(1, min(n // 10, 8))
            gaps = th[k:] - th[:-k]
            if len(gaps):
                i = int(np.argmin(gaps[: max(1, n // 2)]))
                return float(np.median(th[i:i + k + 1]))
            return float(th[0])
    return None


# ---- the set -------------------------------------------------------------------------------

class MeasureSet:
    """The scene's measurements, the active tool and the measurement being drawn."""

    def __init__(self) -> None:
        self.items: list[Measurement] = []
        self.tool: str = ""            # "" = navigate
        self.draft: Measurement | None = None
        self.scale: float = 1.0        # metres per scene unit (georef: 1)
        self.calibrated: bool = False
        self.selected: int = -1
        self._next = 1
        self.revision = 0              # bumped on every change (autosave / redraw)

    def _touch(self) -> None:
        self.revision += 1

    def unit(self, georeferenced: bool) -> str:
        return "m" if georeferenced or self.calibrated else "u"

    def set_tool(self, tool: str) -> None:
        if tool and tool not in KINDS:
            raise ValueError(tool)
        self.cancel()
        self.tool = tool

    def add_point(self, p) -> Measurement | None:
        """Add a picked point to the draft; returns the measurement if it just completed."""
        if not self.tool:
            return None
        if self.draft is None:
            self.draft = Measurement(kind=self.tool, ident=self._next)
        self.draft.points.append(tuple(float(c) for c in np.asarray(p).reshape(3)))
        self._touch()
        fixed = FIXED_POINTS[self.tool]
        if fixed is not None and len(self.draft.points) >= fixed:
            return self.finish()
        return None

    def undo_point(self) -> None:
        if self.draft is not None and self.draft.points:
            self.draft.points.pop()
            if not self.draft.points:
                self.draft = None
            self._touch()

    def finish(self) -> Measurement | None:
        """Close the draft (polyline / area need their minimum points); None if it was too short."""
        d, self.draft = self.draft, None
        if d is None or len(d.points) < MIN_POINTS[d.kind]:
            self._touch()
            return None
        self.items.append(d)
        self.selected = len(self.items) - 1
        self._next += 1
        self._touch()
        return d

    def cancel(self) -> None:
        if self.draft is not None:
            self.draft = None
            self._touch()

    def remove(self, index: int) -> None:
        if 0 <= index < len(self.items):
            del self.items[index]
            self.selected = min(self.selected, len(self.items) - 1)
            self._touch()

    def clear(self) -> None:
        self.items.clear()
        self.draft = None
        self.selected = -1
        self._touch()

    def calibrate(self, index: int, true_length_m: float) -> bool:
        """Scale the scene so measurement ``index`` (a distance) reads ``true_length_m``."""
        if not (0 <= index < len(self.items)) or true_length_m <= 0:
            return False
        m = self.items[index]
        if m.kind not in (DISTANCE, POLYLINE) or len(m.points) < 2:
            return False
        raw = float(np.linalg.norm(np.diff(m.array(), axis=0), axis=1).sum())
        if raw <= 0:
            return False
        self.scale = true_length_m / raw
        self.calibrated = True
        self._touch()
        return True

    def reset_calibration(self) -> None:
        self.scale, self.calibrated = 1.0, False
        self._touch()

    # ---- persistence / export ---------------------------------------------------------------

    def to_json(self) -> dict:
        return {"items": [m.to_json() for m in self.items], "scale": self.scale,
                "calibrated": self.calibrated}

    def load_json(self, data: dict | None) -> None:
        self.clear()
        data = data or {}
        self.items = [Measurement.from_json(d) for d in data.get("items", [])]
        self.scale = float(data.get("scale", 1.0)) or 1.0
        self.calibrated = bool(data.get("calibrated", False))
        self._next = max((m.ident for m in self.items), default=0) + 1
        self._touch()

    def to_csv(self, georef: Georef, up) -> str:
        """One row per vertex in world coordinates, with each measurement's values."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        unit = self.unit(georef.georeferenced)
        writer.writerow(["id", "kind", "label", "vertex", "x", "y", "z", "value"])
        for m in self.items:
            value = summary(m, up, self.scale, unit)
            for i, p in enumerate(m.points):
                w = georef.to_world(p)
                writer.writerow([m.ident, m.kind, m.label, i, f"{w[0]:.4f}", f"{w[1]:.4f}",
                                 f"{w[2]:.4f}", value if i == 0 else ""])
        return buf.getvalue()

    def to_geojson(self, georef: Georef, up) -> str:
        """GeoJSON in WGS84 lon/lat when georeferenced (RFC 7946), else in world coordinates."""
        unit = self.unit(georef.georeferenced)
        features = []
        for m in self.items:
            coords = []
            for p in m.points:
                w = georef.to_world(p)
                ll = georef.to_lonlat(p) if georef.georeferenced else None
                coords.append([ll[0], ll[1], float(w[2])] if ll else [float(c) for c in w])
            if m.kind == POINT:
                geom = {"type": "Point", "coordinates": coords[0]}
            elif m.kind == AREA:
                geom = {"type": "Polygon", "coordinates": [coords + [coords[0]]]}
            else:
                geom = {"type": "LineString", "coordinates": coords}
            props = {"id": m.ident, "kind": m.kind, "label": m.label,
                     "summary": summary(m, up, self.scale, unit),
                     **{k: round(v, 4) for k, v in metrics(m, up, self.scale).items()}}
            features.append({"type": "Feature", "geometry": geom, "properties": props})
        doc = {"type": "FeatureCollection", "features": features}
        if not georef.georeferenced:
            doc["crs_note"] = "world coordinates of the reconstruction (no CRS set)"
        return json.dumps(doc, indent=1)
