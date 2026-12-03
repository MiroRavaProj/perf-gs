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
VOLUME = "volume"
SECTION = "section"
KINDS = (POINT, DISTANCE, POLYLINE, AREA, HEIGHT, VOLUME, SECTION)
LABELS = {POINT: "Point / note", DISTANCE: "Distance", POLYLINE: "Polyline",
          AREA: "Area", HEIGHT: "Height difference", VOLUME: "Volume (cut / fill)",
          SECTION: "Cross-section"}
#: Points that complete a measurement by themselves (None = finished by the user).
FIXED_POINTS = {POINT: 1, DISTANCE: 2, HEIGHT: 2, POLYLINE: None, AREA: None, VOLUME: None,
                SECTION: 2}
MIN_POINTS = {POINT: 1, DISTANCE: 2, HEIGHT: 2, POLYLINE: 2, AREA: 3, VOLUME: 3, SECTION: 2}
#: Kinds whose numbers need the model's surface (computed when finished, kept in ``extra``).
SURFACE_KINDS = (VOLUME, SECTION)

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
    note: str = ""                       # free text (annotations), exported with the shape
    extra: dict = field(default_factory=dict)   # surface results (volume, section), scene units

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
        out = {"kind": self.kind, "label": self.label, "id": self.ident,
               "visible": self.visible, "points": [list(map(float, p)) for p in self.points]}
        if self.note:
            out["note"] = self.note
        if self.extra:
            out["extra"] = {k: v for k, v in self.extra.items() if not k.startswith("_")}
        return out

    @classmethod
    def from_json(cls, data: dict) -> Measurement:
        kind = str(data.get("kind", POINT))
        if kind not in KINDS:
            raise ValueError(f"unknown measurement kind {kind!r}")
        pts = [tuple(float(c) for c in p[:3]) for p in data.get("points", [])]
        return cls(kind=kind, points=pts, label=str(data.get("label", "")),
                   ident=int(data.get("id", 0)), visible=bool(data.get("visible", True)),
                   note=str(data.get("note", "")), extra=dict(data.get("extra", {}) or {}))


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
    elif m.kind == VOLUME and len(pts) >= 3:
        out.update(plan_area=plan_area(pts, up) * scale ** 2)
        for key in ("cut", "fill", "net"):
            if key in m.extra:
                out[key] = float(m.extra[key]) * scale ** 3
        if "base" in m.extra:
            out["base_height"] = float(m.extra["base"]) * scale
    elif m.kind == SECTION and len(pts) >= 2:
        out.update(length=float(horiz[0]) * scale)
        for key in ("relief", "width"):
            if key in m.extra:
                out[key] = float(m.extra[key]) * scale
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


def format_volume(v: float, unit: str) -> str:
    if unit == "m":
        return f"{v:,.1f} m³" if abs(v) < 1e6 else f"{v / 1e6:,.3f} Mm³"
    return f"{v:,.3f} {unit}³"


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
    if m.kind == VOLUME:
        if "net" not in k:
            return "volume: no surface inside"
        return (f"fill {format_volume(k['fill'], unit)}, cut {format_volume(k['cut'], unit)} "
                f"over {format_area(k['plan_area'], unit)}")
    if m.kind == SECTION and "length" in k:
        relief = f", relief {format_length(k['relief'], unit)}" if "relief" in k else ""
        return f"section {format_length(k['length'], unit)}{relief}"
    if m.kind == AREA and "area" in k:
        return (f"{format_area(k['plan_area'], unit)} plan, {format_area(k['area'], unit)} surface,"
                f" perimeter {format_length(k['perimeter'], unit)}")
    return ""


# ---- surface measurements (volume, cross-section) -----------------------------------------

def _plan_xy(pts: np.ndarray, up) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = plane_basis(up)
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ a, pts @ b, pts @ _unit(up)


def _inside_polygon(x: np.ndarray, y: np.ndarray, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon for many points (vectorised over points)."""
    inside = np.zeros(len(x), dtype=bool)
    n = len(px)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = px[i], py[i], px[j], py[j]
        cross = (yi > y) != (yj > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xj - xi) * (y - yi) / (yj - yi) + xi
        inside ^= cross & (x < xint)
        j = i
    return inside


def surface_volume(points: np.ndarray | None, polygon: np.ndarray, up, *,
                   base: str = "plane", cell: float | None = None) -> dict:
    """Cut / fill between the model surface and a base inside a plan polygon.

    The surface is the top of the splat centres per grid cell (the 90th height percentile,
    robust to a few floaters); the base is the plane through the polygon's vertices
    (``base="plane"``, a stockpile on a slope) or the lowest vertex (``"lowest"``).
    ``fill`` is material above the base, ``cut`` the void below it; scene units.
    """
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 3)
    if points is None or len(points) == 0 or len(poly) < 3:
        return {}
    px, py, pz = _plan_xy(poly, up)
    lo_x, hi_x, lo_y, hi_y = px.min(), px.max(), py.min(), py.max()
    x, y, z = _plan_xy(points, up)
    box = (x >= lo_x) & (x <= hi_x) & (y >= lo_y) & (y <= hi_y)
    x, y, z = x[box], y[box], z[box]
    keep = _inside_polygon(x, y, px, py)
    x, y, z = x[keep], y[keep], z[keep]
    if len(z) < 3:
        return {}
    span = max(hi_x - lo_x, hi_y - lo_y)
    if cell is None:
        cell = max(span / 200.0, math.sqrt((hi_x - lo_x) * (hi_y - lo_y) / max(len(z), 1)) * 2.0)
    ix = np.floor((x - lo_x) / cell).astype(np.int64)
    iy = np.floor((y - lo_y) / cell).astype(np.int64)
    key = ix * 1_000_003 + iy
    order = np.lexsort((z, key))
    key_s, z_s = key[order], z[order]
    starts = np.r_[0, np.flatnonzero(np.diff(key_s)) + 1]
    ends = np.r_[starts[1:], len(key_s)]
    top = z_s[np.minimum(starts + ((ends - starts - 1) * 0.9).astype(np.int64), ends - 1)]
    cx = lo_x + (ix[order][starts] + 0.5) * cell
    cy = lo_y + (iy[order][starts] + 0.5) * cell
    if base == "lowest":
        base_h = np.full(len(top), float(pz.min()))
    else:
        A = np.c_[px, py, np.ones(len(px))]
        coef, *_ = np.linalg.lstsq(A, pz, rcond=None)
        base_h = coef[0] * cx + coef[1] * cy + coef[2]
    dh = top - base_h
    area = cell * cell
    fill = float(np.clip(dh, 0.0, None).sum() * area)
    cut = float(np.clip(-dh, 0.0, None).sum() * area)
    return {"fill": fill, "cut": cut, "net": fill - cut, "base": float(np.mean(base_h)),
            "cell": float(cell), "cells": int(len(top)), "mode": base}


def section_profile(points: np.ndarray | None, a, b, up, *, width: float | None = None,
                    bins: int = 400) -> dict:
    """A vertical profile along the plan line a -> b: the surface height (top of the splat
    centres in a slab ``width`` wide) at ``bins`` stations. Distances / heights in scene units."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    upn = _unit(up)
    d = (b - a) - upn * float((b - a) @ upn)
    length = float(np.linalg.norm(d))
    if points is None or len(points) == 0 or length <= 0:
        return {}
    d /= length
    side = np.cross(upn, d)
    if width is None:
        width = max(length * 0.01, 1e-6)
    v = np.asarray(points, dtype=np.float64) - a
    s = v @ d
    off = v @ side
    sel = (s >= 0) & (s <= length) & (np.abs(off) <= width * 0.5)
    s, h = s[sel], (v[sel] @ upn) + float(a @ upn)
    if len(s) < 2:
        return {"length": length, "width": float(width)}
    idx = np.minimum((s / length * bins).astype(np.int64), bins - 1)
    order = np.lexsort((h, idx))
    idx_s, h_s = idx[order], h[order]
    starts = np.r_[0, np.flatnonzero(np.diff(idx_s)) + 1]
    ends = np.r_[starts[1:], len(idx_s)]
    top = h_s[np.minimum(starts + ((ends - starts - 1) * 0.9).astype(np.int64), ends - 1)]
    station = (idx_s[starts] + 0.5) / bins * length
    return {"length": length, "width": float(width), "relief": float(top.max() - top.min()),
            "min": float(top.min()), "max": float(top.max()),
            "_s": station.tolist(), "_h": top.tolist()}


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
        writer.writerow(["id", "kind", "label", "vertex", "x", "y", "z", "value", "note"])
        for m in self.items:
            value = summary(m, up, self.scale, unit)
            for i, p in enumerate(m.points):
                w = georef.to_world(p)
                writer.writerow([m.ident, m.kind, m.label, i, f"{w[0]:.4f}", f"{w[1]:.4f}",
                                 f"{w[2]:.4f}", value if i == 0 else "",
                                 m.note if i == 0 else ""])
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
            elif m.kind in (AREA, VOLUME):
                geom = {"type": "Polygon", "coordinates": [coords + [coords[0]]]}
            else:
                geom = {"type": "LineString", "coordinates": coords}
            props = {"id": m.ident, "kind": m.kind, "label": m.label, "note": m.note,
                     "summary": summary(m, up, self.scale, unit),
                     **{k: round(v, 4) for k, v in metrics(m, up, self.scale).items()}}
            features.append({"type": "Feature", "geometry": geom, "properties": props})
        doc = {"type": "FeatureCollection", "features": features}
        if not georef.georeferenced:
            doc["crs_note"] = "world coordinates of the reconstruction (no CRS set)"
        return json.dumps(doc, indent=1)
