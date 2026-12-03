# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Georeferencing for the viewer: projected coordinates <-> WGS84, and web-map tile math.

Models are trained in a recentred float32 frame (``ColmapDataset.origin`` holds the float64
offset), so a *local* position becomes a real-world one by adding the origin. That world frame
is whatever CRS the photogrammetry tool exported (COLMAP keeps no CRS), so the CRS is a user
choice, guessed from the coordinate ranges:

* ``EPSG:2056`` Swiss LV95 (E ~2.6e6, N ~1.2e6) and ``EPSG:21781`` LV03, via swisstopo's
  approximate formulas (about 1 m; plenty for a basemap and a coordinate readout),
* ``EPSG:326zz`` / ``EPSG:327zz`` UTM north / south zone zz (Krueger series, sub-mm),
* ``local``: no georeference (no basemap, coordinates in scene units).

No pyproj dependency: these are the CRSs drone surveys are delivered in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LOCAL = "local"
LV95 = "EPSG:2056"
LV03 = "EPSG:21781"

#: (code, label) for the UI; UTM zones are composed by :func:`utm_code`.
NAMED_CRS = ((LOCAL, "Local (no georeference)"), (LV95, "Swiss LV95 (EPSG:2056)"),
             (LV03, "Swiss LV03 (EPSG:21781)"))


def utm_code(zone: int, south: bool = False) -> str:
    return f"EPSG:{(32700 if south else 32600) + int(zone)}"


def parse_utm(code: str) -> tuple[int, bool] | None:
    """(zone, south) of a WGS84 / UTM EPSG code, else None."""
    if not code.startswith("EPSG:"):
        return None
    try:
        n = int(code[5:])
    except ValueError:
        return None
    if 32601 <= n <= 32660:
        return n - 32600, False
    if 32701 <= n <= 32760:
        return n - 32700, True
    return None


def is_projected(code: str) -> bool:
    """Whether ``code`` is a metric map projection with Z up (all supported CRSs but local)."""
    return code in (LV95, LV03) or parse_utm(code) is not None


def crs_label(code: str) -> str:
    for c, label in NAMED_CRS:
        if c == code:
            return label
    utm = parse_utm(code)
    if utm is not None:
        return f"UTM {utm[0]}{'S' if utm[1] else 'N'} ({code})"
    return code


def guess_crs(origin) -> str:
    """The CRS a recentring origin most likely belongs to (``local`` when no offset)."""
    if origin is None:
        return LOCAL
    e, n = float(origin[0]), float(origin[1])
    if not any(abs(float(v)) > 1e3 for v in origin):
        return LOCAL
    if 2.40e6 <= e <= 2.90e6 and 1.0e6 <= n <= 1.35e6:
        return LV95
    if 4.0e5 <= e <= 9.0e5 and 0.0 <= n <= 3.5e5:
        return LV03
    return LOCAL     # UTM needs its zone; the user picks it


# ---- Swiss LV95 / LV03 (swisstopo "approximate formulas", ~1 m) ------------------------------

def lv95_to_wgs84(e: float, n: float) -> tuple[float, float]:
    """(lon, lat) degrees of an LV95 point."""
    y = (e - 2_600_000.0) / 1e6
    x = (n - 1_200_000.0) / 1e6
    lon = (2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x * x
           - 0.0436 * y ** 3)
    lat = (16.9023892 + 3.238272 * x - 0.270978 * y * y - 0.002528 * x * x
           - 0.0447 * y * y * x - 0.0140 * x ** 3)
    return lon * 100.0 / 36.0, lat * 100.0 / 36.0


def wgs84_to_lv95(lon: float, lat: float) -> tuple[float, float]:
    """LV95 (E, N) of a WGS84 point, refined so it inverts :func:`lv95_to_wgs84` exactly
    (the two approximate formulas alone disagree by up to ~3 m at the country's edges)."""
    e, n = _wgs84_to_lv95_approx(lon, lat)
    target = _wgs84_to_lv95_approx(lon, lat)
    for _ in range(4):
        back = _wgs84_to_lv95_approx(*lv95_to_wgs84(e, n))
        e, n = e + (target[0] - back[0]), n + (target[1] - back[1])
    return e, n


def _wgs84_to_lv95_approx(lon: float, lat: float) -> tuple[float, float]:
    phi = (lat * 3600.0 - 169028.66) / 10000.0
    lam = (lon * 3600.0 - 26782.5) / 10000.0
    e = (2_600_072.37 + 211455.93 * lam - 10938.51 * lam * phi - 0.36 * lam * phi * phi
         - 44.54 * lam ** 3)
    n = (1_200_147.07 + 308807.95 * phi + 3745.25 * lam * lam + 76.63 * phi * phi
         - 194.56 * lam * lam * phi + 119.79 * phi ** 3)
    return e, n


# ---- UTM (Krueger series, WGS84) -------------------------------------------------------------

_A = 6378137.0
_F = 1 / 298.257223563
_K0 = 0.9996
_N = _F / (2 - _F)
_AA = _A / (1 + _N) * (1 + _N ** 2 / 4 + _N ** 4 / 64)
_ALPHA = (_N / 2 - 2 * _N ** 2 / 3 + 5 * _N ** 3 / 16,
          13 * _N ** 2 / 48 - 3 * _N ** 3 / 5,
          61 * _N ** 3 / 240)
_BETA = (_N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96,
         _N ** 2 / 48 + _N ** 3 / 15,
         17 * _N ** 3 / 480)
_DELTA = (2 * _N - 2 * _N ** 2 / 3 - 2 * _N ** 3,
          7 * _N ** 2 / 3 - 8 * _N ** 3 / 5,
          56 * _N ** 3 / 15)


def utm_to_wgs84(e: float, n: float, zone: int, south: bool = False) -> tuple[float, float]:
    xi = (n - (10_000_000.0 if south else 0.0)) / (_K0 * _AA)
    eta = (e - 500_000.0) / (_K0 * _AA)
    xi_p, eta_p = xi, eta
    for j, b in enumerate(_BETA, start=1):
        xi_p -= b * math.sin(2 * j * xi) * math.cosh(2 * j * eta)
        eta_p -= b * math.cos(2 * j * xi) * math.sinh(2 * j * eta)
    chi = math.asin(math.sin(xi_p) / math.cosh(eta_p))
    lat = chi + sum(d * math.sin(2 * j * chi) for j, d in enumerate(_DELTA, start=1))
    lon0 = math.radians(zone * 6 - 183)
    lon = lon0 + math.atan2(math.sinh(eta_p), math.cos(xi_p))
    return math.degrees(lon), math.degrees(lat)


def wgs84_to_utm(lon: float, lat: float, zone: int, south: bool = False) -> tuple[float, float]:
    phi, lam = math.radians(lat), math.radians(lon) - math.radians(zone * 6 - 183)
    e2 = 2 * math.sqrt(_N) / (1 + _N)
    t = math.sinh(math.atanh(math.sin(phi)) - e2 * math.atanh(e2 * math.sin(phi)))
    xi_p = math.atan2(t, math.cos(lam))
    eta_p = math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    xi, eta = xi_p, eta_p
    for j, a in enumerate(_ALPHA, start=1):
        xi += a * math.sin(2 * j * xi_p) * math.cosh(2 * j * eta_p)
        eta += a * math.cos(2 * j * xi_p) * math.sinh(2 * j * eta_p)
    return 500_000.0 + _K0 * _AA * eta, (10_000_000.0 if south else 0.0) + _K0 * _AA * xi


# ---- the scene's georeference ------------------------------------------------------------------

@dataclass
class Georef:
    """Local scene frame -> world CRS: ``world = local + origin``."""

    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    crs: str = LOCAL

    @property
    def georeferenced(self) -> bool:
        return is_projected(self.crs)

    def to_world(self, local) -> np.ndarray:
        return np.asarray(local, dtype=np.float64) + np.asarray(self.origin, dtype=np.float64)

    def to_local(self, world) -> np.ndarray:
        return np.asarray(world, dtype=np.float64) - np.asarray(self.origin, dtype=np.float64)

    def to_lonlat(self, local) -> tuple[float, float] | None:
        """(lon, lat) of a local point, or None when not georeferenced."""
        w = self.to_world(local)
        if self.crs == LV95:
            return lv95_to_wgs84(w[0], w[1])
        if self.crs == LV03:
            return lv95_to_wgs84(w[0] + 2_000_000.0, w[1] + 1_000_000.0)
        utm = parse_utm(self.crs)
        if utm is not None:
            return utm_to_wgs84(w[0], w[1], *utm)
        return None

    def from_lonlat(self, lon: float, lat: float) -> tuple[float, float] | None:
        """Local (x, y) of a WGS84 point, or None when not georeferenced."""
        if self.crs == LV95:
            e, n = wgs84_to_lv95(lon, lat)
        elif self.crs == LV03:
            e, n = wgs84_to_lv95(lon, lat)
            e, n = e - 2_000_000.0, n - 1_000_000.0
        else:
            utm = parse_utm(self.crs)
            if utm is None:
                return None
            e, n = wgs84_to_utm(lon, lat, *utm)
        return e - self.origin[0], n - self.origin[1]


# ---- web-mercator (XYZ) tiles ------------------------------------------------------------------

TILE_PX = 256


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    """Fractional XYZ tile coordinates of a WGS84 point."""
    lat = max(-85.05112878, min(85.05112878, lat))
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    rad = math.radians(lat)
    y = (1.0 - math.log(math.tan(rad) + 1.0 / math.cos(rad)) / math.pi) / 2.0 * n
    return x, y


def tile_to_lonlat(x: float, y: float, zoom: int) -> tuple[float, float]:
    n = 2.0 ** zoom
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / n))))
    return lon, lat


def metres_per_pixel(lat: float, zoom: int) -> float:
    return 156543.03392 * math.cos(math.radians(lat)) / (2.0 ** zoom)


def format_world(georef: Georef, local) -> str:
    """A position for the status bar: CRS coordinates (+ lat/lon) or scene units."""
    w = georef.to_world(local)
    if not georef.georeferenced:
        if any(georef.origin):
            return f"X {w[0]:,.2f}  Y {w[1]:,.2f}  Z {w[2]:,.2f}"
        return f"x {w[0]:.3f}  y {w[1]:.3f}  z {w[2]:.3f}"
    ll = georef.to_lonlat(local)
    text = f"E {w[0]:,.2f}  N {w[1]:,.2f}  H {w[2]:,.2f} m"
    if ll is not None:
        text += f"   ({ll[1]:.6f}, {ll[0]:.6f})"
    return text
