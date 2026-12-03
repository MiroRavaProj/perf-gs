# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Georeferencing math for the viewer: Swiss LV95/LV03, UTM and web-map tiles."""

from __future__ import annotations

import math

import numpy as np
import pytest

from trainer.frontend import geo


def test_lv95_reference_point_bern() -> None:
    # Bern, the projection centre: 46°57'03.9" N, 7°26'19.1" E.
    lon, lat = geo.lv95_to_wgs84(2_600_000.0, 1_200_000.0)
    assert lat == pytest.approx(46.95108, abs=2e-5)
    assert lon == pytest.approx(7.43863, abs=2e-5)


@pytest.mark.parametrize("e,n", [(2_717_000.0, 1_092_000.0), (2_485_000.0, 1_110_000.0),
                                 (2_830_000.0, 1_290_000.0)])
def test_lv95_round_trip_within_a_metre(e: float, n: float) -> None:
    lon, lat = geo.lv95_to_wgs84(e, n)
    e2, n2 = geo.wgs84_to_lv95(lon, lat)
    assert abs(e2 - e) < 0.01 and abs(n2 - n) < 0.01


def test_utm_known_point_and_round_trip() -> None:
    # On the central meridian of zone 32 (9° E), easting is exactly 500 km.
    e, n = geo.wgs84_to_utm(9.0, 45.0, 32)
    assert e == pytest.approx(500_000.0, abs=1e-3)
    assert n == pytest.approx(4_982_950.4, abs=1.0)
    for lon, lat, zone, south in ((8.95, 45.97, 32, False), (-58.38, -34.6, 21, True)):
        e, n = geo.wgs84_to_utm(lon, lat, zone, south)
        lon2, lat2 = geo.utm_to_wgs84(e, n, zone, south)
        assert lon2 == pytest.approx(lon, abs=1e-7) and lat2 == pytest.approx(lat, abs=1e-7)


def test_epsg_codes() -> None:
    assert geo.utm_code(32) == "EPSG:32632"
    assert geo.utm_code(21, south=True) == "EPSG:32721"
    assert geo.parse_utm("EPSG:32632") == (32, False)
    assert geo.parse_utm("EPSG:2056") is None
    assert geo.is_projected(geo.LV95) and not geo.is_projected(geo.LOCAL)


def test_guess_crs_from_the_recentring_origin() -> None:
    assert geo.guess_crs((2_717_000.0, 1_092_000.0, 300.0)) == geo.LV95
    assert geo.guess_crs((717_000.0, 92_000.0, 300.0)) == geo.LV03
    assert geo.guess_crs((0.0, 0.0, 0.0)) == geo.LOCAL
    assert geo.guess_crs((500_000.0, 4_982_000.0, 0.0)) == geo.LOCAL   # UTM: zone unknown


def test_georef_local_world_and_lonlat() -> None:
    g = geo.Georef(origin=(2_717_000.0, 1_092_000.0, 300.0), crs=geo.LV95)
    p = np.array([10.0, -5.0, 2.0])
    assert np.allclose(g.to_world(p), [2_717_010.0, 1_091_995.0, 302.0])
    lon, lat = g.to_lonlat(p)
    back = g.from_lonlat(lon, lat)
    assert back[0] == pytest.approx(10.0, abs=1.5) and back[1] == pytest.approx(-5.0, abs=1.5)
    assert geo.Georef().to_lonlat(p) is None
    assert "E 2,717,010.00" in geo.format_world(g, p)


def test_tile_math_round_trip() -> None:
    x, y = geo.lonlat_to_tile(8.95, 45.97, 15)
    lon, lat = geo.tile_to_lonlat(x, y, 15)
    assert lon == pytest.approx(8.95, abs=1e-9) and lat == pytest.approx(45.97, abs=1e-9)
    assert geo.lonlat_to_tile(0.0, 0.0, 1) == pytest.approx((1.0, 1.0))
    assert geo.metres_per_pixel(0.0, 0) == pytest.approx(156543.03392)
    assert geo.metres_per_pixel(60.0, 1) == pytest.approx(156543.03392 * 0.5 / 2, rel=1e-6)
    assert math.isfinite(geo.lonlat_to_tile(0.0, 89.9, 3)[1])
