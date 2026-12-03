# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Viewer measurements: geometry, picking, the measuring workflow and its exports."""

from __future__ import annotations

import csv
import io
import json
import math

import numpy as np
import pytest

from trainer.frontend import geo
from trainer.frontend.viewer import measure as M

UP = np.array([0.0, 0.0, 1.0])


def _m(kind, *pts) -> M.Measurement:
    return M.Measurement(kind=kind, points=[tuple(map(float, p)) for p in pts])


def test_distance_splits_into_horizontal_vertical_and_slope() -> None:
    k = M.metrics(_m(M.DISTANCE, (0, 0, 0), (3, 4, 12)), UP)
    assert k["length"] == pytest.approx(13.0)
    assert k["horizontal"] == pytest.approx(5.0)
    assert k["vertical"] == pytest.approx(12.0)
    assert k["slope_deg"] == pytest.approx(math.degrees(math.atan2(12, 5)))


def test_scale_applies_to_lengths_and_squares_to_areas() -> None:
    square = _m(M.AREA, (0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0))
    k = M.metrics(square, UP, scale=3.0)
    assert k["area"] == pytest.approx(36.0)
    assert k["plan_area"] == pytest.approx(36.0)
    assert k["perimeter"] == pytest.approx(24.0)


def test_sloped_roof_has_more_surface_than_plan_area() -> None:
    roof = _m(M.AREA, (0, 0, 0), (4, 0, 0), (4, 3, 3), (0, 3, 3))   # 45° pitch
    k = M.metrics(roof, UP)
    assert k["plan_area"] == pytest.approx(12.0)
    assert k["area"] == pytest.approx(12.0 * math.sqrt(2.0))


def test_height_and_polyline() -> None:
    assert M.metrics(_m(M.HEIGHT, (0, 0, 10), (5, 0, 4)), UP)["vertical"] == pytest.approx(-6.0)
    k = M.metrics(_m(M.POLYLINE, (0, 0, 0), (3, 4, 0), (3, 4, 2)), UP)
    assert k["length"] == pytest.approx(7.0) and k["rise"] == pytest.approx(2.0)


def test_vertical_follows_a_tilted_up_vector() -> None:
    up = np.array([0.0, -1.0, 0.0])           # a COLMAP-style "y down" scene
    k = M.metrics(_m(M.DISTANCE, (0, 0, 0), (0, -5, 0)), up)
    assert k["vertical"] == pytest.approx(5.0) and k["horizontal"] == pytest.approx(0.0)


def test_formatting() -> None:
    assert M.format_length(0.256, "m") == "25.6 cm"
    assert M.format_length(1234.5, "m") == "1.234 km"
    assert M.format_area(25_000.0, "m") == "2.500 ha"
    assert M.format_length(2.0, "u") == "2.000 u"
    assert "Δh" in M.summary(_m(M.HEIGHT, (0, 0, 0), (0, 0, 2)), UP, 1.0, "m")


def test_pick_finds_the_front_surface_not_a_floater() -> None:
    rng = np.random.default_rng(0)
    # A dense wall at z = 10 and a sparse floater cloud in front of it.
    wall = np.c_[rng.uniform(-5, 5, (40000, 2)), np.full(40000, 10.0)]
    floaters = np.c_[rng.uniform(-0.05, 0.05, (2, 2)), [3.0, 5.0]]
    pts = np.vstack([wall, floaters]).astype(np.float32)
    t = M.pick_surface(pts, (0, 0, 0), (0, 0, 1), pixel_angle=math.radians(50) / 900)
    assert t == pytest.approx(10.0, abs=0.05)
    assert M.pick_surface(pts, (0, 0, 0), (0, 0, -1), pixel_angle=1e-3) is None
    assert M.pick_surface(None, (0, 0, 0), (0, 0, 1), pixel_angle=1e-3) is None


def test_measuring_workflow() -> None:
    ms = M.MeasureSet()
    assert ms.add_point((0, 0, 0)) is None            # no tool: clicks navigate
    ms.set_tool(M.DISTANCE)
    assert ms.add_point((0, 0, 0)) is None
    done = ms.add_point((1, 0, 0))
    assert done is not None and done.kind == M.DISTANCE and ms.draft is None
    ms.set_tool(M.AREA)
    for p in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)):
        ms.add_point(p)
    ms.undo_point()
    assert len(ms.draft.points) == 3
    assert ms.finish().kind == M.AREA
    ms.set_tool(M.POLYLINE)
    ms.add_point((0, 0, 0))
    assert ms.finish() is None                         # too short: dropped
    ms.add_point((0, 0, 0))
    ms.set_tool(M.POINT)                               # switching tools cancels the draft
    assert ms.draft is None
    assert [m.ident for m in ms.items] == [1, 2]
    ms.remove(0)
    assert [m.ident for m in ms.items] == [2]


def test_calibration_from_a_known_length() -> None:
    ms = M.MeasureSet()
    ms.set_tool(M.DISTANCE)
    ms.add_point((0, 0, 0))
    ms.add_point((0, 2, 0))
    assert ms.calibrate(0, 10.0) and ms.scale == pytest.approx(5.0) and ms.calibrated
    assert ms.unit(georeferenced=False) == "m"
    ms.reset_calibration()
    assert ms.scale == 1.0 and ms.unit(georeferenced=False) == "u"


def test_json_round_trip_and_exports() -> None:
    ms = M.MeasureSet()
    ms.set_tool(M.POINT)
    ms.add_point((1, 2, 3))
    ms.items[0].label = "nail"
    ms.set_tool(M.AREA)
    for p in ((0, 0, 0), (4, 0, 0), (4, 3, 0)):
        ms.add_point(p)
    ms.finish()
    again = M.MeasureSet()
    again.load_json(json.loads(json.dumps(ms.to_json())))
    assert [m.to_json() for m in again.items] == [m.to_json() for m in ms.items]
    again.set_tool(M.POINT)
    assert again.add_point((0, 0, 0)).ident == 3      # ids continue after the loaded ones

    g = geo.Georef(origin=(2_717_000.0, 1_092_000.0, 300.0), crs=geo.LV95)
    rows = list(csv.reader(io.StringIO(ms.to_csv(g, UP))))
    assert rows[0][:4] == ["id", "kind", "label", "vertex"]
    assert rows[1][2] == "nail" and float(rows[1][4]) == pytest.approx(2_717_001.0)
    doc = json.loads(ms.to_geojson(g, UP))
    point, area = doc["features"]
    assert point["geometry"]["type"] == "Point"
    lon, lat, h = point["geometry"]["coordinates"]
    assert 8.0 < lon < 10.0 and 45.0 < lat < 47.0 and h == pytest.approx(303.0)
    ring = area["geometry"]["coordinates"][0]
    assert area["geometry"]["type"] == "Polygon" and ring[0] == ring[-1]
    assert area["properties"]["plan_area"] == pytest.approx(6.0)
    local = json.loads(ms.to_geojson(geo.Georef(), UP))
    assert "crs_note" in local and local["features"][0]["geometry"]["coordinates"] == [1, 2, 3]


def test_unknown_kind_is_rejected() -> None:
    with pytest.raises(ValueError):
        M.Measurement.from_json({"kind": "teleport", "points": []})
    with pytest.raises(ValueError):
        M.MeasureSet().set_tool("teleport")
