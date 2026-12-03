# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Volume, cross-section, notes, photo lookup, orthophoto / DEM / video helpers."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from trainer.data.dataset import simple_camera
from trainer.frontend import geo
from trainer.frontend.viewer import exports as X
from trainer.frontend.viewer import measure as M
from trainer.frontend.viewer.workspace import photos_seeing

UP = np.array([0.0, 0.0, 1.0])


def _ground_with_box(height: float = 2.0, n: int = 160) -> np.ndarray:
    """A flat ground (z=0) on [-10, 10]^2 with a 4 x 4 block of ``height`` in the middle."""
    xs = np.linspace(-10, 10, n)
    gx, gy = np.meshgrid(xs, xs)
    z = np.where((np.abs(gx) <= 2) & (np.abs(gy) <= 2), height, 0.0)
    return np.c_[gx.ravel(), gy.ravel(), z.ravel()]


def test_volume_of_a_block_on_flat_ground() -> None:
    pts = _ground_with_box()
    outline = np.array([(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)], dtype=float)
    res = M.surface_volume(pts, outline, UP)
    assert res["fill"] == pytest.approx(4 * 4 * 2.0, rel=0.08)
    assert res["cut"] == pytest.approx(0.0, abs=1.0)
    low = M.surface_volume(pts, outline + np.array([0, 0, 1.0]), UP, base="lowest")
    assert low["cut"] > 50.0                # a base 1 m up: the ground is "cut" below it


def test_volume_metrics_scale_cubically_and_round_trip() -> None:
    m = M.Measurement(kind=M.VOLUME, points=[(0, 0, 0), (1, 0, 0), (1, 1, 0)],
                      extra={"fill": 2.0, "cut": 0.5, "net": 1.5, "base": 0.0, "_done": True})
    k = M.metrics(m, UP, scale=2.0)
    assert k["fill"] == pytest.approx(16.0) and k["net"] == pytest.approx(12.0)
    back = M.Measurement.from_json(json.loads(json.dumps(m.to_json())))
    assert back.extra["fill"] == 2.0 and "_done" not in back.extra


def test_section_profile_sees_the_block() -> None:
    pts = _ground_with_box(3.0)
    res = M.section_profile(pts, (-8, 0, 0), (8, 0, 0), UP, width=0.5)
    assert res["relief"] == pytest.approx(3.0, abs=0.05)
    s, h = np.array(res["_s"]), np.array(res["_h"])
    mid = h[(s > 7) & (s < 9)]
    assert mid.size and np.all(mid > 2.5)
    assert np.all(h[s < 4] < 0.5)


def test_notes_export_with_the_measurement() -> None:
    ms = M.MeasureSet()
    ms.set_tool(M.POINT)
    ms.add_point((1, 2, 3))
    ms.items[0].note = "crack in the wall"
    doc = json.loads(ms.to_geojson(geo.Georef(), UP))
    assert doc["features"][0]["properties"]["note"] == "crack in the wall"
    assert "crack in the wall" in ms.to_csv(geo.Georef(), UP)
    again = M.MeasureSet()
    again.load_json(ms.to_json())
    assert again.items[0].note == "crack in the wall"


def test_photos_seeing_a_point() -> None:
    front = simple_camera(64, 48, eye=(0.0, 0.0, -5.0), target=(0.0, 0.0, 0.0))
    far = simple_camera(64, 48, eye=(0.0, 0.0, -50.0), target=(0.0, 0.0, 0.0), z_far=500.0)
    behind = simple_camera(64, 48, eye=(0.0, 0.0, 5.0), target=(0.0, 0.0, 10.0))
    sets = [SimpleNamespace(cameras=(("a.jpg", front), ("b.jpg", far), ("c.jpg", behind)))]
    hits = photos_seeing(sets, (0.0, 0.0, 0.0))
    assert [h.name for h in hits] == ["a.jpg", "b.jpg"]          # nearest first, c is behind
    assert hits[0].u == pytest.approx(0.5) and hits[0].v == pytest.approx(0.5)


def test_dem_and_world_file(tmp_path) -> None:
    pts = _ground_with_box(2.0)
    frame = X.PlanFrame.of(UP, georeferenced=True)
    extent = X.plan_extent(pts, frame)
    dem = X.elevation_model(pts, frame, extent, cell=0.5)
    assert dem.max() == pytest.approx(2.0) and dem[dem != X.NODATA].min() == pytest.approx(0.0)
    written = X.save_ortho_and_dem(tmp_path / "site.tif", np.zeros((4, 4, 4), np.uint8), dem,
                                   extent, 0.25, 0.5, origin=(2_600_000.0, 1_200_000.0, 400.0),
                                   georeferenced=True)
    names = {p.name for p in written}
    assert names == {"site.tif", "site.tfw", "site_dem.tif", "site_dem.tfw"}
    tfw = (tmp_path / "site.tfw").read_text().split()
    assert float(tfw[0]) == pytest.approx(0.25) and float(tfw[3]) == pytest.approx(-0.25)
    assert float(tfw[4]) == pytest.approx(2_600_000.0 + extent[0] + 0.125)
    from PIL import Image
    heights = np.asarray(Image.open(tmp_path / "site_dem.tif"))
    assert heights.max() == pytest.approx(402.0)


def test_topdown_camera_sees_the_tile_centre() -> None:
    frame = X.PlanFrame.of(UP, georeferenced=True)
    cam = X.topdown_camera(frame, 3.0, -2.0, 5.0, 0.0, 10.0, 6.0, 100, 60)
    p = np.array([3.0, -2.0, 2.0, 1.0])
    c = cam.proj_matrix.astype(np.float64) @ (cam.view_matrix.astype(np.float64) @ p)
    assert abs(c[0] / c[3]) < 1e-3 and abs(c[1] / c[3]) < 1e-3
    # East is image right, north is image up (clip y = screen down in this convention).
    east = cam.proj_matrix.astype(np.float64) @ (cam.view_matrix.astype(np.float64) @ np.array([7.0, -2.0, 2.0, 1.0]))
    north = cam.proj_matrix.astype(np.float64) @ (cam.view_matrix.astype(np.float64) @ np.array([3.0, 0.0, 2.0, 1.0]))
    assert east[0] / east[3] > 0.5
    assert north[1] / north[3] < -0.3


def test_tour_poses_and_video(tmp_path) -> None:
    from trainer.frontend.project import SavedView
    views = [SavedView("a", (0, 0, 0), (0, 0, 1), (0, 1, 0), 5.0, 50.0),
             SavedView("b", (1, 0, 0), (0, 0, 1), (0, 1, 0), 5.0, 40.0)]
    poses = X.tour_poses(views, fps=10, fly_s=1.0, hold_s=0.5)
    assert len(poses) == 5 + 10 + 5
    assert np.allclose(poses[-1][0], (1, 0, 0)) and poses[-1][3] == pytest.approx(40.0)
    frames = (np.full((48, 64, 3), k / 20.0, np.float32) for k in range(20))
    out = X.write_video(tmp_path / "tour", frames, (64, 48), 10)
    assert out.suffix == ".mp4" and out.stat().st_size > 0


def test_photo_quality_scores_and_colors() -> None:
    cam = simple_camera(32, 24, eye=(0.0, 0.0, -5.0))
    img = np.random.default_rng(0).random((24, 32, 3)).astype(np.float32)
    out = X.photo_quality(lambda c, w, h: img[:h, :w], [("a", cam), ("b", cam)],
                          lambda name, w, h: img[:h, :w] if name == "a" else img[:h, :w] * 0.5)
    assert out["a"] == 99.0 and out["b"] < 20.0
    assert X.quality_color(10, 10, 30)[0] == 1.0 and X.quality_color(30, 10, 30)[1] > 0.8


class _FakeViewer:
    def __init__(self, ws) -> None:
        self.workspace = ws
        self._has_data = True
        self.compared = None
        self._rig = ws.rig

    def render_image(self, camera, w, h, alpha=False):
        img = np.full((h, w, 4 if alpha else 3), 0.5, np.float32)
        return img

    def load_compare(self, data, label):
        self.compared = label
        return len(data["means"])

    def clear_compare(self):
        self.compared = None


def _controller(tmp_path, monkeypatch, sets=()):
    from trainer.frontend.products_hub import ProductsController
    from trainer.frontend.viewer.session import Session
    from trainer.frontend.viewer.workspace import Workspace
    rig = SimpleNamespace(sets=tuple(sets), cam=SimpleNamespace(world_down=np.array([0, 0, -1.0])),
                          clip_planes=lambda: (0.01, 100.0))
    pts = _ground_with_box()
    ws = Workspace(rig, read_means=lambda: pts)
    viewer = _FakeViewer(ws)
    state = Session()
    answers = {}
    projects = SimpleNamespace(_ask_path=lambda kind, filters: answers.get(kind), model_shift=None)
    hub = SimpleNamespace(app=SimpleNamespace(_viewer=SimpleNamespace(state=state, _viewer=viewer)),
                          projects=projects)
    return ProductsController(hub), ws, viewer, state, answers


def test_controller_exports_an_orthophoto(tmp_path, monkeypatch) -> None:
    ctl, ws, _viewer, state, answers = _controller(tmp_path, monkeypatch)
    answers["save"] = tmp_path / "ortho.tif"
    ws.products.ortho_max_px = 300
    ctl.export_ortho()
    assert (tmp_path / "ortho.tif").is_file() and (tmp_path / "ortho_dem.tif").is_file()


def test_controller_quality_check_and_compare(tmp_path, monkeypatch) -> None:
    from PIL import Image
    cam = simple_camera(40, 30, eye=(0.0, 0.0, -5.0))
    sets = [SimpleNamespace(cameras=(("p.png", cam), ("missing.png", cam)))]
    ctl, ws, viewer, _state, answers = _controller(tmp_path, monkeypatch, sets)
    Image.new("RGB", (40, 30), (128, 128, 128)).save(tmp_path / "p.png")
    ws.image_dir = str(tmp_path)
    ctl.quality_check()
    assert set(ws.photo_quality) == {"p.png"} and ws.photo_quality["p.png"] > 30.0
    from trainer.data.ply import write_gaussian_ply
    from trainer.backend.memory.primitive_io import gaussian_records
    dtype = np.dtype([("mean", "<f4", 3), ("log_scale", "<f4", 3), ("rot_quat", "<f4", 4),
                      ("opacity", "<f4"), ("sh0", "<f4", 3)])
    g = gaussian_records(dtype, means=np.zeros((5, 3), np.float32),
                         log_scales=np.zeros((5, 3), np.float32),
                         rot_quats=np.tile(np.float32([1, 0, 0, 0]), (5, 1)),
                         opacities=np.full(5, 0.5, np.float32), color_logits=np.zeros((5, 3), np.float32))
    write_gaussian_ply(g, tmp_path / "other.ply")
    answers["open"] = tmp_path / "other.ply"
    ctl.compare_open()
    assert viewer.compared == "other"
    ctl.compare_close()
    assert viewer.compared is None
