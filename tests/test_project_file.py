# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""PERF-GS project files and the viewer workspace they save."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from trainer.frontend import geo, project as P
from trainer.frontend.viewer import measure as M
from trainer.frontend.viewer.camera import CameraRig
from trainer.frontend.viewer.workspace import Workspace


@pytest.fixture(autouse=True)
def _private_recent(tmp_path, monkeypatch):
    """Never touch the real ~/.perfgs/recent.json."""
    monkeypatch.setattr(P, "RECENT_FILE", tmp_path / "recent.json")
    monkeypatch.setattr(P.remember_recent, "__defaults__", (tmp_path / "recent.json",))
    monkeypatch.setattr(P.recent_projects, "__defaults__", (tmp_path / "recent.json",))


def test_round_trip_keeps_everything_and_relativises_paths(tmp_path: Path) -> None:
    data = tmp_path / "site" / "data"
    data.mkdir(parents=True)
    model = tmp_path / "site" / "proj.model.ply"
    model.write_bytes(b"ply")
    proj = P.Project(dataset=str(data), scene_dir=str(data), model=str(model),
                     setup={"preset": "quality", "iters": 20000},
                     origin=(2_717_000.0, 1_092_000.0, 300.0), crs=geo.LV95,
                     camera=P.SavedView("Camera", (1, 2, 3), (0, 0, 1), (0, 1, 0), 5.0, 40.0),
                     views=[P.SavedView("Top", (0, 0, 9), (0, 0, -1), (0, 1, 0))],
                     measurements={"items": [], "scale": 1.0}, notes="survey 2026")
    path = P.save_project(proj, tmp_path / "site" / "proj")
    assert path.suffix == ".perfgs"
    raw = json.loads(path.read_text())
    assert raw["format"] == P.PROJECT_FORMAT and raw["model"] == "proj.model.ply"
    assert raw["dataset"] == "data"

    # Move the whole folder: relative paths still resolve.
    moved = tmp_path / "moved"
    (tmp_path / "site").rename(moved)
    back = P.load_project(moved / "proj.perfgs")
    assert Path(back.model) == (moved / "proj.model.ply").resolve()
    assert Path(back.dataset) == (moved / "data").resolve()
    assert back.setup == {"preset": "quality", "iters": 20000}
    assert back.origin == (2_717_000.0, 1_092_000.0, 300.0) and back.crs == geo.LV95
    assert back.camera.fovy == 40.0 and back.views[0].name == "Top" and back.notes == "survey 2026"


def test_paths_outside_the_project_stay_absolute(tmp_path: Path) -> None:
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    path = P.save_project(P.Project(dataset=str(outside)), tmp_path / "p" / "x.perfgs")
    assert Path(json.loads(path.read_text())["dataset"]).is_absolute()


def test_rejects_foreign_and_newer_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.perfgs"
    bad.write_text(json.dumps({"format": "something-else"}))
    with pytest.raises(ValueError):
        P.load_project(bad)
    newer = tmp_path / "newer.perfgs"
    newer.write_text(json.dumps({"format": P.PROJECT_FORMAT, "version": P.PROJECT_VERSION + 1}))
    with pytest.raises(ValueError):
        P.load_project(newer)


def test_recent_list_is_most_recent_first_and_deduplicated(tmp_path: Path) -> None:
    store = tmp_path / "recent.json"
    a = P.save_project(P.Project(), tmp_path / "a.perfgs")
    b = P.save_project(P.Project(), tmp_path / "b.perfgs")
    P.remember_recent(a, store)
    assert P.recent_projects(store) == [str(a), str(b)]
    a.unlink()
    assert P.recent_projects(store) == [str(b)]     # missing files drop out


def test_model_path_naming() -> None:
    assert P.model_path_for("x/site.perfgs").name == "site.model.ply"
    assert P.project_path("x/site").name == "site.perfgs"


def _rig() -> CameraRig:
    rig = CameraRig(fovy=50.0, render_size=(640, 480))
    rng = np.random.default_rng(1)
    rig.set_scene_points(np.c_[rng.uniform(-10, 10, (5000, 2)), rng.normal(0, 0.2, 5000)])
    rig.frame_scene()
    return rig


def test_workspace_round_trips_through_a_project(tmp_path: Path) -> None:
    ws = Workspace(_rig())
    ws.set_georef((2_717_000.0, 1_092_000.0, 300.0), geo.LV95)
    ws.measures.set_tool(M.DISTANCE)
    ws.measures.add_point((0, 0, 0))
    ws.measures.add_point((3, 4, 0))
    ws.save_view("Overview")
    ws.clip.enabled, ws.clip.yaw_deg = True, 30.0
    ws.map.source = "osm"
    eye = ws.rig.cam.eye.copy()
    path = P.save_project(ws.to_project(P.Project()), tmp_path / "w.perfgs")

    other = Workspace(_rig())
    other.rig.cam.orbit(70, 20)
    other.from_project(P.load_project(path))
    assert other.georef.crs == geo.LV95 and other.georef.origin[0] == 2_717_000.0
    assert len(other.measures.items) == 1 and other.views[0].name == "Overview"
    assert other.clip.enabled and other.clip.yaw_deg == 30.0 and other.map.source == "osm"
    assert np.allclose(other.rig.cam.eye, eye, atol=1e-6)
    # Projected CRS: the camera levels against true Z-up.
    assert np.allclose(other.rig.cam.world_down, [0, 0, -1])
    assert np.allclose(other.vertical(), [0, 0, 1])


def test_fly_to_and_tour_reach_their_targets() -> None:
    ws = Workspace(_rig())
    start = ws.current_view("a")
    ws.rig.cam.orbit(90, 0)
    target = ws.current_view("b")
    ws.views = [start, target]
    ws.go_to(start, duration=0.5)
    for _ in range(20):
        ws.update(0.05)
    assert ws.fly is None and np.allclose(ws.rig.cam.eye, start.eye, atol=1e-6)
    assert ws.start_tour() and ws.tour == 0
    for _ in range(200):
        ws.update(0.05)
    assert ws.tour in (0, 1)                 # cycling between the two views
    ws.stop_tour()
    assert ws.tour == -1 and ws.fly is None


def test_projector_puts_the_pivot_at_the_viewport_centre() -> None:
    from trainer.frontend.viewer.ui.dock import Rect
    ws = Workspace(_rig())
    vp = Rect(100.0, 50.0, 800.0, 600.0)
    x, y, depth = ws.projector(vp)(ws.rig.cam.pivot)
    assert x == pytest.approx(500.0) and y == pytest.approx(350.0) and depth > 0
    assert ws.projector(vp)(ws.rig.cam.eye - ws.rig.cam.forward) is None
    # A ray through a projected point comes back to it.
    p = ws.rig.cam.pivot + ws.rig.cam.right * 2.0
    px, py, _ = ws.projector(vp)(p)
    d = ws.rig.ray(px, py, vp)
    v = p - ws.rig.cam.eye
    assert np.allclose(d, v / np.linalg.norm(v), atol=1e-6)


def test_training_setup_restore_is_verbatim() -> None:
    from trainer.frontend.settings import SceneScale, TrainingSetup
    setup = TrainingSetup()
    setup.set_scene(SceneScale(images=530, points=800_000))
    skipped = setup.restore({"preset": "quality", "iters": 12345, "max_splats": 7_000_000,
                             "no_such_setting": 1, "densify_to": "oops"})
    assert setup.get("preset") == "quality" and setup.get("iters") == 12345
    assert setup.get("max_splats") == 7_000_000
    assert set(skipped) == {"no_such_setting", "densify_to"}
