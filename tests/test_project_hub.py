# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""End to end through the hub's commands: open a .ply, measure, save a project, reopen it,
and export a cropped copy -- with a real (windowless) viewer on the GPU."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trainer.data.ply import load_ply, write_gaussian_ply
from trainer.frontend import hub as hub_module, project as P, project_hub
from trainer.frontend.cli import build_parser
from trainer.frontend.hub import TrainingHub
from trainer.frontend.viewer import measure as M
from trainer.frontend.viewer.session import MODE_HUB, Session
from trainer.frontend.viewer.viewer import Viewer
from trainer.frontend.viewer.viewer_control import ViewerSession


@pytest.fixture(autouse=True)
def _private_recent(tmp_path, monkeypatch):
    monkeypatch.setattr(P.remember_recent, "__defaults__", (tmp_path / "recent.json",))
    monkeypatch.setattr(P.recent_projects, "__defaults__", (tmp_path / "recent.json",))


def _write_model(path: Path, n_side: int = 10) -> None:
    xs = np.linspace(-2, 2, n_side)
    gx, gy = np.meshgrid(xs, xs)
    n = gx.size
    g = np.zeros(n, dtype=[("mean", "<f4", 3), ("log_scale", "<f4", 3), ("rot_quat", "<f4", 4),
                           ("opacity", "<f4"), ("sh0", "<f4", 3)])
    g["mean"] = np.c_[gx.ravel(), gy.ravel(), np.zeros(n)]
    g["log_scale"] = np.log(0.1)
    g["rot_quat"][:, 0] = 1.0
    g["opacity"] = 2.0
    write_gaussian_ply(g, path)
    path.with_name(path.stem + ".origin.json").write_text(
        '{"origin": [2717000.0, 1092000.0, 300.0]}')


def _hub(gpu_device, monkeypatch):
    state = Session(MODE_HUB)
    viewer = Viewer(gpu_device, width=64, height=64, max_splats=16, state=state)
    session = ViewerSession(viewer)
    app = SimpleNamespace(_viewer=session, viewer=session, pipeline=None,
                          args=build_parser().parse_args(["--hub"]),
                          _release_run_resources=lambda: None)
    monkeypatch.setattr(hub_module.time, "sleep", lambda s: None)
    return state, viewer, TrainingHub(app)


def test_open_measure_save_reopen_and_export(gpu_device, tmp_path, monkeypatch) -> None:
    state, viewer, hub = _hub(gpu_device, monkeypatch)
    model = tmp_path / "site.ply"
    _write_model(model)

    # Dropping a .ply opens it as a model (no dataset), georeferenced from its sidecar.
    hub._hub_dropped(str(model))
    snap = state.snapshot()
    assert snap.has_result and not snap.unexported and snap.result.splats == 100
    ws = viewer.workspace
    assert ws.georef.crs == "EPSG:2056" and ws.georef.origin[0] == 2_717_000.0

    ws.measures.set_tool(M.DISTANCE)
    ws.measures.add_point((0, 0, 0))
    ws.measures.add_point((3, 4, 0))
    ws.save_view("Overview")

    target = tmp_path / "proj" / "site"
    monkeypatch.setattr(project_hub, "_dialog", lambda kind, filters: target)
    state.request("save_project")
    alive = iter((True, False))
    monkeypatch.setattr(viewer, "is_alive", lambda: next(alive))
    hub._hub_choose_scene(None)
    saved = target.with_suffix(".perfgs")
    assert saved.is_file() and hub.projects.path == saved.resolve()
    assert P.load_project(saved).model == str(model.resolve())   # not copied

    # Reopen: everything comes back on a cleared session.
    hub._hub_clear_session(notify=False)
    assert not viewer.workspace.measures.items and not state.snapshot().has_result
    hub._hub_dropped(str(saved))
    assert state.snapshot().result.splats == 100
    assert len(viewer.workspace.measures.items) == 1
    assert viewer.workspace.views[0].name == "Overview"
    assert M.metrics(viewer.workspace.measures.items[0], viewer.workspace.vertical())["length"] \
        == pytest.approx(5.0)

    # Export from the file with the clip box cropping it to x < 0.
    ws = viewer.workspace
    ws.clip.enabled, ws.clip.export_crop = True, True
    ws.clip.center, ws.clip.half = np.array([-1.5, 0.0, 0.0]), np.array([1.5, 5.0, 5.0])
    out = tmp_path / "export" / "cropped.ply"
    out.parent.mkdir()
    monkeypatch.setattr(hub_module, "_save_ply_dialog", lambda platform, filters: out)
    assert hub._hub_export_ply()
    kept = load_ply(out)["means"]
    assert 0 < len(kept) < 100 and np.all(kept[:, 0] < 0)
    assert out.with_name("cropped.origin.json").is_file()


def test_recentre_offset_only_for_world_coordinates():
    import numpy as np
    from trainer.frontend.project_hub import recentre_offset
    rng = np.random.default_rng(0)
    local = rng.normal(size=(1000, 3)) * 50
    assert recentre_offset(local) is None
    world = local + np.array([2_713_420.4, 1_091_064.7, 295.2])
    shift = recentre_offset(world)
    assert shift is not None and all(float(v).is_integer() for v in shift)
    assert np.abs(np.median(world - np.asarray(shift), axis=0)).max() < 10.0
