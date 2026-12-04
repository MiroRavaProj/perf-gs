# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Background project autosave."""
from __future__ import annotations

import json
import time

from trainer.frontend.autosave import Autosaver, auto_project_path, comparable


def test_autosave_writes_only_on_change(tmp_path):
    path = tmp_path / "p.perfgs"
    state = {"views": 1}

    def capture():
        return path, json.dumps({"views": state["views"], "saved": time.time()})
    saver = Autosaver(capture, log=lambda _m: None)
    assert saver.tick()
    assert not saver.tick()
    state["views"] = 2
    assert saver.tick()
    assert json.loads(path.read_text())["views"] == 2
    assert not list(tmp_path.glob("*.tmp"))
    saver.enabled = False
    state["views"] = 3
    assert not saver.tick()


def test_autosave_survives_a_failing_capture(tmp_path):
    def capture():
        raise RuntimeError("viewer closed")
    assert not Autosaver(capture, log=lambda _m: None).tick()


def test_autosave_model_is_atomic(tmp_path):
    saver = Autosaver(lambda: None, log=lambda _m: None)
    target = tmp_path / "p.model.ply"
    seen = []

    def write(tmp):
        assert not target.exists()
        tmp.write_bytes(b"ply")
    saver.save_model(write, target, seen.append)
    saver.wait_model()
    assert target.read_bytes() == b"ply" and seen == [target]

    def broken(tmp):
        tmp.write_bytes(b"half")
        raise OSError("disk full")
    saver.save_model(broken, tmp_path / "q.model.ply", seen.append)
    saver.wait_model()
    assert not (tmp_path / "q.model.ply").exists()
    assert not list(tmp_path.glob("*partial*"))


def test_auto_project_names_are_unique(tmp_path):
    a = auto_project_path("my scene", tmp_path)
    a.write_text("{}")
    b = auto_project_path("my scene", tmp_path)
    assert a != b and b.name == "my scene_2.perfgs"
    assert auto_project_path("../", tmp_path).name == "untitled.perfgs"
    assert comparable('{"a": 1, "saved": 5}') == comparable('{"saved": 9, "a": 1}')
