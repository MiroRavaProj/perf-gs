# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

from pathlib import Path

import numpy as np

from trainer.survey import keystone as K
from trainer.survey.engine import SurveyEngine, SurveyOptions
from trainer.survey.photos import Photo


def _photo(yaw=0.0, pitch=-90.0, roll=None, lon=9.0, lat=44.0) -> Photo:
    return Photo(path=Path("a.jpg"), name="a.jpg", lat=lat, lon=lon, alt=100.0, width=4000,
                 height=3000, stream="", order=0.0, pitch=pitch, yaw=yaw, roll=roll,
                 xyz=(1.0, 2.0, 100.0))


def test_start_pose_of_a_straight_down_photo_facing_north():
    rot, pos = K.start_poses([_photo()], zone=32)
    np.testing.assert_allclose(rot[0], [[1, 0, 0], [0, -1, 0], [0, 0, -1]], atol=1e-9)
    np.testing.assert_allclose(pos[0], [1, 2, 100])


def test_start_pose_looks_along_the_yaw():
    rot, _ = K.start_poses([_photo(yaw=90.0, pitch=-45.0)], zone=32)
    np.testing.assert_allclose(rot[0][2], [np.sqrt(0.5), 0, -np.sqrt(0.5)], atol=1e-9)
    assert np.isclose(np.linalg.det(rot[0]), 1.0)


def test_a_flipped_gimbal_turns_the_photo_half_round():
    flipped, _ = K.start_poses([_photo(yaw=25.0, roll=180.0)], zone=32)
    turned, _ = K.start_poses([_photo(yaw=205.0)], zone=32)
    np.testing.assert_allclose(flipped, turned, atol=1e-9)


def test_photos_without_gimbal_angles_cannot_start():
    assert K.can_start([_photo()])
    assert not K.can_start([_photo(), _photo(yaw=None)])


def _engine(tmp_path, monkeypatch, refine):
    log = []
    e = SurveyEngine([tmp_path], tmp_path / "out", "colmap", SurveyOptions(), log.append)
    p = _photo()
    e.photos.photos, e.photos.look = {p.name: p}, {p.name: np.zeros(2)}
    e.frame = type("Frame", (), {"zone": 32})()
    monkeypatch.setattr(K, "python", lambda: Path("python"))
    monkeypatch.setattr(e.keystone, "refine", refine)
    return e, log


def test_keystone_is_the_default_aligner():
    assert SurveyOptions().aligner == "keystone"
    assert SurveyOptions().chunk_photos == 1000


def test_a_failed_keystone_leaves_the_survey_to_colmap(tmp_path, monkeypatch):
    def fail(*_a):
        raise K.KeystoneError("out of memory")

    e, log = _engine(tmp_path, monkeypatch, fail)
    assert e._align_keystone(["a.jpg"], tmp_path / "sparse") is None
    assert "using COLMAP" in log[-1]


def test_a_rejected_keystone_model_leaves_nothing_behind(tmp_path, monkeypatch):
    e, _ = _engine(tmp_path, monkeypatch, lambda *_a: None)

    def place(_sparse):
        e.sites.append({})
        e.placed_names.append("a.jpg")
        raise RuntimeError("the alignment does not agree with the photos' GPS")

    monkeypatch.setattr(e, "_place", place)
    assert e._align_keystone(["a.jpg"], tmp_path / "sparse") is None
    assert e.sites == [] and e.placed_names == []


def test_without_keystone_installed_the_survey_uses_colmap(tmp_path, monkeypatch):
    e, log = _engine(tmp_path, monkeypatch, lambda *_a: None)
    monkeypatch.setattr(K, "python", lambda: None)
    assert e._align_keystone(["a.jpg"], tmp_path / "sparse") is None
    assert "not installed" in log[-1]


def test_busy_photos_keep_their_largest_features(tmp_path, monkeypatch):
    import sqlite3

    import numpy as np

    from trainer.survey import sfm

    monkeypatch.setattr(sfm, "HARD_MAX_FEATURES", 2)
    colmap = sfm.Colmap("colmap", tmp_path, tmp_path, print)
    db = sqlite3.connect(colmap.database)
    db.execute("create table images (image_id integer, name text)")
    for table in ("keypoints", "descriptors"):
        db.execute(f"create table {table} (image_id integer, rows integer, cols integer, data blob)")
    points = np.zeros((3, 6), np.float32)
    points[:, 0] = [10, 11, 12]
    points[:, 2] = points[:, 5] = [3, 1, 2]
    described = np.repeat(np.array([[0], [1], [2]], np.uint8), 128, axis=1)
    for image, name in ((1, "new.jpg"), (2, "matched.jpg")):
        db.execute("insert into images values (?, ?)", (image, name))
        db.execute("insert into keypoints values (?, 3, 6, ?)", (image, points.tobytes()))
        db.execute("insert into descriptors values (?, 3, 128, ?)", (image, described.tobytes()))
    db.commit()
    db.close()

    colmap._trim({"matched.jpg"})

    db = sqlite3.connect(colmap.database)
    rows, data = db.execute("select rows, data from keypoints where image_id = 1").fetchone()
    assert rows == 2
    assert np.frombuffer(data, np.float32).reshape(2, 6)[:, 0].tolist() == [10, 12]
    rows, data = db.execute("select rows, data from descriptors where image_id = 1").fetchone()
    assert np.frombuffer(data, np.uint8).reshape(rows, 128)[:, 0].tolist() == [0, 2]
    assert db.execute("select rows from keypoints where image_id = 2").fetchone()[0] == 3
    db.close()


def test_the_cameras_file_waits_for_its_reader(tmp_path):
    import threading

    from trainer.survey.engine import replace_file

    new, old = tmp_path / "new", tmp_path / "old"
    old.write_text("old")
    new.write_text("new")
    reader = old.open()
    threading.Timer(0.2, reader.close).start()
    assert replace_file(new, old)
    assert old.read_text() == "new"


def test_larger_photos_scale_the_lens():
    from trainer.survey.sharp import scaled_cameras, size_for

    cams = [(1, 1, 1000, 500, (800.0, 810.0, 500.0, 250.0)),
            (2, 2, 1000, 500, (800.0, 500.0, 250.0, 0.1))]
    out = scaled_cameras(cams, {1: (2000, 1000), 2: (3000, 1500)})
    assert out[0] == (1, 1, 2000, 1000, (1600.0, 1620.0, 1000.0, 500.0))
    assert out[1] == (2, 2, 3000, 1500, (2400.0, 1500.0, 750.0, 0.1))
    assert size_for("2x", 250, 5472, 127 * 2**30) == 3200
    assert 3200 < size_for("full", 250, 5472, 127 * 2**30) < 5472
    assert size_for("full", 250, 5472, 16 * 2**30) < 3200
    assert size_for("2x", 250, 2048, None) == 2048


def test_a_loaded_model_does_not_lock_its_file(tmp_path):
    import numpy as np

    from trainer.data.ply import load_ply, write_snapshot_ply

    n = 5
    data = {"means": np.zeros((n, 3), np.float32), "log_scales": np.zeros((n, 3), np.float32),
            "rot_quats": np.tile(np.float32([1, 0, 0, 0]), (n, 1)), "features_rest": None,
            "opacities": np.full(n, 0.5, np.float32), "color_logits": np.zeros((n, 3), np.float32),
            "filter_3d": np.ones(n, np.float32), "mip_kernel_size": 0.1, "active_sh_degree": 0}
    path = tmp_path / "model.ply"
    write_snapshot_ply(data, path)
    loaded = load_ply(path)
    write_snapshot_ply(loaded, path)
    assert len(loaded["means"]) == n
