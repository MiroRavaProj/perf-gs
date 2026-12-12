"""Aertak Reality Studio: projects, tools, queue and web access, without a GPU."""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import numpy as np
import pytest

from aertak import config, tools
from aertak.library import Library
from aertak.projects import MODEL, inside, safe_name

SRC = str(Path(__file__).resolve().parents[1] / "src")
DUMMY = '''
import time
from aertak.tools import ALIGN, Setting, Tool
def run(job):
    print("hello from the dummy")
    for _ in range(int(job.settings["turns"])):
        job.progress(0.5, "waiting")
        job.check()
        time.sleep(0.1)
    job.result(note="made")
TOOL = Tool(name="dummy", title="Dummy", step=ALIGN, run=run,
            settings=(Setting("turns", "Turns", 1, minimum=1, maximum=600),))
'''


@pytest.fixture
def home(tmp_path, monkeypatch):
    place = tmp_path / "home"
    (place / "tools").mkdir(parents=True)
    (place / "tools" / "dummy.py").write_text(DUMMY)
    monkeypatch.setattr(config, "HOME", place)
    monkeypatch.setenv("AERTAK_HOME", str(place))
    monkeypatch.setenv("PYTHONPATH", SRC)
    config.change(projects=str(tmp_path / "projects"))
    tools.all_tools(reload=True)
    yield place
    monkeypatch.undo()
    tools.all_tools(reload=True)


@pytest.fixture
def lib(home):
    library = Library()
    library.queue.start()
    yield library
    library.queue.close()


def photos(folder: Path, n: int = 3) -> str:
    from PIL import Image
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("RGB", (32, 24), (i, 80, 90)).save(folder / f"p{i}.jpg")
    return str(folder)


def ready(lib, tmp_path, name="Field"):
    project = lib.create(name)
    lib.add_folders(project, "chunk-1", [photos(tmp_path / "shots")])
    until(lambda: project.photo_count("chunk-1") == 3 and not project.chunk("chunk-1").get("adding"))
    return project


def until(what, seconds=40.0):
    end = time.time() + seconds
    while not what():
        assert time.time() < end, "it never happened"
        time.sleep(0.05)


def run_dummy(lib, project, turns=1):
    return lib.run(project, "chunk-1", steps=[{"tool": "dummy", "settings": {"turns": turns}}], realign=True)


def test_one_file_adds_a_tool(lib, tmp_path):
    assert "dummy" in tools.all_tools()
    project = ready(lib, tmp_path)
    run = run_dummy(lib, project)
    until(lambda: run["state"] not in ("queued", "running"))
    assert run["state"] == "done"
    item = project.item("chunk-1", run["alignment"])
    assert item["note"] == "made" and item["state"] == "done"
    assert "hello from the dummy" in lib.log(project, "chunk-1", run["alignment"])["text"]


def test_stop_then_resume(lib, tmp_path):
    project = ready(lib, tmp_path)
    run = run_dummy(lib, project, turns=30)
    until(lambda: run["steps"][0]["fraction"] > 0)
    lib.queue.stop(run["id"])
    until(lambda: run["state"] == "stopped")
    lib.queue.resume(run["id"])
    until(lambda: run["state"] == "done")


def test_runs_of_one_chunk_take_turns(lib, tmp_path):
    project = ready(lib, tmp_path)
    first, second = run_dummy(lib, project, 10), run_dummy(lib, project, 1)
    until(lambda: first["state"] == "running")
    assert second["state"] == "queued"
    until(lambda: second["state"] == "done")
    assert first["state"] == "done" and first["alignment"] != second["alignment"]


def test_a_queue_survives_the_service(lib, tmp_path):
    project = ready(lib, tmp_path)
    run_dummy(lib, project, 600)
    until(lambda: lib.queue.runs[0]["state"] == "running")
    lib.queue.close()
    again = Library()
    assert [r["state"] for r in again.queue.runs] == ["queued"]
    assert again.find("Field").id == project.id


def test_models_never_share_a_folder(lib, tmp_path):
    project = ready(lib, tmp_path)
    made = [project.new_item("chunk-1", MODEL, "x")["id"] for _ in range(3)]
    assert len({project.item_folder("chunk-1", m) for m in made}) == 3


def test_photos_are_never_changed(lib, tmp_path):
    before = {p.name: p.read_bytes() for p in Path(photos(tmp_path / "shots")).iterdir()}
    ready(lib, tmp_path)
    assert {p.name: p.read_bytes() for p in (tmp_path / "shots").iterdir()} == before


def test_presets_use_known_tools(home):
    from aertak.presets import clean_steps, presets
    for preset in presets().values():
        assert clean_steps(preset["steps"])
    with pytest.raises(ValueError):
        clean_steps([{"tool": "ortho"}, {"tool": "keystone"}])
    with pytest.raises(ValueError):
        clean_steps([{"tool": "perfgs", "settings": {"quality": "nonsense"}}])


@pytest.mark.parametrize("path", ["../x", "a/../../x", "C:/Windows/win.ini", "/etc/passwd", "..\\x"])
def test_paths_stay_inside(tmp_path, path):
    with pytest.raises(ValueError):
        inside(tmp_path, path)


def test_safe_names():
    for name in ("../../a", "a:b*c", "CON", "..", "x" * 400):
        safe = safe_name(name)
        assert not set(safe) & set('\\/:*?"<>|') and safe not in ("..", "CON") and len(safe) < 200


def test_logins(home):
    from aertak.users import Users
    users = Users()
    with pytest.raises(ValueError):
        users.set_password("admin", "short")
    users.set_password("admin", "long enough for a test")
    assert users.login("admin", "wrong", "a") is None
    assert users.of_session(users.login("admin", "long enough for a test", "a")) == "admin"
    for _ in range(8):
        users.login("admin", "wrong", "b")
    with pytest.raises(ValueError):
        users.login("admin", "long enough for a test", "b")
    assert "long enough" not in (home / "users.json").read_text()


def test_network_needs_a_login(home):
    from types import SimpleNamespace

    from aertak.users import Users
    from aertak.web.api import make_app
    from aertak.views import Views
    library = Library()
    app = make_app(SimpleNamespace(views=Views(library), library=library, users=Users(), token="t", touched=0.0),
                   local=False)
    every = app.openapi()["paths"]
    paths = [r for r in every if r not in ("/api/v1/login", "/api/v1/logout") and not r.startswith("/s/")]
    assert len(paths) > 20
    import asyncio

    async def ask(method, path):
        got = []
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(message):
            got.append(message)
        await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
                   "path": path, "raw_path": path.encode(), "query_string": b"", "headers": [],
                   "scheme": "http", "server": ("pc", 80), "client": ("a", 1)}, receive, send)
        return got[0]["status"]

    for path, methods in app.openapi()["paths"].items():
        if path in paths:
            for method in methods:
                assert asyncio.run(ask(method.upper(), path.replace("{", "").replace("}", ""))) == 401, path
    for path in (r for r in every if r.startswith("/s/")):
        numbers = path.replace("{z}", "1").replace("{x}", "1").replace("{y}", "1")
        assert asyncio.run(ask("GET", numbers)) == 404, path


def test_geotiff_reads_back(tmp_path):
    from PIL import Image

    from aertak.work.geotiff import GeoTiff
    picture = np.random.default_rng(1).integers(0, 255, (1300, 700, 3), np.uint8)
    with GeoTiff(tmp_path / "a.tif", 700, 1300, 3, "u1", 500000.0, 4900000.0, 0.05, 32632) as tif:
        for y in range(0, 1300, 333):
            tif.add(picture[y:y + 333])
    with Image.open(tmp_path / "a.tif") as image:
        assert np.array_equal(np.asarray(image), picture)
        assert image.tag_v2[33550][0] == 0.05 and 32632 in image.tag_v2[34735]


def test_map_tiles_land_where_they_should(tmp_path):
    import io
    import math

    from PIL import Image

    from aertak.maptiles import Tiles
    from aertak.work.geotiff import GeoTiff
    from trainer.frontend.geo import utm_to_wgs84
    w, h, x0, y1, pixel = 1500, 1200, 645000.0, 4950000.0, 0.1
    picture = np.zeros((h, w, 4), np.uint8)
    picture[...] = (20, 60, 20, 255)
    picture[595:606, 895:906] = (255, 0, 0, 255)
    with GeoTiff(tmp_path / "o.tif", w, h, 4, "u1", x0, y1, pixel, 32632) as tif:
        tif.add(picture)
    tiles = Tiles()
    about = tiles.about([tmp_path / "o.tif"], tmp_path / "levels")
    lon, lat = utm_to_wgs84(x0 + 90.05, y1 - 60.05, 32, False)
    for z in (about["maxzoom"], about["maxzoom"] - 1):
        at = [(lon + 180) / 360 * 2 ** z,
              (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 2 ** z]
        png = tiles.png([tmp_path / "o.tif"], tmp_path / "levels", z, int(at[0]), int(at[1]))
        seen = np.asarray(Image.open(io.BytesIO(png)))
        red, _, _, alpha = seen[int(at[1] % 1 * 256), int(at[0] % 1 * 256)]
        assert red > 150 and alpha == 255
    assert tiles.png([tmp_path / "o.tif"], tmp_path / "levels", 18, 0, 0) is None


def test_surface_gaps_are_not_heights(tmp_path):
    from aertak.maptiles import _half
    block = np.array([[[10.0], [-9999.0]], [[20.0], [-9999.0]]], np.float32)
    assert _half(block, -9999.0)[0, 0, 0] == 15
    assert _half(np.full((2, 2, 1), -9999.0, np.float32), -9999.0)[0, 0, 0] == -9999


def test_a_share_link_can_be_cancelled(lib):
    from aertak.views import Views
    project = type("P", (), {"id": "p"})()
    views = Views(lib)
    views.model = lambda *a: {"id": "m"}
    views.scene = lambda *a: {}
    views.library.find = lambda _id: project
    token = views.share(project, "c", "m")["token"]
    assert len(token) >= 20 and views.share(project, "c", "m")["token"] == token
    assert Views(lib).shares[token]["item"] == "m"
    assert views.shared(token)[0] is project
    views.unshare(token)
    with pytest.raises(ValueError):
        views.shared(token)


def test_users_may_do_only_what_they_are_given(home, tmp_path):
    from types import SimpleNamespace

    from aertak.users import Users
    from aertak.views import Views
    from aertak.web.api import NEEDS, make_app
    library, users = Library(), Users()
    mine, other = library.create("Mine", str(tmp_path / "x")), library.create("Other", str(tmp_path / "x"))
    word = "long enough for a test"
    users.set_password("boss", word)
    users.add("anna", word, ["download", "run", "upload"], [mine.id])
    app = make_app(SimpleNamespace(views=Views(library), library=library, users=users, token="t", touched=0.0),
                   local=False)
    import asyncio
    import json

    async def call(session, method, path, body=None, key=""):
        got, sent = [], json.dumps(body).encode() if body is not None else b""
        head = [(b"cookie", f"aertak_session={session}".encode()), (b"content-type", b"application/json")]
        if key:
            head.append((b"authorization", f"Bearer {key}".encode()))
        async def receive():
            return {"type": "http.request", "body": sent, "more_body": False}
        async def send(message):
            got.append(message)
        await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
                   "path": "/api/v1" + path, "raw_path": path.encode(), "query_string": b"", "headers": head,
                   "scheme": "http", "server": ("pc", 80), "client": ("a", 1)}, receive, send)
        return got[0]["status"], json.loads(b"".join(m.get("body", b"") for m in got[1:]))

    def ask(*a, **k):
        return asyncio.run(call(*a, **k))

    known = {(m.upper(), r.removeprefix("/api/v1")) for r, ms in app.openapi()["paths"].items() for m in ms}
    assert {(m, r.replace(":path", "")) for m, r in NEEDS} <= known
    boss, anna = users.login("boss", word, "a"), users.login("anna", word, "a")
    assert [p["name"] for p in ask(anna, "GET", "/projects")[1]] == ["Mine"]
    assert len(ask(boss, "GET", "/projects")[1]) == 2
    for name in (other.id, "Other", "Nothing"):
        assert ask(anna, "GET", f"/projects/{name}") == (404, {"detail": "no such project"})
    assert ask(anna, "POST", "/runs", {"project": "Other", "preset": "fast-gs"})[0] == 404
    eve = {"name": "eve", "password": word, "permissions": ["admin"]}
    for method, path, body in (
            ("DELETE", f"/projects/{mine.id}", None), ("GET", "/users", None), ("GET", "/keys", None),
            ("POST", "/keys", {"name": "k"}), ("POST", "/users", eve), ("GET", "/shares", None),
            ("PATCH", "/users/anna", {"permissions": ["admin"]}), ("DELETE", "/users/boss", None)):
        assert ask(anna, method, path, body)[0] == 403, path
    key = users.new_key("program")
    assert len(ask("", "GET", "/projects", key=key)[1]) == 2
    assert ask("", "POST", "/users", eve, key=key)[0] == 403
    assert ask(anna, "GET", "/preferences") == (200, {"region_points": 90})
    assert ask(anna, "PATCH", "/preferences", {"region_points": 75}) == (200, {"region_points": 75})
    assert ask("", "PATCH", "/preferences", {"region_points": 80}, key=key) == (200, {"region_points": 80})
    assert ask(anna, "PATCH", "/preferences", {"region_points": 20})[0] == 422
    assert config.settings()["region_points"] == 80
    made = ask(anna, "POST", "/projects", {"name": "Hers"})
    assert made[0] == 200 and ask(anna, "GET", f"/projects/{made[1]['id']}")[0] == 200

    assert ask(boss, "POST", "/users", {"name": "Eve", "password": word, "permissions": []})[0] == 200
    assert ask(boss, "POST", "/users", {"name": "eve", "password": word, "permissions": []})[0] == 400
    assert ask(boss, "POST", "/users", {"name": "a/b", "password": word, "permissions": []})[0] == 400
    assert ask(boss, "DELETE", "/users/boss")[0] == 400
    assert ask(boss, "PATCH", "/users/boss", {"permissions": []})[0] == 400
    assert ask(boss, "PATCH", "/users/anna", {"projects": None})[0] == 200
    assert len(ask(anna, "GET", "/projects")[1]) == 3
    assert ask(boss, "PATCH", "/users/anna", {"password": word + "2"})[0] == 200
    assert ask(anna, "GET", "/projects")[0] == 401
    session = users.login("eve", word, "a")
    assert ask(session, "POST", "/projects", {"name": "No"})[0] == 403
    assert ask(session, "PATCH", "/preferences", {"region_points": 75})[0] == 403
    assert "hash" not in json.dumps(ask(boss, "GET", "/users")[1])
    assert ask(boss, "DELETE", "/users/eve")[0] == 200 and ask(session, "GET", "/me")[0] == 401


def test_old_users_are_administrators(home):
    from aertak.users import Users
    users = Users()
    users.set_password("admin", "long enough for a test")
    for old in ("permissions", "projects"):
        del users.data["users"]["admin"][old]
    users._save()
    assert "admin" in Users().rights("admin")["permissions"]
    with pytest.raises(ValueError):
        Users().remove("admin")


MAKERS = """
from pathlib import Path
from aertak.tools import DSM, ORTHO, TRAIN, Tool
def train(job):
    Path(job["model"], "model.ply").write_text("ply")
def product(name):
    def run(job):
        folder = Path(job["model"], "ortho")
        folder.mkdir(exist_ok=True)
        (folder / name).write_text(job["source"])
    return run
TOOLS = [Tool(name="t", title="T", step=TRAIN, run=train),
         Tool(name="o", title="O", step=ORTHO, run=product("orthophoto.tif")),
         Tool(name="d", title="D", step=DSM, run=product("orthophoto_dsm.tif"))]
"""


def test_every_step_can_run_by_itself(home, tmp_path):
    (home / "tools" / "makers.py").write_text(MAKERS)
    tools.all_tools(reload=True)
    lib = Library()
    lib.queue.start()
    try:
        project = ready(lib, tmp_path)

        def chunk():
            return lib.full(project)["chunks"][0]

        def step(tool, source=""):
            run = lib.run(project, "chunk-1", steps=[{"tool": tool}], source=source)
            until(lambda: run["state"] not in ("queued", "running"))
            assert run["state"] == "done" and len(run["steps"]) == 1, run["error"]
            return run

        why = {k: v["why"] for k, v in chunk()["steps"].items()}
        assert not why["align"] and why["train"] and why["ortho"] and why["dsm"]
        with pytest.raises(ValueError, match="train a model first"):
            lib.run(project, "chunk-1", steps=[{"tool": "o"}])
        step("dummy")
        assert not chunk()["steps"]["train"]["why"] and chunk()["steps"]["dsm"]["why"]
        first, second = step("t")["model"], step("t")["model"]
        assert first != second and chunk()["base"]["model"] == second
        step("d", first)
        items = {i["id"]: i for i in chunk()["items"]}
        assert items[first]["made"] == ["dsm"] and items[second]["made"] == []
        step("o", first)
        item = project.item("chunk-1", first)
        assert set(project.rasters(item)) == {"ortho", "dsm"} and item["state"] == "done"
        assert [s["step"] for s in item["steps"]] == ["train", "dsm", "ortho"]
        assert first in project.rasters(item)["ortho"][0].read_text()
    finally:
        lib.queue.close()


def test_orthophoto_and_surface_model_are_separate(home):
    from aertak.presets import BUILT_IN, clean_steps
    makes = {k: {s["step"] for s in clean_steps(v["steps"])} for k, v in BUILT_IN.items()}
    assert "dsm" not in makes["fast-ortho"] | makes["high-res-ortho"]
    assert "ortho" not in makes["fast-dsm"] | makes["high-res-dsm"]
    assert {"ortho", "dsm"} <= makes["balanced"] & makes["maximum"]


def test_a_map_is_prepared_once_though_two_ask(tmp_path):
    import subprocess
    import sys

    from aertak.work.geotiff import GeoTiff
    picture = np.full((2600, 2600, 4), 200, np.uint8)
    with GeoTiff(tmp_path / "o.tif", 2600, 2600, 4, "u1", 645000.0, 4950000.0, 0.1, 32632) as tif:
        tif.add(picture)
    code = (f"import sys; sys.path.insert(0, {SRC!r}); from pathlib import Path; from aertak import maptiles; "
            f"maptiles.build(Path({str(tmp_path / 'o.tif')!r}), Path({str(tmp_path / 'levels')!r}))")
    both = [subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.PIPE) for _ in range(4)]
    for proc in both:
        error = proc.communicate(timeout=60)[1]
        assert proc.returncode == 0, error.decode()
    assert (tmp_path / "levels" / "o.json").is_file() and not list((tmp_path / "levels").glob("*.part"))


def test_background_maps_are_kept_and_unknown_ones_refused(tmp_path, monkeypatch):
    from aertak import basemap
    asked = []

    def fetch(url):
        asked.append(url)
        if "/9/" in url:
            raise OSError("no network")
        return b"\x89PNG picture"

    monkeypatch.setattr(basemap.web_maps, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(basemap.web_maps, "_http_get", fetch)
    assert basemap.tile("osm", 5, 1, 2) == basemap.tile("osm", 5, 1, 2) == b"\x89PNG picture"
    assert len(asked) == 1
    assert basemap.tile("osm", 9, 1, 2) is None and basemap.tile("osm", 9, 1, 2) is None
    assert len(asked) == 2
    assert basemap.tile("../x", 5, 1, 2) is None and basemap.tile("osm", 5, 99, 2) is None
    assert len(asked) == 2
    assert "swisstopo" not in {s["id"] for s in basemap.sources((10.8, 44.6, 10.9, 44.7))}


def test_photos_are_shown_small(home, tmp_path):
    from PIL import Image
    lib = Library()
    project = ready(lib, tmp_path)
    folder = tmp_path / "more"
    folder.mkdir()
    Image.new("RGB", (800, 600), (200, 30, 30)).save(folder / "big.jpg")
    project.chunk("chunk-1")["photos"] = [{"folder": str(folder), "kept": True, "count": 1}]
    lib._photos.clear()
    for _ in range(2):
        with Image.open(io.BytesIO(lib.photo(project, "chunk-1", 0, 240))) as small:
            assert small.size == (240, 180)
    with pytest.raises(ValueError):
        lib.photo(project, "chunk-1", 1, 240)
    lib.queue.close()


def test_a_second_one_knows_about_the_first(home):
    import subprocess
    import sys

    from aertak import single
    assert single.first("studio")
    code = f"import sys; sys.path.insert(0, {SRC!r}); from aertak import single; print(single.first('studio'))"
    said = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**os.environ, "AERTAK_HOME": str(home)})
    assert said.stdout.strip() == "False", said.stderr
    single._held.pop("studio").close()


def flight(yaw_deg=30.0, size=(120.0, 40.0), height=60.0, place=(500.0, -200.0)):
    import math
    t = math.radians(yaw_deg)
    grid = np.stack(np.meshgrid(np.linspace(-0.5, 0.5, 13), np.linspace(-0.5, 0.5, 5)), -1).reshape(-1, 2) * size
    xy = grid @ np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]]) + place
    return np.c_[xy, np.full(len(xy), height)]


def test_the_region_fits_the_cameras_and_their_buffer():
    from aertak.region import around
    eyes = flight()
    found = around(eyes, (0.0, 15.0))
    assert sorted(found.half[:2]) == pytest.approx([50.0, 90.0], abs=0.05)
    assert found.center[:2] == pytest.approx([500.0, -200.0], abs=0.05)
    assert found.contains(eyes).all()
    assert found.contains(np.array([[500.0, -200.0, 0.0]]))[0] and not found.contains([[500.0, -200.0, 95.0]])[0]
    one = around(eyes[:1])
    assert one.half[:2] == pytest.approx([30.0, 30.0])
    rng = np.random.default_rng(0)
    ground = np.c_[eyes[rng.integers(0, len(eyes), 5000), :2] + rng.uniform(-25, 25, (5000, 2)), np.zeros(5000)]
    stray = np.c_[rng.uniform(2000, 9000, (20, 2)), np.zeros(20)]
    wide = around(eyes, (0.0, 15.0), np.vstack([ground, stray]))
    assert wide.contains(eyes).all() and wide.contains(ground).mean() >= 0.9
    assert sorted(wide.half[:2])[1] < 100.0
    plan = np.vstack([ground, stray])
    shares = [around(eyes, (0.0, 15.0), plan, share) for share in (60, 80, 95, 100)]
    for share, r in zip((60, 80, 95, 100), shares):
        assert r.covers(plan).mean() * 100 >= share - 0.1
    assert all((a.half[:2] <= b.half[:2] + 1e-6).all() for a, b in zip(shares, shares[1:]))
    small = around(eyes * 0.02, (0.0, 0.3), np.vstack([ground, stray]) * 0.02)
    assert small.half[:2] == pytest.approx(wide.half[:2] * 0.02, rel=0.01)
    assert small.half[2] < 2.0
    assert found.meets((-1e9, -1e9), (1e9, 1e9)) and not found.meets((700.0, -1e9), (1e9, 1e9))
    assert found.moved((1.0, 2.0, 3.0)).center == pytest.approx(found.center + [1.0, 2.0, 3.0])


def test_a_photo_shows_the_region_where_it_should():
    from aertak.region import Region
    from trainer.data.dataset import simple_camera
    region = Region(np.zeros(3), np.array([10.0, 10.0, 40.0]), 0.0, (-1.0, 1.0))
    above = simple_camera(width=200, height=200, eye=(0.0, 0.0, 30.0), target=(0.001, 0.0, 0.0))
    mask = region.pixels(above)
    assert mask[100, 100] and not mask[2, 2]
    xyz = np.random.default_rng(0).uniform((-9.9, -9.9, -0.9), (9.9, 9.9, 0.9), (500, 3))
    seen = np.c_[xyz, np.ones(500)] @ np.asarray(above.view_matrix, np.float64).T
    clip = seen @ np.asarray(above.proj_matrix, np.float64).T
    px = ((clip[:, :2] / clip[:, 3:]) * 0.5 + 0.5) * 200
    ok = ((px >= 0) & (px < 200)).all(axis=1)
    assert mask[px[ok, 1].astype(int), px[ok, 0].astype(int)].all()
    assert Region(np.zeros(3), np.array([500.0, 500.0, 40.0])).pixels(above) is None
    away = simple_camera(width=200, height=200, eye=(0.0, 0.0, 30.0), target=(0.001, 0.0, 60.0))
    assert not region.pixels(away).any()


def test_a_region_is_the_default_until_it_is_changed(tmp_path, monkeypatch):
    from aertak import region
    place, folder = tmp_path / "place", tmp_path / "item"
    (place / "_survey").mkdir(parents=True)
    folder.mkdir()
    assert region.of(place, folder) is None
    np.savez(place / "_survey" / "cameras.npz", eyes=flight())
    (place / "survey.json").write_text('{"zrange": [0, 12]}')
    usual = region.of(place, folder)
    monkeypatch.setattr(config, "HOME", tmp_path / "home")
    config.change(region_points=60)
    assert region.of(place, folder) is not None
    config.change(region_points=90)
    region.save(folder, region.Region(usual.center, usual.half * 2, usual.yaw_deg))
    assert region.of(place, folder).half == pytest.approx(usual.half * 2, abs=0.01)
    region.forget(folder)
    assert region.of(place, folder).half == pytest.approx(usual.half)
    (folder / "region.json").write_text('{"center": "nonsense"}')
    assert region.of(place, folder).half == pytest.approx(usual.half)
