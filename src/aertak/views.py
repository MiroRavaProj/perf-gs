"""What can be looked at from a browser or another program: a model's 3D scene and its maps, and the
share links that open one model without a login."""
from __future__ import annotations

import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from aertak import basemap, config, region
from aertak.maptiles import Tiles
from aertak.projects import DONE, MODEL, Project, read_report

ROOT = Path(__file__).resolve().parents[2]
LOW_PRIORITY = 0x4000 | 0x08000000
MAPS = {"orthophoto": "Orthophoto", "surface": "Surface model"}


class Views:
    def __init__(self, library) -> None:
        self.library = library
        self.tiles = Tiles()
        self._lock = threading.RLock()
        self._making: dict[str, dict] = {}
        self._turn = threading.Lock()
        self._file = config.HOME / "shares.json"
        self.shares: dict[str, dict] = config.read_json(self._file) or {}

    def model(self, project: Project, chunk: str, item: str) -> dict:
        found = project.item(chunk, item)
        if found["kind"] != MODEL or found["state"] != DONE:
            raise ValueError("that model is not finished")
        return found

    # the 3D scene

    def scene_file(self, project: Project, item: dict) -> Path:
        return project.item_folder(item["chunk"], item["id"]) / "web" / "scene.rad"

    def scene(self, project: Project, item: dict, make: bool = True) -> dict:
        """Whether the 3D scene can be streamed; starts preparing it when it cannot."""
        out, model = self.scene_file(project, item), project.model_file(item)
        align = project.item(item["chunk"], item["alignment"]) if item.get("alignment") else None
        inside = region.of_item(project, align) if align else None
        wanted = inside.to_json() if inside else None
        try:
            newest = model.stat().st_mtime
            if out.stat().st_mtime >= newest and config.read_json(out.with_suffix(".region")) == wanted:
                return {"state": "ready", "size": out.stat().st_size, "version": int(out.stat().st_mtime)}
        except OSError:
            if not model.is_file():
                return {"state": "missing"}
        with self._lock:
            now = self._making.get(str(out))
            if now is None or (now["state"] == "failed" and make and time.time() - now["at"] > 60):
                if not make:
                    return {"state": "none"}
                cameras = project.alignment_folder(align) / "_survey" / "cameras.npz" if align else None
                now = self._making[str(out)] = {"state": "preparing", "fraction": 0.0, "at": time.time()}
                threading.Thread(target=self._make, args=(model, out, cameras, wanted, now), daemon=True).start()
            return dict(now)

    def _make(self, model: Path, out: Path, cameras: Path | None, inside: dict | None, now: dict) -> None:
        with self._turn:
            error = ""
            try:
                command = [sys.executable, "-u", "-m", "aertak.rad", str(model), str(out)]
                wanted = out.with_suffix(".wanted")
                config.write_json(wanted, inside)
                if cameras:
                    command += [str(cameras), *([str(wanted)] if inside else [])]
                proc = subprocess.Popen(command, cwd=str(ROOT),
                                        env={**os.environ, "PYTHONUTF8": "1"}, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace",
                                        creationflags=LOW_PRIORITY if os.name == "nt" else 0)
                for line in proc.stdout:
                    if line.startswith("progress "):
                        now["fraction"] = float(line.split()[1])
                    elif line.strip():
                        error = line.strip()
                failed = proc.wait() != 0
                if not failed:
                    config.swap(wanted, out.with_suffix(".region"))
            except (OSError, ValueError) as problem:
                failed, error = True, str(problem)
        with self._lock:
            if failed:
                print(f"[views] {model.name}: {error}", flush=True)
                now.update(state="failed", error="the 3D view could not be prepared", at=time.time())
            else:
                self._making.pop(str(out), None)

    # the maps

    def maps(self, project: Project, item: dict) -> dict[str, list[Path]]:
        found = project.rasters(item)
        return {name: found[kind] for name, kind in (("orthophoto", "ortho"), ("surface", "dsm")) if kind in found}

    def _levels(self, project: Project, item: dict) -> Path:
        return project.item_folder(item["chunk"], item["id"]) / "levels"

    def _paths(self, project: Project, item: dict, name: str) -> list[Path]:
        paths = self.maps(project, item).get(name)
        if not paths:
            raise ValueError(f"this model has no {MAPS.get(name, name).lower()}")
        return paths

    def map(self, project: Project, item: dict, name: str, address: str) -> dict:
        about = self.tiles.about(self._paths(project, item, name), self._levels(project, item))
        paths = self._paths(project, item, name)
        return {**about, "name": f"{project.name} - {MAPS[name]}",
                "version": int(max(p.stat().st_mtime for p in paths)),
                "basemaps": basemap.sources(about["bounds"]),
                "tiles": [f"{address}/tiles/{{z}}/{{x}}/{{y}}.png"]}

    def png(self, project: Project, item: dict, name: str, z: int, x: int, y: int) -> bytes | None:
        return self.tiles.png(self._paths(project, item, name), self._levels(project, item), z, x, y)

    # everything a viewer page needs

    def about(self, project: Project, item: dict, address: str, ground: str) -> dict:
        maps = []
        for name in self.maps(project, item):
            try:
                maps.append({"id": name, "title": MAPS[name],
                             **self.map(project, item, name, f"{address}/{name}")})
            except (OSError, ValueError) as error:
                print(f"[views] {project.name} {name}: {error}", flush=True)
        out = {"project": project.name, "name": item["name"], "splats": item.get("splats"),
               "scene": {**self.scene(project, item), "url": f"{address}/scene.rad"}, "maps": maps,
               "basemap": ground}
        if item.get("alignment"):
            out.update(self._site(project, project.item(item["chunk"], item["alignment"])))
        return out

    def _site(self, project: Project, alignment: dict) -> dict:
        from trainer.frontend.geo import utm_to_wgs84
        report, out = read_report(project, alignment), {}
        frame = report.get("frame")
        if frame:
            e, n, z = frame["origin"]
            lon, lat = utm_to_wgs84(e, n, frame["zone"], frame["south"])
            out["origin"] = {"lon": lon, "lat": lat, "altitude": z, "epsg": frame["crs"], "easting": e,
                             "northing": n}
        try:
            with np.load(project.alignment_folder(alignment) / "_survey" / "cameras.npz") as data:
                looks, eyes = data["looks"], data["eyes"]
        except (OSError, KeyError, ValueError):
            return out
        low, high = np.percentile(looks, 3, axis=0), np.percentile(looks, 97, axis=0)
        ground = report.get("zrange") or [float(eyes[:, 2].min()) - 60.0] * 2
        floor = float(np.median(eyes[:, 2]) - report["height"]) if report.get("height") else float(np.mean(ground))
        out["look"] = {"center": [*((low + high) / 2).round(2).tolist(), round(floor, 2)],
                       "size": round(float(max(20.0, *(high - low))), 2)}
        out["photos"] = eyes.round(2).tolist()
        return out

    # share links

    def share(self, project: Project, chunk: str, item: str) -> dict:
        self.scene(project, self.model(project, chunk, item))
        with self._lock:
            for token, s in self.shares.items():
                if (s["project"], s["chunk"], s["item"]) == (project.id, chunk, item):
                    return {"token": token, **s}
            token = secrets.token_urlsafe(16)
            self.shares[token] = {"project": project.id, "chunk": chunk, "item": item, "created": time.time()}
            config.write_json(self._file, self.shares)
            return {"token": token, **self.shares[token]}

    def unshare(self, token: str) -> None:
        with self._lock:
            if self.shares.pop(token, None) is not None:
                config.write_json(self._file, self.shares)

    def shared(self, token: str) -> tuple[Project, dict]:
        """The project and model of a share link; ValueError when there is no such link."""
        share = self.shares.get(token)
        if share is None:
            raise ValueError("this link does not work any more")
        project = self.library.find(share["project"])
        return project, self.model(project, share["chunk"], share["item"])
