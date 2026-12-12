"""The projects this PC knows, and everything that can be asked about them."""
from __future__ import annotations

import hashlib
import io
import os
import threading
import time
import uuid
from pathlib import Path

from aertak import config, presets, region
from aertak.projects import (ALIGNMENT, BUSY, DONE, FAILED, MODEL, RUNNING, Project, add_photos,
                             inside, photo_files, read_report, recycle, safe_name)
from aertak.queue import Queue, thumbnail
from aertak.tools import ALIGN, STEPS, TRAIN

HIDDEN = {"temp", "cache", "_survey", "levels", "web"}


class Library:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._file = config.HOME / "projects.json"
        self._projects: dict[str, Project] = {}
        self._paths: list[str] = config.read_json(self._file) or []
        for path in list(self._paths):
            try:
                self._keep(Project.open(Path(path)))
            except (OSError, ValueError) as error:
                print(f"[projects] {path} is not available: {error}", flush=True)
        for project in self._projects.values():
            for chunk in project.chunks:
                if chunk.pop("adding", None) is not None:
                    project.save()
        self._photos: dict[tuple, tuple] = {}
        self.queue = Queue(self.find, self._changed)
        self._recover()

    def _recover(self) -> None:
        """Nothing is being made by a run that is gone (the queue was lost)."""
        for project in self._projects.values():
            for item in project.items():
                if item["state"] in BUSY and not self.queue.using(project.id, item["chunk"], item["id"]):
                    item["state"] = DONE if (item["kind"] == MODEL and project.model_file(item).is_file()
                                             ) else FAILED
                    project.save_item(item)

    def _keep(self, project: Project) -> Project:
        for other in self._projects.values():
            if other.id == project.id and other.file != project.file:
                if other.file.is_file():
                    project.data["id"] = uuid.uuid4().hex[:12]
                    project.save()
                break
        self._projects[project.id] = project
        return project

    def _remember(self) -> None:
        paths = [str(p.file) for p in self._projects.values()]
        lost = [p for p in self._paths if not Path(p).is_file() and p not in paths]
        self._paths = paths + lost
        config.write_json(self._file, self._paths)

    def find(self, name: str) -> Project:
        """The project with this id or name."""
        with self.lock:
            if name in self._projects:
                return self._projects[name]
            named = [p for p in self._projects.values() if p.name.lower() == name.lower()]
            if len(named) == 1:
                return named[0]
        raise ValueError(f"{len(named)} projects are called {name!r}; use its id" if named
                         else f"no project {name!r}")

    def create(self, name: str, parent: str = "", source: str = "studio") -> Project:
        with self.lock:
            project = self._keep(Project.create(name, Path(parent or config.settings()["projects"]), source))
            self._remember()
        if parent:
            config.change(last_folder=str(parent))
        return project

    def open(self, path: str) -> Project:
        with self.lock:
            target = Path(path)
            try:
                project = Project.open(target)
            except ValueError:
                project = Project.adopt(target)
            for known in self._projects.values():
                if known.file == project.file:
                    return known
            self._keep(project)
            self._remember()
        return project

    def remove(self, project: Project, files: bool = False) -> None:
        """Take a project off the list; with ``files``, its folder goes to the Recycle Bin."""
        if self.queue.using(project.id):
            raise ValueError("stop what is running in this project first")
        if files:
            if project.data.get("source") == "import":
                raise ValueError("this project's files were made before Aertak; remove them yourself")
            recycle(project.folder)
        with self.lock:
            self._projects.pop(project.id, None)
            self._paths = [p for p in self._paths if p != str(project.file)]
            self._remember()

    def add_folders(self, project: Project, chunk_id: str, folders: list[str], keep: bool = False) -> None:
        """Bring photo folders into a chunk, in the background."""
        chunk = project.chunk(chunk_id)
        with self.lock:
            if chunk.get("adding"):
                raise ValueError("photos are already being added")
            if self._aligning(project, chunk["id"]):
                raise ValueError("wait for the alignment to finish, then add photos")
            paths = [Path(f) for f in folders]
            for p in paths:
                if not p.is_dir():
                    raise ValueError(f"{p} is not a folder")
            chunk["adding"] = {"done": 0, "total": 0, "folder": paths[0].name if paths else ""}
            chunk.pop("problem", None)

        def work() -> None:
            try:
                for path in paths:
                    def progress(done: int, total: int, name: str = path.name) -> None:
                        chunk["adding"] = {"done": done, "total": total, "folder": name}
                    entry = add_photos(project, chunk["id"], path, keep, progress)
                    chunk["photos"].append(entry)
            except (OSError, ValueError) as error:
                chunk["problem"] = str(error)
            finally:
                chunk.pop("adding", None)
                project.save()
                self._changed(project, chunk["id"])
        threading.Thread(target=work, daemon=True, name="aertak-photos").start()

    def _aligning(self, project: Project, chunk_id: str) -> bool:
        return any(r["project"] == project.id and r["chunk"] == chunk_id
                   and any(s["step"] == "align" and s["state"] == RUNNING for s in r["steps"])
                   for r in list(self.queue.runs))

    def upload_folder(self, project: Project, chunk_id: str, name: str = "") -> Path:
        chunk = project.chunk(chunk_id)
        if self._aligning(project, chunk["id"]):
            raise ValueError("wait for the alignment to finish, then add photos")
        folder = inside(project.folder / "photos", safe_name(name or f"{chunk['id']} upload") or "upload")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def uploaded(self, project: Project, chunk_id: str, folder: Path) -> int:
        """Note the photos now in an upload folder; returns how many there are."""
        with self.lock:
            chunk = project.chunk(chunk_id)
            rel = folder.relative_to(project.folder.resolve()).as_posix()
            owner = next((c for c in project.chunks for p in c["photos"] if p["folder"] == rel), chunk)
            if owner is not chunk:
                raise ValueError("those photos belong to another chunk")
            entry = next((p for p in chunk["photos"] if p["folder"] == rel), None)
            if entry is None:
                entry = {"folder": rel, "kept": False, "count": 0}
                chunk["photos"].append(entry)
            entry["count"] = len(photo_files(folder))
            project.save()
        self._changed(project, chunk_id)
        return entry["count"]

    def remove_chunk(self, project: Project, chunk_id: str) -> None:
        chunk = project.chunk(chunk_id)
        if self.queue.using(project.id, chunk["id"]):
            raise ValueError("stop what is running in this chunk first")
        if len(project.chunks) == 1:
            raise ValueError("a project keeps at least one chunk")
        recycle(project.chunk_folder(chunk["id"]))
        project.chunks.remove(chunk)
        project.save()

    def remove_item(self, project: Project, chunk_id: str, item_id: str) -> None:
        """An alignment or model to the Recycle Bin."""
        item = project.item(chunk_id, item_id)
        if self.queue.using(project.id, chunk_id, item_id):
            raise ValueError("it is being used; stop the run first")
        if item["kind"] == ALIGNMENT and any(i.get("alignment") == item_id for i in project.items(chunk_id)):
            raise ValueError("models were trained on this alignment; delete those first")
        recycle(project.item_folder(chunk_id, item_id))

    def run(self, project: Project, chunk_id: str = "", preset: str = "", steps: list[dict] | None = None,
            source: str = "", realign: bool = False) -> dict:
        if steps:
            clean, name = presets.clean_steps(steps), preset
        else:
            chosen = presets.preset(preset or presets.DEFAULT)
            clean, name = presets.clean_steps(chosen["steps"]), chosen["name"]
        return self.queue.add(project, chunk_id, clean, name, source, realign)

    def _changed(self, project: Project, chunk_id: str) -> None:
        try:
            thumbnail(project, chunk_id)
        except Exception as error:                     # noqa: BLE001 - only a picture
            print(f"[projects] no picture of {project.name}: {error}", flush=True)

    def thumb(self, project: Project) -> Path | None:
        for chunk in project.chunks:
            path = project.chunk_folder(chunk["id"]) / "cache" / "thumb.jpg"
            if path.is_file():
                return path
        try:
            return thumbnail(project, project.chunks[0]["id"])
        except Exception:                              # noqa: BLE001 - no photos yet
            return None

    def photos(self, project: Project, chunk_id: str) -> list[Path]:
        """The photos of a chunk, in a fixed order."""
        key = (project.id, chunk_id)
        when, found = self._photos.get(key, (0.0, []))
        if time.time() - when > 5.0:
            found = [f for folder in project.photo_folders(chunk_id) if folder.is_dir()
                     for f in photo_files(folder)]
            self._photos[key] = (time.time(), found)
        return found

    def photo(self, project: Project, chunk_id: str, number: int, size: int) -> bytes:
        """A photo at most ``size`` pixels wide, as a JPEG."""
        found = self.photos(project, chunk_id)
        if not 0 <= number < len(found):
            raise ValueError("no such photo")
        path, kept = found[number], None
        if size <= 256:
            name = hashlib.sha1(f"{path}{path.stat().st_mtime_ns}{size}".encode()).hexdigest()
            kept = project.chunk_folder(chunk_id) / "cache" / "small" / f"{name}.jpg"
            try:
                return kept.read_bytes()
            except OSError:
                pass
        from PIL import Image, ImageOps
        out = io.BytesIO()
        with Image.open(path) as image:
            image.draft("RGB", (size, size))
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((size, size), Image.BICUBIC)
            image.save(out, "JPEG", quality=80 if size <= 256 else 88)
        if kept is not None:
            tmp = kept.with_name(f"{uuid.uuid4().hex}.part")
            try:
                kept.parent.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(out.getvalue())
                os.replace(tmp, kept)
            except OSError:
                tmp.unlink(missing_ok=True)
        return out.getvalue()

    def runs_of(self, project: Project) -> list[dict]:
        return [r for r in list(self.queue.runs) if r["project"] == project.id]

    def brief(self, project: Project) -> dict:
        """What a project's card shows."""
        runs = self.runs_of(project)
        live = next((r for r in runs if r["state"] == RUNNING), None) or next(
            (r for r in runs if r["state"] in BUSY), None)
        items = project.items()
        models = [i for i in items if i["kind"] == MODEL and i["state"] == DONE]
        state = live["state"] if live else (runs[-1]["state"] if runs else (
            "done" if models else "new"))
        best = next((m for m in models if m["star"]), models[-1] if models else None)
        made = [s for i in items if best and (
            i is best or (i["id"] == best.get("alignment") and i["chunk"] == best["chunk"]))
            for s in i["steps"]]
        return {"id": project.id, "name": project.name, "folder": str(project.folder),
                "file": str(project.file), "source": project.data.get("source", ""),
                "created": project.data.get("created", 0.0), "state": state,
                "photos": sum(project.photo_count(c["id"]) for c in project.chunks),
                "chunks": len(project.chunks), "models": len(models),
                "ortho": bool(best and project.rasters(best).get("ortho")), "run": live or (runs[-1] if runs else None),
                "adding": next((c["adding"] for c in project.chunks if c.get("adding")), None),
                "seconds": sum(s.get("seconds") or 0 for s in (live["steps"] if live else made))}

    def full(self, project: Project) -> dict:
        """Everything in a project."""
        out = self.brief(project)
        out["chunks"] = []
        for chunk in project.chunks:
            items = project.items(chunk["id"])
            for item in items:
                item["folder"] = str(project.item_folder(chunk["id"], item["id"]))
                if item["kind"] == MODEL:
                    item["file"] = str(project.model_file(item))
                    place = project.ortho_folder(item)
                    made = project.rasters(item)
                    item["made"] = list(made)
                    item["files"] = [p.name for paths in made.values() for p in paths]
                    item["products"] = str(place)
                else:
                    item["place"] = str(project.alignment_folder(item))
            count = project.photo_count(chunk["id"])
            out["chunks"].append({**chunk, "items": items, "count": count,
                                  **self._possible(project, chunk, items, count)})
        out["runs"] = self.runs_of(project)
        return out

    def keep_regions(self) -> None:
        """Keep the region of every alignment there is, before the default changes."""
        for project in list(self._projects.values()):
            try:
                for item in project.items():
                    if item["kind"] == ALIGNMENT and item["state"] == DONE:
                        region.of_item(project, item)
            except (OSError, ValueError) as error:
                print(f"[projects] {project.name}: {error}", flush=True)

    def _possible(self, project: Project, chunk: dict, items: list[dict], count: int) -> dict:
        """Which steps can be started on their own, and what they start from unless told."""
        done = [i for i in items if i["state"] == DONE]
        models = [i for i in done if i["kind"] == MODEL]
        aligned = project.alignment_for(chunk["id"]) or next(
            (i for i in reversed(done) if i["kind"] == ALIGNMENT), None)
        model = next((m for m in models if m["star"]), models[-1] if models else None)
        busy = {s["step"]: s["state"] for r in reversed(self.runs_of(project)) if r["chunk"] == chunk["id"]
                and r["state"] in BUSY for s in r["steps"] if s["state"] in BUSY}
        coming = any(i["kind"] == MODEL and i["state"] in BUSY for i in items)
        steps = {}
        for step in STEPS:
            why = ""
            if step == ALIGN:
                why = "" if count or chunk.get("adding") else "add photos first"
            elif step == TRAIN:
                why = "" if aligned or ALIGN in busy else "align the photos first"
            elif not model and not coming:
                why = "train a model first"
            steps[step] = {"why": why, "busy": busy.get(step, "")}
        return {"steps": steps, "base": {"alignment": aligned["id"] if aligned else "",
                                         "model": model["id"] if model else ""}}

    def tiles(self, project: Project, chunk_id: str, item_id: str) -> list[dict]:
        return read_report(project, project.item(chunk_id, item_id)).get("tiles") or []

    def files(self, project: Project, chunk_id: str, item_id: str) -> list[dict]:
        """The files worth downloading of a model: name, size and a path for :meth:`file`."""
        item = project.item(chunk_id, item_id)
        out = []
        if item["kind"] == MODEL:
            places = [project.model_file(item)]
            for products in dict.fromkeys(p.parent for paths in project.rasters(item).values() for p in paths):
                places += [p for p in sorted(products.iterdir()) if p.is_file() and p.suffix.lower()
                           in (".tif", ".tfw", ".prj", ".vrt", ".png")]
            base = project.folder.resolve()
            for path in places:
                path = path.resolve()
                if path.is_file() and base in path.parents:
                    out.append({"name": path.name, "size": path.stat().st_size,
                                "path": path.relative_to(base).as_posix()})
        return out

    def file(self, project: Project, relative: str) -> Path:
        """A file of the project that may be downloaded."""
        path = inside(project.folder, relative)
        parts = {p.lower() for p in path.relative_to(project.folder.resolve()).parts}
        if not path.is_file() or parts & HIDDEN:
            raise ValueError("no such file")
        return path

    @staticmethod
    def log(project: Project, chunk_id: str, item_id: str, after: int = 0) -> dict:
        """The log of an alignment or model from byte ``after`` on."""
        path = project.item_folder(chunk_id, item_id) / "log.txt"
        try:
            size = path.stat().st_size
            start = after if 0 <= after <= size else 0
            if size - start > 400_000:
                start = size - 400_000
            with path.open("rb") as f:
                f.seek(start)
                data = f.read()
        except OSError:
            return {"text": "", "next": 0}
        return {"text": data.decode("utf-8", "replace"), "next": start + len(data)}
