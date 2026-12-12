"""The queue: what runs, in what order, and what may run at the same time.

A run takes one chunk through some steps. Each step is a process of its own; when the service
restarts, a run goes on from its first unfinished step."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from aertak import config, region
from aertak.projects import ALIGNMENT, BUSY, DONE, FAILED, MODEL, QUEUED, RUNNING, STOPPED, Project
from aertak.tools import ALIGN, PRODUCTS, REFINE, STEP_TITLES, TRAIN, tool
from aertak.work.job import MARK

NO_WINDOW = 0x08000000 if os.name == "nt" else 0
KEEP_RUNS = 200
STOP_WAIT = 25.0
WATCH_S = 12.0
ROOT = Path(__file__).resolve().parents[2]


def gpu_memory() -> tuple[float, float]:
    """(total, free) GiB of the first NVIDIA GPU; zeros when unknown."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.free",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=10, creationflags=NO_WINDOW)
        total, free = out.stdout.splitlines()[0].split(",")
        return float(total) / 1024.0, float(free) / 1024.0
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0.0, 0.0


class Queue:
    def __init__(self, find, changed=lambda project, chunk: None) -> None:
        """``find(project_id)`` gives a :class:`Project`."""
        self.find, self.changed = find, changed
        self.lock = threading.RLock()
        self.runs: list[dict] = []
        self.procs: dict[str, subprocess.Popen] = {}
        self._watched: dict[str, float] = {}
        self._stopping: dict[str, float] = {}
        self._wake = threading.Event()
        self._file = config.HOME / "queue.json"
        self._saved = 0.0
        self.closing = False
        for run in config.read_json(self._file) or []:
            if run["state"] == RUNNING:
                run["state"] = QUEUED
                for s in run["steps"]:
                    if s["state"] == RUNNING:
                        s["state"] = QUEUED
            self.runs.append(run)

    def start(self) -> None:
        threading.Thread(target=self._loop, daemon=True, name="aertak-queue").start()

    def add(self, project: Project, chunk_id: str, steps: list[dict], preset: str = "",
            source: str = "", realign: bool = False) -> dict:
        """Queue ``steps`` for a chunk. ``source`` is the model a refinement, an orthophoto or a
        surface model starts from, or the alignment to train on."""
        with self.lock:
            chunk = project.chunk(chunk_id)
            chunk_id = chunk["id"]
            kinds = [s["step"] for s in steps]
            items = {i["id"]: i for i in project.items(chunk_id)}
            given = items.get(source)
            if source and given is None:
                raise ValueError(f"no {source!r} in {chunk['name']}")
            makes = TRAIN in kinds or REFINE in kinds
            base = None
            if (REFINE in kinds and TRAIN not in kinds) or (not makes and any(k in PRODUCTS for k in kinds)):
                base = given if given and given["kind"] == MODEL else self._newest(items.values())
                if base is None:
                    raise ValueError("train a model first")
                align = items.get(base.get("alignment", ""))
                steps = [s for s in steps if s["step"] != ALIGN]
            elif given is not None and not realign:
                align = given if given["kind"] == ALIGNMENT else items.get(given.get("alignment", ""))
            else:
                align = None if realign else self._alignment(project, chunk_id)
            fresh = align is None and ALIGN in kinds
            if align is not None:
                steps = [s for s in steps if s["step"] != ALIGN]
            elif not fresh:
                raise ValueError("align the photos first")
            elif not chunk["photos"] and not chunk.get("adding"):
                raise ValueError(f"add photos to {project.name} first")
            if not steps:
                raise ValueError("these photos are already aligned; ask to align again to redo it")
            if fresh:
                align = project.new_item(chunk_id, ALIGNMENT, "Alignment")
            model = base
            if makes:
                model = project.new_item(chunk_id, MODEL, preset or ("refined" if base else "custom"))
                model.update(alignment=align["id"], preset=preset)
                if base is not None:
                    model["refined_from"] = base["id"]
            run = {"id": uuid.uuid4().hex[:10], "project": project.id, "project_name": project.name,
                   "chunk": chunk_id, "preset": preset, "state": QUEUED, "created": time.time(),
                   "error": "", "alignment": align["id"], "model": model["id"] if model else "",
                   "source": base["id"] if base and makes else "", "steps": []}
            for s in steps:
                item = align if s["step"] == ALIGN else model
                run["steps"].append({**s, "title": STEP_TITLES[s["step"]], "item": item["id"],
                                     "state": QUEUED, "seconds": 0.0, "fraction": 0.0, "detail": ""})
            for item in (align, model):
                mine = [{k: s[k] for k in ("step", "tool", "settings", "state", "seconds")}
                        for s in run["steps"] if item is not None and s["item"] == item["id"]]
                if mine:
                    item["steps"] = [s for s in item.get("steps", [])
                                     if s["step"] not in [m["step"] for m in mine]] + mine
                    project.save_item(item)
            self.runs.append(run)
            self._save(True)
        self._wake.set()
        return run

    def _alignment(self, project: Project, chunk_id: str) -> dict | None:
        """An alignment to reuse: a finished one, or one already in the queue."""
        done = project.alignment_for(chunk_id)
        if done is not None:
            return done
        now = project.photo_count(chunk_id)
        for run in reversed(self.runs):
            if (run["project"], run["chunk"]) == (project.id, chunk_id) and run["state"] in BUSY:
                if any(s["step"] == ALIGN for s in run["steps"]) and run.get("photos", now) == now:
                    return project.item(chunk_id, run["alignment"])
        return None

    @staticmethod
    def _newest(items) -> dict | None:
        models = [i for i in items if i["kind"] == MODEL and i["state"] in (DONE, QUEUED, RUNNING)]
        return models[-1] if models else None

    def get(self, run_id: str) -> dict:
        for run in self.runs:
            if run["id"] == run_id:
                return run
        raise ValueError("no such run")

    def stop(self, run_id: str) -> None:
        with self.lock:
            run = self.get(run_id)
            if run_id in self.procs:
                self._stopping.setdefault(run_id, time.time())
                self._control(run)
            elif run["state"] in BUSY:
                self._end(run, STOPPED)
        self._wake.set()

    def resume(self, run_id: str) -> None:
        with self.lock:
            run = self.get(run_id)
            if run["state"] not in (STOPPED, FAILED):
                return
            project = self.find(run["project"])
            for s in run["steps"]:
                project.item(run["chunk"], s["item"])
            run.update(state=QUEUED, error="")
            for s in run["steps"]:
                if s["state"] != DONE:
                    s.update(state=QUEUED, fraction=0.0, detail="")
                    self._mark(project, run, s, QUEUED)
            self.runs.remove(run)
            self.runs.append(run)
            self._save(True)
        self._wake.set()

    def forget(self, run_id: str) -> None:
        with self.lock:
            run = self.get(run_id)
            if run["state"] in BUSY:
                raise ValueError("stop it first")
            self.runs.remove(run)
            self._save(True)

    def move(self, run_id: str, by: int) -> None:
        """Move a waiting run earlier (``by`` < 0) or later among the waiting ones."""
        with self.lock:
            run = self.get(run_id)
            waiting = [r for r in self.runs if r["state"] == QUEUED]
            if run not in waiting:
                return
            at = waiting.index(run)
            waiting.pop(at)
            waiting.insert(min(max(at + by, 0), len(waiting)), run)
            self.runs = [r for r in self.runs if r["state"] != QUEUED] + waiting
            self._save(True)

    def watch(self, run_id: str) -> None:
        """Keep the run sending previews of its model for the next few seconds."""
        with self.lock:
            run = self.get(run_id)
            self._watched[run_id] = time.time()
            if run["state"] == RUNNING:
                self._control(run)

    def using(self, project_id: str, chunk_id: str = "", item_id: str = "") -> bool:
        return any(r["project"] == project_id and r["state"] in BUSY
                   and (not chunk_id or r["chunk"] == chunk_id)
                   and (not item_id or item_id in (r["alignment"], r["model"], r["source"]))
                   for r in list(self.runs))

    @property
    def busy(self) -> bool:
        return any(r["state"] in BUSY for r in list(self.runs))

    def close(self) -> None:
        self.closing = True
        for proc in list(self.procs.values()):
            kill(proc)

    def _save(self, now: bool = False) -> None:
        if not now and time.time() - self._saved < 2.0:
            return
        self._saved = time.time()
        old = [r for r in self.runs if r["state"] not in BUSY]
        for run in old[:-KEEP_RUNS]:
            self.runs.remove(run)
        try:
            config.write_json(self._file, self.runs)
        except OSError as error:
            print(f"[queue] not saved: {error}", flush=True)

    def _loop(self) -> None:
        while not self.closing:
            try:
                self._tick()
            except Exception:                          # noqa: BLE001 - the queue must go on
                traceback.print_exc()
            self._wake.wait(0.5)
            self._wake.clear()

    def _tick(self) -> None:
        now = time.time()
        with self.lock:
            for run_id, since in list(self._stopping.items()):
                proc = self.procs.get(run_id)
                if proc is None:
                    self._stopping.pop(run_id)
                elif now - since > STOP_WAIT:
                    kill(proc)
            for run_id, seen in list(self._watched.items()):
                if now - seen > WATCH_S:
                    self._watched.pop(run_id)
                    for run in self.runs:
                        if run["id"] == run_id and run["state"] == RUNNING:
                            self._control(run)
            for run in list(self.runs):
                if run["state"] not in BUSY or run["id"] in self.procs:
                    continue
                step = next((s for s in run["steps"] if s["state"] != DONE), None)
                if step is None:
                    self._end(run, DONE)
                    continue
                ready, why = self._may_start(run, step)
                run["waiting"] = why
                if ready:
                    self._launch(run, step)
            if self.busy:
                self._save()

    def _active(self) -> list[tuple[dict, dict]]:
        return [(r, s) for r in self.runs if r["id"] in self.procs
                for s in r["steps"] if s["state"] == RUNNING]

    def _needs(self, project: Project, run: dict, item_id: str, what: str) -> str | None:
        """Why the run must wait for an alignment or model ("" = it need not); None = it failed."""
        try:
            state = project.item(run["chunk"], item_id)["state"]
        except ValueError:
            self._end(run, FAILED, f"{what} was deleted")
            return None
        if state in (FAILED, STOPPED):
            self._end(run, FAILED, f"{what} did not finish")
            return None
        return "" if state == DONE else f"waiting for {what}"

    def _may_start(self, run: dict, step: dict) -> tuple[bool, str]:
        active = self._active()
        if any((o["project"], o["chunk"]) == (run["project"], run["chunk"]) for o, _ in active):
            return False, "waiting for another run of this chunk"
        try:
            project = self.find(run["project"])
            chunk = project.chunk(run["chunk"])
        except ValueError as error:
            self._end(run, FAILED, str(error))
            return False, ""
        if chunk.get("adding"):
            return False, "waiting for the photos"
        if step["step"] != ALIGN:
            why = self._needs(project, run, run["alignment"], "its alignment")
            if why != "":
                return False, why or ""
        base = run["source"] if step["step"] == REFINE else ""
        if all(s["step"] in PRODUCTS for s in run["steps"]):
            base = run["model"]
        if base:
            why = self._needs(project, run, base, "the model it starts from")
            if why != "":
                return False, why or ""
        if not active:
            return True, ""
        heavy = (TRAIN, REFINE)
        if (config.settings()["at_once"] != "smart" or len(active) >= 2
                or (step["step"] in heavy and any(s["step"] in heavy for _, s in active))):
            return False, "waiting for its turn"
        total, free = gpu_memory()
        need = tool(step["tool"]).gpu_gb({})
        if need + sum(tool(s["tool"]).gpu_gb({}) for _, s in active) > total - 1.5 or need > free:
            return False, "waiting for GPU memory"
        return True, ""

    def _control(self, run: dict) -> None:
        if not run.get("job"):
            return
        words = [w for w, on in (("stop", run["id"] in self._stopping),
                                 ("watch", run["id"] in self._watched)) if on]
        try:
            Path(run["job"]).with_suffix(".control").write_text(" ".join(words), encoding="utf-8")
        except OSError:
            pass

    def _launch(self, run: dict, step: dict) -> None:
        log = None
        try:
            project = self.find(run["project"])
            folder = project.item_folder(run["chunk"], step["item"])
            align = project.item(run["chunk"], run["alignment"])
            photos = [str(p) for p in project.photo_folders(run["chunk"])]
            temp = folder / "temp"
            temp.mkdir(parents=True, exist_ok=True)
            job = {"step": step["step"], "tool": step["tool"], "settings": step["settings"],
                   "parent": os.getpid(), "temp": str(temp), "model": str(folder),
                   "alignment": str(project.alignment_folder(align)),
                   "cache": str(project.chunk_folder(run["chunk"]) / "cache"), "photos": photos}
            if step["step"] == REFINE or step["step"] in PRODUCTS:
                first = run["source"] if step["step"] == REFINE and run["source"] else step["item"]
                job["source"] = str(project.model_file(project.item(run["chunk"], first)))
                job["photo_px"] = _photo_px(photos)
            if step["step"] != ALIGN:
                inside = region.of_item(project, align)
                job["region"] = inside.to_json() if inside else None
            if step["step"] == ALIGN:
                align.update(folders=photos, photo_count=project.photo_count(run["chunk"]))
                run["photos"] = align["photo_count"]
                project.save_item(align)
            path = temp / f"{step['step']}.json"
            path.with_suffix(".control").unlink(missing_ok=True)
            path.write_text(json.dumps(job, indent=1), encoding="utf-8")
            run["job"], run["log"] = str(path), str(folder / "log.txt")
            log = open(run["log"], "a", encoding="utf-8", errors="replace", newline="\n")
            log.write(f"\n== {step['title']} ({step['tool']}) - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            log.flush()
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "aertak.work", str(path)], cwd=str(ROOT),
                env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        except Exception as error:                     # noqa: BLE001 - shown on the run
            traceback.print_exc()
            if log is not None:
                log.close()
            self._end(run, FAILED, str(error))
            return
        run.update(state=RUNNING, waiting="", preview=None)
        step.update(state=RUNNING, started=time.time(), fraction=0.0, detail="starting")
        run.setdefault("started", time.time())
        self._mark(project, run, step, RUNNING)
        self.procs[run["id"]] = proc
        self._control(run)
        self._save(True)
        threading.Thread(target=self._follow, args=(run, step, proc, log), daemon=True).start()

    def _follow(self, run: dict, step: dict, proc, log) -> None:
        """Read a step's output until it ends, then record how it went."""
        error, result, shown = "", {}, 0.0
        with log:
            for line in proc.stdout:
                if not line.startswith(MARK):
                    if line.startswith("iter") and time.time() - shown < 5.0:
                        continue
                    if line.strip():
                        shown = time.time()
                        log.write(line)
                        log.flush()
                    continue
                try:
                    event = json.loads(line[len(MARK):])
                except ValueError:
                    continue
                kind = event.pop("kind", "")
                if kind == "progress":
                    step.update({k: v for k, v in event.items()
                                 if v is not None and k not in ("state", "item", "started", "step")})
                    if "step" in event:
                        step["at"] = event["step"]
                    step["seconds"] = round(time.time() - step["started"], 1)
                elif kind == "preview":
                    run["preview"] = event
                elif kind == "result":
                    result.update(event["data"])
                elif kind == "error":
                    error = event["message"]
            code = proc.wait()
            if error:
                log.write(f"FAILED: {error}\n")
        with self.lock:
            self.procs.pop(run["id"], None)
            stopped = self._stopping.pop(run["id"], None) is not None
            if self.closing:
                return
            step["seconds"] = round(time.time() - step["started"], 1)
            run["preview"] = None
            if code == 0:
                self._finish(run, step, result)
            else:
                state = STOPPED if stopped or code == 2 else FAILED
                self._end(run, state, "" if state == STOPPED else
                          error or "the step ended unexpectedly; see the log")
            self._save(True)
        self._wake.set()

    def _finish(self, run: dict, step: dict, result: dict) -> None:
        step.update(state=DONE, fraction=1.0, detail="")
        try:
            project = self.find(run["project"])
            item = project.item(run["chunk"], step["item"])
            item.update(result)
            project.save_item(item)
            if step["step"] == ALIGN:
                region.of_item(project, item)
        except (OSError, ValueError) as problem:
            self._end(run, FAILED, str(problem))
            return
        self._mark(project, run, step, DONE)
        if all(s["state"] == DONE for s in run["steps"]):
            self._end(run, DONE)
        self.changed(project, run["chunk"])

    def _mark(self, project: Project, run: dict, step: dict, state: str) -> None:
        """Copy a step's state to the alignment or model it makes."""
        try:
            item = project.item(run["chunk"], step["item"])
        except ValueError:
            return
        for s in item.get("steps", []):
            if s["step"] == step["step"]:
                s.update(state=state, seconds=step["seconds"])
        if item["kind"] == MODEL:
            made = all(s["state"] == DONE for s in item["steps"] if s["step"] in (TRAIN, REFINE))
            usable = project.model_file(item).is_file() and (made or state in (STOPPED, FAILED))
        else:
            usable = state == DONE
        item["state"] = DONE if usable else (RUNNING if state == DONE else state)
        project.save_item(item)

    def _end(self, run: dict, state: str, error: str = "") -> None:
        run.update(state=state, error=error, ended=time.time(), waiting="", preview=None)
        if state != DONE:
            try:
                project = self.find(run["project"])
            except ValueError:
                project = None
            for s in run["steps"]:
                if s["state"] != DONE:
                    s["state"] = state
                    if project is not None:
                        self._mark(project, run, s, state)
        self._save(True)


def kill(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=NO_WINDOW)
    else:
        proc.kill()


def _photo_px(folders: list[str]) -> int:
    from trainer.survey import sharp
    try:
        return int(sharp.largest_photo(folders))
    except Exception:                                  # noqa: BLE001 - the photos may be gone
        return 1600


def thumbnail(project: Project, chunk_id: str, size: int = 480) -> Path:
    """A small picture of the chunk: its newest orthophoto, else one of its photos."""
    from PIL import Image

    from aertak.projects import photo_files
    pictures = []
    for item in reversed(project.items(chunk_id)):
        if item["kind"] == MODEL:
            pictures += sorted(project.ortho_folder(item).glob("*preview*.png"))
    if not pictures:
        for folder in project.photo_folders(chunk_id):
            files = photo_files(folder) if folder.is_dir() else []
            if files:
                pictures.append(files[len(files) // 2])
                break
    if not pictures:
        raise ValueError("no photos yet")
    out = project.chunk_folder(chunk_id) / "cache" / "thumb.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(pictures[0]) as im:
        im.draft("RGB", (size * 2, size * 2))
        im = im.convert("RGBA")
        w, h = im.size
        cut_w, cut_h = min(w, h * 16 // 10), min(h, w * 10 // 16)
        left, top = (w - cut_w) // 2, (h - cut_h) // 2
        im = im.crop((left, top, left + cut_w, top + cut_h)).resize((size, size * 10 // 16))
        back = Image.new("RGBA", im.size, (24, 26, 30, 255))
        tmp = out.with_name(f"thumb.{uuid.uuid4().hex[:8]}.jpg")
        Image.alpha_composite(back, im).convert("RGB").save(tmp, "JPEG", quality=86)
    try:
        config.swap(tmp, out, 2.0)
    finally:
        tmp.unlink(missing_ok=True)
    return out
