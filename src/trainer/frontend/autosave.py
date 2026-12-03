# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Continuous project autosave: closing the window or a crash never loses work.

* The project file (views, measurements, clip box, settings, camera; a few kB) is captured
  every :data:`INTERVAL` seconds on the UI thread (a JSON snapshot, ~1 ms) and written on
  this thread only when it changed, atomically (temp file + rename).
* The trained model (hundreds of MB) is written once per finished run: read back from the
  GPU in one short step, then encoded and written here, off the hub and UI threads.
* A session that was never saved gets a project of its own in ``outputs/projects`` the
  first time there is something to keep (a dataset or a model); File > Save as moves on.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

INTERVAL = 2.0
AUTOSAVE_DIR = Path("outputs/projects")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def comparable(text: str) -> str:
    """The project text without its save time (which changes on every capture)."""
    try:
        data = json.loads(text)
    except ValueError:
        return text
    data.pop("saved", None)
    return json.dumps(data, sort_keys=True)


def auto_project_path(name: str, folder: Path = AUTOSAVE_DIR) -> Path:
    """A fresh ``outputs/projects/<name>.perfgs`` (``name_2`` ... when taken)."""
    from trainer.frontend.project import PROJECT_SUFFIX
    stem = re.sub(r"[^\w\-. ]+", "_", name).strip(" ._") or "untitled"
    path = folder / f"{stem}{PROJECT_SUFFIX}"
    n = 1
    while path.exists():
        n += 1
        path = folder / f"{stem}_{n}{PROJECT_SUFFIX}"
    return path.resolve()


class Autosaver:
    """Writes the project whenever it changes; :meth:`save_model` writes a model in the
    background. ``capture`` runs on the UI thread and returns ``(path, text)`` or None."""

    def __init__(self, capture: Callable[[], tuple[Path, str] | None],
                 *, interval: float = INTERVAL, log: Callable[[str], None] = print) -> None:
        self._capture = capture
        self._interval = interval
        self._log = log
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._last: dict[str, str] = {}
        self._thread: threading.Thread | None = None
        self._model_thread: threading.Thread | None = None
        self._model_lock = threading.Lock()
        self.enabled = True
        self.last_saved = 0.0
        self.writes = 0

    # ---- project file ----------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="autosave", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.wait_model()

    def poke(self) -> None:
        """Capture now (a model was written, a project opened)."""
        self._wake.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self._interval)
            self._wake.clear()
            if self._stop.is_set():
                return
            self.tick()

    def tick(self) -> bool:
        """Capture and write if changed; True when a file was written."""
        if not self.enabled:
            return False
        try:
            payload = self._capture()
        except Exception as error:      # noqa: BLE001 - the window closed, or a transient state
            if not isinstance(error, RuntimeError):
                self._log(f"[autosave] capture failed: {type(error).__name__}: {error}")
            return False
        if payload is None:
            return False
        path, text = payload
        key = str(path)
        same = comparable(text)
        if self._last.get(key) == same:
            return False
        try:
            atomic_write_text(Path(path), text)
        except OSError as error:
            self._log(f"[autosave] could not write {path}: {error}")
            return False
        self._last[key] = same
        self.last_saved = time.time()
        self.writes += 1
        return True

    # ---- model -----------------------------------------------------------------------------

    def save_model(self, write: Callable[[Path], None], target: Path,
                   done: Callable[[Path], None]) -> None:
        """Run ``write(tmp)`` on a worker thread, then move it to ``target`` and call
        ``done(target)``. A previous write is waited for first (one model at a time)."""
        self.wait_model()

        def run() -> None:
            with self._model_lock:
                tmp = target.with_name(target.stem + ".partial" + target.suffix)
                started = time.time()
                try:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    write(tmp)
                    os.replace(tmp, target)
                except Exception as error:      # noqa: BLE001
                    self._log(f"[autosave] model write failed: {type(error).__name__}: {error}")
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                    return
                self._log(f"[autosave] model saved to {target.name} in "
                          f"{time.time() - started:.1f} s")
                done(target)
                self.poke()

        self._model_thread = threading.Thread(target=run, name="autosave-model", daemon=False)
        self._model_thread.start()

    def model_pending(self) -> bool:
        return self._model_thread is not None and self._model_thread.is_alive()

    def wait_model(self, timeout: float | None = None) -> None:
        thread = self._model_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
