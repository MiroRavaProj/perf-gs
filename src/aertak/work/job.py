"""What a step's process is told (a JSON file) and how it answers (lines on its stdout).

Every printed line is a line of the log, except those starting with :data:`MARK`, which are JSON
events: ``progress``, ``result``, ``error``. The service asks things of a running step through
a small control file (``stop``, ``watch``) next to the job."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

MARK = "@@aertak "
POLL_S = 0.3


class Stopped(Exception):
    """The user stopped the step."""


class Job:
    """One step: ``step``, ``tool``, ``settings``, and the folders it reads and writes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data: dict = json.loads(self.path.read_text(encoding="utf-8"))
        self.settings: dict = self.data.get("settings") or {}
        self.stop = threading.Event()
        self.watch = threading.Event()
        self._last: tuple = ()
        self._out = sys.stdout
        self._lock = threading.Lock()

    def __getitem__(self, key: str):
        return self.data[key]

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def folder(self, key: str) -> Path:
        return Path(self.data[key])

    @property
    def region(self):
        """The reconstruction region, if the step keeps to one."""
        from aertak.region import Region
        data = self.data.get("region")
        return Region.from_json(data) if data else None

    @property
    def control(self) -> Path:
        return self.path.with_suffix(".control")

    @property
    def temp(self) -> Path:
        folder = self.folder("temp")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def listen(self) -> None:
        threading.Thread(target=self._listen, daemon=True, name="aertak-control").start()

    def _listen(self) -> None:
        parent = int(self.data.get("parent") or 0)
        while True:
            try:
                words = self.control.read_text(encoding="utf-8").split()
            except OSError:
                words = []
            if "stop" in words:
                self.stop.set()
            (self.watch.set if "watch" in words else self.watch.clear)()
            if parent and not alive(parent):
                os._exit(3)
            time.sleep(POLL_S)

    def check(self) -> None:
        if self.stop.is_set():
            raise Stopped("stopped")

    def emit(self, kind: str, **data) -> None:
        with self._lock:
            self._out.write(MARK + json.dumps({"kind": kind, **data}, default=float) + "\n")
            self._out.flush()

    def log(self, message: str) -> None:
        with self._lock:
            self._out.write(str(message) + "\n")
            self._out.flush()

    def progress(self, fraction: float | None, detail: str = "", **more) -> None:
        """How far the step is (0-1) and what it is doing."""
        said = (None if fraction is None else round(fraction, 3), detail, sorted(more.items(), key=str))
        if said != self._last:
            self._last = said
            self.emit("progress", fraction=fraction, detail=detail, **more)

    def result(self, **data) -> None:
        self.emit("result", data=data)


def alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    k = ctypes.windll.kernel32
    k.OpenProcess.restype = ctypes.c_void_p
    handle = k.OpenProcess(0x00100000, False, pid)
    if not handle:
        return False
    waiting = k.WaitForSingleObject(ctypes.c_void_p(handle), 0)
    k.CloseHandle(ctypes.c_void_p(handle))
    return waiting == 0x102
