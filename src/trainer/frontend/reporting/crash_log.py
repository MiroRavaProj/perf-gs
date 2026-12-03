# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""One error log per application session, in a fixed folder, and crash detection.

Every session writes ``outputs/logs/perf-gs_<time>.log`` (stderr, Python tracebacks with
timestamps, native aborts via :class:`~trainer.frontend.reporting.error_log.ErrorLog`).
A marker file lives while the session runs; a marker left behind at the next start means
the previous session did not exit cleanly (a crash, a kill, a power cut) and its log is
reported then.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

LOG_DIR = Path("outputs/logs")
KEEP_LOGS = 30
MARKER = "session.running"

_current: Path | None = None


def current_log() -> Path | None:
    """The running session's log file (None before :func:`begin_session`)."""
    return _current


def log_dir() -> Path:
    return (_current.parent if _current is not None else LOG_DIR).resolve()


@dataclass(frozen=True)
class Session:
    log: Path
    previous_crash: Path | None     # the log of a session that did not exit cleanly


def _prune(folder: Path, keep: int) -> None:
    logs = sorted(folder.glob("perf-gs_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in logs[keep:]:
        try:
            old.unlink()
        except OSError:
            pass


def begin_session(folder: Path | None = None, *, now: float | None = None) -> Session:
    """Pick this session's log path, note an unclean previous exit, and mark this one."""
    global _current
    folder = Path(folder) if folder is not None else LOG_DIR
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / MARKER
    previous = None
    if marker.is_file():
        try:
            previous = Path(json.loads(marker.read_text(encoding="utf-8"))["log"])
        except (OSError, ValueError, KeyError, TypeError):
            previous = None
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    log = folder / f"perf-gs_{stamp}.log"
    n = 1
    while log.exists():
        n += 1
        log = folder / f"perf-gs_{stamp}_{n}.log"
    _prune(folder, KEEP_LOGS - 1)
    marker.write_text(json.dumps({"log": str(log.resolve()), "pid": os.getpid()}),
                      encoding="utf-8")
    _current = log
    return Session(log=log, previous_crash=previous if previous and previous.is_file() else None)


def end_session(folder: Path | None = None) -> None:
    """A clean exit: the next start reports no crash."""
    folder = Path(folder) if folder is not None else (
        _current.parent if _current is not None else LOG_DIR)
    try:
        (folder / MARKER).unlink()
    except OSError:
        pass


def header() -> str:
    return (f"=== PERF-GS session {time.strftime('%Y-%m-%d %H:%M:%S')} | pid {os.getpid()} | "
            f"Python {platform.python_version()} | {platform.platform()} ===\n"
            f"    args: {' '.join(sys.argv[1:])}\n")


def stamp() -> str:
    return time.strftime("%H:%M:%S")


def install_exception_hooks() -> None:
    """Timestamp uncaught exceptions (main and worker threads) in the log."""
    previous_thread_hook = threading.excepthook
    previous_hook = sys.excepthook

    def thread_hook(args) -> None:
        name = getattr(args.thread, "name", "?")
        print(f"[{stamp()}] [crash] uncaught exception in thread {name}", file=sys.stderr)
        previous_thread_hook(args)

    def main_hook(kind, value, tb) -> None:
        print(f"[{stamp()}] [crash] uncaught exception", file=sys.stderr)
        previous_hook(kind, value, tb)

    threading.excepthook = thread_hook
    sys.excepthook = main_hook


def open_folder(path: Path | None = None) -> None:
    """Show the logs folder in the file manager."""
    target = str(path or log_dir())
    if sys.platform == "win32":
        os.startfile(target)        # noqa: S606 - opens a local folder
    else:
        import subprocess
        subprocess.Popen(["xdg-open" if sys.platform != "darwin" else "open", target])
