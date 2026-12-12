"""One window of each kind: starting a second one brings the first to the front."""
from __future__ import annotations

import os
import time

from aertak import config

_held: dict[str, object] = {}


def first(name: str) -> bool:
    """Whether no other process is ``name`` already; if so, this one is until it ends."""
    if name in _held:
        return True
    config.HOME.mkdir(parents=True, exist_ok=True)
    file = open(config.HOME / f"{name}.lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        file.close()
        return False
    _held[name] = file
    config.write_json(config.HOME / f"{name}.pid", os.getpid())
    return True


def running(name: str) -> bool:
    if name in _held:
        return True
    if not first(name):
        return True
    _held.pop(name).close()
    return False


def show(name: str, patience: float = 0.0) -> bool:
    """Bring the window of the process that is ``name`` to the front."""
    if os.name != "nt":
        return False
    until = time.time() + patience
    while True:
        window = _window(config.read_json(config.HOME / f"{name}.pid"))
        if window:
            _to_front(window)
            return True
        if time.time() >= until:
            return False
        time.sleep(0.3)


def _window(pid: int | None):
    import ctypes
    from ctypes import wintypes
    user, found = ctypes.windll.user32, []
    user.GetWindow.argtypes, user.GetWindow.restype = [wintypes.HWND, wintypes.UINT], wintypes.HWND

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def look(window, _):
        owner = wintypes.DWORD()
        user.GetWindowThreadProcessId(wintypes.HWND(window), ctypes.byref(owner))
        if (owner.value == pid and user.IsWindowVisible(wintypes.HWND(window))
                and not user.GetWindow(window, 4) and user.GetWindowTextLengthW(wintypes.HWND(window))):
            found.append(window)
        return True

    if pid:
        user.EnumWindows(look, 0)
    return found[0] if found else None


def _to_front(window) -> None:
    import ctypes
    from ctypes import wintypes
    user, handle = ctypes.windll.user32, wintypes.HWND(window)
    if user.IsIconic(handle):
        user.ShowWindow(handle, 9)
    user.GetForegroundWindow.restype = wintypes.HWND
    ahead = user.GetWindowThreadProcessId(wintypes.HWND(user.GetForegroundWindow()), None)
    me = ctypes.windll.kernel32.GetCurrentThreadId()
    joined = ahead and ahead != me and user.AttachThreadInput(me, ahead, True)
    user.BringWindowToTop(handle)
    user.SetForegroundWindow(handle)
    if joined:
        user.AttachThreadInput(me, ahead, False)
