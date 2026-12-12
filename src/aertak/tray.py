"""The icon by the clock while the service runs for the web pages (Windows)."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import traceback
import webbrowser
from ctypes import wintypes
from pathlib import Path

from aertak import APP_NAME, config

ROOT = Path(__file__).resolve().parents[2]
WM_DESTROY, WM_CLOSE, WM_TIMER, WM_LBUTTONUP, WM_RBUTTONUP, WM_ICON = 0x2, 0x10, 0x113, 0x202, 0x205, 0x8001
NIM_ADD, NIM_MODIFY, NIM_DELETE = 0, 1, 2
LRESULT = ctypes.c_ssize_t
OPEN, STUDIO, CHOOSER, STOP = 1, 2, 3, 4


def icon() -> Path:
    """The symbol, black on a light taskbar and white on a dark one."""
    light = 0
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
            light = winreg.QueryValueEx(key, "SystemUsesLightTheme")[0]
    except (ImportError, OSError):
        pass
    return Path(__file__).with_name("aertak-black.ico" if light else "aertak-white.ico")


class _Icon(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("window", wintypes.HWND), ("id", wintypes.UINT),
                ("flags", wintypes.UINT), ("message", wintypes.UINT), ("icon", wintypes.HANDLE),
                ("tip", wintypes.WCHAR * 128), ("state", wintypes.DWORD), ("state_mask", wintypes.DWORD),
                ("info", wintypes.WCHAR * 256), ("version", wintypes.UINT), ("info_title", wintypes.WCHAR * 64),
                ("info_flags", wintypes.DWORD), ("guid", ctypes.c_byte * 16), ("balloon", wintypes.HANDLE)]


class Tray:
    def __init__(self, service) -> None:
        self.service = service
        self.window = None
        self.shown = ""
        self._thread = None
        if os.name == "nt":
            self._thread = threading.Thread(target=self._run, daemon=True, name="aertak-tray")
            self._thread.start()

    def close(self) -> None:
        if self._thread is not None and self.window:
            self._user.PostMessageW(self.window, WM_CLOSE, 0, 0)
            self._thread.join(3.0)

    def _run(self) -> None:
        try:
            self._loop()
        except Exception:
            traceback.print_exc()

    def _loop(self) -> None:
        user = self._user = ctypes.WinDLL("user32", use_last_error=True)
        shell = self._shell = ctypes.WinDLL("shell32")
        proc_type = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        class WindowClass(ctypes.Structure):
            _fields_ = [("style", wintypes.UINT), ("proc", proc_type), ("extra", ctypes.c_int),
                        ("window_extra", ctypes.c_int), ("instance", wintypes.HANDLE), ("icon", wintypes.HANDLE),
                        ("cursor", wintypes.HANDLE), ("brush", wintypes.HANDLE), ("menu", wintypes.LPCWSTR),
                        ("name", wintypes.LPCWSTR)]

        user.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user.DefWindowProcW.restype = LRESULT
        user.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                         *[ctypes.c_int] * 4, *[wintypes.HANDLE] * 3, wintypes.LPVOID]
        user.CreateWindowExW.restype = wintypes.HWND
        user.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, wintypes.LPVOID]
        user.SetForegroundWindow.argtypes = user.DestroyWindow.argtypes = [wintypes.HWND]
        user.LoadImageW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int,
                                    wintypes.UINT]
        user.LoadImageW.restype = wintypes.HANDLE
        user.DestroyIcon.argtypes = [wintypes.HANDLE]
        user.CreatePopupMenu.restype = wintypes.HANDLE
        user.AppendMenuW.argtypes = [wintypes.HANDLE, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
        user.TrackPopupMenu.argtypes = [wintypes.HANDLE, wintypes.UINT, *[ctypes.c_int] * 3, wintypes.HWND,
                                        wintypes.LPVOID]
        user.DestroyMenu.argtypes = [wintypes.HANDLE]
        user.MessageBoxW.argtypes = [wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.UINT]
        user.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        shell.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(_Icon)]

        taskbar_back = user.RegisterWindowMessageW("TaskbarCreated")

        def proc(window, message, w, p):
            if message == WM_TIMER:
                self._refresh()
            elif message == taskbar_back:
                self.shown = ""
            elif message == WM_ICON and p == WM_LBUTTONUP:
                self._open_web()
            elif message == WM_ICON and p == WM_RBUTTONUP:
                self._menu()
            elif message == WM_CLOSE:
                self._tell(NIM_DELETE, "")
                user.DestroyWindow(window)
            elif message == WM_DESTROY:
                user.PostQuitMessage(0)
            else:
                return user.DefWindowProcW(window, message, w, p)
            return 0

        kept = proc_type(proc)
        kind = WindowClass(proc=kept, name="AertakTray")
        user.RegisterClassW(ctypes.byref(kind))
        self.file = self.icon = None
        self._draw()
        self.window = user.CreateWindowExW(0, "AertakTray", APP_NAME, 0, 0, 0, 0, 0, None, None, None, None)
        if not self.window:
            raise ctypes.WinError(ctypes.get_last_error())
        user.SetTimer(self.window, 1, 1000, None)
        message = wintypes.MSG()
        while user.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            user.DispatchMessageW(ctypes.byref(message))

    def _tell(self, what: int, tip: str) -> bool:
        data = _Icon(size=ctypes.sizeof(_Icon), window=self.window, id=1, flags=7, message=WM_ICON,
                     icon=self.icon, tip=tip[:127])
        return bool(self._shell.Shell_NotifyIconW(what, ctypes.byref(data)))

    def _draw(self) -> bool:
        """Load the icon again if the taskbar changed colour."""
        file = icon()
        if file == self.file:
            return False
        user, old = self._user, self.icon
        self.icon = user.LoadImageW(None, str(file), 1, user.GetSystemMetrics(49), user.GetSystemMetrics(50), 0x10)
        self.file = file
        if old:
            user.DestroyIcon(old)
        return True

    def _refresh(self) -> None:
        tip = self._tip() if self.service.web is not None else ""
        if not self._draw() and tip == self.shown:
            return
        if not tip:
            self._tell(NIM_DELETE, "")
        elif not self._tell(NIM_MODIFY if self.shown else NIM_ADD, tip):
            return
        self.shown = tip

    def _tip(self) -> str:
        runs = [r for r in list(self.service.library.queue.runs) if r["state"] == "running"]
        if not runs:
            return f"{APP_NAME}\nReady"
        step = next((s for s in runs[0]["steps"] if s["state"] == "running"), None)
        doing = f": {step['title']} {round(step['fraction'] * 100)}%" if step else ""
        return f"{APP_NAME}\n{runs[0]['project_name'][:50]}{doing}"

    def _open_web(self) -> None:
        if self.service.web is not None:
            webbrowser.open(f"http://127.0.0.1:{self.service.web.port}")

    def _start(self, module: str, *words: str) -> None:
        with open(config.HOME / f"{module.rsplit('.', 1)[-1]}.log", "wb") as log:
            subprocess.Popen([sys.executable, "-u", "-m", module, *words], cwd=str(ROOT), stdin=subprocess.DEVNULL,
                             stdout=log, stderr=log, creationflags=0x08000000)

    def _menu(self) -> None:
        user = self._user
        menu = user.CreatePopupMenu()
        for key, title in ((OPEN, "Open the web page"), (STUDIO, "Open Studio"), (CHOOSER, "Start window"),
                           (0, None), (STOP, "Stop Aertak")):
            user.AppendMenuW(menu, 0 if key else 0x800, key, title)
        at = wintypes.POINT()
        user.GetCursorPos(ctypes.byref(at))
        user.SetForegroundWindow(self.window)
        picked = user.TrackPopupMenu(menu, 0x100 | 0x2, at.x, at.y, 0, self.window, None)
        user.PostMessageW(self.window, 0, 0, 0)
        user.DestroyMenu(menu)
        if picked == OPEN:
            self._open_web()
        elif picked == STUDIO:
            self._start("aertak.studio")
        elif picked == CHOOSER:
            self._start("aertak.start", "--choose")
        elif picked == STOP:
            self._stop()

    def _stop(self) -> None:
        if self.service.library.queue.busy and self._user.MessageBoxW(
                self.window, "A project is being processed. Stop it too?\n\nIt continues the next time Aertak starts.",
                APP_NAME, 0x4 | 0x20 | 0x10000) != 6:
            return
        config.change(web=False)
        self.service.closing.set()
