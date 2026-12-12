"""The background service: the projects, the queue and the web API, in one process.

It answers this PC's programs (Studio, the ``aertak`` command) on a private port with a token,
and, when the user turns it on, the local network on the web port behind a login."""
from __future__ import annotations

import os
import secrets
import socket
import sys
import threading
import time

import uvicorn

from aertak import config
from aertak.client import stamp
from aertak.library import Library
from aertak.tray import Tray
from aertak.users import Users
from aertak.views import Views

IDLE_S = 1800.0


class Server:
    """A web server in a thread."""

    def __init__(self, app, host: str, port: int) -> None:
        self.port = port
        self._server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning",
                                                     access_log=False, server_header=False,
                                                     timeout_keep_alive=30))
        self._thread = threading.Thread(target=self._server.run, daemon=True, name=f"http-{port}")
        self._thread.start()
        until = time.time() + 15
        while not self._server.started:
            if time.time() > until or not self._thread.is_alive():
                raise OSError(f"port {port} could not be opened; is another program using it?")
            time.sleep(0.05)

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(5.0)


class Service:
    def __init__(self) -> None:
        self.stamp = stamp()
        self.token = secrets.token_urlsafe(32)
        self.library, self.users = Library(), Users()
        self.views = Views(self.library)
        self.web: Server | None = None
        self.web_error = ""
        self.touched = time.time()
        self.closing = threading.Event()

    def set_web(self, on: bool) -> None:
        """Open or close the web pages for the local network."""
        if self.web is not None:
            self.web.stop()
            self.web = None
        self.web_error = ""
        if not on:
            return
        if not self.users.any:
            self.web_error = "set a password first"
            return
        from aertak.web.api import make_app
        try:
            self.web = Server(make_app(self, local=False), os.environ.get("AERTAK_WEB_HOST", "0.0.0.0"), int(config.settings()["port"]))
        except OSError as error:
            self.web_error = str(error)

    def address(self) -> str:
        """Where other computers find the web pages."""
        if self.web is None:
            return ""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.connect(("192.168.255.255", 1))
                ip = s.getsockname()[0]
            except OSError:
                ip = "127.0.0.1"
        return f"http://{ip}:{self.web.port}"

    def run(self) -> None:
        from aertak.client import INFO
        from aertak.web.api import make_app
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        Server(make_app(self, local=True), "127.0.0.1", port)
        config.write_json(INFO, {"port": port, "pid": os.getpid(), "token": self.token})
        self.library.queue.start()
        self.set_web(bool(config.settings()["web"]))
        tray = Tray(self)
        while not self.closing.wait(1.0):
            if self.library.queue.busy or self.web is not None:
                self.touched = max(self.touched, time.time() - IDLE_S + 60)
            if time.time() - self.touched > IDLE_S:
                break
        tray.close()
        self.library.queue.close()
        if (config.read_json(INFO) or {}).get("pid") == os.getpid():
            try:
                INFO.unlink(missing_ok=True)
            except OSError:
                pass


def main() -> int:
    config.HOME.mkdir(parents=True, exist_ok=True)
    lock = open(config.HOME / "service.lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("[service] already running", flush=True)
        return 0
    print(f"[service] started, process {os.getpid()}", flush=True)
    Service().run()
    print("[service] ended", flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
