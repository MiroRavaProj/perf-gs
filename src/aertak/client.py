"""How the window and the command line talk to the background service, starting it if needed."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from aertak import config

INFO = config.HOME / "service.json"


class ServiceError(RuntimeError):
    """What the service answered when it could not do something."""


def stamp() -> str:
    """Changes whenever the code of the service does."""
    folder = Path(__file__).parent
    return str(max(int(p.stat().st_mtime) for p in folder.rglob("*.py")))


class Client:
    def __init__(self) -> None:
        self.info: dict = {}

    def call(self, method: str, path: str, body=None, timeout: float = 30.0):
        if not self.info:
            self.info = config.read_json(INFO) or {}
        if not self.info:
            raise ConnectionError("the service is not running")
        wire = http.client.HTTPConnection("127.0.0.1", self.info["port"], timeout=timeout)
        try:
            wire.request(method, f"/api/v1{path}", json.dumps(body).encode() if body is not None else None,
                         {"Content-Type": "application/json",
                          "Authorization": f"Bearer {self.info['token']}"})
            reply = wire.getresponse()
            data = reply.read()
        except (OSError, http.client.HTTPException) as error:
            self.info = {}
            raise ConnectionError(f"the service does not answer: {error}") from None
        finally:
            wire.close()
        answer = json.loads(data) if "json" in (reply.getheader("Content-Type") or "") else data
        if reply.status >= 400:
            said = answer.get("detail", answer) if isinstance(answer, dict) else str(reply.status)
            raise ServiceError(said if isinstance(said, str) else json.dumps(said))
        return answer

    def get(self, path: str, /):
        return self.call("GET", path)

    def post(self, path: str, /, **body):
        return self.call("POST", path, body)

    def patch(self, path: str, /, **body):
        return self.call("PATCH", path, body)

    def delete(self, path: str):
        return self.call("DELETE", path)

    def running(self) -> dict | None:
        self.info = {}
        try:
            return self.call("GET", "/ping", timeout=4.0)
        except (ConnectionError, ServiceError):
            return None

    def ensure(self) -> "Client":
        """Start the service unless it runs; an idle one made of older code is replaced."""
        found = self.running()
        if found is not None and found["stamp"] != stamp() and not found["busy"]:
            try:
                self.post("/shutdown")
            except (ConnectionError, ServiceError):
                pass
            until = time.time() + 15
            while time.time() < until and self.running() is not None:
                time.sleep(0.2)
            found = None
        if found is None:
            config.HOME.mkdir(parents=True, exist_ok=True)
            with open(config.HOME / "service.log", "ab") as log:
                flags = (0x08000000 | 0x00000200) if os.name == "nt" else 0
                subprocess.Popen([sys.executable, "-u", "-m", "aertak.service"], stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=log, creationflags=flags, close_fds=True,
                                 cwd=str(Path(__file__).resolve().parents[2]),
                                 start_new_session=os.name != "nt")
            until = time.time() + 40
            while self.running() is None:
                if time.time() > until:
                    raise ConnectionError(f"the service did not start; see {config.HOME / 'service.log'}")
                time.sleep(0.25)
        return self
