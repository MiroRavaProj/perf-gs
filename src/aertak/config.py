"""Where the studio keeps its own settings (not the projects): ``~/.aertak``."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

HOME = Path(os.environ.get("AERTAK_HOME") or Path.home() / ".aertak")
DEFAULTS = {
    "projects": "D:/Aertak Projects" if os.path.isdir("D:/") else str(Path.home() / "Aertak Projects"),
    "last_folder": "",
    "at_once": "smart",
    "web": False,
    "port": 8870,
    "free_noise": False,
    "basemap": "osm",
    "region_points": 90,
}


def write_json(path: Path, data) -> None:
    """Write ``data`` so that a reader never sees half of it."""
    from trainer.survey.engine import replace_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    if not replace_file(tmp, path):
        tmp.unlink(missing_ok=True)
        raise PermissionError(f"{path} is in use by another program")


def read_json(path: Path, default=None):
    for _ in range(3):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            continue
        except (OSError, ValueError):
            break
    return default


def swap(new: Path, old: Path, patience: float = 10.0) -> None:
    """Put ``new`` in the place of ``old``, which another program may be reading just now."""
    until = time.time() + patience
    while True:
        try:
            os.replace(new, old)
            return
        except PermissionError:
            if time.time() > until:
                raise
            time.sleep(0.1)


def settings() -> dict:
    return {**DEFAULTS, **(read_json(HOME / "settings.json") or {})}


def change(**values) -> dict:
    unknown = [k for k in values if k not in DEFAULTS]
    if unknown:
        raise ValueError(f"unknown setting {unknown[0]}")
    new = {**settings(), **values}
    write_json(HOME / "settings.json", new)
    return new
