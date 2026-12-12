"""The background maps under an orthophoto, fetched once each and kept on this PC."""
from __future__ import annotations

import os
import threading
import time
import uuid

from trainer.frontend.viewer import basemap as web_maps

RETRY_S = 60.0
REGIONS = {"Switzerland": (5.9, 45.8, 10.5, 47.85)}
_failed: dict[tuple, float] = {}
_at_once = threading.Semaphore(4)


def sources(bounds=None) -> list[dict]:
    """The background maps there are, without those of regions ``bounds`` is not in."""
    out = []
    for s in web_maps.SOURCES:
        box = REGIONS.get(s.region)
        if box and bounds and (bounds[2] < box[0] or bounds[0] > box[2] or bounds[3] < box[1]
                               or bounds[1] > box[3]):
            continue
        out.append({"id": s.key, "title": s.label, "attribution": s.attribution, "maxzoom": s.max_zoom})
    return out


def tile(source: str, z: int, x: int, y: int) -> bytes | None:
    """A tile's picture (PNG or JPEG), or None when there is none to be had."""
    found = web_maps.SOURCE_MAP.get(source)
    if found is None or not (0 <= z <= found.max_zoom and 0 <= x < 2 ** z and 0 <= y < 2 ** z):
        return None
    path = web_maps.CACHE_DIR / source / str(z) / str(x) / f"{y}.img"
    try:
        return path.read_bytes()
    except OSError:
        pass
    key = (source, z, x, y)
    if time.time() - _failed.get(key, 0.0) < RETRY_S:
        return None
    with _at_once:
        try:
            data = web_maps._http_get(found.url.format(z=z, x=x, y=y))
        except (OSError, ValueError):
            if len(_failed) > 5000:
                _failed.clear()
            _failed[key] = time.time()
            return None
    tmp = path.with_name(f"{y}.{uuid.uuid4().hex[:8]}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
    return data
