# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Web-map tiles for the viewer's minimap (opt-in: nothing is fetched until a basemap is chosen).

Tiles download on a small worker pool, are cached on disk (``~/.perfgs/tiles``) as the
providers' usage policies ask, and are decoded to RGBA arrays; the render thread turns them
into textures (:meth:`TileCache.texture`), never blocking on the network.
"""
from __future__ import annotations

import io
import queue
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_DIR = Path.home() / ".perfgs" / "tiles"
USER_AGENT = "PERF-GS-viewer/0.1 (+https://github.com/electronicarts/perf-gs)"
MAX_TEXTURES = 160


@dataclass(frozen=True)
class TileSource:
    key: str
    label: str
    url: str                     # {z} {x} {y}
    attribution: str
    max_zoom: int = 19
    region: str = ""             # "" = worldwide


SOURCES: tuple[TileSource, ...] = (
    TileSource("osm", "OpenStreetMap", "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
               "© OpenStreetMap contributors", 19),
    TileSource("opentopo", "OpenTopoMap", "https://tile.opentopomap.org/{z}/{x}/{y}.png",
               "© OpenStreetMap contributors, SRTM | © OpenTopoMap (CC-BY-SA)", 17),
    TileSource("swisstopo", "swisstopo map",
               "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.pixelkarte-farbe/default/current/3857/{z}/{x}/{y}.jpeg",
               "© swisstopo", 19, "Switzerland"),
    TileSource("swissimage", "SWISSIMAGE aerial",
               "https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage/default/current/3857/{z}/{x}/{y}.jpeg",
               "© swisstopo", 20, "Switzerland"),
)
SOURCE_MAP = {s.key: s for s in SOURCES}

_MISSING = object()


class TileCache:
    """Asynchronous tile store: :meth:`get` returns pixels when ready, else queues a download."""

    def __init__(self, cache_dir: Path = CACHE_DIR, workers: int = 4,
                 fetch=None) -> None:
        self._dir = cache_dir
        self._fetch = fetch or _http_get
        self._pixels: dict[tuple, np.ndarray | object] = {}
        self._pending: set[tuple] = set()
        self._lock = threading.Lock()
        self._queue: queue.LifoQueue = queue.LifoQueue()   # newest view first
        self._textures: dict[tuple, object] = {}
        self._order: list[tuple] = []
        self._used: dict[tuple, int] = {}      # UI frame each texture was last drawn in
        self.errors = 0
        self.revision = 0            # bumps when a tile arrives (the map redraws)
        for _ in range(workers):
            threading.Thread(target=self._worker, daemon=True, name="basemap-tiles").start()

    def get(self, source: TileSource, z: int, x: int, y: int) -> np.ndarray | None:
        key = (source.key, z, x, y)
        with self._lock:
            pix = self._pixels.get(key)
            if pix is not None:
                return None if pix is _MISSING else pix
            if key not in self._pending:
                self._pending.add(key)
                self._queue.put((source, key))
        return None

    def texture(self, device, source: TileSource, z: int, x: int, y: int):
        """A GPU texture of the tile (created on first use, LRU-capped), or None if not loaded."""
        from trainer.frontend.viewer.ui import textures as ui_textures
        key = (source.key, z, x, y)
        tex = self._textures.get(key)
        if tex is not None:
            self._used[key] = ui_textures.frame()
            return tex
        pix = self.get(source, z, x, y)
        if pix is None:
            return None
        import slangpy as spy
        tex = device.create_texture(
            format=spy.Format.rgba8_unorm_srgb, width=pix.shape[1], height=pix.shape[0],
            usage=spy.TextureUsage.shader_resource, data=pix, label="basemap_tile")
        self._textures[key] = tex
        self._order.append(key)
        self._used[key] = ui_textures.frame()
        # Oldest first, never one this frame already drew (its ID is in the draw data).
        excess = len(self._order) - MAX_TEXTURES
        for old in [k for k in self._order if not ui_textures.used_this_frame(self._used[k])]:
            if excess <= 0:
                break
            self._order.remove(old)
            self._used.pop(old, None)
            ui_textures.release_later(self._textures.pop(old, None))
            excess -= 1
        return tex

    def drop_queue(self) -> None:
        """Forget tiles not yet started (the view moved on)."""
        with self._lock:
            while True:
                try:
                    _, key = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._pending.discard(key)

    def _worker(self) -> None:
        while True:
            source, key = self._queue.get()
            pix = None
            try:
                pix = self._load(source, key)
            except Exception:       # noqa: BLE001 - offline / 404: draw nothing for this tile
                self.errors += 1
            with self._lock:
                self._pending.discard(key)
                self._pixels[key] = pix if pix is not None else _MISSING
                self.revision += 1

    def _load(self, source: TileSource, key: tuple) -> np.ndarray:
        from PIL import Image
        _, z, x, y = key
        path = self._dir / source.key / str(z) / str(x) / f"{y}.img"
        if path.is_file():
            data = path.read_bytes()
        else:
            data = self._fetch(source.url.format(z=z, x=x, y=y))
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            except OSError:
                pass
        img = Image.open(io.BytesIO(data)).convert("RGBA")
        return np.array(img, dtype=np.uint8, copy=True, order="C")   # writable: nanobind needs it


def _release_ui_texture(tex) -> None:
    """Release a UI texture once no rendered frame can still reference it."""
    from trainer.frontend.viewer.ui import textures as ui_textures
    ui_textures.release_later(tex)


def _http_get(url: str, timeout: float = 10.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:   # noqa: S310 - fixed https hosts
        return resp.read()
