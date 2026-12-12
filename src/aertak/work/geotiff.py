"""Georeferenced TIFFs written strip by strip, so a raster never has to fit in memory."""
from __future__ import annotations

import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from aertak.config import swap

TILE = 512
BIG = 3_900_000_000


class GeoTiff:
    """Give :meth:`add` the rows from north to south, then leave the ``with`` block."""

    def __init__(self, path: Path, width: int, height: int, bands: int, kind: str, x0: float,
                 y1: float, pixel: float, epsg: int | None, nodata: float | None = None) -> None:
        self.path, self.width, self.height, self.bands = Path(path), int(width), int(height), bands
        self.kind, self.x0, self.y1, self.pixel = np.dtype(kind), x0, y1, pixel
        self.epsg, self.nodata = epsg, nodata
        self.big = self.width * self.height * bands * self.kind.itemsize > BIG
        self._rows: list[np.ndarray] = []
        self._held = 0
        self._tiles: list[tuple[int, int]] = []
        self._pool = ThreadPoolExecutor(8)

    def __enter__(self) -> "GeoTiff":
        self._f = self.path.with_suffix(".part").open("wb")
        self._f.write(struct.pack("<2sHHHQ", b"II", 43, 8, 0, 0) if self.big
                      else struct.pack("<2sHI", b"II", 42, 0))
        return self

    def add(self, rows: np.ndarray) -> None:
        self._rows.append(np.asarray(rows, self.kind).reshape(-1, self.width, self.bands))
        self._held += len(self._rows[-1])
        while self._held >= TILE:
            self._flush(TILE)

    def _flush(self, n: int) -> None:
        block = np.concatenate(self._rows) if len(self._rows) > 1 else self._rows[0]
        self._rows = [block[n:]] if len(block) > n else []
        self._held = len(block) - min(n, len(block))
        block = block[:n]
        cells = []
        for x in range(0, self.width, TILE):
            part = block[:, x:x + TILE]
            if part.shape[:2] != (TILE, TILE):
                fill = self.nodata if self.nodata is not None else 0
                whole = np.full((TILE, TILE, self.bands), fill, self.kind)
                whole[:part.shape[0], :part.shape[1]] = part
                part = whole
            cells.append(np.ascontiguousarray(part))
        for data in self._pool.map(lambda c: zlib.compress(c, 5), cells):
            self._tiles.append((self._f.tell(), len(data)))
            self._f.write(data)

    def __exit__(self, kind, error, trace) -> None:
        try:
            if kind is None:
                if self._held:
                    self._flush(self._held)
                self._directory()
        finally:
            self._f.close()
            self._pool.shutdown()
        part = self.path.with_suffix(".part")
        if kind is None:
            swap(part, self.path)
        else:
            part.unlink(missing_ok=True)

    def _directory(self) -> None:
        wide = ("Q", 16) if self.big else ("I", 4)
        bits = self.kind.itemsize * 8
        sample = 3 if self.kind.kind == "f" else 1
        tags = [(256, 4, [self.width]), (257, 4, [self.height]), (258, 3, [bits] * self.bands),
                (259, 3, [8]), (262, 3, [2 if self.bands >= 3 else 1]), (277, 3, [self.bands]),
                (284, 3, [1]), (322, 3, [TILE]), (323, 3, [TILE]),
                (324, wide[1], [t[0] for t in self._tiles]), (325, 4, [t[1] for t in self._tiles]),
                (339, 3, [sample] * self.bands),
                (33550, 12, [self.pixel, self.pixel, 0.0]),
                (33922, 12, [0.0, 0.0, 0.0, self.x0, self.y1, 0.0])]
        if self.bands == 4:
            tags.append((338, 3, [2]))
        if self.epsg:
            tags.append((34735, 3, [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, self.epsg]))
        if self.nodata is not None:
            tags.append((42113, 2, f"{self.nodata:g}\0".encode()))
        tags.sort()
        codes = {2: "s", 3: "H", 4: "I", 12: "d", 16: "Q"}
        packed = []
        for tag, code, values in tags:
            data = values if code == 2 else struct.pack(f"<{len(values)}{codes[code]}", *values)
            packed.append((tag, code, len(values), data))
        room = 8 if self.big else 4
        entries = b""
        for tag, code, count, data in packed:
            if len(data) <= room:
                value = data.ljust(room, b"\0")
            else:
                if self._f.tell() % 2:
                    self._f.write(b"\0")
                value = struct.pack("<Q" if self.big else "<I", self._f.tell())
                self._f.write(data)
            entries += struct.pack("<HHQ" if self.big else "<HHI", tag, code, count) + value
        if self._f.tell() % 2:
            self._f.write(b"\0")
        at = self._f.tell()
        self._f.write(struct.pack("<Q" if self.big else "<H", len(packed)) + entries
                      + struct.pack("<Q" if self.big else "<I", 0))
        self._f.seek(8 if self.big else 4)
        self._f.write(struct.pack("<Q" if self.big else "<I", at))
