"""Map tiles (``z/x/y``, web Mercator) of an orthophoto or a surface model."""
from __future__ import annotations

import io
import json
import math
import mmap
import os
import struct
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

from aertak.work.geotiff import TILE, GeoTiff

SIZE = 256
SMALLEST = 512
CACHED = 256
WORLD = 2 * math.pi * 6378137.0
RAMP = np.array([[48, 18, 59], [70, 107, 227], [40, 187, 235], [50, 241, 151], [163, 252, 60],
                 [237, 208, 58], [251, 128, 34], [209, 49, 5], [122, 4, 3]], np.float32)
_TYPES = {1: "B", 2: "s", 3: "H", 4: "I", 12: "d", 16: "Q"}
_lock = threading.RLock()


class Raster:
    """A GeoTIFF of :class:`aertak.work.geotiff.GeoTiff`, read tile by tile."""

    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                self._read_tags(m)
        except (struct.error, KeyError, ValueError):
            raise ValueError(f"{path.name} is not laid out in tiles") from None
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def _read_tags(self, m) -> None:
        if m[:2] != b"II":
            raise ValueError
        big = struct.unpack_from("<H", m, 2)[0] == 43
        at = struct.unpack_from("<Q", m, 8)[0] if big else struct.unpack_from("<I", m, 4)[0]
        n = struct.unpack_from("<Q" if big else "<H", m, at)[0]
        at += 8 if big else 2
        tags = {}
        for i in range(n):
            p = at + i * (20 if big else 12)
            tag, kind, count = struct.unpack_from("<HHQ" if big else "<HHI", m, p)
            if kind not in _TYPES:
                continue
            form = f"<{count}{_TYPES[kind]}"
            spot = p + (12 if big else 8)
            if struct.calcsize(form) > (8 if big else 4):
                spot = struct.unpack_from("<Q" if big else "<I", m, spot)[0]
            tags[tag] = struct.unpack_from(form, m, spot)
        if tags[259][0] != 8 or tags[322][0] != TILE or tags[323][0] != TILE or tags.get(317, (1,))[0] != 1:
            raise ValueError
        self.width, self.height, self.bands = tags[256][0], tags[257][0], tags[277][0]
        self.kind = np.dtype("<f4" if tags.get(339, (1,))[0] == 3 else "u1")
        self.pixel, self.x0, self.y1 = tags[33550][0], tags[33922][3], tags[33922][4]
        geo = tags.get(34735, ())
        self.epsg = next((geo[i + 3] for i in range(4, len(geo), 4) if geo[i] == 3072), 0)
        nodata = tags.get(42113)
        self.nodata = float(nodata[0].split(b"\0")[0]) if nodata else 0.0
        self._at, self._bytes = tags[324], tags[325]
        self._across = -(-self.width // TILE)

    def _tile(self, k: int) -> np.ndarray:
        with self._lock:
            if k in self._cache:
                self._cache.move_to_end(k)
                return self._cache[k]
        with self.path.open("rb") as f:
            f.seek(self._at[k])
            data = zlib.decompress(f.read(self._bytes[k]))
        tile = np.frombuffer(data, self.kind).reshape(TILE, TILE, self.bands)
        with self._lock:
            self._cache[k] = tile
            while len(self._cache) > CACHED:
                self._cache.popitem(last=False)
        return tile

    def window(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Pixels [y0, y1) x [x0, x1); what lies outside is empty."""
        out = np.full((y1 - y0, x1 - x0, self.bands), self.nodata, self.kind)
        for ty in range(max(0, y0) // TILE, (min(self.height, y1) - 1) // TILE + 1):
            for tx in range(max(0, x0) // TILE, (min(self.width, x1) - 1) // TILE + 1):
                left, top = max(x0, tx * TILE), max(y0, ty * TILE)
                right = min(x1, (tx + 1) * TILE, self.width)
                low = min(y1, (ty + 1) * TILE, self.height)
                if right > left and low > top:
                    out[top - y0:low - y0, left - x0:right - x0] = self._tile(ty * self._across + tx)[
                        top - ty * TILE:low - ty * TILE, left - tx * TILE:right - tx * TILE]
        return out


def _half(block: np.ndarray, nodata: float) -> np.ndarray:
    """``block`` at half the size, ignoring what is empty."""
    h, w, bands = block.shape
    block = np.pad(block, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    quads = block.reshape((h + 1) // 2, 2, (w + 1) // 2, 2, bands).astype(np.float32)
    if bands == 4:
        alpha = quads[..., 3:]
        whole = alpha.sum((1, 3))
        rgb = (quads[..., :3] * alpha).sum((1, 3)) / np.maximum(whole, 1)
        return np.rint(np.concatenate([rgb, whole / 4], 2)).astype(np.uint8)
    there = quads != nodata
    count = there.sum((1, 3))
    return np.where(count > 0, (quads * there).sum((1, 3)) / np.maximum(count, 1), nodata).astype(np.float32)


def _convert(path: Path, out: Path) -> None:
    """A GeoTIFF of any other layout, made one of ours."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as image:
        tags = image.tag_v2
        pixel, tie, geo = tags[33550][0], tags[33922], tags.get(34735, ())
        epsg = next((geo[i + 3] for i in range(4, len(geo), 4) if geo[i] == 3072), None)
        if image.mode == "F":
            nodata = float(str(tags.get(42113, "-9999")).strip("\0 "))
            bands, kind = 1, "f4"
        else:
            image, nodata, bands, kind = image.convert("RGBA"), None, 4, "u1"
        with GeoTiff(out, image.width, image.height, bands, kind, tie[3], tie[4], pixel, epsg, nodata) as tif:
            for top in range(0, image.height, TILE):
                tif.add(np.asarray(image.crop((0, top, image.width, min(image.height, top + TILE)))))


def build(path: Path, folder: Path, check=lambda: None) -> None:
    """Make the smaller copies of ``path`` that zoomed-out tiles are cut from, in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{path.stem}.lock", "a+b") as held:
        _hold(held, check)
        _build(path, folder, check)


def _hold(file, check) -> None:
    """Wait until no other process has ``file`` locked, then lock it until it is closed."""
    if os.name != "nt":
        import fcntl
        fcntl.flock(file, fcntl.LOCK_EX)
        return
    import msvcrt
    while True:
        file.seek(0)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError:
            check()
            time.sleep(0.2)


def _build(path: Path, folder: Path, check) -> None:
    stat = path.stat()
    note = {"size": stat.st_size, "time": stat.st_mtime_ns}
    done = folder / f"{path.stem}.json"
    try:
        if json.loads(done.read_text())["of"] == note:
            return
    except (OSError, ValueError, KeyError):
        pass
    source, names = path, []
    try:
        Raster(path)
    except ValueError:
        source = folder / f"{path.stem}_0.tif"
        _convert(path, source)
        names.append(source.name)
    level = 0
    while True:
        raster = Raster(source)
        if max(raster.width, raster.height) <= SMALLEST:
            break
        level += 1
        out = folder / f"{path.stem}_{level}.tif"
        width, height = -(-raster.width // 2), -(-raster.height // 2)
        with GeoTiff(out, width, height, raster.bands, raster.kind.str, raster.x0, raster.y1,
                     raster.pixel * 2, raster.epsg, raster.nodata if raster.bands == 1 else None) as tif:
            for top in range(0, raster.height, TILE * 2):
                check()
                tif.add(_half(raster.window(0, top, raster.width, min(raster.height, top + TILE * 2)),
                              raster.nodata))
        names.append(out.name)
        source = out
    own = not (names and names[0].endswith("_0.tif"))
    done.write_text(json.dumps({"of": note, "levels": ([str(path)] if own else []) + names}))


def utm(lon: np.ndarray, lat: np.ndarray, zone: int, south: bool) -> tuple[np.ndarray, np.ndarray]:
    from trainer.frontend.geo import _AA, _ALPHA, _K0, _N
    phi, lam = np.radians(lat), np.radians(lon - (zone * 6 - 183))
    e2 = 2 * math.sqrt(_N) / (1 + _N)
    t = np.sinh(np.arctanh(np.sin(phi)) - e2 * np.arctanh(e2 * np.sin(phi)))
    xi0, eta0 = np.arctan2(t, np.cos(lam)), np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))
    xi, eta = xi0.copy(), eta0.copy()
    for j, a in enumerate(_ALPHA, start=1):
        xi += a * np.sin(2 * j * xi0) * np.cosh(2 * j * eta0)
        eta += a * np.cos(2 * j * xi0) * np.sinh(2 * j * eta0)
    return 500_000.0 + _K0 * _AA * eta, (10_000_000.0 if south else 0.0) + _K0 * _AA * xi


def lonlat(z: int, x, y) -> tuple[np.ndarray, np.ndarray]:
    n = 2.0 ** z
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    return x / n * 360 - 180, np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * y / n))))


class Layer:
    """One raster and its smaller copies, as map tiles."""

    def __init__(self, path: Path, folder: Path) -> None:
        with _lock:
            build(path, folder)
        levels = json.loads((folder / f"{path.stem}.json").read_text())["levels"]
        self.levels = [Raster(folder / n) for n in levels]
        base = self.levels[0]
        zone = base.epsg % 100
        if base.epsg // 100 not in (326, 327) or not 1 <= zone <= 60:
            raise ValueError(f"{path.name} is not in a UTM system")
        self.zone, self.south = zone, base.epsg // 100 == 327
        self.surface = base.bands == 1
        from trainer.frontend.geo import utm_to_wgs84
        x1, y0 = base.x0 + base.width * base.pixel, base.y1 - base.height * base.pixel
        corners = [utm_to_wgs84(x, y, self.zone, self.south) for x in (base.x0, x1) for y in (y0, base.y1)]
        lons, lats = [c[0] for c in corners], [c[1] for c in corners]
        self.bounds = (min(lons), min(lats), max(lons), max(lats))
        across = WORLD * math.cos(math.radians(sum(self.bounds[1::2]) / 2))
        self.maxzoom = min(24, max(1, math.ceil(math.log2(across / (SIZE * base.pixel)) - 0.2)))
        extent = max(base.width, base.height) * base.pixel
        self.minzoom = max(0, min(self.maxzoom, math.floor(math.log2(across / extent)) - 1))
        self.heights = (0.0, 1.0)
        if self.surface:
            small = self.levels[-1]
            values = small.window(0, 0, small.width, small.height)
            values = values[values != small.nodata]
            if values.size:
                low, high = np.percentile(values, [8, 98])
                self.heights = (float(low), max(float(high), float(low) + 0.5))

    def _sample(self, z: int, x: int, y: int):
        steps = np.linspace(0, 1, 17)
        lon, lat = lonlat(z, x + steps[None, :].repeat(17, 0), y + steps[:, None].repeat(17, 1))
        east, north = utm(lon, lat, self.zone, self.south)
        base = self.levels[0]
        if (east.max() < base.x0 or east.min() > base.x0 + base.width * base.pixel or north.min() > base.y1
                or north.max() < base.y1 - base.height * base.pixel):
            return None
        ground = math.hypot(east[8, -1] - east[8, 0], north[8, -1] - north[8, 0]) / SIZE
        level = min(len(self.levels) - 1, max(0, math.floor(math.log2(ground / base.pixel) + 0.15)
                                                + self.surface))
        raster = self.levels[level]
        at = (np.arange(SIZE) + 0.5) / SIZE * 16
        i = np.minimum(at.astype(int), 15)
        f = at - i

        def fine(grid):
            rows = grid[i] * (1 - f)[:, None] + grid[i + 1] * f[:, None]
            return rows[:, i] * (1 - f) + rows[:, i + 1] * f

        px = (fine(east) - raster.x0) / raster.pixel - 0.5
        py = (raster.y1 - fine(north)) / raster.pixel - 0.5
        left, top = int(px.min()) - 1, int(py.min()) - 1
        block = raster.window(left, top, int(px.max()) + 3, int(py.max()) + 3)
        ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
        fx, fy = (px - ix)[..., None], (py - iy)[..., None]
        ix, iy = ix - left, iy - top
        there = (block[..., 3:] if not self.surface else block != raster.nodata).astype(np.float32)
        values = block.astype(np.float32) * there
        total = weight = 0.0
        for dy, dx, w in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)),
                          (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
            total = total + values[iy + dy, ix + dx] * w
            weight = weight + there[iy + dy, ix + dx] * w
        return total / np.maximum(weight, 1e-6), weight, ground

    def tile(self, z: int, x: int, y: int) -> np.ndarray | None:
        """The tile as RGBA pixels, or None where there is nothing."""
        found = self._sample(z, x, y)
        if found is None:
            return None
        values, weight, ground = found
        if not weight.any():
            return None
        if not self.surface:
            return np.concatenate([values[..., :3], weight], 2).clip(0, 255).round().astype(np.uint8)
        height = values[..., 0]
        low, high = self.heights
        at = np.clip((height - low) / (high - low), 0, 1) * (len(RAMP) - 1)
        i = np.minimum(at.astype(int), len(RAMP) - 2)
        rgb = RAMP[i] + (RAMP[i + 1] - RAMP[i]) * (at - i)[..., None]
        full = weight[..., 0] > 0.1
        flat = np.where(full, height, height[full].mean() if full.any() else 0.0)
        dy, dx = np.gradient(flat, max(ground, 0.05))
        light = (1 + 0.7 * dx - 0.7 * dy) / np.sqrt(1 + dx * dx + dy * dy)
        rgb = rgb * np.clip(0.55 + 0.45 * light, 0.3, 1.25)[..., None]
        return np.concatenate([rgb, np.where(full, 255.0, 0.0)[..., None]], 2).clip(0, 255).astype(np.uint8)


class Tiles:
    """The open layers; :meth:`png` cuts a tile."""

    def __init__(self) -> None:
        self._open: OrderedDict[tuple, Layer] = OrderedDict()
        self._lock = threading.Lock()

    def layers(self, paths: list[Path], folder: Path) -> list[Layer]:
        out = []
        for path in paths:
            stat = path.stat()
            key = (str(path), stat.st_size, stat.st_mtime_ns)
            with self._lock:
                layer = self._open.get(key)
                if layer is None:
                    layer = self._open[key] = Layer(path, folder)
                    while len(self._open) > 24:
                        self._open.popitem(last=False)
                self._open.move_to_end(key)
            out.append(layer)
        return out

    def png(self, paths: list[Path], folder: Path, z: int, x: int, y: int) -> bytes | None:
        from PIL import Image
        if not (0 <= z <= 26 and 0 <= x < 2 ** z and 0 <= y < 2 ** z):
            return None
        whole = None
        for layer in self.layers(paths, folder):
            pixels = layer.tile(z, x, y)
            if pixels is not None:
                whole = pixels if whole is None else np.where(pixels[..., 3:] >= whole[..., 3:], pixels, whole)
        if whole is None:
            return None
        out = io.BytesIO()
        Image.fromarray(whole, "RGBA").save(out, "PNG", compress_level=3)
        return out.getvalue()

    def about(self, paths: list[Path], folder: Path) -> dict:
        layers = self.layers(paths, folder)
        bounds = [f(v) for f, v in zip((min, min, max, max), zip(*(la.bounds for la in layers)))]
        out = {"tilejson": "3.0.0", "scheme": "xyz", "bounds": bounds,
               "minzoom": min(la.minzoom for la in layers), "maxzoom": max(la.maxzoom for la in layers)}
        if layers[0].surface:
            out["heights"] = [round(min(la.heights[0] for la in layers), 2),
                              round(max(la.heights[1] for la in layers), 2)]
        return out
