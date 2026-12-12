"""A trained model as a ``.rad`` file, which web viewers stream piece by piece.

The format, and the way splats are merged into coarser ones, are those of Spark
(https://github.com/sparkjsdev/spark, MIT; see ``web/static/vendor/LICENSE-spark.txt``).

``python -m aertak.rad MODEL.ply OUT.rad [CAMERAS.npz [REGION.json]]``"""
from __future__ import annotations

import json
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CHUNK = 65536
MIN_BATCH = 8192
BASE = 1.6
LN_MIN, LN_MAX = -12.0, 9.0
SH_C0 = 0.28209479177387814
P = 1.6075
WORKERS = 8
FIELDS = ("center", "opacity", "rgb", "scales", "quat", "sh")
OCTANTS = (0, 1, 3, 2, 6, 7, 5, 4)


def splats_of(data: dict, cameras: Path | None = None, region=None) -> dict:
    """The splats of a loaded ply worth showing, as plain arrays (quaternions x, y, z, w)."""
    from trainer.frontend.viewer.floaters import visible_mask
    eyes = dirs = None
    if cameras is not None and cameras.is_file():
        with np.load(cameras) as z:
            eyes, dirs = z["eyes"], z["dirs"]
    keep = visible_mask(data, eyes, dirs)
    opacity = np.asarray(data["opacities"], np.float32).reshape(-1)
    keep &= opacity > 0.004
    if region is not None:
        keep &= region.contains(np.asarray(data["means"]))
    quat = np.asarray(data["rot_quats"], np.float32)[keep][:, [1, 2, 3, 0]]
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    rest = data.get("features_rest")
    n = int(keep.sum())
    sh = np.zeros((n, 0), np.float16)
    if rest is not None and rest.size:
        coefficients = min(8, rest.shape[1] // 3)
        coefficients = 8 if coefficients >= 8 else 3 if coefficients >= 3 else 0
        sh = np.asarray(rest)[keep][:, :coefficients * 3].astype(np.float16)
    return {"center": np.asarray(data["means"], np.float32)[keep], "opacity": opacity[keep],
            "rgb": np.asarray(data["color_logits"], np.float32)[keep] * SH_C0 + 0.5,
            "scales": np.exp(np.asarray(data["log_scales"], np.float32)[keep]), "quat": quat, "sh": sh}


def _area(s: np.ndarray) -> np.ndarray:
    x, y, z = s[:, 0], s[:, 1], s[:, 2]
    return 4 * np.pi * (((x * y) ** P + (x * z) ** P + (y * z) ** P) / 3) ** (1 / P)


def _lod_opacity(opacity: np.ndarray) -> np.ndarray:
    return np.sqrt(1 + np.e * np.log(np.maximum(opacity, 1.0)))


def _rotations(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q.T
    m = np.empty((len(q), 3, 3), np.float64)
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)
    m[:, 2, 0], m[:, 2, 1], m[:, 2, 2] = 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)
    return m


def _quaternions(m: np.ndarray) -> np.ndarray:
    d0, d1, d2 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    squares = np.stack([1 + d0 - d1 - d2, 1 - d0 + d1 - d2, 1 - d0 - d1 + d2, 1 + d0 + d1 + d2], 1)
    best = squares.argmax(1)
    a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    xy, xz, yz = m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1]
    options = np.stack([np.stack([squares[:, 0], xy, xz, a], 1), np.stack([xy, squares[:, 1], yz, b], 1),
                        np.stack([xz, yz, squares[:, 2], c], 1), np.stack([a, b, c, squares[:, 3]], 1)], 1)
    q = options[np.arange(len(m)), best]
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def _merge(s: dict, members: np.ndarray, starts: np.ndarray) -> dict:
    """One splat for each run of ``members`` that begins at ``starts``."""
    counts = np.diff(np.append(starts, len(members)))
    group = np.repeat(np.arange(len(starts)), counts)
    scales = s["scales"][members].astype(np.float64)
    weight = _area(scales) * s["opacity"][members]
    total = np.maximum(np.add.reduceat(weight, starts), 1e-30)
    weight = (weight / total[group])[:, None]

    def mean(values):
        return np.add.reduceat(values * weight, starts, axis=0)

    place = s["center"][members].astype(np.float64)
    center = mean(place)
    off = place - center[group]
    turned = _rotations(s["quat"][members].astype(np.float64)) * scales[:, None, :]
    cov = turned @ turned.transpose(0, 2, 1) + off[:, :, None] * off[:, None, :]
    cov = np.add.reduceat(cov * weight[:, :, None], starts, axis=0)
    values, vectors = np.linalg.eigh(cov)
    size = np.maximum(np.sqrt(np.maximum(values, 0.0)), 1e-7)
    vectors[np.linalg.det(vectors) < 0, :, 0] *= -1
    return {"center": center.astype(np.float32),
            "opacity": np.clip(total / _area(size), 1e-6, 1000.0).astype(np.float32),
            "rgb": mean(s["rgb"][members]).astype(np.float32), "scales": size.astype(np.float32),
            "quat": _quaternions(vectors),
            "sh": mean(s["sh"][members].astype(np.float32)).astype(np.float16)}


def _merge_many(pool, s: dict, members: np.ndarray, starts: np.ndarray) -> dict:
    if len(starts) < 20_000:
        return _merge(s, members, starts)
    cuts = np.linspace(0, len(starts), WORKERS * 4 + 1).astype(int)
    ends = np.append(starts, len(members))
    parts = list(pool.map(lambda c: _merge(s, members[ends[c[0]]:ends[c[1]]],
                                           starts[c[0]:c[1]] - ends[c[0]]), zip(cuts[:-1], cuts[1:])))
    return {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}


def build_tree(leaves: dict, say=lambda fraction: None) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, int]:
    """Coarser splats over ``leaves``: all splats, then each one's child count, where its
    children start in a list of children, that list, and the root."""
    n = len(leaves["center"])
    room = int(n * 1.2) + 1024
    s = {k: np.empty((room, *v.shape[1:]), v.dtype) for k, v in leaves.items()}
    for k, v in leaves.items():
        s[k][:n] = v
    count, first = np.zeros(room, np.int64), np.zeros(room, np.int64)
    lists, listed, used = [], 0, n
    feature = 2 * leaves["scales"].max(1) * _lod_opacity(leaves["opacity"])
    order = np.argsort(feature, kind="stable")
    sizes = feature[order]
    low = leaves["center"].min(0).astype(np.float64)
    extent = float((leaves["center"].max(0) - low).max()) or 1.0
    level = int(np.ceil(np.log(max(float(sizes[n // 50]), extent / 2 ** 20, 1e-6)) / np.log(BASE)))
    active, taken = np.empty(0, np.int64), 0
    with ThreadPoolExecutor(WORKERS) as pool:
        while True:
            step = BASE ** level
            upto = int(np.searchsorted(sizes, step, side="right"))
            active = np.concatenate([active, order[taken:upto]])
            taken = upto
            if taken == n and (len(active) == 1 or step > 4 * extent):
                starts, key = np.zeros(1, np.int64), None
            else:
                cell = np.floor((s["center"][active] - low) / step).astype(np.int64) + 1
                key = (cell[:, 0] << 42) | (cell[:, 1] << 21) | cell[:, 2]
                sort = np.argsort(key, kind="stable")
                active, key = active[sort], key[sort]
                starts = np.flatnonzero(np.append(True, key[1:] != key[:-1])) if len(key) else key
            if len(active):
                sizes_here = np.diff(np.append(starts, len(active)))
                several = sizes_here > 1
                alone = active[starts[~several]]
                new = np.empty(0, np.int64)
                if several.any():
                    inside = np.repeat(several, sizes_here)
                    members, counts = active[inside], sizes_here[several]
                    begin = np.cumsum(counts) - counts
                    merged = _merge_many(pool, s, members, begin)
                    need = used + len(counts)
                    if need > room:
                        room = int(need * 1.3)
                        s = {k: np.concatenate([v, np.empty((room - len(v), *v.shape[1:]), v.dtype)])
                             for k, v in s.items()}
                        count = np.concatenate([count, np.zeros(room - len(count), np.int64)])
                        first = np.concatenate([first, np.zeros(room - len(first), np.int64)])
                    for k in FIELDS:
                        s[k][used:need] = merged[k]
                    count[used:need], first[used:need] = counts, listed + begin
                    lists.append(members)
                    listed += len(members)
                    new = np.arange(used, need)
                    used = need
                active = np.concatenate([alone, new])
            if taken == n and len(active) == 1:
                break
            say(taken / n)
            level += 1
    s = {k: v[:used] for k, v in s.items()}
    children = np.concatenate(lists) if lists else np.empty(0, np.int64)
    return s, count[:used], first[:used], children, int(active[0])


def _spread(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.uint64)
    for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F),
                        (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        v = (v | (v << np.uint64(shift))) & np.uint64(mask)
    return v


def _morton(points: np.ndarray) -> np.ndarray:
    low = points.min(0)
    grid = np.clip((points - low) / np.maximum(points.max(0) - low, 1e-9) * 65535, 0, 65535).astype(np.uint64)
    return _spread(grid[:, 0]) | (_spread(grid[:, 1]) << np.uint64(1)) | (_spread(grid[:, 2]) << np.uint64(2))


def _children_of(parents: np.ndarray, count, first, children) -> np.ndarray:
    n = count[parents]
    total = int(n.sum())
    if not total:
        return np.empty(0, np.int64)
    jump = np.repeat(first[parents] - (np.cumsum(n) - n), n)
    return children[jump + np.arange(total)]


def arrange(center, count, first, children, root: int) -> tuple[np.ndarray, np.ndarray]:
    """The order to store the splats in (coarse ones first, then neighbours together), and where
    each stored one's children start."""
    out, at = [np.array([root], np.int64)], 1
    new_first = np.zeros(len(center), np.int64)
    batches = [np.array([root], np.int64)] if count[root] else []
    head = 0
    while head < len(batches):
        batch = batches[head]
        batches[head] = None
        head += 1
        batch = batch[np.argsort(_morton(center[batch]), kind="stable")]
        end = -(-(at + MIN_BATCH) // CHUNK) * CHUNK
        left = []
        while len(batch):
            ends = at + np.cumsum(count[batch])
            fit = int(np.searchsorted(ends, end, side="right"))
            now = batch[:fit]
            if fit:
                new_first[now] = ends[:fit] - count[now]
                kids = _children_of(now, count, first, children)
                out.append(kids)
                at += len(kids)
                kids = kids[count[kids] > 0]
            else:
                kids = now
            if fit < len(batch):
                left = [batch[fit:], kids]
                break
            batch = kids
        rest = np.concatenate(left) if left else np.empty(0, np.int64)
        if not len(rest):
            continue
        spots = center[rest]
        low, high = spots.min(0), spots.max(0)
        size, mid = high - low, (low + high) / 2
        if size.max() >= 3 * size.min():
            axis = int(size.argmax())
            side = spots[:, axis] < mid[axis]
            halves = sorted((rest[side], rest[~side]), key=len, reverse=True)
            batches += [h for h in halves if len(h)]
        else:
            octant = ((spots >= mid) * np.array([1, 2, 4])).sum(1)
            batches += [rest[octant == k] for k in OCTANTS if (octant == k).any()]
    order = np.concatenate(out)
    return order, new_first


def _u8(values, low: float, high: float) -> np.ndarray:
    return np.rint(np.clip((values - low) / (high - low) * 255.0, 0, 255)).astype(np.uint8)


def _oct(q: np.ndarray) -> np.ndarray:
    q = np.where(q[:, 3:4] < 0, -q, q)
    theta = 2 * np.arccos(np.clip(q[:, 3], 0, 1))
    s = np.sin(theta / 2)
    axis = np.where(np.abs(s)[:, None] < 1e-6, np.array([1.0, 0, 0]), q[:, :3] / np.maximum(s, 1e-6)[:, None])
    p = axis[:, :2] / np.abs(axis).sum(1, keepdims=True)
    folded = (1 - np.abs(p[:, ::-1])) * np.where(p >= 0, 1.0, -1.0)
    p = np.where(axis[:, 2:3] < 0, folded, p)
    return np.concatenate([_u8(p, -1.0, 1.0), _u8(theta, 0.0, np.pi)[:, None]], 1)


def _pad(data: bytes) -> bytes:
    return data + b"\0" * (-len(data) % 8)


def _deflate(data) -> bytes:
    press = zlib.compressobj(6, zlib.DEFLATED, -15)
    return press.compress(data) + press.flush()


def _sh_max(sh: np.ndarray) -> float:
    if not sh.size:
        return 1.0
    some = sh[::max(1, len(sh) // 200_000)].astype(np.float32)
    return float(max(1.0, np.abs(np.percentile(some, [0.5, 99.5])).max()))


def _chunk(s: dict, count, first, base: int, n: int, degree: int, encoding: dict) -> bytes:
    cut = slice(base, base + n)
    rgb = _u8(s["rgb"][cut], encoding["rgbMin"], encoding["rgbMax"]).T
    rgb = np.diff(rgb, axis=1, prepend=np.zeros((3, 1), np.uint8))
    opacity = s["opacity"][cut]
    opacity = np.where(opacity > 1, np.clip(0.25 * (_lod_opacity(opacity) - 1) + 1, 1, 2), opacity)
    ln = np.log(np.maximum(s["scales"][cut], 1e-30))
    scales = np.rint(np.clip((ln - LN_MIN) / (LN_MAX - LN_MIN) * 254, 0, 254)).astype(np.uint8) + 1
    center = np.ascontiguousarray(s["center"][cut].T.astype("<f4")).view(np.uint8).reshape(-1, 4).T
    parts = [("center", "f32_lebytes", center, None), ("alpha", "f16", opacity.astype("<f2"), None),
             ("rgb", "r8_delta", rgb, (encoding["rgbMin"], encoding["rgbMax"])),
             ("scales", "ln_0r8", scales.T, (LN_MIN, LN_MAX)), ("orientation", "oct88r8", _oct(s["quat"][cut]), None)]
    for d, a, b in ((1, 0, 9), (2, 9, 24)):
        if degree >= d:
            top = encoding[f"sh{d}Max"]
            sh = np.rint(np.clip(s["sh"][cut, a:b].astype(np.float32) / top * 127, -127, 127)).astype(np.int8)
            parts.append((f"sh{d}", "s8", sh.T, (-top, top)))
    parts += [("child_count", "u16", count[cut].astype("<u2"), None),
              ("child_start", "u32", first[cut].astype("<u4"), None)]
    properties, payload = [], b""
    for name, kind, values, limits in parts:
        data = _deflate(np.ascontiguousarray(values).tobytes())
        entry = {"offset": len(payload), "bytes": len(data), "property": name, "encoding": kind,
                 "compression": "gz"}
        if limits:
            entry["min"], entry["max"] = limits
        properties.append(entry)
        payload += _pad(data)
    meta = json.dumps({"version": 1, "base": base, "count": n, "payloadBytes": len(payload), "maxSh": degree,
                       "lodTree": True, "splatEncoding": encoding, "properties": properties},
                      separators=(",", ":")).encode()
    return b"RADC" + struct.pack("<I", len(meta)) + _pad(meta) + struct.pack("<Q", len(payload)) + payload


def write(path: Path, splats: dict, say=lambda fraction: None) -> int:
    """Write ``splats`` with their coarser versions; how many that were in all."""
    s, count, first, children, root = build_tree(splats, lambda f: say(0.6 * f))
    order, first = arrange(s["center"], count, first, children, root)
    if len(order) != len(count):
        raise RuntimeError("the splat tree is broken")
    s = {k: v[order] for k, v in s.items()}
    count, first = count[order], first[order]
    degree = {0: 0, 9: 1, 24: 2}[s["sh"].shape[1]]
    some = s["rgb"][::max(1, len(s["rgb"]) // 200_000)]
    low, high = np.percentile(some, [0.1, 99.9])
    encoding = {"rgbMin": round(min(0.0, float(low)), 4), "rgbMax": round(max(1.0, float(high)), 4),
                "lnScaleMin": LN_MIN, "lnScaleMax": LN_MAX, "sh1Max": _sh_max(s["sh"][:, :9]),
                "sh2Max": _sh_max(s["sh"][:, 9:]), "sh3Max": 1.0, "lodOpacity": True}
    total = len(count)
    bases = range(0, total, CHUNK)
    with ThreadPoolExecutor(WORKERS) as pool:
        chunks = []
        for chunk in pool.map(lambda b: _chunk(s, count, first, b, min(CHUNK, total - b), degree, encoding),
                              bases):
            chunks.append(chunk)
            say(0.6 + 0.4 * len(chunks) / len(bases))
    ranges, offset = [], 0
    for chunk in chunks:
        ranges.append({"offset": offset, "bytes": len(chunk)})
        offset += len(chunk)
    meta = json.dumps({"version": 1, "type": "gsplat", "count": total, "maxSh": degree, "lodTree": True,
                       "chunkSize": CHUNK, "allChunkBytes": offset, "chunks": ranges,
                       "splatEncoding": encoding}).encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with part.open("wb") as f:
        f.write(b"RAD0" + struct.pack("<I", len(meta)) + _pad(meta))
        for chunk in chunks:
            f.write(chunk)
    part.replace(path)
    return total


def main() -> int:
    from trainer.data.ply import load_ply
    started = time.perf_counter()
    cameras = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    region = None
    if len(sys.argv) > 4:
        from aertak.region import Region
        region = Region.from_json(json.loads(Path(sys.argv[4]).read_text(encoding="utf-8")))
    splats = splats_of(load_ply(sys.argv[1]), cameras, region)
    last = [0.0]

    def say(fraction: float) -> None:
        if fraction - last[0] >= 0.02:
            last[0] = fraction
            print(f"progress {0.1 + 0.9 * fraction:.2f}", flush=True)

    say(0.02)
    total = write(Path(sys.argv[2]), splats, say)
    print(f"{len(splats['center']):,} splats, {total:,} with the coarser ones, "
          f"{Path(sys.argv[2]).stat().st_size / 1e6:.0f} MB, {time.perf_counter() - started:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
