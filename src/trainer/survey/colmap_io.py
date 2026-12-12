# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Read a COLMAP binary model, move it by a similarity, write it back (poses and points only).

The written images carry no 2D observations and the points no tracks: the trainer reads poses,
intrinsics and point positions/colours, nothing else."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trainer.data.colmap import _parse_images_bin, _quat_wxyz_to_rotmat


@dataclass
class Model:
    names: list[str]
    image_ids: list[int]
    camera_ids: list[int]
    rotations: np.ndarray          # (n, 3, 3) world -> camera
    centres: np.ndarray            # (n, 3) camera centres in the world
    points: np.ndarray             # (m, 3)
    colours: np.ndarray            # (m, 3) uint8
    cameras_bin: bytes

    def centre(self, name: str) -> np.ndarray:
        return self.centres[self.names.index(name)]


def _rotmat_to_quat(r: np.ndarray) -> np.ndarray:
    m = r
    t = np.trace(m)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def read_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    (n,) = struct.unpack_from("<Q", data, 0)
    record = np.dtype([("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("error", "<f8"), ("track", "<u8")])
    if len(data) == 8 + n * record.itemsize:   # no tracks: all the same length
        found = np.frombuffer(data, record, n, 8)
        return found["xyz"].copy(), found["rgb"].copy()
    off, pts, cols = 8, np.empty((n, 3)), np.empty((n, 3), dtype=np.uint8)
    head = struct.Struct("<Q3d3BdQ")
    for i in range(n):
        _, x, y, z, r, g, b, _, track = head.unpack_from(data, off)
        off += head.size + track * 8
        pts[i] = (x, y, z)
        cols[i] = (r, g, b)
    return pts, cols


def read_model(sparse: Path) -> Model:
    sparse = Path(sparse)
    recs = sorted(_parse_images_bin(sparse / "images.bin"), key=lambda r: r["name"])
    rots, centres = [], []
    for r in recs:
        rot = _quat_wxyz_to_rotmat(np.array([r["qw"], r["qx"], r["qy"], r["qz"]]))
        rots.append(rot)
        centres.append(-rot.T @ np.array([r["tx"], r["ty"], r["tz"]]))
    pts, cols = read_points(sparse / "points3D.bin")
    return Model(names=[r["name"] for r in recs], image_ids=[r["image_id"] for r in recs],
                 camera_ids=[r["camera_id"] for r in recs],
                 rotations=np.array(rots).reshape(-1, 3, 3), centres=np.array(centres).reshape(-1, 3),
                 points=pts, colours=cols, cameras_bin=(sparse / "cameras.bin").read_bytes())


def subset(model: Model, keep: np.ndarray) -> Model:
    """``model`` with only the cameras where ``keep`` is set (all points kept)."""
    idx = np.flatnonzero(keep)
    return Model(names=[model.names[i] for i in idx], image_ids=[model.image_ids[i] for i in idx],
                 camera_ids=[model.camera_ids[i] for i in idx], rotations=model.rotations[idx],
                 centres=model.centres[idx], points=model.points, colours=model.colours,
                 cameras_bin=model.cameras_bin)


def transformed(model: Model, s: float, r: np.ndarray, t: np.ndarray) -> Model:
    """``model`` with every position x mapped to s R x + t."""
    return Model(names=model.names, image_ids=model.image_ids, camera_ids=model.camera_ids,
                 rotations=np.einsum("nij,kj->nik", model.rotations, r),
                 centres=(s * model.centres @ r.T) + t, points=(s * model.points @ r.T) + t,
                 colours=model.colours, cameras_bin=model.cameras_bin)


CAMERA_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def read_cameras(blob: bytes) -> list[tuple[int, int, int, int, tuple[float, ...]]]:
    """cameras.bin records: (id, model id, width, height, params)."""
    (n,), off, out = struct.unpack_from("<Q", blob, 0), 8, []
    for _ in range(n):
        cid, mid, w, h = struct.unpack_from("<iiQQ", blob, off)
        off += 24
        k = CAMERA_PARAMS[mid]
        params = struct.unpack_from(f"<{k}d", blob, off)
        off += 8 * k
        out.append((cid, mid, w, h, params))
    return out


def write_cameras(cams) -> bytes:
    return struct.pack("<Q", len(cams)) + b"".join(
        struct.pack("<iiQQ", cid, mid, w, h) + struct.pack(f"<{len(p)}d", *p)
        for cid, mid, w, h, p in cams)


def merge(models: list[Model]) -> Model:
    """One model from several (separate sites), cameras and images renumbered."""
    if len(models) == 1:
        return models[0]
    cams, names, iids, cids, rots, cents, pts, cols = [], [], [], [], [], [], [], []
    for m in models:
        remap = {}
        for cid, mid, w, h, p in read_cameras(m.cameras_bin):
            remap[cid] = len(cams) + 1
            cams.append((remap[cid], mid, w, h, p))
        names += m.names
        cids += [remap[c] for c in m.camera_ids]
        rots.append(m.rotations)
        cents.append(m.centres)
        pts.append(m.points)
        cols.append(m.colours)
    iids = list(range(1, len(names) + 1))
    return Model(names=names, image_ids=iids, camera_ids=cids, rotations=np.concatenate(rots),
                 centres=np.concatenate(cents), points=np.concatenate(pts),
                 colours=np.concatenate(cols), cameras_bin=write_cameras(cams))


def write_model(model: Model, sparse: Path) -> None:
    sparse = Path(sparse)
    sparse.mkdir(parents=True, exist_ok=True)
    (sparse / "cameras.bin").write_bytes(model.cameras_bin)
    out = [struct.pack("<Q", len(model.names))]
    for name, iid, cid, rot, c in zip(model.names, model.image_ids, model.camera_ids,
                                      model.rotations, model.centres):
        q = _rotmat_to_quat(rot)
        t = -rot @ c
        out.append(struct.pack("<i4d3di", iid, *q, *t, cid) + name.encode() + b"\x00"
                   + struct.pack("<Q", 0))
    (sparse / "images.bin").write_bytes(b"".join(out))
    rec = np.zeros(len(model.points), dtype=np.dtype([
        ("id", "<u8"), ("xyz", "<f8", 3), ("rgb", "u1", 3), ("err", "<f8"), ("track", "<u8")]))
    rec["id"] = np.arange(1, len(rec) + 1)
    rec["xyz"] = model.points
    rec["rgb"] = model.colours
    rec["err"] = 1.0
    (sparse / "points3D.bin").write_bytes(struct.pack("<Q", len(rec)) + rec.tobytes())
    for extra in ("rigs.bin", "frames.bin"):
        if (sparse / extra).exists():
            (sparse / extra).unlink()
