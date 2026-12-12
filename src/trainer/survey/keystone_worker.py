# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Keystone's GPU refinement over a survey's COLMAP matches. Runs in Keystone's own Python
environment (see :mod:`trainer.survey.keystone`), so it imports nothing from the trainer.

    python -P keystone_worker.py <job.json>

A survey that fits the free GPU memory is adjusted in one go, on a share of its feature tracks.
A larger one (past ``chunk_photos`` photos) is first adjusted whole on as few tracks as fit,
which fixes its shape and lenses, then in overlapping spatial chunks on many more tracks; every
chunk is laid back onto the whole by the photos they share, so nothing drifts between chunks."""
from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import keystone_sfm.gpu.bundle as bundle
import keystone_sfm.gpu.refinement as rounds
import keystone_sfm.gpu.tracks as tracks
import keystone_sfm.gpu.triangulation as triangulation
from keystone_sfm.gpu.state import SceneState

GB = 2 ** 30
OBS_PER_PHOTO = 1100
MIN_OBS_PER_PHOTO = 150
WEAK_PHOTO = 300
MIN_MATCHES = 15
MIN_PHOTOS = 8
FULL_LENS_PHOTOS = 20
RATIONAL_TERMS = 9
MAX_CENTRE_SHIFT = 0.1
BYTES_PER_OBS = 9000
BASE_BYTES = 3 * GB
OVERLAP = 0.3


def say(message: str) -> None:
    print(message, flush=True)


def options(**kw) -> SimpleNamespace:
    base = dict(num_rounds=2, num_inner_iterations=3, min_observation_change=1e-3,
                ba_max_iterations=50, ba_function_tolerance=1e-4, max_angle_error=2.0,
                min_triangulation_angle=1.5, max_reprojection_error=4.0)
    return SimpleNamespace(**{**base, **kw})


ROUGH = options(num_inner_iterations=2, ba_max_iterations=30, ba_function_tolerance=1e-3,
                max_angle_error=6.0, max_reprojection_error=60.0)
FINE = options()


class Memory:
    """What the GPU has free, kept under a hard limit: Windows otherwise spills into system
    memory, which is many times slower."""

    def __init__(self, limit_gb: float) -> None:
        free, total = torch.cuda.mem_get_info()
        if limit_gb > 0:
            free = min(free, limit_gb * GB)
        self.free = free
        self.usable = 0.9 * free
        torch.cuda.set_per_process_memory_fraction(min(1.0, self.usable / total))
        scale = min(1.0, max(0.05, (free / GB - 2.0) / 16.0))
        tracks.EDGE_BUDGET = int(2 ** 25 * scale)
        tracks.MERGE_BUDGET = int(2 ** 23 * scale)
        triangulation.ELEMENT_BUDGET = int(2 ** 24 * scale)
        triangulation.EIGH_BATCH = 2 ** 11
        bundle.PAIR_BUDGET = int(2 ** 27 * scale)
        bundle.DIRECT_MEMORY_FRACTION = 0.25 * self.usable / 32 / total

    def observations(self) -> int:
        """How many feature observations one adjustment can hold."""
        return int(max(5e4, (self.usable - min(BASE_BYTES, 0.4 * self.usable)) / BYTES_PER_OBS))

    def photos(self) -> int:
        """How many photos one adjustment can hold at full accuracy."""
        return max(50, self.observations() // OBS_PER_PHOTO)


class Survey:
    """Photos with their matched keypoints, grouped into tracks."""

    def __init__(self, job: dict) -> None:
        start = np.load(job["start"])
        self.names = [str(n) for n in start["names"]]
        self.rot, self.pos = start["rotations"].astype(float), start["centres"].astype(float)
        self.xy = start["looks"].astype(float)
        n = len(self.names)
        db = sqlite3.connect(f"file:{Path(job['database']).as_posix()}?mode=ro", uri=True)
        rows = {name: (i, c) for i, name, c in db.execute("select image_id, name, camera_id from images")}
        at = {rows[name][0]: k for k, name in enumerate(self.names)}
        cams = {c: (w, h, np.frombuffer(p)) for c, w, h, p in
                db.execute("select camera_id, width, height, params from cameras")}
        cam_of = [rows[name][1] for name in self.names]
        ids = sorted(set(cam_of))
        self.cameras = np.array([ids.index(c) for c in cam_of])
        self.sizes = np.array([(cams[c][1], cams[c][0]) for c in cam_of])
        self.params = np.stack([cams[c][2] for c in ids])
        self.kp = [np.zeros((0, 2))] * n
        for i, r, c, blob in db.execute("select image_id, rows, cols, data from keypoints"):
            if i in at and r:
                self.kp[at[i]] = np.frombuffer(blob, np.float32).reshape(r, c)[:, :2].astype(np.float64)
        self.pairs = []
        for pid, r, blob in db.execute(
                "select pair_id, rows, data from two_view_geometries where rows >= ?", (MIN_MATCHES,)):
            a, b = divmod(pid, 2147483647)
            if a in at and b in at:
                m = np.frombuffer(blob, np.uint32).reshape(r, 2).astype(np.int64)
                i, j = at[a], at[b]
                self.pairs.append((i, j, m) if i < j else (j, i, m[:, ::-1]))
        db.close()
        if not self.pairs:
            raise SystemExit("the photos share too few matches")
        self.pairs.sort(key=lambda p: p[:2])
        used = [np.zeros(len(k), dtype=bool) for k in self.kp]
        for i, j, m in self.pairs:
            used[i][m[:, 0]] = used[j][m[:, 1]] = True
        new = [np.cumsum(u) - 1 for u in used]
        self.pairs = [(i, j, np.stack([new[i][m[:, 0]], new[j][m[:, 1]]], 1)) for i, j, m in self.pairs]
        self.kp = [k[u] for k, u in zip(self.kp, used)]
        self._tracks()

    def _tracks(self) -> None:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        self.offset = np.cumsum([0] + [len(k) for k in self.kp])
        n, total = len(self.names), int(self.offset[-1])
        e = np.concatenate([np.stack([m[:, 0] + self.offset[i], m[:, 1] + self.offset[j]], 1)
                            for i, j, m in self.pairs])
        _, self.track = connected_components(
            coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(total, total)), directed=False)
        self.length = np.bincount(self.track)
        self.dice = np.random.default_rng(0).random(len(self.length))
        ij = np.array([(i, j) for i, j, _ in self.pairs])
        links = coo_matrix((np.array([len(m) for *_, m in self.pairs], dtype=float),
                            (ij[:, 0], ij[:, 1])), shape=(n, n)).tocsr()
        self.links = (links + links.T).tocsr()
        count, label = connected_components(self.links, directed=False)
        groups = [np.flatnonzero(label == c) for c in range(count)]
        self.groups = sorted((g for g in groups if len(g) >= MIN_PHOTOS), key=len, reverse=True)

    def tracks_of(self, photo: int) -> np.ndarray:
        return self.track[self.offset[photo]:self.offset[photo + 1]]

    def observations(self, photos: np.ndarray) -> int:
        """Keypoints of ``photos`` on tracks seen by three photos or more."""
        return sum(int((self.length[self.tracks_of(i)] >= 3).sum()) for i in photos)

    def choose(self, photos: np.ndarray, share: float) -> np.ndarray:
        """A ``share`` of the tracks at random, topped up for photos left with few."""
        chosen = (self.dice < share) & (self.length >= 3)
        floor = int(min(WEAK_PHOTO, 0.3 * share * self.observations(photos) / len(photos)))
        for i in photos:
            t = np.unique(self.tracks_of(i))
            if chosen[t].sum() < floor:
                chosen[t[np.argsort(self.dice[t] + (self.length[t] < 3))[:floor]]] = True
        return chosen

    def scene(self, photos: np.ndarray, chosen: np.ndarray, rot, pos, params, cameras) -> dict:
        """Keystone's scene of ``photos`` on the ``chosen`` tracks."""
        where = np.full(len(self.names), -1)
        where[photos] = np.arange(len(photos))
        keep = [chosen[self.tracks_of(i)] for i in photos]
        new = [np.cumsum(k) - 1 for k in keep]
        verified = []
        for i, j, m in self.pairs:
            a, b = int(where[i]), int(where[j])
            if a < 0 or b < 0:
                continue
            m = m[keep[a][m[:, 0]]]
            if len(m):
                m = np.stack([new[a][m[:, 0]], new[b][m[:, 1]]], 1)
                verified.append((a, b, m) if a < b else (b, a, m[:, ::-1]))
        poses = np.tile(np.eye(4), (len(photos), 1, 1))
        poses[:, :3, :3] = np.transpose(rot, (0, 2, 1))
        poses[:, :3, 3] = pos
        self.kept = np.concatenate([np.flatnonzero(k) + self.offset[i] for i, k in zip(photos, keep)])
        return dict(names=tuple(self.names[i] for i in photos), sizes=self.sizes[photos],
                    groups=cameras, params=params, poses=poses,
                    keypoints=[self.kp[i][k] for i, k in zip(photos, keep)], verified=verified)


def build(scene: dict, opts) -> SceneState:
    model = {8: "OPENCV", 12: "FULL_OPENCV"}[scene["params"].shape[1]]
    state = SceneState(scene, model, torch.device("cuda"))
    state.max_angle_error = math.radians(opts.max_angle_error)
    state.min_triangulation_angle = math.radians(opts.min_triangulation_angle)
    state.max_reprojection_error = opts.max_reprojection_error
    free = state.model.free_indices
    state.model.free_indices = lambda *which: [i for i in free(*which) if i < RATIONAL_TERMS]
    return state


def seeded() -> torch.Generator:
    return torch.Generator(device="cuda").manual_seed(0)


def error_of(state: SceneState) -> float:
    kps, pts, _ = state.observations()
    return float(torch.sqrt(state.squared_errors(kps, state.xyz[pts])).mean()) if len(kps) else math.inf


def _adjust(sv: Survey, photos, rot, pos, params, stages, share: float, lens: bool):
    used, cams = np.unique(sv.cameras[photos], return_inverse=True)
    cams = cams.reshape(-1)
    chosen = sv.choose(photos, share)
    r, p, k = rot[photos], pos[photos], params[used]
    for opts, centre in stages:
        if centre and lens and k.shape[1] == 8:
            k = np.hstack([k, np.zeros((len(k), 4))])
        state = build(sv.scene(photos, chosen, r, p, k, cams), opts)
        torch.cuda.empty_cache()
        if not rounds.refine(state, lens, lens and centre, lens, seeded(), opts):
            raise RuntimeError("no points left after the adjustment")
        r, p = state.rotation.cpu().numpy(), state.centers().cpu().numpy()
        k = state.params.cpu().numpy()
        if not all(np.isfinite(v).all() for v in (r, p, k)) or bool(state.bogus_images().any()):
            raise RuntimeError("the adjustment diverged")
        size = sv.sizes[photos][np.unique(cams, return_index=True)[1]][:, ::-1]
        if (np.abs(k[:, 2:4] / size - 0.5) > MAX_CENTRE_SHIFT).any():
            raise RuntimeError("the lens came out unrealistic")
    seen = torch.bincount(state.image_of[state.point_of >= 0], minlength=len(photos)).cpu().numpy()
    return r, p, k, used, seen, error_of(state)


def adjust(sv: Survey, photos, rot, pos, params, stages, share: float, lens: bool = True):
    """Run the refinement ``stages`` (options, refine the lens centre) over ``photos``; out of
    memory, again with half the tracks."""
    for _ in range(4):
        try:
            return _adjust(sv, np.asarray(photos), rot, pos, params, stages, share, lens)
        except torch.cuda.OutOfMemoryError:
            share *= 0.5
        torch.cuda.empty_cache()
        say(f"not enough GPU memory, trying with {share * 100:.0f}% of the feature tracks")
    raise RuntimeError("not enough free GPU memory")


def similarity(src: np.ndarray, dst: np.ndarray):
    """(scale, rotation, shift, median error) taking ``src`` to ``dst``, ignoring the photos
    that fit badly."""
    w = np.ones(len(src), dtype=bool)
    for _ in range(4):
        a, b = src[w] - src[w].mean(0), dst[w] - dst[w].mean(0)
        u, d, vt = np.linalg.svd(b.T @ a)
        sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
        rot = u @ sign @ vt
        s = float(np.trace(np.diag(d) @ sign) / max((a * a).sum(), 1e-12))
        t = dst[w].mean(0) - s * rot @ src[w].mean(0)
        e = np.linalg.norm(s * src @ rot.T + t - dst, axis=1)
        w = e <= 3.0 * np.median(e) + 1e-9
    return s, rot, t, float(np.median(e))


def split(sv: Survey, photos: np.ndarray, capacity: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(own photos, own + neighbours) of every chunk of at most ``capacity`` photos."""
    cap = max(20, int(capacity * (1.0 - OVERLAP)))
    parts, todo = [], [photos]
    while todo:
        idx = todo.pop()
        if len(idx) <= cap:
            parts.append(idx)
            continue
        axis = int(np.argmax(np.ptp(sv.xy[idx], axis=0)))
        order = idx[np.argsort(sv.xy[idx, axis], kind="stable")]
        todo += [order[:len(order) // 2], order[len(order) // 2:]]
    member = np.zeros(len(sv.names), dtype=bool)
    member[photos] = True
    out = []
    for own in parts:
        near = np.asarray(sv.links[own].sum(axis=0)).reshape(-1)
        near[own] = 0.0
        near[~member] = 0.0
        best = np.argsort(-near, kind="stable")[:max(0, capacity - len(own))]
        out.append((own, np.sort(np.concatenate([own, best[near[best] > 0]]))))
    return out


def dense_points(sv: Survey, photos, rot, pos, params, cams, mem: Memory):
    """Every feature track triangulated at the final cameras, in batches that fit the GPU:
    (points, one keypoint of each, mean error, observations)."""
    parts = max(1, math.ceil(sv.observations(photos) / min(1_200_000, mem.observations())))
    slot = np.minimum((sv.dice * parts).astype(int), parts - 1)
    xyz, at, errors, weights = [], [], [], []
    for k in range(parts):
        state = build(sv.scene(photos, (slot == k) & (sv.length >= 3), rot, pos, params, cams), FINE)
        tracks.triangulate_images(state, torch.ones(len(photos), dtype=torch.bool, device="cuda"), seeded())
        tracks.complete_tracks(state)
        tracks.merge_tracks(state)
        tracks.filter_points(state)
        state.kill_points(state.track_lengths() < 3)
        state.compact()
        kps, _, ptr = state.observations()
        if len(kps):
            errors.append(error_of(state))
            weights.append(len(kps))
            xyz.append(state.xyz.cpu().numpy())
            at.append(sv.kept[kps[ptr[:-1]].cpu().numpy()])
        del state, kps, ptr
        torch.cuda.empty_cache()
    if not xyz:
        raise RuntimeError("no points left after the adjustment")
    return np.concatenate(xyz), np.concatenate(at), float(np.average(errors, weights=weights)), sum(weights)


def colours(sv: Survey, keypoints: np.ndarray, root: Path) -> np.ndarray:
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    photo = np.searchsorted(sv.offset, keypoints, side="right") - 1
    xy = np.concatenate(sv.kp)[keypoints]
    out = np.full((len(keypoints), 3), 128, dtype=np.uint8)

    def one(i: int) -> None:
        img = cv2.imdecode(np.fromfile(root / sv.names[i], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        at = np.flatnonzero(photo == i)
        h, w = img.shape[:2]
        x = np.clip((xy[at, 0] * w / sv.sizes[i][1]).astype(int), 0, w - 1)
        y = np.clip((xy[at, 1] * h / sv.sizes[i][0]).astype(int), 0, h - 1)
        out[at] = img[y, x, ::-1]

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, np.unique(photo)))
    return out


def run_group(sv: Survey, photos: np.ndarray, mem: Memory, job: dict) -> dict:
    rot, pos = sv.rot.copy(), sv.pos.copy()
    counts = np.bincount(sv.cameras[photos])
    centre = int(counts[counts > 0].min()) >= FULL_LENS_PHOTOS
    have, room, capacity = max(1, sv.observations(photos)), mem.observations(), mem.photos()
    per_photo = min(OBS_PER_PHOTO, max(MIN_OBS_PER_PHOTO, room // len(photos)))
    share = min(1.0, per_photo * len(photos) / have)
    say(f"adjusting {len(photos):,} photos together on {share * 100:.0f}% of the feature tracks "
        f"({mem.free / GB:.1f} GB of GPU memory free)")
    t = time.time()
    try:
        r, p, k, used, seen, err = adjust(sv, photos, rot, pos, sv.params, [(ROUGH, False), (FINE, centre)], share)
    except RuntimeError as error:
        if not centre:
            raise
        say(f"adjusting again with a simpler lens model ({error})")
        r, p, k, used, seen, err = adjust(sv, photos, rot, pos, sv.params, [(ROUGH, False), (FINE, False)], share)
    say(f"adjusted in {time.time() - t:.0f} s: {int(seen.sum()):,} observations, {err:.2f} px, "
        f"{torch.cuda.max_memory_allocated() / GB:.1f} GB of GPU memory used")
    rot[photos], pos[photos] = r, p
    full = np.zeros((len(sv.params), k.shape[1]))
    full[used] = k
    if len(photos) > job["chunk_photos"] and len(photos) > capacity:
        base_rot, base_pos = rot.copy(), pos.copy()
        chunks = split(sv, photos, capacity)
        share = min(1.0, OBS_PER_PHOTO * len(photos) / have)
        for n, (own, near) in enumerate(chunks):
            t = time.time()
            cr, cp, _, _, cseen, cerr = adjust(sv, near, base_rot, base_pos, full,
                                               [(FINE, False)], share, lens=False)
            s, sr, st, off = similarity(cp, base_pos[near])
            mine = np.isin(near, own) & (cseen >= 10)
            pos[near[mine]] = s * cp[mine] @ sr.T + st
            rot[near[mine]] = np.einsum("nij,kj->nik", cr[mine], sr)
            say(f"chunk {n + 1} of {len(chunks)}: {len(own):,} photos + {len(near) - len(own):,} "
                f"neighbours, {cerr:.2f} px, moved {off:.3f} m, {time.time() - t:.0f} s")
    ok = seen >= 10
    if not ok.all():
        say(f"{int((~ok).sum())} photos have too few matches to place: "
            + ", ".join(sv.names[i] for i in photos[~ok][:5]))
    photos = photos[ok]
    which, cams = np.unique(sv.cameras[photos], return_inverse=True)
    cams = cams.reshape(-1)
    t = time.time()
    xyz, at, err, obs = dense_points(sv, photos, rot[photos], pos[photos], full[which], cams, mem)
    rgb = colours(sv, at, Path(job["images"]))
    say(f"{len(xyz):,} points from {obs:,} observations, {err:.2f} px, {time.time() - t:.0f} s")
    sizes = np.array([sv.sizes[np.flatnonzero(sv.cameras == c)[0]][::-1] for c in which])
    return dict(names=np.array([sv.names[i] for i in photos]), rotations=rot[photos], centres=pos[photos],
                camera=cams, params=full[which], sizes=sizes, points=xyz, colours=rgb, error=err)


def main(path: str) -> None:
    job = json.loads(Path(path).read_text(encoding="utf-8"))

    def follow_parent() -> None:
        os.read(0, 1)
        os._exit(1)

    threading.Thread(target=follow_parent, daemon=True).start()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA graphics card")
    mem = Memory(float(job.get("memory_gb", 0.0)))
    sv = Survey(job)
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    for n, photos in enumerate(sv.groups):
        np.savez(out / f"model_{n}.npz", **run_group(sv, photos, mem, job))


if __name__ == "__main__":
    main(sys.argv[1])
    sys.stdout.flush()
    os._exit(0)
