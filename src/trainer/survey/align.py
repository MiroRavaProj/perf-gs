# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Placing a chunk's reconstruction in the site frame.

Three kinds of evidence, fitted together as one weighted similarity (scale, rotation, shift):

* the GPS position of every photo (noisy, but many),
* the positions neighbouring chunks already gave the photos this chunk shares with them
  (precise relative to the neighbour, so they get a high weight: this is what removes seams),
* gravity: a gimbal keeps each camera's x axis level, so the reconstruction's up direction is
  the one perpendicular to all of them. It fixes the roll about a straight flight line, which
  positions along one line cannot.

GPS outliers are dropped after a first fit (residual above 3x the median)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ANCHOR_WEIGHT = 10.0


@dataclass
class Fit:
    scale: float
    rotation: np.ndarray
    shift: np.ndarray
    gps_rms: float
    anchor_rms: float | None
    used: int
    anchors: int
    degenerate: bool
    inliers: np.ndarray | None = None
    tolerance: float = 0.0

    @property
    def trusted(self) -> bool:
        """Most photos agree with their GPS under one similarity, within the tolerance."""
        n = len(self.inliers) if self.inliers is not None else self.used
        return self.used >= max(6, 0.5 * n) and self.gps_rms <= self.tolerance

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(x) @ self.rotation.T + self.shift

    def summary(self) -> str:
        a = f", neighbours {self.anchor_rms:.2f} m ({self.anchors} shared photos)" \
            if self.anchor_rms is not None else ""
        return (f"scale {self.scale:.4g}, GPS residual {self.gps_rms:.2f} m over {self.used} photos"
                + (f" (fitted on the {self.used} closest of {len(self.inliers)})"
                   if self.inliers is not None and self.used < len(self.inliers) else "")
                + a + (", gravity fixed the roll (straight flight line)" if self.degenerate else ""))


def umeyama(src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Weighted similarity minimising sum w |s R src + t - dst|^2."""
    w = np.asarray(w, dtype=np.float64) / np.sum(w)
    ms, md = w @ src, w @ dst
    a, b = src - ms, dst - md
    cov = (b * w[:, None]).T @ a
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        sign[2, 2] = -1.0
    r = u @ sign @ vt
    var = float(w @ np.sum(a * a, axis=1))
    s = float(np.trace(np.diag(d) @ sign) / max(var, 1e-12))
    return s, r, md - s * r @ ms


def reconstruction_up(rotations: np.ndarray) -> np.ndarray:
    """Up in the reconstruction's frame: perpendicular to every camera's (level) x axis, on the
    side opposite to where the cameras look."""
    x_axes = rotations[:, 0, :]
    z_axes = rotations[:, 2, :]
    _, _, vt = np.linalg.svd(x_axes, full_matrices=True)
    up = vt[-1]
    if up @ z_axes.mean(axis=0) > 0:
        up = -up
    return up / np.linalg.norm(up)


VERTICAL = np.array([1.0, 1.0, 1.0 / 3.0])


def gps_error(placed: np.ndarray, gps: np.ndarray) -> np.ndarray:
    """Distance to the GPS fix with the vertical counted a third (GPS heights drift more)."""
    return np.linalg.norm((placed - gps) * VERTICAL, axis=1)


def consensus(centres: np.ndarray, gps: np.ndarray, tol: float, tries: int = 400,
              seed: int = 0) -> np.ndarray:
    """The largest set of cameras one similarity puts within ``tol`` of their GPS (RANSAC):
    what is left out was glued on wrongly by the mapper or has a wrong GPS fix."""
    n = len(centres)
    if n < 4:
        return np.ones(n, dtype=bool)
    rng = np.random.default_rng(seed)
    best = np.ones(n, dtype=bool)
    best_count = -1
    ones = np.ones(3)
    for _ in range(tries):
        idx = rng.choice(n, 3, replace=False)
        g = gps[idx]
        if np.linalg.norm(np.cross(g[1] - g[0], g[2] - g[0])) < 1e-6 * max(1.0, np.ptp(g) ** 2):
            continue
        try:
            sc, r, t = umeyama(centres[idx], g, ones)
        except np.linalg.LinAlgError:
            continue
        inl = gps_error(sc * centres @ r.T + t, gps) <= tol
        count = int(inl.sum())
        if count > best_count:
            best, best_count = inl, count
    if best_count >= 3:
        sc, r, t = umeyama(centres[best], gps[best], np.ones(int(best.sum())))
        best = gps_error(sc * centres @ r.T + t, gps) <= tol
    return best


def fit(centres: np.ndarray, rotations: np.ndarray, gps: np.ndarray,
        anchors: dict[int, np.ndarray] | None = None) -> Fit:
    """The similarity taking reconstruction ``centres`` (n, 3) to the site frame.

    ``gps`` (n, 3) is each photo's GPS position in the site frame; ``anchors`` maps an index
    to the position a neighbouring chunk already gave that photo."""
    anchors = anchors or {}
    n = len(centres)
    extent = float(np.sqrt(np.mean(np.sum((gps - gps.mean(0)) ** 2, axis=1))))
    tol = max(4.0, 0.03 * extent)
    keep = consensus(centres, gps, 2.0 * tol)
    if keep.sum() < 3:
        keep = np.ones(n, dtype=bool)
    anchors = {i: a for i, a in anchors.items() if keep[i]}
    up = reconstruction_up(rotations)
    spread = np.linalg.svd(gps - gps.mean(axis=0), compute_uv=False)
    degenerate = spread[1] < 0.15 * spread[0]
    result = None
    for _ in range(2):
        src, dst, w = [centres[keep]], [gps[keep]], [np.ones(int(keep.sum()))]
        if anchors:
            idx = np.array(sorted(anchors))
            src.append(centres[idx])
            dst.append(np.array([anchors[i] for i in idx]))
            w.append(np.full(len(idx), max(ANCHOR_WEIGHT, 4.0 * keep.sum() / len(idx))))
        s0 = np.sqrt(np.sum((gps[keep] - gps[keep].mean(0)) ** 2)
                     / max(1e-12, np.sum((centres[keep] - centres[keep].mean(0)) ** 2)))
        length = float(np.sqrt(np.mean(np.sum((centres - centres.mean(0)) ** 2, axis=1)))) or 1.0
        lift = 0.5 * length
        src.append(centres[keep] + lift * up)
        dst.append(gps[keep] + np.array([0.0, 0.0, lift * s0]))
        w.append(np.full(int(keep.sum()), 1.0 if degenerate else 0.25))
        s, r, t = umeyama(np.vstack(src), np.vstack(dst), np.concatenate(w))
        placed = s * centres @ r.T + t
        resid = gps_error(placed, gps)
        result = (s, r, t, placed, resid)
        med = float(np.median(resid[keep]))
        new_keep = keep & (resid <= max(3.0 * med, 1.0))
        if new_keep.sum() < 3 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    s, r, t, placed, resid = result
    anchor_rms = None
    if anchors:
        idx = np.array(sorted(anchors))
        anchor_rms = float(np.sqrt(np.mean(np.sum(
            (placed[idx] - np.array([anchors[i] for i in idx])) ** 2, axis=1))))
    return Fit(scale=s, rotation=r, shift=t, gps_rms=float(np.sqrt(np.mean(resid[keep] ** 2))),
               anchor_rms=anchor_rms, used=int(keep.sum()), anchors=len(anchors),
               degenerate=bool(degenerate), inliers=np.ones(n, dtype=bool), tolerance=tol)
