# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Which photos to use and which pairs of them to match.

Every photo gets a look point: where its optical axis meets the ground, from the GPS position
and, when the photo records it, the gimbal pitch and yaw (straight down otherwise). Photos are
matched with their nearest neighbours by look point, so pairs follow what the photos show and
not the order they were taken in: two zigzag lines flown minutes apart pair up as well as two
consecutive shots. Consecutive frames of a video are also paired. Video clips are thinned to
every ``video_stride``-th frame."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from trainer.survey.frame import look_point
from trainer.survey.photos import Photo


class PhotoSet:
    def __init__(self, video_stride: int = 2) -> None:
        self.video_stride = int(video_stride)
        self.photos: dict[str, Photo] = {}
        self.look: dict[str, np.ndarray] = {}
        self.kept: list[str] = []
        self.skipped = 0
        self._stream_seen: dict[str, int] = {}

    def add(self, photos: list[Photo]) -> list[Photo]:
        """Add photos (with ``xyz`` set); the ones kept, in capture order."""
        kept = []
        for p in sorted(photos, key=lambda q: (q.stream, q.order, q.name)):
            if p.name in self.photos:
                continue
            frames = "_frame_" in p.path.stem.lower()
            seen = self._stream_seen.get(p.stream, 0)
            self._stream_seen[p.stream] = seen + 1
            if frames and self.video_stride > 1 and seen % self.video_stride:
                self.skipped += 1
                continue
            self.photos[p.name] = p
            self.look[p.name] = look_point(p.xyz, p.rel_alt, p.pitch, p.yaw)
            self.kept.append(p.name)
            kept.append(p)
        return kept

    def _xy(self, names=None) -> np.ndarray:
        names = self.kept if names is None else names
        return np.array([self.look[n] for n in names]) if names else np.zeros((0, 2))

    def spacing(self) -> float:
        """Median distance between neighbouring look points."""
        xy = self._xy()
        if len(xy) < 3:
            return 1.0
        d, _ = cKDTree(xy).query(xy, k=2)
        return float(max(0.05, np.median(d[:, 1])))

    def reach(self) -> float:
        """How far apart two look points may be and still share ground: about the footprint
        of a photo (its height above ground) when the height is known."""
        heights = [p.rel_alt for p in self.photos.values() if p.rel_alt and p.rel_alt > 0]
        s = self.spacing()
        if heights:
            return max(3.0 * s, 1.2 * float(np.median(heights)))
        return 8.0 * s

    def pairs(self, k: int = 30, sequential: int = 3) -> list[tuple[str, str]]:
        names = self.kept
        if len(names) < 2:
            return []
        xy = self._xy(names)
        tree = cKDTree(xy)
        radius = self.reach()
        out: set[tuple[str, str]] = set()
        d, idx = tree.query(xy, k=min(k + 1, len(names)))
        for a, (dists, js) in enumerate(zip(np.atleast_2d(d), np.atleast_2d(idx))):
            for dist, b in zip(dists, js):
                if b != a and dist <= radius:
                    n, m = names[a], names[b]
                    out.add((n, m) if n < m else (m, n))
        by_stream: dict[str, list[str]] = {}
        for n in names:
            by_stream.setdefault(self.photos[n].stream, []).append(n)
        for seq in by_stream.values():
            seq.sort(key=lambda n: (self.photos[n].order, n))
            for i, n in enumerate(seq):
                for m in seq[i + 1:i + sequential + 1]:
                    out.add((n, m) if n < m else (m, n))
        return sorted(out)
