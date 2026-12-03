# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""UI texture caches never release a texture the frame being built still draws.

The photo inspector listed more photos than the thumbnail cache held: loading one evicted
another already drawn in the same frame, and rendering failed with "Unknown imgui texture ID",
stopping the viewer."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from trainer.frontend.viewer.ui import photos, textures


class _Device:
    def create_texture(self, **kwargs):
        return SimpleNamespace(label=kwargs.get("label"))


def _ready(cache, path, px=64):
    cache._pixels[(str(path), px)] = np.zeros((4, 4, 4), np.uint8)


def test_thumbnails_drawn_this_frame_survive_until_rendered(monkeypatch):
    released = []
    monkeypatch.setattr(textures, "_release_now", released.append)
    textures.end_frame(); textures.end_frame()          # a clean slate
    released.clear()
    cache = photos.PhotoCache()
    dev = _Device()
    many = photos.MAX_TEXTURES + 8
    drawn = []
    for i in range(many):                               # one frame shows them all
        _ready(cache, f"p{i}.jpg")
        drawn.append(cache.texture(dev, f"p{i}.jpg", 64)[0])
    assert len(cache._textures) == many                 # over the cap, nothing evicted
    textures.end_frame()                                # rendered
    _ready(cache, "new.jpg")
    cache.texture(dev, "new.jpg", 64)                   # next frame: now evicts the oldest
    assert len(cache._textures) == photos.MAX_TEXTURES
    assert released == []                               # ... but only queues them
    textures.end_frame()
    assert released == []                               # its GPU commands may still run
    textures.end_frame()
    assert len(released) == many + 1 - photos.MAX_TEXTURES
    assert all(t in drawn for t in released)


def test_a_texture_used_again_this_frame_is_not_evicted(monkeypatch):
    monkeypatch.setattr(textures, "_release_now", lambda _t: None)
    cache = photos.PhotoCache()
    dev = _Device()
    for i in range(photos.MAX_TEXTURES):
        _ready(cache, f"p{i}.jpg")
        cache.texture(dev, f"p{i}.jpg", 64)
    textures.end_frame()
    cache.texture(dev, "p0.jpg", 64)                    # the oldest, drawn again now
    _ready(cache, "new.jpg")
    cache.texture(dev, "new.jpg", 64)
    assert ("p0.jpg", 64) in cache._textures
    assert ("p1.jpg", 64) not in cache._textures
