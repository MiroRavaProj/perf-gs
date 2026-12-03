# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Dataset photos as UI textures (photo inspector thumbnails and the photo-over-render overlay).

Decoding a 20-megapixel JPEG takes a moment, so photos load on a worker thread; the render
thread turns the pixels into a texture on the next frame (:meth:`PhotoCache.texture`).
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

MAX_TEXTURES = 32


class PhotoCache:
    def __init__(self, workers: int = 2) -> None:
        self._lock = threading.Lock()
        self._pixels: dict[tuple[str, int], np.ndarray | None] = {}
        self._pending: set[tuple[str, int]] = set()
        self._textures: OrderedDict[tuple[str, int], object] = OrderedDict()
        self._used: dict[tuple[str, int], int] = {}     # UI frame each was last drawn in
        self._sem = threading.Semaphore(workers)

    def texture(self, device, path: Path | None, max_px: int):
        """(texture, (w, h)) of the photo at ``path`` shrunk to ``max_px``, or None while it loads."""
        if path is None:
            return None
        from trainer.frontend.viewer.ui import textures as ui_textures
        key = (str(path), int(max_px))
        tex = self._textures.get(key)
        if tex is not None:
            self._textures.move_to_end(key)
            self._used[key] = ui_textures.frame()
            return tex
        with self._lock:
            pix = self._pixels.get(key, False)
            if pix is False:
                if key not in self._pending:
                    self._pending.add(key)
                    threading.Thread(target=self._load, args=(key,), daemon=True,
                                     name="photo-load").start()
                return None
        if pix is None:
            return None
        import slangpy as spy
        tex = (device.create_texture(format=spy.Format.rgba8_unorm_srgb, width=pix.shape[1],
                                     height=pix.shape[0], usage=spy.TextureUsage.shader_resource,
                                     data=pix, label="photo"), (pix.shape[1], pix.shape[0]))
        with self._lock:
            self._pixels.pop(key, None)
        self._textures[key] = tex
        self._used[key] = ui_textures.frame()
        # Least recently used first, never one this frame already drew: the inspector can
        # list more photos than the cache holds, and an evicted ID still in the draw data
        # failed the frame ("Unknown imgui texture ID").
        excess = len(self._textures) - MAX_TEXTURES
        for old in [k for k in self._textures if not ui_textures.used_this_frame(self._used[k])]:
            if excess <= 0:
                break
            ui_textures.release_later(self._textures.pop(old)[0])
            self._used.pop(old, None)
            excess -= 1
        return tex

    def _load(self, key: tuple[str, int]) -> None:
        pix = None
        with self._sem:
            try:
                from PIL import Image
                with Image.open(key[0]) as im:
                    im = im.convert("RGBA")   # as stored: COLMAP ignores EXIF rotation
                    im.thumbnail((key[1], key[1]), Image.BILINEAR)
                    pix = np.array(im, dtype=np.uint8, copy=True, order="C")
            except Exception:       # noqa: BLE001 - a missing photo just shows nothing
                pix = None
        with self._lock:
            self._pending.discard(key)
            self._pixels[key] = pix
