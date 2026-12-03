# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Lifetime of the textures the UI draws (basemap tiles, photo thumbnails).

ImGui records a texture's ID when a widget is drawn and resolves it only when the frame is
rendered. A cache that evicted a texture in between (a new thumbnail loading after an older
one was drawn in the same frame) left the draw data pointing at a released ID, and the
frame failed with ``Unknown imgui texture ID``. So caches never evict what this frame used
(:func:`used_this_frame`), and evicted textures are released only after the next frame was
rendered and submitted (:func:`release_later`, :func:`end_frame`).
"""
from __future__ import annotations

_frame = 0
_pending: list = []        # evicted this frame
_retiring: list = []       # evicted last frame: still referenced by its GPU commands


def frame() -> int:
    """The current UI frame number (caches stamp each texture use with it)."""
    return _frame


def used_this_frame(stamp: int) -> bool:
    return stamp >= _frame


def release_later(tex) -> None:
    if tex is not None:
        _pending.append(tex)


def end_frame() -> None:
    """Call after the frame's draw data was rendered: retire what this frame evicted."""
    global _frame, _retiring, _pending
    for tex in _retiring:
        _release_now(tex)
    _retiring, _pending = _pending, []
    _frame += 1


def _release_now(tex) -> None:
    """Let the ImGui bridge forget a texture (it keeps every registered texture alive)."""
    try:
        from slangpy.ui import imgui_bundle as bridge
        tid = bridge._TEXTURE_IDS_BY_PY_ID.get(id(tex))
        if tid is not None:
            bridge._release_texture(tid)
    except Exception:       # noqa: BLE001 - private API; worst case the texture stays resident
        pass
