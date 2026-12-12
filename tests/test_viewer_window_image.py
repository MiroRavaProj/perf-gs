# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The viewer keeps going when the window's image cannot be acquired."""
from __future__ import annotations

from trainer.frontend.viewer.viewer import WindowImage


class _Window:
    def __init__(self, failures):
        self.failures, self.resets, self.reports, self.now = failures, 0, 0, 0.0

    def acquire(self):
        if self.failures:
            self.failures -= 1
            raise RuntimeError("SLANG_FAIL")
        return "image"

    def image(self):
        def reset():
            self.resets += 1

        def report(_error):
            self.reports += 1
        return WindowImage(self.acquire, reset, report, lambda: self.now)


def test_a_lost_image_skips_a_frame_and_resets_the_surface():
    window = _Window(failures=1)
    image = window.image()
    assert image.acquire() is None
    assert image.acquire() == "image"
    assert (window.resets, window.reports) == (1, 0)
    assert image.acquire() == "image" and window.resets == 1


def test_a_lasting_loss_is_reported_but_never_stops_the_viewer():
    window = _Window(failures=1000)
    image = window.image()
    for _ in range(100):
        assert image.acquire() is None
        window.now += 0.1
    assert window.reports == 1
    window.failures = 0
    window.now += 1.0
    assert image.acquire() == "image"
