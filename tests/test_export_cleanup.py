# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Floater cleanup on .ply export."""
from __future__ import annotations

import numpy as np

from trainer.backend.export import floater_mask


def test_floater_mask_drops_invisible_and_isolated_splats() -> None:
    rng = np.random.default_rng(2)
    dense = rng.normal(0, 1.0, (2000, 3))
    background = rng.normal(0, 1.0, (300, 3)) * 0.1 + [200, 0, 0]
    lone = np.array([[30.0, 30.0, 30.0]])
    means = np.vstack([dense, background, lone]).astype(np.float32)
    logits = np.full(len(means), 2.0, np.float32)
    logits[5] = -9.0
    keep = floater_mask(means, logits)
    assert not keep[5] and not keep[-1]
    assert keep[2000:2300].all()
    assert keep[:2000].sum() >= 1990
