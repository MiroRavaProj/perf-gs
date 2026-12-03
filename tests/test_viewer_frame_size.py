# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Adaptive viewer resolution: rendering a smaller frame inside a larger allocation.

The viewer allocates its render target once (at the largest viewport seen) and renders
smaller frames into its top-left corner while the camera moves. That is only correct if
every shader derives the tile grid from the camera's image size, so a sub-frame must be
pixel-identical to a pipeline allocated at exactly that size.
"""
from __future__ import annotations

import numpy as np
import pytest

from trainer.backend.render.pipeline import TrainingPipeline
from trainer.data.dataset import simple_camera

pytestmark = pytest.mark.gpu


def _splats() -> dict:
    rng = np.random.default_rng(7)
    n = 64
    return dict(
        means=rng.uniform(-0.8, 0.8, (n, 3)).astype(np.float32),
        log_scales=np.log(rng.uniform(0.04, 0.2, (n, 3))).astype(np.float32),
        rot_quats=np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], np.float32), (n, 1)),
        opacities=rng.uniform(0.3, 0.95, n).astype(np.float32),
        color_logits=rng.normal(0.0, 1.0, (n, 3)).astype(np.float32),
    )


def _viewer_pipeline(device, width: int, height: int) -> TrainingPipeline:
    pipeline = TrainingPipeline(device=device, width=width, height=height,
                                max_splats=64, viewer_only=True)
    pipeline.set_gaussians(**_splats())
    return pipeline


@pytest.mark.parametrize("size", [(37, 29), (64, 48), (100, 33)])
def test_a_sub_frame_matches_an_exact_allocation(gpu_device, size) -> None:
    width, height = size
    camera = simple_camera(width, height, eye=(0.0, 0.0, -3.0), target=(0.0, 0.0, 0.0))

    exact = _viewer_pipeline(gpu_device, width, height)
    exact.render(camera)
    expected = exact.read_output_image()

    big = _viewer_pipeline(gpu_device, 128, 96)
    big.rasterizer.set_frame_size(width, height)
    big.render(camera)
    got = big.read_output_image()[:height, :width]

    assert expected.shape == got.shape
    assert expected[..., 3].max() > 0, "the test scene must cover pixels"
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_frame_size_cannot_exceed_the_allocation(gpu_device) -> None:
    pipeline = _viewer_pipeline(gpu_device, 32, 32)
    with pytest.raises(ValueError):
        pipeline.rasterizer.set_frame_size(33, 16)
    pipeline.rasterizer.set_frame_size(32, 32)        # the allocation itself is fine
    assert pipeline.rasterizer.num_tiles == pipeline.buffers.num_tiles
