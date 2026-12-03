# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Detail refinement: its run settings, resolution fitting, region cameras, LR start."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from trainer.data.dataset import simple_camera
from trainer.frontend import refine as R


def test_target_downsample() -> None:
    assert R.target_downsample(4, "2x") == 2
    assert R.target_downsample(4, "full") == 1
    assert R.target_downsample(1, "2x") == 1


def test_fit_downsample_backs_off_when_photos_do_not_fit() -> None:
    gib = 1024 ** 3
    # 400 photos at 1000x750 (1/4): full resolution is 16x the pixels.
    ds, note = R.fit_downsample(1, 4, 400, 1000, 750, ram_bytes=64 * gib)
    assert ds == 2 and "1/2" in note
    ds, note = R.fit_downsample(1, 4, 40, 1000, 750, ram_bytes=64 * gib)
    assert ds == 1 and note == ""          # a region refinement: few photos fit at full res
    assert R.fit_downsample(2, 4, 400, 1000, 750, ram_bytes=None) == (2, "")


def test_overrides_skip_warmups_and_resets() -> None:
    o = R.refine_overrides(R.RefineOptions(steps=4000, growth=1.5), current_splats=1_000_000,
                           downsample=2)
    assert o["iters"] == 4000 and o["downsample"] == 2
    assert o["max_splats"] == 1_500_000
    assert o["reset_every"] == 0 and o["extinction_hardness_warmup"] == -1
    assert o["sh_band_interval"] == 1 and o["stereo_init"] is False and o["auto_scale"] is False
    assert o["densify_from"] < o["densify_to"] <= 4000
    off = R.refine_overrides(R.RefineOptions(steps=4000, densify=False), current_splats=10,
                             downsample=1)
    assert off["densify_from"] > 4000          # the densify window never opens
    capped = R.refine_overrides(R.RefineOptions(growth=3.0), current_splats=1000, downsample=1,
                                max_capacity=1500)
    assert capped["max_splats"] == 1500


def test_overridden_restores_the_args() -> None:
    args = SimpleNamespace(iters=10000, reset_every=1500)
    with R.overridden(args, {"iters": 3000, "reset_every": 0, "position_lr_start_scale": 0.1}):
        assert args.iters == 3000 and args.position_lr_start_scale == 0.1
    assert args.iters == 10000 and args.reset_every == 1500
    assert not hasattr(args, "position_lr_start_scale")


def test_cameras_seeing_box() -> None:
    looking = simple_camera(64, 64, eye=(0.0, 0.0, -10.0), target=(0.0, 0.0, 0.0))
    away = simple_camera(64, 64, eye=(0.0, 0.0, -10.0), target=(0.0, 0.0, -20.0))
    aside = simple_camera(64, 64, eye=(50.0, 0.0, -10.0), target=(50.0, 0.0, 0.0))
    pts = R.box_samples(np.zeros(3), np.eye(3), np.ones(3))
    assert R.cameras_seeing_box([looking, away, aside], range(3), pts) == [0]


def test_lr_schedule_start_scale() -> None:
    from trainer.frontend.schedule import LearningRateSchedule
    import dataclasses

    @dataclasses.dataclass
    class LRs:
        mean: float
        scale: float
        rot: float
    lrs = LRs(1.6e-4, 5e-3, 1e-3)
    fresh = LearningRateSchedule(lrs, 1.0, 1000, 1000, (1.0, 1.0))
    refine = LearningRateSchedule(lrs, 1.0, 1000, 1000, (1.0, 1.0), mean_start_scale=0.15)
    assert refine.at(0).mean == pytest.approx(fresh.at(0).mean * 0.15)
    assert refine.at(1000).mean == pytest.approx(fresh.at(1000).mean)


def test_a_refinement_run_starts_from_the_trained_model(gpu_device, tmp_path, monkeypatch) -> None:
    """Train briefly, export, then refine from that model on a camera subset (end to end)."""
    from _colmap_testkit import write_colmap_scene

    from trainer.backend.export import save_ply
    from trainer.backend.render.pipeline import TrainingPipeline
    from trainer.data.ply import load_ply
    from trainer.frontend.app import TrainingApplication
    from trainer.frontend.cli import build_parser

    monkeypatch.chdir(tmp_path)
    scene = write_colmap_scene(tmp_path / "scene", views=[
        (f"{i}.png", 16, 16, 20.0) for i in range(4)])
    flags = ["--scene", str(scene), "--no-viewer", "--iters", "3", "--max-splats", "256",
             "--width", "16", "--height", "16", "--eval-holdout-stride", "2",
             "--no-evaluation", "--no-write-ground-truths", "--preview-every", "0"]
    monkeypatch.setattr("trainer.frontend.app.create_training_device", lambda _args: gpu_device)
    monkeypatch.setattr("trainer.frontend.factory.TrainingPipeline",
                        lambda **kwargs: TrainingPipeline(max_sort_pairs=1024, **kwargs))
    first = TrainingApplication(build_parser().parse_args(flags))
    first.prepare_training_context()
    try:
        first.build_training_loop().launch_training_loop()
        first.pipeline.runtime.wait_for_idle()
        save_ply(first.pipeline, tmp_path / "model.ply")
    finally:
        first.runtime.artifacts.close_all()
    seed = load_ply(tmp_path / "model.ply")
    count = len(seed["means"])

    args = build_parser().parse_args(flags + ["--run-name", "refined"])
    overrides = R.refine_overrides(R.RefineOptions(steps=4, growth=1.5), current_splats=count,
                                   downsample=1)
    overrides.update(densify_every=1)
    app = TrainingApplication(args)
    app.refine_seed, app.refine_cameras = seed, (1,)
    with R.overridden(args, overrides):
        app.prepare_training_context()
        try:
            assert app.scene_context.train_indices == [1]
            # Only the photos the pass uses are decoded (the rest would fill the RAM).
            decoded = {*app.scene_context.train_indices, *app.scene_context.test_indices}
            assert [i for i, t in enumerate(app.targets.srgb) if t is not None] == sorted(decoded)
            assert app.pipeline.primitives.count() == count
            from trainer.frontend.hub import _pipeline_model
            model = _pipeline_model(app.pipeline)
            assert len(model["means"]) == count
            assert np.allclose(app.pipeline.primitives.read()["mean"], seed["means"], atol=1e-6)
            result = app.build_training_loop().launch_training_loop()
            app.pipeline.runtime.wait_for_idle()
            assert result.iterations == overrides["iters"] == 200    # the pass minimum
            app.pipeline.render(app.scene_context.colmapScene.images[1].camera)
            assert np.isfinite(app.pipeline.read_output_image()).all()
        finally:
            app.runtime.artifacts.close_all()
    assert args.iters == 3                       # restored for the next normal run
