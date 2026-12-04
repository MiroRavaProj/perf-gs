# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Standard and Large scene presets: the large family is paced to the dataset."""
from __future__ import annotations

from types import SimpleNamespace

from trainer.frontend.settings import (
    LARGE,
    SCENE_SIZE,
    SETTINGS_MAP,
    SceneScale,
    TrainingSetup,
    apply_scene_scale,
    preset_values,
    scale_for_scene,
)

SMALL = SceneScale(images=70, points=60_000)
LARGE_SCENE = SceneScale(images=530, points=898_041)


def _base(name: str = "balanced") -> dict:
    keys = ("iters", "densify_from", "densify_to", "reset_every", "max_splats", "prune_blend_weight")
    values = preset_values(name)
    return {k: values.get(k, SETTINGS_MAP[k].default) for k in keys}


def _large_setup() -> TrainingSetup:
    setup = TrainingSetup()
    setup.set(SCENE_SIZE, LARGE)
    return setup


def test_standard_presets_are_never_scaled() -> None:
    setup = TrainingSetup()
    assert setup.get(SCENE_SIZE) == "standard"
    setup.set_scene(LARGE_SCENE)
    assert setup.get("iters") == _base()["iters"]
    assert setup.get("max_splats") == _base()["max_splats"]
    assert "Large scene" in setup.scale_summary()
    setup.set_scene(SMALL)
    assert "Standard presets" in setup.scale_summary()


def test_large_family_paces_small_scenes_too() -> None:
    paced = scale_for_scene(_base(), SMALL)
    assert paced["iters"] == _base()["iters"] and paced["prune_blend_weight"] == 0.0


def test_large_scenes_follow_the_measured_recipe() -> None:
    base, big = _base(), scale_for_scene(_base(), LARGE_SCENE)
    assert big["iters"] == 10_000
    assert big["densify_to"] == 6_000
    assert big["reset_every"] == 1_500
    assert base["max_splats"] < big["max_splats"] <= 6_000_000
    assert big["prune_blend_weight"] == 0.0


def test_quality_tiers_get_more_steps_splats_and_resolution() -> None:
    bal = scale_for_scene(_base("balanced"), LARGE_SCENE, "balanced")
    qual = scale_for_scene(_base("quality"), LARGE_SCENE, "quality")
    plus = scale_for_scene(_base("quality+"), LARGE_SCENE, "quality+")
    assert 2 * bal["iters"] > qual["iters"] > 1.5 * bal["iters"] and qual["max_splats"] == 15_000_000
    assert abs(qual["densify_to"] - 0.6 * qual["iters"]) <= 50
    assert abs(qual["reset_every"] - 0.15 * qual["iters"]) <= 50
    assert plus["max_splats"] > qual["max_splats"] > bal["max_splats"]
    assert plus["iters"] == 0
    assert LARGE_SCENE.downsample("quality", 4) == 2 and LARGE_SCENE.downsample("balanced", 4) == 4
    assert SMALL.downsample("quality", 4) == 2 and SMALL.downsample("quality", 2) == 2


def test_scaling_is_bounded() -> None:
    huge = scale_for_scene(_base("quality+"), SceneScale(images=100_000, points=500_000_000), "quality+")
    assert huge["max_splats"] <= 25_000_000
    assert scale_for_scene(_base(), SceneScale(images=100_000, points=1))["iters"] == 10_000


def test_the_panel_sizes_the_preset_when_a_dataset_loads() -> None:
    setup = _large_setup()
    setup.set_scene(LARGE_SCENE)
    assert setup.get("iters") == scale_for_scene(_base(), LARGE_SCENE)["iters"]
    assert "530 photos" in setup.scale_summary()


def test_user_edits_survive_a_new_dataset() -> None:
    setup = _large_setup()
    setup.set("iters", 4242)
    setup.set_scene(LARGE_SCENE)
    assert setup.get("iters") == 4242
    assert setup.get("max_splats") > SETTINGS_MAP["max_splats"].default


def test_switching_back_to_standard_restores_the_preset() -> None:
    setup = _large_setup()
    setup.set_scene(LARGE_SCENE)
    setup.set(SCENE_SIZE, "standard")
    assert setup.get("iters") == _base()["iters"]
    assert setup.get("max_splats") == _base()["max_splats"]
    setup.set(SCENE_SIZE, LARGE)
    assert setup.get("iters") == scale_for_scene(_base(), LARGE_SCENE)["iters"]


def test_choosing_a_preset_applies_it_scaled() -> None:
    setup = _large_setup()
    setup.set_scene(LARGE_SCENE)
    setup.set_index("preset", SETTINGS_MAP["preset"].choices.index("quality"))
    assert setup.get("max_splats") == scale_for_scene(_base("quality"), LARGE_SCENE, "quality")["max_splats"]


def test_cli_scales_only_values_left_at_the_preset() -> None:
    args = SimpleNamespace(**{s.setting_name: s.default for s in SETTINGS_MAP.values()})
    args.scene_size = "large"
    args.iters = 5000
    changes = apply_scene_scale(args, LARGE_SCENE)
    assert args.iters == 5000
    assert args.max_splats > SETTINGS_MAP["max_splats"].default
    assert changes


def test_cli_default_is_the_standard_family() -> None:
    args = SimpleNamespace(**{s.setting_name: s.default for s in SETTINGS_MAP.values()})
    assert apply_scene_scale(args, LARGE_SCENE) == []


def _app_stub(**args):
    from trainer.frontend import app as app_module
    defaults = dict(downsample=None, width=None, height=None, scene_size="large", preset="quality")
    stub = SimpleNamespace(args=SimpleNamespace(**(defaults | args)),
                           scene_context=SimpleNamespace(colmapScene=SimpleNamespace(downsample=4),
                                                         width=988, height=733))
    return stub, app_module


def test_quality_reloads_large_scenes_at_half_resolution(monkeypatch) -> None:
    stub, app_module = _app_stub()
    monkeypatch.setattr(app_module, "host_memory_bytes", lambda: 128 * 2**30)
    method = app_module.TrainingApplication._preset_resolution
    assert method(stub, LARGE_SCENE) and stub.args.downsample == 2


def test_half_resolution_respects_choices_and_ram(monkeypatch) -> None:
    from trainer.frontend import app as app_module
    method = app_module.TrainingApplication._preset_resolution
    monkeypatch.setattr(app_module, "host_memory_bytes", lambda: 128 * 2**30)
    for overrides in ({"downsample": 4}, {"preset": "balanced"}, {"scene_size": "standard"}):
        stub, _ = _app_stub(**overrides)
        assert not method(stub, LARGE_SCENE)
    monkeypatch.setattr(app_module, "host_memory_bytes", lambda: 16 * 2**30)
    stub, _ = _app_stub()
    assert not method(stub, LARGE_SCENE) and stub.args.downsample is None
