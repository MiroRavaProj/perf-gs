# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The workflow panel's four steps and the alignment's phases."""
from __future__ import annotations

from types import SimpleNamespace

from trainer.frontend.viewer.session import DatasetState, TrainingState
from trainer.frontend.viewer.ui.workflow import ALIGN, LOAD, ORTHO, TRAIN, current_step, step_states
from trainer.survey.sfm import Colmap
from trainer.survey.status import SurveyStatus


def _view(**values):
    base = dict(training_live=False, trainable=False, has_result=False, has_dataset=False,
                dataset_state=DatasetState.EMPTY, training_state=TrainingState.IDLE)
    return SimpleNamespace(**{**base, **values})


def _survey(result=None, timings=None, aligner="keystone", stage="", **values):
    engine = SimpleNamespace(result=result or {}, timings=timings or {}, aligner=aligner, stage=stage)
    return SurveyStatus(engine, "photos", "out", **values)


def test_the_panel_walks_from_loading_to_the_orthophoto():
    aligned = {"scene": "x"}
    walk = [
        (None, [], ["ready", "todo", "todo", "todo"], LOAD),
        (None, ["a"], ["done", "ready", "todo", "todo"], ALIGN),
        (_survey(step="alignment"), [], ["done", "running", "todo", "todo"], ALIGN),
        (_survey(aligned, step="alignment", finished=1.0), [], ["done", "done", "ready", "todo"], TRAIN),
        (_survey(aligned, step="training"), [], ["done", "done", "running", "todo"], TRAIN),
        (_survey(aligned, trained=True, finished=1.0), [], ["done", "done", "done", "ready"], ORTHO),
        (_survey(aligned, trained=True, step="orthophoto"), [], ["done", "done", "done", "running"], ORTHO),
        (_survey(aligned, trained=True, finished=1.0, ortho=["a.tif"]), [], ["done"] * 4, ORTHO),
    ]
    for survey, pending, states, step in walk:
        assert step_states(_view(), survey, pending) == states
        assert current_step(states) == step


def test_new_folders_start_again_from_align():
    survey = _survey({"scene": "x"}, trained=True, finished=1.0, ortho=["a.tif"])
    assert step_states(_view(has_result=True), survey, ["b"]) == ["done", "ready", "todo", "todo"]


def test_a_stopped_alignment_can_be_started_again():
    survey = _survey(step="alignment", failed="stopped")
    assert step_states(_view(), survey, ["a"])[ALIGN] == "failed"
    assert not survey.running


def test_a_colmap_scene_is_already_aligned():
    view = _view(has_dataset=True, trainable=True, dataset_state=DatasetState.READY)
    assert step_states(view, None, []) == ["done", "done", "ready", "todo"]


def test_phases_name_what_does_the_work():
    survey = _survey(timings={"reading photos": 1.0, "features": 35.0}, stage="matching",
                     step="alignment")
    rows = {stage: (tool, state) for stage, _, tool, state, _ in survey.phase_states()}
    assert rows["features"] == ("COLMAP GPU", "done")
    assert rows["matching"] == ("COLMAP GPU", "active")
    assert rows["refining"] == ("Keystone GPU", "pending")
    survey.engine.aligner = "colmap"
    assert dict((r[0], r[2]) for r in survey.phase_states())["refining"] == "COLMAP CPU"


def test_colmap_progress_counts_across_camera_groups(tmp_path):
    colmap = Colmap("colmap", tmp_path, tmp_path, print)
    seen = []
    colmap.on_progress = lambda done, total: seen.append((done, total))
    log = tmp_path / "colmap.log"
    log.write_bytes(b"Processed file [3/10]\nProcessed file [4/10]\nProcessed fi")
    colmap._before, colmap._total = 20, 30
    at = colmap._progress(log, 0)
    assert seen == [(24, 30)]
    with log.open("ab") as f:
        f.write(b"le [5/10]\n")
    colmap._progress(log, at)
    assert seen[-1] == (25, 30)


def test_each_tile_gets_the_preset_sized_to_itself():
    from trainer.frontend.settings import TrainingSetup
    from trainer.frontend.survey_hub import SurveyController

    sizer = SimpleNamespace(app=SimpleNamespace(args=SimpleNamespace(stereo_init=False)))
    setup = TrainingSetup()
    SurveyController._size_setup(sizer, setup, 284, 170_000)
    big = setup.get("iters")
    SurveyController._size_setup(sizer, setup, 88, 38_000)
    small = setup.get("iters")
    SurveyController._size_setup(sizer, setup, 284, 170_000)
    assert small < big == setup.get("iters")
    setup.set("iters", 5_000)
    SurveyController._size_setup(sizer, setup, 88, 38_000)
    assert setup.get("iters") == 5_000


def test_every_step_shows_its_time_and_the_completed_ones_add_up():
    from trainer.frontend.viewer.ui.workflow import step_times, total_time

    survey = _survey({"scene": "x"}, {"features": 30.0, "matching": 20.0}, step="training")
    survey.timings = {"loading": 2.0}
    states = step_states(_view(), survey, [])
    times = step_times(_view(), survey, [], states)
    assert times[:2] == [2.0, 50.0] and times[TRAIN] is not None and times[ORTHO] is None
    assert total_time(times, states) == 52.0
    survey.timings |= {"training": 100.0, "orthophoto": 10.0}
    survey.trained, survey.finished, survey.ortho = True, 1.0, ["a.tif"]
    states = step_states(_view(), survey, [])
    assert total_time(step_times(_view(), survey, [], states), states) == 162.0
