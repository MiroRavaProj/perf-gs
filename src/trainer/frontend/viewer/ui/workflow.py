# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The workflow panel: load, align, train and orthophoto as four numbered steps, one open at a
time. It opens the step that comes next by itself; clicking a step opens it."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from trainer.frontend.settings import PRESET_NOTES, SCENE_SIZE, SCENE_SIZE_NOTES, SETTINGS_MAP
from trainer.frontend.viewer.session import (
    KIND_IMAGES,
    MATCHERS,
    DatasetState,
    ToolsState,
    TrainingState,
    format_count,
    format_duration,
)
from trainer.survey.status import phases

if TYPE_CHECKING:
    from trainer.frontend.viewer.ui.studio import StudioUI

LOAD, ALIGN, TRAIN, ORTHO = range(4)
STEPS = (("Load photos", "IMAGES"), ("Align photos", "CAMERA"),
         ("Train model", "CUBES"), ("Orthophoto", "MAP"))
TODO, READY, RUNNING, DONE, FAILED = "todo", "ready", "running", "done", "failed"


def step_states(view, survey, pending) -> list[str]:
    """The state of each of the four steps."""
    live = survey is not None and survey.running
    failed = survey.step if survey is not None and survey.failed else ""
    aligning = live and survey.step == "alignment"
    training = view.training_live or (live and survey.step in ("training", "refining"))
    rendering = live and survey.step == "orthophoto"
    fresh = bool(pending) and not live
    aligned = not fresh and (survey.aligned if survey is not None else view.trainable)
    trained = not fresh and not aligning and (
        view.has_result or (survey is not None and survey.trained))
    loading = view.dataset_state in (DatasetState.INSPECTING, DatasetState.LOADING)

    if loading and survey is None:
        load = RUNNING
    elif view.dataset_state == DatasetState.ERROR and survey is None and not pending:
        load = FAILED
    elif pending or survey is not None or view.has_dataset or view.has_result:
        load = DONE
    else:
        load = READY
    if aligning or view.dataset_state == DatasetState.RECONSTRUCTING:
        align = RUNNING
    elif failed == "alignment":
        align = FAILED
    elif aligned or trained:
        align = DONE
    else:
        align = READY if load == DONE else TODO
    if training:
        train = RUNNING
    elif aligned and (failed in ("training", "refining") or view.training_state == TrainingState.FAILED):
        train = FAILED
    elif trained:
        train = DONE
    else:
        train = READY if aligned else TODO
    if rendering:
        ortho = RUNNING
    elif failed == "orthophoto" and not fresh:
        ortho = FAILED
    elif trained and not training and survey is not None and survey.ortho:
        ortho = DONE
    else:
        ortho = READY if trained and not training else TODO
    return [load, align, train, ortho]


def step_times(view, survey, pending, states, load_s: float = 0.0) -> list[float | None]:
    """Seconds each step took, or has taken so far when it runs; None before it starts."""
    times: list[float | None] = [load_s if pending else 0.0, None, None, None]
    if survey is not None and not pending:
        times = survey.step_times()
        if survey.running or survey.failed:
            step = {"alignment": ALIGN, "training": TRAIN, "refining": TRAIN, "orthophoto": ORTHO}.get(survey.step)
            if step is not None:
                times[step] = survey.elapsed
    elif survey is None:
        times[TRAIN] = (view.stats.elapsed_s if view.training_live else view.result.wall_s) or None
    if states[LOAD] != DONE:
        times[LOAD] = None
    return [t if state in (RUNNING, DONE, FAILED) else None for t, state in zip(times, states)]


def total_time(times: list[float | None], states: list[str]) -> float:
    """Seconds of the completed steps together."""
    return sum(t for t, state in zip(times, states) if t is not None and state == DONE)


def short_time(seconds: float | None) -> str:
    """A step's time: tenths while it is short."""
    if seconds is not None and 0.05 <= seconds < 9.95:
        return f"{seconds:.1f}s"
    return format_duration(seconds)


def current_step(states: list[str]) -> int:
    """The step to work on: the one running, failed or ready next; the last when all are done."""
    for wanted in (RUNNING, FAILED, READY):
        if wanted in states:
            return states.index(wanted)
    return ORTHO


class WorkflowUI:
    def __init__(self, studio: StudioUI) -> None:
        self.st = studio
        self.open = LOAD
        self._current = -1
        self._states: list[str] = [TODO] * 4
        self._times: list[float | None] = [None] * 4

    @property
    def tools(self):
        return self.st.scene_tools

    @property
    def ws(self):
        return self.tools.ws

    def _request(self, command: str) -> None:
        self.tools._request(command)

    def _color(self, state: str):
        from trainer.frontend.viewer.ui import studio as S
        return {DONE: S.GREEN, RUNNING: S.AMBER, FAILED: S.RED, READY: S.ACCENT}.get(
            state, S.TEXT_FAINT)

    def _icon(self, name: str) -> str:
        return self.tools._icon(name)

    def _tip(self, text: str) -> None:
        from imgui_bundle import imgui
        if imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled.value):
            imgui.begin_tooltip()
            imgui.push_text_wrap_pos(imgui.get_font_size() * 26.0)
            imgui.text_unformatted(text)
            imgui.pop_text_wrap_pos()
            imgui.end_tooltip()

    def _idle(self, view) -> bool:
        survey = self.ws.survey
        return (not view.busy and not view.training_live and view.confirm is None
                and not (survey is not None and survey.running))

    def build(self, view) -> None:
        from imgui_bundle import imgui
        self._states = step_states(view, self.ws.survey, self.ws.survey_pending[0])
        self._times = step_times(view, self.ws.survey, self.ws.survey_pending[0], self._states,
                                 self.ws.survey_load_s)
        current = current_step(self._states)
        if current != self._current:
            self._current = self.open = current
        self._total()
        indent = 6 * self.st.scale
        for i, body in enumerate((self._load, self._align, self._train, self._ortho)):
            if not self._header(i, self._summary(i, view)):
                continue
            imgui.spacing()
            imgui.indent(indent)
            imgui.push_id(f"step{i}")
            body(view)
            imgui.pop_id()
            imgui.unindent(indent)
            imgui.spacing()

    def menu(self, view) -> None:
        """The same four steps in the menu bar."""
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui.studio import _label
        if not imgui.begin_menu("Workflow"):
            return
        actions = (
            (self._idle(view) and view.can_drop, "Add photo folders...",
             lambda: self._request("survey")),
            (self._can_align(view), "Align photos", lambda: self._start_align(view)),
            (self._can_train(view), "Train model", lambda: self._start_train(view)),
            (self._can_ortho(view), "Orthophoto + DSM", lambda: self._start_ortho(view)))
        for i, (enabled, text, act) in enumerate(actions):
            label = _label(self._icon(STEPS[i][1]), f"{i + 1}. {text}")
            if imgui.menu_item_simple(label, None, False, enabled):
                self.open = i
                act()
        imgui.end_menu()

    def _summary(self, i: int, view) -> str:
        survey, pending, state = self.ws.survey, self.ws.survey_pending[0], self._states[i]
        if state == RUNNING:
            if i == TRAIN and view.training_state == TrainingState.RUNNING:
                return f"{self._train_fraction(view) * 100:.0f}%"
            return ""
        if state == FAILED:
            return "stopped" if survey is not None and "stopped" in survey.failed else "failed"
        if i == LOAD:
            photos = (sum(self.ws.survey_counts) if pending
                      else survey.engine.photo_count if survey is not None else 0)
            return f"{photos:,} photos" if photos else (view.dataset.name or "")
        if state != DONE:
            return ""
        if i == ALIGN and survey is not None and survey.aligned:
            return f"{survey.engine.result['registered']:,} aligned"
        if i == TRAIN:
            splats = view.result.splats or (survey.splats if survey is not None else 0)
            return f"{format_count(splats)} splats" if splats else ""
        return ""

    def _header(self, i: int, summary: str) -> bool:
        """One step's bar: its number (or a tick), title and state; True when it is open."""
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui import studio as S
        st, sc, state = self.st, self.st.scale, self._states[i]
        color = self._color(state)
        pos, w, h = imgui.get_cursor_screen_pos(), imgui.get_content_region_avail().x, 38 * sc
        if imgui.invisible_button(f"##step_header{i}", imgui.ImVec2(w, h)):
            self.open = -1 if self.open == i else i
        opened = self.open == i or st.expand_all
        draw, hover = imgui.get_window_draw_list(), imgui.is_item_hovered()
        corner = imgui.ImVec2(pos.x + w, pos.y + h)
        draw.add_rect_filled(pos, corner, S._u32(1, 1, 1, 0.09 if hover else 0.065 if opened
                                                 else 0.035), 6 * sc)
        if opened:
            draw.add_rect_filled(pos, imgui.ImVec2(pos.x + 3 * sc, pos.y + h), S._u32(*color),
                                 2 * sc)
        cx, cy, radius = pos.x + 22 * sc, pos.y + h * 0.5, 11.5 * sc
        centre = imgui.ImVec2(cx, cy)
        if state != TODO:
            draw.add_circle_filled(centre, radius, S._u32(*color[:3], 0.22), 24)
        draw.add_circle(centre, radius, S._u32(*color), 24, 1.5 * sc)
        mark = {DONE: S.ICON.CHECK, FAILED: S.ICON.XMARK}.get(state) or str(i + 1)
        imgui.push_font(st.font_bold, st.font_size * 0.92)
        size = imgui.calc_text_size(mark)
        draw.add_text(imgui.ImVec2(cx - size.x * 0.5, cy - size.y * 0.5), S._u32(*color), mark)
        imgui.pop_font()
        title, title_x = STEPS[i][0], pos.x + 44 * sc
        imgui.push_font(st.font_bold, st.font_size * 1.08)
        size = imgui.calc_text_size(title)
        draw.add_text(imgui.ImVec2(title_x, cy - size.y * 0.5),
                      S._u32(*(S.TEXT if state != TODO else S.TEXT_DIM)), title)
        imgui.pop_font()
        active = state in (RUNNING, FAILED)
        time_w = 62 * sc
        text = short_time(self._times[i])
        tsize = imgui.calc_text_size(text)
        draw.add_text(imgui.ImVec2(pos.x + w - tsize.x - 12 * sc, cy - tsize.y * 0.5),
                      S._u32(*(color if active else S.TEXT if state == DONE else S.TEXT_FAINT)),
                      text)
        room = w - (title_x - pos.x) - size.x - 24 * sc - time_w
        if summary and room > 30 * sc:
            text = S._elide_end(summary, room)
            size = imgui.calc_text_size(text)
            draw.add_text(imgui.ImVec2(pos.x + w - time_w - size.x - 12 * sc, cy - size.y * 0.5),
                          S._u32(*(color if active else S.TEXT_DIM)), text)
        return opened

    def _total(self) -> None:
        """The time of all completed steps together."""
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui import studio as S
        st, sc = self.st, self.st.scale
        pos, w, h = imgui.get_cursor_screen_pos(), imgui.get_content_region_avail().x, 26 * sc
        imgui.dummy(imgui.ImVec2(w, h))
        draw, done = imgui.get_window_draw_list(), self._states.count(DONE)
        label = f"Total time, {done} of 4 steps done"
        text = short_time(total_time(self._times, self._states))
        y = pos.y + (h - imgui.calc_text_size(text).y) * 0.5
        draw.add_text(imgui.ImVec2(pos.x + 12 * sc, y), S._u32(*S.TEXT_DIM), label)
        imgui.push_font(st.font_bold, st.font_size)
        tw = imgui.calc_text_size(text).x
        draw.add_text(imgui.ImVec2(pos.x + w - tw - 12 * sc, y), S._u32(*S.TEXT), text)
        imgui.pop_font()

    def _bar(self, fraction: float, text: str, color) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui.studio import _u32
        imgui.push_style_color(imgui.Col_.plot_histogram.value, _u32(*color))
        imgui.progress_bar(float(min(1.0, max(0.0, fraction))), imgui.ImVec2(-1, 0), text)
        imgui.pop_style_color()

    def _load(self, view) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui import studio as S
        st, ws = self.st, self.ws
        pending, survey, ds = ws.survey_pending[0], ws.survey, view.dataset
        idle = self._idle(view)
        if pending:
            for i, folder in enumerate(pending):
                imgui.begin_disabled(not idle)
                if imgui.small_button(f"{self._icon('TRASH')}##pending{i}"):
                    self._request(f"survey_remove:{i}")
                imgui.end_disabled()
                self._tip("Leave this folder out")
                imgui.same_line()
                self._folder(folder, ws.survey_counts[i] if i < len(ws.survey_counts) else 0)
        elif survey is not None:
            for folder in survey.engine.roots:
                self._folder(str(folder), 0)
            if survey.engine.photo_count:
                unusable = survey.engine.unusable
                st._dim(f"{survey.engine.photo_count:,} photos"
                        + (f", {unusable:,} without GPS left out" if unusable else ""))
        elif view.dataset_state == DatasetState.ERROR:
            st._colored(S.RED, f"{S.ICON.CIRCLE_XMARK}  Could not load {ds.name or 'the folder'}")
            if view.dataset_error:
                st._dim(view.dataset_error)
        elif view.dataset_state in (DatasetState.INSPECTING, DatasetState.LOADING):
            st._dim(f"Opening {ds.name or 'the folder'}...")
        elif view.has_dataset:
            st._kv_table("load_info", [("Type", ds.kind_label), ("Contents", ds.summary())])
            self._folder(ds.path, 0)
        else:
            st._dim("Choose the drone photo folders, or drop them onto the window together.")
        imgui.spacing()
        empty = not (pending or survey is not None or view.has_dataset)
        press = st._primary_button if empty else st._button
        if press(S._label(self._icon("FOLDER_PLUS"), "Add photo folders..."),
                 enabled=idle and view.can_drop):
            self._request("survey")
        self._tip("Ctrl or Shift-click to choose several folders at once.")
        st._buttons_row([
            (S._label(self._icon("FOLDER_OPEN"), "Open project..."), idle,
             lambda: self._request("open_project")),
            (S._label(self._icon("DATABASE"), "COLMAP scene..."), idle and view.can_drop,
             st._actions.browse or (lambda: None)),
        ])

    def _folder(self, path: str, count: int) -> None:
        from imgui_bundle import imgui
        imgui.text_unformatted(f"{self._icon('FOLDER')}  {Path(path).name or path}")
        self._tip(str(path))
        if count:
            imgui.same_line()
            self.st._dim(f"{count:,} photos", wrap=False)

    def _can_align(self, view) -> bool:
        images = view.dataset.kind == KIND_IMAGES and not view.dataset.scene_dir
        return self._idle(view) and (bool(self.ws.survey_pending[0]) or (
            self.ws.survey is None and images and view.dataset_state == DatasetState.READY))

    def _start_align(self, view) -> None:
        self._request("survey_align" if self.ws.survey_pending[0] else "survey_align_dataset")

    def _align(self, view) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui import studio as S
        st, ws = self.st, self.ws
        survey, (pending, out) = ws.survey, ws.survey_pending
        running = survey is not None and survey.running and survey.step == "alignment"
        images = view.dataset.kind == KIND_IMAGES and not view.dataset.scene_dir
        choosing = not running and (bool(pending) or (survey is None and (
            images or not (view.trainable or view.has_result))))
        failed = survey is not None and bool(survey.failed) and survey.step == "alignment"
        if not choosing and survey is None:
            st._colored(S.GREEN, f"{S.ICON.CIRCLE_CHECK}  Already aligned", wrap=False)
            st._dim(view.dataset.summary())
            return
        if choosing:
            if self._states[ALIGN] == TODO:
                st._dim("Load photos first.")
            self._aligner_choice()
        if failed:
            st._colored(S.AMBER if survey.failed == "stopped" else S.RED,
                        "Alignment stopped." if survey.failed == "stopped"
                        else f"Stopped: {survey.failed}")
        if choosing and not failed:
            self._phase_list([(s, c, t, "pending", None)
                              for s, c, t in phases(ws.survey_aligner)], (0, 0))
        else:
            self._phase_list(survey.phase_states(), survey.engine.count)
        imgui.spacing()
        if running:
            if st._button(S._label(self._icon("STOP"), "Stop")):
                self._request("survey_stop")
        elif choosing:
            if pending:
                st._dim(f"Saved in {out}")
            if st._primary_button(S._label(self._icon("PLAY"), "Align photos"),
                                  enabled=self._can_align(view), color=S.GREEN):
                self._start_align(view)
            if pending and st._button("Clear the list", enabled=self._idle(view)):
                self._request("survey_cancel")
            if images and not pending:
                self._without_gps(view)
        elif survey.aligned:
            self._align_result(survey)
            changed, value = imgui.checkbox("Show cameras", survey.show_cameras)
            if changed:
                survey.show_cameras = value
            self._tip("Every placed photo as a dot with a tick along its viewing direction; also "
                      "on the minimap.")
            if st._button(S._label(self._icon("ARROWS_ROTATE"), "Align again..."),
                          enabled=self._idle(view)):
                self._request("survey_again")
            self._tip("Puts these photo folders back in the list, ready to align again.")

    def _aligner_choice(self) -> None:
        from imgui_bundle import imgui
        ws = self.ws
        colmap = ws.survey_aligner == "colmap"
        imgui.align_text_to_frame_padding()
        imgui.text_unformatted("Method")
        for value, label, tip in (
                ("keystone", "COLMAP + Keystone", "Default. COLMAP finds and matches features on "
                 "the GPU, then Keystone adjusts the cameras on the GPU. Uses COLMAP throughout "
                 "when the photos do not record the camera's angles."),
                ("colmap", "COLMAP only", "Slower, but needs no camera angles.")):
            imgui.same_line()
            if imgui.radio_button(f"{label}##aligner", colmap == (value == "colmap")):
                ws.survey_aligner = value
            self._tip(tip)

    def _phase_list(self, rows, count) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui import studio as S
        st, sc = self.st, self.st.scale
        T, C = imgui.TableFlags_, imgui.TableColumnFlags_
        if not imgui.begin_table("phases", 4, T.sizing_fixed_fit.value | T.no_pad_outer_x.value):
            return
        imgui.table_setup_column("mark", C.width_fixed.value, 18 * sc)
        imgui.table_setup_column("what", C.width_stretch.value)
        imgui.table_setup_column("tool", C.width_fixed.value, 100 * sc)
        imgui.table_setup_column("time", C.width_fixed.value, 44 * sc)
        working = False
        for _stage, caption, tool, state, seconds in rows:
            color = {"done": S.GREEN, "active": S.AMBER, "failed": S.RED}.get(state, S.TEXT_FAINT)
            icon = {"done": S.ICON.CHECK, "active": S.ICON.PLAY, "failed": S.ICON.XMARK}.get(
                state, S.ICON.CIRCLE)
            imgui.table_next_row()
            imgui.table_next_column()
            if state == "pending":
                imgui.set_cursor_pos(imgui.ImVec2(imgui.get_cursor_pos_x() + 3 * sc,
                                                  imgui.get_cursor_pos_y() + 4 * sc))
            imgui.push_font(st.font_regular, st.font_size * (0.5 if state == "pending" else 0.85))
            st._colored(color, icon, wrap=False)
            imgui.pop_font()
            imgui.table_next_column()
            st._colored({"pending": S.TEXT_DIM, "failed": S.RED}.get(state, S.TEXT), caption,
                        wrap=False)
            imgui.table_next_column()
            st._colored(S.TEXT_FAINT, tool, wrap=False)
            imgui.table_next_column()
            text = short_time(seconds) if seconds is not None else ""
            if state == "active":
                working = True
                text = f"{100 * count[0] // count[1]}%" if count[1] else "..."
            if text:
                room = imgui.get_content_region_avail().x - imgui.calc_text_size(text).x
                imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, room))
                st._colored(color if state == "active" else S.TEXT_DIM, text, wrap=False)
        imgui.end_table()
        if working and count[1]:
            self._bar(count[0] / count[1], f"{count[0]:,} of {count[1]:,}", S.AMBER)

    def _align_result(self, survey) -> None:
        r, e = survey.engine.result, survey.engine
        rows = [("Photos", f"{r['registered']:,} of {r['photos']:,} aligned"),
                ("3D points", f"{r['points']:,}" if r.get("points") else ""),
                ("Photo pairs", f"{e.pair_count:,}" if e.pair_count else ""),
                ("Training tiles", str(len(r["tiles"])) if r.get("tiles") else ""),
                ("Total time", format_duration(sum(e.timings.values())) if e.timings else "")]
        rows += [(s["label"].capitalize(), s["fit"].split(" (")[0]) for s in r.get("sites", [])]
        self.st._kv_table("align_result", rows)

    def _without_gps(self, view) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui import studio as S
        st, a = self.st, self.st._actions
        if not imgui.tree_node_ex("Photos without GPS##nogps",
                                  imgui.TreeNodeFlags_.span_avail_width.value):
            return
        st._dim("Reconstructs with COLMAP alone, without a map position.")
        imgui.begin_disabled(view.busy)
        imgui.set_next_item_width(-1)
        index = MATCHERS.index(view.matcher) if view.matcher in MATCHERS else 0
        changed, index = imgui.combo("##matcher", index, list(MATCHERS))
        if changed:
            a.select_matcher(index)
        imgui.end_disabled()
        self._tip("Feature matcher: exhaustive for unordered photos, sequential for video frames, "
                  "vocab_tree for large sets.")
        imgui.begin_disabled(not view.can_install_tools)
        changed, value = imgui.checkbox("Use CUDA builds##recon_cuda", bool(view.recon_cuda))
        if changed:
            a.set_recon_cuda(value)
        imgui.end_disabled()
        if view.tools_state != ToolsState.READY and st._button(
                S._label(S.ICON.DOWNLOAD, "Install reconstruction tools"),
                enabled=view.can_install_tools):
            a.install_tools()
        if st._button(S._label(S.ICON.WAND_MAGIC_SPARKLES, "Reconstruct with COLMAP"),
                      enabled=view.can_reconstruct):
            a.reconstruct()
        imgui.tree_pop()

    def _is_survey(self) -> bool:
        return self.ws.survey is not None and self.ws.survey.aligned

    def _can_train(self, view) -> bool:
        if not self._idle(view) or self.ws.survey_pending[0]:
            return False
        return self._is_survey() or view.can_start_training or view.can_restart_training

    def _start_train(self, view) -> None:
        if self._is_survey():
            self._request("survey_train")
        elif view.has_result:
            self.st._actions.restart_training()
        else:
            self.st._actions.start_training()

    def _train_fraction(self, view) -> float:
        survey = self.ws.survey
        tiles = len(survey.engine.result.get("tiles") or []) if survey is not None else 0
        if tiles and survey.step == "refining":
            tiles = survey.count
        if tiles and survey.running:
            return survey.part + (view.stats.fraction / tiles if view.training_live else 0.0)
        return view.stats.fraction

    def _train(self, view) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui import studio as S
        st, survey, setup = self.st, self.ws.survey, self.st._setup
        is_survey = self._is_survey()
        tiles = (survey.engine.result.get("tiles") or []) if is_survey else []
        if self._states[TRAIN] == RUNNING:
            if survey is not None and survey.running and survey.detail:
                fraction = self._train_fraction(view)
                st._colored(S.TEXT, survey.detail[:1].upper() + survey.detail[1:])
                self._bar(fraction, f"all tiles: {fraction * 100:.0f}%", S.ACCENT)
                imgui.spacing()
            if view.training_live:
                st._training_live(view)
            else:
                st._dim(view.activity.caption() if view.activity.active else
                        "Saving the model..." if survey is not None and survey.splats
                        and not survey.detail else "Preparing...")
                if survey is not None and survey.detail.startswith("preparing"):
                    if st._button(S._label(self._icon("STOP"), "Stop")):
                        self._request("survey_stop")
            return
        if self._states[TRAIN] == TODO:
            st._dim("Align the photos first.")
        if setup is not None:
            if not is_survey:
                st._setting_row(view, SETTINGS_MAP[SCENE_SIZE], compact=True)
                st._dim(SCENE_SIZE_NOTES.get(str(setup.get(SCENE_SIZE)), ""))
            st._setting_row(view, SETTINGS_MAP["preset"], compact=True)
            note = PRESET_NOTES.get(str(setup.get("preset")), "")
            if note:
                st._dim(note)
            for key in ("iters", "max_splats"):
                st._setting_row(view, SETTINGS_MAP[key], compact=True)
            if tiles:
                st._dim(f"{len(tiles)} tiles of up to {max(t['photos'] for t in tiles)} photos, "
                        "trained one after another and sized to their photos. Largest tile shown.")
            elif setup.scale_summary():
                st._dim(setup.scale_summary())
        if survey is not None and survey.failed and survey.step in ("training", "refining"):
            st._colored(S.AMBER if "stopped" in survey.failed else S.RED,
                        f"Stopped: {survey.failed}")
        if view.training_error:
            st._colored(S.RED, f"{S.ICON.CIRCLE_XMARK}  {view.training_error}")
        imgui.spacing()
        done = self._states[TRAIN] == DONE
        if done:
            text = "Discard and train again" if view.unexported and not is_survey else "Train again"
            if st._button(S._label(self._icon("ARROWS_ROTATE"), text),
                          enabled=self._can_train(view)):
                self._start_train(view)
        elif st._primary_button(S._label(self._icon("PLAY"), "Train model"),
                                enabled=self._can_train(view), color=S.GREEN):
            self._start_train(view)
        if view.has_result:
            st._result_body(view)

    def _can_ortho(self, view) -> bool:
        if not self._idle(view) or self.ws.survey_pending[0]:
            return False
        return self.ws.survey.trained if self._is_survey() else view.has_result

    def _start_ortho(self, view) -> None:
        self._request("survey_ortho" if self._is_survey() else "export_ortho")

    def _ortho(self, view) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui import studio as S
        st, survey, o = self.st, self.ws.survey, self.ws.products
        is_survey = self._is_survey()
        if self._states[ORTHO] == RUNNING:
            st._dim(view.activity.caption() if view.activity.active else "Preparing...")
            self._bar(view.activity.fraction or 0.0, "", S.AMBER)
            return
        if self._states[ORTHO] == TODO:
            st._dim("Train the model first.")
        st._dim("A map-accurate picture from above and its heights (DSM), saved as GeoTIFFs.")
        if not is_survey:
            imgui.set_next_item_width(-1)
            _, o.ortho_max_px = imgui.slider_int("##omax", o.ortho_max_px, 1000, 30000,
                                                 "%d px longest side")
            _, o.ortho_dem = imgui.checkbox("Heights (DSM)", o.ortho_dem)
        if survey is not None and survey.failed and survey.step == "orthophoto":
            st._colored(S.RED, f"Stopped: {survey.failed}")
        done = self._states[ORTHO] == DONE
        for path in survey.ortho if done else []:
            imgui.text_unformatted(f"{self._icon('FILE_IMAGE')}  {Path(path).name}")
            self._tip(path)
        imgui.spacing()
        if done:
            if st._button(S._label(self._icon("FOLDER_OPEN"), "Show in folder")):
                self._request("survey_reveal")
            if st._button(S._label(self._icon("ARROWS_ROTATE"), "Create again"),
                          enabled=self._can_ortho(view)):
                self._start_ortho(view)
        elif st._primary_button(S._label(self._icon("MAP"), "Create orthophoto + DSM"),
                                enabled=self._can_ortho(view), color=S.GREEN):
            self._start_ortho(view)
