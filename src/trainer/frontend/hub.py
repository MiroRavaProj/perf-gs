# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Interactive session lifecycle around a reusable training application."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

from trainer.backend.render import stbn_table
from trainer.data.colmap import ColmapDataset, _find_sparse_dir, load_colmap
from trainer.frontend.profiling.profiler import apply_profile_session_overrides
from trainer.frontend.reporting.error_log import report_exception
from trainer.frontend.scene import holdout_split, split_camera_sets
from trainer.frontend.viewer.session import (
    Confirm, DatasetInfo, ERROR, KIND_COLMAP, KIND_IMAGES, OK,
    Session, ToolsState, WARN, format_duration,
)
from trainer.frontend.viewer.viewer_control import ViewerSession

if TYPE_CHECKING:
    from trainer.frontend.app import TrainingApplication


def _progress_relay(state: Session, parser):
    """Relay subprocess lines to the session log and, via ``parser``, to the progress bar."""
    def relay(line: str) -> None:
        state.log(line)
        parsed = parser.feed(line)
        if parsed is not None:
            state.set_progress(parsed.label, parsed.fraction)
    return relay


def _linux_dialog(cmd: list[str]) -> Path | None:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        chosen = proc.stdout.strip()
        return Path(chosen) if chosen else None
    stderr = proc.stderr.strip()
    if proc.returncode == 1 and "cannot open display" not in stderr.lower():
        return None
    raise RuntimeError(stderr or f"{cmd[0]} exited {proc.returncode}")


def _call_platform_dialog(call: Callable[[], Path | None],
                          linux_candidates: Sequence[list[str]]) -> Path | None:
    try:
        return call()
    except RuntimeError as error:
        if not sys.platform.startswith("linux") or "unimplemented" not in str(error).lower():
            raise
    for cmd in linux_candidates:
        if exe := shutil.which(cmd[0]):
            return _linux_dialog([exe, *cmd[1:]])
    raise RuntimeError("No native Linux file dialog helper (zenity or kdialog) found")


def _choose_folder_dialog(platform) -> Path | None:
    return _call_platform_dialog(platform.choose_folder_dialog, (
        ["zenity", "--file-selection", "--directory", "--title=Open dataset folder"],
        ["kdialog", "--getexistingdirectory", str(Path.home()), "--title", "Open dataset folder"],
    ))


def _save_ply_dialog(platform, filters) -> Path | None:
    return _call_platform_dialog(lambda: platform.save_file_dialog(filters), (
        ["zenity", "--file-selection", "--save", "--confirm-overwrite",
         "--filename=output.ply", "--file-filter=Gaussian model | *.ply", "--title=Export PLY"],
        ["kdialog", "--getsavefilename", str(Path.cwd() / "output.ply"),
         "*.ply | Gaussian model (*.ply)", "--title", "Export PLY"],
    ))


def _reveal_folder(folder: Path) -> None:
    """Open ``folder`` in the platform's file manager (user-initiated, local only)."""
    if sys.platform == "win32":
        os.startfile(str(folder))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)], start_new_session=True)
    else:
        opener = shutil.which("xdg-open")
        if opener is None:
            raise OSError("xdg-open is not available")
        subprocess.Popen([opener, str(folder)], start_new_session=True)

@dataclass
class _RefineRun:
    """A detail-refinement pass queued by the panel (see :mod:`trainer.frontend.refine`)."""

    seed: dict
    cameras: tuple[int, ...] | None
    overrides: dict
    label: str
    backup: str
    job: "_RefineJob | None" = None
    chunk_no: int = 0


@dataclass
class _RefineJob:
    """A refinement tiled to fit in memory: the passes share the original model."""

    original: dict
    grid: object
    chunks: list
    backup: str
    opts: object
    wanted: int
    base: dict
    total_photos: int
    done: list = field(default_factory=list)


def _upright(up) -> "np.ndarray":
    """Rows: two horizontal axes and ``up`` (for :func:`trainer.frontend.refine.scene_region`)."""
    up = np.asarray(up, dtype=np.float64)
    up = up / max(1e-12, float(np.linalg.norm(up)))
    a = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    return np.stack([a, np.cross(up, a), up])


def _pipeline_model(pipe) -> dict:
    """A training pipeline's splats as a load_ply-style dict."""
    from trainer.data.ply import gaussians_to_snapshot
    with pipe.runtime.queue_scope():
        pipe.runtime.wait_for_idle()
        g = pipe.primitives.read()
        n = len(g)
        rest = pipe.primitives.read_features_rest(n) if pipe.buffers.sh_enabled else None
        config = pipe.rasterizer.config
        f3d = (pipe.buffers.primitive.filter_3d.to_numpy().view(np.float32)[:n].copy()
               if config.mip_enabled else None)
    data = gaussians_to_snapshot(g, rest)
    data["filter_3d"] = f3d
    if f3d is not None:
        data["mip_kernel_size"] = float(config.kernel_size)
    data["active_sh_degree"] = int(pipe.active_sh_degree)
    data["natural_vignetting"] = float(pipe.rasterizer.natural_vignetting)
    return data


class TrainingHub:
    extension_type = None

    def __init__(self, app: TrainingApplication) -> None:
        self.app = app
        self.extension = None
        self._pending_drop: str | None = None
        self._scene_cache: tuple[tuple, ColmapDataset] | None = None
        # NVIDIA's STBN masks carry their own license, so they download only after the user accepts it.
        self._stbn_accepted = False
        from trainer.frontend.project_hub import ProjectController
        self.projects = ProjectController(self)
        self._refine_pending: _RefineRun | None = None
        self._refine_next: _RefineRun | None = None
        from trainer.frontend.products_hub import ProductsController
        self.products = ProductsController(self)
        from trainer.frontend.survey_hub import SurveyController
        self.survey = SurveyController(self)
        self._setup = None

    def _colmap_key(self, scene_dir, dataset):
        args = self.app.args
        path = Path(scene_dir).resolve()
        sparse, fmt = _find_sparse_dir(path)
        sources = {path / "images", path / f"images_{dataset.downsample}"}
        if args.downsample is None:
            sources.update((path / "images_2", path / "poses_bounds.npy"))
        photos = dataset.image_dir
        if photos.is_dir() and photos.name != "images" and (args.width is None or args.height is None):
            sample = min((p for p in photos.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")), default=None)
            if sample is not None:
                sources.add(sample)
        if sparse is not None:
            suffix = "txt" if fmt == "text" else "bin"
            sources.update(sparse / f"{name}.{suffix}" for name in ("cameras", "images", "points3D"))
        stamps = []
        for source in sorted(sources):
            if source.exists():
                stat = source.stat()
                stamps.append((source, stat.st_size, stat.st_mtime_ns))
        return path, args.width, args.height, args.downsample, args.init_opacity, tuple(stamps)

    def _cached_colmap(self, scene_dir: str) -> ColmapDataset | None:
        if self._scene_cache is not None:
            try:
                if self._scene_cache[0] == self._colmap_key(scene_dir, self._scene_cache[1]):
                    return self._scene_cache[1]
            except OSError:
                pass  # A moved or concurrently reconstructed dataset must go through the loader.
        return None

    def run(self) -> None:
        """Run the interactive hub until the window closes; a session outlives its runs.
        The viewer and this loop communicate only through ``session.state``: the panel posts
        one-shot commands, this loop consumes them and publishes phase/progress/log back."""
        from trainer.frontend.reconstruction import ReconTools
        from trainer.frontend.settings import TrainingSetup

        self.app.args.no_viewer = False  # the hub is the viewer
        self.app.profiling_enabled = apply_profile_session_overrides(self.app.args)
        self.app._create_device()

        # Seeded from the CLI args; the panel edits it and it is applied back on Train.
        setup = TrainingSetup.from_args(self.app.args)
        self.app.viewer = ViewerSession.create_hub(
            device=self.app.device,
            width=self.app.args.width or 960,
            height=self.app.args.height or 540,
            fovy=getattr(self.app.args, "fovy", 45.0),
            gpu_lock=self.app.gpu_lock,
            sh_degree=self.app.args.sh_degree,
            mip_enabled=self.app.args.mip_splatting,
            mip_kernel_size=(self.app.args.mip_kernel_size if self.app.args.mip_splatting else 0.3),
            setup=setup,
        )
        if self.app.error_log is not None:
            self.app.error_log.attach(self.app.viewer.state)
        if self.extension_type is not None:
            self.extension = self.app._viewer._viewer.extension = self.extension_type(self)

        state = self.app._viewer.state
        state.set_recon_cuda(self.app.args.recon_cuda)
        tools = ReconTools(colmap_bin=self.app.args.colmap_bin,
                           glomap_bin=self.app.args.glomap_bin,
                           recon_cuda=self.app.args.recon_cuda)
        state.tools(ToolsState.READY if tools.is_ready() else ToolsState.MISSING)

        def serve() -> None:
            self.projects.autosave.start()
            try:
                serve_scenes()
            finally:
                self.projects.autosave.stop()

        def serve_scenes() -> None:
            self._setup = setup
            if self.app.args.survey or self.app.args.survey_out:
                self._run_survey(self.app.args.survey,
                                 Path(self.app.args.survey_out) if self.app.args.survey_out else None,
                                 self.app.args.survey_steps)
            elif self.app.args.scene:
                self._hub_dropped(str(self.app.args.scene))
            elif self.extension is None:
                state.notify("Open or drop a dataset folder", OK)
            print("[hub] viewer ready.")

            while True:
                scene_dir = self._hub_choose_scene(tools)
                if scene_dir is None:
                    print("[hub] window closed; exiting.")
                    return
                refine, self._refine_pending = self._refine_pending, None
                self._hub_train_scene(scene_dir, setup, refine=refine)
                while self._refine_next is not None:
                    refine, self._refine_next = self._refine_next, None
                    self._hub_train_scene(scene_dir, setup, refine=refine)

        self.app.run_with_viewer(serve)

    def _hub_choose_scene(self, tools) -> "str | None":
        """Service panel requests until a scene is ready; ``None`` once the window closes.
        Every branch publishes a state transition so the UI reacts on the same frame."""
        state = self.app._viewer.state
        while self.app._viewer.is_alive():
            dropped = state.take_dropped()
            if dropped and not (self.extension and self.extension.dropped([dropped])):
                self._hub_dropped(dropped)

            command = state.take_command()
            if self.extension is not None:
                command = self.extension.serve(command)
            if command in ("confirm", "confirm_alt"):
                command = state.take_confirm(accept=True,
                                             alt=command == "confirm_alt")
                if command == "export_then_load":
                    if self._hub_export_ply():
                        command = "load_dropped"
                    else:
                        self._pending_drop = None
                        command = None
                elif command == "open_confirmed":
                    self.projects.open_pending()
                    command = None
                elif command in ("download_stbn_then_train", "download_stbn_then_restart"):
                    self._stbn_accepted = True
                    command = command.removeprefix("download_stbn_then_")
            elif command == "cancel":
                state.take_confirm(accept=False)
                self._pending_drop = None
                state.notify("Cancelled", OK)
                command = None

            if command == "save_project":
                self.projects.save()
            elif command == "save_project_as":
                self.projects.save(as_new=True)
            elif command == "open_project":
                self.projects.ask_open()
            elif command and command.startswith("open_recent:"):
                self.projects.ask_open(Path(command.split(":", 1)[1]))
            elif command == "export_measurements":
                self.projects.export_measurements()
            elif command == "export_ortho":
                self.products.export_ortho()
            elif command == "export_video":
                self.products.export_video()
            elif command == "quality_check":
                self.products.quality_check()
            elif command == "compare_open":
                self.products.compare_open()
            elif command == "compare_before_refine":
                self.products.compare_before_refine()
            elif command == "compare_close":
                self.products.compare_close()
            elif command == "install_tools":
                self._hub_setup_tools(tools)
            elif command == "reconstruct":
                self._hub_reconstruct(tools)
            elif command == "export":
                self._hub_export_ply()
            elif command == "reveal":
                self._hub_reveal_export()
            elif command == "configure_next_run" and state.snapshot().can_restart_training:
                scene = self._cached_colmap(state.scene_dir)
                if scene is None:
                    self._hub_preview_scene(state.scene_dir)
                    scene = self._cached_colmap(state.scene_dir)
                else:
                    self.app.viewer.preview_points(scene.initial_points)
                state.show_next_run_setup(scene is not None)
            elif command == "back_to_result" and state.snapshot().next_run_setup:
                self._show_result()
                state.show_next_run_setup(False)
            elif command in ("browse", "new_dataset"):
                from slangpy import platform
                call_ui = self.app._viewer.call_on_main_thread
                try:
                    folder = call_ui(lambda: _choose_folder_dialog(platform))
                except (AttributeError, OSError, RuntimeError):
                    state.notify("Folder picker unavailable. Drop a dataset folder onto the window.", WARN)
                else:
                    if folder:
                        self._hub_dropped(str(folder))
            elif command == "survey":
                self._survey_pick()
            elif command and command.startswith("survey_add_paths:"):
                self.survey.add_pending([Path(p) for p in command.split(":", 1)[1].split("|") if p])
            elif command and command.startswith("survey_remove:"):
                self.survey.remove_pending(int(command.split(":", 1)[1]))
            elif command == "survey_cancel":
                self.survey.clear_pending()
            elif command == "survey_align" and self.survey.pending:
                out = self.survey.out_for(self.survey.pending)
                folders = self.survey.take_pending()
                self._align_folders(folders, out)
            elif command == "survey_align_dataset" and state.snapshot().dataset.path:
                folders = [Path(state.snapshot().dataset.path)]
                self._align_folders(folders, self.survey.out_for(folders))
            elif command == "survey_again":
                self.survey.align_again()
            elif command == "survey_reveal" and self.survey.out is not None:
                ortho = self.survey.out / "ortho"
                try:
                    _reveal_folder(ortho if ortho.is_dir() else self.survey.out)
                except (AttributeError, OSError):
                    state.notify("Could not open the folder", ERROR)
            elif command in ("survey_train", "survey_ortho") and self.survey.out is not None:
                if command == "survey_ortho" or self._hub_ensure_stbn(self._setup):
                    self._run_survey(None, self.survey.out, (command.split("_")[1],))
            elif command == "load_dropped":
                self._hub_load_pending_drop()
            elif command == "refine_details" and self.survey.trained_here():
                if self._hub_ensure_stbn(self._setup):
                    self._run_survey(None, self.survey.out, ("refine",))
            elif command == "refine_details":
                scene = self._hub_request_refine()
                if scene is not None:
                    return scene
            elif command in ("train", "restart"):
                scene = self._hub_request_training(restart=command == "restart")
                if scene is not None and not self._retrain_survey(scene):
                    return scene
            time.sleep(0.05)
        return None

    def _retrain_survey(self, scene_dir: str) -> bool:
        """Whether ``scene_dir`` was a survey's scene, trained again through its tiles."""
        try:
            return self.survey.train_scene(scene_dir, self._setup)
        except Exception as error:                     # noqa: BLE001
            self._hub_run_failed("the survey", error)
            return True

    def _survey_pick(self) -> None:
        """Add photo folders to the survey's list: several at once where the platform's picker
        allows it (Ctrl/Shift-click), else one."""
        from slangpy import platform

        from trainer.frontend.folder_dialog import choose_folders
        state = self.app._viewer.state
        call_ui = self.app._viewer.call_on_main_thread
        try:
            folders = call_ui(choose_folders)
            if folders is None:
                folder = call_ui(lambda: _choose_folder_dialog(platform))
                folders = [Path(folder)] if folder else []
        except (AttributeError, OSError, RuntimeError) as error:
            state.notify("Folder picker unavailable: drop the photo folders onto the window", WARN)
            state.log(f"[survey] folder picker failed: {error}")
            return
        self.survey.add_pending(folders)

    def _align_folders(self, folders: list[Path], out: Path) -> None:
        self._run_survey(folders, out, ("align",))
        status = self.survey.status
        if status is not None and status.failed:
            self.survey.add_pending(folders)

    def _run_survey(self, folders: list[Path] | None, out: Path | None, steps) -> None:
        from trainer.frontend.survey_hub import default_out
        folders = [Path(f) for f in folders or []]
        if out is None and folders:
            out = default_out(folders)
        if not folders and "align" in steps:
            self.app._viewer.state.notify("Aligning needs the photo folders (--survey)", WARN)
            return
        try:
            self.survey.run(folders, out, self._setup, steps)
        except Exception as error:                     # noqa: BLE001
            self._hub_run_failed("the survey", error)

    def _hub_dropped(self, path: str) -> None:
        """Load a dropped folder, asking first if it would replace an existing result."""
        state = self.app._viewer.state
        if Path(path).suffix.lower() in (".perfgs", ".ply") and Path(path).is_file():
            self.projects.ask_open(Path(path))
            return
        from trainer.frontend.survey_hub import project_path, survey_folder
        out = survey_folder(path)
        if out is not None and Path(path) == out:
            if project_path(out).is_file():
                self.projects.ask_open(project_path(out))
            elif self.survey.attach(out):
                self._hub_load_dataset(self.survey.engine.result["scene"])
                self.survey.attach(out)
            return
        if state.snapshot().has_result:
            self._pending_drop = path
            if not state.snapshot().unexported:
                self._hub_load_pending_drop()
                return
            state.ask(Confirm(
                key="dataset", title="Save the current model?",
                body=f"Opening {Path(path).name} will replace the model in memory.",
                command="export_then_load", confirm_label="Export and open",
                alt_label="Open without saving", alt_command="load_dropped"))
            return
        self._hub_load_dataset(path)

    def _hub_load_pending_drop(self) -> None:
        """The confirmed half of :meth:`_hub_dropped`."""
        path, self._pending_drop = self._pending_drop, None
        if path is None:
            return
        self._hub_clear_session(notify=False)
        self._hub_load_dataset(path)

    def _hub_load_dataset(self, path: str) -> None:
        """INSPECTING -> detected -> (LOADING) -> READY / ERROR."""
        from trainer.frontend.reconstruction import classify_dataset

        self._scene_cache = None
        self.survey.left_for(path)
        state = self.app._viewer.state
        state.dataset_inspecting(path)
        state.log(f"dropped {path}")
        kind = classify_dataset(path)
        state.dataset_detected(kind, scene_dir=path if kind == KIND_COLMAP else "")
        state.log(f"detected: {kind}")
        if kind == KIND_COLMAP:
            self._hub_preview_scene(path)
            return
        if kind == KIND_IMAGES:
            state.dataset_ready(DatasetInfo(path=path, kind=kind))
            state.notify("Image folder loaded - reconstruct it to train", OK)
            return
        state.dataset_failed("No images and no sparse model here. A dataset is a "
                             "folder of images, or one with sparse/ + images/.")
        state.notify("Could not load dataset", ERROR)

    def _hub_request_training(self, *, restart: bool = False) -> "str | None":
        """Only the restart action can replace a result. Both paths check the STBN license."""
        state = self.app._viewer.state
        snap = state.snapshot()
        if not snap.trainable:
            state.notify("No trainable scene yet", WARN)
            return None
        if not (snap.can_restart_training if restart else snap.can_start_training):
            return None
        if not self._stbn_accepted and self._stbn_download_needed(state.setup):
            state.ask(Confirm(
                key="training", title="This run needs NVIDIA's STBN masks",
                body="About 30 MB from github.com/NVIDIA-RTX/STBN, licensed for non-commercial "
                     "research only. Balanced and Quality don't use them.",
                command="download_stbn_then_restart" if restart else "download_stbn_then_train",
                confirm_label="Download and train"))
            return None
        return state.scene_dir

    def _hub_train_scene(self, scene_dir: str, setup, refine=None) -> None:
        """Build and train one run on ``scene_dir``, feeding the running viewer.
        Setup runs with rendering suspended (queue races); a failure leaves the hub usable.
        ``refine`` (a :class:`_RefineRun`) continues the finished model on sharper photos."""
        import contextlib
        with contextlib.ExitStack() as stack:
            if refine is not None:
                stack.callback(self._end_refine)
            self._train_scene(scene_dir, setup, refine, stack)

    def _end_refine(self) -> None:
        self.app.refine_seed = None
        self.app.refine_cameras = None

    def _train_scene(self, scene_dir: str, setup, refine, stack) -> None:
        state = self.app._viewer.state
        print(f"[hub] training on {scene_dir}")
        started = time.perf_counter()
        # Keep the previous model available if a required download fails.
        if not self._hub_ensure_stbn(setup):
            return
        state.reset_for_new_run()
        state.training_initializing(refine.overrides["iters"] if refine is not None
                                    else setup.get("iters"))
        state.begin_activity("Loading sharper photos for detail refinement" if refine is not None
                             else "Preparing training images and GPU buffers")
        self.app.viewer.clear_stop_request()
        state.log(f"preparing training on {scene_dir}")
        try:
            self.app.viewer.suspend_rendering()
            try:
                self.app._begin_repeat_run()
                # The panel's settings must become the run's args before anything reads them.
                self._apply_hub_setup(setup)
                if refine is not None:
                    from trainer.frontend.refine import overridden
                    stack.enter_context(overridden(self.app.args, refine.overrides))
                    self.app.refine_seed, self.app.refine_cameras = refine.seed, refine.cameras
                    self._reconfigure_viewer_model()
                    state.log(f"[refine] {refine.label}")
            finally:
                self.app.viewer.resume_rendering()
            self.app.prepare_scene_data(scene_dir, self._cached_colmap(scene_dir))
            self.app.viewer.suspend_rendering()
            try:
                self.app.prepare_gpu()
            finally:
                self.app.viewer.resume_rendering()
        except Exception as error:                     # noqa: BLE001
            self._hub_run_failed("building the run", error)
            return

        self.app.viewer.attach_scene(self.app._sceneContext.camera_sets())
        self.app.viewer.push_snapshot(self.app._pipeline)  # show the initial gaussians
        state.log(f"Ready to train after {time.perf_counter() - started:.2f} s of setup")
        try:
            summary = self.app.run_training_and_post(hold_viewer=False)
        except Exception as error:                     # noqa: BLE001
            self._hub_run_failed("training", error)
            return
        if summary is None:
            return
        stopped = self.app.viewer.stop_requested()
        if refine is not None and refine.job is not None:
            self.products.last_refine_backup = refine.backup
            try:
                self._refine_chunk_finished(refine, stopped)
            except Exception as error:                 # noqa: BLE001
                self._hub_run_failed("finishing a refinement tile", error)
            return
        self.projects.trained()
        if refine is not None:
            state.log(f"[refine] done; the model before refinement is kept at {refine.backup}")
            self.products.last_refine_backup = refine.backup
        self.products.optimize_lod()
        auto_export = self.app.paths.root / "output.ply"
        self._release_saved_run()
        if (self.app.args.save_ply or self.app.args.compute_final_metrics) and auto_export.is_file():
            state.result_exported(str(auto_export.resolve()), auto_export.stat().st_size / 1024**2)
        what = "Detail refinement" if refine is not None else "Training"
        state.notify(f"{what} stopped at iteration {summary.iterations:,}" if stopped
                     else f"{what} complete in "
                          f"{format_duration(summary.wall_s)}", OK)
        state.log("Training finished")

    def _show_result(self) -> None:
        """Display the finished model again: from the trainer, or from its saved file once
        the training buffers were released."""
        if self.app.pipeline is not None:
            self.app.viewer.push_snapshot(self.app._pipeline)
        elif self.projects.model_file:
            self.projects._show_model_file(Path(self.projects.model_file), announce=False)

    def _release_saved_run(self) -> None:
        """Free the finished run's training buffers once its model is saved to the project.

        The viewer holds its own copy, and Export / refine / save read the saved .ply, so
        keeping the trainer alive only took the VRAM the viewer needs for large models."""
        self.projects.autosave.wait_model()
        model = self.projects.model_file
        if self.projects.model_live or not model or not Path(model).is_file():
            return
        self.app.viewer.suspend_rendering()
        try:
            self.app._release_run_resources()
        finally:
            self.app.viewer.resume_rendering()
        self.app._viewer.state.log("[hub] training buffers released; the model is read from "
                                   f"{Path(model).name}")

    def _hub_request_refine(self) -> "str | None":
        """Check a refinement can run, prepare its seed and plan; the scene dir, or None.

        A refinement that would not fit in RAM / VRAM in one pass is tiled
        (:func:`trainer.frontend.refine.plan_chunks`): the tiles train one after another and
        are stitched into one model at the end (:meth:`_refine_chunk_finished`)."""
        from trainer.frontend.refine import (
            RefineOptions,
            Region,
            box_samples,
            cameras_seeing_box,
            fit_downsample,
            photo_cap,
            plan_chunks,
            scene_region,
            target_downsample,
        )
        state = self.app._viewer.state
        snap = state.snapshot()
        ws = self.projects.workspace
        opts: RefineOptions = getattr(ws, "refine", None) or RefineOptions()
        if snap.training_live:
            state.notify("Wait for training to finish before refining", WARN)
            return None
        if not snap.has_result or not state.scene_dir:
            state.notify("Refining needs a trained model and its dataset", WARN)
            return None
        if self.projects.model_shift is not None:
            state.notify("This model is not in the dataset's frame; train it here first", WARN)
            return None
        dataset = self._cached_colmap(state.scene_dir)
        if dataset is None:
            self._hub_preview_scene(state.scene_dir)
            dataset = self._cached_colmap(state.scene_dir)
        if dataset is None:
            state.notify("The dataset could not be loaded", ERROR)
            return None
        cameras = [img.camera for img in dataset.images]
        up = ws.vertical() if ws is not None else np.array([0.0, 0.0, 1.0])
        selection = None
        if opts.region == "box":
            if ws is None or not ws.clip.enabled:
                state.notify("Turn on the region around the area to refine", WARN)
                return None
            pts = box_samples(ws.clip.center, ws.clip.axes(up), ws.clip.half)
            selection = cameras_seeing_box(cameras, range(len(cameras)), pts)
            if not selection:
                state.notify("No photo sees the region", WARN)
                return None
        state.begin_activity("Reading the trained model")
        try:
            seed, backup = self._refine_seed()
        except Exception as error:                     # noqa: BLE001
            state.end_activity()
            state.notify("Could not read the model to refine", ERROR)
            report_exception("[refine] seed failed", error, state)
            return None
        ctx = self.app.scene_context
        current = int(ctx.colmapScene.downsample if ctx is not None else dataset.downsample)
        width, height = ((ctx.width, ctx.height) if ctx is not None
                         else dataset.images[0].camera.image_size)
        n_images = len(selection) if selection is not None else len(cameras)
        wanted = target_downsample(current, opts.resolution)
        from trainer.frontend.app import host_memory_bytes
        ram = host_memory_bytes()
        base = dict(current=current, width=width, height=height, ram=ram)

        if opts.chunks == "auto":
            state.begin_activity("Planning the refinement")
            cap = photo_cap(width, height, current / wanted, ram)
            splat_cap = self._refine_splat_cap(seed, wanted, current, width, height)
            seed_cap = None if splat_cap is None else int(splat_cap / max(1.0, opts.growth))
            too_big = n_images > cap or (seed_cap is not None and len(seed["means"]) > seed_cap)
            if too_big:
                region = (Region(np.asarray(ws.clip.center, dtype=np.float64), ws.clip.axes(up),
                                 np.asarray(ws.clip.half, dtype=np.float64))
                          if opts.region == "box" else scene_region(seed["means"], _upright(up)))
                grid, chunks = plan_chunks(region, seed["means"], cameras, range(len(cameras)),
                                           photo_cap=cap, splat_cap=seed_cap)
                if len(chunks) > 1:
                    state.end_activity()
                    job = _RefineJob(original=seed, grid=grid, chunks=chunks, backup=str(backup),
                                     opts=opts, wanted=wanted, base=base, total_photos=n_images)
                    self._refine_pending = self._chunk_run(job, 0)
                    state.notify(f"Refining details in {len(chunks)} tiles: {opts.label()}", OK)
                    state.log(f"[refine] {len(chunks)} tiles ({grid.na}x{grid.nb} grid): "
                              f"at most {cap} photos and "
                              + (f"{seed_cap:,} splats" if seed_cap else "any splat count")
                              + " per tile fit in memory")
                    return state.scene_dir
        state.end_activity()
        ds, note = fit_downsample(wanted, current, n_images, width, height, ram)
        if note:
            state.notify(note, WARN)
        overrides = self._refine_overrides(opts, seed, ds, n_images, base)
        label = (f"{opts.label()}: photos at 1/{ds} (training used 1/{current}), "
                 f"{n_images} photos, up to {overrides['max_splats']:,} splats")
        self._refine_pending = _RefineRun(seed=seed, cameras=tuple(selection) if selection else None,
                                          overrides=overrides, label=label, backup=str(backup))
        state.notify(f"Refining details: {opts.label()}", OK)
        return state.scene_dir

    def _refine_overrides(self, opts, seed: dict, ds: int, n_images: int, base: dict) -> dict:
        from trainer.frontend.refine import refine_overrides
        overrides = refine_overrides(opts, current_splats=len(seed["means"]), downsample=ds,
                                     max_capacity=max(self.app.args.max_splats,
                                                      int(len(seed["means"]) * opts.growth)))
        if getattr(self.app.args, "image_residency", "stream") == "gpu":
            from trainer.backend.memory.budget import available_bytes
            factor = base["current"] / ds
            target_bytes = n_images * base["width"] * base["height"] * factor * factor * 12
            avail = available_bytes(getattr(self.app.args, "vram_budget_gib", 0.0),
                                    self.app.device.info.adapter_name)
            if avail is not None and target_bytes > 0.4 * avail:
                overrides["image_residency"] = "stream"
        rest = seed.get("features_rest")
        if rest is not None and rest.size:
            overrides["sh_degree"] = int(round(((rest.shape[1] // 3) + 1) ** 0.5)) - 1
        else:
            overrides["sh_degree"] = 0
        return overrides

    def _refine_splat_cap(self, seed: dict, ds: int, current: int, width: int,
                          height: int) -> "int | None":
        """Most splats a refinement pass can train in the VRAM free once the finished run's
        buffers are released (None when the budget is unknown)."""
        try:
            from trainer.backend.memory import buffers
            from trainer.backend.memory.budget import available_bytes
            from trainer.backend.render.pipeline import estimate_pipeline_bytes
            free = available_bytes(getattr(self.app.args, "vram_budget_gib", 0.0),
                                   self.app.device.info.adapter_name)
            if free is None:
                return None
            pipe = self.app.pipeline
            if pipe is not None:
                free += buffers.estimate_allocation_bytes(
                    pipe.shared_data_module, viewer_only=False, **pipe._allocation_sizes())
            module = (pipe or self.app._viewer._viewer._pipeline).shared_data_module
            rest = seed.get("features_rest")
            degree = (int(round(((rest.shape[1] // 3) + 1) ** 0.5)) - 1
                      if rest is not None and rest.size else 0)
            factor = current / max(1, ds)
            w, h = int(width * factor), int(height * factor)
            one = estimate_pipeline_bytes(module, max_splats=1_000_000, width=w, height=h,
                                          sh_degree=degree)
            two = estimate_pipeline_bytes(module, max_splats=2_000_000, width=w, height=h,
                                          sh_degree=degree)
            per = max(1, two - one) / 1_000_000
            fixed = one - per * 1_000_000
            return max(100_000, int((0.85 * free - fixed) / per))
        except Exception as error:                     # noqa: BLE001 - plan without the cap
            print(f"[refine] VRAM estimate unavailable: {error}", flush=True)
            return None

    def _chunk_run(self, job: "_RefineJob", i: int) -> "_RefineRun":
        """The training pass of tile ``i`` of ``job``."""
        from trainer.frontend.refine import CHUNK_MARGIN, chunk_steps, fit_downsample, subset
        from dataclasses import replace as dc_replace
        chunk = job.chunks[i]
        mask = job.grid.in_tile(job.original["means"], chunk.index, CHUNK_MARGIN)
        seed = subset(job.original, mask)
        b = job.base
        ds, note = fit_downsample(job.wanted, b["current"], len(chunk.cameras), b["width"],
                                  b["height"], b["ram"])
        if note:
            print(f"[refine] tile {i + 1}: {note}", flush=True)
        opts = dc_replace(job.opts, steps=chunk_steps(job.opts.steps, len(chunk.cameras),
                                                      job.total_photos))
        overrides = self._refine_overrides(opts, seed, ds, len(chunk.cameras), b)
        label = (f"tile {i + 1} of {len(job.chunks)}: {len(chunk.cameras)} photos at 1/{ds}, "
                 f"{len(seed['means']):,} splats, {opts.steps:,} steps")
        return _RefineRun(seed=seed, cameras=chunk.cameras, overrides=overrides, label=label,
                          backup=job.backup, job=job, chunk_no=i)

    def _refine_chunk_finished(self, refine: "_RefineRun", stopped: bool) -> None:
        """Keep the finished tile's own splats; queue the next tile or stitch the result."""
        from trainer.frontend.refine import subset
        job, state = refine.job, self.app._viewer.state
        chunk = job.chunks[refine.chunk_no]
        self.app.viewer.suspend_rendering()
        try:
            data = _pipeline_model(self.app._pipeline)
        finally:
            self.app.viewer.resume_rendering()
        core = job.grid.tile_of(data["means"]) == chunk.index
        replaced = job.grid.tile_of(job.original["means"]) == chunk.index
        job.done.append((replaced, subset(data, core)))
        state.log(f"[refine] tile {refine.chunk_no + 1} of {len(job.chunks)} done: "
                  f"{int(replaced.sum()):,} -> {int(core.sum()):,} splats")
        nxt = refine.chunk_no + 1
        if nxt < len(job.chunks) and not stopped:
            self._refine_next = self._chunk_run(job, nxt)
            return
        self._refine_stitch(job, complete=nxt >= len(job.chunks))

    def _refine_stitch(self, job: "_RefineJob", *, complete: bool) -> None:
        """Merge the refined tiles into the original model and show it as a saved file."""
        from trainer.data.ply import write_snapshot_ply
        from trainer.frontend.refine import merge_models
        state = self.app._viewer.state
        state.begin_activity("Stitching the refined tiles")
        try:
            merged = merge_models(job.original, job.done)
            path = self.app.paths.root / "refined.ply"
            write_snapshot_ply(merged, path)
            origin = getattr(getattr(self.app.scene_context, "colmapScene", None), "origin", None)
            from trainer.backend.export import origin_sidecar
            if origin is not None and any(origin):
                import json
                origin_sidecar(path).write_text(json.dumps(
                    {"origin": [float(v) for v in origin],
                     "note": "add to every splat position to georeference"}))
        except Exception as error:                     # noqa: BLE001
            state.end_activity()
            state.notify("Stitching the refined tiles failed", ERROR)
            report_exception("[refine] stitch failed", error, state)
            return
        state.end_activity()
        self.app.viewer.suspend_rendering()
        try:
            self.app._release_run_resources()
        finally:
            self.app.viewer.resume_rendering()
        if self.projects._show_model_file(path):
            self.projects.model_live = False
        done = len(job.done)
        state.notify(f"Refined {done} of {len(job.chunks)} tiles"
                     + ("" if complete else " (stopped early: the rest is unchanged)"), OK)
        state.log(f"[refine] stitched {len(merged['means']):,} splats into {path}")

    def _refine_seed(self):
        """The model to refine as a load_ply dict, and where its pre-refinement copy lives."""
        from trainer.data.ply import load_ply, write_snapshot_ply
        if self.app.pipeline is not None:
            backup = self.app.paths.root / "before_refine.ply"
            data = _pipeline_model(self.app._pipeline)
            write_snapshot_ply(data, backup)
            data.pop("opacity_logits", None)
            return data, backup
        if self.projects.model_file:
            backup = Path(self.projects.model_file)
        else:
            raise FileNotFoundError("no trained model in memory or on disk")
        return load_ply(backup), backup

    def _stbn_download_needed(self, setup) -> bool:
        """Whether the run samples NVIDIA's STBN masks and they are not cached yet."""
        from trainer.frontend.stbn_download import is_valid_nvidia_volume

        args = self.app.args
        return (setup.get("stbn_pixel_fraction") < 1.0
                and args.stbn_source == stbn_table.SOURCE_NVIDIA and not args.stbn_file
                and not is_valid_nvidia_volume(stbn_table.nvidia_volume_path()))

    def _hub_ensure_stbn(self, setup) -> bool:
        """Download the accepted masks if needed. A failed download leaves the previous model available."""
        if not (self._stbn_accepted and self._stbn_download_needed(setup)):
            return True
        from trainer.frontend import stbn_download

        state = self.app._viewer.state
        state.training_initializing(setup.get("iters"))
        state.begin_activity("Downloading NVIDIA's STBN masks")
        try:
            stbn_download.download(log=state.log)
        except Exception as error:                     # noqa: BLE001
            self._hub_run_failed("downloading NVIDIA's STBN masks", error)
            return False
        return True

    def _hub_run_failed(self, what: str, error: Exception) -> None:
        """Report a failed hub run and leave the session usable."""
        state = self.app._viewer.state
        state.training_failed(f"{what}: {error}")
        state.notify(f"Training failed while {what}", ERROR)
        report_exception(f"[hub] {what} failed", error, state)

    def _scene_origin(self):
        scene = getattr(self.app, "_sceneContext", None)
        return getattr(getattr(scene, "colmapScene", None), "origin", None)

    def _hub_export_ply(self) -> bool:
        """Choose a destination before downloading the trained model from the GPU."""
        from slangpy import platform
        from trainer.backend.export import origin_sidecar, save_ply

        state = self.app._viewer.state
        from_file = self.app.pipeline is None and bool(self.projects.model_file)
        if self.app.pipeline is None and not from_file:
            state.result_failed("Nothing to export yet - train a scene first.")
            state.notify("Nothing to export", WARN)
            return False
        call_ui = self.app._viewer.call_on_main_thread
        try:
            filters = [platform.FileDialogFilter("Gaussian model", "*.ply")]
            path = call_ui(lambda: _save_ply_dialog(platform, filters))
        except (AttributeError, OSError, RuntimeError):
            path = self.app.paths.root / "output.ply"
            if path.exists():
                state.result_failed(f"Save dialog unavailable. A model already exists at {path}.")
                return False
        if not path:
            return False
        if path.suffix.lower() != ".ply":
            path = path.with_name(path.name + ".ply")
            if path.exists():
                state.result_failed(f"{path.name} already exists. Select that file to replace it.")
                return False
        state.begin_activity(f"Exporting {path.name}")
        state.log(f"exporting {path.name} …")
        # save_ply reads back the gaussian buffers, so the render thread must be off the queue.
        self.app.viewer.suspend_rendering()
        try:
            with TemporaryDirectory(dir=path.parent) as staging:
                pending = Path(staging) / path.name
                setup = getattr(state, "setup", None)
                cleanup = (bool(setup.get("export_cleanup")) if setup is not None
                           else bool(getattr(self.app.args, "export_cleanup", False)))
                ws = getattr(self.app._viewer, "workspace", None)
                crop = None
                if ws is not None and ws.clip.enabled and ws.clip.export_crop:
                    up = ws.vertical()
                    crop = lambda means: ws.clip.mask(means, up)     # noqa: E731
                if from_file:
                    removed = self.projects.export_saved_model(pending, cleanup=cleanup)
                else:
                    removed = save_ply(self.app._pipeline, pending, origin=self._scene_origin(),
                                       remove_floaters=cleanup, keep_mask=crop)
                if removed:
                    state.log(f"left {removed:,} splats out of the export")
                pending.replace(path)
                if origin_sidecar(pending).exists():
                    origin_sidecar(pending).replace(origin_sidecar(path))
                else:
                    origin_sidecar(path).unlink(missing_ok=True)
        except Exception as error:                     # noqa: BLE001
            state.result_failed(f"Could not write {path}: {error}")
            state.notify("Export failed", ERROR)
            report_exception("[hub] export failed", error, state)
            return False
        finally:
            self.app.viewer.resume_rendering()
        size_mb = path.stat().st_size / (1024 * 1024)
        state.result_exported(str(path.resolve()), size_mb)
        state.notify(f"Exported {path.name}", OK)
        state.log(f"exported {size_mb:,.1f} MB -> {path.resolve()}")
        print(f"[hub] exported {path.resolve()} ({size_mb:,.1f} MB)")
        return True

    def _hub_reveal_export(self) -> None:
        """Open the exported file's folder in the OS file manager."""
        state = self.app._viewer.state
        exported = state.snapshot().result.exported_path
        if not exported:
            return
        folder = Path(exported).parent
        try:
            _reveal_folder(folder)
        except (AttributeError, OSError) as error:
            state.result_failed(f"Could not open {folder}: {error}")
            state.notify("Could not open the folder", ERROR)
            report_exception("[hub] opening the export folder failed", error, state)

    def _hub_clear_session(self, *, notify: bool = True) -> None:
        """Forget the dataset and the finished run so the hub can start over.
        The window, device, installed tools and log survive."""
        self._scene_cache = None
        state = self.app._viewer.state
        self.app.viewer.suspend_rendering()
        try:
            self.app._release_run_resources()
        finally:
            self.app.viewer.resume_rendering()
        self.app.viewer.clear_view()
        self.projects.cleared()
        self.survey.detach()
        state.clear_session()
        if notify:
            state.notify("Session cleared", OK)
        state.log("session cleared - drag another dataset onto the window")
        print("[hub] session cleared")

    def _apply_hub_setup(self, setup) -> None:
        """Fold the panel's training setup into this run's args; call with rendering suspended.
        Also rebuilds the viewer's pipeline, whose SH buffers, Mip raster path and compiled
        shader specialization are fixed at construction."""
        state = self.app._viewer.state
        for change in setup.apply_to(self.app.args):
            state.log(f"[setup] {change}")
        self._reconfigure_viewer_model()

    def _reconfigure_viewer_model(self) -> None:
        self.app.viewer.reconfigure_model(
            sh_degree=self.app.args.sh_degree,
            mip_enabled=self.app.args.mip_splatting,
            mip_kernel_size=(self.app.args.mip_kernel_size
                             if self.app.args.mip_splatting else 0.3),
            slang_session=self.app.slang_session(),
        )

    def _hub_setup_tools(self, tools) -> None:
        """Download the colmap/glomap binaries, with a determinate bar."""
        from trainer.frontend.reconstruction.progress import setup_parser

        state = self.app._viewer.state
        state.tools(ToolsState.INSTALLING)
        # The panel's checkbox is the install-time build choice (see ReconTools).
        tools.recon_cuda = state.recon_cuda
        ready = tools.setup(progress=_progress_relay(state, setup_parser()))
        state.tools(ToolsState.READY if ready else ToolsState.MISSING)
        state.notify("Reconstruction tools ready" if ready
                     else "Tool install failed - see diagnostics",
                     OK if ready else ERROR)
        state.log("reconstruction tools ready" if ready
                  else "tool setup failed - see the log above")

    def _hub_reconstruct(self, tools) -> None:
        """Run images -> COLMAP for the dropped dataset, with a determinate bar."""
        from trainer.frontend.reconstruction import reconstruct
        from trainer.frontend.reconstruction.progress import reconstruction_parser

        state = self.app._viewer.state
        source = state.dataset_path
        if not source:
            state.notify("No dataset to reconstruct", WARN)
            return
        self._scene_cache = None
        state.dataset_reconstructing()
        out = Path(source) / "reconstruction"
        result = reconstruct(tools, source, out, matcher=state.matcher,
                             progress=_progress_relay(state, reconstruction_parser()))
        if result is None:
            state.dataset_failed("Reconstruction failed - see diagnostics for the "
                                 "COLMAP output.")
            state.notify("Reconstruction failed", ERROR)
            return
        state.dataset_detected(KIND_IMAGES, scene_dir=str(result))
        state.notify("Reconstruction complete", OK)
        state.log("reconstruction complete")
        self._hub_preview_scene(str(result))

    def _hub_preview_scene(self, scene_dir: str) -> None:
        """Show the dataset's SfM points before Train so a bad reconstruction is visible early.
        Best-effort: a scene the loader rejects leaves the hub usable."""
        self._scene_cache = None
        state = self.app._viewer.state
        state.dataset_loading("Reading the COLMAP model")
        state.log("loading the SfM point cloud …")
        started = time.time()
        # Suspend during the load too: the render thread holds the GIL and starves the parsers.
        self.app.viewer.suspend_rendering()
        try:
            dataset = load_colmap(
                scene_dir,
                width=self.app.args.width,
                height=self.app.args.height,
                downsample=self.app.args.downsample,
                init_opacity=self.app.args.init_opacity,
            )
            shown = self.app.viewer.preview_points(dataset.initial_points)
            self._scene_cache = self._colmap_key(scene_dir, dataset), dataset
            self.projects.scene_loaded(dataset)
        except Exception as error:                    # noqa: BLE001
            state.dataset_failed(str(error))
            state.notify("Could not load dataset", ERROR)
            report_exception(f"[hub] cannot preview this dataset: {scene_dir}", error, state)
            return
        finally:
            self.app.viewer.resume_rendering()

        # The run's split is fixed by --eval / --eval-holdout-stride, so the preview can show it already.
        args = self.app.args
        test, train = holdout_split(len(dataset.images), max(args.eval_holdout_stride, 1),
                                    bool(args.eval_holdout))
        self.app.viewer.attach_scene(split_camera_sets(dataset.images, test, train), snap=True)
        first = dataset.images[0].camera if dataset.images else None
        info = state.snapshot().dataset
        state.dataset_ready(DatasetInfo(
            path=info.path or scene_dir, kind=info.kind or KIND_COLMAP,
            images=len(dataset.images),
            width=int(getattr(first, "width", 0) or 0),
            height=int(getattr(first, "height", 0) or 0),
            points=int(shown), scene_dir=info.scene_dir or scene_dir))
        setup = getattr(state, "setup", None)
        hint = ""
        if setup is not None:
            from trainer.frontend.settings import LARGE, SCENE_SIZE, SceneScale
            scale = SceneScale(images=len(dataset.images), points=int(shown))
            setup.set_scene(scale)
            summary = setup.scale_summary()
            if summary:
                state.log(f"[preset] {summary}")
            if scale.large and setup.get(SCENE_SIZE) != LARGE:
                hint = " - large dataset: try Scene size > Large scene"
        state.result_initialized(int(shown))
        state.notify(f"{info.kind_label} loaded - {len(dataset.images)} images{hint}", OK)
        state.log(f"previewing {shown:,} SfM points from {len(dataset.images)} "
                  f"cameras - press Train to start")
        print(f"[hub] previewing {shown:,} initial points from {scene_dir} "
              f"({time.time() - started:.1f}s)")
