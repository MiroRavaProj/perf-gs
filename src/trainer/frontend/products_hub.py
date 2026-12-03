# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The hub's product commands: orthophoto / elevation export, tour video, per-photo quality
check and before/after comparison. They run on the hub thread (the window keeps drawing) and
render through the viewer (:mod:`trainer.frontend.viewer.exports`)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from trainer.frontend.reporting.error_log import report_exception
from trainer.frontend.viewer import exports as X
from trainer.frontend.viewer.session import ERROR, OK, WARN

if TYPE_CHECKING:
    from trainer.frontend.hub import TrainingHub


class ProductsController:
    def __init__(self, hub: TrainingHub) -> None:
        self.hub = hub
        self.last_refine_backup: str = ""

    # ---- plumbing ------------------------------------------------------------------------------

    @property
    def state(self):
        return self.hub.app._viewer.state

    @property
    def viewer(self):
        return self.hub.app._viewer._viewer

    @property
    def ws(self):
        return getattr(self.viewer, "workspace", None)

    def _ready(self, what: str) -> bool:
        snap = self.state.snapshot()
        if snap.training_live:
            self.state.notify(f"Wait for training to finish before {what}", WARN)
            return False
        if not getattr(self.viewer, "_has_data", False):
            self.state.notify(f"Nothing to render for {what}", WARN)
            return False
        return True

    def _progress(self, label: str, fraction: float) -> None:
        self.state.set_progress(label, fraction)

    # ---- orthophoto + DEM ----------------------------------------------------------------------

    def export_ortho(self) -> None:
        ws, state = self.ws, self.state
        if ws is None or not self._ready("exporting an orthophoto"):
            return
        path = self.hub.projects._ask_path("save", [("GeoTIFF + world file", "*.tif")])
        if path is None:
            return
        opts = ws.products
        pts = ws.points()
        if pts is None or len(pts) < 10:
            state.notify("The model has too few splats for an orthophoto", WARN)
            return
        frame = X.PlanFrame.of(ws.vertical(), ws.georef.georeferenced)
        extent = X.plan_extent(pts, frame, ws.clip)
        span = max(extent[1] - extent[0], extent[3] - extent[2])
        gsd = opts.ortho_gsd if opts.ortho_gsd > 0 else span / max(256, opts.ortho_max_px)
        gsd = max(gsd, span / 30000.0)                 # keep it below ~30k px a side
        started = time.time()
        state.begin_activity("Rendering the orthophoto", 0.0)
        try:
            ortho = X.render_orthophoto(
                lambda cam, w, h: self.viewer.render_image(cam, w, h, alpha=True),
                frame, extent, gsd, progress=self._progress)
            dem = (X.elevation_model(pts, frame, extent, gsd * opts.dem_factor, ws.clip)
                   if opts.ortho_dem else None)
            written = X.save_ortho_and_dem(path, ortho, dem, extent, gsd, gsd * opts.dem_factor,
                                           ws.georef.origin, ws.georef.georeferenced)
        except Exception as error:                 # noqa: BLE001
            state.end_activity()
            state.notify("Orthophoto export failed", ERROR)
            report_exception("[products] orthophoto failed", error, state)
            return
        state.end_activity()
        unit = "m" if ws.georef.georeferenced else "units"
        state.notify(f"Orthophoto {ortho.shape[1]}x{ortho.shape[0]} px at {gsd * ws.scale():.3g} "
                     f"{unit}/px saved", OK)
        state.log(f"[products] wrote {', '.join(p.name for p in written)} in "
                  f"{time.time() - started:.1f} s")

    # ---- tour video ------------------------------------------------------------------------------

    def export_video(self) -> None:
        ws, state = self.ws, self.state
        if ws is None or not self._ready("recording a video"):
            return
        if len(ws.views) < 2:
            state.notify("Save at least two views (B) to record a tour", WARN)
            return
        path = self.hub.projects._ask_path("save", [("MP4 video", "*.mp4")])
        if path is None:
            return
        opts = ws.products
        w, h = opts.video_size
        poses = X.tour_poses(ws.views, opts.video_fps, opts.video_fly_s, opts.video_hold_s)
        near, far = self.viewer._rig.clip_planes()
        state.begin_activity("Recording the tour video", 0.0)
        total = max(1, len(poses))

        def frames():
            for k, (eye, fwd, up, fovy) in enumerate(poses):
                cam = X.pose_camera(eye, fwd, up, fovy, w, h, near, far)
                self._progress(f"video frame {k + 1}/{total}", (k + 1) / total)
                yield self.viewer.render_image(cam, w, h)
        try:
            out = X.write_video(path, frames(), (w, h), opts.video_fps)
        except Exception as error:                 # noqa: BLE001
            state.end_activity()
            state.notify("Video export failed", ERROR)
            report_exception("[products] video failed", error, state)
            return
        state.end_activity()
        state.notify(f"Video saved: {out.name} ({total / opts.video_fps:.0f} s)", OK)

    # ---- per-photo quality ----------------------------------------------------------------------

    def quality_check(self) -> None:
        ws, state = self.ws, self.state
        if ws is None or not self._ready("checking photo quality"):
            return
        rig = self.viewer._rig
        cams, seen = [], set()
        for s in rig.sets:
            for name, cam in s.cameras:
                if name not in seen:
                    seen.add(name)
                    cams.append((name, cam))
        if not cams or not ws.image_dir:
            state.notify("The quality check needs the dataset's photos", WARN)
            return

        def load_photo(name: str, w: int, h: int):
            path = ws.photo_path(name)
            if path is None:
                return None
            from PIL import Image
            with Image.open(path) as im:
                im = im.convert("RGB").resize((w, h), Image.BILINEAR)
                return np.asarray(im, dtype=np.float32) / 255.0
        state.begin_activity("Comparing the model with every photo", 0.0)
        try:
            result = X.photo_quality(lambda c, w, h: self.viewer.render_image(c, w, h), cams,
                                     load_photo, max_size=ws.products.quality_px,
                                     progress=self._progress)
        except Exception as error:                 # noqa: BLE001
            state.end_activity()
            state.notify("Quality check failed", ERROR)
            report_exception("[products] quality check failed", error, state)
            return
        state.end_activity()
        ws.photo_quality = result
        ws.revision += 1
        if not result:
            state.notify("No photo could be compared (photos missing?)", WARN)
            return
        worst = sorted(result.items(), key=lambda kv: kv[1])[:3]
        state.notify(f"Quality: median {np.median(list(result.values())):.1f} dB; weakest "
                     + ", ".join(f"{n} {v:.1f}" for n, v in worst), OK)

    # ---- before / after ---------------------------------------------------------------------------

    def compare_open(self, path: Path | None = None) -> None:
        state = self.state
        if not self._ready("comparing models"):
            return
        if path is None:
            path = self.hub.projects._ask_path("open", [("Gaussian model", "*.ply")])
            if path is None:
                return
        path = Path(path)
        from trainer.data.ply import load_ply
        from trainer.frontend.project_hub import recentre_offset
        state.begin_activity(f"Loading {path.name} to compare")
        try:
            data = load_ply(path)
            shift = self.hub.projects.model_shift or recentre_offset(data["means"])
            if shift is not None and recentre_offset(data["means"]) is not None:
                data["means"] = (np.asarray(data["means"], np.float64)
                                 - np.asarray(shift)).astype(np.float32)
            count = self.viewer.load_compare(data, path.stem)
        except Exception as error:                 # noqa: BLE001
            state.end_activity()
            state.notify(f"Could not load {path.name}", ERROR)
            report_exception("[products] compare failed", error, state)
            return
        state.end_activity()
        state.notify(f"Comparing with {path.stem} ({count:,} splats): left of the line", OK)

    def compare_before_refine(self) -> None:
        if self.last_refine_backup and Path(self.last_refine_backup).is_file():
            self.compare_open(Path(self.last_refine_backup))
        else:
            self.state.notify("No pre-refinement model in this session", WARN)

    def compare_close(self) -> None:
        self.viewer.clear_compare()

    # ---- level of detail ---------------------------------------------------------------------------

    def optimize_lod(self) -> None:
        """Reorder a freshly trained model so big scenes navigate on a coarse prefix."""
        try:
            if self.viewer.optimize_lod():
                self.state.log("[viewer] model ordered for level of detail")
        except Exception as error:                 # noqa: BLE001 - a nicety, never fatal
            report_exception("[products] LOD ordering failed", error, self.state)
