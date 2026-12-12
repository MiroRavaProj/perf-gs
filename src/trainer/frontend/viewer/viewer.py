# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Interactive in-process viewer sharing the trainer's GPU device and queue.

Frame anatomy (main thread):

1. input events only *accumulate* navigation (cheap); the rig eases it into the camera,
2. the UI is laid out, which also decides the 3D viewport rect,
3. the scene is re-rasterized only when something changed (camera, data, viewport, quality),
   at an adaptive resolution while the camera moves, and at full quality once it stops,
4. a compute pass scales the rendered sub-rect into the viewport over the background,
5. the UI is drawn on top and the frame is presented.
"""
from __future__ import annotations

import contextlib
import math
import os
import queue
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import slangpy as spy

from trainer.backend.compute.device import SHADERS_DIR
from trainer.backend.compute.gpu import GpuRuntime
from trainer.backend.compute.kernels import KernelLibrary
from trainer.backend.render.pipeline import TrainingPipeline, default_sort_pairs
from trainer.config.config import AppearanceConfig, RasterConfig
from trainer.frontend.reporting.error_log import report_exception
from trainer.frontend.viewer.camera import (  # noqa: F401 - re-exported for callers and tests
    MOVE_TAGS,
    NAV_LOOK,
    NAV_NONE,
    NAV_ORBIT,
    NAV_PAN,
    ROLL_SPEED_DEG_S,
    CameraRig,
    FlyCamera,
    _build_proj_matrix,
    _build_view_matrix,
    _fovy_from_proj,
)
from trainer.frontend.viewer.session import ERROR, MODE_HUB, Session
from trainer.frontend.viewer.workspace import Workspace
from trainer.frontend.viewer.ui import InputMap, Panel, Rect
from trainer.frontend.viewer.ui import studio
from trainer.frontend.viewer.ui.scale import display_scale
from trainer.frontend.viewer.ui.sections import (
    Actions,
    CameraControls,
    configuration_section,
    controls_section,
    dataset_section,
    diagnostics_section,
    header,
    loss_section,
    result_section,
    training_section,
    viewer_section,
)

if TYPE_CHECKING:
    from trainer.frontend.scene import CameraSet

_CameraRig = CameraRig

TRAINING_SCENE_FPS = 30.0
TRAINING_UI_FPS = 30.0
RENDER_ALLOC_STEP = 128
ADAPTIVE_MIN = 0.35
PIVOT_FADE_S = 0.6
DOUBLE_CLICK_S = 0.35


def _copy_splats(encoder, src, dst, count: int, capacity: int) -> None:
    """Copy the first ``count`` splats of a per-splat buffer, not the allocation.

    ``src`` holds ``capacity`` elements, so the stride is derived from its size; ``dst`` capacity may differ.
    """
    stride = src.size // max(1, capacity)
    size = min(count * stride, src.size, dst.size)
    if size > 0:
        encoder.copy_buffer(dst, 0, src, 0, size)


def _linear_present_format(surface: spy.Surface) -> spy.Format:
    """Choose a non-sRGB swapchain format for presentation.

    ``output_image`` is already sRGB-encoded; an sRGB surface would encode it twice (a washed-out viewer).
    """
    def name(f) -> str:
        return getattr(f, "name", str(f)).lower()

    info = surface.info
    try:
        formats = list(info.formats)
    except Exception:
        formats = []
    preferred = info.preferred_format
    if "srgb" not in name(preferred):
        return preferred

    twins = {
        "bgra8_unorm_srgb": "bgra8_unorm",
        "rgba8_unorm_srgb": "rgba8_unorm",
        "bgrx8_unorm_srgb": "bgrx8_unorm",
    }
    want = twins.get(name(preferred))
    if want is not None:
        for f in formats:
            if name(f) == want:
                return f
    for f in formats:
        if "srgb" not in name(f) and name(f) in ("bgra8_unorm", "rgba8_unorm", "bgrx8_unorm"):
            return f
    for f in formats:
        if "srgb" not in name(f):
            return f
    return preferred


def _round_up(value: int, step: int) -> int:
    return ((int(value) + step - 1) // step) * step


class _ShaderWatcher:
    """Polls .slang mtimes and reloads all programs once a change has been debounced."""

    DEBOUNCE_S = 0.4
    POLL_INTERVAL = 0.5

    def __init__(self, device: spy.Device, pipeline: TrainingPipeline, runtime: GpuRuntime,
                 on_reload=None):
        self._device = device
        self._pipeline = pipeline
        self._runtime = runtime
        self._on_reload = on_reload or (lambda: None)
        self._mtimes: dict[str, float] = {}
        self._last_poll = 0.0
        self._change_at: float | None = None
        self._scan(initial=True)

    def _scan(self, initial: bool = False) -> bool:
        changed = False
        for root, _, files in os.walk(SHADERS_DIR):
            for f in files:
                if not f.endswith(".slang"):
                    continue
                path = os.path.join(root, f)
                try:
                    mt = os.path.getmtime(path)
                except OSError:
                    continue
                if not initial and self._mtimes.get(path) != mt:
                    changed = True
                self._mtimes[path] = mt
        return changed

    def poll(self):
        """Call each frame. Triggers reload_all_programs after debounce."""
        now = time.monotonic()
        if now - self._last_poll >= self.POLL_INTERVAL:
            self._last_poll = now
            if self._scan():
                self._change_at = now

        if self._change_at is not None and now - self._change_at >= self.DEBOUNCE_S:
            self._change_at = None
            with self._runtime.queue_scope():
                self._runtime.wait_for_idle()
                self._device.reload_all_programs()
            try:
                self._pipeline.on_hot_reload()
                print("[Viewer] shaders reloaded")
            except Exception as e:
                report_exception("[Viewer] on_hot_reload failed", e)
            self._on_reload()


class _Presenter:
    """Scales the rendered sub-rect into the viewport and fills the background (one compute pass)."""

    def __init__(self, device: spy.Device, session: spy.SlangSession) -> None:
        self._device = device
        self._kernel = KernelLibrary(device, session).kernel("viewer/present.slang", "presentViewport")
        self.texture: spy.Texture | None = None
        self._size = (0, 0)

    def ensure(self, width: int, height: int) -> spy.Texture:
        width, height = max(1, int(width)), max(1, int(height))
        if self.texture is None or self._size != (width, height):
            self.texture = self._device.create_texture(
                format=spy.Format.rgba8_unorm, width=width, height=height,
                usage=(spy.TextureUsage.unordered_access | spy.TextureUsage.shader_resource
                       | spy.TextureUsage.copy_source),
                label="viewer_present")
            self._size = (width, height)
        return self.texture

    def record(self, encoder: spy.CommandEncoder, *, source: spy.Texture, src_size: tuple[int, int],
               viewport: Rect, has_scene: bool, background: int,
               compare: spy.Texture | None = None, compare_size: tuple[int, int] = (1, 1),
               compare_split: float = -1.0) -> spy.Texture:
        w, h = self._size
        top, bottom, vignette = studio.background_colors(background)
        self._kernel.dispatch(
            thread_count=[w, h, 1], command_encoder=encoder,
            output_image=source, present_image=self.texture,
            compare_image=compare if compare is not None else source,
            compare_split=float(compare_split if compare is not None else -1.0),
            compare_size=spy.uint2(max(1, compare_size[0]), max(1, compare_size[1])),
            dst_size=spy.uint2(w, h),
            viewport=spy.int4(int(round(viewport.x)), int(round(viewport.y)),
                              max(1, int(round(viewport.w))), max(1, int(round(viewport.h)))),
            src_size=spy.uint2(max(1, src_size[0]), max(1, src_size[1])),
            has_scene=1 if has_scene else 0,
            bg_top=spy.float3(*top), bg_bottom=spy.float3(*bottom),
            chrome=spy.float3(*studio.CHROME), vignette=float(vignette))
        return self.texture


MAX_VIEWER_SORT_PAIRS = 150_000_000
PAIR_VRAM_SHARE = 0.15
# The first f of the splats in level-of-detail order emit about f**0.4 of a view's pairs: the
# most visible splats are also the largest (measured on a 9.4M-splat survey model).
PREFIX_PAIR_EXP = 0.4
PAIR_PROBE_S = 1.0
MOVING_SCALE_FLOOR = 0.6


class ViewerMemoryError(RuntimeError):
    """A viewer re-allocation would not fit in the free VRAM.

    Vulkan allocation failures abort the process inside the GPU library (they cannot be
    caught), so every growth is checked against the measured budget first."""


MAX_FRAME_FAILURES = 5

LOD_MIN_SPLATS = 2_000_000


LOD_SAMPLE = 100_000


def lod_order(data: dict, shown: np.ndarray | None = None) -> dict:
    """``data`` with its splats sorted most visible first (opacity x projected footprint), so
    any prefix of the buffer is a sensible coarse model (the viewer's level of detail). Splats
    not in ``shown`` go last, so the first ``shown.sum()`` draw the model without them."""
    means = np.asarray(data["means"])
    n = len(means)
    if n < 2:
        return data
    op = np.asarray(data["opacities"], dtype=np.float64).reshape(-1)
    ls = np.sort(np.asarray(data["log_scales"], dtype=np.float64).reshape(n, 3), axis=1)
    importance = op * np.exp(ls[:, 1] + ls[:, 2])
    if shown is not None:
        importance = np.where(shown, importance, -1.0)
    order = np.argsort(-importance, kind="stable")
    out = dict(data)
    for key, value in data.items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == n:
            out[key] = value[order]
    return out


def _model_changed(viewer) -> None:
    """The splats changed: picking re-reads them on the next click (tests drive bare shells)."""
    workspace = getattr(viewer, "workspace", None)
    if workspace is not None:
        workspace.model_changed()


def _recent_projects() -> list[str]:
    from trainer.frontend.project import recent_projects
    return recent_projects()


class Viewer:
    def __init__(self, device: spy.Device, width: int = 960, height: int = 540,
                 max_splats: int = 500_000, fovy: float = 45.0,
                 hot_reload: bool = False, max_sort_pairs: int | None = None,
                 gpu_lock=None, sh_degree: int = 0,
                 mip_enabled: bool = False, mip_kernel_size: float = 0.3,
                 camera_sets: Sequence[CameraSet] = (),
                 state: Session | None = None):
        self.device = device
        self.width = width
        self.height = height
        self.max_splats = max_splats
        self.fovy = fovy
        self.hot_reload = hot_reload
        self.sh_degree = sh_degree
        self.state = state if state is not None else Session()
        self._hub = self.state.mode == MODE_HUB
        self._show_camera_controls = not self._hub
        self._scene_dirty = threading.Event()
        self._scene_dirty.set()
        self._last_scene_s = 0.0
        self._frame_budget_off = threading.Event()
        self.view_settings = studio.ViewportSettings()
        self._rig = CameraRig(fovy=fovy, render_size=(width, height),
                              camera_sets=camera_sets,
                              on_change=self.invalidate_scene)
        self.workspace = Workspace(self._rig, read_means=self._read_means,
                                   invalidate=self.invalidate_scene,
                                   notify=lambda text: self.state.notify(text))
        self._camera_moving = False
        self._camera_signature: tuple | None = None
        self._scene_size = (width, height)
        self._scene_scale = 1.0
        self._adaptive_scale = 1.0
        self._scene_cost_ms = 0.0

        self.gpu_lock = gpu_lock if gpu_lock is not None else contextlib.nullcontext()
        self.runtime = GpuRuntime(device, self.gpu_lock)
        self._ui_thread_id: int | None = None
        self._started = threading.Event()
        self._exited = threading.Event()
        self._main_thread_calls: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._closed_by_user = threading.Event()

        self._start_event = threading.Event()
        self._pause_event = threading.Event()
        self._stop_training = threading.Event()
        self._suspend = threading.Event()
        self._training_active = False
        self._grab = threading.Event()

        self._render_lock = threading.RLock()
        self._explicit_sort_pairs = max_sort_pairs
        self._mip_enabled = mip_enabled
        self._mip_kernel_size = mip_kernel_size
        self._slang_session = device.slang_session
        self._pipeline = self._build_view_pipeline(
            max_splats, sh_degree, mip_enabled, mip_kernel_size, max_sort_pairs)

        self._has_data = False
        self._pair_warned = False
        self._pair_fraction = 1.0
        self._pair_probe_s = 0.0
        self._moving_lod = 1.0
        self._scene_reduced = False
        self._snapshot_warned = False
        self._compare: TrainingPipeline | None = None
        self._compare_data: dict | None = None
        self.compare_label = ""
        self._lod_ready = False
        self._floaters = 0
        self._lod_sample = (np.zeros((0, 3), np.float32), 1)
        self._drawn_splats = 0

    def _build_view_pipeline(self, max_splats: int, sh_degree: int,
                             mip_enabled: bool, mip_kernel_size: float,
                             max_sort_pairs: int | None) -> TrainingPipeline:
        """The viewer's own render-only pipeline, sized for the snapshots it will receive."""
        pipeline = TrainingPipeline(
            device=self.device, width=self.width, height=self.height,
            max_splats=max_splats,
            max_sort_pairs=max_sort_pairs,
            gpu_lock=self.gpu_lock,
            viewer_only=True,
            appearance_config=AppearanceConfig(sh_degree=sh_degree),
            raster_config=RasterConfig(mip_enabled=mip_enabled,
                                       kernel_size=mip_kernel_size),
            slang_session=self._slang_session,
        )
        if sh_degree > 0:
            pipeline.set_active_sh_degree(sh_degree)
        return pipeline

    def reconfigure_model(self, *, sh_degree: int, mip_enabled: bool,
                          mip_kernel_size: float, slang_session: spy.SlangSession) -> bool:
        if (sh_degree == self.sh_degree
                and mip_enabled == self._mip_enabled
                and mip_kernel_size == self._mip_kernel_size
                and slang_session is self._slang_session):
            return False
        with self._render_lock:      # no frame in flight while we swap pipelines
            with self.runtime.queue_scope():
                self.runtime.wait_for_idle()   # old buffers may still be in use
            self.sh_degree = sh_degree
            self._mip_enabled = mip_enabled
            self._mip_kernel_size = mip_kernel_size
            self._slang_session = slang_session
            self._pipeline = self._build_view_pipeline(
                self.max_splats, sh_degree, mip_enabled, mip_kernel_size,
                self._explicit_sort_pairs)
            # The new buffers are empty: don't rasterize until a snapshot lands.
            self._has_data = False
        print(f"[Viewer] model reconfigured: max_splats={self.max_splats:,} "
              f"sh_degree={sh_degree} mip={mip_enabled}")
        return True

    def _grow(self, count: int, limit: int) -> None:
        """Re-allocate the viewer's buffers for ``count`` splats, doubling up to ``limit``.

        The caller holds the render lock and re-uploads before releasing it.
        """
        with self.runtime.queue_scope():
            self.runtime.wait_for_idle()   # in-flight frames/copies still use the old buffers
        splats = max(count, min(2 * self.max_splats, limit))
        pairs = self._explicit_sort_pairs
        if pairs is not None:
            pairs = max(pairs, default_sort_pairs(splats, viewer_only=True))
        if not self._fits(splats, self.width, self.height, pairs, releasing=True):
            splats = count
            if not self._fits(splats, self.width, self.height, pairs, releasing=True):
                raise ViewerMemoryError(
                    f"not enough free VRAM to display {count:,} splats")
        self.max_splats = splats
        self._pipeline.resize(self.max_splats, pairs)
        print(f"[Viewer] capacity grown to {self.max_splats:,} splats")

    def _grow_frame(self, width: int, height: int) -> None:
        """Re-allocate the render target for a larger maximum frame, keeping the splats."""
        width = max(self.width, _round_up(width, RENDER_ALLOC_STEP))
        height = max(self.height, _round_up(height, RENDER_ALLOC_STEP))
        if not self._fits(self.max_splats, width, height, self._pipeline.max_sort_pairs):
            raise ViewerMemoryError(f"not enough free VRAM for a {width}x{height} frame")
        self._reallocate_keeping_splats(width, height, self._pipeline.max_sort_pairs)
        print(f"[Viewer] render target grown to {width}x{height}")

    def _free_vram(self) -> int | None:
        """Bytes still allocatable on the GPU (a driver reserve held back), None if unknown."""
        try:
            from trainer.backend.memory.budget import available_bytes
            return available_bytes(0.0, self.device.info.adapter_name)
        except Exception:       # noqa: BLE001 - no measurement: behave as before
            return None

    def _pipeline_bytes(self, splats: int, width: int, height: int,
                        pairs: int | None) -> int:
        from trainer.backend.memory import buffers
        p = self._pipeline
        pairs = pairs or default_sort_pairs(splats, viewer_only=True)
        return buffers.estimate_allocation_bytes(
            p.shared_data_module, viewer_only=True, max_splats=int(splats), width=int(width),
            height=int(height), max_sort_pairs=int(pairs), sh_rest_floats=p._sh_rest_floats)

    def _fits(self, splats: int, width: int, height: int, pairs: int | None, *,
              releasing: bool = False, free: int | None = None) -> bool:
        """Whether a viewer pipeline of this size can be allocated now. ``releasing``: the
        current one is freed first (:meth:`_grow`); otherwise both coexist during the copy."""
        free = self._free_vram() if free is None else free
        if free is None:
            return True
        if releasing:
            p = self._pipeline
            free += self._pipeline_bytes(p.max_splats, p.width, p.height, p.max_sort_pairs)
        return self._pipeline_bytes(splats, width, height, pairs) <= free

    def _pair_limit(self) -> int:
        """Most sort pairs a re-allocation can hold: the old pipeline stays alive while the new
        one is filled, so the whole new pipeline must fit in the free VRAM."""
        current = self._pipeline.max_sort_pairs
        free = self._free_vram()
        if free is None:
            return max(current, MAX_VIEWER_SORT_PAIRS // 2)
        from trainer.backend.memory.budget import fit_capacity
        return fit_capacity(MAX_VIEWER_SORT_PAIRS, free, lambda pairs: self._pipeline_bytes(
            self.max_splats, self.width, self.height, max(1, pairs)))

    def _pair_cap(self) -> int:
        """Most sort pairs the viewer may hold: a fixed share of the GPU's memory (and what
        fits now). Without it the buffer grew with every wider view until the VRAM was full."""
        limit = self._pair_limit()
        try:
            from trainer.backend.memory.budget import query_video_memory
            measured = query_video_memory(self.device.info.adapter_name)
        except Exception:       # noqa: BLE001
            measured = None
        if measured is None:
            return limit
        return int(min(limit, PAIR_VRAM_SHARE * measured[0] // self._pair_bytes()))

    def _pair_bytes(self) -> int:
        """GPU bytes one more sort pair costs (sort keys/values, their ping-pong copies, buckets)."""
        step = 1_000_000
        base = self._pipeline_bytes(self.max_splats, self.width, self.height, step)
        return max(1, (self._pipeline_bytes(self.max_splats, self.width, self.height,
                                            2 * step) - base) // step)

    @staticmethod
    def _prefix_fraction(room: float, need: int) -> float:
        """Largest level-of-detail prefix whose pairs fit in ``room`` when all splats need ``need``."""
        if need <= room:
            return 1.0
        return max(0.02, (room / max(1, need)) ** (1.0 / PREFIX_PAIR_EXP))

    def _grow_pairs(self, want: int, need: int) -> None:
        self._reallocate_keeping_splats(self.width, self.height, want)
        self._explicit_sort_pairs = want
        print(f"[Viewer] sort buffer grown to {want:,} pairs (frame needed {need:,})")
        self._scene_dirty.set()

    def _check_sort_overflow(self) -> bool:
        """Keep the last frame's tile pairs within the sort buffer; True if it must redraw.

        Pairs are emitted front to back, so an overflow silently drops the *farthest*
        splats: zooming out over a large model clipped its background. The buffer grows up to
        :meth:`_pair_cap`; past that, a model in level-of-detail order draws only its most
        visible splats in such views (:attr:`_pair_fraction`), so the whole scene still shows
        and the VRAM stays bounded. While reduced, it keeps checking whether every splat fits
        again (a closer view, or VRAM freed by the finished training run).
        """
        stats = self._pipeline.buffers.sort.stats
        peak, overflows = (int(v) for v in stats.to_numpy().view(np.uint32)[:2])
        stats.copy_from_numpy(np.zeros(2, dtype=np.uint32))
        current = self._pipeline.max_sort_pairs
        fraction = self._pair_fraction
        need = int(peak / max(fraction, 1e-3) ** PREFIX_PAIR_EXP)
        if not overflows:
            if fraction >= 1.0:
                return False
            now = time.monotonic()
            if need > 0.85 * current and now - self._pair_probe_s >= PAIR_PROBE_S:
                self._pair_probe_s = now
                want = min(self._pair_cap(), int(need * 1.25))
                if want > current:
                    self._grow_pairs(want, need)
                    current = want
            better = self._prefix_fraction(0.85 * current, need)
            if better > fraction + 0.01:
                self._pair_fraction = better
                self._scene_dirty.set()
                return True
            return False
        want = min(self._pair_cap(), max(int(need * 1.25), current * 3 // 2))
        if want > current:
            self._grow_pairs(want, need)
            return True
        if self._lod_ready:
            self._pair_fraction = min(0.9 * fraction,
                                      self._prefix_fraction(0.85 * current, need))
            self._pair_fraction = max(0.02, self._pair_fraction)
            if not self._pair_warned:
                self._pair_warned = True
                print(f"[Viewer] far view needs {need:,} sort pairs; drawing the most visible "
                      f"{self._pair_fraction:.0%} of the splats within {current:,}")
            self._scene_dirty.set()
            return True
        if not self._pair_warned:
            self._pair_warned = True
            self.state.notify("Model too large for the viewer's VRAM share at this zoom: "
                              "the farthest splats are skipped")
        return False

    def _reallocate_keeping_splats(self, width: int, height: int, pairs: int) -> None:
        """Re-allocate the viewer pipeline (frame size / sort pairs), keeping the splats.

        Caller holds the render lock. The old buffers stay referenced until their contents
        have been copied into the new allocation on the GPU.
        """
        with self.runtime.queue_scope():
            self.runtime.wait_for_idle()
        pipeline = self._pipeline
        old = pipeline.buffers
        vignetting = pipeline.rasterizer.natural_vignetting
        pipeline.width, pipeline.height = int(width), int(height)
        pipeline.resize(pipeline.max_splats, pairs)
        new = pipeline.buffers
        pipeline.rasterizer.natural_vignetting = vignetting
        batch = self.runtime.command_batch("viewer_grow_frame")
        enc = batch.encoder
        pairs = [(old.primitive.values.storage, new.primitive.values.storage),
                 (old.primitive.active_count.storage, new.primitive.active_count.storage),
                 (old.primitive.filter_3d.storage, new.primitive.filter_3d.storage)]
        if old.sh is not None and new.sh is not None:
            pairs.append((old.sh.features_rest.storage, new.sh.features_rest.storage))
        for src, dst in pairs:
            size = min(src.size, dst.size)
            if size > 0:
                enc.copy_buffer(dst, 0, src, 0, size)
        self.runtime.wait_for_submit(self.runtime.submit(batch))
        del old
        self.width, self.height = width, height
        self._scene_dirty.set()

    def live_splat_count(self, train_pipeline: TrainingPipeline) -> int:
        with self.runtime.queue_scope():
            return train_pipeline.primitives.count()

    def update_gaussians(self, train_pipeline: TrainingPipeline):
        count = self.live_splat_count(train_pipeline)
        # Densify keeps the count on the GPU, so this snapshot read is the panel's live source.
        self.state.publish_training(gaussians=count)
        with self._render_lock:
            if count > self.max_splats:     # no frame may draw the new, still-empty buffers
                try:
                    self._grow(count, limit=train_pipeline.max_splats)
                except ViewerMemoryError as error:
                    if not self._snapshot_warned:
                        self._snapshot_warned = True
                        self.state.notify(f"Live preview paused: {error}", ERROR)
                    return
            self._copy_snapshot(train_pipeline, count)

    def _copy_snapshot(self, train_pipeline: TrainingPipeline, count: int) -> None:
        src, dst = train_pipeline.buffers, self._pipeline.buffers
        batch = self.runtime.command_batch("viewer_update")
        encoder = batch.encoder
        _copy_splats(encoder, src.primitive.values.storage, dst.primitive.values.storage,
                     count, src.max_splats)
        if src.sh_enabled and dst.sh_enabled:
            _copy_splats(encoder, src.sh.features_rest.storage,
                         dst.sh.features_rest.storage, count, src.max_splats)
        if self._pipeline.raster_config.mip_enabled:
            _copy_splats(encoder, src.primitive.filter_3d.storage,
                         dst.primitive.filter_3d.storage, count, src.max_splats)
        encoder.upload_buffer_data(dst.primitive.active_count.storage, 0, np.array([count], dtype=np.uint32))
        self.runtime.submit(batch)
        self._pipeline.rasterizer.natural_vignetting = train_pipeline.rasterizer.natural_vignetting
        self._pipeline.set_active_sh_degree(train_pipeline.active_sh_degree)
        self._pipeline.set_extinction_hardness(train_pipeline.extinction_hardness)
        self._has_data = count > 0
        self._splat_count = count
        self._lod_ready = False
        self._pair_fraction = 1.0
        _model_changed(self)
        self.invalidate_scene()


    def _shown_count(self) -> int:
        """Splats to draw at full detail: all of them, less the floaters when they are hidden."""
        n = int(getattr(self, "_splat_count", 0) or 0)
        if self._lod_ready and self.workspace.hide_floaters:
            return max(1, min(n, n - self._floaters)) if n else 0
        return n

    def _rank_by_importance(self, means: np.ndarray, floaters: int = 0) -> None:
        self._floaters = int(floaters)
        stride = max(1, -(-len(means) // LOD_SAMPLE))
        self._lod_sample = (np.asarray(means[::stride], dtype=np.float32), stride)

    def _view_count(self, camera) -> int:
        """How long a prefix of the splats puts ``workspace.view_cap`` of them in view."""
        n, cap = self._shown_count(), self.workspace.view_cap
        if camera is None or cap <= 0 or n <= cap:
            return n
        means, stride = self._lod_sample
        m = np.asarray(camera.proj_matrix) @ np.asarray(camera.view_matrix)
        clip = means @ m[:, :3].T + m[:, 3]
        limit = 1.1 * clip[:, 3]
        seen = (clip[:, 3] > 0) & (abs(clip[:, 0]) <= limit) & (abs(clip[:, 1]) <= limit)
        rank = int(np.searchsorted(np.cumsum(seen) * stride, cap, side="right")) * stride
        return max(cap, min(n, rank))

    def _lod_count(self, moving: bool, camera=None) -> int | None:
        """The splat count to draw this frame, or None for all of them."""
        n = int(getattr(self, "_splat_count", 0) or 0)
        if not self._lod_ready or n <= 0:
            return None
        ws = self.workspace
        frac = ws.lod_static * self._pair_fraction
        if moving and n > LOD_MIN_SPLATS:
            frac *= self._moving_fraction()
        count = self._view_count(camera)
        if frac < 0.999:
            count = max(1, int(count * frac))
        return count if count < n else None

    def _moving_fraction(self) -> float:
        """Share of the splats drawn while the camera moves: all of them unless frames get
        slow (adaptive), never below the user's "while moving" floor."""
        floor = float(self.workspace.lod_moving)
        if not self.view_settings.adaptive:
            return floor
        return max(floor, self._moving_lod)

    def read_model(self) -> dict | None:
        """The displayed model as a load_ply-style dict (for LOD reordering)."""
        if not self._has_data:
            return None
        with self._render_lock, self.runtime.queue_scope():
            pipe = self._pipeline
            g = pipe.primitives.read()
            n = len(g)
            rest = (pipe.primitives.read_features_rest(n) if pipe.buffers.sh_enabled else None)
            f3d = (pipe.buffers.primitive.filter_3d.to_numpy().view(np.float32)[:n].copy()
                   if pipe.raster_config.mip_enabled else None)
        from trainer.data.ply import gaussians_to_snapshot
        data = gaussians_to_snapshot(g, rest)
        data["filter_3d"] = f3d
        if f3d is not None:
            data["mip_kernel_size"] = float(pipe.raster_config.kernel_size)
        data["active_sh_degree"] = int(pipe.active_sh_degree)
        data["natural_vignetting"] = float(pipe.rasterizer.natural_vignetting)
        return data

    def optimize_lod(self) -> bool:
        """Reorder the displayed model for level of detail (after training finished)."""
        if self._lod_ready or not self._has_data:
            return False
        data = self.read_model()
        if data is None:
            return False
        self.show_model(data)
        return True

    def load_compare(self, data: dict, label: str) -> int:
        """Load a second model to compare against the displayed one (left of the divider)."""
        with self._render_lock:
            with self.runtime.queue_scope():
                self.runtime.wait_for_idle()
            self._compare = None
            self._compare = self._compare_pipeline(data)
            self._compare_data = data
            self.compare_label = label
        self.workspace.compare_label = label
        self.workspace.compare_split = 0.5
        self.invalidate_scene()
        return int(len(data["means"]))

    def _compare_pipeline(self, data: dict) -> TrainingPipeline:
        """A render-only pipeline holding ``data`` at the viewer's current frame size."""
        rest = data.get("features_rest")
        degree = (int(round(math.sqrt(rest.shape[1] / 3 + 1))) - 1) if rest is not None else 0
        count = int(len(data["means"]))
        mip = "mip_kernel_size" in data and data.get("filter_3d") is not None
        pipe = TrainingPipeline(
            device=self.device, width=self.width, height=self.height, max_splats=max(count, 1),
            max_sort_pairs=self._pipeline.max_sort_pairs, gpu_lock=self.gpu_lock,
            viewer_only=True, appearance_config=AppearanceConfig(sh_degree=degree),
            raster_config=RasterConfig(mip_enabled=mip,
                                       kernel_size=float(data.get("mip_kernel_size", 0.3))),
            slang_session=self._slang_session)
        with self.runtime.queue_scope():
            pipe.load_snapshot(
                means=np.asarray(data["means"], dtype=np.float32),
                log_scales=data["log_scales"], rot_quats=data["rot_quats"],
                opacities=data["opacities"], color_logits=data["color_logits"],
                features_rest=rest, filter_3d=data.get("filter_3d") if mip else None,
                natural_vignetting=float(data.get("natural_vignetting", 0.0) or 0.0),
                active_sh_degree=int(data.get("active_sh_degree", degree)),
                opacity_logits=data.get("opacity_logits"))
        pipe.set_extinction_hardness(1.0)
        return pipe

    def clear_compare(self) -> None:
        with self._render_lock:
            with self.runtime.queue_scope():
                self.runtime.wait_for_idle()
            self._compare = None
            self._compare_data = None
            self.compare_label = ""
        self.workspace.compare_split = -1.0
        self.invalidate_scene()

    def render_image(self, camera, width: int, height: int, *,
                     alpha: bool = False) -> np.ndarray | None:
        """Render ``camera`` offscreen at width x height: an (h, w, 3) float RGB image over
        black, or (h, w, 4) premultiplied RGBA with ``alpha`` (None without a model).
        Holds the render lock; the window redraws after."""
        if not self._has_data:
            return None
        with self._render_lock:
            if width > self.width or height > self.height:
                self._grow_frame(max(width, self.width), max(height, self.height))
            ws = self.workspace
            with self.runtime.queue_scope():
                self._pipeline.rasterizer.set_frame_size(int(width), int(height))
                self._pipeline.rasterizer.clip_box = ws.clip.raster(ws.vertical())
                counter = self._pipeline.buffers.primitive.active_count.storage
                shown = self._shown_count()
                if shown < self._splat_count:
                    counter.copy_from_numpy(np.array([shown], dtype=np.uint32))
                try:
                    self._pipeline.rasterize(camera)
                    self.runtime.wait_for_idle()
                finally:
                    if shown < self._splat_count:
                        counter.copy_from_numpy(np.array([self._splat_count], dtype=np.uint32))
                img = self._pipeline.read_output_image()[:height, :width, :4 if alpha else 3].copy()
        self.invalidate_scene()
        return np.clip(img, 0.0, 1.0)

    def preview_points(self, initial_points: dict) -> int:
        means = np.asarray(initial_points["means"], dtype=np.float32)
        count = means.shape[0]
        with self._render_lock:      # no frame reading the buffers mid-upload
            if count > self.max_splats:
                self._grow(count, limit=count)
            with self.runtime.queue_scope():
                self._pipeline.set_gaussians(
                    means=means,
                    log_scales=initial_points["log_scales"],
                    rot_quats=initial_points["rot_quats"],
                    opacities=initial_points["opacities"],
                    color_logits=initial_points["color_logits"],
                )
                if count and self._pipeline.raster_config.mip_enabled:
                    self._pipeline.buffers.primitive.filter_3d.storage.copy_from_numpy(
                        np.zeros(count, dtype=np.float32))
            self._pipeline.rasterizer.natural_vignetting = False
            self._pipeline.set_active_sh_degree(0)
            self._pipeline.set_extinction_hardness(1.0)
            self._has_data = count > 0
            self._splat_count = count
            self._rank_by_importance(means)
            self._lod_ready = True
            self._pair_fraction = 1.0
        rig = getattr(self, "_rig", None)
        if rig is not None and count:
            try:
                rig.set_scene_points(means)
            except Exception as error:  # noqa: BLE001 - bounds are a navigation nicety
                print(f"[Viewer] could not estimate scene bounds: {error}")
        _model_changed(self)
        self.invalidate_scene()
        return count

    def show_model(self, data: dict) -> int:
        """Display a trained model read by :func:`trainer.data.ply.load_ply` (a reopened project).

        Rebuilds the render pipeline when the model's SH degree differs from the current one.
        The splats are stored most-important first (level of detail, :meth:`_lod_count`)."""
        shown = self._floater_free(data)
        data = lod_order(data, shown)
        means = np.asarray(data["means"], dtype=np.float32)
        count = int(len(means))
        rest = data.get("features_rest")
        degree = (int(round(math.sqrt(rest.shape[1] / 3 + 1))) - 1) if rest is not None else 0
        with self._render_lock:
            with self.runtime.queue_scope():
                self.runtime.wait_for_idle()
            if degree != self.sh_degree:
                self.sh_degree = degree
                self.max_splats = max(count, self.max_splats)
                self._pipeline = self._build_view_pipeline(
                    self.max_splats, degree, self._mip_enabled, self._mip_kernel_size,
                    self._explicit_sort_pairs)
            elif count > self.max_splats:
                self._grow(count, limit=count)
            filter_3d = data.get("filter_3d")
            if self._pipeline.raster_config.mip_enabled and filter_3d is None:
                filter_3d = np.zeros(count, dtype=np.float32)
            elif not self._pipeline.raster_config.mip_enabled:
                filter_3d = None
            with self.runtime.queue_scope():
                self._pipeline.load_snapshot(
                    means=means, log_scales=data["log_scales"], rot_quats=data["rot_quats"],
                    opacities=data["opacities"], color_logits=data["color_logits"],
                    features_rest=rest,
                    natural_vignetting=float(data.get("natural_vignetting", 0.0) or 0.0),
                    filter_3d=filter_3d,
                    active_sh_degree=int(data.get("active_sh_degree", degree)),
                    opacity_logits=data.get("opacity_logits"))
            self._pipeline.set_extinction_hardness(1.0)
            self._has_data = count > 0
            self._splat_count = count
            self._rank_by_importance(means, 0 if shown is None else int(count - shown.sum()))
            self._lod_ready = True
            self._pair_fraction = 1.0
        try:
            self._rig.set_scene_points(means)
        except Exception as error:  # noqa: BLE001
            print(f"[Viewer] could not estimate scene bounds: {error}")
        _model_changed(self)
        self.invalidate_scene()
        print(f"[Viewer] showing a saved model: {count:,} splats, SH degree {degree}"
              + (f", {self._floaters:,} invisible or floating" if self._floaters else ""))
        return count

    def _floater_free(self, data: dict) -> np.ndarray | None:
        from trainer.frontend.viewer.floaters import visible_mask
        views = [np.asarray(c.view_matrix, dtype=np.float64)
                 for s in self._rig.sets for _, c in s.cameras]
        eyes = np.array([-v[:3, :3].T @ v[:3, 3] for v in views]) if views else None
        forwards = np.array([v[2, :3] for v in views]) if views else None
        try:
            return visible_mask(data, eyes, forwards)
        except Exception as error:  # noqa: BLE001 - the model still shows, floaters included
            print(f"[Viewer] could not look for floaters: {error}")
            return None

    def _read_means(self) -> np.ndarray | None:
        """Centres of the visible splats on screen (for measuring), downloaded from the GPU."""
        if not self._has_data:
            return None
        with self._render_lock, self.runtime.queue_scope():
            g = self._pipeline.primitives.read()[:self._shown_count()]
        if len(g) == 0:
            return None
        op = np.asarray(g["opacity"], dtype=np.float32)
        keep = op > min(-1.1, float(np.percentile(op, 50)))
        return np.ascontiguousarray(np.asarray(g["mean"], dtype=np.float32)[keep])

    def clear_view(self) -> None:
        with self._render_lock:      # no frame mid-read of the buffers
            self._has_data = False
            self._splat_count = 0
        if getattr(self, "workspace", None) is not None:
            self.workspace.reset()
        self._rig.clear_bounds()
        self._rig.set_camera_sets(())
        self._training_active = False
        print("[Viewer] view cleared")

    def start_requested(self) -> bool:
        """True once the user pressed 'Start Training' in the viewer panel."""
        return self._start_event.is_set()

    def wait_for_start(self, poll: float = 0.05) -> None:
        """Block until 'Start Training' is pressed or the viewer closes, so a closed viewer can't hang training."""
        while not self._start_event.is_set():
            if self._stop_event.is_set() or self._exited.is_set():
                break
            time.sleep(poll)

    def invalidate_scene(self) -> None:
        self._scene_dirty.set()

    def suspend_frame_budget(self) -> None:
        self._frame_budget_off.set()
        self.invalidate_scene()

    def resume_frame_budget(self) -> None:
        self._frame_budget_off.clear()

    def _training_fps(self) -> float:
        settings = getattr(self, "view_settings", None)
        return float(settings.training_fps) if settings is not None else TRAINING_SCENE_FPS

    def _training_frame_interval(self) -> float:
        """Minimum seconds between scene renders while the optimizer shares the GPU (0 = no cap)."""
        if (not self._training_active or self._frame_budget_off.is_set()
                or self._pause_event.is_set()):
            return 0.0
        return 1.0 / max(1.0, self._training_fps())

    def _scene_due(self, now: float) -> bool:
        """Whether this frame must re-rasterize the scene.

        A cached frame is re-presented for free, so the scene renders only when something
        changed: new data / a snap / a resize (``_scene_dirty``) at once, camera motion every
        frame - capped at the training budget while the optimizer shares the GPU.
        """
        if self._scene_dirty.is_set():
            return True
        if not getattr(self, "_camera_moving", False):
            return False
        interval = self._training_frame_interval()
        return not interval or (now - self._last_scene_s) >= interval

    def set_training_active(self, active: bool = True) -> None:
        self._training_active = active
        if active:
            self.state.training_running()

    def attach_scene(self, camera_sets: Sequence[CameraSet], snap: bool = False) -> None:
        self._rig.set_camera_sets(camera_sets, snap=snap)

    def suspend_rendering(self) -> None:
        self._suspend.set()

    def resume_rendering(self) -> None:
        self._suspend.clear()
        self.invalidate_scene()

    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def pause_training(self) -> None:
        # Optimizer activity only throttles rendering; camera sweeps and post-training analysis stay pausable.
        if self.state.snapshot().can_pause and not self._pause_event.is_set():
            self._pause_event.set()

    def resume_training(self) -> None:
        if self._pause_event.is_set():
            self._pause_event.clear()

    def request_stop_training(self) -> None:
        if not self.state.training_stopping():
            return
        # Publish STOPPING before waking a paused worker, so this request can't overwrite its completion.
        self._stop_training.set()
        self._pause_event.clear()

    def stop_requested(self) -> bool:
        return self._stop_training.is_set() or self._closed_by_user.is_set()

    def clear_stop_request(self) -> None:
        self._stop_training.clear()
        self._pause_event.clear()

    def wait_while_paused(self, poll: float = 0.05) -> None:
        if not self._pause_event.is_set():
            return
        self.state.training_paused()
        while self._pause_event.is_set():
            if self._stop_event.is_set() or self._exited.is_set():
                break
            time.sleep(poll)
        if not self.stop_requested():
            self.state.training_resumed()

    def mark_starting(self) -> None:
        """Record handoff to the main thread so ``is_alive()`` is true before ``run()`` enters."""
        self._exited.clear()
        self._started.set()

    def is_alive(self) -> bool:
        return self._started.is_set() and not self._exited.is_set()

    def has_exited(self) -> bool:
        return self._exited.is_set()

    def wait_until_closed(self) -> None:
        if self._started.is_set():
            self._exited.wait()

    def run(self) -> None:
        """Run the viewer window and event loop on the calling (main) thread."""
        self._started.set()
        self._ui_thread_id = threading.get_ident()
        try:
            if not self._stop_event.is_set():
                self._run_inner()
        except KeyboardInterrupt:
            self._closed_by_user.set()
            self._stop_event.set()
            raise
        except Exception as e:
            self._report_error("crashed", e)
        finally:
            self._ui_thread_id = None
            self._stop_event.set()
            self._pause_event.clear()
            self._exited.set()

    def call_on_main_thread(self, callback):
        """Run an OS UI operation on the viewer's main thread and return its result."""
        if not self._started.is_set() or threading.get_ident() == self._ui_thread_id:
            return callback()
        if self._exited.is_set():
            raise RuntimeError("viewer closed before the UI operation could run")
        completed = threading.Event()
        result: dict[str, object] = {}
        self._main_thread_calls.put((callback, completed, result))
        while not completed.wait(0.05):
            if self._exited.is_set():
                raise RuntimeError("viewer closed before the UI operation could run")
        if "error" in result:
            raise result["error"]
        return result.get("value")

    def _run_main_thread_calls(self) -> None:
        while True:
            try:
                callback, completed, result = self._main_thread_calls.get_nowait()
            except queue.Empty:
                return
            try:
                result["value"] = callback()
            except BaseException as error:
                result["error"] = error
                if isinstance(error, KeyboardInterrupt):
                    raise
            finally:
                completed.set()

    def stop(self) -> None:
        self._closed_by_user.set()
        self._stop_event.set()

    def _report_error(self, context: str, error: Exception) -> None:
        signature = (context, type(error), str(error))
        if signature == getattr(self, "_last_error", None):
            return
        self._last_error = signature
        self.state.notify(f"Viewer {context} - see diagnostics", ERROR)
        report_exception(f"[Viewer] {context}", error, self.state)

    def _escape(self, mouse: dict) -> None:
        mouse.update(captured=False, mode=NAV_NONE)
        measures = self.workspace.measures
        if measures.draft is not None:
            measures.cancel()
        elif measures.tool:
            measures.set_tool("")

    def _bookmark_view(self) -> None:
        view = self.workspace.save_view()
        self.state.notify(f"Saved {view.name}")

    def _set_up_ref(self) -> None:
        self._rig.cam.set_ref_up_to_current()
        self.state.notify("Horizon levelled to the current view")
        print("[Viewer] up reference set to current view")

    def _save_frame(self) -> None:
        """Write the last rendered frame to a PNG for offline diffing against the eval output."""
        try:
            from PIL import Image
            w, h = self._scene_size
            img = self._pipeline.read_output_image()[:h, :w, :3]
            png = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            name = self._rig.current_name()
            label = (f"{self._rig.set_label}cam_" + name.replace("/", "_").replace("\\", "_")
                     if self._rig.index >= 0 else "freefly")
            path = os.path.abspath(f"viewer_grab_{label}.png")
            Image.fromarray(png, mode="RGB").save(path)
            self.state.notify(f"Frame saved: {os.path.basename(path)}")
            print(f"[Viewer] saved frame for {name} -> {path}")
        except Exception as e:  # noqa: BLE001 - a failed grab must not stop the loop
            self._report_error("frame grab failed", e)


    def _build_input(self, mouse: dict) -> InputMap:
        keys = InputMap().hold_many([
            (spy.KeyCode.w, "w"), (spy.KeyCode.a, "a"), (spy.KeyCode.s, "s"),
            (spy.KeyCode.d, "d"), (spy.KeyCode.q, "q"), (spy.KeyCode.e, "e"),
            (spy.KeyCode.r, "r"), (spy.KeyCode.t, "t"),  # R/T roll
            (spy.KeyCode.left_shift, "shift"), (spy.KeyCode.right_shift, "shift"),
        ])
        keys.press(spy.KeyCode.c, lambda: self._rig.step(+1))
        keys.press(spy.KeyCode.v, lambda: self._rig.step(-1))
        keys.press(spy.KeyCode.p, self._grab.set)
        keys.press(spy.KeyCode.y, self._set_up_ref)
        keys.press(spy.KeyCode.f, self._rig.frame_scene)
        keys.press(spy.KeyCode.g, self._rig.focus_center)
        keys.press(spy.KeyCode.home, self._rig.reset_view)
        keys.press(spy.KeyCode.escape, lambda: self._escape(mouse))
        keys.press(spy.KeyCode.backspace, self.workspace.measures.undo_point)
        keys.press(spy.KeyCode.enter, self.workspace.measures.finish)
        keys.press(spy.KeyCode.b, self._bookmark_view)
        return (keys
                .document("Left drag", "pan")
                .document("Right drag", "orbit around the screen centre")
                .document("Ctrl + right drag", "look around in place")
                .document("Wheel", "zoom (Shift + wheel: fly speed)")
                .document("WASD / QE", "fly (hold Shift to go faster)")
                .document("F", "frame the scene")
                .document("G", "orbit the scene centre")
                .document("Home", "reset view")
                .document("R / T", "roll view")
                .document("Y", "level horizon to view")
                .document("C / V", "next / prev dataset camera")
                .document("P", "save frame to PNG")
                .document("Click (measure tool)", "add a point; double-click / Enter / right-click to finish")
                .document("Backspace / Esc", "undo last point / cancel the measurement")
                .document("B", "save the current view")
                .document("F1", "show / hide panel")
                .document("F2", "controls and shortcuts"))

    def _panel_actions(self) -> Actions:
        return Actions(
            browse=lambda: self.state.request("browse"),
            install_tools=lambda: self.state.request("install_tools"),
            reconstruct=lambda: self.state.request("reconstruct"),
            select_matcher=self.state.set_matcher_index,
            set_recon_cuda=self.state.set_recon_cuda,
            new_dataset=lambda: self.state.request("new_dataset"),
            configure_next_run=lambda: self.state.request("configure_next_run"),
            back_to_result=lambda: self.state.request("back_to_result"),
            start_training=lambda: self.state.request("train"),
            restart_training=lambda: self.state.request("restart"),
            pause=self.pause_training,
            resume=self.resume_training,
            stop=self.request_stop_training,
            export=lambda: self.state.request("export"),
            reveal_export=lambda: self.state.request("reveal"),
            confirm=lambda: self.state.request("confirm"),
            confirm_alt=lambda: self.state.request("confirm_alt"),
            cancel=lambda: self.state.request("cancel"),
            toggle_log=self.state.toggle_log,
            clear_log=self.state.clear_log,
        )

    def _build_panel(self, view, keys: InputMap) -> Panel:
        """The classic sgl panel, used when ``imgui_bundle`` is unavailable."""
        panel = Panel(self.device, title="PERF-GS", anchor="left",
                      thickness=430.0, min_thickness=380.0)
        actions = self._panel_actions()
        header(panel, view)

        if self._hub:
            dataset_section(panel, view, actions)
            result_section(panel, view, actions)
        training_section(panel, view, actions, self.state.setup if self._hub else None)
        if self._hub:
            configuration_section(
                panel, view, self.state.setup,
                show_all=lambda: view.show_all_config,
                toggle_all=self.state.toggle_config_detail)
        loss_section(panel, view)
        def has_scene() -> bool:
            return not self._hub or view.trainable or view.has_result

        if self._hub:
            panel.checkbox("Camera controls and shortcuts", False,
                           lambda enabled: setattr(self, "_show_camera_controls", enabled), visible=has_scene)

        def camera_controls_open() -> bool:
            return has_scene() and self._show_camera_controls

        viewer_section(panel, CameraControls(
            sets=self._rig.set_names,
            set_selection=lambda: self._rig.set_index,
            select_set=lambda index: self._rig.select_set(int(index)),
            names=self._rig.names,
            selection=self._rig.selection,
            select=lambda index: self._rig.snap_to(int(index) - 1),
            label=self._rig.label,
            speed=lambda: self._rig.cam.speed,
            fovy=lambda: self._rig.fovy,
        ), visible=camera_controls_open)
        controls_section(panel, keys.describe(), visible=camera_controls_open)
        diagnostics_section(panel, view, actions, show=lambda: view.show_log)
        return panel

    def _build_studio(self, keys: InputMap, window: spy.Window) -> studio.StudioUI:
        return studio.StudioUI(
            self.device, hub=self._hub, actions=self._panel_actions(),
            setup=self.state.setup if self._hub else None, rig=self._rig,
            commands=studio.UiCommands(
                quit=lambda: self.stop(),
                save_frame=self._grab.set,
                level_horizon=self._set_up_ref,
                frame_scene=self._rig.frame_scene,
                focus_center=self._rig.focus_center,
                reset_view=self._rig.reset_view,
                invalidate=self.invalidate_scene,
                shortcuts=tuple(keys.describe()),
            ),
            settings=self.view_settings, scale=display_scale(),
            workspace=self.workspace,
            request=self.state.request if self._hub else None,
            recent=_recent_projects, extension=getattr(self, "extension", None))


    def _camera_state(self, viewport: Rect) -> tuple:
        cam = self._rig.cam
        return (tuple(np.round(cam.eye, 7)), tuple(np.round(cam.forward, 7)),
                tuple(np.round(cam.up, 7)), round(self._rig.fovy, 4), self._rig.index,
                int(viewport.w), int(viewport.h))

    def _full_scale(self) -> float:
        return max(0.1, min(1.0, float(self.view_settings.render_scale)))

    def _render_size(self, viewport: Rect, moving: bool) -> tuple[tuple[int, int], float]:
        """Pixels to rasterize for ``viewport``, and the resolution scale they represent."""
        settings = self.view_settings
        base = max(0.1, min(1.0, float(settings.render_scale)))
        scale = base
        if moving and settings.adaptive:
            target_ms = 1000.0 / max(10.0, float(settings.target_fps))
            cost = self._scene_cost_ms
            floor = float(self.workspace.lod_moving)
            if cost > target_ms:
                # Lower the resolution a little first, then the splat count, then the rest.
                if self._adaptive_scale > MOVING_SCALE_FLOOR:
                    self._adaptive_scale = max(MOVING_SCALE_FLOOR, self._adaptive_scale * 0.82)
                elif self._moving_lod > floor:
                    self._moving_lod = max(floor, self._moving_lod * 0.8)
                else:
                    self._adaptive_scale = max(ADAPTIVE_MIN, self._adaptive_scale * 0.82)
            elif cost < target_ms * 0.7:
                if self._adaptive_scale < MOVING_SCALE_FLOOR:
                    self._adaptive_scale = min(1.0, self._adaptive_scale * 1.06)
                elif self._moving_lod < 1.0:
                    self._moving_lod = min(1.0, self._moving_lod * 1.1)
                else:
                    self._adaptive_scale = min(1.0, self._adaptive_scale * 1.06)
            scale = base * self._adaptive_scale
        w = max(16, int(round(viewport.w * scale)))
        h = max(16, int(round(viewport.h * scale)))
        return (w, h), scale


    def _run_inner(self):
        window = spy.Window(width=self.width, height=self.height,
                            title=getattr(getattr(self, "extension", None), "title", "PERF-GS"))

        surface = self.device.create_surface(window)
        present_format = _linear_present_format(surface)
        print(f"[Viewer] surface preferred={surface.info.preferred_format} "
              f"-> presenting as {present_format}")
        surface.configure(width=self.width, height=self.height, format=present_format)
        surf_w, surf_h = self.width, self.height
        render_lock = self._render_lock   # main-loop vs on_resize vs reconfigure

        view = self.state.view()
        mouse = {"captured": False, "x": 0.0, "y": 0.0, "mode": NAV_NONE, "button": None,
                 "last_click": 0.0, "last_pos": (0.0, 0.0), "hover": (-1.0, -1.0)}
        keys = self._build_input(mouse)
        presenter = _Presenter(self.device, self._slang_session)

        use_studio = studio.available()
        ui = None
        panel = None
        if use_studio:
            try:
                ui = self._build_studio(keys, window)
                print(f"[Viewer] studio UI ready (display scale {ui.scale:.2f}x)")
            except Exception as error:  # noqa: BLE001 - fall back to the classic panel
                report_exception("[Viewer] studio UI unavailable, using the classic panel", error)
                ui = None
        if ui is None:
            panel = self._build_panel(view, keys)
            print(f"[Viewer] panel: {panel.dock.thickness_px:.0f}px wide "
                  f"(display scale {panel.dock.scale:.2f}x)")
            keys.press(spy.KeyCode.f1, panel.toggle)
        else:
            keys.press(spy.KeyCode.f1, ui.toggle_sidebar)
            keys.press(spy.KeyCode.f2, ui.toggle_shortcuts)
            keys.press(spy.KeyCode.o, lambda: self._ctrl_shortcut(keys, "browse"))
            keys.press(spy.KeyCode.e, lambda: self._ctrl_shortcut(keys, "export"))
            keys.press(spy.KeyCode.s, lambda: self._ctrl_shortcut(keys, "save_project"))

        viewport = Rect(0.0, 0.0, float(self.width), float(self.height))
        frame = studio.FrameInfo()
        cursor = {"shape": None}
        pivot = {"until": 0.0}

        def in_viewport(x: float, y: float) -> bool:
            return (viewport.x <= x < viewport.x + viewport.w
                    and viewport.y <= y < viewport.y + viewport.h)

        def set_cursor(shape) -> None:
            if shape is not None and shape != cursor["shape"]:
                try:
                    window.cursor_shape = shape
                    cursor["shape"] = shape
                except Exception:  # noqa: BLE001 - cosmetic
                    pass

        def on_key(event):
            if ui is not None:
                ui.handle_keyboard(event)
                typing = ui.wants_keyboard
            else:
                typing = panel.handle_keyboard(event)
            self._ctrl_down = bool(event.has_modifier(spy.KeyModifier.ctrl))
            if typing and not event.is_key_release():
                return
            keys.handle(event)

        def drag_mode(button, ctrl: bool) -> str:
            if button == spy.MouseButton.right:
                return NAV_LOOK if ctrl else NAV_ORBIT
            return NAV_PAN

        def begin_gesture(mode: str, x: float, y: float) -> None:
            """Aim the gesture at the scene surface (orbit centre / grabbed pan point)."""
            try:
                if mode == NAV_ORBIT:
                    self._rig.begin_orbit()
                elif mode == NAV_PAN:
                    self._rig.begin_pan(x, y, viewport)
            except Exception as error:  # noqa: BLE001 - picking is a nicety, never fatal
                print(f"[Viewer] depth pick failed: {error}")

        def on_mouse(event):
            x, y = float(event.pos[0]), float(event.pos[1])
            if event.is_scroll():
                x, y = mouse["hover"]
            else:
                mouse["hover"] = (x, y)
            if ui is not None:
                over_ui = ui.handle_mouse(event) or not in_viewport(x, y)
            else:
                over_ui = panel.handle_mouse(event)
            ctrl = event.has_modifier(spy.KeyModifier.ctrl)
            measures = self.workspace.measures
            if event.is_button_down():
                if over_ui and not mouse["captured"]:
                    return
                if (ui is not None and event.button == spy.MouseButton.left and not ctrl
                        and not mouse["captured"]
                        and self.workspace.clip_press(x, y, viewport, 14.0 * ui.scale)):
                    mouse.update(captured=True, x=x, y=y, button=event.button, mode=NAV_NONE,
                                 gizmo=True)
                    mouse["press"] = None
                    return
                now = time.monotonic()
                mouse["press"] = (x, y, now, event.button)
                if (event.button == spy.MouseButton.left and now - mouse["last_click"] < DOUBLE_CLICK_S
                        and abs(x - mouse["last_pos"][0]) + abs(y - mouse["last_pos"][1]) < 6):
                    if measures.tool:
                        measures.finish()
                    else:
                        self._rig.frame_scene()
                    mouse["last_click"] = 0.0
                elif event.button == spy.MouseButton.left:
                    mouse["last_click"], mouse["last_pos"] = now, (x, y)
                mode = drag_mode(event.button, ctrl)
                mouse.update(captured=True, x=x, y=y, button=event.button, mode=mode)
                if ui is not None:
                    begin_gesture(mode, x, y)
                return
            if event.is_button_up():
                if mouse.get("gizmo"):
                    if event.button == mouse["button"]:
                        self.workspace.clip_release()
                        mouse.update(captured=False, mode=NAV_NONE, button=None, gizmo=False)
                    return
                press = mouse.get("press")
                clicked = (press is not None and press[3] == event.button
                           and abs(x - press[0]) + abs(y - press[1]) < 5
                           and time.monotonic() - press[2] < 0.5)
                if mouse["captured"] and event.button == mouse["button"]:
                    mouse.update(captured=False, mode=NAV_NONE, button=None)
                mouse["press"] = None
                if clicked and ui is not None and (measures.tool or self.workspace.inspect):
                    if event.button == spy.MouseButton.left and not ctrl:
                        try:
                            self.workspace.click(x, y, viewport)
                        except Exception as error:  # noqa: BLE001 - picking must not kill input
                            print(f"[Viewer] measurement pick failed: {error}")
                    elif event.button == spy.MouseButton.right and measures.draft is not None:
                        measures.finish()
                return
            if event.is_scroll():
                if over_ui:
                    return
                steps = float(event.scroll.y)
                if event.has_modifier(spy.KeyModifier.shift):
                    self._rig.cam.adjust_speed(steps)
                    self.state.notify(f"Fly speed {self._rig.cam.speed:.3g} /s")
                else:
                    self._rig.before_zoom()
                    self._rig.nav.add_zoom(steps)
                    pivot["until"] = time.monotonic() + PIVOT_FADE_S
                return
            if event.is_move() and not mouse["captured"] and ui is not None:
                if over_ui:
                    self.workspace.gizmo.hover = None
                else:
                    self.workspace.request_hover(x, y, viewport)
                    self.workspace.clip_hover(x, y, viewport, 14.0 * ui.scale)
            if event.is_move() and mouse.get("gizmo"):
                self.workspace.clip_drag(x, y, viewport,
                                         vertical=event.has_modifier(spy.KeyModifier.shift),
                                         snap=ctrl)
                return
            if event.is_move() and mouse["captured"]:
                dx, dy = x - mouse["x"], y - mouse["y"]
                mouse["x"], mouse["y"] = x, y
                if ui is None:
                    self._rig.cam.rotate(dx, dy)
                    self._rig.leave()
                    return
                if mouse["button"] == spy.MouseButton.right:
                    mode = drag_mode(mouse["button"], ctrl)
                    if mode != mouse["mode"]:
                        mouse["mode"] = mode
                        begin_gesture(mode, x, y)
                self._rig.nav.add(mouse["mode"], dx, dy)

        def on_drop(paths) -> None:
            folders = [str(p) for p in paths or [] if Path(p).is_dir()]
            if len(folders) > 1:
                self.state.request("survey_add_paths:" + "|".join(folders))
            elif paths:
                self.state.drop(str(paths[0]))

        def _reconfigure(w, h):
            nonlocal surf_w, surf_h
            if w <= 0 or h <= 0 or (w, h) == (surf_w, surf_h):
                return
            with self.runtime.queue_scope():
                self.runtime.wait_for_idle()
                surface.configure(width=w, height=h, format=present_format)
            surf_w, surf_h = w, h
            self.invalidate_scene()

        window_image = WindowImage(
            surface.acquire_next_image,
            lambda: _reset_surface(surface, surf_w, surf_h, present_format),
            lambda error: self._report_error("cannot draw in the window; still trying", error))
        timing = {"last": time.perf_counter(), "fps": 0.0, "ms": 0.0}
        try:
            gpu_clock = {"pool": self.device.create_query_pool(spy.QueryType.timestamp, 2)}
        except Exception:
            gpu_clock = {"pool": None}

        def render_frame(dt: float):
            nonlocal viewport
            with render_lock:
                if self._suspend.is_set():   # hub setup owns the GPU queue
                    return
                t0 = time.perf_counter()
                w, h = surf_w, surf_h
                now = time.perf_counter()
                moving = self._camera_moving
                if ui is not None:
                    frame.has_data = self._has_data
                    frame.splats = int(getattr(self, "_splat_count", 0) or view.stats.gaussians or 0)
                    frame.drawn = self._drawn_splats if self._has_data else 0
                    frame.fps, frame.frame_ms = timing["fps"], timing["ms"]
                    frame.render_size = self._scene_size if self._has_data else (0, 0)
                    frame.resolution_scale = self._scene_scale
                    frame.nav_mode = mouse["mode"] if mouse["captured"] else ""
                    frame.moving = moving
                    remaining = pivot["until"] - time.monotonic()
                    frame.pivot_flash = (1.0 if (mouse["captured"] and mouse["mode"] in (NAV_ORBIT, NAV_PAN))
                                         else max(0.0, remaining / PIVOT_FADE_S))
                    viewport = ui.build(w, h, dt, view, frame)
                else:
                    panel.layout(w, h)
                    panel.refresh()
                    viewport = Rect(0.0, 0.0, float(w), float(h))

                surface_tex = window_image.acquire()
                if surface_tex is None:      # can happen transiently on resize
                    if ui is not None:
                        from imgui_bundle import imgui
                        imgui.render()
                    return
                batch = self.runtime.command_batch("viewer_frame")
                enc = batch.encoder
                rendered = False
                if gpu_clock["pool"] is not None:
                    gpu_clock["pool"].reset()
                if self._has_data and self._scene_due(now):
                    (rw, rh), scale = self._render_size(viewport, moving)
                    if rw > self.width or rh > self.height:
                        try:
                            self._grow_frame(rw, rh)
                        except ViewerMemoryError:
                            fit = min(self.width / rw, self.height / rh)
                            rw = max(1, min(self.width, int(rw * fit)))
                            rh = max(1, min(self.height, int(rh * fit)))
                    self._pipeline.rasterizer.set_frame_size(rw, rh)
                    camera = self._rig.camera(rw, rh, viewport.w / max(1.0, viewport.h))
                    pool = gpu_clock["pool"]
                    if pool is not None:
                        enc.write_timestamp(pool, 0)
                    ws = self.workspace
                    clip_box = ws.clip.raster(ws.vertical())
                    self._pipeline.rasterizer.clip_box = clip_box
                    lod = self._lod_count(moving, camera)
                    self._drawn_splats = self._splat_count if lod is None else lod
                    counter = self._pipeline.buffers.primitive.active_count.storage
                    if lod is not None:
                        enc.upload_buffer_data(counter, 0, np.array([lod], dtype=np.uint32))
                    with self._pipeline.commands.attached(batch):
                        self._pipeline.rasterize(camera)
                    if lod is not None:
                        enc.upload_buffer_data(counter, 0, np.array([self._splat_count],
                                                                    dtype=np.uint32))
                    if (self._compare is not None and ws.compare_split >= 0.0
                            and (rw > self._compare.width or rh > self._compare.height)):
                        self._compare = self._compare_pipeline(self._compare_data)
                    if self._compare is not None and ws.compare_split >= 0.0:
                        self._compare.rasterizer.set_frame_size(rw, rh)
                        self._compare.rasterizer.clip_box = clip_box
                        with self._compare.commands.attached(batch):
                            self._compare.rasterize(camera)
                    if pool is not None:
                        enc.write_timestamp(pool, 1)
                    self._scene_dirty.clear()
                    self._last_scene_s = now
                    self._scene_reduced = moving and (lod != self._lod_count(False, camera)
                                                      or scale < self._full_scale() - 1e-3)
                    self._scene_size, self._scene_scale = (rw, rh), scale
                    self._camera_signature = self._camera_state(viewport)
                    rendered = True
                presenter.ensure(w, h)
                comparing = self._compare is not None and self.workspace.compare_split >= 0.0
                present = presenter.record(
                    enc, source=self._pipeline.buffers.raster.output_image,
                    src_size=self._scene_size, viewport=viewport, has_scene=self._has_data,
                    background=self.view_settings.background,
                    compare=self._compare.buffers.raster.output_image if comparing else None,
                    compare_size=self._scene_size,
                    compare_split=self.workspace.compare_split if comparing else -1.0)
                enc.blit(surface_tex, present)
                if ui is not None:
                    ui.render(surface_tex, enc)
                else:
                    panel.begin(w, h, window)
                    panel.end(surface_tex, enc)
                submit = self.runtime.submit(batch, after_submit=surface.present)
                self.runtime.wait_for_submit(submit)
                if rendered:
                    cost = None
                    if gpu_clock["pool"] is not None:
                        try:
                            ts = gpu_clock["pool"].get_timestamp_results(0, 2)
                            cost = max(0.0, (ts[1] - ts[0]) * 1000.0)
                        except Exception:
                            gpu_clock["pool"] = None
                    if cost is None:
                        cost = (time.perf_counter() - t0) * 1000.0
                    # The last frame's own cost: a smoothed one lags behind each cut, so the
                    # controller kept lowering the quality frames after it was fast enough.
                    self._scene_cost_ms = cost
                    try:
                        self._check_sort_overflow()
                    except Exception as exc:
                        print(f"[Viewer] sort-buffer check failed: {exc}")
                if self._grab.is_set():
                    self._grab.clear()
                    self._save_frame()

        def on_resize(w, h):
            if self._suspend.is_set():
                return
            try:
                _reconfigure(w, h)
                render_frame(1.0 / 60.0)
            except Exception as e:
                self._report_error("resize failed", e)

        window.on_keyboard_event = on_key
        window.on_mouse_event = on_mouse
        window.on_resize = on_resize
        if self._hub:
            window.on_drop_files = on_drop

        watcher = _ShaderWatcher(
            self.device, self._pipeline, self.runtime,
            on_reload=self.invalidate_scene) if self.hot_reload else None
        last_time = time.perf_counter()
        failures = 0

        def _reset_surface(surface, w, h, fmt) -> None:
            with self.runtime.queue_scope():
                self.runtime.wait_for_idle()
                surface.configure(width=w, height=h, format=fmt)
            self.invalidate_scene()

        def _recover_frame(surface, w, h, fmt, ui) -> None:
            if ui is not None:
                try:
                    from imgui_bundle import imgui
                    imgui.render()
                except Exception:            # noqa: BLE001 - it was already closed
                    pass
            try:
                _reset_surface(surface, w, h, fmt)
            except Exception as error:      # noqa: BLE001
                print(f"[Viewer] surface reset after a failed frame failed: {error}")
                self.invalidate_scene()

        try:
            while not window.should_close() and not self._stop_event.is_set():
                self._run_main_thread_calls()
                window.process_events()
                if self._suspend.is_set():  # hub setup owns the GPU queue right now
                    time.sleep(0.02)
                    continue
                if watcher:
                    watcher.poll()

                _reconfigure(window.width, window.height)

                now = time.perf_counter()
                dt = min(now - last_time, 0.1)
                last_time = now
                if dt > 0:
                    inst = 1.0 / dt
                    timing["fps"] = inst if timing["fps"] == 0.0 else 0.9 * timing["fps"] + 0.1 * inst
                    timing["ms"] = dt * 1000.0 if timing["ms"] == 0.0 else 0.9 * timing["ms"] + 0.1 * dt * 1000.0

                nav = self._rig.nav
                nav.smoothing = self.view_settings.smoothing
                nav.invert_zoom = self.view_settings.invert_zoom
                nav.orbit_deg_per_px = 0.25 * self.view_settings.orbit_speed
                nav.look_deg_per_px = 0.12 * self.view_settings.orbit_speed
                boost = 4.0 if "shift" in keys.held else 1.0
                if (self.workspace.fly is not None or self.workspace.tour >= 0) and (
                        keys.held & MOVE_TAGS or nav.pending):
                    self.workspace.stop_tour()
                self.workspace.update(dt)
                if self._rig.advance(keys.held, dt, viewport_h=viewport.h, boost=boost):
                    if nav.pending or mouse["captured"]:
                        pivot["until"] = time.monotonic() + PIVOT_FADE_S
                if self._has_data and not mouse["captured"]:
                    self.workspace.update_hover()
                signature = self._camera_state(viewport)
                self._camera_moving = (signature != self._camera_signature) or nav.pending
                if not self._camera_moving and self._has_data and self._scene_reduced:
                    self.invalidate_scene()
                view.sample()   # the frame's single, consistent state snapshot

                if ui is not None:
                    if mouse["captured"]:
                        set_cursor({NAV_PAN: spy.CursorShape.hand}.get(mouse["mode"],
                                                                       spy.CursorShape.crosshair))
                    else:
                        set_cursor(ui.cursor_shape() or spy.CursorShape.arrow)

                try:
                    render_frame(dt)
                    self._last_error = None
                    failures = 0
                except Exception as e:
                    failures += 1
                    if failures >= MAX_FRAME_FAILURES:
                        self._report_error("frame failed; viewer stopped", e)
                        self._stop_event.set()
                        break
                    self._report_error("frame failed; recovering", e)
                    _recover_frame(surface, surf_w, surf_h, present_format, ui)

                interval = self._training_frame_interval()
                if interval:
                    interval = interval if self._camera_moving else max(interval, 1.0 / TRAINING_UI_FPS)
                remaining = interval - (time.perf_counter() - now)
                if remaining > 0:
                    self._stop_event.wait(remaining)

            if window.should_close():
                self._closed_by_user.set()
        finally:
            try:
                window.close()
            except Exception as error:
                self._report_error("closing the window failed", error)

    def _ctrl_shortcut(self, keys: InputMap, command: str) -> None:
        """Ctrl+O / Ctrl+E: plain O/E are fly keys, so only act with Ctrl held."""
        if not getattr(self, "_ctrl_down", False):
            return
        snap = self.state.snapshot()
        if command == "browse" and self._hub and "shift" in keys.held and not snap.busy:
            self.state.request("open_project")
        elif command == "browse" and self._hub and snap.can_drop:
            self.state.request("browse")
        elif command == "export" and snap.can_export:
            self.state.request("export")
        elif (command == "save_project" and self._hub and not snap.training_live
              and (snap.has_dataset or snap.has_result)):
            self.state.request("save_project")


class WindowImage:
    """The window's next image to draw into. Windows can take it away for a moment (a resize, a
    display change, a locked screen): the surface is then set up again and the frame skipped,
    and only a loss that lasts is reported."""

    PATIENCE_S = 5.0
    RETRY_S = 0.25

    def __init__(self, acquire, reset, report, clock=time.monotonic) -> None:
        self._acquire, self._reset, self._report, self._clock = acquire, reset, report, clock
        self._lost_at: float | None = None
        self._retry_at = 0.0
        self._reported = False

    def acquire(self):
        """The image, or None to skip this frame."""
        now = self._clock()
        if self._lost_at is not None and now < self._retry_at:
            return None
        try:
            if self._lost_at is not None:
                self._reset()
            image = self._acquire()
        except RuntimeError as error:
            if self._lost_at is None:
                self._lost_at = now
                return None
            self._retry_at = now + self.RETRY_S
            if now - self._lost_at > self.PATIENCE_S and not self._reported:
                self._reported = True
                self._report(error)
            return None
        self._lost_at, self._reported = None, False
        return image


__all__ = [
    "FlyCamera",
    "MOVE_TAGS",
    "ROLL_SPEED_DEG_S",
    "TRAINING_SCENE_FPS",
    "Viewer",
    "_CameraRig",
    "_build_proj_matrix",
    "_build_view_matrix",
    "_copy_splats",
    "_fovy_from_proj",
    "_linear_present_format",
]
