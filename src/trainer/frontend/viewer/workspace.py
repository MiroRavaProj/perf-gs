# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The user's work on a scene, beside the splats: measurements, georeference, saved views,
the clip box, the minimap state and cursor picking.

Lives on the viewer (render thread); the project file (:mod:`trainer.frontend.project`)
saves and restores it. GPU-free: the model's splat centres arrive through ``read_means``.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from trainer.frontend.geo import LOCAL, Georef, format_world, is_projected
from trainer.frontend.project import Project, SavedView
from trainer.frontend.refine import RefineOptions
from trainer.frontend.viewer import measure as M
from trainer.frontend.viewer.measure import MeasureSet, pick_surface
from trainer.frontend.viewer.tools import ClipBox, ClipGizmo, FlyTo, Handle, view_matrix

#: Splat centres kept for picking: enough for cm-level hits, cheap enough per click.
PICK_BUDGET = 2_000_000
HOVER_INTERVAL_S = 0.12


@dataclass(frozen=True)
class PhotoHit:
    """A dataset photo that sees a picked point: where in the photo, how well, how far."""

    set_index: int
    index: int
    name: str
    u: float          # 0..1 across the photo
    v: float          # 0..1 down the photo
    distance: float
    score: float


def photos_seeing(sets, point, *, limit: int = 24) -> list[PhotoHit]:
    """The photos whose frustum contains ``point``, best first (near the image centre, near
    the camera). Occlusion is not tested: a photo behind a wall still lists the point."""
    p = np.append(np.asarray(point, dtype=np.float64), 1.0)
    hits = []
    for si, cam_set in enumerate(sets):
        for ci, (name, cam) in enumerate(cam_set.cameras):
            v = np.asarray(cam.view_matrix, dtype=np.float64) @ p
            if v[2] <= 1e-6:
                continue
            c = np.asarray(cam.proj_matrix, dtype=np.float64) @ v
            if abs(c[3]) < 1e-12:
                continue
            x, y = c[0] / c[3], c[1] / c[3]
            if abs(x) > 1.0 or abs(y) > 1.0:
                continue
            centrality = 1.0 - 0.5 * (x * x + y * y)
            dist = float(np.linalg.norm(v[:3]))
            hits.append(PhotoHit(si, ci, name, (x + 1) * 0.5, (y + 1) * 0.5, dist,
                                 centrality / (1.0 + dist)))
    hits.sort(key=lambda h: -h.score)
    seen, out = set(), []
    for h in hits:                       # the same photo can sit in the train and eval sets
        if h.name in seen:
            continue
        seen.add(h.name)
        out.append(h)
    return out[:limit]


@dataclass
class ProductOptions:
    """Settings of the rendered products (orthophoto, video, quality check)."""

    ortho_gsd: float = 0.0           # scene units per pixel; 0 = from ortho_max_px
    ortho_max_px: int = 8000         # longest side when the GSD is automatic
    ortho_dem: bool = True
    dem_factor: float = 4.0          # DEM cell = this x the orthophoto GSD
    video_size: tuple[int, int] = (1920, 1080)
    video_fps: float = 30.0
    video_fly_s: float = 3.0
    video_hold_s: float = 1.0
    quality_px: int = 480


@dataclass
class MapState:
    """The minimap: shown, basemap source ("" = none, nothing is downloaded), scale."""

    visible: bool = True
    source: str = ""
    metres_per_px: float = 0.0       # 0 = fit the scene
    size: float = 260.0
    opacity: float = 1.0

    def to_json(self) -> dict:
        return {"visible": self.visible, "source": self.source,
                "metres_per_px": self.metres_per_px, "size": self.size}

    def load_json(self, data: dict | None) -> None:
        data = data or {}
        self.visible = bool(data.get("visible", True))
        self.source = str(data.get("source", ""))
        self.metres_per_px = float(data.get("metres_per_px", 0.0))
        self.size = float(data.get("size", 260.0))


class Workspace:
    def __init__(self, rig, *, read_means: Callable[[], np.ndarray | None] | None = None,
                 invalidate: Callable[[], None] = lambda: None,
                 notify: Callable[[str], None] = lambda _m: None) -> None:
        self.rig = rig
        self.measures = MeasureSet()
        self.georef = Georef()
        self.views: list[SavedView] = []
        self.clip = ClipBox()
        self.gizmo = ClipGizmo(self.clip)
        self.clip_edit = True            # show the box's handles in the view and on the map
        self.refine = RefineOptions()    # the "Refine details" pass the panel queues
        # Photo inspector: click the model, see the photos that saw that spot.
        self.inspect = False
        self.inspect_point: np.ndarray | None = None
        self.inspect_hits: list[PhotoHit] = []
        self.image_dir = ""              # the dataset's photo folder (set by the hub)
        self.overlay: PhotoHit | None = None    # photo drawn over the matching render
        self.overlay_opacity = 0.5
        self.overlay_split = 0.5         # swipe: photo left of this fraction, render right
        self.overlay_mode = "swipe"      # "swipe" or "blend"
        self.photo_quality: dict[str, float] = {}   # image name -> PSNR dB (quality check)
        self.compare_split = -1.0        # before/after divider (0..1 of the view; < 0 off)
        self.products = ProductOptions()
        self.compare_label = ""
        # Level of detail (models sorted by importance): fraction drawn while moving / at rest.
        self.lod_moving = 0.35
        self.lod_static = 1.0
        self.map = MapState()
        self.fly: FlyTo | None = None
        self.tour: int = -1             # index of the saved view the tour is heading to
        self.tour_hold_s = 1.5
        self.tour_fly_s = 2.5
        self._tour_wait = 0.0
        self.model_path = ""
        self.show_labels = True
        self.hover: np.ndarray | None = None
        self._read_means = read_means
        self._invalidate = invalidate
        self._notify = notify
        self._points: np.ndarray | None = None
        self._points_dirty = True
        self._hover_req: tuple | None = None
        self._hover_at = 0.0
        self.revision = 0

    # ---- frame / georeference --------------------------------------------------------------

    def vertical(self) -> np.ndarray:
        """World "up": Z in a projected CRS, else the cameras' gravity estimate."""
        if is_projected(self.georef.crs):
            return np.array([0.0, 0.0, 1.0])
        down = getattr(self.rig.cam, "world_down", None)
        if down is not None:
            return -np.asarray(down, dtype=np.float64)
        return np.array([0.0, 0.0, 1.0])

    def set_georef(self, origin=None, crs: str | None = None) -> None:
        if origin is not None:
            self.georef.origin = tuple(float(v) for v in origin)
        if crs is not None:
            self.georef.crs = crs
        if is_projected(self.georef.crs):
            # Survey CRSs are Z-up: orbit and level against true vertical, not the photo estimate.
            self.rig.cam.set_world_down(np.array([0.0, 0.0, -1.0]))
        self.revision += 1
        self._invalidate()

    def unit(self) -> str:
        return self.measures.unit(self.georef.georeferenced)

    def scale(self) -> float:
        return 1.0 if self.georef.georeferenced and not self.measures.calibrated else self.measures.scale

    # ---- picking --------------------------------------------------------------------------

    def model_changed(self) -> None:
        self._points_dirty = True

    def points(self) -> np.ndarray | None:
        if self._points_dirty and self._read_means is not None:
            self._points_dirty = False
            try:
                pts = self._read_means()
            except Exception as error:     # noqa: BLE001 - fall back to the SfM points
                print(f"[Viewer] could not read splat centres for picking: {error}")
                pts = None
            if pts is not None and len(pts):
                if len(pts) > PICK_BUDGET:
                    idx = np.random.default_rng(0).choice(len(pts), PICK_BUDGET, replace=False)
                    pts = pts[idx]
                self._points = np.ascontiguousarray(pts, dtype=np.float32)
        if self._points is not None:
            return self._points
        return getattr(self.rig, "_pick", None)

    def pick(self, px: float, py: float, viewport) -> np.ndarray | None:
        """The model surface under viewport pixel (px, py), in the local frame."""
        pts = self.points()
        if pts is None:
            return None
        if self.clip.enabled:
            pts = pts[self.clip.mask(pts, self.vertical())]
        direction = self.rig.ray(px, py, viewport)
        pixel_angle = math.radians(self.rig.fovy) / max(1.0, float(viewport.h))
        t = pick_surface(pts, self.rig.cam.eye, direction, pixel_angle=pixel_angle,
                         min_dist=self.rig.cam.min_dist)
        if t is None:
            return None
        return np.asarray(self.rig.cam.eye, dtype=np.float64) + direction * t

    def request_hover(self, px: float, py: float, viewport) -> None:
        self._hover_req = (px, py, viewport)

    def update_hover(self) -> None:
        """Pick under the resting cursor a few times a second (status-bar coordinates)."""
        if self._hover_req is None or time.monotonic() - self._hover_at < HOVER_INTERVAL_S:
            return
        req, self._hover_req = self._hover_req, None
        self._hover_at = time.monotonic()
        try:
            self.hover = self.pick(*req)
        except Exception:      # noqa: BLE001 - a readout must never break the frame
            self.hover = None

    def hover_text(self) -> str:
        return format_world(self.georef, self.hover) if self.hover is not None else ""

    # ---- measuring -------------------------------------------------------------------------

    def click(self, px: float, py: float, viewport) -> bool:
        """A left click with a measuring tool (add the picked point) or the photo inspector
        (list the photos of the picked spot). False if nothing was hit."""
        if not self.measures.tool and self.inspect:
            p = self.pick(px, py, viewport)
            if p is None:
                self._notify("No surface under the cursor")
                return False
            self.inspect_point = p
            self.inspect_hits = photos_seeing(self.rig.sets, p)
            self.revision += 1
            if not self.inspect_hits:
                self._notify("No photo sees this spot")
            return True
        if not self.measures.tool:
            return False
        p = self.pick(px, py, viewport)
        if p is None:
            self._notify("No surface under the cursor")
            return False
        done = self.measures.add_point(p)
        if done is not None:
            self._notify(f"{done.kind.capitalize()} #{done.ident} added")
        return True

    # ---- clip box handles --------------------------------------------------------------------

    @property
    def clip_editing(self) -> bool:
        return bool(self.clip.enabled and self.clip_edit)

    def clip_handles(self, viewport) -> list[tuple[Handle, tuple[float, float] | None]]:
        """The 3D view's clip-box handles in window pixels (None: behind the camera)."""
        project = self.projector(viewport)
        out = []
        for handle, p in self.gizmo.positions(self.vertical()):
            q = project(p)
            out.append((handle, None if q is None else (q[0], q[1])))
        return out

    def clip_press(self, px: float, py: float, viewport, radius: float = 14.0) -> bool:
        """Grab the handle under the cursor; True if one was taken (the camera stays put)."""
        if not self.clip_editing:
            return False
        handle = self.gizmo.hit(self.clip_handles(viewport), px, py, radius)
        if handle is None:
            return False
        self.rig.leave()
        return self.gizmo.begin(handle, self.rig.cam.eye, self.rig.ray(px, py, viewport),
                                self.vertical())

    def clip_drag(self, px: float, py: float, viewport, *, vertical: bool = False,
                  snap: bool = False) -> None:
        if self.gizmo.drag(self.rig.cam.eye, self.rig.ray(px, py, viewport),
                           vertical=vertical, snap=snap):
            self.revision += 1
            self._invalidate()

    def clip_drag_ray(self, origin, direction, *, snap: bool = False) -> None:
        if self.gizmo.drag(origin, direction, snap=snap):
            self.revision += 1
            self._invalidate()

    def clip_release(self) -> None:
        self.gizmo.end()

    def clip_hover(self, px: float, py: float, viewport, radius: float = 14.0) -> None:
        self.gizmo.hover = (self.gizmo.hit(self.clip_handles(viewport), px, py, radius)
                            if self.clip_editing else None)

    def plan_ray(self, point) -> tuple[np.ndarray, np.ndarray]:
        """A straight-down ray through a plan point (minimap editing reuses the 3D gizmo)."""
        up = self.vertical()
        p = np.asarray(point, dtype=np.float64)
        span = float(np.max(self.clip.half)) * 10.0 + 10.0
        return p + up * (span + abs(float((p - self.clip.center) @ up))), -up

    # ---- views and animation ---------------------------------------------------------------

    def current_view(self, name: str = "View") -> SavedView:
        cam = self.rig.cam
        return SavedView(name=name, eye=tuple(map(float, cam.eye)),
                         forward=tuple(map(float, cam.forward)), up=tuple(map(float, cam.up)),
                         pivot_dist=float(cam.pivot_dist), fovy=float(self.rig.fovy))

    def save_view(self, name: str | None = None) -> SavedView:
        view = self.current_view(name or f"View {len(self.views) + 1}")
        self.views.append(view)
        self.revision += 1
        return view

    def go_to(self, view: SavedView, duration: float = 0.9) -> None:
        cam = self.rig.cam
        self.rig.leave()
        self.rig.fovy = view.fovy
        self.fly = FlyTo((cam.eye, cam.forward, cam.up, cam.pivot_dist),
                         (view.eye, view.forward, view.up, view.pivot_dist), duration)

    def fly_to_point(self, target, *, keep_height: bool = True, duration: float = 0.8) -> None:
        """Move the camera so it looks at ``target`` from its current direction and distance."""
        cam = self.rig.cam
        target = np.asarray(target, dtype=np.float64)
        if keep_height:
            up = self.vertical()
            pivot = cam.pivot
            target = target - up * float(np.dot(target - pivot, up))
        offset = target - cam.pivot
        end = (cam.eye + offset, cam.forward, cam.up, cam.pivot_dist)
        self.rig.leave()
        self.fly = FlyTo((cam.eye, cam.forward, cam.up, cam.pivot_dist), end, duration)

    def start_tour(self) -> bool:
        """Fly through the saved views in order, pausing at each (any navigation stops it)."""
        if len(self.views) < 2:
            return False
        self.tour = 0
        self._tour_wait = 0.0
        self.go_to(self.views[0], self.tour_fly_s)
        return True

    def stop_tour(self) -> None:
        self.tour = -1
        self.fly = None

    def show_photo(self, hit: PhotoHit) -> None:
        """Look through ``hit``'s camera and lay its photo over the render (compare them)."""
        self.rig.set_index = hit.set_index
        self.rig.snap_to(hit.index)
        self.overlay = hit
        self.revision += 1

    def photo_path(self, name: str):
        from pathlib import Path
        if not self.image_dir:
            return None
        path = Path(self.image_dir) / name
        return path if path.is_file() else None

    def update_surfaces(self) -> None:
        """Compute volumes / sections whose numbers are missing (finished, or loaded)."""
        for m in self.measures.items:
            if m.kind in M.SURFACE_KINDS and not m.extra.get("_done"):
                self.compute_surface(m)

    def compute_surface(self, m) -> None:
        pts = self.points()
        up = self.vertical()
        keep = {k: m.extra[k] for k in ("mode", "width_set") if k in m.extra}
        if m.kind == M.VOLUME:
            res = M.surface_volume(pts, m.array(), up, base=keep.get("mode", "plane"))
        else:
            res = M.section_profile(pts, m.points[0], m.points[1], up,
                                    width=keep.get("width_set"))
        m.extra = {**res, **keep, "_done": True}
        self.measures._touch()

    def update(self, dt: float) -> bool:
        """Advance a running fly-to (and tour); True if the camera moved."""
        if self.measures.items:
            self.update_surfaces()
        if self.overlay is not None and getattr(self.rig, "index", -1) < 0:
            self.overlay = None              # navigated away from the photo's viewpoint
        if self.fly is None and self.tour >= 0:
            self._tour_wait += dt
            if self._tour_wait >= self.tour_hold_s:
                self._tour_wait = 0.0
                self.tour = (self.tour + 1) % len(self.views) if self.views else -1
                if self.tour >= 0:
                    self.go_to(self.views[self.tour], self.tour_fly_s)
        if self.fly is None:
            return False
        eye, fwd, up, pivot = self.fly.step(dt)
        self.rig.cam.set_from_view_matrix(view_matrix(eye, fwd, up))
        self.rig.cam.pivot_dist = pivot
        if self.fly.done:
            self.fly = None
        return True

    # ---- projection helpers for overlays ------------------------------------------------------

    def projector(self, viewport) -> Callable[[np.ndarray], tuple[float, float, float] | None]:
        """Local point -> (x, y, depth) in window pixels, or None behind the camera."""
        cam = self.rig.cam
        eye = np.asarray(cam.eye, dtype=np.float64)
        r, u, f = (np.asarray(v, dtype=np.float64) for v in (cam.right, cam.up, cam.forward))
        tan_half = math.tan(math.radians(self.rig.fovy) * 0.5)
        w, h = max(1.0, float(viewport.w)), max(1.0, float(viewport.h))
        aspect = w / h

        def project(p) -> tuple[float, float, float] | None:
            d = np.asarray(p, dtype=np.float64) - eye
            z = float(d @ f)
            if z <= 1e-6:
                return None
            nx = float(d @ r) / (z * tan_half * aspect)
            ny = float(d @ u) / (z * tan_half)
            return (viewport.x + (nx + 1.0) * 0.5 * w, viewport.y + (ny + 1.0) * 0.5 * h, z)
        return project

    def metres_per_pixel_at_pivot(self, viewport_h: float) -> float:
        dist = max(self.rig.cam.pivot_dist, 1e-9)
        return 2.0 * dist * math.tan(math.radians(self.rig.fovy) * 0.5) / max(1.0, viewport_h) * self.scale()

    # ---- project round trip -----------------------------------------------------------------

    def to_project(self, project: Project) -> Project:
        project.origin = tuple(float(v) for v in self.georef.origin)
        project.crs = self.georef.crs
        project.camera = self.current_view("Camera")
        project.views = list(self.views)
        project.measurements = self.measures.to_json()
        project.clip = self.clip.to_json()
        project.basemap = self.map.to_json()
        return project

    def from_project(self, project: Project, *, animate: bool = False) -> None:
        self.set_georef(project.origin, project.crs or LOCAL)
        self.views = list(project.views)
        self.measures.load_json(project.measurements)
        self.clip.load_json(project.clip)
        self.map.load_json(project.basemap)
        if project.camera is not None:
            if animate:
                self.go_to(project.camera)
            else:
                cam = project.camera
                self.rig.leave()
                self.rig.cam.set_from_view_matrix(view_matrix(cam.eye, cam.forward, cam.up))
                self.rig.cam.pivot_dist = cam.pivot_dist
                self.rig.fovy = cam.fovy
        self.revision += 1
        self._invalidate()

    def reset(self) -> None:
        """A new dataset: forget the previous scene's work (not the map preferences)."""
        self.measures.clear()
        self.measures.reset_calibration()
        self.views.clear()
        self.clip = ClipBox()
        self.gizmo = ClipGizmo(self.clip)
        self.georef = Georef()
        self.fly = None
        self.hover = None
        self.inspect_point, self.inspect_hits, self.overlay = None, [], None
        self.photo_quality = {}
        self.model_path = ""
        self._points = None
        self._points_dirty = True
        self.revision += 1
