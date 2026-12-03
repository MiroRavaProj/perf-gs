# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Studio UI for the scene tools: project menu, measuring toolbar and overlays, minimap with an
optional basemap, compass, scale bar, saved views, clip box and georeference panels.

Owned by :class:`~trainer.frontend.viewer.ui.studio.StudioUI`, drawing with its fonts, colours
and widget helpers; state lives in the viewer's :class:`~trainer.frontend.viewer.workspace.Workspace`.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from trainer.frontend import geo
from trainer.frontend.viewer import measure as M
from trainer.frontend.viewer.basemap import SOURCE_MAP, SOURCES, TileCache

if TYPE_CHECKING:
    from trainer.frontend.viewer.ui.studio import StudioUI
    from trainer.frontend.viewer.workspace import Workspace

TOOL_ICONS = {"": "ARROW_POINTER", M.POINT: "LOCATION_DOT", M.DISTANCE: "RULER",
              M.POLYLINE: "ROUTE", M.AREA: "DRAW_POLYGON", M.HEIGHT: "RULER_VERTICAL"}
TOOL_HINTS = {"": "Navigate", M.POINT: "Point / note (click)",
              M.DISTANCE: "Distance (click two points)",
              M.POLYLINE: "Polyline (click points, double-click / Enter to finish)",
              M.AREA: "Area (click the outline, double-click / Enter to close)",
              M.HEIGHT: "Height difference (click two points)"}
MAX_TILES = 48


def _nice_length(target: float) -> float:
    """The 1-2-5 round number nearest below ``target``."""
    if target <= 0 or not math.isfinite(target):
        return 0.0
    base = 10.0 ** math.floor(math.log10(target))
    for k in (5.0, 2.0, 1.0):
        if base * k <= target:
            return base * k
    return base


class SceneToolsUI:
    def __init__(self, studio: StudioUI, workspace: Workspace, *,
                 request: Callable[[str], None], invalidate: Callable[[], None],
                 recent: Callable[[], list[str]] = lambda: []) -> None:
        self.st = studio
        self.ws = workspace
        self._request = request
        self._invalidate = invalidate
        self._recent = recent
        self._tiles: TileCache | None = None
        self._calib_m = 10.0
        self._view_name = ""
        self._utm_zone = 32
        self._utm_south = False
        self._cam_cache: tuple[int, np.ndarray] | None = None
        self.hovering_map = False
        self._map_press: tuple[float, float] | None = None
        self._map_drag = False
        self._map_hover = None
        self._box_cams: tuple | None = None
        self._shown = False         # the viewport tools drew last frame (a model is on screen)

    # ---- helpers -----------------------------------------------------------------------------

    def _icon(self, name: str) -> str:
        from trainer.frontend.viewer.ui.studio import ICON
        return getattr(ICON, name)

    def _u32(self, *c):
        from trainer.frontend.viewer.ui.studio import _u32
        return _u32(*c)

    def _changed(self) -> None:
        self._invalidate()

    # ---- menus -------------------------------------------------------------------------------

    def file_menu(self, view) -> None:
        """Project entries at the top of the File menu (hub only)."""
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui.studio import _label
        I = self._icon
        if imgui.menu_item_simple(_label(I("FILE"), "Open project or model..."), "Ctrl+Shift+O",
                                  False, not view.busy):
            self._request("open_project")
        recent = self._recent()
        if imgui.begin_menu(_label(I("CLOCK_ROTATE_LEFT"), "Recent projects"), bool(recent)):
            for path in recent:
                if imgui.menu_item_simple(path.replace("\\", "/").rsplit("/", 1)[-1], None, False,
                                          not view.busy):
                    self._request(f"open_recent:{path}")
                if imgui.is_item_hovered():
                    imgui.set_tooltip(path)
            imgui.end_menu()
        has_work = view.has_dataset or view.has_result
        if imgui.menu_item_simple(_label(I("FLOPPY_DISK"), "Save project"), "Ctrl+S", False,
                                  has_work and not view.training_live):
            self._request("save_project")
        if imgui.menu_item_simple("      Save project as...", None, False,
                                  has_work and not view.training_live):
            self._request("save_project_as")
        imgui.separator()
        if imgui.menu_item_simple(_label(I("DOWNLOAD"), "Export measurements..."), None, False,
                                  bool(self.ws.measures.items)):
            self._request("export_measurements")
        imgui.separator()

    def tools_menu(self) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui.studio import _label
        ws, I = self.ws, self._icon
        if not imgui.begin_menu("Tools"):
            return
        for tool in ("", *M.KINDS):
            label = _label(I(TOOL_ICONS[tool]), M.LABELS.get(tool, "Navigate"))
            if imgui.menu_item_simple(label, None, ws.measures.tool == tool):
                ws.measures.set_tool(tool)
        imgui.separator()
        if imgui.menu_item_simple(_label(I("BOOKMARK"), "Save current view"), "B"):
            ws.save_view()
        if imgui.menu_item_simple(_label(I("PLAY"), "Play saved-view tour"), None, ws.tour >= 0,
                                  len(ws.views) >= 2):
            ws.stop_tour() if ws.tour >= 0 else ws.start_tour()
        imgui.separator()
        if imgui.menu_item_simple(_label(I("CROP"), "Clip box"), None, ws.clip.enabled):
            self._toggle_clip()
        if imgui.menu_item_simple(_label(I("MAP"), "Minimap"), None, ws.map.visible):
            ws.map.visible = not ws.map.visible
        if imgui.begin_menu(_label(I("LAYER_GROUP"), "Basemap")):
            if imgui.menu_item_simple("None (offline)", None, not ws.map.source):
                ws.map.source = ""
            for src in SOURCES:
                ok = ws.georef.georeferenced
                text = src.label + (f"  ({src.region})" if src.region else "")
                if imgui.menu_item_simple(text, None, ws.map.source == src.key, ok):
                    ws.map.source = src.key
                    ws.map.visible = True
            if not ws.georef.georeferenced:
                imgui.text_disabled("Set a georeference (CRS) first")
            imgui.end_menu()
        imgui.end_menu()

    def _box_around_view(self) -> None:
        """A box at the orbit pivot, as wide as a third of the view: a quick start for
        isolating what you are looking at."""
        ws = self.ws
        cam = ws.rig.cam
        width = max(ws.metres_per_pixel_at_pivot(max(1.0, float(self.st._viewport.h)))
                    / max(ws.scale(), 1e-12) * float(self.st._viewport.h) * 0.33, 1e-3)
        ws.clip.center = np.asarray(cam.pivot, dtype=np.float64).copy()
        ws.clip.half = np.array([width, width, width * 0.6])
        ws.clip.enabled = True
        ws.clip_edit = True
        self._changed()

    def _toggle_clip(self) -> None:
        ws = self.ws
        if not ws.clip.enabled and not np.any(ws.clip.half != 1.0):
            pts = ws.points()
            if pts is not None:
                ws.clip.fit(pts, ws.vertical())
        ws.clip.enabled = not ws.clip.enabled
        self._changed()

    # ---- viewport ------------------------------------------------------------------------------

    def viewport(self, view, info) -> None:
        """Toolbar, 3D overlays, compass, scale bar and minimap over the viewport."""
        from imgui_bundle import imgui
        vp = self.st._viewport
        self._shown = bool(info.has_data and vp.w >= 120 and vp.h >= 120)
        if not self._shown:
            self.hovering_map = False
            return
        draw = imgui.get_background_draw_list()
        self._measurements_3d(draw, vp)
        self._clip_outline(draw, vp)
        self._scale_bar(draw, vp)
        if self.ws.georef.georeferenced:
            self._compass(draw, vp)
        self._toolbar(vp)
        self.hovering_map = False
        if self.ws.map.visible:
            self._minimap(vp)

    def top_right_inset(self) -> float:
        """Height the minimap takes at the viewport's top-right corner (toasts go below it)."""
        if not self.ws.map.visible or not self.st._viewport or self.st._viewport.w < 120:
            return 0.0
        return (self.ws.map.size + 12.0) * self.st.scale if self._shown else 0.0

    def _toolbar(self, vp) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui.studio import ACCENT, TEXT_DIM
        st, ws = self.st, self.ws
        sc = st.scale
        W = imgui.WindowFlags_
        flags = (W.no_decoration.value | W.no_move.value | W.no_saved_settings.value
                 | W.always_auto_resize.value | W.no_focus_on_appearing.value | W.no_nav.value)
        imgui.set_next_window_pos(imgui.ImVec2(vp.x + vp.w * 0.5, vp.y + 10 * sc), 0,
                                  imgui.ImVec2(0.5, 0.0))
        imgui.set_next_window_bg_alpha(0.78)
        imgui.push_style_var(imgui.StyleVar_.window_rounding.value, 8 * sc)
        imgui.push_style_var(imgui.StyleVar_.window_padding.value, imgui.ImVec2(6 * sc, 5 * sc))
        imgui.push_style_var(imgui.StyleVar_.item_spacing.value, imgui.ImVec2(4 * sc, 4 * sc))
        if imgui.begin("##measure_toolbar", None, flags)[0]:
            size = imgui.ImVec2(30 * sc, 28 * sc)
            for tool in ("", *M.KINDS):
                active = ws.measures.tool == tool
                if active:
                    imgui.push_style_color(imgui.Col_.button.value, self._u32(*ACCENT))
                if imgui.button(f"{self._icon(TOOL_ICONS[tool])}##tool{tool}", size):
                    ws.measures.set_tool(tool)
                if active:
                    imgui.pop_style_color()
                if imgui.is_item_hovered():
                    imgui.set_tooltip(TOOL_HINTS[tool])
                imgui.same_line()
                if tool == "":
                    imgui.text_disabled("|")
                    imgui.same_line()
            imgui.text_disabled("|")
            for icon, on, tip, action in (
                    ("CROP", ws.clip.enabled, "Clip box: hide everything outside it", self._toggle_clip),
                    ("BOOKMARK", False, "Save this view (B)", lambda: ws.save_view()),
                    ("MAP", ws.map.visible, "Minimap",
                     lambda: setattr(ws.map, "visible", not ws.map.visible))):
                imgui.same_line()
                if on:
                    imgui.push_style_color(imgui.Col_.button.value, self._u32(*ACCENT))
                if imgui.button(f"{self._icon(icon)}##tb{icon}", size):
                    action()
                if on:
                    imgui.pop_style_color()
                if imgui.is_item_hovered():
                    imgui.set_tooltip(tip)
            draft = ws.measures.draft
            if ws.measures.tool:
                hint = TOOL_HINTS[ws.measures.tool]
                if draft is not None and draft.points:
                    live = M.summary(self._draft_with_hover(), ws.vertical(), ws.scale(), ws.unit())
                    hint = f"{len(draft.points)} pt  {live}   (Esc cancel, Backspace undo)"
                imgui.push_style_color(imgui.Col_.text.value, self._u32(*TEXT_DIM))
                imgui.text_unformatted(hint)
                imgui.pop_style_color()
        imgui.end()
        imgui.pop_style_var(3)

    def _draft_with_hover(self) -> M.Measurement:
        d = self.ws.measures.draft
        pts = list(d.points)
        if self.ws.hover is not None and M.FIXED_POINTS[d.kind] != 1:
            pts.append(tuple(self.ws.hover))
        return M.Measurement(kind=d.kind, points=pts, ident=d.ident)

    def _measurements_3d(self, draw, vp) -> None:
        from imgui_bundle import imgui
        ws, st = self.ws, self.st
        sc = st.scale
        project = ws.projector(vp)
        up, scale, unit = ws.vertical(), ws.scale(), ws.unit()
        items = [(m, i == ws.measures.selected) for i, m in enumerate(ws.measures.items) if m.visible]
        if ws.measures.draft is not None:
            items.append((self._draft_with_hover(), True))
        imgui.push_font(st.font_bold, st.font_size * 0.85)
        for m, selected in items:
            col = m.color
            pts = [project(p) for p in m.points]
            screen = [imgui.ImVec2(p[0], p[1]) for p in pts if p is not None]
            if len(screen) != len(pts) or not screen:
                continue
            width = (3.0 if selected else 2.0) * sc
            closed = m.kind == M.AREA and len(screen) >= 3
            if closed:
                try:
                    draw.add_concave_poly_filled(screen, self._u32(*col, 0.18))
                except Exception:   # noqa: BLE001 - degenerate polygon
                    pass
            if m.kind == M.HEIGHT and len(m.points) >= 2:
                # Draw the vertical leg and the horizontal leg of the height triangle.
                a, b = m.array()[:2]
                corner = b - up * float(np.dot(b - a, up))
                pc = project(corner)
                if pc is not None:
                    c = imgui.ImVec2(pc[0], pc[1])
                    draw.add_line(screen[0], c, self._u32(*col, 0.45), 1.5 * sc)
                    draw.add_line(c, screen[1], self._u32(*col, 0.95), width)
            elif len(screen) >= 2:
                flags = imgui.ImDrawFlags_.closed.value if closed else 0
                draw.add_polyline(screen, self._u32(0, 0, 0, 0.55), width + 2.0 * sc, flags)
                draw.add_polyline(screen, self._u32(*col, 0.95), width, flags)
            for p in screen:
                draw.add_circle_filled(p, 4.2 * sc, self._u32(0, 0, 0, 0.6))
                draw.add_circle_filled(p, 3.0 * sc, self._u32(*col, 1.0))
            if not ws.show_labels:
                continue
            if m.kind == M.POINT:
                text = m.label or geo.format_world(ws.georef, m.points[0])
            else:
                text = M.summary(m, up, scale, unit)
                if m.label:
                    text = f"{m.label}: {text}"
            if not text:
                continue
            if m.kind == M.AREA:
                anchor = imgui.ImVec2(sum(p.x for p in screen) / len(screen),
                                      sum(p.y for p in screen) / len(screen))
            elif m.kind == M.POINT:
                anchor = imgui.ImVec2(screen[0].x + 8 * sc, screen[0].y - 18 * sc)
            else:
                i = len(screen) // 2
                anchor = imgui.ImVec2((screen[i - 1].x + screen[i].x) * 0.5,
                                      (screen[i - 1].y + screen[i].y) * 0.5)
            ts = imgui.calc_text_size(text)
            x, y = anchor.x - ts.x * 0.5, anchor.y - ts.y - 6 * sc
            if m.kind == M.POINT:
                x = anchor.x
            draw.add_rect_filled(imgui.ImVec2(x - 6 * sc, y - 3 * sc),
                                 imgui.ImVec2(x + ts.x + 6 * sc, y + ts.y + 3 * sc),
                                 self._u32(0.06, 0.065, 0.08, 0.82), 5 * sc)
            draw.add_rect(imgui.ImVec2(x - 6 * sc, y - 3 * sc),
                          imgui.ImVec2(x + ts.x + 6 * sc, y + ts.y + 3 * sc),
                          self._u32(*col, 0.7), 5 * sc)
            draw.add_text(imgui.ImVec2(x, y), self._u32(1, 1, 1, 0.96), text)
        imgui.pop_font()

    def _clip_outline(self, draw, vp) -> None:
        from imgui_bundle import imgui
        ws = self.ws
        if not ws.clip.enabled:
            return
        sc = self.st.scale
        up = ws.vertical()
        axes = ws.clip.axes(up)
        c, h = np.asarray(ws.clip.center), np.asarray(ws.clip.half)
        corners = [c + axes[0] * sx * h[0] + axes[1] * sy * h[1] + axes[2] * sz * h[2]
                   for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
        project = ws.projector(vp)
        pts = [project(p) for p in corners]
        editing = ws.clip_editing
        col = self._u32(1.0, 0.62, 0.25, 0.95 if editing else 0.85)
        for i in range(8):
            for bit in (1, 2, 4):
                j = i | bit
                if j != i and pts[i] is not None and pts[j] is not None:
                    draw.add_line(imgui.ImVec2(pts[i][0], pts[i][1]),
                                  imgui.ImVec2(pts[j][0], pts[j][1]), col,
                                  (1.8 if editing else 1.4) * sc)
        if not editing:
            return
        self._clip_handles(draw, ws.clip_handles(vp), project, sc)

    def _clip_handles(self, draw, handles, project, sc) -> None:
        """Gizmo handles: axis-coloured face dots, the centre (move) and the rotate knob."""
        from imgui_bundle import imgui
        from trainer.frontend.viewer import tools as T
        ws = self.ws
        g = ws.gizmo
        up = ws.vertical()
        hot = g.active or g.hover
        axis_cols = ((0.95, 0.36, 0.36), (0.42, 0.85, 0.42), (0.38, 0.62, 1.0))
        # Rotation: a ring at the top face and a stalk to the knob.
        top = np.asarray(ws.clip.center) + up * float(ws.clip.half[2])
        knob = g.rotate_knob(up)
        r = float(np.linalg.norm(knob - top))
        a, b = M.plane_basis(up)
        ring = [project(top + (a * math.cos(t) + b * math.sin(t)) * r)
                for t in np.linspace(0, 2 * math.pi, 49)]
        rot_hot = hot is not None and hot.kind == T.ROTATE
        ring_col = self._u32(1.0, 0.8, 0.3, 0.75 if rot_hot else 0.28)
        for p0, p1 in zip(ring[:-1], ring[1:]):
            if p0 is not None and p1 is not None:
                draw.add_line(imgui.ImVec2(p0[0], p0[1]), imgui.ImVec2(p1[0], p1[1]), ring_col,
                              (2.2 if rot_hot else 1.2) * sc)
        pt, pk = project(top), project(knob)
        if pt is not None and pk is not None:
            draw.add_line(imgui.ImVec2(pt[0], pt[1]), imgui.ImVec2(pk[0], pk[1]),
                          self._u32(1.0, 0.8, 0.3, 0.6), 1.2 * sc)
        for handle, p in handles:
            if p is None:
                continue
            is_hot = hot is not None and hot.key == handle.key
            rad = (8.5 if is_hot else 6.0) * sc
            pos = imgui.ImVec2(p[0], p[1])
            if handle.kind == T.FACE:
                colr = axis_cols[handle.axis]
                draw.add_circle_filled(pos, rad + 1.5 * sc, self._u32(0, 0, 0, 0.55))
                draw.add_circle_filled(pos, rad, self._u32(*colr, 1.0 if is_hot else 0.9))
            elif handle.kind == T.MOVE:
                draw.add_circle_filled(pos, rad + 2.5 * sc, self._u32(0, 0, 0, 0.5))
                draw.add_circle(pos, rad + 1.0 * sc, self._u32(1, 1, 1, 0.95), 20, 2.0 * sc)
                arm = rad + 6 * sc
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    draw.add_line(imgui.ImVec2(p[0] + dx * rad * 0.4, p[1] + dy * rad * 0.4),
                                  imgui.ImVec2(p[0] + dx * arm, p[1] + dy * arm),
                                  self._u32(1, 1, 1, 0.9), 1.6 * sc)
            elif handle.kind == T.ROTATE:
                draw.add_circle_filled(pos, rad + 1.5 * sc, self._u32(0, 0, 0, 0.55))
                draw.add_circle_filled(pos, rad, self._u32(1.0, 0.8, 0.3, 1.0))
                draw.add_circle(pos, rad * 0.55, self._u32(0.2, 0.12, 0.0, 0.9), 12, 1.4 * sc)
        # Live readout while dragging (or hovering a handle).
        if hot is not None:
            sizes = ws.clip.half * 2.0 * ws.scale()
            unit = ws.unit()
            if hot.kind == T.ROTATE:
                text = f"Yaw {ws.clip.yaw_deg:.0f}°   (Ctrl: 15° steps)"
            elif hot.kind == T.MOVE:
                text = "Move   (Shift: up / down)"
            else:
                text = ("  x  ".join(M.format_length(float(v), unit) for v in sizes))
            m = imgui.get_mouse_pos()
            imgui.push_font(self.st.font_regular, self.st.font_size * 0.85)
            ts = imgui.calc_text_size(text)
            x, y = m.x + 16 * sc, m.y + 14 * sc
            draw.add_rect_filled(imgui.ImVec2(x - 6 * sc, y - 3 * sc),
                                 imgui.ImVec2(x + ts.x + 6 * sc, y + ts.y + 3 * sc),
                                 self._u32(0.08, 0.08, 0.1, 0.85), 5 * sc)
            draw.add_text(imgui.ImVec2(x, y), self._u32(1, 1, 1, 0.96), text)
            imgui.pop_font()

    def _scale_bar(self, draw, vp) -> None:
        from imgui_bundle import imgui
        st, ws = self.st, self.ws
        sc = st.scale
        mpp = ws.metres_per_pixel_at_pivot(vp.h)
        if mpp <= 0 or not math.isfinite(mpp):
            return
        length = _nice_length(mpp * 140 * sc)
        if length <= 0:
            return
        px = length / mpp
        unit = ws.unit()
        text = M.format_length(length, unit).replace(".00", "")
        x0, y0 = vp.x + 16 * sc, vp.y + vp.h - 22 * sc
        imgui.push_font(st.font_bold, st.font_size * 0.8)
        ts = imgui.calc_text_size(text)
        draw.add_rect_filled(imgui.ImVec2(x0 - 8 * sc, y0 - ts.y - 10 * sc),
                             imgui.ImVec2(x0 + px + 8 * sc, y0 + 8 * sc),
                             self._u32(0.07, 0.075, 0.09, 0.62), 5 * sc)
        for c, w in ((self._u32(0, 0, 0, 0.7), 4.0 * sc), (self._u32(1, 1, 1, 0.95), 2.0 * sc)):
            draw.add_line(imgui.ImVec2(x0, y0), imgui.ImVec2(x0 + px, y0), c, w)
            draw.add_line(imgui.ImVec2(x0, y0 - 5 * sc), imgui.ImVec2(x0, y0 + 1), c, w)
            draw.add_line(imgui.ImVec2(x0 + px, y0 - 5 * sc), imgui.ImVec2(x0 + px, y0 + 1), c, w)
        draw.add_text(imgui.ImVec2(x0 + (px - ts.x) * 0.5, y0 - ts.y - 6 * sc),
                      self._u32(1, 1, 1, 0.95), text)
        imgui.pop_font()

    def _compass(self, draw, vp) -> None:
        """North arrow (georeferenced scenes): rotates with the camera heading."""
        from imgui_bundle import imgui
        st, ws = self.st, self.ws
        sc = st.scale
        cam = ws.rig.cam
        f = np.asarray(cam.forward, dtype=np.float64)
        r = np.asarray(cam.right, dtype=np.float64)
        # Heading from the forward vector, or from "right" when looking straight down.
        horiz = f[:2] if np.linalg.norm(f[:2]) > 0.2 else np.array([-r[1], r[0]])
        heading = math.atan2(horiz[0], horiz[1])      # 0 = facing north
        radius = 22 * sc
        gizmo = 38 * sc if st.settings.show_gizmo else 0.0
        cx = vp.x + vp.w - 12 * sc - 2 * gizmo - radius - 22 * sc
        cy = vp.y + vp.h - 12 * sc - radius - 6 * sc
        draw.add_circle_filled(imgui.ImVec2(cx, cy), radius + 5 * sc, self._u32(0.07, 0.075, 0.09, 0.6))
        ang = -heading
        tip = imgui.ImVec2(cx + math.sin(ang) * radius, cy - math.cos(ang) * radius)
        tail = imgui.ImVec2(cx - math.sin(ang) * radius * 0.7, cy + math.cos(ang) * radius * 0.7)
        side = (math.cos(ang) * radius * 0.32, math.sin(ang) * radius * 0.32)
        left = imgui.ImVec2(cx - side[0], cy - side[1])
        right = imgui.ImVec2(cx + side[0], cy + side[1])
        draw.add_triangle_filled(tip, left, right, self._u32(0.94, 0.34, 0.38, 1.0))
        draw.add_triangle_filled(tail, right, left, self._u32(0.85, 0.87, 0.9, 0.9))
        imgui.push_font(st.font_bold, st.font_size * 0.75)
        ts = imgui.calc_text_size("N")
        nx = cx + math.sin(ang) * (radius + 9 * sc) - ts.x * 0.5
        ny = cy - math.cos(ang) * (radius + 9 * sc) - ts.y * 0.5
        draw.add_text(imgui.ImVec2(nx, ny), self._u32(1, 1, 1, 0.95), "N")
        imgui.pop_font()

    # ---- minimap -------------------------------------------------------------------------------

    def _plan(self):
        """(to_plan, from_plan): local 3D <-> 2D plan coordinates (east/north when georeferenced)."""
        ws = self.ws
        if ws.georef.georeferenced:
            return (lambda p: (float(p[0]), float(p[1])),
                    lambda x, y, z: np.array([x, y, z], dtype=np.float64))
        a, b = M.plane_basis(ws.vertical())
        up = ws.vertical()

        def to_plan(p):
            p = np.asarray(p, dtype=np.float64)
            return float(p @ a), float(p @ b)

        def from_plan(x, y, height):
            return a * x + b * y + up * height
        return to_plan, from_plan

    def _camera_eyes(self) -> np.ndarray:
        rig = self.ws.rig
        key = id(rig.sets)
        if self._cam_cache is None or self._cam_cache[0] != key:
            from trainer.frontend.viewer.camera import camera_pose
            eyes = [camera_pose(c.view_matrix)[0] for s in rig.sets for _, c in s.cameras]
            self._cam_cache = (key, np.asarray(eyes, dtype=np.float64).reshape(-1, 3))
        return self._cam_cache[1]

    def _minimap(self, vp) -> None:
        from imgui_bundle import imgui
        st, ws = self.st, self.ws
        sc = st.scale
        size = ws.map.size * sc
        W = imgui.WindowFlags_
        flags = (W.no_decoration.value | W.no_move.value | W.no_saved_settings.value
                 | W.no_scroll_with_mouse.value | W.no_focus_on_appearing.value | W.no_nav.value)
        imgui.set_next_window_pos(imgui.ImVec2(vp.x + vp.w - size - 12 * sc, vp.y + 12 * sc))
        imgui.set_next_window_size(imgui.ImVec2(size, size))
        imgui.push_style_var(imgui.StyleVar_.window_padding.value, imgui.ImVec2(0, 0))
        imgui.push_style_var(imgui.StyleVar_.window_rounding.value, 8 * sc)
        imgui.set_next_window_bg_alpha(0.86)
        if not imgui.begin("##minimap", None, flags)[0]:
            imgui.end()
            imgui.pop_style_var(2)
            return
        draw = imgui.get_window_draw_list()
        o = imgui.get_window_pos()
        x0, y0 = o.x, o.y
        cx, cy = x0 + size * 0.5, y0 + size * 0.5
        draw.push_clip_rect(imgui.ImVec2(x0, y0), imgui.ImVec2(x0 + size, y0 + size), True)
        to_plan, from_plan = self._plan()
        cam = ws.rig.cam
        pivot = np.asarray(cam.pivot, dtype=np.float64)
        centre = to_plan(pivot)
        mpp = ws.map.metres_per_px
        if mpp <= 0:
            mpp = max(ws.rig.radius, 1e-3) * 2.6 / size
            ws.map.metres_per_px = mpp

        def to_px(p) -> imgui.ImVec2:
            x, y = to_plan(p)
            return imgui.ImVec2(cx + (x - centre[0]) / mpp, cy - (y - centre[1]) / mpp)

        attribution = self._draw_tiles(draw, x0, y0, size, centre, mpp)
        if not attribution:
            # Plan grid: 1-2-5 spacing so the map reads as a measured plan without tiles.
            step = _nice_length(mpp * 60 * sc)
            if step > 0:
                gx = math.floor((centre[0] - size * 0.5 * mpp) / step) * step
                while gx < centre[0] + size * 0.5 * mpp:
                    px = cx + (gx - centre[0]) / mpp
                    draw.add_line(imgui.ImVec2(px, y0), imgui.ImVec2(px, y0 + size),
                                  self._u32(1, 1, 1, 0.06), 1.0)
                    gx += step
                gy = math.floor((centre[1] - size * 0.5 * mpp) / step) * step
                while gy < centre[1] + size * 0.5 * mpp:
                    py = cy - (gy - centre[1]) / mpp
                    draw.add_line(imgui.ImVec2(x0, py), imgui.ImVec2(x0 + size, py),
                                  self._u32(1, 1, 1, 0.06), 1.0)
                    gy += step
        # Capture cameras.
        eyes = self._camera_eyes()
        for e in eyes[:: max(1, len(eyes) // 1500)]:
            p = to_px(e)
            draw.add_circle_filled(p, 1.8 * sc, self._u32(0.35, 0.8, 1.0, 0.75))
        # Measurements.
        for m in ws.measures.items:
            if not m.visible:
                continue
            pts = [to_px(p) for p in m.points]
            if len(pts) == 1:
                draw.add_circle_filled(pts[0], 3.5 * sc, self._u32(*m.color, 1.0))
            else:
                flags_ = imgui.ImDrawFlags_.closed.value if m.kind == M.AREA else 0
                draw.add_polyline(pts, self._u32(*m.color, 0.95), 2.0 * sc, flags_)
        # Clip box footprint (with handles while editing).
        map_handles = []
        if ws.clip.enabled:
            axes = ws.clip.axes(ws.vertical())
            c, h = ws.clip.center, ws.clip.half
            ring = [to_px(c + axes[0] * sx * h[0] + axes[1] * sy * h[1])
                    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            draw.add_convex_poly_filled(ring, self._u32(1.0, 0.62, 0.25, 0.10))
            draw.add_polyline(ring, self._u32(1.0, 0.62, 0.25, 0.95), 1.8 * sc,
                              imgui.ImDrawFlags_.closed.value)
            if ws.clip_editing:
                map_handles = self._map_clip_handles(draw, to_px, sc)
        # The camera: position and viewing direction.
        eye = to_px(cam.eye)
        fwd = np.asarray(cam.forward, dtype=np.float64)
        fx, fy = to_plan(np.asarray(cam.eye) + fwd)
        ex, ey = to_plan(cam.eye)
        d = np.array([fx - ex, fy - ey])
        if np.linalg.norm(d) > 1e-9:
            d /= np.linalg.norm(d)
            half = math.radians(ws.rig.fovy) * 0.5
            L = 34 * sc
            for s in (-1, 1):
                c_, s_ = math.cos(s * half), math.sin(s * half)
                rx, ry = d[0] * c_ - d[1] * s_, d[0] * s_ + d[1] * c_
                draw.add_line(eye, imgui.ImVec2(eye.x + rx * L, eye.y - ry * L),
                              self._u32(1, 1, 1, 0.75), 1.4 * sc)
        draw.add_circle_filled(eye, 5 * sc, self._u32(0, 0, 0, 0.6))
        draw.add_circle_filled(eye, 3.6 * sc, self._u32(1.0, 0.76, 0.18, 1.0))
        piv = to_px(pivot)
        draw.add_circle(piv, 4 * sc, self._u32(1, 1, 1, 0.6), 12, 1.2 * sc)
        # Scale and attribution.
        bar = _nice_length(mpp * size * 0.3)
        if bar > 0:
            bx, by = x0 + 10 * sc, y0 + size - 12 * sc
            draw.add_line(imgui.ImVec2(bx, by), imgui.ImVec2(bx + bar / mpp, by),
                          self._u32(1, 1, 1, 0.9), 2.0 * sc)
            imgui.push_font(st.font_regular, st.font_size * 0.7)
            draw.add_text(imgui.ImVec2(bx, by - 14 * sc), self._u32(1, 1, 1, 0.9),
                          M.format_length(bar * (1.0 if ws.georef.georeferenced else ws.scale()),
                                          ws.unit()))
            if attribution:
                ts = imgui.calc_text_size(attribution)
                draw.add_rect_filled(imgui.ImVec2(x0 + size - ts.x - 8 * sc, y0 + size - ts.y - 4 * sc),
                                     imgui.ImVec2(x0 + size, y0 + size), self._u32(0, 0, 0, 0.55))
                draw.add_text(imgui.ImVec2(x0 + size - ts.x - 4 * sc, y0 + size - ts.y - 2 * sc),
                              self._u32(1, 1, 1, 0.85), attribution)
            if ws.georef.georeferenced:
                draw.add_text(imgui.ImVec2(x0 + size * 0.5 - 4 * sc, y0 + 4 * sc),
                              self._u32(1, 1, 1, 0.9), "N")
            imgui.pop_font()
        draw.pop_clip_rect()
        draw.add_rect(imgui.ImVec2(x0, y0), imgui.ImVec2(x0 + size, y0 + size),
                      self._u32(1, 1, 1, 0.12), 8 * sc)
        # Interaction: wheel zooms the map, a click flies the camera there.
        imgui.invisible_button("##mapinput", imgui.ImVec2(size, size))
        self.hovering_map = imgui.is_item_hovered()
        m = imgui.get_mouse_pos()
        up = ws.vertical()

        def map_point(height: float) -> np.ndarray:
            px, py = centre[0] + (m.x - cx) * mpp, centre[1] - (m.y - cy) * mpp
            return from_plan(px, py, height)
        clip_h = float(ws.clip.center[2]) if ws.georef.georeferenced else float(ws.clip.center @ up)
        if imgui.is_item_activated():
            self._map_press = (m.x, m.y)
            hit = ws.gizmo.hit(map_handles, m.x, m.y, 10 * sc) if map_handles else None
            if hit is not None and ws.gizmo.begin(hit, *ws.plan_ray(map_point(clip_h)), up):
                self._map_drag = True
        if self._map_drag:
            if imgui.is_item_active():
                ws.clip_drag_ray(*ws.plan_ray(map_point(clip_h)),
                                 snap=imgui.get_io().key_ctrl)
            else:
                ws.clip_release()
                self._map_drag = False
        elif imgui.is_item_deactivated() and self._map_press is not None:
            if abs(m.x - self._map_press[0]) + abs(m.y - self._map_press[1]) < 5:
                height = float(np.dot(pivot, up)) if not ws.georef.georeferenced else pivot[2]
                ws.fly_to_point(map_point(height))
            self._map_press = None
        if self.hovering_map:
            wheel = imgui.get_io().mouse_wheel
            if wheel:
                ws.map.metres_per_px = float(np.clip(mpp * (0.8 ** wheel), 1e-4, 1e5))
            self._map_hover = (ws.gizmo.hit(map_handles, m.x, m.y, 10 * sc)
                               if map_handles and not self._map_drag else None)
            if self._map_drag or self._map_hover is not None:
                imgui.set_mouse_cursor(imgui.MouseCursor_.hand.value)
                imgui.set_tooltip(self._handle_tip(ws.gizmo.active or self._map_hover))
            else:
                imgui.set_tooltip("Click: fly there   Wheel: zoom map"
                                  + ("   Drag the box handles to edit it" if map_handles else ""))
        else:
            self._map_hover = None
        imgui.end()
        imgui.pop_style_var(2)

    def _map_clip_handles(self, draw, to_px, sc) -> list:
        """Draw the box's plan handles; returns them as (handle, (x, y)) for hit tests."""
        from imgui_bundle import imgui
        from trainer.frontend.viewer import tools as T
        ws = self.ws
        up = ws.vertical()
        hot = ws.gizmo.active or self._map_hover
        out = []
        knob = None
        for handle, p in ws.gizmo.positions(up, corners=True):
            if handle.kind == T.FACE and handle.axis == 2:
                continue                       # height is edited in the 3D view
            q = to_px(p)
            out.append((handle, (q.x, q.y)))
            is_hot = hot is not None and hot.key == handle.key
            r = (6.0 if is_hot else 4.2) * sc
            if handle.kind == T.ROTATE:
                knob = q
                colr = (1.0, 0.8, 0.3)
            elif handle.kind == T.MOVE:
                colr = (1.0, 1.0, 1.0)
            elif handle.kind == T.CORNER:
                colr = (1.0, 0.62, 0.25)
            else:
                colr = ((0.95, 0.36, 0.36), (0.42, 0.85, 0.42))[handle.axis]
            draw.add_circle_filled(q, r + 1.4 * sc, self._u32(0, 0, 0, 0.6))
            if handle.kind == T.CORNER:
                draw.add_rect_filled(imgui.ImVec2(q.x - r, q.y - r), imgui.ImVec2(q.x + r, q.y + r),
                                     self._u32(*colr, 1.0))
            else:
                draw.add_circle_filled(q, r, self._u32(*colr, 1.0))
        if knob is not None:
            c = to_px(ws.clip.center)
            draw.add_line(c, knob, self._u32(1.0, 0.8, 0.3, 0.5), 1.0 * sc)
        return out

    @staticmethod
    def _handle_tip(handle) -> str:
        from trainer.frontend.viewer import tools as T
        if handle is None:
            return ""
        return {T.MOVE: "Drag: move the box", T.ROTATE: "Drag: rotate (Ctrl: 15° steps)",
                T.CORNER: "Drag: resize two sides", T.FACE: "Drag: resize this side"}[handle.kind]

    def _draw_tiles(self, draw, x0, y0, size, centre, mpp) -> str:
        """Basemap tiles under the plan; returns the attribution ('' when none drawn)."""
        from imgui_bundle import imgui
        ws = self.ws
        src = SOURCE_MAP.get(ws.map.source)
        if src is None or not ws.georef.georeferenced:
            return ""
        if self._tiles is None:
            self._tiles = TileCache()
        cx, cy = x0 + size * 0.5, y0 + size * 0.5
        z_local = float(np.dot(ws.rig.cam.pivot, [0, 0, 1]))
        ll = ws.georef.to_lonlat((centre[0], centre[1], z_local))
        if ll is None:
            return ""
        lon, lat = ll
        zoom = int(round(math.log2(max(1e-9, 156543.03392 * math.cos(math.radians(lat)) / mpp))))
        zoom = max(1, min(src.max_zoom, zoom))
        half_m = size * 0.5 * mpp
        corners = [ws.georef.to_lonlat((centre[0] + dx, centre[1] + dy, z_local))
                   for dx in (-half_m, half_m) for dy in (-half_m, half_m)]
        txy = [geo.lonlat_to_tile(c[0], c[1], zoom) for c in corners if c is not None]
        if not txy:
            return ""
        tx0, tx1 = int(math.floor(min(t[0] for t in txy))), int(math.floor(max(t[0] for t in txy)))
        ty0, ty1 = int(math.floor(min(t[1] for t in txy))), int(math.floor(max(t[1] for t in txy)))
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > MAX_TILES:
            return ""
        from slangpy.ui import imgui_bundle as bridge
        n = 2 ** zoom
        device = self.st._device

        def px_of(tx, ty):
            lo, la = geo.tile_to_lonlat(tx, ty, zoom)
            xy = ws.georef.from_lonlat(lo, la)
            return imgui.ImVec2(cx + (xy[0] - centre[0]) / mpp, cy - (xy[1] - centre[1]) / mpp)

        drawn = False
        for ty in range(ty0, ty1 + 1):
            if not 0 <= ty < n:
                continue
            for tx in range(tx0, tx1 + 1):
                tex = self._tiles.texture(device, src, zoom, tx % n, ty)
                if tex is None:
                    continue
                ref = bridge.texture_ref(tex)
                draw.add_image_quad(ref, px_of(tx, ty), px_of(tx + 1, ty), px_of(tx + 1, ty + 1),
                                    px_of(tx, ty + 1), imgui.ImVec2(0, 0), imgui.ImVec2(1, 0),
                                    imgui.ImVec2(1, 1), imgui.ImVec2(0, 1),
                                    self._u32(1, 1, 1, ws.map.opacity))
                drawn = True
        del drawn       # attribution shows while tiles load, too
        return src.attribution

    # ---- sidebar sections ----------------------------------------------------------------------

    def sections(self, view, info) -> None:
        if not info.has_data:
            return
        self._refine_section(view)
        self._measure_section()
        self._views_section()
        self._clip_section()
        self._georef_section()

    def _refine_section(self, view) -> None:
        """Detail refinement: continue the finished model on sharper photos."""
        from imgui_bundle import imgui
        from trainer.frontend.refine import RESOLUTIONS
        from trainer.frontend.viewer.ui.studio import TEXT_DIM, _label
        st, ws = self.st, self.ws
        if not (getattr(view, "has_result", False) and getattr(view, "trainable", False)):
            return
        opts = ws.refine
        if not st._section("Refine details", self._icon("WAND_MAGIC_SPARKLES"),
                           default_open=False, summary=opts.resolution):
            return
        imgui.push_style_color(imgui.Col_.text.value, self._u32(*TEXT_DIM))
        imgui.text_wrapped("Sharp from afar but soft up close? The model was trained on "
                           "downsampled photos. Refining continues it on sharper photos, "
                           "splitting splats where finer detail shows up.")
        imgui.pop_style_color()
        imgui.spacing()
        label_w = 92.0 * st.scale

        def row(caption: str) -> None:
            imgui.align_text_to_frame_padding()
            imgui.text_unformatted(caption)
            imgui.same_line(label_w)
            imgui.set_next_item_width(-1)

        row("Photos")
        names = {"2x": "2x training resolution", "full": "Full resolution"}
        if imgui.begin_combo("##refres", names[opts.resolution]):
            for r in RESOLUTIONS:
                if imgui.selectable(names[r], r == opts.resolution)[0]:
                    opts.resolution = r
            imgui.end_combo()
        row("Area")
        regions = {"all": "Whole scene", "box": "Inside the clip box"}
        if imgui.begin_combo("##refregion", regions[opts.region]):
            for r, text in regions.items():
                if imgui.selectable(text, r == opts.region)[0]:
                    opts.region = r
                    if r == "box" and not ws.clip.enabled:
                        self._toggle_clip()
            imgui.end_combo()
        if opts.region == "box":
            n, total = self._photos_seeing_box()
            imgui.push_style_color(imgui.Col_.text.value, self._u32(*TEXT_DIM))
            imgui.text_wrapped(f"{n} of {total} photos see the box. Fewer photos: sharper "
                               "resolution fits in memory and the minutes go where you look."
                               if total else "Turn on and place the clip box (Tools > Clip box).")
            imgui.pop_style_color()
        row("Steps")
        changed, v = imgui.slider_int("##refsteps", int(opts.steps), 1000, 15000, "%d")
        if changed:
            opts.steps = int(round(v / 500.0) * 500)
        row("More splats")
        changed, v = imgui.slider_float("##refgrow", float(opts.growth), 1.0, 3.0, "up to x%.1f")
        if changed:
            opts.growth = float(v)
        changed, v = imgui.checkbox("Split splats where detail is missing", opts.densify)
        if changed:
            opts.densify = v
        imgui.spacing()
        busy = bool(getattr(view, "training_live", False) or getattr(view, "busy", False))
        if st._primary_button(_label(self._icon("WAND_MAGIC_SPARKLES"), "Refine details"),
                              enabled=not busy):
            self._request("refine_details")
        if imgui.is_item_hovered():
            imgui.set_tooltip("Continue training this model on sharper photos. The current "
                              "model is kept as before_refine.ply in its run folder.")

    def _photos_seeing_box(self) -> tuple[int, int]:
        """(photos that see the clip box, all photos), cached per box edit."""
        from trainer.frontend.refine import box_samples, cameras_seeing_box
        ws = self.ws
        cams = [c for s in ws.rig.sets for _, c in s.cameras]
        if not ws.clip.enabled or not cams:
            return 0, len(cams)
        key = (ws.revision, len(cams), tuple(np.round(ws.clip.center, 4)),
               tuple(np.round(ws.clip.half, 4)), round(ws.clip.yaw_deg, 2))
        if self._box_cams is None or self._box_cams[0] != key:
            up = ws.vertical()
            pts = box_samples(ws.clip.center, ws.clip.axes(up), ws.clip.half)
            self._box_cams = (key, len(cameras_seeing_box(cams, range(len(cams)), pts)))
        return self._box_cams[1], len(cams)

    def _measure_section(self) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui.studio import _label
        st, ws = self.st, self.ws
        ms = ws.measures
        summary = f"{len(ms.items)} item{'s' if len(ms.items) != 1 else ''}" if ms.items else ""
        if not st._section("Measure", self._icon("RULER_COMBINED"), default_open=False,
                           summary=summary):
            return
        avail = imgui.get_content_region_avail().x
        n = len(M.KINDS) + 1
        each = (avail - imgui.get_style().item_spacing.x * (n - 1)) / n
        from trainer.frontend.viewer.ui.studio import ACCENT
        for i, tool in enumerate(("", *M.KINDS)):
            if i:
                imgui.same_line()
            on = ms.tool == tool
            if on:
                imgui.push_style_color(imgui.Col_.button.value, self._u32(*ACCENT))
            if imgui.button(f"{self._icon(TOOL_ICONS[tool])}##side{tool}", imgui.ImVec2(each, 0)):
                ms.set_tool(tool)
            if on:
                imgui.pop_style_color()
            if imgui.is_item_hovered():
                imgui.set_tooltip(TOOL_HINTS[tool])
        unit = ws.unit()
        if ws.georef.georeferenced and not ms.calibrated:
            st._dim("Units: metres (georeferenced).")
        elif ms.calibrated:
            st._dim(f"Units: metres (calibrated, 1 unit = {ms.scale:.4g} m).")
        else:
            st._dim("Units: scene units. Calibrate with a known distance below to read metres.")
        changed, v = imgui.checkbox("Labels in 3D", ws.show_labels)
        if changed:
            ws.show_labels = v
        if not ms.items:
            st._dim("Pick a tool, then click on the model.")
            return
        up, scale = ws.vertical(), ws.scale()
        if imgui.begin_child("##mlist", imgui.ImVec2(0, min(220 * st.scale, 34 * st.scale * len(ms.items) + 8)),
                             imgui.ChildFlags_.borders.value):
            for i, m in enumerate(ms.items):
                imgui.push_id(f"m{m.ident}")
                draw = imgui.get_window_draw_list()
                p = imgui.get_cursor_screen_pos()
                line_h = imgui.get_text_line_height()
                draw.add_circle_filled(imgui.ImVec2(p.x + 6 * st.scale, p.y + line_h * 0.5 + 2),
                                       4.5 * st.scale, self._u32(*m.color, 1.0))
                imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + 16 * st.scale)
                title = f"#{m.ident} {m.label or M.LABELS[m.kind]}"
                val = M.summary(m, up, scale, unit) or geo.format_world(ws.georef, m.points[0])
                if imgui.selectable(f"{title}##sel", i == ms.selected)[0]:
                    ms.selected = i
                if imgui.is_item_hovered():
                    imgui.set_tooltip(val)
                imgui.pop_id()
        imgui.end_child()
        if 0 <= ms.selected < len(ms.items):
            m = ms.items[ms.selected]
            imgui.separator_text(f"#{m.ident} {M.LABELS[m.kind]}")
            imgui.set_next_item_width(-1)
            changed, text = imgui.input_text_with_hint("##mlabel", "Label / note", m.label)
            if changed:
                m.label = text
                ms.revision += 1
            k = M.metrics(m, up, scale)
            rows = []
            names = {"length": "Length", "horizontal": "Horizontal", "vertical": "Height diff.",
                     "slope_deg": "Slope", "rise": "Net rise", "perimeter": "Perimeter",
                     "area": "Surface area", "plan_area": "Plan area"}
            for key, v in k.items():
                if key == "slope_deg":
                    rows.append((names[key], f"{v:.2f}°  ({math.tan(math.radians(v)) * 100:.1f}%)"))
                elif key in ("area", "plan_area"):
                    rows.append((names[key], M.format_area(v, unit)))
                else:
                    rows.append((names.get(key, key), M.format_length(v, unit)))
            if m.kind == M.POINT or len(m.points) <= 2:
                for j, p in enumerate(m.points):
                    rows.append((f"Point {j + 1}", geo.format_world(ws.georef, p)))
            st._kv_table("mvals", rows)
            changed, vis = imgui.checkbox("Visible", m.visible)
            if changed:
                m.visible = vis
            st._buttons_row([
                (_label(self._icon("CROSSHAIRS"), "Fly to"), True,
                 lambda: ws.fly_to_point(m.array().mean(axis=0), keep_height=False)),
                (_label(self._icon("TRASH"), "Delete"), True, lambda: ms.remove(ms.selected)),
            ])
            if m.kind in (M.DISTANCE, M.POLYLINE) and not ws.georef.georeferenced:
                imgui.set_next_item_width(imgui.get_content_region_avail().x * 0.45)
                changed, val = imgui.input_float("##calib", self._calib_m, 0.0, 0.0, "%.3f m")
                if changed:
                    self._calib_m = max(1e-6, float(val))
                imgui.same_line()
                if st._button("Set as true length", tooltip="Scale every measurement so this one "
                              "reads the length typed on the left (scenes without georeference)."):
                    if ms.calibrate(ms.selected, self._calib_m):
                        ws._notify(f"Scale calibrated: 1 unit = {ms.scale:.4g} m")
        imgui.spacing()
        st._buttons_row([
            (_label(self._icon("DOWNLOAD"), "Export..."), bool(ms.items),
             lambda: self._request("export_measurements")),
            (_label(self._icon("XMARK"), "Clear all"), bool(ms.items), ms.clear),
        ])
        if ms.calibrated and st._button("Reset scale calibration"):
            ms.reset_calibration()

    def _views_section(self) -> None:
        from imgui_bundle import imgui
        from trainer.frontend.viewer.ui.studio import _label
        st, ws = self.st, self.ws
        if not st._section("Saved views", self._icon("BOOKMARK"), default_open=False,
                           summary=str(len(ws.views)) if ws.views else ""):
            return
        imgui.set_next_item_width(imgui.get_content_region_avail().x * 0.6)
        _, self._view_name = imgui.input_text_with_hint("##vname", f"View {len(ws.views) + 1}",
                                                        self._view_name)
        imgui.same_line()
        if st._button(_label(self._icon("PLUS"), "Save view")):
            ws.save_view(self._view_name.strip() or None)
            self._view_name = ""
        remove = -1
        for i, v in enumerate(ws.views):
            imgui.push_id(f"view{i}")
            if imgui.button(self._icon("PLAY") or ">"):
                ws.go_to(v)
            imgui.same_line()
            changed, name = imgui.input_text("##vn", v.name)
            if changed:
                v.name = name
            imgui.same_line()
            if imgui.button(self._icon("TRASH") or "x"):
                remove = i
            imgui.pop_id()
        if remove >= 0:
            del ws.views[remove]
        if len(ws.views) >= 2:
            label = "Stop tour" if ws.tour >= 0 else "Play tour"
            if st._button(_label(self._icon("STOP" if ws.tour >= 0 else "PLAY"), label)):
                ws.stop_tour() if ws.tour >= 0 else ws.start_tour()
            imgui.set_next_item_width(-1)
            changed, v = imgui.slider_float("##tourspeed", ws.tour_fly_s, 0.5, 10.0, "%.1f s per view")
            if changed:
                ws.tour_fly_s = float(v)
        if not ws.views:
            st._dim("Press B in the viewport to bookmark the current view. Views are saved "
                    "with the project and can be played back as a fly-through.")

    def _clip_section(self) -> None:
        from imgui_bundle import imgui
        st, ws = self.st, self.ws
        clip = ws.clip
        if not st._section("Clip box", self._icon("CROP"), default_open=False,
                           summary="on" if clip.enabled else ""):
            return
        changed, on = imgui.checkbox("Hide splats outside the box", clip.enabled)
        if changed:
            if on and not clip.enabled:
                self._toggle_clip()
            else:
                clip.enabled = on
                self._changed()
        changed, edit = imgui.checkbox("Edit with handles in the view and map", ws.clip_edit)
        if changed:
            ws.clip_edit = edit
        if ws.clip_editing:
            from trainer.frontend.viewer.ui.studio import TEXT_DIM
            imgui.push_style_color(imgui.Col_.text.value, self._u32(*TEXT_DIM))
            imgui.text_wrapped("Drag the coloured dots to resize a side, the centre to move "
                               "(Shift: up/down), the yellow knob to rotate (Ctrl: 15° steps).")
            imgui.pop_style_color()
        if st._button("Fit box to model"):
            pts = ws.points()
            if pts is not None and clip.fit(pts, ws.vertical()):
                self._changed()
        imgui.same_line()
        if st._button("Box around view", tooltip="Centre the box on the orbit pivot, sized to "
                      "what is on screen"):
            self._box_around_view()
        speed = float(max(np.max(clip.half), 1e-3)) * 0.005
        label_w = 92.0 * st.scale

        def row(caption: str) -> None:
            imgui.align_text_to_frame_padding()
            st._dim(caption, wrap=False)
            imgui.same_line(label_w)
            imgui.set_next_item_width(-1)

        # Edit as ranges in the box frame (along / across / vertical): what "cut the roof" needs.
        axes = clip.axes(ws.vertical())
        local_c = axes @ clip.center
        # Show world coordinates (e.g. heights above sea level) when the scene is georeferenced.
        offset = axes @ np.asarray(ws.georef.origin, dtype=np.float64) if ws.georef.georeferenced             else np.zeros(3)
        names = (("East", "North", "Height") if ws.georef.georeferenced and abs(clip.yaw_deg) < 1e-6
                 else ("Along", "Across", "Height"))
        dirty = False
        for k, name in enumerate(names):
            lo, hi = local_c[k] - clip.half[k] + offset[k], local_c[k] + clip.half[k] + offset[k]
            row(name)
            changed, vals = imgui.drag_float2(f"##clip{k}", [float(lo), float(hi)], speed, 0.0, 0.0, "%.2f")
            if changed:
                lo, hi = sorted(v - offset[k] for v in vals)
                local_c[k] = (lo + hi) * 0.5
                clip.half[k] = max((hi - lo) * 0.5, 1e-4)
                dirty = True
        if dirty:
            clip.center = local_c @ axes
            self._changed()
        row("Rotation")
        changed, yaw = imgui.slider_float("##clipyaw", float(clip.yaw_deg), -180.0, 180.0, "%.0f°")
        if changed:
            centre = clip.center.copy()
            clip.yaw_deg = float(yaw)
            clip.center = centre
            self._changed()
        changed, v = imgui.checkbox("Crop exported .ply to the box", clip.export_crop)
        if changed:
            clip.export_crop = v
        st._dim("Slice off roofs or trees with Height, or isolate one site from a large model. "
                "Rendering only: the model itself is unchanged.")

    def _georef_section(self) -> None:
        from imgui_bundle import imgui
        st, ws = self.st, self.ws
        g = ws.georef
        if not st._section("Georeference & map", self._icon("GLOBE"), default_open=False,
                           summary=geo.crs_label(g.crs).split(" (")[0]):
            return
        codes = [c for c, _ in geo.NAMED_CRS] + ["utm"]
        labels = [label for _, label in geo.NAMED_CRS] + ["UTM (WGS84)"]
        utm = geo.parse_utm(g.crs)
        current = codes.index(g.crs) if g.crs in codes else (len(codes) - 1 if utm else 0)
        imgui.set_next_item_width(-1)
        changed, idx = imgui.combo("##crs", current, labels)
        if changed:
            code = codes[idx]
            if code == "utm":
                code = geo.utm_code(self._utm_zone, self._utm_south)
            ws.set_georef(crs=code)
        if utm is not None or (changed and codes[idx] == "utm"):
            zone, south = utm or (self._utm_zone, self._utm_south)
            imgui.set_next_item_width(imgui.get_content_region_avail().x * 0.5)
            c1, zone = imgui.input_int("Zone", int(zone))
            imgui.same_line()
            c2, south = imgui.checkbox("South", bool(south))
            if c1 or c2:
                self._utm_zone, self._utm_south = max(1, min(60, zone)), south
                ws.set_georef(crs=geo.utm_code(self._utm_zone, self._utm_south))
        o = g.origin
        if any(o):
            st._kv_table("georef", [("Offset E/X", f"{o[0]:,.3f}"), ("Offset N/Y", f"{o[1]:,.3f}"),
                                    ("Offset H/Z", f"{o[2]:,.3f}")])
            ll = g.to_lonlat((0.0, 0.0, 0.0)) if g.georeferenced else None
            if ll is not None:
                st._dim(f"Scene centre: {ll[1]:.6f}, {ll[0]:.6f}")
        else:
            st._dim("This scene has no geo-offset (its coordinates are local).")
        imgui.separator_text("Minimap")
        changed, v = imgui.checkbox("Show minimap", ws.map.visible)
        if changed:
            ws.map.visible = v
        names = ["None (offline)"] + [s.label + (f" ({s.region})" if s.region else "") for s in SOURCES]
        keys = [""] + [s.key for s in SOURCES]
        cur = keys.index(ws.map.source) if ws.map.source in keys else 0
        imgui.begin_disabled(not g.georeferenced)
        imgui.set_next_item_width(-1)
        changed, idx = imgui.combo("##basemap", cur, names)
        imgui.end_disabled()
        if changed:
            ws.map.source = keys[idx]
        if not g.georeferenced:
            st._dim("Choose the scene's CRS above to enable a basemap.")
        elif ws.map.source:
            src = SOURCE_MAP[ws.map.source]
            host = src.url.split("/")[2]
            st._dim(f"Map tiles are downloaded from {host} and cached in ~/.perfgs/tiles. "
                    f"{src.attribution}")
        imgui.set_next_item_width(-1)
        changed, v = imgui.slider_float("##mapsize", ws.map.size, 160.0, 480.0, "map size %.0f px")
        if changed:
            ws.map.size = float(v)

    # ---- status bar ----------------------------------------------------------------------------

    def status_text(self) -> str:
        return self.ws.hover_text()
