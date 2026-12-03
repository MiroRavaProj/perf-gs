# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""The viewer's professional UI: a Dear ImGui (``imgui_bundle``) shell rendered through slangpy.

Layout: a main menu bar, a resizable inspector on the left, a status bar at the bottom and the
3D viewport in between, with lightweight overlays (stats, camera chip, axis gizmo, orbit pivot,
navigation hints, toasts and a training HUD) drawn straight into the viewport.

Everything is immediate mode: each frame reads the session snapshot and posts intent through
:class:`~trainer.frontend.viewer.ui.sections.Actions`, so the render thread never waits on the
orchestrator. Policy (what is enabled when) still comes from the snapshot's ``can_*`` properties.
"""
from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import slangpy as spy

from trainer.frontend.settings import (
    BOOL,
    CHOICE,
    FLOAT,
    GROUPS,
    INT,
    PRESET_NOTES,
    SETTINGS_MAP,
    Setting,
    TrainingSetup,
    group_settings,
)
from trainer.frontend.viewer.session import (
    ERROR,
    INFO,
    KIND_IMAGES,
    KIND_NONE,
    MATCHERS,
    OK,
    WARN,
    DatasetState,
    ToolsState,
    TrainingState,
    View,
    format_count,
    format_duration,
    format_rate,
)
from trainer.frontend.viewer.ui.dock import Rect

if TYPE_CHECKING:
    from trainer.frontend.viewer.camera import CameraRig
    from trainer.frontend.viewer.ui.sections import Actions


def available() -> bool:
    """Whether the ImGui shell can be used (``imgui_bundle`` installed and importable)."""
    if os.environ.get("PERFGS_CLASSIC_UI"):
        return False
    try:
        import imgui_bundle  # noqa: F401
        import slangpy.ui.imgui_bundle  # noqa: F401
    except Exception:  # noqa: BLE001 - any import problem means "use the classic panel"
        return False
    return True


# --------------------------------------------------------------------------------------------
# Viewport preferences and per-frame facts
# --------------------------------------------------------------------------------------------

# (label, top colour, bottom colour, vignette) - display-encoded, like the rasterizer output.
BACKGROUNDS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], float], ...] = (
    ("Studio gradient", (0.165, 0.176, 0.200), (0.067, 0.071, 0.082), 0.55),
    ("Black", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0),
    ("Charcoal", (0.10, 0.105, 0.115), (0.10, 0.105, 0.115), 0.0),
    ("Mid gray", (0.42, 0.42, 0.43), (0.36, 0.36, 0.37), 0.25),
    ("White", (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), 0.0),
)
CHROME = (0.086, 0.090, 0.102)


@dataclass
class ViewportSettings:
    """User preferences for the 3D viewport (navigation feel, render quality, overlays)."""

    smoothing: float = 0.45
    orbit_speed: float = 1.0
    invert_zoom: bool = False
    render_scale: float = 1.0
    adaptive: bool = True
    target_fps: int = 60
    training_fps: int = 30
    background: int = 0
    show_stats: bool = True
    show_gizmo: bool = True
    show_hints: bool = True
    show_pivot: bool = True


@dataclass
class FrameInfo:
    """What the render loop measured, for the stats overlay and status bar."""

    fps: float = 0.0
    frame_ms: float = 0.0
    scene_ms: float = 0.0
    render_size: tuple[int, int] = (0, 0)
    splats: int = 0
    has_data: bool = False
    nav_mode: str = ""
    moving: bool = False
    resolution_scale: float = 1.0
    scene_age_s: float = 0.0
    pivot_flash: float = 0.0          # 0..1, fades out after navigation stops


@dataclass
class UiCommands:
    """Viewer-level actions the UI can trigger beyond the session :class:`Actions`."""

    quit: Callable[[], None] = lambda: None
    save_frame: Callable[[], None] = lambda: None
    level_horizon: Callable[[], None] = lambda: None
    frame_scene: Callable[[], None] = lambda: None
    focus_center: Callable[[], None] = lambda: None
    reset_view: Callable[[], None] = lambda: None
    invalidate: Callable[[], None] = lambda: None
    shortcuts: Sequence[tuple[str, str]] = field(default_factory=tuple)


# --------------------------------------------------------------------------------------------
# Colours, icons and small drawing helpers
# --------------------------------------------------------------------------------------------

def _rgba(r: float, g: float, b: float, a: float = 1.0):
    from imgui_bundle import imgui
    return imgui.ImVec4(r, g, b, a)


def _u32(*rgba: float) -> int:
    """Pack (r, g, b[, a]) into ImU32; a 4-tuple colour plus an alpha overrides its alpha."""
    r, g, b = rgba[:3]
    a = rgba[-1] if len(rgba) > 3 else 1.0

    def c(v: float) -> int:
        return max(0, min(255, int(round(v * 255.0))))
    return (c(a) << 24) | (c(b) << 16) | (c(g) << 8) | c(r)


def _hex(value: int, a: float = 1.0) -> tuple[float, float, float, float]:
    return (((value >> 16) & 255) / 255.0, ((value >> 8) & 255) / 255.0, (value & 255) / 255.0, a)


ACCENT = _hex(0x4C8DFF)
ACCENT_HOVER = _hex(0x6AA0FF)
ACCENT_ACTIVE = _hex(0x3A78E6)
TEXT = _hex(0xE6E8EC)
TEXT_DIM = _hex(0x9097A3)
TEXT_FAINT = _hex(0x5F6673)
GREEN = _hex(0x3DD68C)
AMBER = _hex(0xF5B942)
RED = _hex(0xF0616D)
BLUE = _hex(0x58A6FF)
VIOLET = _hex(0xB48CFF)

BADGE_COLORS = {
    "RUNNING": GREEN, "INITIALIZING": BLUE, "FINALIZING": VIOLET, "STOPPING": AMBER,
    "PAUSED": AMBER, "FAILED": RED, "ERROR": RED, "COMPLETE": GREEN, "EXPORTED": GREEN,
    "STOPPED": AMBER, "READY": ACCENT, "SETUP": VIOLET, "EMPTY": TEXT_FAINT,
    "INSPECTING": BLUE, "LOADING": BLUE, "RECONSTRUCTING": VIOLET, "INSTALLING": VIOLET,
}

NOTICE_COLORS = {OK: GREEN, INFO: BLUE, WARN: AMBER, ERROR: RED}


class _Icons:
    """Font Awesome 6 glyphs, resolved lazily so a missing name degrades to no icon."""

    def __getattr__(self, name: str) -> str:
        try:
            from imgui_bundle import icons_fontawesome_6 as fa
            value = getattr(fa, f"ICON_FA_{name}", "")
        except Exception:  # noqa: BLE001
            value = ""
        setattr(self, name, value)
        return value


ICON = _Icons()


def _label(icon: str, text: str) -> str:
    return f"{icon}  {text}" if icon else text


def _elide_start(text: str, max_width: float) -> str:
    from imgui_bundle import imgui
    if imgui.calc_text_size(text).x <= max_width:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi) // 2
        if imgui.calc_text_size("..." + text[mid:]).x <= max_width:
            hi = mid
        else:
            lo = mid + 1
    return "..." + text[lo:]


def _elide_end(text: str, max_width: float) -> str:
    from imgui_bundle import imgui
    if imgui.calc_text_size(text).x <= max_width:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if imgui.calc_text_size(text[:mid].rstrip() + "...").x <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "..."


# --------------------------------------------------------------------------------------------
# The shell
# --------------------------------------------------------------------------------------------

class StudioUI:
    """Immediate-mode application shell around the 3D viewport."""

    SIDEBAR_W = 380.0       # logical pixels
    SIDEBAR_MIN = 300.0

    def __init__(self, device: spy.Device, *, hub: bool, actions: Actions,
                 setup: TrainingSetup | None, rig: CameraRig, commands: UiCommands,
                 settings: ViewportSettings, scale: float = 1.0, workspace=None,
                 request: Callable[[str], None] | None = None,
                 recent: Callable[[], list[str]] | None = None) -> None:
        from imgui_bundle import imgui, implot

        self._device = device
        self._hub = hub
        self._actions = actions
        self._setup = setup
        self._rig = rig
        self._commands = commands
        self.settings = settings
        self.scale = max(1.0, float(scale))
        self.sidebar_visible = True
        self._sidebar_w = self.SIDEBAR_W * self.scale
        self._show_shortcuts = False
        self._show_about = False
        self._show_metrics = False
        self._log_autoscroll = True
        self._last_log_len = 0
        self._viewport = Rect(0.0, 0.0, 1.0, 1.0)
        self._t0 = time.monotonic()
        self._confirm_open = False
        self.expand_all = False      # open every section (screenshots / tests)

        # sgl's context owns the shared ImGui renderer that draws external draw data.
        self._renderer = spy.ui.Context(device)
        self._ctx = imgui.create_context()
        imgui.set_current_context(self._ctx)
        self._plot_ctx = implot.create_context()
        implot.set_current_context(self._plot_ctx)
        io = imgui.get_io()
        io.set_ini_filename("")
        io.backend_flags |= imgui.BackendFlags_.renderer_has_textures.value
        io.backend_flags |= imgui.BackendFlags_.has_mouse_cursors.value
        io.config_windows_move_from_title_bar_only = True
        self._load_fonts()
        self._apply_theme()
        self.scene_tools = None
        if workspace is not None:
            from trainer.frontend.viewer.ui.scene_tools import SceneToolsUI
            self.scene_tools = SceneToolsUI(
                self, workspace, request=request or (lambda _c: None),
                invalidate=commands.invalidate, recent=recent or (lambda: []))

    # ---- setup -------------------------------------------------------------------------------

    def _load_fonts(self) -> None:
        from imgui_bundle import imgui
        import imgui_bundle

        fonts_dir = os.path.join(os.path.dirname(imgui_bundle.__file__), "assets", "fonts")
        io = imgui.get_io()
        base = 15.0 * self.scale
        self.font_size = base

        def font(path: str, size: float, icons: bool = True):
            if not os.path.exists(path):
                return None
            loaded = io.fonts.add_font_from_file_ttf(path, size)
            fa = os.path.join(fonts_dir, "Font_Awesome_6_Free-Solid-900.otf")
            if icons and os.path.exists(fa):
                cfg = imgui.ImFontConfig()
                cfg.merge_mode = True
                cfg.glyph_min_advance_x = size * 1.15
                cfg.glyph_offset = imgui.ImVec2(0.0, size * 0.04)
                io.fonts.add_font_from_file_ttf(fa, size * 0.88, cfg)
            return loaded

        roboto = os.path.join(fonts_dir, "Roboto")
        self.font_regular = font(os.path.join(roboto, "Roboto-Regular.ttf"), base)
        if self.font_regular is None:
            self.font_regular = io.fonts.add_font_default()
        self.font_bold = font(os.path.join(roboto, "Roboto-Bold.ttf"), base) or self.font_regular
        self.font_mono = font(os.path.join(fonts_dir, "Inconsolata-Medium.ttf"), base * 0.95,
                              icons=False) or self.font_regular
        io.font_default = self.font_regular

    def _apply_theme(self) -> None:
        from imgui_bundle import imgui

        style = imgui.get_style()
        C = imgui.Col_
        bg = _hex(0x1B1D22)
        panel = _hex(0x202329)
        frame = _hex(0x2A2E36)
        frame_hover = _hex(0x333843)
        frame_active = _hex(0x3B4150)
        border = _hex(0x30343D)
        header = _hex(0x272B33)
        colors = {
            C.text: TEXT, C.text_disabled: TEXT_FAINT,
            C.window_bg: panel, C.child_bg: _hex(0x1E2026), C.popup_bg: _hex(0x22252C, 0.98),
            C.border: border, C.border_shadow: (0, 0, 0, 0),
            C.frame_bg: frame, C.frame_bg_hovered: frame_hover, C.frame_bg_active: frame_active,
            C.title_bg: bg, C.title_bg_active: bg, C.title_bg_collapsed: bg,
            C.menu_bar_bg: _hex(0x17191D),
            C.scrollbar_bg: (0, 0, 0, 0), C.scrollbar_grab: _hex(0x3A3F4A),
            C.scrollbar_grab_hovered: _hex(0x4A505D), C.scrollbar_grab_active: _hex(0x5A6170),
            C.check_mark: ACCENT, C.slider_grab: ACCENT, C.slider_grab_active: ACCENT_HOVER,
            C.button: frame, C.button_hovered: frame_hover, C.button_active: frame_active,
            C.header: header, C.header_hovered: _hex(0x2F343E), C.header_active: _hex(0x363C48),
            C.separator: border, C.separator_hovered: ACCENT, C.separator_active: ACCENT,
            C.resize_grip: (0, 0, 0, 0), C.resize_grip_hovered: (*ACCENT[:3], 0.6),
            C.resize_grip_active: ACCENT,
            C.tab: header, C.tab_hovered: frame_hover, C.tab_selected: frame,
            C.plot_lines: ACCENT, C.plot_histogram: ACCENT,
            C.table_header_bg: header, C.table_border_strong: border,
            C.table_border_light: _hex(0x2A2E36), C.table_row_bg: (0, 0, 0, 0),
            C.table_row_bg_alt: (1, 1, 1, 0.02),
            C.text_selected_bg: (*ACCENT[:3], 0.35), C.nav_cursor: ACCENT,
            C.modal_window_dim_bg: (0.0, 0.0, 0.0, 0.55),
        }
        for idx, value in colors.items():
            style.set_color_(idx.value, _rgba(*value))

        style.window_padding = imgui.ImVec2(14, 12)
        style.frame_padding = imgui.ImVec2(9, 6)
        style.item_spacing = imgui.ImVec2(8, 7)
        style.item_inner_spacing = imgui.ImVec2(6, 5)
        style.cell_padding = imgui.ImVec2(6, 4)
        style.indent_spacing = 14
        style.scrollbar_size = 11
        style.grab_min_size = 10
        style.window_rounding = 0
        style.child_rounding = 6
        style.frame_rounding = 5
        style.popup_rounding = 6
        style.scrollbar_rounding = 6
        style.grab_rounding = 4
        style.tab_rounding = 5
        style.window_border_size = 0
        style.child_border_size = 1
        style.popup_border_size = 1
        style.frame_border_size = 0
        style.separator_text_border_size = 1
        style.window_title_align = imgui.ImVec2(0.0, 0.5)
        style.anti_aliased_lines = True
        style.anti_aliased_fill = True
        style.scale_all_sizes(self.scale)

    # ---- input -------------------------------------------------------------------------------

    def _activate(self) -> None:
        from imgui_bundle import imgui, implot
        imgui.set_current_context(self._ctx)
        implot.set_current_context(self._plot_ctx)

    def handle_keyboard(self, event) -> bool:
        from slangpy.ui import imgui_bundle as bridge
        self._activate()
        return bool(bridge.handle_keyboard_event(event))

    def handle_mouse(self, event) -> bool:
        from slangpy.ui import imgui_bundle as bridge
        self._activate()
        return bool(bridge.handle_mouse_event(event))

    @property
    def wants_keyboard(self) -> bool:
        from imgui_bundle import imgui
        self._activate()
        return bool(imgui.get_io().want_text_input)

    def cursor_shape(self) -> spy.CursorShape | None:
        """The cursor ImGui asks for while it owns the mouse (resize borders, text fields)."""
        from imgui_bundle import imgui
        self._activate()
        if not imgui.get_io().want_capture_mouse:
            tools = self.scene_tools
            if tools is not None and (tools.ws.gizmo.active or tools.ws.gizmo.hover):
                return spy.CursorShape.hand
            if tools is not None and (tools.ws.measures.tool or tools.ws.inspect):
                return spy.CursorShape.crosshair
            return None
        cursor = imgui.get_mouse_cursor()
        M = imgui.MouseCursor_
        mapping = {
            M.text_input.value: spy.CursorShape.ibeam,
            M.resize_ew.value: spy.CursorShape.hresize,
            M.resize_ns.value: spy.CursorShape.vresize,
            M.hand.value: spy.CursorShape.hand,
        }
        return mapping.get(int(cursor), spy.CursorShape.arrow)

    @property
    def viewport(self) -> Rect:
        """The 3D viewport rect (window pixels) laid out by the last :meth:`build`."""
        return self._viewport

    def toggle_sidebar(self) -> None:
        self.sidebar_visible = not self.sidebar_visible

    def toggle_shortcuts(self) -> None:
        self._show_shortcuts = not self._show_shortcuts

    # ---- frame -------------------------------------------------------------------------------

    def build(self, width: int, height: int, dt: float, view: View, info: FrameInfo) -> Rect:
        """Lay out and record the whole UI for one frame; returns the viewport rect."""
        from imgui_bundle import imgui
        from slangpy.ui import imgui_bundle as bridge

        self._activate()
        bridge.begin_frame(max(1, width), max(1, height), max(1e-4, float(dt)))
        w, h = float(max(1, width)), float(max(1, height))

        menu_h = self._menu_bar(view, info)
        status_h = self._status_bar(view, info, w, h)
        top, bottom = menu_h, h - status_h
        left = 0.0
        if self.sidebar_visible:
            left = self._sidebar(view, info, top, bottom - top, w)
        self._viewport = Rect(left, top, max(1.0, w - left), max(1.0, bottom - top))

        self._viewport_overlays(view, info)
        if self.scene_tools is not None:
            self.scene_tools.viewport(view, info)
        self._confirm_modal(view)
        if self._show_shortcuts:
            self._shortcuts_window()
        if self._show_about:
            self._about_window()
        if self._show_metrics:
            opened = imgui.show_metrics_window(True)
            self._show_metrics = bool(opened) if opened is not None else self._show_metrics
        return self._viewport

    def render(self, target: spy.Texture, encoder: spy.CommandEncoder) -> None:
        """Finish the ImGui frame and record its draw data into ``target``."""
        from imgui_bundle import imgui
        from slangpy.ui import imgui_bundle as bridge

        self._activate()
        imgui.render()
        draw_data = imgui.get_draw_data()
        bridge.sync_draw_data_textures(self._device, self._renderer, draw_data)
        bridge.render_imgui_draw_data(self._renderer, draw_data, target, encoder)
        from trainer.frontend.viewer.ui import textures as ui_textures
        ui_textures.end_frame()      # evicted UI textures are released a frame later

    # ---- widgets -----------------------------------------------------------------------------

    def _primary_button(self, label: str, *, enabled: bool = True, width: float = -1.0,
                        color=ACCENT) -> bool:
        from imgui_bundle import imgui
        C = imgui.Col_
        hover = tuple(min(1.0, c * 1.12) for c in color[:3]) + (1.0,)
        active = tuple(c * 0.88 for c in color[:3]) + (1.0,)
        imgui.push_style_color(C.button.value, _u32(*color))
        imgui.push_style_color(C.button_hovered.value, _u32(*hover))
        imgui.push_style_color(C.button_active.value, _u32(*active))
        imgui.push_style_color(C.text.value, _u32(1, 1, 1, 1))
        imgui.begin_disabled(not enabled)
        size = imgui.ImVec2(width if width > 0 else imgui.get_content_region_avail().x,
                            imgui.get_frame_height() * 1.25)
        clicked = imgui.button(label, size)
        imgui.end_disabled()
        imgui.pop_style_color(4)
        return clicked and enabled

    def _button(self, label: str, *, enabled: bool = True, width: float = -1.0,
                tooltip: str = "") -> bool:
        from imgui_bundle import imgui
        imgui.begin_disabled(not enabled)
        size = imgui.ImVec2(width if width > 0 else imgui.get_content_region_avail().x, 0)
        clicked = imgui.button(label, size)
        imgui.end_disabled()
        if tooltip and imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled.value):
            imgui.set_tooltip(tooltip)
        return clicked and enabled

    def _buttons_row(self, specs: Sequence[tuple[str, bool, Callable[[], None]]]) -> None:
        """Equal-width buttons on one line: (label, enabled, action)."""
        from imgui_bundle import imgui
        if not specs:
            return
        spacing = imgui.get_style().item_spacing.x
        avail = imgui.get_content_region_avail().x
        each = (avail - spacing * (len(specs) - 1)) / len(specs)
        for i, (label, enabled, action) in enumerate(specs):
            if i:
                imgui.same_line()
            if self._button(label, enabled=enabled, width=each):
                action()

    def _badge(self, text: str, color, *, draw_list=None, pos=None) -> None:
        """A rounded pill; inline (advances the cursor) unless ``pos`` is given."""
        from imgui_bundle import imgui
        pad_x, pad_y = 7.0 * self.scale, 2.0 * self.scale
        imgui.push_font(self.font_bold, self.font_size * 0.8)
        size = imgui.calc_text_size(text)
        inline = pos is None
        if inline:
            p = imgui.get_cursor_screen_pos()
            pos = (p.x, p.y + (imgui.get_text_line_height() - size.y) * 0.5 - pad_y + 1)
            draw_list = imgui.get_window_draw_list()
        x, y = pos
        box_w, box_h = size.x + 2 * pad_x, size.y + 2 * pad_y
        draw_list.add_rect_filled(imgui.ImVec2(x, y), imgui.ImVec2(x + box_w, y + box_h),
                                  _u32(color[0], color[1], color[2], 0.18), box_h * 0.5)
        draw_list.add_rect(imgui.ImVec2(x, y), imgui.ImVec2(x + box_w, y + box_h),
                           _u32(color[0], color[1], color[2], 0.55), box_h * 0.5)
        draw_list.add_text(imgui.ImVec2(x + pad_x, y + pad_y), _u32(*color), text)
        imgui.pop_font()
        if inline:
            imgui.dummy(imgui.ImVec2(box_w, imgui.get_text_line_height()))

    def _dim(self, text: str, *, wrap: bool = True) -> None:
        from imgui_bundle import imgui
        imgui.push_style_color(imgui.Col_.text.value, _u32(*TEXT_DIM))
        if wrap:
            imgui.text_wrapped(text)
        else:
            imgui.text_unformatted(text)
        imgui.pop_style_color()

    def _colored(self, color, text: str, *, wrap: bool = True) -> None:
        from imgui_bundle import imgui
        imgui.push_style_color(imgui.Col_.text.value, _u32(*color))
        if wrap:
            imgui.text_wrapped(text)
        else:
            imgui.text_unformatted(text)
        imgui.pop_style_color()

    def _help_marker(self, text: str) -> None:
        from imgui_bundle import imgui
        if not text:
            return
        imgui.same_line()
        self._colored(TEXT_FAINT, ICON.CIRCLE_QUESTION or "(?)", wrap=False)
        if imgui.is_item_hovered():
            imgui.begin_tooltip()
            imgui.push_text_wrap_pos(imgui.get_font_size() * 26.0)
            imgui.text_unformatted(text)
            imgui.pop_text_wrap_pos()
            imgui.end_tooltip()

    def _kv_table(self, table_id: str, rows: Sequence[tuple[str, str]],
                  label_w: float = 112.0) -> None:
        from imgui_bundle import imgui
        rows = [(k, v) for k, v in rows if v not in (None, "")]
        if not rows:
            return
        T = imgui.TableFlags_
        if imgui.begin_table(table_id, 2, T.sizing_fixed_fit.value | T.no_pad_outer_x.value):
            imgui.table_setup_column("k", imgui.TableColumnFlags_.width_fixed.value,
                                     label_w * self.scale)
            imgui.table_setup_column("v", imgui.TableColumnFlags_.width_stretch.value)
            for key, value in rows:
                imgui.table_next_row()
                imgui.table_next_column()
                self._dim(key, wrap=False)
                imgui.table_next_column()
                imgui.text_wrapped(str(value))
            imgui.end_table()

    def _section(self, title: str, icon: str, *, default_open: bool = True,
                 summary: str = "") -> bool:
        from imgui_bundle import imgui
        flags = imgui.TreeNodeFlags_.default_open.value if default_open else 0
        flags |= imgui.TreeNodeFlags_.frame_padding.value | imgui.TreeNodeFlags_.span_avail_width.value
        imgui.spacing()
        if self.expand_all:
            imgui.set_next_item_open(True)
        imgui.push_font(self.font_bold, self.font_size)
        imgui.push_style_var(imgui.StyleVar_.frame_padding.value,
                             imgui.ImVec2(8 * self.scale, 7 * self.scale))
        cursor = imgui.get_cursor_screen_pos()
        avail_w = imgui.get_content_region_avail().x
        opened = imgui.collapsing_header(f"{_label(icon, title)}###sec_{title}", flags)
        imgui.pop_style_var()
        imgui.pop_font()
        if summary:
            # Right-aligned live summary on the header row.
            draw = imgui.get_window_draw_list()
            text = _elide_start(summary, avail_w * 0.45)
            size = imgui.calc_text_size(text)
            x = cursor.x + avail_w - size.x - 10 * self.scale
            y = cursor.y + (imgui.get_frame_height() + 2 * self.scale - size.y) * 0.5
            draw.add_text(imgui.ImVec2(x, y), _u32(*TEXT_DIM), text)
        if opened:
            imgui.spacing()
        return opened

    # ---- menu bar ----------------------------------------------------------------------------

    def _menu_bar(self, view: View, info: FrameInfo) -> float:
        from imgui_bundle import imgui

        a, c = self._actions, self._commands
        height = 0.0
        imgui.push_style_var(imgui.StyleVar_.frame_padding.value,
                             imgui.ImVec2(10 * self.scale, 7 * self.scale))
        if imgui.begin_main_menu_bar():
            imgui.push_font(self.font_bold, self.font_size)
            self._colored(ACCENT, f"{ICON.CUBES}  PERF-GS", wrap=False)
            imgui.pop_font()
            imgui.dummy(imgui.ImVec2(6 * self.scale, 0))
            if imgui.begin_menu("File"):
                if self._hub and self.scene_tools is not None:
                    self.scene_tools.file_menu(view)
                if self._hub and a.browse is not None and imgui.menu_item_simple(
                        _label(ICON.FOLDER_OPEN, "Open dataset..."), "Ctrl+O", False, view.can_drop):
                    a.browse()
                if self._hub and imgui.menu_item_simple(
                        _label(ICON.FILE_EXPORT, "Export PLY..."), "Ctrl+E", False, view.can_export):
                    a.export()
                if self._hub and a.reveal_export is not None and imgui.menu_item_simple(
                        _label(ICON.FOLDER, "Show export in folder"), None, False,
                        bool(view.result.exported_path)):
                    a.reveal_export()
                if imgui.menu_item_simple(_label(ICON.CAMERA, "Save frame as PNG"), "P"):
                    c.save_frame()
                imgui.separator()
                if imgui.menu_item_simple(_label(ICON.POWER_OFF, "Quit"), "Alt+F4"):
                    c.quit()
                imgui.end_menu()
            if imgui.begin_menu("View"):
                s = self.settings
                if imgui.menu_item_simple("Inspector panel", "F1", self.sidebar_visible):
                    self.toggle_sidebar()
                imgui.separator()
                for label, attr in (("Statistics overlay", "show_stats"),
                                    ("Axis gizmo", "show_gizmo"),
                                    ("Orbit pivot marker", "show_pivot"),
                                    ("Navigation hints", "show_hints")):
                    if imgui.menu_item_simple(label, None, getattr(s, attr)):
                        setattr(s, attr, not getattr(s, attr))
                imgui.separator()
                if imgui.begin_menu("Background"):
                    for i, (name, *_rest) in enumerate(BACKGROUNDS):
                        if imgui.menu_item_simple(name, None, s.background == i):
                            s.background = i
                    imgui.end_menu()
                if imgui.menu_item_simple("Adaptive resolution", None, s.adaptive):
                    s.adaptive = not s.adaptive
                imgui.end_menu()
            if imgui.begin_menu("Camera"):
                if imgui.menu_item_simple(_label(ICON.EXPAND, "Frame scene"), "F"):
                    c.frame_scene()
                if imgui.menu_item_simple(_label(ICON.LOCATION_CROSSHAIRS, "Orbit scene centre"), "G"):
                    c.focus_center()
                if imgui.menu_item_simple(_label(ICON.HOUSE, "Reset view"), "Home"):
                    c.reset_view()
                if imgui.menu_item_simple(_label(ICON.RULER_HORIZONTAL, "Level horizon"), "Y"):
                    c.level_horizon()
                imgui.separator()
                has = bool(self._rig.cameras)
                if imgui.menu_item_simple(_label(ICON.FORWARD_STEP, "Next dataset camera"), "C",
                                          False, has):
                    self._rig.step(+1)
                if imgui.menu_item_simple(_label(ICON.BACKWARD_STEP, "Previous dataset camera"), "V",
                                          False, has):
                    self._rig.step(-1)
                if imgui.menu_item_simple("Free-fly", None, self._rig.index < 0, self._rig.index >= 0):
                    self._rig.snap_to(-1)
                imgui.end_menu()
            if self.scene_tools is not None:
                self.scene_tools.tools_menu()
            if imgui.begin_menu("Help"):
                if imgui.menu_item_simple(_label(ICON.KEYBOARD, "Controls and shortcuts"), "F2",
                                          self._show_shortcuts):
                    self.toggle_shortcuts()
                if imgui.menu_item_simple("Debug metrics", None, self._show_metrics):
                    self._show_metrics = not self._show_metrics
                if imgui.menu_item_simple(_label(ICON.FOLDER_OPEN, "Open error logs")):
                    from trainer.frontend.reporting import crash_log
                    try:
                        crash_log.open_folder()
                    except OSError as error:
                        print(f"[diagnostics] could not open the logs folder: {error}")
                imgui.separator()
                if imgui.menu_item_simple(_label(ICON.CIRCLE_INFO, "About PERF-GS")):
                    self._show_about = True
                imgui.end_menu()

            # Right side: state pill and frame rate.
            badge = view.status_badge
            color = BADGE_COLORS.get(badge, TEXT_DIM)
            fps = f"{info.fps:5.0f} FPS" if info.fps > 0 else ""
            imgui.push_font(self.font_bold, self.font_size * 0.8)
            badge_w = imgui.calc_text_size(badge).x + 14 * self.scale
            imgui.pop_font()
            fps_w = imgui.calc_text_size("0000 FPS").x
            x = imgui.get_window_width() - badge_w - fps_w - 34 * self.scale
            height = imgui.get_window_height()
            if x > imgui.get_cursor_pos_x():
                imgui.set_cursor_pos_x(x)
                self._colored(TEXT_FAINT, fps, wrap=False)
                imgui.same_line(0, 14 * self.scale)
                imgui.push_font(self.font_bold, self.font_size * 0.8)
                box_h = imgui.get_text_line_height() + 4.0 * self.scale
                imgui.pop_font()
                pos = imgui.get_cursor_screen_pos()
                self._badge(badge, color, draw_list=imgui.get_window_draw_list(),
                            pos=(pos.x, imgui.get_window_pos().y + (height - box_h) * 0.5))
            imgui.end_main_menu_bar()
        imgui.pop_style_var()
        return height

    # ---- status bar --------------------------------------------------------------------------

    def _status_bar(self, view: View, info: FrameInfo, w: float, h: float) -> float:
        from imgui_bundle import imgui

        bar_h = imgui.get_frame_height() + 6 * self.scale
        W = imgui.WindowFlags_
        flags = (W.no_decoration.value | W.no_move.value | W.no_saved_settings.value
                 | W.no_focus_on_appearing.value | W.no_bring_to_front_on_focus.value
                 | W.no_nav.value | W.no_scroll_with_mouse.value)
        imgui.set_next_window_pos(imgui.ImVec2(0, h - bar_h))
        imgui.set_next_window_size(imgui.ImVec2(w, bar_h))
        imgui.push_style_color(imgui.Col_.window_bg.value, _u32(*_hex(0x17191D)))
        imgui.push_style_var(imgui.StyleVar_.window_padding.value,
                             imgui.ImVec2(12 * self.scale, 3 * self.scale))
        if imgui.begin("##statusbar", None, flags)[0]:
            draw = imgui.get_window_draw_list()
            color = BADGE_COLORS.get(view.status_badge, TEXT_DIM)
            p = imgui.get_cursor_screen_pos()
            line_h = imgui.get_text_line_height()
            pulse = 1.0
            if view.training_state == TrainingState.RUNNING:
                pulse = 0.55 + 0.45 * math.sin((time.monotonic() - self._t0) * 4.0)
            draw.add_circle_filled(imgui.ImVec2(p.x + 4 * self.scale, p.y + line_h * 0.5 + 3 * self.scale),
                                   4 * self.scale, _u32(color[0], color[1], color[2], pulse))
            imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + 14 * self.scale)
            imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + 3 * self.scale)
            label = view.state_label
            if view.activity.active:
                label = f"{label}  -  {view.activity.caption()}"
            imgui.text_unformatted(label)

            if view.training_live and view.stats.total > 0:
                imgui.same_line(0, 18 * self.scale)
                bar_w = min(220 * self.scale, w * 0.18)
                imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + 2 * self.scale)
                imgui.push_style_color(imgui.Col_.plot_histogram.value, _u32(*color))
                imgui.progress_bar(view.stats.fraction, imgui.ImVec2(bar_w, line_h * 0.55), "")
                imgui.pop_style_color()

            parts = []
            coords = self.scene_tools.status_text() if self.scene_tools is not None else ""
            if coords:
                parts.append(f"{ICON.LOCATION_DOT} {coords}")
            if info.splats:
                parts.append(f"{ICON.CUBES} {format_count(info.splats)} splats")
            if info.render_size[0]:
                pct = int(round(info.resolution_scale * 100))
                parts.append(f"{info.render_size[0]}x{info.render_size[1]}"
                             + (f" ({pct}%)" if pct != 100 else ""))
            if info.fps:
                parts.append(f"{info.fps:.0f} FPS  {info.frame_ms:.1f} ms")
            right = "     ".join(parts)
            rw = imgui.calc_text_size(right).x
            imgui.same_line(max(imgui.get_cursor_pos_x() + 20 * self.scale,
                                imgui.get_window_width() - rw - 14 * self.scale))
            self._colored(TEXT_DIM, right, wrap=False)
        imgui.end()
        imgui.pop_style_var()
        imgui.pop_style_color()
        return bar_h

    # ---- inspector ---------------------------------------------------------------------------

    def _sidebar(self, view: View, info: FrameInfo, top: float, height: float, w: float) -> float:
        from imgui_bundle import imgui

        W = imgui.WindowFlags_
        min_w = self.SIDEBAR_MIN * self.scale
        max_w = max(min_w, w * 0.55)
        self._sidebar_w = float(min(max(self._sidebar_w, min_w), max_w))
        imgui.set_next_window_pos(imgui.ImVec2(0, top))
        imgui.set_next_window_size(imgui.ImVec2(self._sidebar_w, height))
        imgui.set_next_window_size_constraints(imgui.ImVec2(min_w, height), imgui.ImVec2(max_w, height))
        flags = (W.no_title_bar.value | W.no_move.value | W.no_collapse.value
                 | W.no_saved_settings.value | W.no_bring_to_front_on_focus.value)
        imgui.push_style_var(imgui.StyleVar_.window_border_size.value, 1.0)
        if imgui.begin("Inspector##sidebar", None, flags)[0]:
            self._sidebar_w = float(imgui.get_window_width())
            self._status_card(view)
            if self._hub:
                self._dataset_section(view)
            self._training_section(view)
            if self._hub:
                self._result_section(view)
                self._settings_section(view)
            if self.scene_tools is not None:
                self.scene_tools.sections(view, info)
            self._loss_section(view)
            self._viewport_section(view, info)
            self._log_section(view)
            imgui.dummy(imgui.ImVec2(0, 12 * self.scale))
        imgui.end()
        imgui.pop_style_var()
        return self._sidebar_w

    def _status_card(self, view: View) -> None:
        from imgui_bundle import imgui

        badge = view.status_badge
        color = BADGE_COLORS.get(badge, TEXT_DIM)
        title = (view.dataset.name if view.has_dataset and view.dataset.name else "No dataset")
        subtitle = view.state_label

        imgui.push_style_color(imgui.Col_.child_bg.value, _u32(*_hex(0x1A1C21)))
        imgui.push_style_var(imgui.StyleVar_.window_padding.value,
                             imgui.ImVec2(12 * self.scale, 10 * self.scale))
        child = imgui.ChildFlags_
        if imgui.begin_child("##status_card", imgui.ImVec2(0, 0),
                             child.borders.value | child.auto_resize_y.value
                             | child.always_use_window_padding.value):
            draw = imgui.get_window_draw_list()
            wp = imgui.get_window_pos()
            ws = imgui.get_window_size()
            draw.add_rect_filled(wp, imgui.ImVec2(wp.x + 3 * self.scale, wp.y + ws.y),
                                 _u32(*color), 6 * self.scale,
                                 imgui.ImDrawFlags_.round_left.value)
            self._badge(badge, color)
            imgui.push_font(self.font_bold, self.font_size * 1.3)
            imgui.text_unformatted(_elide_start(title, imgui.get_content_region_avail().x))
            imgui.pop_font()
            if subtitle and subtitle.lower() != title.lower():
                self._dim(subtitle)
            hint = view.next_step()
            if hint and hint != subtitle:
                imgui.spacing()
                self._colored(TEXT, f"{ICON.ARROW_RIGHT}  {hint}")
            activity = view.activity
            if activity.active:
                imgui.spacing()
                spinner = "|/-\\"[int((time.monotonic() - self._t0) * 8) % 4]
                text = activity.caption() if activity.determinate else f"{activity.caption()}  {spinner}"
                self._colored(TEXT_DIM, text)
                if activity.determinate:
                    imgui.push_style_color(imgui.Col_.plot_histogram.value, _u32(*color))
                    imgui.progress_bar(float(activity.fraction or 0.0),
                                       imgui.ImVec2(-1, 6 * self.scale), "")
                    imgui.pop_style_color()
            for notice in list(view.notices)[-2:]:
                if notice.sticky:
                    imgui.spacing()
                    self._colored(NOTICE_COLORS.get(notice.kind, TEXT_DIM),
                                  f"{self._notice_icon(notice.kind)}  {notice.text}")
        imgui.end_child()
        imgui.pop_style_var()
        imgui.pop_style_color()

    @staticmethod
    def _notice_icon(kind: str) -> str:
        return {OK: ICON.CIRCLE_CHECK, INFO: ICON.CIRCLE_INFO, WARN: ICON.TRIANGLE_EXCLAMATION,
                ERROR: ICON.CIRCLE_XMARK}.get(kind, ICON.CIRCLE_INFO)

    # -- dataset --

    def _dataset_section(self, view: View) -> None:
        from imgui_bundle import imgui

        a = self._actions
        state = view.dataset_state
        summary = view.dataset.kind_label if view.has_dataset and view.dataset.kind != KIND_NONE else ""
        if not self._section("Dataset", ICON.DATABASE, summary=summary):
            return
        if state == DatasetState.EMPTY:
            if a.browse is not None and self._primary_button(
                    _label(ICON.FOLDER_OPEN, "Open dataset folder..."), enabled=view.can_drop):
                a.browse()
            self._dim("Or drop a COLMAP scene or a folder of photos onto the window.")
            return

        if state in (DatasetState.INSPECTING, DatasetState.LOADING, DatasetState.RECONSTRUCTING):
            self._kv_table("ds_busy", [("Folder", view.dataset.name or "..."),
                                       ("Detected", view.dataset.kind_label
                                        if view.dataset.kind != KIND_NONE else "")])
            return

        if state == DatasetState.ERROR:
            self._colored(RED, f"{ICON.CIRCLE_XMARK}  Could not load dataset")
            if view.dataset_error:
                self._dim(view.dataset_error)
            if view.dataset.path:
                self._dim(view.dataset.path)
            if a.browse is not None and self._primary_button(
                    _label(ICON.FOLDER_OPEN, "Try another folder..."), enabled=view.can_drop):
                a.browse()
            return

        ds = view.dataset
        width = imgui.get_content_region_avail().x - 120 * self.scale
        rows = [("Type", ds.kind_label), ("Contents", ds.summary()),
                ("Location", _elide_start(ds.path, width))]
        if ds.scene_dir and ds.kind == KIND_IMAGES:
            rows.append(("COLMAP scene", _elide_start(ds.scene_dir, width)))
        self._kv_table("ds_info", rows)
        if imgui.is_item_hovered() and ds.path:
            imgui.set_tooltip(ds.path)

        needs_recon = ds.kind == KIND_IMAGES and not ds.scene_dir
        if needs_recon:
            imgui.spacing()
            imgui.separator_text("Reconstruction")
            tools = {ToolsState.READY: (GREEN, "installed"), ToolsState.INSTALLING: (BLUE, "installing"),
                     ToolsState.MISSING: (AMBER, "not installed")}.get(view.tools_state, (TEXT_DIM, ""))
            self._dim("COLMAP tools", wrap=False)
            imgui.same_line()
            self._colored(tools[0], tools[1], wrap=False)
            imgui.begin_disabled(view.busy)
            imgui.set_next_item_width(-1)
            idx = MATCHERS.index(view.matcher) if view.matcher in MATCHERS else 0
            changed, idx = imgui.combo("##matcher", idx, list(MATCHERS))
            if changed:
                a.select_matcher(idx)
            if imgui.is_item_hovered():
                imgui.set_tooltip("Feature matcher: exhaustive for unordered photos, "
                                  "sequential for video frames, vocab_tree for large sets.")
            imgui.end_disabled()
            imgui.begin_disabled(not view.can_install_tools)
            changed, value = imgui.checkbox("Use CUDA builds##recon_cuda", bool(view.recon_cuda))
            if changed:
                a.set_recon_cuda(value)
            imgui.end_disabled()
            if view.tools_state != ToolsState.READY:
                if self._button(_label(ICON.DOWNLOAD, "Install reconstruction tools"),
                                enabled=view.can_install_tools):
                    a.install_tools()
            if self._primary_button(_label(ICON.WAND_MAGIC_SPARKLES, "Reconstruct to COLMAP"),
                                    enabled=view.can_reconstruct):
                a.reconstruct()
        self._confirm_inline(view, "dataset")

        if not view.training_live and a.browse is not None and not view.has_result:
            imgui.spacing()
            if self._button(_label(ICON.FOLDER_OPEN, "Open another dataset..."), enabled=view.can_drop):
                a.browse()

    # -- training --

    def _training_section(self, view: View) -> None:
        from imgui_bundle import imgui

        a = self._actions
        state = view.training_state
        if self._hub and not view.trainable and not view.training_live and not view.has_result:
            return
        has_content = (
            (self._setup is not None and view.show_run_settings)
            or (not self._hub and state == TrainingState.IDLE)
            or view.training_live or bool(view.training_error))
        if not has_content:
            return
        summary = ""
        if state == TrainingState.RUNNING:
            summary = f"{view.stats.percent:.0f}%"
        elif view.training_live:
            summary = str(state)
        if not self._section("Training", ICON.GEARS or ICON.GEAR, summary=summary):
            return

        if self._setup is not None and view.show_run_settings:
            self._setting_row(view, SETTINGS_MAP["preset"], compact=True)
            note = PRESET_NOTES.get(str(self._setup.get("preset")), "")
            if note:
                self._dim(note)
            for key in ("iters", "max_splats", "auto_scale"):
                self._setting_row(view, SETTINGS_MAP[key], compact=True)
            summary_line = self._setup.scale_summary() if hasattr(self._setup, "scale_summary") else ""
            if summary_line:
                self._dim(summary_line)
            imgui.spacing()
            if not view.has_result:
                if self._primary_button(_label(ICON.PLAY, "Start training"),
                                        enabled=view.can_start_training, color=GREEN):
                    a.start_training()
            if view.next_run_setup:
                label = "Discard model and train again" if view.unexported else "Train again"
                if self._primary_button(_label(ICON.ARROWS_ROTATE, label),
                                        enabled=view.can_restart_training, color=GREEN):
                    a.restart_training()
                if self._button(_label(ICON.ARROW_LEFT, "Back to trained model")):
                    a.back_to_result()
        elif not self._hub and state == TrainingState.IDLE:
            self._dim("Ready to train." if view.trainable else "Waiting for the scene...")
            if self._primary_button(_label(ICON.PLAY, "Start training"),
                                    enabled=view.can_start_training, color=GREEN):
                a.start_training()

        if view.training_live:
            self._training_live(view)
        if view.training_error:
            self._colored(RED, f"{ICON.CIRCLE_XMARK}  Training failed")
            self._dim(view.training_error)
        self._confirm_inline(view, "training")

    def _training_live(self, view: View) -> None:
        from imgui_bundle import imgui

        a = self._actions
        stats = view.stats
        color = BADGE_COLORS.get(view.status_badge, ACCENT)
        if view.activity.active:
            self._colored(TEXT_DIM, view.activity.caption())
            imgui.push_style_color(imgui.Col_.plot_histogram.value, _u32(*color))
            imgui.progress_bar(float(view.activity.fraction or 0.0), imgui.ImVec2(-1, 0), "")
            imgui.pop_style_color()
        elif stats.total > 0:
            imgui.push_style_color(imgui.Col_.plot_histogram.value, _u32(*color))
            imgui.progress_bar(stats.fraction, imgui.ImVec2(-1, 0),
                               f"{stats.step:,} / {stats.total:,}   ({stats.percent:.1f}%)")
            imgui.pop_style_color()
        else:
            self._dim(f"Iteration {stats.step:,}" if stats.step else "Starting...")

        rows = [("Throughput", format_rate(stats.it_per_s)),
                ("Elapsed", format_duration(stats.elapsed_s)),
                ("Remaining", format_duration(stats.eta_s) if stats.eta_s is not None else ""),
                ("Splats", format_count(stats.gaussians) if stats.gaussians else "")]
        if stats.psnr is not None:
            rows.append(("Sampled PSNR", f"{stats.psnr:.2f} dB"))
        if stats.loss is not None:
            rows.append(("Sampled loss", f"{stats.loss:.5f}"))
        if stats.sh_degree:
            rows.append(("SH degree", str(stats.sh_degree)))
        if stats.densify_step:
            rows.append(("Densified", f"@ {stats.densify_step:,}"
                         + (f" ({stats.densify_kind})" if stats.densify_kind else "")))
        self._kv_table("train_stats", rows)
        if view.activity.detail and not view.activity.active:
            self._dim(view.activity.detail)
        imgui.spacing()
        specs = []
        if view.can_resume:
            specs.append((_label(ICON.PLAY, "Resume"), True, a.resume))
        else:
            specs.append((_label(ICON.PAUSE, "Pause"), view.can_pause, a.pause))
        specs.append((_label(ICON.STOP, "Stop"), view.can_stop, a.stop))
        self._buttons_row(specs)

    # -- result --

    def _result_section(self, view: View) -> None:
        from imgui_bundle import imgui

        a = self._actions
        finished = view.has_result and not view.training_live and not view.next_run_setup
        if not finished and not view.result_error:
            return
        if not self._section("Result", ICON.CIRCLE_CHECK, summary=view.result.quality()):
            return
        r = view.result
        self._kv_table("result", [("Iterations", f"{r.iterations:,}"),
                                  ("Training time", format_duration(r.wall_s)),
                                  ("Model", f"{format_count(r.splats)} splats"),
                                  ("Exported", f"{r.exported_mb:.1f} MB" if r.exported_path else "")])
        if r.exported_path:
            self._dim(_elide_start(r.exported_path, imgui.get_content_region_avail().x))
            if imgui.is_item_hovered():
                imgui.set_tooltip(r.exported_path)
        imgui.spacing()
        if self._setup is not None:
            changed, value = imgui.checkbox("Remove floaters", bool(self._setup.get("export_cleanup")))
            if changed:
                self._setup.set("export_cleanup", value)
            if imgui.is_item_hovered():
                imgui.set_tooltip(SETTINGS_MAP["export_cleanup"].about)
        if self._primary_button(_label(ICON.FILE_EXPORT, "Export PLY..."), enabled=view.can_export):
            a.export()
        if r.exported_path and a.reveal_export is not None:
            if self._button(_label(ICON.FOLDER_OPEN, "Show in folder")):
                a.reveal_export()
        imgui.spacing()
        label = "Discard and train again" if view.unexported else "Train again"
        self._buttons_row([
            (_label(ICON.ARROWS_ROTATE, label), view.can_restart_training, a.restart_training),
            (_label(ICON.SLIDERS, "Change settings"), view.can_restart_training,
             a.configure_next_run),
        ])
        if a.browse is not None and self._button(_label(ICON.FOLDER_OPEN, "Open another dataset..."),
                                                 enabled=view.can_drop):
            a.new_dataset()
        self._dim("Each run starts again from the original point cloud.")
        if view.result_error:
            self._colored(RED, f"{ICON.CIRCLE_XMARK}  Export failed")
            self._dim(view.result_error)

    # -- settings --

    def _settings_section(self, view: View) -> None:
        from imgui_bundle import imgui

        if self._setup is None or not view.trainable:
            return
        if not self._section("Training settings", ICON.SLIDERS, default_open=False,
                             summary=self._setup.get("preset") and str(self._setup.get("preset"))):
            return
        locked = not view.can_configure
        if locked:
            self._colored(AMBER, f"{ICON.LOCK}  Locked while a run is training.")
        imgui.begin_disabled(locked)
        for group_key, title in GROUPS:
            settings = [s for s in group_settings(group_key)
                        if s.setting_name not in ("preset", "iters", "auto_scale", "export_cleanup")]
            if not settings:
                continue
            if self.expand_all:
                imgui.set_next_item_open(True)
            if imgui.tree_node_ex(f"{title.title()}##grp_{group_key}",
                                  imgui.TreeNodeFlags_.span_avail_width.value):
                for setting in settings:
                    self._setting_row(view, setting)
                imgui.tree_pop()
        imgui.end_disabled()

    def _setting_row(self, view: View, setting: Setting, *, compact: bool = False) -> None:
        """Caption on the left, control filling the rest; help text as a tooltip."""
        from imgui_bundle import imgui

        setup = self._setup
        if setup is None:
            return
        name = setting.setting_name
        editable = view.can_configure
        avail0 = imgui.get_content_region_avail().x
        min_label = (96.0 if compact else 150.0) * self.scale
        inline = avail0 >= min_label * 2.0
        indent = imgui.get_cursor_pos_x()
        label_w = indent + (min_label if compact else max(min_label, avail0 * 0.45))
        imgui.push_id(name)
        imgui.begin_disabled(not editable)
        full_caption = setting.caption[:1].upper() + setting.caption[1:]
        room = (label_w - indent) if inline else avail0
        caption = _elide_end(full_caption, room - 8.0 * self.scale)
        imgui.align_text_to_frame_padding()
        self._dim(caption, wrap=False)
        help_text = " ".join(t for t in (setting.about, setting.note, setting.help) if t)
        if caption != full_caption:
            help_text = f"{full_caption}\n\n{help_text}" if help_text else full_caption
        if help_text and imgui.is_item_hovered(imgui.HoveredFlags_.allow_when_disabled.value):
            imgui.begin_tooltip()
            imgui.push_text_wrap_pos(imgui.get_font_size() * 26.0)
            imgui.text_unformatted(help_text)
            imgui.pop_text_wrap_pos()
            imgui.end_tooltip()
        if inline:
            imgui.same_line(label_w)
        imgui.set_next_item_width(-1)
        kind = setting.kind
        if kind == BOOL:
            changed, value = imgui.checkbox("##v", bool(setup.get(name)))
            if changed:
                setup.set(name, value)
        elif kind == CHOICE:
            changed, index = imgui.combo("##v", int(setup.index_of(name)), setting.choice_labels())
            if changed:
                setup.set_index(name, index)
        elif kind == INT:
            changed, value = imgui.drag_int(
                "##v", int(setup.get(name)), float(setting.speed),
                int(setting.minimum), int(setting.maximum), "%d",
                imgui.SliderFlags_.always_clamp.value)
            if changed:
                setup.set(name, value)
        elif kind == FLOAT:
            changed, value = imgui.drag_float(
                "##v", float(setup.get(name)), float(setting.speed),
                float(setting.minimum), float(setting.maximum), setting.fmt or "%.3f",
                imgui.SliderFlags_.always_clamp.value)
            if changed:
                setup.set(name, value)
        imgui.end_disabled()
        imgui.pop_id()

    # -- loss --

    def _loss_section(self, view: View) -> None:
        from imgui_bundle import imgui, implot

        history = view.loss_history
        if self._hub and not history:
            return
        summary = f"{history[-1][1]:.5f}" if history else "no samples"
        if not self._section("Loss", ICON.CHART_LINE, default_open=bool(history), summary=summary):
            return
        if not history:
            self._dim("No samples yet. The loss is read back on log ticks only; "
                      "pass --log-every 50 to plot it.")
            return
        xs = np.array([float(s) for s, _ in history], dtype=np.float64)
        ys = np.array([float(v) for _, v in history], dtype=np.float64)
        P, A = implot.Flags_, implot.AxisFlags_
        implot.push_style_color(implot.Col_.frame_bg.value, _rgba(0, 0, 0, 0))
        implot.push_style_color(implot.Col_.plot_bg.value, _rgba(*_hex(0x1A1C21)))
        implot.push_style_color(implot.Col_.plot_border.value, _rgba(*_hex(0x30343D)))
        if implot.begin_plot("##loss", imgui.ImVec2(-1, 150 * self.scale),
                             P.no_legend.value | P.no_menus.value | P.no_box_select.value
                             | P.no_mouse_text.value):
            implot.setup_axes("", "", A.auto_fit.value | A.no_label.value,
                              A.auto_fit.value | A.no_label.value)
            implot.plot_shaded("##lossfill", xs, ys, float(ys.min()),
                               implot.Spec(fill_color=_rgba(*ACCENT[:3], 0.18)))
            implot.plot_line("loss", xs, ys, implot.Spec(line_color=_rgba(*ACCENT), line_weight=2.0))
            implot.end_plot()
        implot.pop_style_color(3)
        rows = [("Latest", f"{ys[-1]:.5f}"),
                ("Window", f"iters {int(xs[0]):,}-{int(xs[-1]):,}  ({len(xs)} samples)")]
        if len(ys) > 1 and ys[0] > 0:
            rows.append(("Trend", f"{100.0 * (ys[-1] - ys[0]) / ys[0]:+.1f}% over the window"))
        self._kv_table("loss_info", rows, label_w=70.0)
        self._dim("Rolling MSE of a re-render of the sampled camera - a convergence shape, "
                  "not a dataset metric.")

    # -- viewport and camera --

    def _viewport_section(self, view: View, info: FrameInfo) -> None:
        from imgui_bundle import imgui

        rig, s = self._rig, self.settings
        has_scene = info.has_data or bool(rig.sets)
        if self._hub and not has_scene:
            return
        cam_label = rig.label().split("  (")[0] if rig.index >= 0 else "Free-fly"
        if not self._section("Viewport", ICON.DISPLAY, default_open=False, summary=cam_label):
            return

        label_w = 104.0 * self.scale

        def row(caption: str) -> None:
            imgui.align_text_to_frame_padding()
            self._dim(caption, wrap=False)
            imgui.same_line(label_w)
            imgui.set_next_item_width(-1)

        imgui.separator_text("Camera")
        if len(rig.sets) > 1:
            row("Camera set")
            changed, idx = imgui.combo("##camset", rig.set_index, rig.set_names())
            if changed:
                rig.select_set(int(idx))
        if rig.cameras:
            row("View")
            names = rig.names()
            if imgui.begin_combo("##camview", names[rig.selection()] if names else "",
                                 imgui.ComboFlags_.height_large.value):
                for i, name in enumerate(names):
                    selected = i == rig.selection()
                    if imgui.selectable(name, selected)[0]:
                        rig.snap_to(i - 1)
                    if selected:
                        imgui.set_item_default_focus()
                imgui.end_combo()
            self._buttons_row([(ICON.BACKWARD_STEP or "<", True, lambda: rig.step(-1)),
                               (ICON.FORWARD_STEP or ">", True, lambda: rig.step(+1)),
                               (_label(ICON.EXPAND, "Frame"), rig.center is not None,
                                self._commands.frame_scene),
                               (_label(ICON.HOUSE, "Reset"), True, self._commands.reset_view)])
        else:
            self._buttons_row([(_label(ICON.EXPAND, "Frame scene"), rig.center is not None,
                                self._commands.frame_scene),
                               (_label(ICON.HOUSE, "Reset"), True, self._commands.reset_view)])
        row("Field of view")
        changed, fovy = imgui.slider_float("##fov", float(rig.fovy), 15.0, 110.0, "%.0f deg")
        if changed:
            rig.fovy = float(fovy)
            rig.exact = None
            rig.leave()

        imgui.separator_text("Navigation")
        row("Smoothing")
        changed, v = imgui.slider_float("##smooth", s.smoothing, 0.0, 1.0, "%.2f")
        if changed:
            s.smoothing = float(v)
        row("Orbit speed")
        changed, v = imgui.slider_float("##orbit", s.orbit_speed, 0.25, 3.0, "%.2fx")
        if changed:
            s.orbit_speed = float(v)
        row("Fly speed")
        changed, v = imgui.drag_float("##flyspeed", float(rig.cam.speed),
                                      max(1e-3, rig.cam.speed * 0.01), 1e-3, 1e5, "%.3f /s",
                                      imgui.SliderFlags_.logarithmic.value)
        if changed:
            rig.cam.speed = float(v)
        changed, v = imgui.checkbox("Invert wheel zoom", s.invert_zoom)
        if changed:
            s.invert_zoom = v

        imgui.separator_text("Rendering")
        row("Resolution")
        changed, v = imgui.slider_float("##rscale", s.render_scale, 0.25, 1.0, "%.2fx")
        if changed:
            s.render_scale = float(v)
        changed, v = imgui.checkbox("Adaptive resolution while moving", s.adaptive)
        if changed:
            s.adaptive = v
        if imgui.is_item_hovered():
            imgui.set_tooltip("Lowers the render resolution while the camera moves to hold the "
                              "target frame rate, then refines to full quality when it stops.")
        row("Target FPS")
        changed, v = imgui.slider_int("##tfps", s.target_fps, 30, 144)
        if changed:
            s.target_fps = int(v)
        row("While training")
        changed, v = imgui.slider_int("##trfps", s.training_fps, 5, 120, "%d FPS")
        if changed:
            s.training_fps = int(v)
        if imgui.is_item_hovered():
            imgui.set_tooltip("Viewport frame-rate cap while navigating during training "
                              "(higher is smoother, but steals GPU time from the optimizer).")
        row("Background")
        changed, idx = imgui.combo("##bg", s.background, [b[0] for b in BACKGROUNDS])
        if changed:
            s.background = int(idx)

        imgui.separator_text("Overlays")
        for label, attr in (("Statistics", "show_stats"), ("Axis gizmo", "show_gizmo"),
                            ("Pivot marker", "show_pivot"), ("Navigation hints", "show_hints")):
            changed, v = imgui.checkbox(label, getattr(s, attr))
            if changed:
                setattr(s, attr, v)

    # -- log --

    def _log_section(self, view: View) -> None:
        from imgui_bundle import imgui

        lines = view.log
        if not self._section("Diagnostics", ICON.TERMINAL, default_open=False,
                             summary=f"{len(lines)} lines"):
            return
        self._buttons_row([(_label(ICON.COPY, "Copy"), bool(lines),
                            lambda: imgui.set_clipboard_text("\n".join(lines))),
                           (_label(ICON.TRASH, "Clear"), bool(lines), self._actions.clear_log)])
        changed, v = imgui.checkbox("Auto-scroll", self._log_autoscroll)
        if changed:
            self._log_autoscroll = v
        imgui.push_font(self.font_mono, self.font_size * 0.95)
        imgui.push_style_color(imgui.Col_.child_bg.value, _u32(*_hex(0x141519)))
        if imgui.begin_child("##log", imgui.ImVec2(0, 220 * self.scale),
                             imgui.ChildFlags_.borders.value,
                             imgui.WindowFlags_.horizontal_scrollbar.value):
            for line in lines:
                lower = line.lower()
                color = (RED if ("error" in lower or "failed" in lower or "traceback" in lower)
                         else AMBER if "warn" in lower else TEXT_DIM)
                self._colored(color, line, wrap=False)
            if self._log_autoscroll and len(lines) != self._last_log_len:
                imgui.set_scroll_here_y(1.0)
            self._last_log_len = len(lines)
        imgui.end_child()
        imgui.pop_style_color()
        imgui.pop_font()

    # ---- confirmations -----------------------------------------------------------------------

    def _confirm_inline(self, view: View, key: str) -> None:
        """Confirmations render as a modal; nothing inline (kept for section parity)."""

    def _confirm_modal(self, view: View) -> None:
        from imgui_bundle import imgui

        confirm = view.confirm
        name = "Confirm##confirm_modal"
        if confirm is None:
            if self._confirm_open and imgui.begin_popup_modal(name)[0]:
                imgui.close_current_popup()
                imgui.end_popup()
            self._confirm_open = False
            return
        if not self._confirm_open:
            imgui.open_popup(name)
            self._confirm_open = True
        vp = imgui.get_main_viewport()
        imgui.set_next_window_pos(vp.get_center(), imgui.Cond_.appearing.value, imgui.ImVec2(0.5, 0.5))
        imgui.set_next_window_size(imgui.ImVec2(440 * self.scale, 0))
        W = imgui.WindowFlags_
        if imgui.begin_popup_modal(name, None, W.no_title_bar.value | W.always_auto_resize.value
                                   | W.no_move.value)[0]:
            imgui.push_font(self.font_bold, self.font_size * 1.15)
            self._colored(AMBER, f"{ICON.TRIANGLE_EXCLAMATION}  {confirm.title}")
            imgui.pop_font()
            imgui.spacing()
            imgui.push_text_wrap_pos(420 * self.scale)
            imgui.text_wrapped(confirm.body)
            imgui.pop_text_wrap_pos()
            imgui.spacing()
            imgui.separator()
            imgui.spacing()
            a = self._actions
            specs: list[tuple[str, bool, Callable[[], None]]] = []
            if confirm.alt_label:
                specs.append((confirm.alt_label, True, a.confirm_alt))
            specs.append(("Cancel", True, a.cancel))
            avail = imgui.get_content_region_avail().x
            spacing = imgui.get_style().item_spacing.x
            each = (avail - spacing * len(specs)) / (len(specs) + 1)
            if self._primary_button(confirm.confirm_label, width=each):
                a.confirm()
            for label, enabled, action in specs:
                imgui.same_line()
                if self._button(label, enabled=enabled, width=each):
                    action()
            if imgui.is_key_pressed(imgui.Key.escape):
                a.cancel()
            imgui.end_popup()

    # ---- auxiliary windows -------------------------------------------------------------------

    def _shortcuts_window(self) -> None:
        from imgui_bundle import imgui

        vp = imgui.get_main_viewport()
        imgui.set_next_window_pos(vp.get_center(), imgui.Cond_.appearing.value, imgui.ImVec2(0.5, 0.5))
        imgui.set_next_window_size(imgui.ImVec2(460 * self.scale, 0), imgui.Cond_.appearing.value)
        opened, keep = imgui.begin(_label(ICON.KEYBOARD, "Controls and shortcuts") + "###shortcuts",
                                   True, imgui.WindowFlags_.no_collapse.value
                                   | imgui.WindowFlags_.always_auto_resize.value)
        if opened:
            groups = (
                ("Mouse", (("Left drag", "Pan"), ("Right drag", "Orbit around the screen centre"),
                           ("Ctrl + right drag", "Look around (rotate in place)"),
                           ("Middle drag", "Pan"), ("Wheel", "Zoom to the pivot"),
                           ("Shift + wheel", "Fly speed"), ("Double-click", "Frame scene"))),
                ("Keyboard", tuple(self._commands.shortcuts)),
            )
            for title, rows in groups:
                imgui.separator_text(title)
                if imgui.begin_table(f"##keys_{title}", 2, imgui.TableFlags_.row_bg.value):
                    imgui.table_setup_column("k", imgui.TableColumnFlags_.width_fixed.value,
                                             150 * self.scale)
                    imgui.table_setup_column("v", imgui.TableColumnFlags_.width_stretch.value)
                    for key, action in rows:
                        imgui.table_next_row()
                        imgui.table_next_column()
                        imgui.push_font(self.font_bold, self.font_size)
                        self._colored(ACCENT_HOVER, key, wrap=False)
                        imgui.pop_font()
                        imgui.table_next_column()
                        imgui.text_unformatted(action)
                    imgui.end_table()
        imgui.end()
        if keep is False:
            self._show_shortcuts = False

    def _about_window(self) -> None:
        from imgui_bundle import imgui

        vp = imgui.get_main_viewport()
        imgui.set_next_window_pos(vp.get_center(), imgui.Cond_.appearing.value, imgui.ImVec2(0.5, 0.5))
        opened, keep = imgui.begin("About###about", True,
                                   imgui.WindowFlags_.always_auto_resize.value
                                   | imgui.WindowFlags_.no_collapse.value)
        if opened:
            imgui.push_font(self.font_bold, self.font_size * 1.4)
            self._colored(ACCENT, f"{ICON.CUBES}  PERF-GS")
            imgui.pop_font()
            imgui.text_unformatted("Fast cross-vendor 3D Gaussian Splatting trainer and viewer.")
            self._dim("Python + Slang on Vulkan / Direct3D 12.", wrap=False)
            self._dim(f"Dear ImGui {imgui.get_version()}", wrap=False)
        imgui.end()
        if keep is False:
            self._show_about = False

    # ---- viewport overlays -------------------------------------------------------------------

    def _viewport_overlays(self, view: View, info: FrameInfo) -> None:
        from imgui_bundle import imgui

        vp = self._viewport
        if vp.w < 40 or vp.h < 40:
            return
        draw = imgui.get_background_draw_list()
        s = self.settings
        sc = self.scale
        pad = 12 * sc

        if not info.has_data:
            self._empty_state(view, draw)
        y = vp.y + pad
        if s.show_stats and info.has_data:
            y += self._stats_chip(draw, info, vp.x + pad, y) + 6 * sc
        if info.has_data:
            self._camera_chip(draw, vp.x + pad, y)
        if s.show_gizmo and info.has_data:
            radius = 38 * sc
            self._axis_gizmo(draw, vp.x + vp.w - radius - pad, vp.y + vp.h - radius - pad, radius)
        if s.show_pivot and info.has_data and info.pivot_flash > 0.0:
            self._pivot_marker(draw, vp.x + vp.w * 0.5, vp.y + vp.h * 0.5, info.pivot_flash,
                               info.nav_mode)
        if s.show_hints and info.has_data:
            self._hint_bar(draw, info)
        if view.training_live:
            self._training_hud(draw, view)
        self._toasts(view)

    def _chip(self, draw, x: float, y: float, lines: Sequence[tuple[str, tuple]], *,
              mono: bool = False) -> tuple[float, float]:
        from imgui_bundle import imgui
        sc = self.scale
        font = self.font_mono if mono else self.font_regular
        size = self.font_size * (0.88 if mono else 0.9)
        imgui.push_font(font, size)
        widths = [imgui.calc_text_size(t).x for t, _ in lines]
        line_h = imgui.get_text_line_height_with_spacing()
        w = max(widths, default=0) + 20 * sc
        h = line_h * len(lines) + 12 * sc
        draw.add_rect_filled(imgui.ImVec2(x, y), imgui.ImVec2(x + w, y + h),
                             _u32(0.07, 0.075, 0.09, 0.72), 6 * sc)
        draw.add_rect(imgui.ImVec2(x, y), imgui.ImVec2(x + w, y + h),
                      _u32(1, 1, 1, 0.07), 6 * sc)
        for i, (text, color) in enumerate(lines):
            draw.add_text(imgui.ImVec2(x + 10 * sc, y + 6 * sc + i * line_h), _u32(*color), text)
        imgui.pop_font()
        return w, h

    def _stats_chip(self, draw, info: FrameInfo, x: float, y: float) -> float:
        fps_color = GREEN if info.fps >= 50 else AMBER if info.fps >= 24 else RED
        rw, rh = info.render_size
        res = f"{rw}x{rh}" if rw else "--"
        if info.resolution_scale < 0.999:
            res += f"  {int(round(info.resolution_scale * 100))}%"
        return self._chip(draw, x, y, [
            (f"{info.fps:5.1f} fps  {info.frame_ms:5.1f} ms", fps_color),
            (f"render {res}", TEXT_DIM),
            (f"splats {format_count(info.splats) if info.splats else '--'}", TEXT_DIM),
        ], mono=True)[1]

    def _camera_chip(self, draw, x: float, y: float) -> None:
        rig = self._rig
        if rig.index >= 0:
            text = f"{ICON.CAMERA}  {rig.set_label} {rig.index + 1}/{len(rig.cameras)}  {rig.current_name()}"
            color = AMBER
        else:
            text = f"{ICON.VIDEO}  Free camera   {rig.fovy:.0f} deg"
            color = TEXT_DIM
        self._chip(draw, x, y, [(text, color)])

    def _axis_gizmo(self, draw, cx: float, cy: float, radius: float) -> None:
        from imgui_bundle import imgui
        sc = self.scale
        cam = self._rig.cam
        draw.add_circle_filled(imgui.ImVec2(cx, cy), radius + 6 * sc, _u32(0.07, 0.075, 0.09, 0.55))
        axes = []
        for i, (name, color) in enumerate((("X", (0.94, 0.34, 0.38)), ("Y", (0.45, 0.82, 0.36)),
                                           ("Z", (0.36, 0.58, 1.0)))):
            v = np.zeros(3)
            v[i] = 1.0
            # Screen: x right, y down (camera +y points down on screen).
            sx, sy, depth = float(v @ cam.right), float(v @ cam.up), float(v @ cam.forward)
            axes.append((depth, name, color, sx, sy, True))
            axes.append((-depth, name, color, -sx, -sy, False))
        axes.sort(key=lambda a: -a[0])     # farthest first
        imgui.push_font(self.font_bold, self.font_size * 0.75)
        for depth, name, color, sx, sy, positive in axes:
            ex, ey = cx + sx * radius * 0.78, cy + sy * radius * 0.78
            fade = 0.55 + 0.45 * (1.0 - (depth + 1.0) * 0.5)
            if positive:
                draw.add_line(imgui.ImVec2(cx, cy), imgui.ImVec2(ex, ey), _u32(*color, fade), 2.2 * sc)
                draw.add_circle_filled(imgui.ImVec2(ex, ey), 7.5 * sc, _u32(*color, fade))
                ts = imgui.calc_text_size(name)
                draw.add_text(imgui.ImVec2(ex - ts.x * 0.5, ey - ts.y * 0.5), _u32(0.08, 0.08, 0.1, 1.0), name)
            else:
                draw.add_circle_filled(imgui.ImVec2(ex, ey), 5.0 * sc, _u32(*color, 0.25 * fade))
                draw.add_circle(imgui.ImVec2(ex, ey), 5.0 * sc, _u32(*color, 0.6 * fade), 0, 1.2 * sc)
        imgui.pop_font()

    def _pivot_marker(self, draw, cx: float, cy: float, alpha: float, mode: str) -> None:
        from imgui_bundle import imgui
        sc = self.scale
        a = max(0.0, min(1.0, alpha))
        r = 9 * sc
        col = _u32(1, 1, 1, 0.85 * a)
        shadow = _u32(0, 0, 0, 0.5 * a)
        for c, wdt in ((shadow, 3.5 * sc), (col, 1.6 * sc)):
            draw.add_circle(imgui.ImVec2(cx, cy), r, c, 32, wdt)
            draw.add_line(imgui.ImVec2(cx - r * 2.0, cy), imgui.ImVec2(cx - r * 1.3, cy), c, wdt)
            draw.add_line(imgui.ImVec2(cx + r * 1.3, cy), imgui.ImVec2(cx + r * 2.0, cy), c, wdt)
            draw.add_line(imgui.ImVec2(cx, cy - r * 2.0), imgui.ImVec2(cx, cy - r * 1.3), c, wdt)
            draw.add_line(imgui.ImVec2(cx, cy + r * 1.3), imgui.ImVec2(cx, cy + r * 2.0), c, wdt)
        draw.add_circle_filled(imgui.ImVec2(cx, cy), 2.2 * sc, _u32(*ACCENT[:3], a))

    def _hint_bar(self, draw, info: FrameInfo) -> None:
        from imgui_bundle import imgui
        vp, sc = self._viewport, self.scale
        active = info.nav_mode
        items = (("pan", "LMB", "Pan"), ("orbit", "RMB", "Orbit"), ("look", "Ctrl+RMB", "Look"),
                 ("zoom", "Wheel", "Zoom"), ("frame", "F", "Frame"))
        imgui.push_font(self.font_regular, self.font_size * 0.85)
        gap = 14 * sc
        parts = []
        total = 0.0
        for key, button, action in items:
            kw = imgui.calc_text_size(button).x + 10 * sc
            aw = imgui.calc_text_size(action).x
            parts.append((key, button, action, kw, aw))
            total += kw + 5 * sc + aw + gap
        total -= gap
        line_h = imgui.get_text_line_height()
        x = vp.x + (vp.w - total) * 0.5
        y = vp.y + vp.h - line_h - 22 * sc
        if total + 24 * sc > vp.w - 120 * sc:     # no room next to the gizmo
            imgui.pop_font()
            return
        draw.add_rect_filled(imgui.ImVec2(x - 12 * sc, y - 6 * sc),
                             imgui.ImVec2(x + total + 12 * sc, y + line_h + 6 * sc),
                             _u32(0.07, 0.075, 0.09, 0.62), (line_h + 12 * sc) * 0.5)
        for key, button, action, kw, aw in parts:
            on = key == active
            key_col = ACCENT if on else (0.3, 0.32, 0.37)
            draw.add_rect_filled(imgui.ImVec2(x, y - 1 * sc), imgui.ImVec2(x + kw, y + line_h + 1 * sc),
                                 _u32(*key_col[:3], 0.9 if on else 0.75), 4 * sc)
            draw.add_text(imgui.ImVec2(x + 5 * sc, y), _u32(1, 1, 1, 0.95), button)
            x += kw + 5 * sc
            draw.add_text(imgui.ImVec2(x, y), _u32(*(TEXT if on else TEXT_DIM)), action)
            x += aw + gap
        imgui.pop_font()

    def _training_hud(self, draw, view: View) -> None:
        from imgui_bundle import imgui
        vp, sc = self._viewport, self.scale
        stats = view.stats
        color = BADGE_COLORS.get(view.status_badge, ACCENT)
        if view.activity.active:
            text = view.activity.caption()
            frac = view.activity.fraction
        elif stats.total > 0:
            text = (f"{str(view.training_state).upper()}   {stats.step:,} / {stats.total:,}   "
                    f"{format_rate(stats.it_per_s)}")
            frac = stats.fraction
        else:
            text = f"{str(view.training_state).upper()}   iteration {stats.step:,}"
            frac = None
        imgui.push_font(self.font_bold, self.font_size * 0.85)
        ts = imgui.calc_text_size(text)
        w = max(ts.x + 32 * sc, 260 * sc)
        h = ts.y + 18 * sc
        x = vp.x + (vp.w - w) * 0.5
        y = vp.y + 12 * sc
        draw.add_rect_filled(imgui.ImVec2(x, y), imgui.ImVec2(x + w, y + h),
                             _u32(0.07, 0.075, 0.09, 0.78), 8 * sc)
        if frac is not None:
            draw.add_rect_filled(imgui.ImVec2(x + 6 * sc, y + h - 5 * sc),
                                 imgui.ImVec2(x + w - 6 * sc, y + h - 3 * sc),
                                 _u32(1, 1, 1, 0.08), 1 * sc)
            draw.add_rect_filled(imgui.ImVec2(x + 6 * sc, y + h - 5 * sc),
                                 imgui.ImVec2(x + 6 * sc + (w - 12 * sc) * max(0.0, min(1.0, frac)),
                                              y + h - 3 * sc),
                                 _u32(*color), 1 * sc)
        draw.add_text(imgui.ImVec2(x + (w - ts.x) * 0.5, y + 6 * sc), _u32(*color), text)
        imgui.pop_font()

    def _empty_state(self, view: View, draw) -> None:
        from imgui_bundle import imgui
        vp, sc = self._viewport, self.scale
        cx, cy = vp.x + vp.w * 0.5, vp.y + vp.h * 0.5
        busy = view.activity.active
        title = view.activity.label if busy else (
            "Drop a dataset here" if self._hub else "Waiting for the first snapshot")
        sub = ("A COLMAP scene or a folder of photos." if self._hub and not busy
               else view.activity.detail if busy else "")
        bw, bh = 420 * sc, 190 * sc
        x0, y0 = cx - bw * 0.5, cy - bh * 0.5
        dash = _u32(1, 1, 1, 0.16)
        draw.add_rect(imgui.ImVec2(x0, y0), imgui.ImVec2(x0 + bw, y0 + bh), dash, 14 * sc, 1.5 * sc)
        imgui.push_font(self.font_regular, self.font_size * 3.0)
        icon = ICON.SPINNER if busy else ICON.CLOUD_ARROW_UP
        if icon:
            isz = imgui.calc_text_size(icon)
            draw.add_text(imgui.ImVec2(cx - isz.x * 0.5, y0 + 28 * sc), _u32(*ACCENT, 0.9), icon)
        imgui.pop_font()
        imgui.push_font(self.font_bold, self.font_size * 1.3)
        tsz = imgui.calc_text_size(title)
        draw.add_text(imgui.ImVec2(cx - tsz.x * 0.5, y0 + 100 * sc), _u32(*TEXT), title)
        imgui.pop_font()
        if sub:
            ssz = imgui.calc_text_size(sub)
            draw.add_text(imgui.ImVec2(cx - ssz.x * 0.5, y0 + 136 * sc), _u32(*TEXT_DIM), sub)

    def _toasts(self, view: View) -> None:
        from imgui_bundle import imgui
        notices = [n for n in view.notices if not n.sticky][-3:]
        if not notices:
            return
        vp, sc = self._viewport, self.scale
        W = imgui.WindowFlags_
        flags = (W.no_decoration.value | W.always_auto_resize.value | W.no_saved_settings.value
                 | W.no_focus_on_appearing.value | W.no_nav.value | W.no_inputs.value
                 | W.no_bring_to_front_on_focus.value)
        y = vp.y + 14 * sc
        if self.scene_tools is not None:
            y += self.scene_tools.top_right_inset()     # below the minimap
        for i, notice in enumerate(reversed(notices)):
            color = NOTICE_COLORS.get(notice.kind, TEXT_DIM)
            imgui.set_next_window_pos(imgui.ImVec2(vp.x + vp.w - 14 * sc, y), 0, imgui.ImVec2(1.0, 0.0))
            imgui.set_next_window_bg_alpha(0.94)
            imgui.push_style_var(imgui.StyleVar_.window_rounding.value, 8 * sc)
            imgui.push_style_var(imgui.StyleVar_.window_border_size.value, 1.0)
            imgui.push_style_color(imgui.Col_.border.value, _u32(color[0], color[1], color[2], 0.45))
            imgui.begin(f"##toast{i}", None, flags)
            self._colored(color, self._notice_icon(notice.kind), wrap=False)
            imgui.same_line()
            imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + 320 * sc)
            imgui.text_wrapped(notice.text)
            imgui.pop_text_wrap_pos()
            y += imgui.get_window_height() + 8 * sc
            imgui.end()
            imgui.pop_style_color()
            imgui.pop_style_var(2)


def background_colors(index: int) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    _, top, bottom, vignette = BACKGROUNDS[max(0, min(len(BACKGROUNDS) - 1, int(index)))]
    return top, bottom, vignette


__all__ = [
    "BACKGROUNDS",
    "CHROME",
    "FrameInfo",
    "StudioUI",
    "UiCommands",
    "ViewportSettings",
    "available",
    "background_colors",
]

