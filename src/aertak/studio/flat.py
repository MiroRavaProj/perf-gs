"""The views beside the 3D one: a model's orthophoto and surface model over a map, and the photos."""
from __future__ import annotations

import io
import math
import threading
import time
from collections import OrderedDict

import numpy as np

from aertak.client import Client, ServiceError
from aertak.projects import MODEL
from trainer.frontend.viewer.ui.studio import ACCENT, ICON, TEXT, TEXT_DIM, _hex, _label, _u32

THREE, PHOTOS = "3d", "photos"
MAPS = {"orthophoto": "ortho", "surface": "dsm"}
TITLES = {THREE: "3D", "orthophoto": "Orthophoto", "surface": "Surface model", PHOTOS: "Photos"}
MADE_BY = {"orthophoto": "Orthophoto", "surface": "Surface model"}
WORLD = 2 * math.pi * 6378137.0
STALE_S, RETRY_S = 1.0, 8.0
BUDGET = 800e6
PER_FRAME = 10
BIGGEST = 8192


def to_world(lon: float, lat: float) -> tuple[float, float]:
    return (lon + 180) / 360, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2


def from_world(x: float, y: float) -> tuple[float, float]:
    return x * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y))))


def nice_length(metres: float) -> tuple[float, str]:
    power = 10.0 ** math.floor(math.log10(metres))
    n = next(d for d in (5, 2, 1) if metres / power >= d or d == 1) * power
    return n, f"{n / 1000:g} km" if n >= 1000 else f"{n:g} m" if n >= 1 else f"{n * 100:.0f} cm"


class Pictures:
    """Pictures of the service (``/...``) or of this PC, loaded on threads, as textures."""

    def __init__(self, workers: int = 6) -> None:
        self._cond = threading.Condition()
        self._stack: list[str] = []
        self._wanted: dict[str, float] = {}
        self._pixels: dict[str, np.ndarray] = {}
        self._failed: dict[str, float] = {}
        self._textures: OrderedDict[str, tuple] = OrderedDict()
        self._used: dict[str, int] = {}
        self._bytes = 0
        self._frame, self._made = -1, 0
        for _ in range(workers):
            threading.Thread(target=self._work, daemon=True, name="aertak-pictures").start()

    def have(self, key: str):
        """(texture, (w, h)) if it is here already."""
        from trainer.frontend.viewer.ui import textures
        found = self._textures.get(key)
        if found is not None:
            self._textures.move_to_end(key)
            self._used[key] = textures.frame()
        return found

    def get(self, device, key: str):
        """(texture, (w, h)), or None while it loads."""
        from trainer.frontend.viewer.ui import textures
        found = self.have(key)
        if found is not None:
            return found
        if textures.frame() != self._frame:
            self._frame, self._made = textures.frame(), 0
        with self._cond:
            pixels = self._pixels.get(key) if self._made < PER_FRAME else None
            if pixels is None:
                if key in self._pixels or time.time() - self._failed.get(key, 0.0) < RETRY_S:
                    return None
                if key not in self._wanted:
                    self._stack.append(key)
                    self._cond.notify()
                self._wanted[key] = time.time()
                return None
            del self._pixels[key]
        import slangpy as spy
        h, w = pixels.shape[:2]
        found = (device.create_texture(format=spy.Format.rgba8_unorm_srgb, width=w, height=h,
                                       usage=spy.TextureUsage.shader_resource, data=pixels, label="picture"), (w, h))
        self._made += 1
        self._textures[key], self._used[key] = found, textures.frame()
        self._bytes += w * h * 4
        for old in list(self._textures):
            if self._bytes <= BUDGET:
                break
            if not textures.used_this_frame(self._used[old]):
                tex, (w, h) = self._textures.pop(old)
                self._used.pop(old)
                self._bytes -= w * h * 4
                textures.release_later(tex)
        return found

    def _work(self) -> None:
        client = Client()
        while True:
            with self._cond:
                while not self._stack:
                    self._cond.wait()
                key = self._stack.pop()
                if time.time() - self._wanted.get(key, 0.0) > STALE_S:
                    self._wanted.pop(key, None)
                    continue
            try:
                pixels = self._load(client, key)
            except Exception:                          # noqa: BLE001 - shown as nothing, tried again
                pixels = None
            with self._cond:
                self._wanted.pop(key, None)
                if pixels is None:
                    self._failed[key] = time.time()
                else:
                    self._failed.pop(key, None)
                    self._pixels[key] = pixels
                    while len(self._pixels) > 200:
                        self._pixels.pop(next(iter(self._pixels)))

    @staticmethod
    def _load(client: Client, key: str) -> np.ndarray:
        from PIL import Image, ImageOps
        data = key if not key.startswith("/") else io.BytesIO(client.get(key))
        with Image.open(data) as image:
            if image.mode != "RGBA":
                image = ImageOps.exif_transpose(image).convert("RGBA")
            if max(image.size) > BIGGEST:
                image.thumbnail((BIGGEST, BIGGEST))
            return np.array(image, dtype=np.uint8, order="C")


class FlatViews:
    """What is shown where the 3D view is, and the bar that chooses it."""

    def __init__(self, panels) -> None:
        self.panels, self.link = panels, panels.link
        self.mode = THREE
        self._pictures: Pictures | None = None
        self._maps: dict[tuple, dict] = {}
        self._asking: set[tuple] = set()
        self._at: dict[tuple, tuple[float, float, float]] = {}
        self._photos: dict[tuple, dict] = {}
        self.photo = 0
        self._strip_at = -1
        self._place = [0.0, 0.0, 1.0]
        self._place_of = -1

    # what there is

    def _chunk(self) -> dict | None:
        project = self.link.project
        chunks = project["chunks"] if project else []
        return next((c for c in chunks if c["id"] == self.panels.chunk), chunks[0] if chunks else None)

    def _model(self, chunk: dict | None) -> dict | None:
        """The model whose maps are shown: the one in the 3D view, else the best."""
        link = self.link
        found = link.find(link.shown[1], link.shown[2]) if link.shown[0] == link.project_id else None
        if found is not None and found["kind"] == MODEL and found["state"] == "done":
            return found
        return link.find(chunk["id"], chunk["base"]["model"]) if chunk else None

    def _missing(self, mode: str, chunk: dict | None, model: dict | None) -> str:
        if mode == PHOTOS:
            return "" if chunk and chunk["count"] else "Add photos first"
        if mode in MAPS:
            return "" if model and MAPS[mode] in model.get("made", ()) else f"Run {MADE_BY[mode]} first"
        return ""

    @property
    def covers(self) -> bool:
        """Whether the 3D view is hidden now."""
        return self.link.active and self.mode != THREE

    # the bar

    def bar(self, st, left: float, top: float, width: float) -> float:
        from imgui_bundle import imgui
        if not self.link.active:
            return 0.0
        sc = st.scale
        height = imgui.get_frame_height() + 12 * sc
        chunk = self._chunk()
        model = self._model(chunk)
        if self._missing(self.mode, chunk, model) and self.link.project is not None:
            self.mode = THREE
        W, V = imgui.WindowFlags_, imgui.StyleVar_
        imgui.set_next_window_pos(imgui.ImVec2(left, top))
        imgui.set_next_window_size(imgui.ImVec2(width, height))
        imgui.push_style_var(V.window_padding.value, imgui.ImVec2(8 * sc, 6 * sc))
        imgui.push_style_var(V.window_border_size.value, 0.0)
        imgui.push_style_var(V.window_min_size.value, imgui.ImVec2(1, 1))
        imgui.push_style_color(imgui.Col_.window_bg.value, _u32(*_hex(0x202329)))
        imgui.begin("##views", None, W.no_decoration.value | W.no_move.value | W.no_saved_settings.value
                    | W.no_bring_to_front_on_focus.value)
        icons = {THREE: ICON.CUBE, "orthophoto": ICON.MAP, "surface": ICON.MOUNTAIN, PHOTOS: ICON.IMAGES}
        for k, (mode, title) in enumerate(TITLES.items()):
            if k:
                imgui.same_line(0, 6 * sc)
            why = self._missing(mode, chunk, model)
            on = mode == self.mode
            imgui.begin_disabled(bool(why))
            imgui.push_style_color(imgui.Col_.button.value, _u32(*ACCENT[:3], 0.9) if on else _u32(*_hex(0x2A2E36)))
            if imgui.button(f"{_label(icons[mode], title)}###view_{mode}"):
                self.mode = mode
            imgui.pop_style_color()
            imgui.end_disabled()
            self.panels._tip(why)
        imgui.end()
        imgui.pop_style_color()
        imgui.pop_style_var(3)
        return height

    def draw(self, st, vp) -> None:
        from imgui_bundle import imgui
        if vp.w < 80 or vp.h < 80:
            return
        if self._pictures is None:
            self._pictures = Pictures()
        W, V = imgui.WindowFlags_, imgui.StyleVar_
        imgui.set_next_window_pos(imgui.ImVec2(vp.x, vp.y))
        imgui.set_next_window_size(imgui.ImVec2(vp.w, vp.h))
        imgui.push_style_var(V.window_padding.value, imgui.ImVec2(0, 0))
        imgui.push_style_var(V.window_border_size.value, 0.0)
        imgui.push_style_color(imgui.Col_.window_bg.value, _u32(*_hex(0x1A1B1E)))
        imgui.begin("##flat", None, W.no_decoration.value | W.no_move.value | W.no_saved_settings.value
                    | W.no_bring_to_front_on_focus.value | W.no_scroll_with_mouse.value)
        imgui.pop_style_color()
        imgui.pop_style_var(2)
        chunk = self._chunk()
        if chunk is not None:
            if self.mode == PHOTOS:
                self._photo_view(st, vp, chunk)
            elif (model := self._model(chunk)) is not None:
                self._map_view(st, vp, model)
        imgui.end()

    def _note(self, st, vp, text: str) -> None:
        from imgui_bundle import imgui
        size = imgui.calc_text_size(text)
        imgui.get_window_draw_list().add_text(
            imgui.ImVec2(vp.x + (vp.w - size.x) / 2, vp.y + (vp.h - size.y) / 2), _u32(*TEXT_DIM), text)

    def _chip(self, st, x: float, y: float, text: str, right: bool = False) -> None:
        """A line of text on a dark patch, ``y`` at its bottom."""
        from imgui_bundle import imgui
        size, pad = imgui.calc_text_size(text), 6 * st.scale
        if right:
            x -= size.x + 2 * pad
        draw = imgui.get_window_draw_list()
        draw.add_rect_filled(imgui.ImVec2(x, y - size.y - pad), imgui.ImVec2(x + size.x + 2 * pad, y),
                             _u32(0.1, 0.11, 0.12, 0.8), 4 * st.scale)
        draw.add_text(imgui.ImVec2(x + pad, y - size.y - pad / 2), _u32(*TEXT), text)

    # the maps

    def _about(self, model: dict) -> dict:
        """What the service says about the map; it may have to prepare it first."""
        link = self.link
        path = f"/projects/{link.project_id}/items/{model['chunk']}/{model['id']}/view/{self.mode}"
        key = (path, str(model.get(f"{MAPS[self.mode]}_seconds")), str(model.get("files")))
        found = self._maps.get(key)
        if found is None and key not in self._asking:
            self._asking.add(key)

            def ask() -> None:
                try:
                    about = Client().call("GET", f"{path}/tiles.json", timeout=900.0)
                    self._maps[key] = {**about, "path": path}
                except (ServiceError, ConnectionError) as error:
                    self._maps[key] = {"error": str(error)}
                self._asking.discard(key)
            threading.Thread(target=ask, daemon=True, name="aertak-map").start()
        return found or {}

    def _map_view(self, st, vp, model: dict) -> None:
        from imgui_bundle import imgui
        about = self._about(model)
        if not about or "error" in about:
            self._note(st, vp, about.get("error") or "Preparing the map")
            return
        link, sc, io_ = self.link, st.scale, imgui.get_io()
        x0, y1 = to_world(*about["bounds"][:2])
        x1, y0 = to_world(*about["bounds"][2:])
        ground = next((b for b in about["basemaps"] if b["id"] == link.settings.get("basemap")), None)

        def fit() -> tuple[float, float, float]:
            span = max((x1 - x0) / max(1, vp.w - 80 * sc), (y1 - y0) / max(1, vp.h - 110 * sc))
            return (x0 + x1) / 2, (y0 + y1) / 2, math.log2(1 / span / 256)

        key = (link.project_id, model["chunk"], model["id"])
        x, y, zoom = self._at.get(key) or fit()
        imgui.set_cursor_screen_pos(imgui.ImVec2(vp.x, vp.y))
        imgui.set_next_item_allow_overlap()
        imgui.invisible_button("##map", imgui.ImVec2(vp.w, vp.h),
                               imgui.ButtonFlags_.mouse_button_left.value | imgui.ButtonFlags_.mouse_button_right.value
                               | imgui.ButtonFlags_.mouse_button_middle.value)
        p = 256 * 2 ** zoom
        if imgui.is_item_active():
            x, y = x - io_.mouse_delta.x / p, y - io_.mouse_delta.y / p
        hovered, mouse = imgui.is_item_hovered(), imgui.get_mouse_pos()

        def zoom_at(mx: float, my: float, by: float) -> None:
            nonlocal x, y, zoom
            dx, dy = mx - vp.x - vp.w / 2, my - vp.y - vp.h / 2
            lowest = min(about["minzoom"] - 2, fit()[2] - (6 if ground else 1))
            new = max(lowest, min(about["maxzoom"] + 3, zoom + by))
            p, q = 256 * 2 ** zoom, 256 * 2 ** new
            x, y, zoom = x + dx / p - dx / q, y + dy / p - dy / q, new

        if hovered and io_.mouse_wheel:
            zoom_at(mouse.x, mouse.y, io_.mouse_wheel * 0.4)
        if hovered and imgui.is_mouse_double_clicked(0):
            zoom_at(mouse.x, mouse.y, 1.0)
        draw = imgui.get_window_draw_list()
        draw.push_clip_rect(imgui.ImVec2(vp.x, vp.y), imgui.ImVec2(vp.x + vp.w, vp.y + vp.h), True)
        if ground:
            self._tiles(st, draw, vp, (x, y, zoom), (0.0, 0.0, 1.0, 1.0), 2, ground["maxzoom"],
                        f"/basemap/{ground['id']}/{{}}/{{}}/{{}}.png")
        self._tiles(st, draw, vp, (x, y, zoom), (x0, y0, x1, y1), about["minzoom"], about["maxzoom"],
                    f"{about['path']}/tiles/{{}}/{{}}/{{}}.png?v={about['version']}")
        draw.pop_clip_rect()

        p = 256 * 2 ** zoom
        lat = from_world(x, y)[1]
        per_pixel = WORLD * math.cos(math.radians(lat)) / p
        metres, text = nice_length(per_pixel * 130 * sc)
        left, low = vp.x + 14 * sc, vp.y + vp.h - 12 * sc
        self._chip(st, left, low - 8 * sc, text)
        draw.add_rect_filled(imgui.ImVec2(left, low - 4 * sc), imgui.ImVec2(left + metres / per_pixel, low),
                             0xFFFFFFFF)
        draw.add_rect(imgui.ImVec2(left, low - 4 * sc), imgui.ImVec2(left + metres / per_pixel, low), 0xFF000000)
        right, words = vp.x + vp.w - 10 * sc, []
        if hovered:
            lon, lat = from_world(x + (mouse.x - vp.x - vp.w / 2) / p, y + (mouse.y - vp.y - vp.h / 2) / p)
            words.append(f"{lat:.6f}, {lon:.6f}")
        if ground:
            words.append(ground["attribution"])
        if words:
            self._chip(st, right, vp.y + vp.h - 10 * sc, "    ".join(words), True)

        size = imgui.get_frame_height()
        gap = 4 * sc
        combo = min(190 * sc, vp.w / 2)
        imgui.set_cursor_screen_pos(imgui.ImVec2(right - combo - 2 * (size + gap) - 52 * sc - gap, vp.y + 10 * sc))
        picked = self.panels._combo("##ground", ground["id"] if ground else "",
                                    [("", "No background map"), *((b["id"], b["title"]) for b in about["basemaps"])],
                                    combo)
        if picked is not None:
            link.settings = {**link.settings, "basemap": picked}
            link.set(basemap=picked)
        self.panels._tip("The map behind. Its pictures come from the internet.")
        for words, by in (("+", 1.0), ("-", -1.0)):
            imgui.same_line(0, gap)
            if imgui.button(f"{words}##zoom", imgui.ImVec2(size, size)):
                zoom_at(vp.x + vp.w / 2, vp.y + vp.h / 2, by)
        imgui.same_line(0, gap)
        if imgui.button("Fit", imgui.ImVec2(52 * sc, size)):
            x, y, zoom = fit()
        self._at[key] = (x, y, zoom)

    def _tiles(self, st, draw, vp, at, box, least: int, most: int, url: str) -> None:
        from imgui_bundle import imgui
        from slangpy.ui import imgui_bundle as bridge
        x, y, zoom = at
        p = 256 * 2 ** zoom
        left, top = x - vp.w / 2 / p, y - vp.h / 2 / p
        z = max(least, min(most, math.ceil(zoom - 0.4)))
        n = 2 ** z
        tx0, ty0 = math.floor(max(left, box[0], 0) * n), math.floor(max(top, box[1], 0) * n)
        tx1 = min(n - 1, math.floor(min(left + vp.w / p, box[2]) * n))
        ty1 = min(n - 1, math.floor(min(top + vp.h / p, box[3]) * n))
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 600:
            return
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                a = imgui.ImVec2(round(vp.x + (tx / n - left) * p), round(vp.y + (ty / n - top) * p))
                b = imgui.ImVec2(round(vp.x + ((tx + 1) / n - left) * p), round(vp.y + ((ty + 1) / n - top) * p))
                found = self._pictures.get(st._device, url.format(z, tx, ty))
                uv0, uv1 = imgui.ImVec2(0, 0), imgui.ImVec2(1, 1)
                for up in range(1, min(6, z - least) + 1):
                    if found is not None:
                        break
                    found = self._pictures.have(url.format(z - up, tx >> up, ty >> up))
                    k = 2 ** up
                    uv0 = imgui.ImVec2((tx % k) / k, (ty % k) / k)
                    uv1 = imgui.ImVec2((tx % k + 1) / k, (ty % k + 1) / k)
                if found is not None:
                    draw.add_image(bridge.texture_ref(found[0]), a, b, uv0, uv1)

    # the photos

    def _photo_list(self, chunk: dict) -> dict | None:
        key = (self.link.project_id, chunk["id"], chunk["count"])
        if key not in self._photos and key not in self._asking:
            self._asking.add(key)
            path = f"/projects/{key[0]}/chunks/{key[1]}/photos"

            def ask() -> None:
                try:
                    self._photos[key] = {**Client().get(path), "path": path}
                except (ServiceError, ConnectionError) as error:
                    self.link.say(str(error), bad=True)
                    self._photos[key] = {"photos": [], "version": "", "path": path}
                self._asking.discard(key)
            threading.Thread(target=ask, daemon=True, name="aertak-photos").start()
        return self._photos.get(key)

    def _photo_view(self, st, vp, chunk: dict) -> None:
        from imgui_bundle import imgui
        from slangpy.ui import imgui_bundle as bridge
        found = self._photo_list(chunk)
        photos = found["photos"] if found else []
        if not photos:
            self._note(st, vp, "Reading the photos" if found is None else "No photos found")
            return
        sc, io_ = st.scale, imgui.get_io()
        if not imgui.is_any_item_active() and not io_.want_text_input:
            self.photo += (imgui.is_key_pressed(imgui.Key.right_arrow) - imgui.is_key_pressed(imgui.Key.left_arrow))
        self.photo = max(0, min(len(photos) - 1, self.photo))

        strip = 92 * sc if vp.h > 300 * sc else 0.0
        w, h = vp.w, vp.h - strip
        imgui.set_cursor_screen_pos(imgui.ImVec2(vp.x, vp.y))
        imgui.set_next_item_allow_overlap()
        imgui.invisible_button("##photo", imgui.ImVec2(w, h))
        if self._place_of != self.photo:
            self._place, self._place_of = [0.0, 0.0, 1.0], self.photo

        def small(n: int) -> str:
            return f"{found['path']}/{n}.jpg?size=240&v={found['version']}"

        picture = self._pictures.get(st._device, photos[self.photo]["path"]) or self._pictures.get(
            st._device, small(self.photo))
        draw = imgui.get_window_draw_list()
        if picture is not None:
            pw, ph = picture[1]
            fit = min(w / pw, h / ph)
            px, py, scale = self._place
            mouse = imgui.get_mouse_pos()
            if imgui.is_item_hovered() and io_.mouse_wheel:
                new = max(1.0, min(40.0, scale * 2 ** (io_.mouse_wheel * 0.35)))
                mx, my = mouse.x - vp.x - w / 2, mouse.y - vp.y - h / 2
                px, py = mx - (mx - px) * new / scale, my - (my - py) * new / scale
                scale = new
            if imgui.is_item_hovered() and imgui.is_mouse_double_clicked(0):
                px, py, scale = 0.0, 0.0, 1.0
            elif imgui.is_item_active():
                px, py = px + io_.mouse_delta.x, py + io_.mouse_delta.y
            rw, rh = pw * fit * scale, ph * fit * scale
            px = max(-max(0.0, (rw - w) / 2), min(max(0.0, (rw - w) / 2), px))
            py = max(-max(0.0, (rh - h) / 2), min(max(0.0, (rh - h) / 2), py))
            self._place = [px, py, scale]
            cx, cy = vp.x + w / 2 + px, vp.y + h / 2 + py
            draw.push_clip_rect(imgui.ImVec2(vp.x, vp.y), imgui.ImVec2(vp.x + w, vp.y + h), True)
            draw.add_image(bridge.texture_ref(picture[0]), imgui.ImVec2(cx - rw / 2, cy - rh / 2),
                           imgui.ImVec2(cx + rw / 2, cy + rh / 2))
            draw.pop_clip_rect()
        self._chip(st, vp.x + 12 * sc, vp.y + 36 * sc,
                   f"{photos[self.photo]['name']}    {self.photo + 1:,} of {len(photos):,}")
        big = imgui.ImVec2(34 * sc, 56 * sc)
        for icon, by, x in ((ICON.CHEVRON_LEFT or "<", -1, vp.x + 8 * sc),
                            (ICON.CHEVRON_RIGHT or ">", 1, vp.x + w - big.x - 8 * sc)):
            imgui.set_cursor_screen_pos(imgui.ImVec2(x, vp.y + (h - big.y) / 2))
            imgui.begin_disabled(not 0 <= self.photo + by < len(photos))
            if imgui.button(f"{icon}##by{by}", big):
                self.photo += by
            imgui.end_disabled()
        if strip:
            self._strip(st, vp, strip, photos, small)

    def _strip(self, st, vp, strip: float, photos: list[dict], small) -> None:
        from imgui_bundle import imgui
        from slangpy.ui import imgui_bundle as bridge
        sc = st.scale
        imgui.set_cursor_screen_pos(imgui.ImVec2(vp.x, vp.y + vp.h - strip))
        imgui.push_style_color(imgui.Col_.child_bg.value, _u32(*_hex(0x202329)))
        imgui.begin_child("##strip", imgui.ImVec2(vp.w, strip), 0,
                          imgui.WindowFlags_.horizontal_scrollbar.value)
        tile, pad = strip - 22 * sc, 5 * sc
        wide = tile * 4 / 3
        step = wide + pad
        if imgui.is_window_hovered() and imgui.get_io().mouse_wheel:
            imgui.set_scroll_x(imgui.get_scroll_x() - imgui.get_io().mouse_wheel * step * 2)
        if self._strip_at != self.photo:
            self._strip_at = self.photo
            imgui.set_scroll_x(max(0.0, self.photo * step - (vp.w - wide) / 2))
        origin = imgui.get_cursor_screen_pos()
        scroll = imgui.get_scroll_x()
        draw = imgui.get_window_draw_list()
        for n in range(max(0, int(scroll / step) - 1), min(len(photos), int((scroll + vp.w) / step) + 2)):
            a = imgui.ImVec2(origin.x + pad + n * step, origin.y + pad)
            imgui.set_cursor_screen_pos(a)
            if imgui.invisible_button(f"##p{n}", imgui.ImVec2(wide, tile)):
                self.photo = self._strip_at = n
            self.panels._tip(photos[n]["name"])
            b = imgui.ImVec2(a.x + wide, a.y + tile)
            found = self._pictures.get(st._device, small(n))
            if found is not None:
                pw, ph = found[1]
                cut = max(0.0, (1 - pw / ph / (wide / tile)) / 2)
                side = max(0.0, (1 - ph / pw * (wide / tile)) / 2)
                draw.add_image(bridge.texture_ref(found[0]), a, b, imgui.ImVec2(side, cut),
                               imgui.ImVec2(1 - side, 1 - cut))
            else:
                draw.add_rect_filled(a, b, _u32(*_hex(0x2A2E36)))
            if n == self.photo:
                draw.add_rect(a, b, _u32(*ACCENT), 0.0, 3 * sc)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy(imgui.ImVec2(len(photos) * step + pad, tile))
        imgui.end_child()
        imgui.pop_style_color()
