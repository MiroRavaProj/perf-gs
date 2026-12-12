// The 3D scene and the maps of one model. openViewer(box, load) fills `box`; load() gives what
// the server says about the model (see views.py). Returns { close }.

const WORLD = 2 * Math.PI * 6378137;

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function button(text, title, act) {
  const b = make("button", "", text);
  b.type = "button";
  b.title = title;
  b.addEventListener("click", act);
  return b;
}

function niceLength(metres) {
  const power = 10 ** Math.floor(Math.log10(metres));
  const digit = metres / power;
  const n = (digit >= 5 ? 5 : digit >= 2 ? 2 : 1) * power;
  return [n, n >= 1000 ? n / 1000 + " km" : n >= 1 ? n + " m" : Math.round(n * 100) + " cm"];
}

function saved(key, value) {
  try {
    if (value !== undefined) localStorage.setItem(key, value);
    return localStorage.getItem(key);
  } catch { return value; }
}

// `photos`, when given, gives the list of photos: [{ name, small, large }].
export function openViewer(box, load, photos) {
  const bar = make("div", "tabs"), tools = make("div", "tools");
  const foot = make("div", "foot"), hint = make("div", "hint"), notice = make("div", "notice");
  const scale = make("div", "scale"), scaleText = make("span"), scaleLine = make("i");
  scale.append(scaleText, scaleLine);
  const layer = make("div", "layer");
  box.replaceChildren(layer, bar, tools, scale, foot, hint, notice);
  let closed = false, wish = "", info = null, view = null, now = "", mapPlace = null, timer = 0, words = "";

  function say(text, bad) {
    words = text;
    notice.textContent = text;
    notice.className = bad ? "notice bad" : "notice";
    notice.hidden = !text;
  }

  function setScale(metresPerPixel) {
    if (!metresPerPixel) { scale.hidden = true; return; }
    const [metres, text] = niceLength(metresPerPixel * 130);
    scale.hidden = false;
    scaleText.textContent = text;
    scaleLine.style.width = metres / metresPerPixel + "px";
  }

  const parts = { layer, tools, foot, hint, say, setScale };

  function show(id) {
    if (now === id) return;
    if (view) view.close();
    view = null;
    now = id;
    layer.replaceChildren();
    tools.replaceChildren();
    foot.textContent = "";
    setScale(0);
    say("");
    for (const b of bar.children) b.setAttribute("aria-pressed", String(b.dataset.id === id));
    if (id === "3d") show3d();
    else if (id === "photos") view = photoView(parts, photos);
    else view = mapView(parts, info.maps.find(m => m.id === id), mapPlace, place => { mapPlace = place; }, info.basemap);
  }

  function show3d() {
    const s = info.scene;
    if (s.state === "ready") {
      let gone = false;
      view = { close() { gone = true; } };
      say("Loading the 3D view");
      import("./scene3d.js").then(m => {
        if (!gone && !closed) view = m.sceneView(parts, info);
      }).catch(error => { if (!gone) say("This browser cannot show 3D: " + error.message, true); });
    } else if (s.state === "preparing") {
      say(`Preparing the 3D view  ${Math.round((s.fraction || 0) * 100)}%`);
      later();
    } else say(s.error || "This model has no 3D view", true);
  }

  function later() {
    clearTimeout(timer);
    timer = setTimeout(refresh, 1500);
  }

  async function refresh() {
    let fresh;
    try { fresh = await load(); } catch (error) {
      if (!closed) say(error.message, true);
      return;
    }
    if (closed) return;
    const maps = i => JSON.stringify(i.maps.map(m => [m.id, m.version]));
    const first = !info, changed = first || maps(info) !== maps(fresh);
    const before = info && info.maps.find(m => m.id === now);
    info = fresh;
    if (changed) {
      const kinds = [...(info.scene ? [["3d", "3D"]] : []), ...info.maps.map(m => [m.id, m.title]), ...(photos ? [["photos", "Photos"]] : [])];
      bar.replaceChildren(...kinds.map(([id, title]) => {
        const b = button(title, "", () => show(id));
        b.dataset.id = id;
        b.setAttribute("aria-pressed", String(id === now));
        return b;
      }));
    }
    if (first) show(wish || (info.scene ? "3d" : "photos"));
    else if (now === "photos") {
      if (info.scene && info.scene.state === "preparing") later();
    } else if (now !== "3d") {
      const after = info.maps.find(m => m.id === now);
      if (!after) show("3d");
      else if (before && before.version !== after.version) {
        const same = now;
        now = "";
        show(same);
      }
      if (info.scene.state === "preparing") later();
    } else if (!view) {
      now = "";
      show("3d");
    }
  }

  say("Loading");
  refresh();
  return {
    reload: refresh,
    show(id) { if (info) { if ([...bar.children].some(b => b.dataset.id === id)) show(id); } else wish = id; },
    close() {
      closed = true;
      clearTimeout(timer);
      if (view) view.close();
      box.replaceChildren();
    },
  };
}

function toWorld(lon, lat) {
  const r = lat * Math.PI / 180;
  return [(lon + 180) / 360, (1 - Math.asinh(Math.tan(r)) / Math.PI) / 2];
}

function fromWorld(x, y) {
  return [x * 360 - 180, Math.atan(Math.sinh(Math.PI * (1 - 2 * y))) * 180 / Math.PI];
}

function mapView(parts, map, place, keep, ground) {
  const { layer, tools, foot, hint, setScale } = parts;
  const canvas = make("canvas");
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", map.title + ". Drag to move, scroll to zoom.");
  layer.append(canvas);
  const ctx = canvas.getContext("2d");
  const credit = make("div", "credit");
  layer.append(credit);
  let under = null;
  function setGround(id) {
    const b = map.basemaps.find(m => m.id === id);
    under = b ? { name: b.id, url: `${ground}/${b.id}/{z}/{x}/{y}.png`, min: 1, max: b.maxzoom } : null;
    credit.textContent = b ? b.attribution : "";
  }
  const chosen = saved("basemap");
  setGround(chosen === null || chosen === undefined ? "osm" : chosen);
  const over = { name: "", url: map.tiles[0] + "?v=" + map.version, min: map.minzoom, max: map.maxzoom };
  const tiles = new Map(), pointers = new Map();
  const [x0, y1] = toWorld(map.bounds[0], map.bounds[1]), [x1, y0] = toWorld(map.bounds[2], map.bounds[3]);
  let width = 1, height = 1, dpr = 1, wanted = false, closed = false, pinch = 0, waiting = 0;
  let at = place;

  const pixels = () => 256 * 2 ** at.zoom;

  function fit() {
    const span = Math.max((x1 - x0) / Math.max(1, width - 60), (y1 - y0) / Math.max(1, height - 110));
    at = { x: (x0 + x1) / 2, y: (y0 + y1) / 2, zoom: Math.log2(1 / span / 256) };
    ask();
  }

  function ask() {
    if (!wanted && !closed) { wanted = true; requestAnimationFrame(draw); }
  }

  function fetchTile(set, z, x, y) {
    const key = `${set.name}${z}/${x}/${y}`;
    let tile = tiles.get(key);
    if (tile) { tiles.delete(key); tiles.set(key, tile); return tile; }
    if (waiting > 16) return null;
    tile = { image: new Image(), ok: false };
    waiting++;
    const done = ok => { waiting--; tile.ok = ok; ask(); };
    tile.image.onload = () => done(true);
    tile.image.onerror = () => done(false);
    tile.image.src = set.url.replace("{z}", z).replace("{x}", x).replace("{y}", y);
    tiles.set(key, tile);
    while (tiles.size > 700) tiles.delete(tiles.keys().next().value);
    return tile;
  }

  function draw() {
    wanted = false;
    if (closed) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.imageSmoothingQuality = "high";
    if (under) paint(under, 0, 0, 1 - 1e-9, 1 - 1e-9);
    paint(over, x0, y0, x1, y1);
    const lat = fromWorld(at.x, at.y)[1];
    setScale(WORLD * Math.cos(lat * Math.PI / 180) / pixels());
    keep(at);
  }

  function paint(set, west, north, east, south) {
    const p = pixels(), left = at.x - width / 2 / p, top = at.y - height / 2 / p;
    const z = Math.max(set.min, Math.min(set.max, Math.ceil(at.zoom + (set === under ? 0 : Math.log2(dpr)) - 0.4)));
    const n = 2 ** z;
    const from = [Math.floor(Math.max(left, west) * n), Math.floor(Math.max(top, north) * n)];
    const to = [Math.floor(Math.min(left + width / p, east) * n), Math.floor(Math.min(top + height / p, south) * n)];
    const spotOf = (i, start) => Math.round((i / n - start) * p * dpr) / dpr;
    for (let y = from[1]; y <= to[1]; y++) {
      for (let x = from[0]; x <= to[0]; x++) {
        const sx = spotOf(x, left), sy = spotOf(y, top), w = spotOf(x + 1, left) - sx, h = spotOf(y + 1, top) - sy;
        const tile = fetchTile(set, z, x, y);
        if (tile && tile.ok) {
          ctx.drawImage(tile.image, sx, sy, w, h);
          continue;
        }
        for (let up = 1; z - up >= set.min; up++) {
          const parent = tiles.get(`${set.name}${z - up}/${x >> up}/${y >> up}`);
          if (!parent || !parent.ok) continue;
          const part = 256 / 2 ** up;
          ctx.drawImage(parent.image, (x % 2 ** up) * part, (y % 2 ** up) * part, part, part, sx, sy, w, h);
          break;
        }
      }
    }
  }

  function zoomAt(sx, sy, by) {
    const p = pixels(), wx = at.x + (sx - width / 2) / p, wy = at.y + (sy - height / 2) / p;
    const zoom = Math.max(map.minzoom - (under ? 7 : 2), Math.min(map.maxzoom + 3, at.zoom + by));
    const q = 256 * 2 ** zoom;
    at = { x: wx - (sx - width / 2) / q, y: wy - (sy - height / 2) / q, zoom };
    ask();
  }

  const spot = e => [e.offsetX, e.offsetY];
  canvas.addEventListener("wheel", e => { e.preventDefault(); zoomAt(...spot(e), -e.deltaY / (e.ctrlKey ? 60 : 250)); }, { passive: false });
  canvas.addEventListener("dblclick", e => zoomAt(...spot(e), 1));
  canvas.addEventListener("pointerdown", e => { canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, spot(e)); pinch = 0; });
  canvas.addEventListener("pointermove", e => {
    const [sx, sy] = spot(e), p = pixels();
    const [lon, lat] = fromWorld(at.x + (sx - width / 2) / p, at.y + (sy - height / 2) / p);
    foot.textContent = `${lat.toFixed(6)}, ${lon.toFixed(6)}`;
    const last = pointers.get(e.pointerId);
    if (!last) return;
    pointers.set(e.pointerId, [sx, sy]);
    at = { ...at, x: at.x - (sx - last[0]) / p / pointers.size, y: at.y - (sy - last[1]) / p / pointers.size };
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
      if (pinch) zoomAt((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, Math.log2(d / pinch));
      pinch = d;
    }
    ask();
  });
  for (const end of ["pointerup", "pointercancel"]) canvas.addEventListener(end, e => { pointers.delete(e.pointerId); pinch = 0; });
  canvas.addEventListener("keydown", e => {
    const step = 80 / pixels(), moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if (moves[e.key]) { at = { ...at, x: at.x + moves[e.key][0], y: at.y + moves[e.key][1] }; ask(); e.preventDefault(); }
    else if (e.key === "+" || e.key === "=") zoomAt(width / 2, height / 2, 0.5);
    else if (e.key === "-") zoomAt(width / 2, height / 2, -0.5);
  });
  const select = make("select");
  select.title = "The map behind";
  select.setAttribute("aria-label", "Background map");
  for (const [id, title] of [["", "No background map"], ...map.basemaps.map(b => [b.id, b.title])]) {
    const option = make("option", "", title);
    option.value = id;
    option.selected = id === (under ? under.name : "");
    select.append(option);
  }
  select.addEventListener("change", () => { saved("basemap", select.value); setGround(select.value); ask(); });
  tools.append(select, button("+", "Zoom in", () => zoomAt(width / 2, height / 2, 1)),
    button("−", "Zoom out", () => zoomAt(width / 2, height / 2, -1)), button("Fit", "Show all of it", fit));
  hint.textContent = "Drag to move, scroll to zoom";
  const size = new ResizeObserver(() => {
    width = layer.clientWidth || 1;
    height = layer.clientHeight || 1;
    dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    if (at) ask(); else fit();
  });
  size.observe(layer);
  return { close() { closed = true; size.disconnect(); } };
}

function photoView(parts, load) {
  const { layer, tools, hint, say } = parts;
  const stage = make("div", "photo"), strip = make("div", "strip"), picture = make("img");
  stage.tabIndex = 0;
  stage.setAttribute("aria-label", "Photo. Arrow keys for the next one, scroll to zoom.");
  picture.alt = "";
  picture.draggable = false;
  const back = button("\u2039", "Previous photo", () => step(-1)), next = button("\u203a", "Next photo", () => step(1));
  back.className = "by back";
  next.className = "by next";
  const name = make("div", "name");
  stage.append(picture, back, next, name);
  layer.append(stage, strip);
  let list = [], now = 0, closed = false, scale = 1, dx = 0, dy = 0, drag = null, sharp = false;

  function place() {
    const w = stage.clientWidth, h = stage.clientHeight;
    const fit = picture.naturalWidth ? Math.min(w / picture.naturalWidth, h / picture.naturalHeight) : 0;
    const most = (size, room) => Math.max(0, (size * fit * scale - room) / 2);
    const mx = most(picture.naturalWidth, w), my = most(picture.naturalHeight, h);
    dx = Math.max(-mx, Math.min(mx, dx));
    dy = Math.max(-my, Math.min(my, dy));
    picture.style.transform = `translate(${dx}px, ${dy}px) scale(${scale})`;
    if (scale > 1.4 && !sharp && list[now]) {
      sharp = true;
      const of = now, large = new Image();
      large.onload = () => { if (!closed && of === now) { picture.src = large.src; } };
      large.src = list[now].full;
    }
  }

  function show(n) {
    if (!list.length) return;
    strip.children[now].setAttribute("aria-current", "false");
    now = Math.max(0, Math.min(list.length - 1, n));
    const thumb = strip.children[now];
    thumb.setAttribute("aria-current", "true");
    thumb.scrollIntoView({ block: "nearest", inline: "center" });
    scale = 1; dx = dy = 0; sharp = false;
    picture.src = list[now].large;
    picture.alt = list[now].name;
    name.textContent = `${list[now].name}   ${now + 1} of ${list.length}`;
    back.disabled = now === 0;
    next.disabled = now === list.length - 1;
    place();
  }

  function step(by) { show(now + by); }

  function zoom(x, y, by) {
    const old = scale;
    scale = Math.max(1, Math.min(30, scale * by));
    x -= stage.clientWidth / 2;
    y -= stage.clientHeight / 2;
    dx = x - (x - dx) * scale / old;
    dy = y - (y - dy) * scale / old;
    place();
  }

  stage.addEventListener("wheel", e => {
    e.preventDefault();
    const r = stage.getBoundingClientRect();
    zoom(e.clientX - r.left, e.clientY - r.top, 2 ** (-e.deltaY / 300));
  }, { passive: false });
  stage.addEventListener("pointerdown", e => {
    if (e.target.tagName === "BUTTON") return;
    drag = [e.clientX, e.clientY];
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", e => {
    if (!drag) return;
    dx += e.clientX - drag[0];
    dy += e.clientY - drag[1];
    drag = [e.clientX, e.clientY];
    place();
  });
  for (const end of ["pointerup", "pointercancel"]) stage.addEventListener(end, () => { drag = null; });
  stage.addEventListener("dblclick", () => { scale = 1; dx = dy = 0; place(); });
  stage.addEventListener("keydown", e => {
    if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "ArrowRight") step(1);
    else return;
    e.preventDefault();
  });
  strip.addEventListener("wheel", e => { if (!e.deltaX) { e.preventDefault(); strip.scrollLeft += e.deltaY; } }, { passive: false });
  picture.addEventListener("load", place);
  tools.append(button("+", "Zoom in", () => zoom(stage.clientWidth / 2, stage.clientHeight / 2, 1.5)),
    button("\u2212", "Zoom out", () => zoom(stage.clientWidth / 2, stage.clientHeight / 2, 1 / 1.5)));
  hint.textContent = "";
  const size = new ResizeObserver(place);
  size.observe(stage);
  load().then(found => {
    if (closed) return;
    list = found;
    if (!list.length) { say("No photos yet"); return; }
    strip.replaceChildren(...list.map((p, n) => {
      const b = button("", p.name, () => show(n));
      const image = make("img");
      image.loading = "lazy";
      image.alt = p.name;
      image.src = p.small;
      b.append(image);
      return b;
    }));
    show(0);
    stage.focus();
  }).catch(error => { if (!closed) say(error.message, true); });
  return { close() { closed = true; size.disconnect(); } };
}
