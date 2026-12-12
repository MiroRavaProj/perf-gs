"use strict";

const page = document.getElementById("page");
let timer = 0, visit = 0;
let presets = null, tools = null, me = { user: "", permissions: [] };
const can = what => me.permissions.includes(what);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k === "class") node.className = v;
    else if (k in node && k !== "list") node[k] = v;
    else node.setAttribute(k, v);
  }
  node.append(...children.flat(Infinity).filter(c => c !== null && c !== undefined && c !== false));
  return node;
}

function toast(text, bad = false) {
  const t = document.getElementById("toast");
  t.textContent = text;
  t.className = bad ? "on bad" : "on";
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.className = ""; }, 5000);
}

async function api(method, path, body) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const reply = await fetch("/api/v1" + path, options);
  if (reply.status === 401 && path !== "/login") { showLogin(); throw new Error("Log in first"); }
  const data = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(typeof data.detail === "string" ? data.detail : "The server could not do that");
  return data;
}

async function act(what, after) {
  try { await what(); if (after) await after(); } catch (error) { toast(error.message, true); }
}

function clock(s) {
  s = Math.round(s || 0);
  if (s < 60) return s + "s";
  const m = Math.floor(s / 60);
  return m < 60 ? `${m}m ${String(s % 60).padStart(2, "0")}s` : `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, "0")}m`;
}
const spent = s => s.state === "running" && s.started ? Date.now() / 1000 - s.started : (s.seconds || 0);
const size = n => n > 1e9 ? (n / 1e9).toFixed(1) + " GB" : n > 1e6 ? Math.round(n / 1e6) + " MB" : Math.ceil(n / 1e3) + " KB";
const WORDS = { new: "Not processed", queued: "Waiting", running: "Running", done: "Done", failed: "Failed", stopped: "Stopped" };

function bar(fraction) {
  const fill = el("i");
  fill.style.width = Math.max(0, Math.min(100, fraction * 100)) + "%";
  return el("div", { class: "bar" }, fill);
}
const overall = run => run.steps.reduce((a, s) => a + s.fraction, 0) / Math.max(1, run.steps.length);

function every(ms, what) {
  const mine = visit;
  const tick = async () => {
    if (mine !== visit) return;
    try { await what(); } catch (error) { if (mine === visit) toast(error.message, true); }
    if (mine === visit) timer = setTimeout(tick, ms);
  };
  tick();
}

function showLogin() {
  visit++;
  closeViewer();
  document.body.classList.remove("work");
  document.getElementById("top").hidden = true;
  const name = el("input", { name: "name", value: "admin", autocomplete: "username", id: "name" });
  const password = el("input", { type: "password", autocomplete: "current-password", id: "password" });
  page.replaceChildren(el("form", {
    class: "panel login",
    onsubmit: e => { e.preventDefault(); act(() => api("POST", "/login", { name: name.value, password: password.value }), start); },
  }, el("h1", {}, "Aertak Reality Studio"), el("p", { class: "dim" }, "Log in to your projects."),
    el("label", { htmlFor: "name" }, "User"), name, el("label", { htmlFor: "password" }, "Password"), password,
    el("button", {}, "Log in")));
  password.focus();
}

async function start() {
  [me, presets, tools] = await Promise.all([api("GET", "/me"), api("GET", "/presets"), api("GET", "/tools")]);
  for (const link of document.querySelectorAll("nav .admin")) link.hidden = !can("admin");
  document.getElementById("preferences").hidden = !can("run");
  document.getElementById("logout").title = "Logged in as " + me.user;
  document.getElementById("top").hidden = false;
  route();
}

function route() {
  visit++;
  closeViewer();
  document.body.classList.remove("work");
  clearTimeout(timer);
  const [, where, id] = location.hash.split("/");
  if (where === "p") showProject(id);
  else if (where === "queue") showQueue();
  else if (where === "programs" && can("admin")) showPrograms();
  else if (where === "admin" && can("admin")) showAdmin();
  else showProjects();
}

function showProjects() {
  const cards = el("div", { class: "cards" });
  const line = el("p", { class: "dim" });
  const name = el("input", { placeholder: "Name of the new project", "aria-label": "Name of the new project" });
  page.replaceChildren(el("h1", {}, "Projects"), line, el("form", {
    class: "row", hidden: !can("upload"),
    onsubmit: e => {
      e.preventDefault();
      act(async () => { const p = await api("POST", "/projects", { name: name.value }); location.hash = "#/p/" + p.id; });
    },
  }, name, el("button", {}, "New project")), cards);
  every(2500, async () => {
    const found = await api("GET", "/projects");
    line.textContent = found.length ? `${found.length} on this server` : can("upload") ? "None yet. Name one above, then add its photos." : "None that you can see yet.";
    const ids = found.map(p => p.id).join();
    if (cards.dataset.ids !== ids) {
      cards.dataset.ids = ids;
      cards.replaceChildren(...found.map(p => el("a", { class: "card", href: "#/p/" + p.id, id: "card-" + p.id },
        el("div", { class: "picture" }, el("img", { src: `/api/v1/projects/${p.id}/thumb`, alt: "", loading: "lazy", onerror: e => e.target.remove() })),
        el("div", { class: "words" }))));
    }
    for (const p of found) {
      const run = p.run, live = p.state === "running" && run;
      const step = live && run.steps.find(s => s.state === "running");
      document.getElementById("card-" + p.id).querySelector(".words").replaceChildren(
        el("strong", {}, p.name),
        el("div", { class: "dim" }, `${p.photos} photos, ${p.models} model${p.models === 1 ? "" : "s"}`),
        el("div", { class: "row spread" },
          el("span", { class: "state-" + p.state }, step ? `${step.title} ${Math.round(step.fraction * 100)}%` : WORDS[p.state] || p.state),
          p.seconds ? el("span", { class: "dim num" }, clock(p.seconds)) : null),
        live ? bar(overall(run)) : "");
    }
  });
}

function runBox(run) {
  let total = 0;
  const rows = run.steps.map(s => {
    total += spent(s);
    return el("div", {}, el("div", { class: "step" }, el("span", { class: "state-" + s.state }, s.title),
      el("span", { class: "dim num" }, spent(s) ? clock(spent(s)) : "")),
      s.state === "running" ? [bar(s.fraction), el("div", { class: "dim" }, `${Math.round(s.fraction * 100)}%  ${s.detail}`)] : null);
  });
  const live = run.state === "running" || run.state === "queued";
  return el("div", {}, rows,
    el("div", { class: "step" }, el("span", {}, live ? "Total so far" : "Total"), el("strong", { class: "num" }, clock(total))),
    run.waiting ? el("p", { class: "dim" }, run.waiting) : null,
    run.error ? el("p", { class: "state-failed" }, run.error) : null);
}

function runButton(run, again) {
  if (!can("run")) return el("div");
  const live = run.state === "running" || run.state === "queued";
  return el("div", {}, live ? el("button", { class: "stop", onclick: () => act(() => api("POST", `/runs/${run.id}/stop`), again) }, "Stop")
      : run.state !== "done" ? el("button", { class: "quiet", onclick: () => act(() => api("POST", `/runs/${run.id}/resume`), again) }, "Continue from there") : null);
}

function stepForm(runOne) {
  const state = {}, rows = {};
  let last = null;
  const box = el("div");
  const select = el("select", { "aria-label": "Preset" }, presets.presets.map(p => el("option", { value: p.name }, p.title)));
  const about = el("p", { class: "dim" });
  let changed = false;
  const mark = () => { changed = true; about.textContent = "Changed from the preset."; };
  function fill() {
    const chosen = presets.presets.find(p => p.name === select.value);
    changed = false;
    about.textContent = chosen.about;
    box.replaceChildren();
    for (const step of Object.keys(STEP)) {
      const options = tools.filter(t => t.step === step);
      if (!options.length) continue;
      const given = chosen.steps.find(s => options.some(t => t.name === s.tool));
      const tool = options.find(t => given && t.name === given.tool) || options.find(t => t.name === "keystone") || options[0];
      state[step] = { on: !!given, tool: tool.name, settings: given ? { ...given.settings } : {} };
      const detail = el("div", { class: "settings", hidden: true });
      rows[step] = { title: el("span", {}, STEP[step]),
        run: el("button", { class: "small", type: "button", onclick: () => runOne(step, { tool: state[step].tool, settings: state[step].settings }) }, "Run") };
      const inputs = t => detail.replaceChildren(
        options.length > 1 ? el("div", {}, el("label", {}, "Tool"), el("select", {
          onchange: e => { state[step].tool = e.target.value; state[step].settings = {}; mark(); inputs(options.find(x => x.name === e.target.value)); },
        }, options.map(o => el("option", { value: o.name, selected: o.name === t.name }, o.title)))) : "",
        ...t.settings.map(s => {
          const value = state[step].settings[s.key] ?? s.default;
          const set = v => { state[step].settings[s.key] = v; mark(); };
          const input = s.kind === "choice"
            ? el("select", { onchange: e => set(e.target.value) }, s.choices.map((c, i) => el("option", { value: c, selected: String(c) === String(value) }, s.names[i] || String(c))))
            : s.kind === "bool" ? el("input", { type: "checkbox", checked: value, onchange: e => set(e.target.checked) })
              : el("input", { type: s.kind === "text" ? "text" : "number", step: s.kind === "float" ? "any" : "1", value, onchange: e => set(e.target.value) });
          return el("div", {}, el("label", {}, s.title), input, s.about ? el("div", { class: "dim small" }, s.about) : null);
        }));
      inputs(tool);
      box.append(el("div", { class: "step" },
        el("input", { type: "checkbox", checked: state[step].on, "aria-label": tool.title, onchange: e => { state[step].on = e.target.checked; mark(); } }),
        rows[step].title, el("button", { class: "quiet small", type: "button", onclick: () => { detail.hidden = !detail.hidden; } }, "Settings"),
        rows[step].run), detail);
    }
    if (last) update(...last);
  }
  function update(steps, made, target) {
    last = [steps, made, target];
    for (const [step, row] of Object.entries(rows)) {
      const may = steps[step] || { why: "", busy: "" };
      row.title.textContent = STEP[step] + (made[step] ? "  \u2713" : "");
      row.run.disabled = !!(may.why || may.busy);
      row.run.textContent = may.busy === "running" ? "Running" : may.busy ? "Waiting" : "Run";
      row.run.title = may.why ? "First " + may.why.replace(/ first$/, "")
        : step === "align" ? (made.align ? "Align the photos again" : "Align the photos")
          : step === "train" ? "Train a new model" : `${STEP[step]}${target ? " of " + target : ""}, only this step`;
    }
  }
  select.value = presets.default;
  select.addEventListener("change", fill);
  fill();
  return {
    node: el("div", {}, select, about, box),
    update,
    trains: () => state.train.on,
    ask: () => changed
      ? { steps: Object.values(state).filter(s => s.on).map(s => ({ tool: s.tool, settings: s.settings })) }
      : { preset: select.value },
  };
}

async function uploadAll(id, chunk, files, say) {
  const photos = [...files].filter(f => /\.jpe?g$/i.test(f.name));
  if (!photos.length) throw new Error("Those are not JPEG photos");
  let done = 0;
  const groups = [];
  for (let i = 0; i < photos.length; i += 4) groups.push(photos.slice(i, i + 4));
  const worker = async () => {
    while (groups.length) {
      const group = groups.shift();
      const form = new FormData();
      group.forEach(f => form.append("files", f));
      const reply = await fetch(`/api/v1/projects/${id}/chunks/${chunk}/photos`, { method: "POST", body: form });
      if (!reply.ok) throw new Error((await reply.json().catch(() => ({}))).detail || "The upload failed");
      done += group.length;
      say(done, photos.length);
    }
  };
  await Promise.all([worker(), worker(), worker()]);
  return photos.length;
}

let viewer = null;

function closeViewer() {
  if (viewer) viewer.close();
  viewer = null;
}

function dialog(title, ...content) {
  const box = el("dialog", { class: "panel" }, el("div", { class: "row spread" }, el("h2", {}, title),
    el("button", { class: "quiet small", type: "button", onclick: () => box.close() }, "Close")), content);
  box.addEventListener("close", () => box.remove());
  document.body.append(box);
  box.showModal();
  return box;
}

async function preferencesDialog() {
  const { region_points } = await api("GET", "/preferences");
  const field = el("input", { type: "number", min: 50, max: 100, step: 1, required: true, value: region_points, id: "region_points" });
  const box = dialog("Preferences", el("form", {
    onsubmit: e => {
      e.preventDefault();
      act(async () => {
        await api("PATCH", "/preferences", { region_points: Number(field.value) });
        box.close();
        toast("Saved");
      });
    },
  }, el("label", { htmlFor: "region_points" }, "Reconstruction region: aligned points inside (%)"), field,
    el("p", { class: "dim" }, "The region starts around the cameras and grows until it holds this many of the aligned points. " +
      "Higher covers more ground but takes in blurry edges; lower is tighter and faster. " +
      "It is for new alignments: the regions there are now stay as they are."),
    el("button", {}, "Save")));
}

function copyLine(title, text) {
  const field = el("input", { value: text, readOnly: true, "aria-label": title, onfocus: e => e.target.select() });
  return el("div", { class: "copy" }, el("label", {}, title), el("div", { class: "row" }, field,
    el("button", { class: "quiet", type: "button", onclick: () => {
      field.select();
      if (navigator.clipboard) navigator.clipboard.writeText(text); else document.execCommand("copy");
      toast("Copied");
    } }, "Copy")));
}

async function shareDialog(id, model, has) {
  const { token } = await api("POST", "/shares", { project: id, chunk: model.chunk, item: model.id });
  const base = `${location.origin}/s/${token}`;
  const box = dialog("Share " + model.name,
    el("p", { class: "dim" }, "Anyone on this network who has these links can see this model, without logging in."),
    copyLine("Page with the 3D model and maps", base),
    copyLine("3D model for other programs (.rad)", base + "/scene.rad"),
    has.ortho ? copyLine("Orthophoto tiles (QGIS, Leaflet, Cesium)", base + "/orthophoto/tiles/{z}/{x}/{y}.png") : null,
    has.surface ? copyLine("Surface model tiles", base + "/surface/tiles/{z}/{x}/{y}.png") : null,
    el("button", { class: "stop", type: "button", onclick: () => act(async () => {
      await api("DELETE", "/shares/" + token);
      box.close();
      toast("These links no longer work");
    }) }, "Stop sharing"));
}

const total = item => item.steps.reduce((sum, s) => sum + (s.seconds || 0), 0);
const STEP = { align: "Align photos", train: "Train model", refine: "Refine details", ortho: "Orthophoto", dsm: "Surface model" };
const presetTitle = name => (presets.presets.find(p => p.name === name) || { title: "Custom" }).title;

function showProject(id) {
  document.body.classList.add("work");
  const title = el("h1", {}, "..."), chunkBox = el("select", { "aria-label": "Chunk", hidden: true });
  const photoLine = el("span", {}, ""), uploadLine = el("p", { class: "dim", hidden: true }), uploadBar = el("div");
  const picker = el("input", { type: "file", multiple: true, accept: ".jpg,.jpeg,image/jpeg", hidden: true });
  const send = files => can("upload") && act(async () => {
    uploadLine.hidden = false;
    const n = await uploadAll(id, chunkBox.value, files, (a, b) => {
      uploadLine.textContent = `Uploading ${a} of ${b}`;
      uploadBar.replaceChildren(bar(a / b));
    });
    toast(`${n} photos added`);
    await refresh();
  }).finally(() => { uploadLine.hidden = true; uploadBar.replaceChildren(); picker.value = ""; });
  picker.addEventListener("change", () => send(picker.files));

  let now = null, picked = "";
  const target = () => {
    if (!now) return null;
    const found = now.items.find(i => now.id + "/" + i.id === picked && i.kind === "model" && i.state === "done");
    return found || now.items.find(i => i.id === now.base.model) || null;
  };
  function sourceOf(step) {
    if (step === "align") return "";
    if (step !== "train") return target() ? target().id : "";
    if (now.steps.align.busy) return "";
    const found = now.items.find(i => now.id + "/" + i.id === picked && i.kind !== "model" && i.state === "done");
    return found ? found.id : now.base.alignment;
  }
  const form = stepForm((step, given) => act(() => api("POST", "/runs", {
    project: id, chunk: chunkBox.value, steps: [given], source: sourceOf(step), realign: step === "align" }), refresh));
  const basis = el("p", { class: "dim small" });
  const begin = el("button", { class: "go wide", onclick: () => act(() => {
    const ask = form.ask();
    return api("POST", "/runs", { project: id, chunk: chunkBox.value, ...ask, source: ask.steps && !form.trains() && target() ? target().id : "" });
  }, refresh) }, "Start the ticked steps");
  const running = el("div"), control = el("div"), log = el("pre", {}, "Nothing yet.");
  const process = el("div", {}, el("div", { class: "row spread" }, photoLine,
    can("upload") ? el("button", { class: "quiet small", onclick: () => picker.click() }, "+ Add photos") : null, picker),
    uploadLine, uploadBar, chunkBox, el("hr"), can("run") ? [form.node, basis, begin, el("hr")] : null, running, control,
    el("details", {}, el("summary", {}, "Log"), log));
  const tree = el("div", { class: "tree", role: "tree" }), detail = el("div");
  const objects = el("div", { hidden: true }, tree, detail, can("delete") ? el("hr") : null, !can("delete") ? null : el("button", { class: "quiet small", onclick: () => {
    if (confirm("Delete this project? Its folder, with its photos and models, goes to the Recycle Bin of the PC that runs Aertak.")) {
      act(() => api("DELETE", `/projects/${id}?files=true`), () => { location.hash = "#/"; });
    }
  } }, "Delete project"));
  const tabs = [["Process", process], ["Objects", objects]].map(([name, node]) =>
    el("button", { type: "button", "aria-pressed": String(node === process), onclick: e => {
      process.hidden = node !== process;
      objects.hidden = node !== objects;
      for (const t of tabs) t.setAttribute("aria-pressed", String(t === e.currentTarget));
    } }, name));
  const side = el("aside", {
    ondragover: e => { e.preventDefault(); side.classList.add("over"); },
    ondragleave: () => side.classList.remove("over"),
    ondrop: e => { e.preventDefault(); side.classList.remove("over"); send(e.dataTransfer.files); },
  }, el("div", { class: "switch" }, tabs), title, process, objects);
  const stage = el("div", { class: "viewer" });
  const empty = text => stage.replaceChildren(el("div", { class: "notice" }, text));
  page.replaceChildren(el("div", { class: "workspace" }, side, stage));
  empty("Nothing to show yet. Add photos and press Start.");
  let shownLog = "", at = 0, latest = "", viewed = "", known = "", maps = "";

  function view(model) {
    const key = model.chunk + "/" + model.id;
    if (viewed === key) return;
    viewed = key;
    closeViewer();
    const mine = visit;
    import("./viewer.js").then(m => {
      if (mine === visit && viewed === key) viewer = m.openViewer(stage, () => api("GET", `/projects/${id}/items/${key}/view`), () => photosOf(model.chunk));
    }).catch(error => toast(error.message, true));
  }

  async function photosOf(chunk) {
    const place = `/projects/${id}/chunks/${chunk}/photos`;
    const { photos, version } = await api("GET", place);
    return photos.map((p, n) => {
      const at = size => `/api/v1${place}/${n}.jpg?size=${size}&v=${version}`;
      return { name: p.name, small: at(240), large: at(2048), full: at(4096) };
    });
  }

  function viewPhotos(chunk) {
    viewed = "photos of " + chunk;
    closeViewer();
    const mine = visit, key = viewed;
    import("./viewer.js").then(m => {
      if (mine === visit && viewed === key) viewer = m.openViewer(stage, async () => ({ scene: null, maps: [] }), () => photosOf(chunk));
    }).catch(error => toast(error.message, true));
  }

  async function refresh() {
    const p = await api("GET", "/projects/" + id);
    title.textContent = p.name;
    photoLine.textContent = `${p.photos} photos`;
    if (chunkBox.options.length !== p.chunks.length) {
      const old = chunkBox.value;
      chunkBox.replaceChildren(...p.chunks.map(c => el("option", { value: c.id }, c.name)));
      if (old) chunkBox.value = old;
      chunkBox.hidden = p.chunks.length < 2;
    }
    const run = p.runs.find(r => r.state === "running") || p.runs.find(r => r.state === "queued") || p.runs[p.runs.length - 1];
    begin.disabled = !!run && (run.state === "running" || run.state === "queued");
    running.replaceChildren(run ? runBox(run) : el("p", { class: "dim" }, can("run") ? "Add photos, choose a preset and press Start." : "Not processed yet."));
    const held = run ? run.id + run.state : "";
    if (control.dataset.key !== held) {
      control.dataset.key = held;
      control.replaceChildren(run ? runButton(run, refresh) : "");
    }
    if (run) {
      const of = run.id + (run.steps.find(s => s.state === "running") || { item: "" }).item;
      if (of !== latest) { latest = of; at = 0; shownLog = ""; }
      const more = await api("GET", `/runs/${run.id}/log?after=${at}`);
      at = more.next;
      if (more.text || !at) {
        shownLog = (shownLog + more.text).slice(-40000);
        const low = log.scrollTop + log.clientHeight > log.scrollHeight - 30;
        log.textContent = shownLog || "Nothing yet.";
        if (low) log.scrollTop = log.scrollHeight;
      }
    }
    const items = p.chunks.flatMap(c => c.items);
    const done = items.filter(i => i.kind === "model" && i.state === "done");
    const newest = done[done.length - 1];
    const names = done.map(m => m.chunk + "/" + m.id).join() || "photos " + p.photos;
    if (names !== known) {
      known = names;
      if (newest) { picked = newest.chunk + "/" + newest.id; view(newest); }
      else if (p.photos) viewPhotos((p.chunks.find(c => c.count) || p.chunks[0]).id);
      else { viewed = ""; closeViewer(); empty("Nothing to show yet. Add photos and press Start."); }
    }
    now = p.chunks.find(c => c.id === chunkBox.value) || p.chunks[0];
    const t = target(), has = t ? t.made || [] : [];
    form.update(now.steps, { align: !!now.base.alignment, train: !!t, refine: !!(t && t.refined_from), ortho: has.includes("ortho"), dsm: has.includes("dsm") }, t && t.name);
    basis.textContent = t && now.items.filter(i => i.kind === "model").length > 1
      ? `Refine, orthophoto and surface model start from ${t.name}. Click another model in Objects to change it.` : "";
    const seen = items.find(i => i.chunk + "/" + i.id === viewed);
    const raster = seen ? JSON.stringify([viewed, seen.files, seen.ortho_seconds, seen.dsm_seconds]) : "";
    if (raster !== maps) {
      if (viewer && maps.startsWith(`["${viewed}"`)) viewer.reload();
      maps = raster;
    }
    showTree(p, items);
  }

  function pick(item) {
    picked = item.chunk + "/" + item.id;
    if (item.kind === "model" && item.state === "done") view(item);
    act(refresh);
  }

  function showTree(p, items) {
    const key = JSON.stringify([picked, p.chunks.map(c => [c.name, c.count]), items.map(i => [i.id, i.name, i.state, i.star, i.files, i.splats])]);
    if (tree.dataset.key === key) return;
    tree.dataset.key = key;
    const row = (item, words) => el("button", {
      type: "button", class: "leaf", role: "treeitem", "aria-selected": String(picked === item.chunk + "/" + item.id),
      onclick: () => pick(item),
    }, el("span", {}, item.name + (item.star ? " \u2605" : "")), el("span", { class: "dim num" }, words));
    tree.replaceChildren(...p.chunks.flatMap(c => [el("div", { class: "branch" }, c.name),
      el("button", { class: "leaf", type: "button", disabled: !c.count, onclick: () => {
        const of = viewed.split("/")[0] === c.id;
        if (of && viewer) viewer.show("photos"); else viewPhotos(c.id);
      } }, el("span", {}, "Photos"), el("span", { class: "dim num" }, String(c.count))),
      ...c.items.map(i => row(i, i.state !== "done" ? WORDS[i.state] : i.kind === "model" ? (i.splats ? (i.splats / 1e6).toFixed(2) + "M" : "")
        : `${i.registered ?? ""} of ${i.photo_count ?? i.photos ?? ""}`))]));
    const item = items.find(i => picked === i.chunk + "/" + i.id);
    act(() => showDetail(item));
  }

  async function showDetail(item) {
    if (!item) { detail.replaceChildren(); return; }
    const place = `/projects/${id}/items/${item.chunk}/${item.id}`;
    const model = item.kind === "model";
    const files = model && item.state === "done" ? await api("GET", place + "/files") : [];
    if (picked !== item.chunk + "/" + item.id) return;
    const facts = model ? [["Preset", presetTitle(item.preset)], ["Splats", item.splats ? item.splats.toLocaleString() : ""],
      ["Refined from", item.refined_from], ["Alignment", item.alignment]]
      : [["Photos", `${item.registered ?? "?"} of ${item.photo_count ?? "?"}`], ["Made with", item.aligner], ["Coordinates", item.crs], ["Tiles", item.tiles]];
    const times = item.steps.filter(s => s.seconds).map(s => [STEP[s.step] || s.step, clock(s.seconds)]);
    if (times.length) times.push(["Total time", clock(total(item))]);
    detail.replaceChildren(el("hr"), el("h2", {}, item.name),
      el("dl", {}, [...facts, ...times].filter(f => f[1]).map(f => [el("dt", {}, f[0]), el("dd", { class: "num" }, String(f[1]))])),
      el("div", { class: "row" },
        model && item.state === "done" && can("share") ? el("button", { onclick: () => act(() => shareDialog(id, item, {
          ortho: files.some(f => f.name.endsWith(".tif") && !f.name.endsWith("dsm.tif")), surface: files.some(f => f.name.endsWith("dsm.tif")) })) }, "Share") : null,
        model && can("edit") ? el("button", { class: "quiet", onclick: () => act(() => api("PATCH", place, { star: !item.star }), refresh) }, item.star ? "Unstar" : "Star") : null,
        !can("edit") ? null : el("button", { class: "quiet", onclick: () => {
          const name = prompt("New name", item.name);
          if (name && name.trim()) act(() => api("PATCH", place, { name: name.trim() }), refresh);
        } }, "Rename"),
        !can("delete") ? null : el("button", { class: "quiet", onclick: () => {
          if (confirm(`Delete ${item.name}? Its files go to the Recycle Bin of the PC that runs Aertak.`)) act(() => api("DELETE", place), refresh);
        } }, "Delete")),
      files.length && can("download") ? el("div", { class: "files" }, el("h3", {}, "Download"), files.map(f => el("div", { class: "row spread" },
        el("a", { href: `/api/v1/projects/${id}/files/${f.path.split("/").map(encodeURIComponent).join("/")}` }, f.name),
        el("span", { class: "dim num" }, size(f.size))))) : "");
  }
  every(1500, refresh);
}

function showQueue() {
  const box = el("div");
  page.replaceChildren(el("h1", {}, "Queue"), el("p", { class: "dim" }, "Runs of every project, newest first."), box);
  const refresh = async () => {
    const runs = await api("GET", "/runs");
    const live = runs.filter(r => r.state === "running" || r.state === "queued");
    const rest = runs.filter(r => !live.includes(r)).reverse().slice(0, 30);
    box.replaceChildren(...[...live, ...rest].map(r => el("section", { class: "panel" },
      el("div", { class: "row spread" }, el("h2", {}, el("a", { href: "#/p/" + r.project }, r.project_name)), el("span", { class: "state-" + r.state }, WORDS[r.state])),
      r.state === "queued" && can("run") ? el("div", { class: "row" },
        el("button", { class: "quiet small", onclick: () => act(() => api("POST", `/runs/${r.id}/move`, { by: -1 }), refresh) }, "Earlier"),
        el("button", { class: "quiet small", onclick: () => act(() => api("POST", `/runs/${r.id}/move`, { by: 1 }), refresh) }, "Later")) : null,
      runBox(r), runButton(r, refresh))));
    if (!runs.length) box.replaceChildren(el("p", { class: "dim" }, "Nothing has run yet."));
  };
  every(2000, refresh);
}

async function showPrograms() {
  const list = el("div"), made = el("div");
  const name = el("input", { placeholder: "Name of the program", "aria-label": "Name of the program" });
  page.replaceChildren(el("h1", {}, "Programs"),
    el("p", { class: "dim" }, "Another program can do all of this with an access key. ", el("a", { href: "/api/docs" }, "See every request it can make.")),
    el("section", { class: "panel" }, el("h2", {}, "New access key"), el("form", {
      class: "row",
      onsubmit: e => {
        e.preventDefault();
        act(async () => {
          const { key } = await api("POST", "/keys", { name: name.value });
          made.replaceChildren(el("p", {}), el("p", {}, "Copy it now; it is not shown again: ", el("code", {}, key)),
            el("p", { class: "dim" }, "Send it as a header: ", el("code", {}, "Authorization: Bearer " + key)));
        }, refresh);
      },
    }, name, el("button", {}, "Make a key")), made),
    el("section", { class: "panel" }, el("h2", {}, "Keys"), list));
  const refresh = async () => {
    const keys = await api("GET", "/keys");
    list.replaceChildren(...keys.map(k => el("div", { class: "step" }, el("span", {}, k.title),
      el("span", { class: "dim" }, new Date(k.created * 1000).toLocaleDateString()),
      el("button", { class: "quiet small", onclick: () => act(() => api("DELETE", "/keys/" + k.id), refresh) }, "Remove"))));
    if (!keys.length) list.replaceChildren(el("p", { class: "dim" }, "No keys yet."));
  };
  act(refresh);
}

const ROLES = {
  Viewer: ["download"],
  Operator: ["download", "upload", "run", "edit", "share"],
  Manager: ["download", "upload", "run", "edit", "share", "delete"],
  Administrator: ["admin"],
};
const roleOf = given => given.includes("admin") ? "Administrator"
  : Object.keys(ROLES).find(r => ROLES[r].length === given.length && ROLES[r].every(p => given.includes(p))) || "Custom";

function newPassword() {
  const letters = "abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789";
  let out = "";
  while (out.length < 16) {
    const [n] = crypto.getRandomValues(new Uint8Array(1));
    if (n < letters.length * 4) out += letters[n % letters.length];
  }
  return out;
}

function userDialog(user, all, projects, again) {
  const given = new Set(user ? user.permissions : ROLES.Viewer);
  const some = new Set(user && user.projects ? user.projects : []);
  const own = !!user && user.name === me.user;
  const name = el("input", { id: "user-name", autocomplete: "off", required: true, value: user ? user.name : "", disabled: !!user });
  const password = el("input", { id: "user-password", type: "password", autocomplete: "new-password", minLength: 10, required: !user });
  const role = el("select", { id: "user-role", disabled: own }, [...Object.keys(ROLES), "Custom"].map(r => el("option", { value: r }, r)));
  const ticks = all.map(p => {
    const tick = el("input", { type: "checkbox", onchange: () => {
      if (tick.checked) given.add(p.id); else given.delete(p.id);
      fill();
    } });
    tick.dataset.id = p.id;
    return tick;
  });
  const where = el("select", { id: "user-projects", onchange: () => fill() }, el("option", { value: "all" }, "All projects"),
    el("option", { value: "some" }, "Only these"));
  where.value = user && user.projects ? "some" : "all";
  const list = el("div", { class: "ticks" }, projects.length ? projects.map(p => el("label", { class: "tick" },
    el("input", { type: "checkbox", checked: some.has(p.id), onchange: e => { if (e.target.checked) some.add(p.id); else some.delete(p.id); } }), p.name))
    : el("p", { class: "dim" }, "There are no projects yet."));
  function fill() {
    const admin = given.has("admin");
    for (const t of ticks) {
      t.checked = admin || given.has(t.dataset.id);
      t.disabled = own || (admin && t.dataset.id !== "admin");
    }
    role.value = roleOf([...given]);
    where.disabled = admin;
    if (admin) where.value = "all";
    list.hidden = where.value === "all";
  }
  role.addEventListener("change", () => {
    if (role.value !== "Custom") { given.clear(); ROLES[role.value].forEach(p => given.add(p)); }
    fill();
  });
  fill();
  const box = dialog(user ? "Edit " + user.name : "New user", el("form", {
    onsubmit: e => {
      e.preventDefault();
      const ask = { permissions: given.has("admin") ? ["admin"] : [...given], projects: where.value === "all" ? null : [...some] };
      if (password.value) ask.password = password.value;
      act(async () => {
        if (user) await api("PATCH", "/users/" + encodeURIComponent(user.name), ask);
        else await api("POST", "/users", { ...ask, name: name.value });
        box.close();
        toast(user ? "Saved" : "User created");
        if (own && password.value) showLogin(); else await again();
      });
    },
  }, el("div", { class: "field" }, el("label", { htmlFor: "user-name" }, "Name"), name),
    el("div", { class: "field" }, el("label", { htmlFor: "user-password" }, user ? "New password (leave empty to keep the present one)" : "Password (10 characters or more)"),
      el("div", { class: "row" }, password,
        el("button", { class: "quiet", type: "button", onclick: () => { password.type = "text"; password.value = newPassword(); } }, "Suggest"),
        el("button", { class: "quiet", type: "button", onclick: () => { password.type = password.type === "text" ? "password" : "text"; } }, "Show"))),
    el("div", { class: "field" }, el("label", { htmlFor: "user-role" }, "Role"), role),
    el("div", { class: "field" }, el("label", {}, "Permissions (looking at projects is always allowed)"),
      el("div", { class: "ticks" }, all.map((p, i) => el("label", { class: "tick" }, ticks[i], p.title)))),
    el("div", { class: "field" }, el("label", { htmlFor: "user-projects" }, "Projects"), where, list),
    own ? el("p", { class: "dim" }, "You cannot change your own permissions.") : null,
    el("button", {}, user ? "Save" : "Create user")));
  (user ? password : name).focus();
}

function showAdmin() {
  const rows = el("tbody");
  let known = null, projects = [];
  const refresh = async () => {
    [known, projects] = await Promise.all([api("GET", "/users"), api("GET", "/projects")]);
    rows.replaceChildren(...known.users.map(u => el("tr", {},
      el("td", {}, el("strong", {}, u.name), u.name === me.user ? el("span", { class: "dim" }, " (you)") : null),
      el("td", {}, roleOf(u.permissions), el("div", { class: "dim small" }, u.permissions.includes("admin") ? "Everything"
        : known.permissions.filter(p => u.permissions.includes(p.id)).map(p => p.title).join(", ") || "Only looks")),
      el("td", {}, u.projects === null ? "All" : projects.filter(p => u.projects.includes(p.id)).map(p => p.name).join(", ") || "None"),
      el("td", {}, el("div", { class: "row" },
        el("button", { class: "quiet small", onclick: () => userDialog(u, known.permissions, projects, refresh) }, "Edit"),
        u.name === me.user ? null : el("button", { class: "quiet small", onclick: () => {
          if (confirm(`Delete the user ${u.name}? They are logged out at once.`)) act(() => api("DELETE", "/users/" + encodeURIComponent(u.name)), refresh);
        } }, "Delete"))))));
  };
  page.replaceChildren(el("h1", {}, "Admin"), el("p", { class: "dim" }, "Who can log in, and what they may do."),
    el("section", { class: "panel" }, el("div", { class: "row spread" }, el("h2", {}, "Users"),
      el("button", { onclick: () => known && userDialog(null, known.permissions, projects, refresh) }, "New user")),
      el("div", { class: "scroll" }, el("table", {}, el("thead", {}, el("tr", {},
        ["User", "Role", "Projects", ""].map(t => el("th", {}, t)))), rows))));
  act(refresh);
}

document.getElementById("preferences").addEventListener("click", () => act(preferencesDialog));
document.getElementById("logout").addEventListener("click", () => act(() => api("POST", "/logout"), showLogin));
window.addEventListener("hashchange", route);
start().catch(() => {});
