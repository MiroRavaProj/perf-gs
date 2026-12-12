"""The ``aertak`` command."""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

from aertak import APP_NAME
from aertak.client import Client, ServiceError
from aertak.projects import MODEL


def seconds(value: float) -> str:
    value = int(value)
    return f"{value // 3600}h {value % 3600 // 60:02d}m" if value >= 3600 else (
        f"{value // 60}m {value % 60:02d}s" if value >= 60 else f"{value}s")


def build() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aertak", description=f"{APP_NAME}: photos to 3D models and orthophotos.")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")

    def command(name: str, about: str):
        return sub.add_parser(name, help=about, description=about)

    c = command("studio", "Open the window.")
    c = command("new", "Make a project.")
    c.add_argument("name")
    c.add_argument("--in", dest="folder", default="", help="folder to make it in")
    c = command("open", "Add an existing project, or an older survey folder, to the list.")
    c.add_argument("path")
    c = command("add", "Add photo folders to a project.")
    c.add_argument("project")
    c.add_argument("folders", nargs="+")
    c.add_argument("--chunk", default="")
    c.add_argument("--keep", action="store_true", help="leave the photos where they are")
    c = command("run", "Process one or more projects.")
    c.add_argument("projects", nargs="+", metavar="project")
    c.add_argument("--preset", default="", help="see 'aertak presets'")
    c.add_argument("--step", action="append", default=[], metavar="TOOL[:KEY=VALUE,...]",
                   help="instead of a preset: one step, repeated in order, e.g. perfgs:quality=quality")
    c.add_argument("--chunk", default="")
    c.add_argument("--from", dest="source", default="", help="the model or alignment to start from, e.g. gs-1")
    c.add_argument("--realign", action="store_true", help="align again instead of reusing the alignment")
    c.add_argument("--wait", action="store_true", help="show the progress until it ends")
    command("list", "List the projects.")
    c = command("show", "What is in a project.")
    c.add_argument("project")
    command("presets", "List the presets.")
    command("tools", "List the tools and their settings.")
    command("queue", "What runs and what waits.")
    for name, about in (("stop", "Stop a run."), ("resume", "Continue a stopped or failed run.")):
        c = command(name, about)
        c.add_argument("run", help="run id, or the project's name")
    c = command("logs", "Show a run's log.")
    c.add_argument("run", help="run id, or the project's name")
    c.add_argument("--follow", "-f", action="store_true")
    c = command("export", "Copy a model's files to a folder.")
    c.add_argument("project")
    c.add_argument("to")
    c.add_argument("--model", default="", help="which one, e.g. gs-2 (default: the starred or newest)")
    c = command("server", "The background service and its web pages.")
    c.add_argument("do", choices=("status", "start", "stop", "on", "off", "password"),
                   help="on/off: the web pages for the local network")
    c.add_argument("--port", type=int)
    c.add_argument("--user", default="admin")
    return p


def parse_step(text: str) -> dict:
    name, _, rest = text.partition(":")
    values = {}
    for pair in filter(None, rest.split(",")):
        key, eq, value = pair.partition("=")
        if not eq:
            raise ServiceError(f"{pair!r} should be KEY=VALUE")
        values[key.strip()] = value.strip()
    return {"tool": name.strip(), "settings": values}


def find_run(client: Client, text: str) -> dict:
    runs = client.get("/runs")
    for run in reversed(runs):
        if text == run["id"]:
            return run
    mine = [r for r in runs if text.lower() in (r["project_name"].lower(), r["project"])]
    if not mine:
        raise ServiceError(f"no run {text!r}")
    return next((r for r in mine if r["state"] == "running"), mine[-1])


def line(run: dict) -> str:
    step = next((s for s in run["steps"] if s["state"] == "running"), None)
    total = sum(s["seconds"] for s in run["steps"])
    what = run["error"] or run.get("waiting") or ""
    if step:
        what = f"{step['title']} {step['fraction'] * 100:3.0f}%  {step['detail']}  ({seconds(step['seconds'])})"
    return (f"{run['id']}  {run['state']:8} {run['project_name'][:28]:28} "
            f"{run['preset'] or 'custom':14} {seconds(total):>8}  {what}")


def wait(client: Client, ids: list[str]) -> int:
    said: dict[str, str] = {}
    while True:
        runs = [client.get(f"/runs/{i}") for i in ids]
        for run in runs:
            step = next((s for s in run["steps"] if s["state"] == "running"), None)
            key = f"{run['state']}|{step and step['title']}|{step and int(step['fraction'] * 10)}"
            if said.get(run["id"]) != key:
                said[run["id"]] = key
                print(line(run), flush=True)
        if all(r["state"] in ("done", "failed", "stopped") for r in runs):
            return 0 if all(r["state"] == "done" for r in runs) else 1
        time.sleep(1.0)


def act(a: argparse.Namespace) -> int:
    if a.command == "studio":
        from aertak.studio import main as studio
        sys.argv = ["aertak"]
        studio()
        return 0
    client = Client()
    if a.command == "server" and a.do in ("status", "stop"):
        found = client.running()
        if found is None:
            print("The service is not running.")
        elif a.do == "stop":
            if found["busy"]:
                print("Runs are going on; they continue when the service starts again.")
            client.post("/shutdown")
            print("Stopped.")
        else:
            s = client.get("/settings")
            print(f"Running (process {found['pid']}). Web pages: "
                  f"{s['address'] if s['web_on'] else 'off' + (' - ' + s['web_error'] if s['web_error'] else '')}")
        return 0
    client.ensure()
    if a.command == "new":
        p = client.post("/projects", name=a.name, folder=str(Path(a.folder).resolve()) if a.folder else "")
        print(f"{p['id']}  {p['folder']}")
    elif a.command == "open":
        p = client.post("/projects/open", path=str(Path(a.path).resolve()))
        print(f"{p['id']}  {p['name']}")
    elif a.command == "add":
        p = client.get(f"/projects/{_q(a.project)}")
        chunk = _chunk(p, a.chunk)
        client.post(f"/projects/{p['id']}/chunks/{chunk['id']}/folders",
                    folders=[str(Path(f).resolve()) for f in a.folders], keep=a.keep)
        while True:
            p = client.get(f"/projects/{p['id']}")
            chunk = _chunk(p, chunk["id"])
            if not chunk.get("adding"):
                break
            time.sleep(0.3)
        if chunk.get("problem"):
            raise ServiceError(chunk["problem"])
        print(f"{chunk['name']}: {chunk['count']} photos")
    elif a.command == "run":
        steps = [parse_step(s) for s in a.step] or None
        ids = []
        for project in a.projects:
            run = client.post("/runs", project=project, chunk=a.chunk, preset=a.preset, steps=steps,
                              source=a.source, realign=a.realign)
            ids.append(run["id"])
            print(line(run))
        if a.wait:
            return wait(client, ids)
    elif a.command == "list":
        for p in client.get("/projects"):
            print(f"{p['id']}  {p['state']:8} {p['name'][:32]:32} {p['photos']:5} photos  "
                  f"{p['models']} models  {p['folder']}")
    elif a.command == "show":
        p = client.get(f"/projects/{_q(a.project)}")
        print(f"{p['name']}  {p['folder']}")
        for chunk in p["chunks"]:
            print(f"  {chunk['name']}: {chunk['count']} photos")
            for i in chunk["items"]:
                took = seconds(sum(s.get("seconds", 0) for s in i["steps"]))
                star = " *" if i["star"] else ""
                splats = f"  {i['splats']:,} splats" if i.get("splats") else ""
                extra = f"  refined from {i['refined_from']}" if i.get("refined_from") else ""
                print(f"    {i['id']:24} {i['name']}{star}  {i['state']}  {took}{splats}{extra}")
                for f in i.get("files", []):
                    print(f"      {f}")
    elif a.command == "presets":
        for p in client.get("/presets")["presets"]:
            print(f"{p['name']:16} {p['about']}  [{' > '.join(s['tool'] for s in p['steps'])}]")
    elif a.command == "tools":
        for t in client.get("/tools"):
            print(f"{t['name']:10} {t['title']} ({t['step']}){'  MISSING: ' + t['missing'] if t['missing'] else ''}")
            print(f"    licence: {t['licence']}")
            for s in t["settings"]:
                options = "|".join(map(str, s["choices"])) or s["kind"]
                print(f"    {s['key']}={s['default']}  {options}  {s['about']}")
    elif a.command == "queue":
        for run in [r for r in client.get("/runs") if r["state"] in ("running", "queued")]:
            print(line(run))
    elif a.command in ("stop", "resume"):
        run = find_run(client, a.run)
        client.post(f"/runs/{run['id']}/{a.command}")
        print(line(client.get(f"/runs/{run['id']}")))
    elif a.command == "logs":
        run, at, item = find_run(client, a.run), 0, ""
        while True:
            new = client.get(f"/runs/{run['id']}/log?after={at}")
            if new["item"] != item:
                if item:
                    new = client.get(f"/runs/{run['id']}/log?after=0")
                item = new["item"]
            print(new["text"], end="", flush=True)
            at = new["next"]
            if not a.follow or client.get(f"/runs/{run['id']}")["state"] not in ("running", "queued"):
                break
            time.sleep(1.0)
    elif a.command == "export":
        p = client.get(f"/projects/{_q(a.project)}")
        models = [i for c in p["chunks"] for i in c["items"] if i["kind"] == MODEL and i["state"] == "done"]
        models = [m for m in models if not a.model or m["id"].startswith(a.model) or m["name"] == a.model]
        if not models:
            raise ServiceError("no such model")
        model = next((m for m in models if m["star"]), models[-1])
        to = Path(a.to)
        to.mkdir(parents=True, exist_ok=True)
        place = Path(model["products"])
        files = [Path(model["file"])]
        files += [f for f in place.iterdir() if f.suffix in (".tif", ".tfw", ".prj", ".vrt")] if place.is_dir() else []
        for f in files:
            shutil.copy2(f, to / f.name)
            print(to / f.name)
    elif a.command == "server":
        if a.do == "password":
            import getpass
            first = getpass.getpass(f"New password for {a.user}: ")
            if first != getpass.getpass("Again: "):
                raise ServiceError("the two passwords differ")
            client.post("/users", name=a.user, password=first)
            print("Saved.")
        else:
            values = {"port": a.port} if a.port else {}
            if a.do in ("on", "off"):
                values["web"] = a.do == "on"
            s = client.patch("/settings", **values)
            print(s["address"] if s["web_on"] else f"Web pages off. {s['web_error']}")
    return 0


def _q(text: str) -> str:
    from urllib.parse import quote
    return quote(text, safe="")


def _chunk(project: dict, name: str) -> dict:
    for c in project["chunks"]:
        if not name or name.lower() in (c["id"], c["name"].lower()):
            return c
    raise ServiceError(f"no chunk {name!r}")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        return act(build().parse_args())
    except (ServiceError, ConnectionError) as error:
        print(f"aertak: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
