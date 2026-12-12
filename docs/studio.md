# Aertak Reality Studio

Photos to Gaussian splat models and orthophotos: in a window, from the command line, or from
another program or browser on the local network. All three share the same projects and queue.

## Start

Double-click `start-aertak.bat` and choose:

- **Open Studio**: the full program, in a window. (`start-studio.bat` opens it directly.)
- **Run in the background**: no window. Use it from a browser, here or on another computer of the
  network. An icon by the clock shows that it runs: click it for the web page, right-click it to open
  Studio or to stop.

Only one Aertak window opens: starting it again brings the open one to the front.

In Studio, **New project** asks where to save it and for the photo folders.
Choose a preset and press **Start**. Work goes on if you close the window; open it again to see it.

| Preset | Makes |
|---|---|
| Fast ortho, High-res ortho | the orthophoto, quickly or at full detail |
| Fast DSM, High-res DSM | the surface model (heights), quickly or at full detail |
| Fast GS, Medium GS, High-res GS | the 3D model only |
| Balanced | 3D model, orthophoto and surface model |
| Maximum | everything, at the highest quality |
| Align only | camera positions |

A preset is only a batch: it runs its ticked steps one after another. Every step also has its own
**Run** button, so that after, say, Fast GS you can make the orthophoto of that model, then the surface
model, without changing the preset. A step can be pressed while another runs; it waits for it.

The buttons above the view choose what is shown, in Studio and in the browser:

- **3D**: the model.
- **Orthophoto** and **Surface model**: from above, over a background map (OpenStreetMap, another one or
  none, chosen at the top right). Its pictures come from the internet and are kept on this PC.
- **Photos**: one at a time. Arrow keys or the strip below for another, scroll to zoom.

Training again adds a model (GS 2, GS 3...) to the chunk and never replaces one.
Older `.perfgs` projects and survey folders open with **Open...**.

## Reconstruction region

Each alignment has a region: a turned box that training, refining, the orthophoto and the surface model
keep to, so that no time goes on what lies outside, and that the views show. At first it is the smallest
box around all the cameras, with its four sides moved out until it holds 90 % of the aligned points (**File > Preferences** in Studio,
**Preferences** in the browser, or the API sets
how many, for new alignments: the regions there are already stay as they are). It has
no fixed distance in it, so that it suits a high flight and a close-up alike.

To change it, open a result, press the crop button above the view, and drag the handles in the view or on
the map; the **Region** panel has the exact numbers. It is saved at once and used by the next step that
starts. **Automatic** makes it anew, with the percentage set now. **Hide everything outside** only changes what you see.

A smaller region needs no training: make the orthophoto and the surface model again. A larger one needs a
new model, as nothing was trained out there.

## Command line

```
.\aertak new "Golf"
.\aertak add "Golf" "E:\photos\golf"
.\aertak run "Golf" --preset balanced --wait
.\aertak run "Golf" --step perfgs:quality=quality --step ortho --step dsm
.\aertak queue | list | show "Golf" | logs "Golf" -f | stop "Golf" | resume "Golf"
.\aertak export "Golf" D:\out
.\aertak presets | tools
```

Projects made this way, or over the web, go to `D:\Aertak Projects` (changeable in Studio).

## Local network

Off until you turn it on: `.\aertak server password`, then `.\aertak server on` (or **Local network** on
Studio's first page). Other computers then open the address it prints. Traffic is not encrypted:
do not open the port to the internet.

### Users

The **Admin** page, seen by administrators only, makes users. Give each a name, a password, a role
(Viewer, Operator, Manager, Administrator) or single permissions, and all projects or only some.

| Permission | Allows |
|---|---|
| (always) | look at the projects they may see |
| Download files | models, orthophotos |
| Create projects and add photos | new projects, uploads |
| Start and stop processing | runs, the queue, presets, preferences |
| Rename and star | models and alignments |
| Make share links | links that need no login |
| Delete | projects, models and photos, to the Recycle Bin |
| Administrator | everything, users and access keys |

An access key may do everything in every project, but not manage users or keys.

Programs use a key, made on the **Programs** page. Every request is listed at `/api/docs`.

```
curl -H "Authorization: Bearer KEY" -H "Content-Type: application/json" -d '{"name":"Golf"}' http://PC:8870/api/v1/projects
curl -H "Authorization: Bearer KEY" -F files=@DJI_0001.JPG http://PC:8870/api/v1/projects/ID/chunks/chunk-1/photos
curl -H "Authorization: Bearer KEY" -H "Content-Type: application/json" -d '{"project":"ID","preset":"fast-ortho"}' http://PC:8870/api/v1/runs
curl -H "Authorization: Bearer KEY" http://PC:8870/api/v1/runs/RUN
curl -X PATCH -H "Authorization: Bearer KEY" -H "Content-Type: application/json" -d '{"region_points":85}' http://PC:8870/api/v1/preferences
```

### 3D and maps in the browser

A project's page has the same Process and Objects panels as Studio, and the
same views. A shared link shows the model and its maps, not the photos. Objects > a model > **Share** gives links that need no login:

| Link | For |
|---|---|
| `/s/TOKEN` | a page with the 3D model and the maps |
| `/s/TOKEN/scene.rad` | the 3D model, for Spark and other programs that read `.rad` |
| `/s/TOKEN/orthophoto/tiles/{z}/{x}/{y}.png` | QGIS (XYZ Tiles), Leaflet, Cesium, MapLibre |
| `/s/TOKEN/surface/tiles/{z}/{x}/{y}.png` | the surface model, coloured by height |
| `/s/TOKEN/orthophoto/tiles.json` | the area and the zoom levels of the tiles |

Anyone on the network who has a link can look; **Stop sharing** ends it. The `.rad` copy is made the first
time a model is viewed or shared, next to the model, which is not changed.

## Adding a tool

Put one file in `src/aertak/tools/`, or in `~/.aertak/tools/`. Its settings appear in the window, the
web page and the command line.

```python
from aertak.tools import ALIGN, Setting, Tool

def run(job):
    job.progress(0.5, "working")
    ...

TOOL = Tool(name="mytool", title="My tool", step=ALIGN, run=run, licence="MIT",
            settings=(Setting("detail", "Detail", "high", ("low", "high")),))
```

A tool does one of the five steps: align, train, refine, orthophoto, surface model. Each runs in a process of its
own; `job` gives the folders to read and write.

## Licences

`.\aertak tools` shows each tool's. The Ultrafast quality uses an NVIDIA noise file that is for
non-commercial use only; tick **Free noise pattern only** on Studio's first page for paid work.

The browser's 3D view is Spark and three.js (both MIT), in `src/aertak/web/static/vendor`.
