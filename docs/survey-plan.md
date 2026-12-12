# Survey mode: drone photos to a georeferenced project

Survey mode takes a folder of geotagged photos and gives back a trained, georeferenced
`.perfgs` project with an orthophoto and a DSM. All photos are aligned together in one pass,
so the geometry has no seams. Training is split into spatial tiles only when there are more
than 250 photos, so a large site gets as much detail per photo as a small one.

```
photos ─► read GPS/XMP ─► site frame (UTM) ─► working copies ─► SIFT (GPU)
                                                                   │
          pairs from GPS look points (+ video neighbours) ─► matching (GPU)
                                                                   │
                       Keystone: poses from GPS + gimbal ─► bundle adjustment (GPU)
                       (COLMAP global mapper + refine when it cannot run)
                                                                   │
              one model per site ─► robust GPS fit (RANSAC) ─► undistort + merge
                                                                   │
              ≤ 250 photos: one training   > 250: tiles of ≤ 250, trained in turn
                                                                   │
                        project (.perfgs + model + origin) ─► orthophoto + DSM per site
```

## Steps

1. **Read** every JPEG below the folder (`--survey-exclude NAME` leaves subfolders out):
   GPS, time, DJI XMP relative altitude and gimbal pitch/yaw. Video frames
   (`clip_frame_N.jpg`) are thinned to every `--survey-video-stride`-th frame.
2. **Site frame**: UTM zone of the first photo, origin rounded to 100 m, so coordinates stay
   small (no float precision loss) and the project's origin georeferences them.
3. **Working copies** at 2000 px, decoded in a separate process pool (the viewer never slows it).
4. **Pairs**: each photo's look point (where the optical axis meets the ground) is matched with
   its 30 nearest look points within about one footprint, plus the next frames of its video.
   This follows what the photos show, not the order they were taken in.
5. **Features and matches**: SIFT, 6,000 features per photo and never more than 9,000
   (COLMAP's limit counts whole detail levels, so busy photos overshoot it).
6. **Keystone** (default): starts from the photos' GPS and gimbal and adjusts poses, lenses and
   points on the GPU. Short of GPU memory it uses fewer feature tracks; above 1,000 photos it
   works in overlapping chunks. campogalliano (928 photos): 43 s against 400 s for COLMAP.
   `--survey-aligner colmap`, missing gimbal angles or a failure use COLMAP's global mapper,
   then rebuild every point and run one full bundle adjustment (`--no-survey-refine` skips it).
   Install once with `python -m trainer.survey.keystone`.
7. **Placement**: every aligned model (one per separate site) gets a similarity to
   GPS, fitted on the cameras that agree (RANSAC). GPS only places the model and gives it its
   CRS: every registered photo is kept. Models that do not agree as a whole are left out.
8. **Undistort** at the training size (`--survey-image-size`, 1600) and merge into one scene.
9. **Tiles** (more than 250 photos): the cameras are halved across the longer side of their
   look points until each tile has at most 250, so tiles are about square and balanced and
   cover the plane with no gaps (outer tiles reach to infinity). Each tile also trains on the
   photos looking within a margin of it (2 photo spacings, at least 15% of a footprint) and on
   the SfM points within that margin plus half a footprint.
10. **Train** each tile in turn with the large-scene preset, sized to the tile's photos, at the
   working resolution and on every photo (no evaluation holdout), live in the viewer. Each
   tile keeps only the splats above its own ground; the parts join into one model.
11. **Save** the project, then render an orthophoto and DSM per site (GeoTIFF + world file +
   `.prj`; a VRT mosaic when there are several sites).

## Three steps

**Align** (steps 1-9), **train** (10-11, saving the project) and **ortho** (the orthophoto and
DSM) run together or one at a time; each reads what the last one left in the survey folder.

- Studio: *Survey: align photos* / *Survey: align a drone photo folder...* in the Dataset panel
  aligns only. The Survey panel then offers *Train* (with the training panel's settings, tile by
  tile; *Train again* afterwards) and *Orthophoto + DSM*. Opening a survey's `.perfgs` or its
  folder brings the panel back; *Train again* in the training panel also goes through the tiles.
- CLI: `--survey FOLDER [--survey-out DIR]` runs all three. `--survey-steps align` (or any of
  `align,train,ortho`) picks steps; `--survey-out DIR --survey-steps train,ortho` continues a
  survey already aligned in DIR.

The Survey panel shows each stage with its time, the photo and pair counts and the GPS fit;
every placed camera is drawn in 3D and on the minimap (toggleable).

## Outputs

`<out>/<name>.perfgs`, `<name>.model.ply` (+ `.origin.json`), `ortho/`, `survey.json`
(timings and fit), `survey.log`, `_survey/` (working files, the aligned COLMAP scene and
`tiles/tile_N`, one COLMAP scene per tile sharing its images).
