# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Survey outputs: the model moved into the site frame, projection files for the rasters, a
GDAL VRT mosaic of per-site rasters and the JSON report."""
from __future__ import annotations

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

def shifted(data: dict, offset) -> dict:
    out = dict(data)
    out["means"] = (np.asarray(data["means"], dtype=np.float64) + np.asarray(offset)).astype(np.float32)
    return out


def utm_wkt(zone: int, south: bool) -> str:
    name = f"WGS 84 / UTM zone {zone}{'S' if south else 'N'}"
    return (f'PROJCS["{name}",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
            f'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
            f'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",{zone * 6 - 183}],'
            f'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
            f'PARAMETER["false_northing",{10000000 if south else 0}],UNIT["metre",1],'
            f'AUTHORITY["EPSG","{(32700 if south else 32600) + zone}"]]')


def write_prj(tif: Path, zone: int, south: bool) -> Path:
    prj = tif.with_suffix(".prj")
    prj.write_text(utm_wkt(zone, south), encoding="ascii")
    return prj


def write_mosaic(path: Path, tiles: list[dict], zone: int, south: bool, bands: int = 4,
                 dtype: str = "Byte", nodata: float | None = None) -> Path | None:
    """A GDAL VRT that shows every tile as one raster (QGIS opens it directly).

    ``tiles``: {path, x0, y1, gsd, width, height} with x0/y1 in CRS metres."""
    tiles = [t for t in tiles if Path(t["path"]).is_file()]
    if not tiles:
        return None
    gsd = min(t["gsd"] for t in tiles)
    x0 = min(t["x0"] for t in tiles)
    y1 = max(t["y1"] for t in tiles)
    x1 = max(t["x0"] + t["width"] * t["gsd"] for t in tiles)
    y0 = min(t["y1"] - t["height"] * t["gsd"] for t in tiles)
    W, H = int(math.ceil((x1 - x0) / gsd)), int(math.ceil((y1 - y0) / gsd))
    lines = [f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}">',
             f"  <SRS>{escape(utm_wkt(zone, south))}</SRS>",
             f"  <GeoTransform>{x0!r}, {gsd!r}, 0, {y1!r}, 0, {-gsd!r}</GeoTransform>"]
    colors = ("Red", "Green", "Blue", "Alpha")
    for b in range(1, bands + 1):
        kind = "VRTRasterBand"
        lines.append(f'  <{kind} dataType="{dtype}" band="{b}">')
        if bands == 4:
            lines.append(f"    <ColorInterp>{colors[b - 1]}</ColorInterp>")
        if nodata is not None:
            lines.append(f"    <NoDataValue>{nodata}</NoDataValue>")
        for t in tiles:
            ox = (t["x0"] - x0) / gsd
            oy = (y1 - t["y1"]) / gsd
            scale = t["gsd"] / gsd
            src = Path(t["path"]).resolve().relative_to(path.parent.resolve()).as_posix() \
                if Path(t["path"]).resolve().is_relative_to(path.parent.resolve()) else str(t["path"])
            tag = "ComplexSource" if nodata is not None else "SimpleSource"
            lines += [f"    <{tag}>",
                      f'      <SourceFilename relativeToVRT="1">{escape(src)}</SourceFilename>',
                      f"      <SourceBand>{b}</SourceBand>",
                      f'      <SrcRect xOff="0" yOff="0" xSize="{t["width"]}" ySize="{t["height"]}"/>',
                      f'      <DstRect xOff="{ox:.3f}" yOff="{oy:.3f}" xSize="{t["width"] * scale:.3f}" '
                      f'ySize="{t["height"] * scale:.3f}"/>']
            if nodata is not None:
                lines.append(f"      <NODATA>{nodata}</NODATA>")
            lines.append(f"    </{tag}>")
        lines.append(f"  </{kind}>")
    lines.append("</VRTDataset>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
