"""Orthophoto, and surface model, of a trained model."""
from aertak.tools.base import DSM, ORTHO, Setting, Tool


def _ortho(job) -> None:
    from aertak.work.ortho import ortho
    ortho(job)


def _surface(job) -> None:
    from aertak.work.ortho import surface
    surface(job)


DETAIL = ("draft", "standard", "full"), ("Draft", "Standard", "Full")

TOOLS = [
    Tool(name="ortho", title="Orthophoto", step=ORTHO, run=_ortho,
         about="Georeferenced orthophoto in colour (GeoTIFF).",
         licence="BSD-3-Clause (Electronic Arts)", gpu_gb=lambda facts: 8.0,
         settings=(
             Setting("detail", "Detail", "standard", *DETAIL,
                     about="Full is as sharp as the photos, with no size limit."),
             Setting("pixel_cm", "Pixel size (cm)", 0.0, minimum=0.0, maximum=1000.0, advanced=True,
                     about="0 follows the detail."),
         )),
    Tool(name="dsm", title="Surface model", step=DSM, run=_surface,
         about="Georeferenced heights of the ground, trees and roofs (GeoTIFF).",
         licence="BSD-3-Clause (Electronic Arts)",
         settings=(
             Setting("detail", "Detail", "standard", *DETAIL),
             Setting("cell_cm", "Cell size (cm)", 0.0, minimum=0.0, maximum=1000.0, advanced=True,
                     about="0 follows the detail."),
         )),
]
