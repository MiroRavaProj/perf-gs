"""The photo aligners: Keystone (COLMAP features, GPU adjustment) and COLMAP alone."""
from aertak.tools.base import ALIGN, Setting, Tool

SETTINGS = (
    Setting("image_size", "Training photo size", 1600, minimum=800, maximum=6000, advanced=True,
            about="Longest side, in pixels, of the photos the model trains on."),
    Setting("video_stride", "Use every Nth video frame", 2, minimum=1, maximum=50, advanced=True),
)


def _run(name: str):
    def run(job) -> None:
        from aertak.work.alignment import align
        align(job, name)
    return run


def _colmap_missing() -> str:
    from aertak.work.alignment import colmap
    return "" if colmap() else "COLMAP is not installed"


def _keystone_missing() -> str:
    from trainer.survey import keystone
    if keystone.python() is None:
        return "Keystone is not installed (python -m trainer.survey.keystone)"
    return _colmap_missing()


TOOLS = (
    Tool(name="keystone", title="COLMAP + Keystone", step=ALIGN, run=_run("keystone"), settings=SETTINGS,
         about="Fastest: starts from the photos' GPS and camera angles and adjusts them on the GPU.",
         licence="BSD-3-Clause (COLMAP), MIT (Keystone)", installed=_keystone_missing,
         gpu_gb=lambda facts: 8.0),
    Tool(name="colmap", title="COLMAP", step=ALIGN, run=_run("colmap"), settings=SETTINGS,
         about="Slower, for photos that do not record the camera's angles.",
         licence="BSD-3-Clause", installed=_colmap_missing, gpu_gb=lambda facts: 6.0),
)
