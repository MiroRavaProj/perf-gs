"""Detail refinement: PERF-GS continued on sharper photos."""
from aertak.tools.base import REFINE, Setting, Tool


def _run(job) -> None:
    from aertak.work.gaussians import refine
    refine(job)


TOOL = Tool(
    name="refine", title="PERF-GS refinement", step=REFINE, run=_run,
    about="Continues a trained model on sharper copies of the original photos.",
    licence="BSD-3-Clause (Electronic Arts)", gpu_gb=lambda facts: 14.0,
    settings=(
        Setting("photos", "Photo size", "2x", ("2x", "full"), ("3,200 pixels", "Largest that fits"),
                about="How sharp the photos it learns from are."),
        Setting("steps", "Steps per tile", 4000, minimum=200, maximum=50_000, advanced=True),
        Setting("growth", "Splat growth", 1.6, minimum=1.0, maximum=4.0, advanced=True,
                about="How many times more splats the model may have."),
        Setting("quality", "Base quality", "balanced", ("ultrafast", "balanced", "quality", "quality+"),
                advanced=True, about="The training settings it continues with."),
    ))
