"""PERF-GS: trains the Gaussian splats."""
from aertak.tools.base import TRAIN, Setting, Tool


def _run(job) -> None:
    from aertak.work.gaussians import train
    train(job)


TOOL = Tool(
    name="perfgs", title="PERF-GS", step=TRAIN, run=_run,
    about="Trains the Gaussian splat model, in tiles when there are more than 250 photos.",
    licence="BSD-3-Clause (Electronic Arts). The ultrafast quality uses NVIDIA's noise file, "
            "for non-commercial use, unless the free pattern is turned on.",
    gpu_gb=lambda facts: 12.0,
    settings=(
        Setting("quality", "Quality", "balanced", ("ultrafast", "balanced", "quality", "quality+"),
                ("Ultrafast", "Balanced", "Quality", "Quality+"),
                about="How long it trains and how detailed the model gets."),
        Setting("iters", "Steps", 0, minimum=0, maximum=200_000, advanced=True,
                about="Training steps per tile; 0 follows the quality."),
        Setting("max_splats", "Most splats", 0, minimum=0, maximum=40_000_000, advanced=True,
                about="Splats per tile; 0 follows the quality."),
    ))
