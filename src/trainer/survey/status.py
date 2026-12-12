# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""What the studio shows of a running survey: its stages with their times, the photo counts and
the cameras placed so far. The hub thread writes it, the UI thread only reads it."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

CAMERA = (0.35, 0.65, 1.0)


PHASES = (
    ("reading photos", "Read GPS and angles", "Photos"),
    ("preparing photos", "Resize the photos", "CPU"),
    ("features", "Find features", "COLMAP GPU"),
    ("matching", "Match the photos", "COLMAP GPU"),
    ("mapping", "Starting positions", "GPS + gimbal"),
    ("refining", "Adjust the cameras", "Keystone GPU"),
    ("placing", "Place on the map", "GPS"),
    ("undistorting", "Undistort the photos", "COLMAP"),
    ("tiling", "Split into tiles", "CPU"),
)
COLMAP_PHASES = {"mapping": ("Estimate the cameras", "COLMAP"),
                 "refining": ("Adjust the cameras", "COLMAP CPU")}


def phases(aligner: str) -> list[tuple[str, str, str]]:
    """The alignment's phases in order: (stage, what it does, what does it)."""
    swap = COLMAP_PHASES if aligner == "colmap" else {}
    return [(stage, *swap.get(stage, (caption, tool))) for stage, caption, tool in PHASES]


@dataclass
class SurveyStatus:
    engine: object
    folder: str
    out: str
    step: str = ""
    started: float = field(default_factory=time.time)
    finished: float = 0.0
    stage: str = ""
    failed: str = ""
    show_cameras: bool = True
    splats: int = 0
    detail: str = ""
    trained: bool = False
    ortho: list = field(default_factory=list)
    part: float = 0.0
    count: int = 1
    timings: dict = field(default_factory=dict)

    @property
    def elapsed(self) -> float:
        return (self.finished or time.time()) - self.started

    @property
    def running(self) -> bool:
        return not (self.finished or self.failed)

    @property
    def aligned(self) -> bool:
        return bool(self.engine.result.get("scene"))

    def fail(self, why: str) -> None:
        self.failed, self.finished = why, time.time()

    def step_times(self) -> list[float | None]:
        """Seconds each finished step took: loading, alignment, training, orthophoto."""
        times = self.all_timings()
        align = [times[stage] for stage, _, _ in PHASES if stage in times]
        return [times.get("loading", 0.0), sum(align) if self.aligned else None,
                times["training"] + times.get("refining details", 0.0) if "training" in times
                else None, times.get("orthophoto")]

    def all_timings(self) -> dict[str, float]:
        return {**self.engine.timings, **self.timings}

    def phase_states(self) -> list[tuple[str, str, str, str, float | None]]:
        """(stage, caption, tool, state, seconds) of every alignment phase."""
        times, out = self.engine.timings, []
        broken = bool(self.failed) and self.step == "alignment"
        for stage, caption, tool in phases(self.engine.aligner):
            state = "done" if stage in times else "pending"
            if self.step == "alignment" and state != "done":
                if broken:
                    state, broken = "failed", False
                elif self.running and stage == self.engine.stage:
                    state = "active"
            out.append((stage, caption, tool, state, times.get(stage)))
        return out

    def cameras(self) -> tuple[np.ndarray, np.ndarray]:
        """(positions, viewing directions) of every placed photo."""
        e = self.engine
        n = min(len(e.eyes), len(e.dirs))
        return e.eyes[:n], e.dirs[:n]
