"""Aligning a chunk's photos (COLMAP features and matches, then Keystone or COLMAP)."""
from __future__ import annotations

from pathlib import Path

from aertak.work.job import Job, Stopped

SHARES = {"reading photos": 2, "preparing photos": 8, "features": 30, "matching": 22, "mapping": 2,
          "refining": 25, "placing": 1, "undistorting": 9, "tiling": 1}


def colmap() -> str | None:
    from trainer.frontend.reconstruction import ReconTools
    return ReconTools().resolve("colmap")


def align(job: Job, aligner: str) -> None:
    from trainer.survey import products as P
    from trainer.survey.engine import STAGES, EngineProcess, SurveyOptions
    from trainer.survey.status import phases
    exe = colmap()
    if exe is None:
        raise RuntimeError("COLMAP is not installed")
    s = job.settings
    options = SurveyOptions(image_size=int(s.get("image_size", 1600)), aligner=aligner,
                            video_stride=int(s.get("video_stride", 2)), cache=str(job["cache"]))
    roots = [Path(f) for f in job["photos"]]
    out = job.folder("alignment")
    out.mkdir(parents=True, exist_ok=True)
    engine = EngineProcess(roots, out, exe, options, job.log)
    engine.start()
    total = sum(SHARES.values())
    while not engine.done.wait(0.3):
        if job.stop.is_set():
            engine.stop()
            raise Stopped("stopped")
        stage = engine.stage
        done = sum(SHARES[x] for x in STAGES if x in engine.timings and x != stage)
        k, n = engine.count
        part = SHARES.get(stage, 0) * (k / n if n else 0.0)
        names = {x: title for x, title, _ in phases(engine.aligner)}
        job.progress(min(0.99, (done + part) / total), names.get(stage, stage).lower(), stage=stage,
                     count=[k, n], timings=dict(engine.timings), photos=engine.photo_count,
                     aligner=engine.aligner, placed=len(engine.eyes))
    job.check()
    if engine.error is not None:
        raise RuntimeError(str(engine.error))
    result = {**engine.result, "folders": [str(r) for r in roots], "folder": str(roots[0])}
    P.write_report(out / "survey.json", result)
    job.result(photos=result["photos"], registered=result["registered"], points=result["points"],
               tiles=len(result["tiles"]), timings=result["timings"], aligner=result["aligner"],
               sites=len(result["sites"]), crs=result["frame"].get("crs", ""))
