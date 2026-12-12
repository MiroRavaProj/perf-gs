"""``python -m aertak.work JOB.json``: run one step of a pipeline."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from aertak.work.job import Job, Stopped


def main() -> int:
    job = Job(sys.argv[1])
    os.environ["AERTAK_RUN_DIR"] = str(Path(job["temp"]) / "training")
    job.listen()
    try:
        from aertak.tools import tool
        tool(job["tool"]).run(job)
        job.check()
    except Stopped:
        job.emit("stopped")
        return 2
    except Exception as error:                         # noqa: BLE001 - reported to the service
        traceback.print_exc()
        job.emit("error", message=str(error) or type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)
