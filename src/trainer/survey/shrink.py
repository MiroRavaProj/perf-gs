# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Working copies of photos at a reduced size, EXIF kept, in a pool of processes.

Run as ``python -m trainer.survey.shrink SIZE LIST`` where LIST holds ``source<TAB>dest`` lines:
its own process, so decoding never competes with the viewer for the interpreter lock."""
from __future__ import annotations

import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def shrink(job: tuple[str, str, int]) -> str:
    from PIL import Image
    src, dst, size = job
    dst = Path(dst)
    if dst.is_file():
        return ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with Image.open(src) as im:
        exif = im.info.get("exif")
        scale = size / max(im.size)
        if scale >= 1.0:
            shutil.copy2(src, tmp)
            tmp.replace(dst)
            return ""
        target = (round(im.size[0] * scale), round(im.size[1] * scale))
        im.draft("RGB", target)
        small = im.convert("RGB").resize(target, Image.Resampling.LANCZOS, reducing_gap=2.0)
    small.save(tmp, "JPEG", quality=94, **({"exif": exif} if exif else {}))
    tmp.replace(dst)
    return ""


def main() -> None:
    size, listing = int(sys.argv[1]), Path(sys.argv[2])
    jobs = [(*line.split("\t"), size) for line in listing.read_text(encoding="utf-8").splitlines() if line]
    with ProcessPoolExecutor() as pool:
        list(pool.map(shrink, jobs, chunksize=4))


if __name__ == "__main__":
    main()
