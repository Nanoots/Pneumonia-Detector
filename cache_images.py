"""
One-off: downscale every X-ray to a 320px short side and store it in cache/.

The originals are up to 2000px wide, so each epoch spends most of its time in
libjpeg rather than on the GPU. The network only ever sees 224px crops, so a
320px copy loses nothing and makes epochs ~7x faster.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

TARGET_SHORT_SIDE = 320
IMG_EXT = {".jpeg", ".jpg", ".png", ".bmp"}


def convert(job):
    src, dst = job
    if dst.exists():
        return 0
    with Image.open(src) as im:
        im = im.convert("L")
        w, h = im.size
        scale = TARGET_SHORT_SIDE / min(w, h)
        if scale < 1:
            im = im.resize((round(w * scale), round(h * scale)), Image.BICUBIC)
        im.save(dst, "JPEG", quality=95)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="train")
    ap.add_argument("--dst", default="cache")
    args = ap.parse_args()

    jobs = []
    for label in ("NORMAL", "PNEUMONIA"):
        out = Path(args.dst) / label
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted((Path(args.src) / label).iterdir()):
            if f.suffix.lower() in IMG_EXT:
                jobs.append((f, out / (f.stem + ".jpeg")))

    done = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(convert, jobs), 1):
            done += r
            if i % 500 == 0 or i == len(jobs):
                print(f"\r{i}/{len(jobs)}", end="", flush=True)
    print(f"\nconverted {done}, skipped {len(jobs) - done} (already cached) -> {args.dst}/")


if __name__ == "__main__":
    main()
