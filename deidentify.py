"""
Strip burned-in patient identifiers from exported PACS images.

These JPEGs carry accession number, initials, DATE OF BIRTH, sex and age
rendered into the pixels along the borders, and the filenames repeat the
accession number and exam timestamp. Both are re-identifying, so nothing
downstream should ever see the originals.

What this does:
  * blanks the border bands where the overlay text sits;
  * additionally hunts bright text-like blobs inside those bands and blanks
    their bounding boxes, so a longer-than-expected string is still covered;
  * renames files to case_0001.jpg, keeping the mapping in a separate CSV that
    stays out of the de-identified folder.

Always eyeball the contact sheet it writes before trusting the output.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def blank_bands(arr, left, right, top, bottom):
    h, w = arr.shape[:2]
    arr[: int(h * top), :] = 0
    arr[h - int(h * bottom):, :] = 0
    arr[:, : int(w * left)] = 0
    arr[:, w - int(w * right):] = 0
    return arr


def blank_bright_blobs(arr, left, right, top, bottom, thresh=200, pad=6):
    """Catch overlay text that spills past the fixed bands.

    Burned-in annotation is near-saturated pixels sitting on a dark background,
    so within a slightly wider search band we blank rows/columns that contain a
    run of such pixels. Anatomy in the band is grey, not saturated, so it
    survives."""
    h, w = arr.shape[:2]
    search = np.zeros((h, w), dtype=bool)
    search[: int(h * (top + 0.04)), :] = True
    search[h - int(h * (bottom + 0.04)):, :] = True
    search[:, : int(w * (left + 0.04))] = True
    search[:, w - int(w * (right + 0.04)):] = True

    bright = (arr > thresh) & search
    # A text glyph is a small bright island; a bone edge is a long smooth ridge.
    # Blank the bounding box of any bright pixel whose local neighbourhood is
    # mostly dark - that is the signature of characters on a black margin.
    ys, xs = np.nonzero(bright)
    for y, x in zip(ys, xs):
        y0, y1 = max(0, y - 12), min(h, y + 13)
        x0, x1 = max(0, x - 12), min(w, x + 13)
        if arr[y0:y1, x0:x1].mean() < 90:
            arr[max(0, y - pad):min(h, y + pad + 1), max(0, x - pad):min(w, x + pad + 1)] = 0
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="Xray Scans from local Hospital")
    ap.add_argument("--dst", default="deid")
    ap.add_argument("--map-out", default="outputs/deid_mapping.csv",
                    help="kept OUTSIDE the de-identified folder; treat as confidential")
    ap.add_argument("--left", type=float, default=0.11)
    ap.add_argument("--right", type=float, default=0.06)
    ap.add_argument("--top", type=float, default=0.055)
    ap.add_argument("--bottom", type=float, default=0.045)
    ap.add_argument("--no-blob-pass", action="store_true")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    files = sorted(f for f in src.rglob("*") if f.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"no images under {src}")

    mapping, sheet = [], []
    for i, f in enumerate(files, 1):
        label = f.parent.name
        out_dir = dst / label
        out_dir.mkdir(parents=True, exist_ok=True)
        new_name = f"case_{i:04d}.jpg"

        im = Image.open(f).convert("L")
        arr = np.array(im)
        arr = blank_bands(arr, args.left, args.right, args.top, args.bottom)
        if not args.no_blob_pass:
            arr = blank_bright_blobs(arr, args.left, args.right, args.top, args.bottom)
        clean = Image.fromarray(arr)
        # Re-encode with no metadata carried over from the PACS export.
        clean.save(out_dir / new_name, "JPEG", quality=95)

        mapping.append({
            "deid_name": f"{label}/{new_name}",
            "original_path": f.as_posix(),
            "sha256_original": hashlib.sha256(f.read_bytes()).hexdigest()[:16],
        })
        thumb = clean.copy()
        thumb.thumbnail((360, 360))
        sheet.append((f"{label}/{new_name}", thumb))

    Path(args.map_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.map_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["deid_name", "original_path", "sha256_original"])
        w.writeheader()
        w.writerows(mapping)

    cols = min(5, len(sheet))
    rows = (len(sheet) + cols - 1) // cols
    cw = max(t.width for _, t in sheet)
    ch = max(t.height for _, t in sheet)
    contact = Image.new("L", (cols * cw, rows * ch), 40)
    for i, (_, t) in enumerate(sheet):
        contact.paste(t, ((i % cols) * cw, (i // cols) * ch))
    contact.save("outputs/deid_contact_sheet.png")

    print(f"de-identified {len(files)} images -> {dst}/")
    print(f"mapping (CONFIDENTIAL, keep out of any upload) -> {args.map_out}")
    print("verify by eye -> outputs/deid_contact_sheet.png")


if __name__ == "__main__":
    main()
