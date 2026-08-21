"""
Patient-grouped stratified split of the chest X-ray dataset.

Why grouped: filenames encode the patient/study. PNEUMONIA files look like
`person1000_bacteria_2931.jpeg` (1,635 patients -> 3,875 images) and NORMAL
files look like `IM-0115-0001.jpeg` / `NORMAL2-IM-1440-0001.jpeg`. A plain
random split scatters images of one patient across train and test, so the model
scores well by recognising patients instead of pneumonia. We keep every image
of a patient inside a single split.

Output: outputs/splits.csv  with columns path,label,patient,split
"""
import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

IMG_EXT = {".jpeg", ".jpg", ".png", ".bmp"}


def patient_id(name: str, label: str) -> str:
    """Stable per-patient key derived from the filename."""
    stem = Path(name).stem
    if label == "PNEUMONIA":
        m = re.match(r"^(person\d+)", stem, re.I)
        return f"P:{m.group(1).lower()}" if m else f"P:{stem.lower()}"
    # NORMAL: [NORMAL2-]IM-<study>-<image>[-<n>]  -> group on prefix + study id
    m = re.match(r"^(NORMAL\d*-)?IM-(\d+)", stem, re.I)
    if m:
        return f"N:{(m.group(1) or '').lower()}{m.group(2)}"
    return f"N:{stem.lower()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="train", help="folder holding NORMAL/ and PNEUMONIA/")
    ap.add_argument("--out", default="outputs/splits.csv")
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.data_dir)
    rows = []
    for label in ("NORMAL", "PNEUMONIA"):
        folder = root / label
        if not folder.is_dir():
            raise SystemExit(f"missing folder: {folder}")
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                rows.append({"path": f.as_posix(), "label": label, "patient": patient_id(f.name, label)})

    # Group images by patient, then assign whole patients to splits, per class,
    # so class balance is preserved in every split.
    by_class = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_class[r["label"]][r["patient"]].append(r)

    rng = random.Random(args.seed)
    assigned = {}
    for label, patients in by_class.items():
        keys = sorted(patients)
        rng.shuffle(keys)
        n = len(keys)
        n_test = round(n * args.test_frac)
        n_val = round(n * args.val_frac)
        for i, k in enumerate(keys):
            assigned[k] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

    for r in rows:
        r["split"] = assigned[r["patient"]]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "label", "patient", "split"])
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {out}  ({len(rows)} images, {len(assigned)} patients)\n")
    print(f"{'split':<8}{'NORMAL':>9}{'PNEUMONIA':>11}{'total':>8}{'patients':>10}")
    for s in ("train", "val", "test"):
        sub = [r for r in rows if r["split"] == s]
        nrm = sum(1 for r in sub if r["label"] == "NORMAL")
        pne = len(sub) - nrm
        pats = len({r["patient"] for r in sub})
        print(f"{s:<8}{nrm:>9}{pne:>11}{len(sub):>8}{pats:>10}")

    # Safety check: a patient must never appear in two splits.
    seen = defaultdict(set)
    for r in rows:
        seen[r["patient"]].add(r["split"])
    leaked = [p for p, s in seen.items() if len(s) > 1]
    print(f"\nleaked patients across splits: {len(leaked)}  (must be 0)")


if __name__ == "__main__":
    main()
