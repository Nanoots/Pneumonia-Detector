"""
Score a model on data from a DIFFERENT source than it was trained on.

Separate from evaluate.py on purpose: the internal test split shares scanner,
hospital, patient population and export pipeline with training, so it measures
fitting, not generalisation. This script measures the thing that actually
matters clinically - and reports confidence intervals, because an external
sample is usually far too small for a point estimate to mean anything.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import metrics as M
from dataset import prepare_pil
from gradcam import grad_cam, overlay
from model import load_checkpoint

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def wilson(k, n, z=1.96):
    """Wilson score interval - stays sensible when k == n or k == 0, which is
    exactly the regime a 5-image-per-class sample lands in."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="deid")
    ap.add_argument("--ckpt", default="outputs/model.pt")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--positive-keyword", default="pneu",
                    help="folder names containing this (case-insensitive) are the positive class")
    ap.add_argument("--cam-dir", default="outputs/external_cams")
    args = ap.parse_args()

    files = sorted(f for f in Path(args.data_dir).rglob("*") if f.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"no images under {args.data_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ckpt = load_checkpoint(args.ckpt, device)
    thr = args.threshold if args.threshold is not None else float(ckpt.get("threshold", 0.5))
    Path(args.cam_dir).mkdir(parents=True, exist_ok=True)

    y_true, y_prob = [], []
    print(f"model {ckpt['arch']} | threshold {thr:.3f} | {len(files)} external images\n")
    print(f"{'file':<34}{'truth':>11}{'predicted':>12}{'p(pneumonia)':>14}   ")
    for f in files:
        truth = 1 if args.positive_keyword.lower() in f.parent.name.lower() else 0
        x = prepare_pil(Image.open(f))
        cam, prob = grad_cam(net, ckpt["arch"], x, device)
        pred = int(prob >= thr)
        mark = "ok " if pred == truth else "MISS"
        print(f"{f.parent.name + '/' + f.name:<34}"
              f"{('PNEUMONIA' if truth else 'NORMAL'):>11}"
              f"{('PNEUMONIA' if pred else 'NORMAL'):>12}{prob:>13.1%}   {mark}")
        overlay(x, cam).save(Path(args.cam_dir) / f"{f.parent.name}_{f.stem}_cam.png")
        y_true.append(truth)
        y_prob.append(prob)

    y_true, y_prob = np.array(y_true), np.array(y_prob)
    m = M.compute(y_true, y_prob, thr)
    n_pos, n_neg = int(y_true.sum()), int((1 - y_true).sum())

    print(f"\nexternal set: {n_pos} pneumonia / {n_neg} normal")
    for name, k, n in (("sensitivity", m["tp"], n_pos), ("specificity", m["tn"], n_neg),
                       ("accuracy", m["tp"] + m["tn"], len(y_true))):
        lo, hi = wilson(k, n)
        print(f"  {name:<12} {k}/{n} = {k / max(n, 1):.0%}   95% CI [{lo:.0%}, {hi:.0%}]")
    print(f"  ROC-AUC      {m['auc']:.3f}")
    print(f"\nGrad-CAM overlays -> {args.cam_dir}/  (check the model looks at lung, not text or edges)")

    if min(n_pos, n_neg) < 50:
        print("\nNOTE: with this few cases the intervals above span most of the")
        print("      possible range. Treat this as a smoke test, not validation.")


if __name__ == "__main__":
    main()
