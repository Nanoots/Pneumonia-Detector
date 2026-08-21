"""Command-line inference: python predict.py path/to/xray.jpeg [more.jpeg ...]"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from dataset import prepare_pil
from gradcam import grad_cam, overlay
from model import load_checkpoint

IMG_EXT = {".jpeg", ".jpg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+", help="image files or a folder")
    ap.add_argument("--ckpt", default="outputs/model.pt")
    ap.add_argument("--threshold", type=float, default=None, help="override the tuned threshold")
    ap.add_argument("--cam-dir", default=None, help="also write Grad-CAM overlays here")
    args = ap.parse_args()

    paths = []
    for p in map(Path, args.images):
        paths.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT) if p.is_dir() else [p])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ckpt = load_checkpoint(args.ckpt, device)
    thr = args.threshold if args.threshold is not None else float(ckpt.get("threshold", 0.5))
    if args.cam_dir:
        Path(args.cam_dir).mkdir(parents=True, exist_ok=True)

    print(f"model {ckpt['arch']} | threshold {thr:.3f}\n")
    print(f"{'file':<45}{'prediction':>12}{'probability':>14}")
    for p in paths:
        x = prepare_pil(Image.open(p))
        cam, prob = grad_cam(net, ckpt["arch"], x, device)
        label = "PNEUMONIA" if prob >= thr else "NORMAL"
        print(f"{p.name[:44]:<45}{label:>12}{prob:>13.1%}")
        if args.cam_dir:
            overlay(x, cam).save(Path(args.cam_dir) / f"{p.stem}_cam.png")


if __name__ == "__main__":
    main()
