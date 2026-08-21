"""Score the held-out test split. This is the number you quote - nothing here
was touched during training or threshold selection."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve, precision_recall_curve
from torch.utils.data import DataLoader

import metrics as M
from dataset import XrayDataset, load_split, eval_transform
from model import load_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="outputs/splits.csv")
    ap.add_argument("--ckpt", default="outputs/model.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ckpt = load_checkpoint(args.ckpt, device)
    thr = float(ckpt.get("threshold", 0.5))

    rows = load_split(args.splits, args.split)
    dl = DataLoader(XrayDataset(rows, eval_transform()), batch_size=args.batch_size,
                    shuffle=False, num_workers=args.workers)

    probs, ys = [], []
    with torch.no_grad():
        for x, y in dl:
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logit = net(x.to(device)).squeeze(1)
            probs.append(torch.sigmoid(logit.float()).cpu().numpy())
            ys.append(y.numpy())
    y_true, y_prob = np.concatenate(ys), np.concatenate(probs)

    at_half = M.compute(y_true, y_prob, 0.5)
    tuned = M.compute(y_true, y_prob, thr)

    print(f"\n{args.split} split: {len(rows)} images from {len({r['patient'] for r in rows})} patients")
    print(f"  (no patient in this split was seen during training)\n")
    for name, m in (("threshold 0.50", at_half), (f"threshold {thr:.3f} (tuned on val)", tuned)):
        print(f"{name}")
        print(f"  accuracy     {m['accuracy']:.4f}")
        print(f"  sensitivity  {m['sensitivity']:.4f}   <- pneumonia cases caught")
        print(f"  specificity  {m['specificity']:.4f}   <- normal films not falsely flagged")
        print(f"  precision    {m['precision']:.4f}")
        print(f"  F1           {m['f1']:.4f}")
        print(f"  balanced acc {m['balanced_acc']:.4f}")
        print(f"  ROC-AUC      {m['auc']:.4f}    PR-AUC {m['ap']:.4f}")
        print(f"  confusion    TN {m['tn']}  FP {m['fp']}  FN {m['fn']}  TP {m['tp']}\n")

    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/test_metrics.json").write_text(
        json.dumps({"at_0.5": at_half, "tuned": tuned}, indent=2), encoding="utf-8")

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(fpr, tpr, lw=2, label=f"AUC {tuned['auc']:.4f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC")
    ax[0].legend()
    ax[1].plot(rec, prec, lw=2, label=f"AP {tuned['ap']:.4f}")
    ax[1].set(xlabel="recall", ylabel="precision", title="Precision-Recall")
    ax[1].legend()
    cm = np.array([[tuned["tn"], tuned["fp"]], [tuned["fn"], tuned["tp"]]])
    ax[2].imshow(cm, cmap="Blues")
    ax[2].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["pred N", "pred P"],
              yticklabels=["true N", "true P"], title=f"Confusion @ {thr:.2f}")
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout()
    fig.savefig("outputs/evaluation.png", dpi=130)
    print("wrote outputs/test_metrics.json and outputs/evaluation.png")


if __name__ == "__main__":
    main()
