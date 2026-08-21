"""
Transfer-learning trainer for pneumonia detection.

Two phases:
  1. warm-up  - backbone frozen, only the new head learns (the random head would
                otherwise send large gradients through good pretrained weights);
  2. fine-tune - everything unfrozen, backbone on a 10x smaller LR, cosine decay.

Imbalance is handled with a weighted loss rather than by duplicating NORMAL
images, so no image is ever seen twice per epoch.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import metrics as M
from dataset import XrayDataset, load_split, train_transform, eval_transform
from model import build_model, backbone_params, head_params


def run_eval(net, loader, device):
    net.eval()
    probs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logit = net(x).squeeze(1)
            probs.append(torch.sigmoid(logit.float()).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="outputs/splits.csv")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--epochs", type=int, default=15, help="fine-tune epochs (after warm-up)")
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4, help="head LR; backbone uses lr/10")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=5, help="early stop after N epochs w/o val AUC gain")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-sensitivity", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/model.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    tr_rows = load_split(args.splits, "train")
    va_rows = load_split(args.splits, "val")
    train_ds = XrayDataset(tr_rows, train_transform())
    val_ds = XrayDataset(va_rows, eval_transform())

    dl_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                 persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **dl_kw)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, **dl_kw)

    n_pos = sum(1 for r in tr_rows if r["label"] == "PNEUMONIA")
    n_neg = len(tr_rows) - n_pos
    pos_weight = torch.tensor([n_neg / n_pos], device=device)
    print(f"train {len(tr_rows)} (neg {n_neg} / pos {n_pos}, pos_weight {pos_weight.item():.3f}) | val {len(va_rows)}")

    net = build_model(args.arch).to(device)
    if device.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    opt = torch.optim.AdamW([
        {"params": backbone_params(net, args.arch), "lr": args.lr / 10},
        {"params": head_params(net, args.arch), "lr": args.lr},
    ], weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))

    total_epochs = args.warmup_epochs + args.epochs
    best_auc, best_epoch, history = -1.0, -1, []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, total_epochs + 1):
        warming = epoch <= args.warmup_epochs
        for p in backbone_params(net, args.arch):
            p.requires_grad_(not warming)

        net.train()
        t0, running, seen = time.time(), 0.0, 0
        for i, (x, y) in enumerate(train_dl, 1):
            x = x.to(device, non_blocking=True)
            if device.type == "cuda":
                x = x.to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(net(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * x.size(0)
            seen += x.size(0)
            if i % 20 == 0 or i == len(train_dl):
                print(f"\r  epoch {epoch}/{total_epochs} [{'warmup' if warming else 'finetune'}] "
                      f"{i}/{len(train_dl)} loss {running / seen:.4f}", end="", flush=True)
        if not warming:
            sched.step()

        y_true, y_prob = run_eval(net, val_dl, device)
        vm = M.compute(y_true, y_prob, 0.5)
        print(f"\r  epoch {epoch}/{total_epochs} [{'warmup' if warming else 'finetune'}] "
              f"loss {running / seen:.4f} | val {M.fmt(vm)} | {time.time() - t0:.0f}s")
        history.append({"epoch": epoch, "train_loss": running / seen, **vm})

        # Model selection on AUC: threshold-free, so it is not fooled by a
        # lucky 0.5 cut-off, and it is the metric that survives recalibration.
        if vm["auc"] > best_auc:
            best_auc, best_epoch = vm["auc"], epoch
            thr = M.pick_threshold(y_true, y_prob, args.min_sensitivity)
            torch.save({
                "arch": args.arch,
                "state_dict": net.state_dict(),
                "threshold": thr,
                "val_metrics": M.compute(y_true, y_prob, thr),
                "epoch": epoch,
                "classes": ["NORMAL", "PNEUMONIA"],
            }, args.out)
            print(f"      saved {args.out}  (val AUC {best_auc:.4f}, threshold {thr:.3f})")
        elif epoch - best_epoch >= args.patience:
            print(f"  early stop: no val AUC gain for {args.patience} epochs")
            break

    Path("outputs/history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nbest epoch {best_epoch}  val AUC {best_auc:.4f}  ->  {args.out}")
    print("next: python evaluate.py")


if __name__ == "__main__":
    main()
