"""Metrics that actually matter for an imbalanced medical screening task."""
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score


def compute(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    eps = 1e-9
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / (tp + tn + fp + fn + eps),
        "sensitivity": tp / (tp + fn + eps),   # recall on pneumonia - missed cases hurt most
        "specificity": tn / (tn + fp + eps),   # how often a healthy lung is flagged
        "precision": tp / (tp + fp + eps),
        "f1": 2 * tp / (2 * tp + fp + fn + eps),
        "balanced_acc": 0.5 * (tp / (tp + fn + eps) + tn / (tn + fp + eps)),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else float("nan"),
        "ap": float(average_precision_score(y_true, y_prob)) if len(set(y_true)) > 1 else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def pick_threshold(y_true, y_prob, min_sensitivity=0.95):
    """Highest specificity among thresholds that still catch `min_sensitivity`
    of pneumonia cases. Falls back to best balanced accuracy if none qualify."""
    grid = np.unique(np.round(np.asarray(y_prob, dtype=float), 4))
    grid = np.clip(np.concatenate([[0.0], grid, [1.0]]), 0, 1)
    best, best_spec = None, -1.0
    for t in grid:
        m = compute(y_true, y_prob, t)
        if m["sensitivity"] >= min_sensitivity and m["specificity"] > best_spec:
            best, best_spec = t, m["specificity"]
    if best is not None:
        return float(best)
    return float(max(grid, key=lambda t: compute(y_true, y_prob, t)["balanced_acc"]))


def fmt(m):
    return (f"acc {m['accuracy']:.4f} | sens {m['sensitivity']:.4f} | spec {m['specificity']:.4f} "
            f"| f1 {m['f1']:.4f} | auc {m['auc']:.4f}")
