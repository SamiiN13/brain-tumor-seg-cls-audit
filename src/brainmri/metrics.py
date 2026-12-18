"""Metrics, calibration and bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from .constants import CLASSES

# A no-tumour image counts as a false tumour detection if more than this
# fraction of its pixels is predicted as tumour.
FALSE_DETECTION_AREA = 0.001


# ---------- segmentation ----------

@torch.no_grad()
def per_image_seg(seg_logits: torch.Tensor, masks: torch.Tensor, thr: float = 0.5):
    """Returns (dice, iou, pred_area_frac, target_empty) per image, as numpy arrays."""
    pred = (torch.sigmoid(seg_logits) > thr).float().flatten(1)
    t = masks.flatten(1)
    inter = (pred * t).sum(1)
    ps, ts = pred.sum(1), t.sum(1)
    union = ps + ts - inter
    empty = ts == 0
    dice = torch.where(empty, torch.full_like(ps, float("nan")), 2 * inter / (ps + ts).clamp_min(1e-6))
    iou = torch.where(empty, torch.full_like(ps, float("nan")), inter / union.clamp_min(1e-6))
    area = ps / pred.shape[1]
    return dice.cpu().numpy(), iou.cpu().numpy(), area.cpu().numpy(), empty.cpu().numpy()


def seg_summary(dice: np.ndarray, iou: np.ndarray, area: np.ndarray, empty: np.ndarray,
                has_mask: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    tumour = has_mask.astype(bool) & ~empty
    no_tumour = has_mask.astype(bool) & empty
    out = {"n_tumour_images": int(tumour.sum()), "n_empty_mask_images": int(no_tumour.sum())}
    if tumour.any():
        d, j = dice[tumour], iou[tumour]
        out.update({"dice": float(d.mean()), "iou": float(j.mean()),
                    "dice_ci95": bootstrap_ci(lambda idx: d[idx].mean(), len(d), n_boot, seed)})
    if no_tumour.any():
        out["false_detection_rate_on_no_tumour"] = float((area[no_tumour] > FALSE_DETECTION_AREA).mean())
    return out


# ---------- classification ----------

def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def cls_summary(probs: np.ndarray, labels: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    keep = labels >= 0
    probs, labels = probs[keep], labels[keep]
    if len(labels) == 0:
        return {}
    pred = probs.argmax(1)
    k = len(CLASSES)
    present = np.unique(labels)
    out = {
        "n": int(len(labels)),
        "accuracy": float((pred == labels).mean()),
        "macro_f1": float(f1_score(labels, pred, labels=present, average="macro", zero_division=0)),
        "recall_per_class": {CLASSES[c]: float((pred[labels == c] == c).mean()) for c in present},
        "confusion": confusion_matrix(labels, pred, labels=list(range(k))).tolist(),
        "ece": ece(probs, labels),
        "brier": float(((probs - np.eye(k)[labels]) ** 2).sum(1).mean()),
        "nll": float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1)).mean()),
        "accuracy_ci95": bootstrap_ci(lambda i: (pred[i] == labels[i]).mean(), len(labels), n_boot, seed),
        "macro_f1_ci95": bootstrap_ci(
            lambda i: f1_score(labels[i], pred[i], labels=present, average="macro", zero_division=0),
            len(labels), n_boot, seed),
    }
    if len(present) == k:
        try:
            out["auroc_macro_ovr"] = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
        except ValueError:
            pass
    # tumour vs no-tumour (the screening question)
    nt = CLASSES.index("no_tumor")
    is_t = labels != nt
    if is_t.any() and (~is_t).any():
        p_t = 1 - probs[:, nt]
        out["tumour_detection"] = {
            "sensitivity": float((p_t[is_t] >= 0.5).mean()),
            "specificity": float((p_t[~is_t] < 0.5).mean()),
            "auroc": float(roc_auc_score(is_t, p_t)),
        }
    return out


def bootstrap_ci(stat, n: int, n_boot: int = 1000, seed: int = 0) -> list[float]:
    """Percentile 95% CI of `stat(indices)` over bootstrap resamples of n items."""
    if n < 2 or n_boot <= 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    vals = [float(stat(rng.integers(0, n, n))) for _ in range(n_boot)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ---------- calibration ----------

def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> float:
    """Temperature scaling (Guo et al., 2017) fitted on held-out validation logits."""
    keep = labels >= 0
    if keep.sum() < 2:
        return 1.0
    lg = torch.tensor(logits[keep], dtype=torch.float64)
    lb = torch.tensor(labels[keep], dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / log_t.exp(), lb)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(0.05, 20.0))


def softmax(logits: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = logits / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
