"""Figures: confusion matrix, reliability diagram, prediction overlays, training curves."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from .constants import CLASSES  # noqa: E402
from .data import binarise_mask, build_transforms  # noqa: E402

SHORT = ["glioma", "mening.", "pituit.", "no tumour"]


def plot_confusion(cm: np.ndarray, out: str | Path, title: str = "") -> None:
    cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(SHORT)), SHORT, rotation=30, fontsize=8)
    ax.set_yticks(range(len(SHORT)), SHORT, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_reliability(probs: np.ndarray, labels: np.ndarray, out: str | Path, title: str = "", n_bins: int = 10) -> None:
    conf, correct = probs.max(1), probs.argmax(1) == labels
    bins = np.linspace(0, 1, n_bins + 1)
    mids, accs, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            mids.append(conf[m].mean())
            accs.append(correct[m].mean())
            counts.append(m.sum())
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax.scatter(mids, accs, s=np.clip(np.array(counts) / 3, 10, 200))
    ax.plot(mids, accs)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Reliability · {title}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


@torch.no_grad()
def plot_overlays(model, df: pd.DataFrame, pred: pd.DataFrame, cfg: dict, device: str, out: str | Path) -> None:
    """Best, median and worst Dice cases, plus misclassified images."""
    p = pred.merge(df[["id", "image_path", "mask_path"]], on="id")
    seg = p[p.dice.notna()].sort_values("dice")
    picks = []
    if len(seg):
        picks += [("worst Dice", r) for _, r in seg.head(2).iterrows()]
        mid = len(seg) // 2
        picks += [("median Dice", r) for _, r in seg.iloc[mid:mid + 2].iterrows()]
        picks += [("best Dice", r) for _, r in seg.tail(2).iterrows()]
    wrong = p[(p.label >= 0) & (p.label != p.pred)]
    picks += [("misclassified", r) for _, r in wrong.head(2).iterrows()]
    if not picks:
        return

    t = build_transforms(cfg["img_size"], False)
    fig, axes = plt.subplots(2, len(picks), figsize=(2.3 * len(picks), 4.8), squeeze=False)
    for k, (tag, r) in enumerate(picks):
        gray = cv2.imread(r.image_path, cv2.IMREAD_GRAYSCALE)
        x = t(image=cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))["image"][None].to(device)
        seg_logits, _ = model(x)
        pm = (torch.sigmoid(seg_logits)[0, 0].float().cpu().numpy() > 0.5).astype(np.uint8)
        pm = cv2.resize(pm, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
        gm = None
        if isinstance(r.mask_path, str) and r.mask_path:
            gm = binarise_mask(cv2.imread(r.mask_path, cv2.IMREAD_GRAYSCALE))
            if gm.shape != gray.shape:
                gm = cv2.resize(gm, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)

        axes[0, k].imshow(gray, cmap="gray")
        axes[0, k].set_title(f"{tag}\ntrue: {CLASSES[int(r.label)] if r.label >= 0 else '?'}", fontsize=7)
        if gm is not None and gm.any():
            axes[0, k].contour(gm, levels=[0.5], colors="lime", linewidths=0.8)
        axes[1, k].imshow(gray, cmap="gray")
        axes[1, k].imshow(np.ma.masked_where(pm == 0, pm), cmap="autumn", alpha=0.45)
        dice = "" if pd.isna(r.dice) else f" · Dice {r.dice:.2f}"
        axes[1, k].set_title(f"pred: {CLASSES[int(r.pred)]}{dice}", fontsize=7)
        for a in axes[:, k]:
            a.axis("off")
    axes[0, 0].text(-0.08, 0.5, "image + true mask", transform=axes[0, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=8)
    axes[1, 0].text(-0.08, 0.5, "predicted mask", transform=axes[1, 0].transAxes, rotation=90,
                    va="center", ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_history(history_csv: str | Path, out: str | Path) -> None:
    h = pd.read_csv(history_csv)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].plot(h.epoch, h.train_loss, label="train loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    for col, lab in (("val_acc", "val accuracy"), ("val_macro_f1", "val macro-F1"), ("val_dice", "val Dice")):
        if col in h and h[col].notna().any():
            axes[1].plot(h.epoch, h[col], label=lab)
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
