"""Single-image inference used by the Streamlit app (kept here so it is unit-tested)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .data import build_transforms
from .model import build_model


def load_exported(path: str | Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["config"], pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    model.eval()
    return model, ckpt["config"], float(ckpt.get("temperature", 1.0))


@torch.no_grad()
def predict_image(model, cfg: dict, temp: float, gray: np.ndarray, tta: bool = True):
    """gray: HxW uint8. Returns (class probabilities [4], tumour probability map HxW)."""
    t = build_transforms(cfg["img_size"], train=False)
    x = t(image=cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))["image"][None]
    seg, cls = model(x)
    if tta:
        seg_f, cls_f = model(torch.flip(x, dims=[3]))
        seg = (seg + torch.flip(seg_f, dims=[3])) / 2
        cls = (cls + cls_f) / 2
    probs = torch.softmax(cls[0] / temp, 0).numpy()
    prob_map = torch.sigmoid(seg[0, 0]).numpy()
    prob_map = cv2.resize(prob_map, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    return probs, prob_map


def overlay(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    red = np.zeros_like(rgb)
    red[..., 0] = 255
    out = np.where(mask[..., None] > 0, (0.55 * rgb + 0.45 * red).astype(np.uint8), rgb)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 230, 0), max(1, gray.shape[0] // 256))
    return out
