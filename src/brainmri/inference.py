"""Run a model over a dataset and collect per-image outputs."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import per_image_seg
from .utils import amp_ctx


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: str, tta: bool = False,
            max_batches: int | None = None) -> dict[str, np.ndarray]:
    """Returns per-image arrays: id, label, has_mask, logits, dice, iou, pred_area, target_empty.

    With tta=True, predictions are averaged with the horizontally flipped image.
    """
    model.eval()
    keys = ["id", "label", "has_mask", "logits", "dice", "iou", "pred_area", "target_empty"]
    out: dict[str, list] = {k: [] for k in keys}
    for b, batch in enumerate(tqdm(loader, desc="predict", leave=False)):
        if max_batches is not None and b >= max_batches:
            break
        x = batch["image"].to(device, non_blocking=True)
        with amp_ctx(device):
            seg, cls = model(x)
            if tta:
                seg_f, cls_f = model(torch.flip(x, dims=[3]))
                seg = (seg + torch.flip(seg_f, dims=[3])) / 2
                cls = (cls + cls_f) / 2
        seg, cls = seg.float(), cls.float()
        d, j, a, e = per_image_seg(seg, batch["mask"].to(device))
        out["id"].append(batch["id"].numpy())
        out["label"].append(batch["label"].numpy())
        out["has_mask"].append(batch["has_mask"].numpy())
        out["logits"].append(cls.cpu().numpy())
        out["dice"].append(d)
        out["iou"].append(j)
        out["pred_area"].append(a)
        out["target_empty"].append(e)
    return {k: np.concatenate(v) if v else np.array([]) for k, v in out.items()}
