"""Loss for joint segmentation + classification.

Segmentation: BCE on every image with a known mask (including no-tumour images,
whose mask is known to be empty, so the model learns not to hallucinate
tumours) + soft Dice on images that actually contain tumour (Dice is undefined
for an empty target). Classification: cross-entropy; label -1 = unknown.
Setting w_seg or w_cls to 0 gives the single-task baselines with the same
network and training code.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    dice = (2 * inter + eps) / (p.sum(1) + t.sum(1) + eps)
    return 1 - dice.mean()


class MultiTaskLoss(nn.Module):
    def __init__(self, w_seg: float = 1.0, w_cls: float = 1.0, label_smoothing: float = 0.0):
        super().__init__()
        self.w_seg, self.w_cls, self.ls = w_seg, w_cls, label_smoothing

    def forward(self, seg_logits, cls_logits, masks, labels, has_mask):
        zero = seg_logits.sum() * 0.0
        seg = cls = zero
        if self.w_seg > 0:
            hm = has_mask > 0.5
            if hm.any():
                sl, tm = seg_logits[hm], masks[hm]
                seg = F.binary_cross_entropy_with_logits(sl, tm)
                nonempty = tm.flatten(1).sum(1) > 0
                if nonempty.any():
                    seg = seg + soft_dice_loss(sl[nonempty], tm[nonempty])
        if self.w_cls > 0 and (labels >= 0).any():
            cls = F.cross_entropy(cls_logits, labels, ignore_index=-1, label_smoothing=self.ls)
        total = self.w_seg * seg + self.w_cls * cls
        return total, {"seg": float(seg.detach()), "cls": float(cls.detach())}
