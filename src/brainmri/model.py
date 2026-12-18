"""Multi-task network: a U-Net style decoder for the tumour mask and a
classification head on the deepest encoder features (shared encoder)."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn

from .constants import CLASSES


class MultiTaskNet(nn.Module):
    def __init__(self, arch: str = "unet", encoder: str = "resnet34", encoder_weights: str | None = "imagenet",
                 num_classes: int = len(CLASSES), dropout: float = 0.2):
        super().__init__()
        self.net = smp.create_model(
            arch, encoder_name=encoder, encoder_weights=encoder_weights, in_channels=3, classes=1,
            aux_params={"classes": num_classes, "dropout": dropout},
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask_logits, cls_logits = self.net(x)
        return mask_logits, cls_logits


def build_model(cfg: dict, pretrained: bool = True) -> MultiTaskNet:
    return MultiTaskNet(
        arch=cfg.get("arch", "unet"),
        encoder=cfg.get("encoder", "resnet34"),
        encoder_weights=cfg.get("encoder_weights", "imagenet") if pretrained else None,
        dropout=cfg.get("dropout", 0.2),
    )


def load_checkpoint(path: str, device: str = "cpu") -> tuple[MultiTaskNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["config"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt
