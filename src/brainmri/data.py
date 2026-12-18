"""PyTorch datasets, augmentations and the group-aware validation split."""
from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def binarise_mask(m: np.ndarray) -> np.ndarray:
    """Masks may be stored as 0/255 or 0/1; both become 0/1."""
    return (m > (127 if m.max() > 1 else 0)).astype(np.uint8)


def build_transforms(img_size: int, train: bool) -> A.Compose:
    aug = [A.Resize(img_size, img_size, interpolation=cv2.INTER_AREA)]
    if train:
        aug += [
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-15, 15),
                     border_mode=cv2.BORDER_CONSTANT, p=0.7),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussNoise(std_range=(0.0, 0.03), p=0.2),
        ]
    aug += [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    return A.Compose(aug)


class MRIDataset(Dataset):
    """Rows need: id, image_path, label. Optional: mask_path, has_mask."""

    def __init__(self, df: pd.DataFrame, transform: A.Compose):
        self.df = df.reset_index(drop=True)
        self.t = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        r = self.df.iloc[i]
        gray = cv2.imread(str(r.image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(r.image_path)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        mask_path = r.get("mask_path", "") if hasattr(r, "get") else ""
        mask_path = mask_path if isinstance(mask_path, str) else ""
        if mask_path:
            m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if m is None:
                raise FileNotFoundError(mask_path)
            if m.shape != gray.shape:
                m = cv2.resize(m, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = binarise_mask(m)
        else:
            m = np.zeros_like(gray, dtype=np.uint8)

        out = self.t(image=img, mask=m)
        return {
            "image": out["image"],
            "mask": out["mask"].float().unsqueeze(0),
            "label": torch.tensor(int(r.label), dtype=torch.long),
            "has_mask": torch.tensor(float(r.get("has_mask", 0)), dtype=torch.float32),
            "id": torch.tensor(int(r.id), dtype=torch.long),
        }


def make_val_split(train_df: pd.DataFrame, groups: pd.Series | None, val_frac: float = 0.1,
                   seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split of the official training set that never puts duplicate copies on both sides.

    `groups` maps image id -> duplicate-group id (from the audit). Without it,
    every image is its own group.
    """
    from sklearn.model_selection import StratifiedGroupKFold  # imported here so the demo app does not need sklearn

    g = train_df.id.map(groups).fillna(-1 - train_df.id) if groups is not None else train_df.id
    n_splits = max(2, round(1 / val_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf.split(train_df, train_df.label, groups=g))
    return train_df.iloc[tr_idx].copy(), train_df.iloc[va_idx].copy()
