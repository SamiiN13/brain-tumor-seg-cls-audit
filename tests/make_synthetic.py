"""Create a tiny fake dataset with the same folder layout and quirks as BRISC.

Quirks reproduced on purpose, so the tests check that the code handles them:
  * segmentation_task/ is numbered independently of classification_task/
    (file names do not match), and some of its copies are re-encoded JPEGs;
  * a few training images are planted in the test split under new names
    (the audit must find them);
  * an external dataset with different folder names ("No Tumor", "Glioma")
    that contains two BRISC training images.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

CODES = {"glioma": "gl", "meningioma": "me", "pituitary": "pi", "no_tumor": "nt"}
EXT_NAMES = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary", "no_tumor": "No Tumor"}


def _brain(rng: np.random.Generator, cls: str, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    img = rng.normal(25, 8, (size, size)).astype(np.float32)
    c = (size // 2 + rng.integers(-8, 9), size // 2 + rng.integers(-8, 9))
    axes = (int(rng.integers(38, 50)), int(rng.integers(44, 56)))
    cv2.ellipse(img, c, axes, float(rng.integers(0, 30)), 0, 360, float(rng.integers(90, 130)), -1)
    img += cv2.GaussianBlur(rng.normal(0, 25, (size, size)).astype(np.float32), (0, 0), 3)
    mask = np.zeros((size, size), np.uint8)
    if cls != "no_tumor":
        r = int(rng.integers(6, 14))
        if cls == "pituitary":
            ctr = (c[0] + int(rng.integers(-4, 5)), c[1] + int(rng.integers(10, 20)))
        elif cls == "meningioma":
            ang = rng.uniform(0, 2 * np.pi)
            ctr = (int(c[0] + 0.8 * axes[0] * np.cos(ang)), int(c[1] + 0.8 * axes[1] * np.sin(ang)))
        else:
            ctr = (c[0] + int(rng.integers(-20, 21)), c[1] + int(rng.integers(-25, 5)))
        cv2.circle(mask, ctr, r, 1, -1)
        img[mask > 0] = {"glioma": 200, "meningioma": 235, "pituitary": 170}[cls] + rng.normal(0, 10, mask.sum())
    return np.clip(img, 0, 255).astype(np.uint8), mask


def make(root: str | Path, n_train: int = 12, n_test: int = 4, n_planted: int = 3, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    b = root / "brisc2025"
    counters = {"cls": {"train": 0, "test": 0}, "seg": {"train": 0, "test": 0}}
    train_cls_files: list[Path] = []

    def name(task, split, cls):
        counters[task][split] += 1
        idx = counters[task][split] + (500 if task == "seg" else 0)  # independent numbering
        return f"brisc2025_{split}_{idx:05d}_{CODES[cls]}_ax_t1"

    for split, n in (("train", n_train), ("test", n_test)):
        for cls in CODES:
            for k in range(n):
                img, mask = _brain(rng, cls)
                d = b / "classification_task" / split / cls
                d.mkdir(parents=True, exist_ok=True)
                p = d / f"{name('cls', split, cls)}.jpg"
                cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if split == "train":
                    train_cls_files.append(p)
                if cls != "no_tumor":
                    si = b / "segmentation_task" / split / "images"
                    sm = b / "segmentation_task" / split / "masks"
                    si.mkdir(parents=True, exist_ok=True)
                    sm.mkdir(parents=True, exist_ok=True)
                    stem = name("seg", split, cls)
                    if k % 2 == 0:  # exact byte copy
                        shutil.copy(p, si / f"{stem}.jpg")
                    else:  # re-encoded copy: same picture, different pixels
                        cv2.imwrite(str(si / f"{stem}.jpg"), cv2.imread(str(p), 0), [cv2.IMWRITE_JPEG_QUALITY, 80])
                    cv2.imwrite(str(sm / f"{stem}.png"), mask * 255)

    # leakage: copy training images into the test split under new names
    planted = [train_cls_files[i] for i in rng.choice(len(train_cls_files), n_planted, replace=False)]
    for p in planted:
        cls = p.parent.name
        dst = b / "classification_task" / "test" / cls / f"{name('cls', 'test', cls)}.jpg"
        cv2.imwrite(str(dst), cv2.imread(str(p), 0), [cv2.IMWRITE_JPEG_QUALITY, 90])

    # external dataset, different naming, with two BRISC train images inside
    ext = root / "external"
    for split in ("train", "test"):
        for cls in CODES:
            d = ext / split / EXT_NAMES[cls]
            d.mkdir(parents=True, exist_ok=True)
            for k in range(3):
                img, _ = _brain(rng, cls)
                cv2.imwrite(str(d / f"{cls}_{split}_{k:04d}.jpg"), img)
    for k, p in enumerate(train_cls_files[:2]):
        cls = p.parent.name
        shutil.copy(p, ext / "test" / EXT_NAMES[cls] / f"{cls}_test_9{k:03d}.jpg")

    return {"brisc": b, "external": ext, "n_planted": n_planted, "n_external_overlap": 2,
            "n_seg": 3 * (n_train + n_test)}


if __name__ == "__main__":
    import sys

    print(make(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic"))
