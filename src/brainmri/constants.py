"""Shared constants: class names and name normalisation across datasets."""
from __future__ import annotations

import re

CLASSES: list[str] = ["glioma", "meningioma", "pituitary", "no_tumor"]
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
NO_TUMOR_IDX: int = CLASS_TO_IDX["no_tumor"]

# Two-letter codes used in BRISC file names, e.g. brisc2025_train_00001_gl_ax_t1.jpg
BRISC_CODES: dict[str, str] = {
    "gl": "glioma",
    "me": "meningioma",
    "pi": "pituitary",
    "nt": "no_tumor",
    "no": "no_tumor",
}

PLANES: dict[str, str] = {"ax": "axial", "co": "coronal", "sa": "sagittal"}

IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

_ALIASES: dict[str, str] = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "gliomas": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "meningiomas": "meningioma",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
    "pituitary_tumour": "pituitary",
    "no_tumor": "no_tumor",
    "no_tumour": "no_tumor",
    "notumor": "no_tumor",
    "notumour": "no_tumor",
    "no": "no_tumor",
    "normal": "no_tumor",
    "healthy": "no_tumor",
}


def normalise_class_name(name: str) -> str | None:
    """Map a folder or file-name token from any dataset to one of CLASSES.

    Returns None when the token is not a class name.
    """
    key = re.sub(r"[\s\-]+", "_", name.strip().lower())
    if key in _ALIASES:
        return _ALIASES[key]
    key2 = key.replace("_", "")
    for alias, cls in _ALIASES.items():
        if alias.replace("_", "") == key2:
            return cls
    return None
