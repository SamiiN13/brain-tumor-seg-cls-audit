"""Index an external classification dataset laid out as one folder per class.

Works for BDNeuro-MRI and most Kaggle-style brain MRI datasets, e.g.

    BDNeuro-MRI/{train,val,test}/{Glioma,Meningioma,Pituitary,No Tumor}/*.jpg
    SomeDataset/{Training,Testing}/{glioma,notumor,...}/*.jpg

The class is taken from the nearest parent folder whose name is a class name
(falling back to the first token of the file name, e.g. glioma_test_0001.jpg),
and the split from any parent folder called train/val/test (else "all").
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import CLASS_TO_IDX, IMAGE_EXTS, normalise_class_name

_SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val",
    "test": "test", "testing": "test",
}


def index_folder_dataset(root: str | Path, name: str = "external") -> pd.DataFrame:
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS or "mask" in p.stem.lower():
            continue
        parents = [q.name for q in p.relative_to(root).parents if q.name]
        cls = next((c for c in map(normalise_class_name, parents) if c), None)
        if cls is None:
            cls = normalise_class_name(p.stem.split("_")[0])
        if cls is None:
            continue
        split = next((_SPLIT_ALIASES[x.lower()] for x in parents if x.lower() in _SPLIT_ALIASES), "all")
        rows.append({"image_path": str(p), "class_name": cls, "label": CLASS_TO_IDX[cls],
                     "split": split, "dataset": name})
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No class-labelled images found under {root}")
    df.insert(0, "id", np.arange(len(df)))
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description="Index a folder-per-class MRI dataset.")
    ap.add_argument("--root", required=True)
    ap.add_argument("--name", default="external")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = index_folder_dataset(args.root, args.name)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["split", "class_name"]).size().unstack(fill_value=0))
    print(f"Wrote {args.out} ({len(df)} images)")


if __name__ == "__main__":
    main()
