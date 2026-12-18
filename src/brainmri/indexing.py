"""Build one table describing every image we will use.

BRISC ships two folders:

    brisc2025/
      classification_task/{train,test}/{glioma,meningioma,pituitary,no_tumor}/*.jpg
      segmentation_task/{train,test}/{images,masks}/   (image .jpg, mask .png, same stem)

The two folders are numbered independently, so a classification image and its
mask usually do NOT share a file name. Matching by file name silently drops
most masks. Here we link them by image *content* instead (exact pixel hash
first, then a strict perceptual-hash + correlation check), and report how many
links each method made.

Output: a DataFrame with one row per training/test image:
    image_path, mask_path, has_mask, label, class_name, split, plane, source, link
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import BRISC_CODES, CLASS_TO_IDX, IMAGE_EXTS, PLANES, normalise_class_name
from .hashing import fingerprint_frame, hamming_matrix, hex_to_bytes, ncc

_NAME_RE = re.compile(r"brisc\d*_(train|test)_(\d+)_([a-z]{2})_([a-z]{2})(?:_(\w+))?", re.I)


def find_brisc_root(path: str | Path) -> Path:
    """Return the folder that directly contains classification_task/ or segmentation_task/."""
    path = Path(path)
    for cand in [path, *sorted(p for p in path.rglob("*") if p.is_dir())]:
        if (cand / "classification_task").is_dir() or (cand / "segmentation_task").is_dir():
            return cand
    raise FileNotFoundError(
        f"No BRISC folder (classification_task/ or segmentation_task/) found under {path}"
    )


def parse_brisc_name(stem: str) -> dict:
    m = _NAME_RE.search(stem)
    if not m:
        return {"code_class": None, "plane": None}
    code, plane = m.group(3).lower(), m.group(4).lower()
    return {"code_class": BRISC_CODES.get(code), "plane": PLANES.get(plane, plane)}


def _images_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def scan_classification(root: Path) -> pd.DataFrame:
    rows = []
    for split in ("train", "test"):
        split_dir = root / "classification_task" / split
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            cls = normalise_class_name(cls_dir.name)
            if cls is None:
                continue
            for p in _images_in(cls_dir):
                rows.append({
                    "image_path": str(p), "split": split, "class_name": cls,
                    "plane": parse_brisc_name(p.stem)["plane"], "source": "cls",
                })
    return pd.DataFrame(rows)


def scan_segmentation(root: Path) -> pd.DataFrame:
    rows = []
    for split in ("train", "test"):
        img_dir = root / "segmentation_task" / split / "images"
        mask_dir = root / "segmentation_task" / split / "masks"
        masks = {p.stem: p for p in _images_in(mask_dir)}
        for p in _images_in(img_dir):
            mask = masks.get(p.stem)
            if mask is None:
                continue
            meta = parse_brisc_name(p.stem)
            rows.append({
                "image_path": str(p), "mask_path": str(mask), "split": split,
                "class_name": meta["code_class"], "plane": meta["plane"], "source": "seg",
            })
    return pd.DataFrame(rows)


def _link(cls_df: pd.DataFrame, seg_df: pd.DataFrame, fps: pd.DataFrame, thumbs: np.ndarray,
          max_hamming: int = 4, min_ncc: float = 0.98) -> dict[int, tuple[int, str]]:
    """Return {seg_row_index: (cls_row_index, method)}. One-to-one, within the same split."""
    pos = {p: i for i, p in enumerate(fps["path"])}
    links: dict[int, tuple[int, str]] = {}
    for split in ("train", "test"):
        c = cls_df[cls_df.split == split]
        s = seg_df[seg_df.split == split]
        if c.empty or s.empty:
            continue
        c_pos = np.array([pos[p] for p in c.image_path])
        s_pos = np.array([pos[p] for p in s.image_path])
        used: set[int] = set()

        # 1) exact decoded-pixel match
        by_pix: dict[str, list[int]] = {}
        for ci, fi in zip(c.index, c_pos):
            by_pix.setdefault(fps.pixel_md5.iat[fi], []).append(ci)
        pending = []
        for si, fi in zip(s.index, s_pos):
            cands = [ci for ci in by_pix.get(fps.pixel_md5.iat[fi], []) if ci not in used]
            if cands:
                links[si] = (cands[0], "pixel")
                used.add(cands[0])
            else:
                pending.append((si, fi))
        if not pending:
            continue

        # 2) strict near-duplicate match (re-encoded copies), same class required
        ph_c, dh_c = hex_to_bytes(fps.phash.iloc[c_pos]), hex_to_bytes(fps.dhash.iloc[c_pos])
        c_idx = np.array(c.index)
        c_cls = c.class_name.to_numpy()
        for start in range(0, len(pending), 512):
            chunk = pending[start:start + 512]
            fi = np.array([f for _, f in chunk])
            d = np.maximum(hamming_matrix(hex_to_bytes(fps.phash.iloc[fi]), ph_c),
                           hamming_matrix(hex_to_bytes(fps.dhash.iloc[fi]), dh_c))
            for row, (si, f) in enumerate(chunk):
                order = np.argsort(d[row])[:5]
                for j in order:
                    if d[row, j] > max_hamming:
                        break
                    ci = int(c_idx[j])
                    if ci in used or (seg_df.at[si, "class_name"] not in (None, c_cls[j])):
                        continue
                    if ncc(thumbs[f], thumbs[c_pos[j]]) >= min_ncc:
                        links[si] = (ci, "near")
                        used.add(ci)
                        break
    return links


def build_index(data_root: str | Path, cache_dir: str | Path = "outputs/cache") -> tuple[pd.DataFrame, dict]:
    root = find_brisc_root(data_root)
    cls_df = scan_classification(root)
    seg_df = scan_segmentation(root)
    if cls_df.empty and seg_df.empty:
        raise FileNotFoundError(f"No images found under {root}")

    all_paths = list(cls_df.get("image_path", [])) + list(seg_df.get("image_path", []))
    fps, thumbs = fingerprint_frame(all_paths, cache=Path(cache_dir) / "brisc_fingerprints.npz")
    links = _link(cls_df, seg_df, fps, thumbs) if not cls_df.empty and not seg_df.empty else {}

    rows = []
    linked_cls = {ci: (si, how) for si, (ci, how) in links.items()}
    for ci, r in cls_df.iterrows():
        si, how = linked_cls.get(ci, (None, ""))
        is_nt = r.class_name == "no_tumor"
        rows.append({
            "image_path": r.image_path,
            "mask_path": seg_df.at[si, "mask_path"] if si is not None else "",
            # A no-tumour slice has a known (empty) mask, so it supervises segmentation too.
            "has_mask": int(si is not None or is_nt),
            "class_name": r.class_name, "split": r.split, "plane": r.plane,
            "source": "cls+seg" if si is not None else "cls", "link": how,
        })
    for si, r in seg_df.iterrows():
        if si in links:
            continue
        rows.append({
            "image_path": r.image_path, "mask_path": r.mask_path, "has_mask": 1,
            "class_name": r.class_name, "split": r.split, "plane": r.plane,
            "source": "seg", "link": "",
        })

    df = pd.DataFrame(rows)
    df["label"] = df.class_name.map(lambda c: CLASS_TO_IDX.get(c, -1) if isinstance(c, str) else -1).astype(int)
    df.insert(0, "id", np.arange(len(df)))

    summary = {
        "root": str(root),
        "classification_images": int(len(cls_df)),
        "segmentation_images": int(len(seg_df)),
        "linked_by_pixels": sum(1 for _, h in links.values() if h == "pixel"),
        "linked_by_near_duplicate": sum(1 for _, h in links.values() if h == "near"),
        "unlinked_segmentation_images": int(len(seg_df) - len(links)),
        "rows": int(len(df)),
        "rows_with_mask_supervision": int(df.has_mask.sum()),
        "per_split_class": {
            s: df[df.split == s].class_name.value_counts().to_dict() for s in ("train", "test")
        },
    }
    return df, summary


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Index BRISC and link classification images to masks.")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="outputs/index.csv")
    args = ap.parse_args()

    df, summary = build_index(args.data_root, cache_dir=Path(args.out).parent / "cache")
    os.makedirs(Path(args.out).parent, exist_ok=True)
    df.to_csv(args.out, index=False)
    Path(args.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
