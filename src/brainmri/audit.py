"""Duplicate / leakage audit.

Question: how many BRISC *test* images have an exact or near-identical copy in
the *training* set? Public brain-tumour MRI collections are known to contain
such copies, and BRISC was assembled from earlier public collections.

Method (all thresholds are arguments and are written to the summary):
  1. exact duplicates: identical decoded pixels (pixel_md5);
  2. near-duplicate candidates: both pHash and dHash within `max_hamming` bits;
  3. candidates are confirmed only if the 64x64 thumbnails correlate (NCC) at
     >= `min_ncc`. Perceptual hashes alone over-match on brain MRI, because
     different slices often share the same global layout.

Confirmed pairs are merged into groups (union-find). The group ids are used to
  * make a validation split in which no group straddles train and val, and
  * split the official test set into "clean" (no copy in train) and
    "contaminated" subsets, so a trained model can be scored on both.

With --external-index, the same check is run between an external dataset and
BRISC train (overlap there would also inflate cross-dataset results).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .hashing import fingerprint_frame, hamming_matrix, hex_to_bytes, ncc


class _UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def find_pairs(fps: pd.DataFrame, thumbs: np.ndarray, max_hamming: int = 6, min_ncc: float = 0.97,
               chunk: int = 512) -> pd.DataFrame:
    """All confirmed duplicate pairs (i < j) among the rows of `fps`."""
    n = len(fps)
    ph, dh = hex_to_bytes(fps.phash), hex_to_bytes(fps.dhash)
    pix = fps.pixel_md5.to_numpy()
    out = []
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        dp = hamming_matrix(ph[s:e], ph)
        dd = hamming_matrix(dh[s:e], dh)
        cand = np.argwhere((dp <= max_hamming) & (dd <= max_hamming))
        for r, j in cand:
            i = s + int(r)
            j = int(j)
            if j <= i:
                continue
            exact = pix[i] == pix[j]
            score = 1.0 if exact else ncc(thumbs[i], thumbs[j])
            if exact or score >= min_ncc:
                out.append((i, j, int(dp[r, j]), int(dd[r, j]), round(score, 4), bool(exact)))
    return pd.DataFrame(out, columns=["i", "j", "phash_d", "dhash_d", "ncc", "exact"])


def run_audit(index: pd.DataFrame, out_dir: str | Path, external: pd.DataFrame | None = None,
              max_hamming: int = 6, min_ncc: float = 0.97, cache_dir: str | Path | None = None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir) if cache_dir else out_dir / "cache"

    items = index[["id", "image_path", "split", "class_name"]].copy()
    items["dataset"] = "brisc"
    if external is not None:
        ext = external[["id", "image_path", "split", "class_name"]].copy()
        ext["dataset"] = "external"
        items = pd.concat([items, ext], ignore_index=True)

    fps, thumbs = fingerprint_frame(list(items.image_path), cache=cache_dir / "audit_fingerprints.npz")
    pairs = find_pairs(fps, thumbs, max_hamming=max_hamming, min_ncc=min_ncc)

    uf = _UnionFind(len(items))
    for i, j in zip(pairs.i, pairs.j):
        uf.union(int(i), int(j))
    items["group"] = [uf.find(k) for k in range(len(items))]

    # annotate pairs
    for side in ("i", "j"):
        for col in ("dataset", "split", "class_name", "image_path"):
            pairs[f"{col}_{side}"] = items[col].to_numpy()[pairs[side].to_numpy()] if len(pairs) else []
    pairs["label_conflict"] = pairs.class_name_i != pairs.class_name_j if len(pairs) else []
    pairs.to_csv(out_dir / "duplicate_pairs.csv", index=False)

    is_b = items.dataset == "brisc"
    train_groups = set(items.loc[is_b & (items.split == "train"), "group"])
    exact_partners = {}
    for i, j, ex in zip(pairs.i, pairs.j, pairs.exact):
        if ex:
            exact_partners.setdefault(int(i), set()).add(int(j))
            exact_partners.setdefault(int(j), set()).add(int(i))
    train_pos = set(np.flatnonzero((is_b & (items.split == "train")).to_numpy()))

    test_mask = (is_b & (items.split == "test")).to_numpy()
    contaminated = np.array([g in train_groups for g in items.group]) & test_mask
    exact_in_train = np.array([bool(exact_partners.get(k, set()) & train_pos) for k in range(len(items))]) & test_mask
    items["test_has_copy_in_train"] = contaminated
    items["test_has_exact_copy_in_train"] = exact_in_train

    b = items[is_b].copy()
    b[["id", "group", "test_has_copy_in_train", "test_has_exact_copy_in_train"]].to_csv(
        out_dir / "brisc_groups.csv", index=False)

    tr = b[b.split == "train"]
    te = b[b.split == "test"]
    cross = pairs[(pairs.dataset_i == "brisc") & (pairs.dataset_j == "brisc") & (pairs.split_i != pairs.split_j)] if len(pairs) else pairs
    summary = {
        "thresholds": {"max_hamming_bits": max_hamming, "min_ncc": min_ncc},
        "brisc_train_images": int(len(tr)),
        "brisc_test_images": int(len(te)),
        "test_with_near_or_exact_copy_in_train": int(te.test_has_copy_in_train.sum()),
        "test_with_exact_copy_in_train": int(te.test_has_exact_copy_in_train.sum()),
        "pct_test_with_copy_in_train": round(100 * te.test_has_copy_in_train.mean(), 2) if len(te) else 0.0,
        "test_contaminated_by_class": te[te.test_has_copy_in_train].class_name.value_counts().to_dict(),
        "test_exact_copies_by_class": te[te.test_has_exact_copy_in_train].class_name.value_counts().to_dict(),
        "train_test_pairs": int(len(cross)),
        "train_test_pairs_with_label_conflict": int(cross.label_conflict.sum()) if len(cross) else 0,
        "train_images_in_duplicate_groups": int(tr.group.duplicated(keep=False).sum()),
        "ncc_sensitivity_pct_test_contaminated": _sensitivity(items, pairs, test_mask, is_b.to_numpy(), min_ncc),
    }
    if external is not None:
        ext_mask = (items.dataset == "external").to_numpy()
        ext_groups_with_train = np.array([g in train_groups for g in items.group]) & ext_mask
        items.loc[ext_mask, ["id", "group"]].assign(
            has_copy_in_brisc_train=ext_groups_with_train[ext_mask]
        ).to_csv(out_dir / "external_groups.csv", index=False)
        summary["external_images"] = int(ext_mask.sum())
        summary["external_with_copy_in_brisc_train"] = int(ext_groups_with_train.sum())
        summary["pct_external_with_copy_in_brisc_train"] = round(100 * ext_groups_with_train.sum() / max(1, ext_mask.sum()), 2)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    if len(cross):
        plot_examples(cross, out=out_dir / "train_test_duplicate_examples.png",
                      title="BRISC train/test duplicates (most similar)")
        # The pairs closest to the threshold are the ones most likely to be wrong:
        # look at this figure before trusting the numbers.
        plot_examples(cross, out=out_dir / "borderline_pairs_check_by_eye.png", most_similar=False,
                      title=f"Borderline accepted pairs (NCC just above {min_ncc}): check by eye")
    return summary


def _sensitivity(items: pd.DataFrame, pairs: pd.DataFrame, test_mask: np.ndarray, is_b: np.ndarray,
                 min_ncc: float = 0.97) -> dict:
    """% of test images with a copy in train if we had used a stricter NCC cut-off."""
    res = {}
    if not len(pairs) or not test_mask.any():
        return res
    train_mask = is_b & (items.split == "train").to_numpy()
    for t in sorted({min_ncc, 0.97, 0.98, 0.99, 0.995}):
        keep = pairs[(pairs.ncc >= t) | pairs.exact]
        uf = _UnionFind(len(items))
        for i, j in zip(keep.i, keep.j):
            uf.union(int(i), int(j))
        g = np.array([uf.find(k) for k in range(len(items))])
        tg = set(g[train_mask])
        res[str(t)] = round(100 * float(np.mean([x in tg for x in g[test_mask]])), 2)
    return res


def plot_examples(cross: pd.DataFrame, out: str | Path = "examples.png", n: int = 8, most_similar: bool = True,
                  title: str = "") -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ex = cross[~cross.exact].sort_values("ncc", ascending=not most_similar).head(n)
    if ex.empty:
        ex = cross.head(n)
    fig, axes = plt.subplots(len(ex), 2, figsize=(5, 2.4 * len(ex)), squeeze=False)
    for r, (_, p) in enumerate(ex.iterrows()):
        for c, side in enumerate(("i", "j")):
            img = cv2.imread(p[f"image_path_{side}"], cv2.IMREAD_GRAYSCALE)
            axes[r, c].imshow(img, cmap="gray")
            axes[r, c].set_title(f"{p[f'split_{side}']} · {p[f'class_name_{side}']}", fontsize=8)
            axes[r, c].axis("off")
        axes[r, 0].text(-0.05, 0.5, f"NCC {p.ncc:.3f}", transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit BRISC for train/test duplicates.")
    ap.add_argument("--index", default="outputs/index.csv")
    ap.add_argument("--external-index", default=None)
    ap.add_argument("--out", default="outputs/audit")
    ap.add_argument("--max-hamming", type=int, default=6)
    ap.add_argument("--min-ncc", type=float, default=0.97)
    args = ap.parse_args()
    index = pd.read_csv(args.index, keep_default_na=False)
    ext = pd.read_csv(args.external_index, keep_default_na=False) if args.external_index else None
    summary = run_audit(index, args.out, external=ext, max_hamming=args.max_hamming, min_ncc=args.min_ncc,
                        cache_dir=Path(args.index).parent / "cache")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
