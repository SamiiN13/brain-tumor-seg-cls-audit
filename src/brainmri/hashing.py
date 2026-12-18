"""Image fingerprints used for linking the two BRISC task folders and for the duplicate audit.

For every image we store:
  * file_md5   - hash of the file bytes (exact copies)
  * pixel_md5  - hash of the decoded grayscale pixels (same image, different container)
  * phash/dhash - 64-bit perceptual hashes (near-duplicates: re-encoded, resized, slightly shifted)
  * a small grayscale thumbnail, used to confirm near-duplicate candidates with
    normalised cross-correlation (perceptual hashes alone over-match on brain MRI,
    because many slices share the same overall layout).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

THUMB = 64


def read_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def _pack(h: imagehash.ImageHash) -> np.ndarray:
    return np.packbits(np.asarray(h.hash, dtype=bool).flatten())  # 8 uint8


def fingerprint(path: str | Path) -> dict:
    path = Path(path)
    raw = path.read_bytes()
    gray = read_gray(path)
    pil = Image.fromarray(gray)
    thumb = cv2.resize(gray, (THUMB, THUMB), interpolation=cv2.INTER_AREA)
    return {
        "file_md5": hashlib.md5(raw).hexdigest(),
        "pixel_md5": hashlib.md5(gray.tobytes() + str(gray.shape).encode()).hexdigest(),
        "phash": _pack(imagehash.phash(pil)).tobytes().hex(),
        "dhash": _pack(imagehash.dhash(pil)).tobytes().hex(),
        "thumb": thumb,
    }


def fingerprint_frame(paths: list[str], cache: str | Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Fingerprint a list of images. Returns (table, thumbnails[n, 64, 64] uint8).

    If `cache` is given (an .npz path), results are reused for paths already present.
    """
    cached: dict[str, tuple[dict, np.ndarray]] = {}
    if cache is not None and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        for row, th in zip(z["rows"], z["thumbs"]):
            cached[row["path"]] = (row, th)

    rows, thumbs = [], []
    for p in tqdm(paths, desc="fingerprinting", leave=False):
        if p in cached:
            row, th = cached[p]
        else:
            fp = fingerprint(p)
            th = fp.pop("thumb")
            row = {"path": p, **fp}
        rows.append(row)
        thumbs.append(th)

    thumbs_arr = np.stack(thumbs).astype(np.uint8) if thumbs else np.zeros((0, THUMB, THUMB), np.uint8)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, rows=np.array(rows, dtype=object), thumbs=thumbs_arr)
    return pd.DataFrame(rows), thumbs_arr


def hex_to_bytes(hex_list) -> np.ndarray:
    """['0f3a...', ...] -> uint8 array [n, 8]."""
    return np.stack([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in hex_list])


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two sets of packed 64-bit hashes. a:[n,8], b:[m,8] -> [n,m]."""
    x = np.bitwise_xor(a[:, None, :], b[None, :, :])
    return _POPCOUNT[x].sum(axis=2, dtype=np.int32)


def ncc(t1: np.ndarray, t2: np.ndarray) -> float:
    """Normalised cross-correlation between two thumbnails, in [-1, 1]."""
    a = t1.astype(np.float32).ravel()
    b = t2.astype(np.float32).ravel()
    a -= a.mean()
    b -= b.mean()
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / den) if den > 0 else 1.0
