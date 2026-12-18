"""Train one model (multi-task, classification-only or segmentation-only).

    python -m brainmri.train --config configs/multitask.yaml --data-root /path/to/brisc2025 \
        --audit-dir outputs/audit --out runs/multitask
"""
from __future__ import annotations

import argparse
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import MRIDataset, build_transforms, make_val_split
from .indexing import build_index
from .inference import predict
from .losses import MultiTaskLoss
from .metrics import cls_summary, seg_summary, softmax
from .model import build_model
from .utils import amp_ctx, load_config, pick_device, seed_everything, write_json


def load_or_build_index(index_path: str | Path, data_root: str | None) -> pd.DataFrame:
    index_path = Path(index_path)
    if index_path.exists():
        return pd.read_csv(index_path, keep_default_na=False)
    if not data_root:
        raise SystemExit(f"{index_path} not found; pass --data-root to build it.")
    df, summary = build_index(data_root, cache_dir=index_path.parent / "cache")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(index_path, index=False)
    write_json(summary, index_path.with_suffix(".summary.json"))
    return df


def load_groups(audit_dir: str | None) -> pd.Series | None:
    if not audit_dir:
        return None
    f = Path(audit_dir) / "brisc_groups.csv"
    if not f.exists():
        print(f"[warn] {f} not found: validation split will not be duplicate-aware.")
        return None
    g = pd.read_csv(f)
    return g.set_index("id")["group"]


def task_rows(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep only rows that can supervise at least one active task."""
    keep = np.zeros(len(df), dtype=bool)
    if cfg["w_cls"] > 0:
        keep |= df.label.to_numpy() >= 0
    if cfg["w_seg"] > 0:
        keep |= df.has_mask.to_numpy() > 0
    return df[keep]


def val_score(cls_m: dict, seg_m: dict, cfg: dict) -> float:
    parts = []
    if cfg["w_cls"] > 0 and "macro_f1" in cls_m:
        parts.append(cls_m["macro_f1"])
    if cfg["w_seg"] > 0 and "dice" in seg_m:
        parts.append(seg_m["dice"])
    return float(np.mean(parts)) if parts else float("nan")


def train(cfg: dict, index: pd.DataFrame, groups: pd.Series | None, out: Path, device: str,
          max_batches: int | None = None) -> dict:
    seed_everything(cfg["seed"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    train_all = index[index.split == "train"]
    tr_df, va_df = make_val_split(train_all, groups, cfg["val_frac"], cfg["seed"])
    tr_df, va_df = task_rows(tr_df, cfg), task_rows(va_df, cfg)
    va_df[["id"]].to_csv(out / "val_ids.csv", index=False)
    print(f"train={len(tr_df)} val={len(va_df)} (classes train: {tr_df.class_name.value_counts().to_dict()})")

    pin = device.startswith("cuda")
    tr_dl = DataLoader(MRIDataset(tr_df, build_transforms(cfg["img_size"], True)), batch_size=cfg["batch_size"],
                       shuffle=True, num_workers=cfg["num_workers"], pin_memory=pin, drop_last=True,
                       persistent_workers=cfg["num_workers"] > 0)
    va_dl = DataLoader(MRIDataset(va_df, build_transforms(cfg["img_size"], False)), batch_size=cfg["batch_size"],
                       shuffle=False, num_workers=cfg["num_workers"], pin_memory=pin)

    model = build_model(cfg, pretrained=cfg.get("encoder_weights") is not None).to(device)
    loss_fn = MultiTaskLoss(cfg["w_seg"], cfg["w_cls"], cfg.get("label_smoothing", 0.0))
    enc = [p for n, p in model.named_parameters() if ".encoder." in f".{n}"]
    rest = [p for n, p in model.named_parameters() if ".encoder." not in f".{n}"]
    opt = torch.optim.AdamW([{"params": enc, "lr": cfg["lr"] * cfg.get("encoder_lr_mult", 1.0)},
                             {"params": rest, "lr": cfg["lr"]}], weight_decay=cfg["weight_decay"])
    steps_per_epoch = len(tr_dl) if max_batches is None else min(len(tr_dl), max_batches)
    total = max(1, cfg["epochs"] * steps_per_epoch)
    warm = min(cfg.get("warmup_steps", 300), total // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda") and cfg.get("amp", True))

    best, bad, history = -1.0, 0, []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        t0, run, parts = time.time(), 0.0, {"seg": 0.0, "cls": 0.0}
        pbar = tqdm(tr_dl, desc=f"epoch {epoch}", leave=False)
        n = 0
        for b, batch in enumerate(pbar):
            if max_batches is not None and b >= max_batches:
                break
            x = batch["image"].to(device, non_blocking=True)
            m, y, hm = (batch[k].to(device, non_blocking=True) for k in ("mask", "label", "has_mask"))
            with amp_ctx(device, cfg.get("amp", True)):
                seg, cls = model(x)
            loss, lp = loss_fn(seg.float(), cls.float(), m, y, hm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            with warnings.catch_warnings():  # harmless: AMP may skip the very first optimizer step
                warnings.simplefilter("ignore", UserWarning)
                sched.step()
            run += float(loss.detach())
            for k in parts:
                parts[k] += lp[k]
            n += 1
            pbar.set_postfix(loss=f"{run / n:.3f}")

        p = predict(model, va_dl, device, max_batches=max_batches)
        cls_m = cls_summary(softmax(p["logits"]), p["label"], n_boot=0) if cfg["w_cls"] > 0 else {}
        seg_m = seg_summary(p["dice"], p["iou"], p["pred_area"], p["target_empty"], p["has_mask"], n_boot=0) \
            if cfg["w_seg"] > 0 else {}
        score = val_score(cls_m, seg_m, cfg)
        row = {"epoch": epoch, "train_loss": run / max(1, n), "train_seg": parts["seg"] / max(1, n),
               "train_cls": parts["cls"] / max(1, n), "val_acc": cls_m.get("accuracy"),
               "val_macro_f1": cls_m.get("macro_f1"), "val_dice": seg_m.get("dice"),
               "val_false_detect": seg_m.get("false_detection_rate_on_no_tumour"), "val_score": score,
               "lr": opt.param_groups[-1]["lr"], "sec": round(time.time() - t0, 1)}
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if v is not None))

        if (not np.isnan(score) and score > best) or not (out / "best.pt").exists():
            best = score if not np.isnan(score) else best
            bad = 0
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val": row}, out / "best.pt")
            np.savez(out / "val_outputs.npz", **p)
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"Early stopping at epoch {epoch} (best val_score={best:.4f})")
                break

    write_json({"best_val_score": best, "epochs_run": len(history)}, out / "train_summary.json")
    return {"best_val_score": best, "history": history}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", default=None, help="BRISC folder (only needed if the index does not exist yet)")
    ap.add_argument("--index", default="outputs/index.csv")
    ap.add_argument("--audit-dir", default=None, help="Folder from brainmri.audit; makes the val split duplicate-aware")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="Random encoder init (offline smoke tests)")
    ap.add_argument("--max-batches", type=int, default=None, help="Cap batches per epoch (smoke tests)")
    args = ap.parse_args()

    cfg = load_config(args.config, {"epochs": args.epochs, "batch_size": args.batch_size, "img_size": args.img_size,
                                    "num_workers": args.num_workers, "seed": args.seed})
    if args.no_pretrained:
        cfg["encoder_weights"] = None
    index = load_or_build_index(args.index, args.data_root)
    train(cfg, index, load_groups(args.audit_dir), Path(args.out), pick_device(args.device), args.max_batches)


if __name__ == "__main__":
    main()
