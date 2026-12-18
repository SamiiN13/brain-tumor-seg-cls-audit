"""Evaluate a trained run on every test set we have.

    python -m brainmri.evaluate --run runs/multitask --audit-dir outputs/audit \
        --external bdneuro=outputs/bdneuro_index.csv

Test sets:
  brisc_test               official BRISC test split (all images)
  brisc_test_clean         test images with NO exact/near copy in BRISC train (needs --audit-dir)
  brisc_test_contaminated  test images that DO have a copy in train          (needs --audit-dir)
  <name>                   each external dataset (classification only; e.g. BDNeuro-MRI)
                           restricted to its test split if it has one, else all images.
                           With --external-groups, images with a copy in BRISC train are dropped.

Classification probabilities are calibrated with a temperature fitted on the
run's own validation split (never on test). Writes metrics.json, metrics.md,
per-image predictions and figures to <run>/eval/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from .constants import CLASSES
from .data import MRIDataset, build_transforms
from .inference import predict
from .metrics import cls_summary, fit_temperature, seg_summary, softmax
from .model import load_checkpoint
from .plots import plot_confusion, plot_overlays, plot_reliability
from .utils import pick_device, write_json


def _eval_set(name, df, model, cfg, device, temp, out, tta, n_boot):
    dl = DataLoader(MRIDataset(df, build_transforms(cfg["img_size"], False)), batch_size=cfg["batch_size"],
                    shuffle=False, num_workers=cfg.get("num_workers", 2))
    p = predict(model, dl, device, tta=tta)
    probs = softmax(p["logits"], temp)
    res = {"n_images": int(len(df))}
    if cfg["w_cls"] > 0:
        res["classification"] = cls_summary(probs, p["label"], n_boot=n_boot)
        res["classification_uncalibrated_ece"] = cls_summary(softmax(p["logits"]), p["label"], n_boot=0).get("ece")
    if cfg["w_seg"] > 0 and p["has_mask"].sum() > 0:
        res["segmentation"] = seg_summary(p["dice"], p["iou"], p["pred_area"], p["target_empty"], p["has_mask"],
                                          n_boot=n_boot)

    res["per_class"] = per_class(p, probs, has_cls=cfg["w_cls"] > 0, has_seg=cfg["w_seg"] > 0)
    pred = pd.DataFrame({"id": p["id"], "label": p["label"], "pred": probs.argmax(1),
                         **{f"p_{c}": probs[:, i] for i, c in enumerate(CLASSES)},
                         "dice": p["dice"], "iou": p["iou"], "pred_area": p["pred_area"]})
    pred.to_csv(out / f"predictions_{name}.csv", index=False)
    if "classification" in res:
        plot_confusion(np.array(res["classification"]["confusion"]), out / f"confusion_{name}.png", title=name)
        plot_reliability(probs[p["label"] >= 0], p["label"][p["label"] >= 0], out / f"reliability_{name}.png",
                         title=name)
    return res, pred


def per_class(p: dict, probs: np.ndarray, has_cls: bool = True, has_seg: bool = True) -> dict:
    """Accuracy and Dice for each true class (needed to compare subsets with different class mixes)."""
    out = {}
    pred = probs.argmax(1)
    for c, name in enumerate(CLASSES):
        m = p["label"] == c
        if not m.any():
            continue
        d = p["dice"][m]
        d = d[~np.isnan(d)]
        # a head that was not trained gives meaningless numbers: leave them out
        out[name] = {"n": int(m.sum()),
                     "accuracy": float((pred[m] == c).mean()) if has_cls else None,
                     "dice": float(d.mean()) if (has_seg and len(d)) else None}
    return out


def class_matched_dice(clean: dict, cont: dict) -> dict | None:
    """Clean-subset Dice re-weighted to the contaminated subset's class mix.

    If leakage did not matter, the contaminated Dice should be close to this number.
    """
    num = den = 0.0
    for name, c in cont.items():
        if c.get("dice") is None or clean.get(name, {}).get("dice") is None:
            continue
        num += c["n"] * clean[name]["dice"]
        den += c["n"]
    if den == 0:
        return None
    cont_d = sum(c["n"] * c["dice"] for c in cont.values() if c.get("dice") is not None) / den
    return {"contaminated_dice": cont_d, "clean_dice_reweighted_to_same_class_mix": num / den,
            "difference": cont_d - num / den}


def to_markdown(metrics: dict, run_name: str) -> str:
    lines = [f"## {run_name}", "",
             "| test set | n | accuracy | macro-F1 | tumour sens. | tumour spec. | ECE | Dice | IoU | false tumour on no-tumour |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def f(x, ci=None):
        if x is None:
            return "–"
        s = f"{x:.3f}"
        if ci and not any(np.isnan(ci)):
            s += f" [{ci[0]:.3f}–{ci[1]:.3f}]"
        return s

    for name, r in metrics["sets"].items():
        c, s = r.get("classification", {}), r.get("segmentation", {})
        td = c.get("tumour_detection", {})
        lines.append(" | ".join([
            f"| {name}", str(r["n_images"]), f(c.get("accuracy"), c.get("accuracy_ci95")),
            f(c.get("macro_f1"), c.get("macro_f1_ci95")), f(td.get("sensitivity")), f(td.get("specificity")),
            f(c.get("ece")), f(s.get("dice"), s.get("dice_ci95")), f(s.get("iou")),
            f(s.get("false_detection_rate_on_no_tumour")) + " |"]))
    lines += ["", f"Temperature fitted on validation: {metrics['temperature']:.3f}. "
                  "Brackets: 95% bootstrap CI.", "", "**Per class** (accuracy / Dice):", "",
              "| test set | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for name, r in metrics["sets"].items():
        pc = r.get("per_class", {})
        cells = []
        for c in CLASSES:
            if c not in pc:
                cells.append("–")
                continue
            acc = f"{pc[c]['accuracy']:.3f}" if pc[c].get("accuracy") is not None else "–"
            dice = f"{pc[c]['dice']:.3f}" if pc[c].get("dice") is not None else "–"
            cells.append(f"{acc} / {dice} (n={pc[c]['n']})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    cm = metrics.get("class_matched_leakage_check")
    if cm:
        lines += ["", f"**Leakage check, same class mix:** contaminated Dice {cm['contaminated_dice']:.3f} vs "
                      f"clean Dice re-weighted to the contaminated class mix {cm['clean_dice_reweighted_to_same_class_mix']:.3f} "
                      f"(difference {cm['difference']:+.3f})."]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--index", default="outputs/index.csv")
    ap.add_argument("--audit-dir", default=None)
    ap.add_argument("--external", action="append", default=[], help="name=path/to/index.csv (repeatable)")
    ap.add_argument("--external-groups", default=None,
                    help="external_groups.csv from the audit; drops external images that also occur in BRISC train")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    run = Path(args.run)
    out = run / "eval"
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    model, ckpt = load_checkpoint(str(run / "best.pt"), device)
    cfg = ckpt["config"]

    temp = 1.0
    vo = run / "val_outputs.npz"
    if vo.exists() and cfg["w_cls"] > 0:
        v = np.load(vo)
        temp = fit_temperature(v["logits"], v["label"])

    index = pd.read_csv(args.index, keep_default_na=False)
    test = index[index.split == "test"]
    if cfg["w_cls"] == 0:
        test = test[test.has_mask > 0]
    sets: dict[str, pd.DataFrame] = {"brisc_test": test}
    if args.audit_dir:
        g = pd.read_csv(Path(args.audit_dir) / "brisc_groups.csv").set_index("id")
        flag = test.id.map(g["test_has_copy_in_train"]).fillna(False).astype(bool)
        sets["brisc_test_clean"] = test[~flag.to_numpy()]
        sets["brisc_test_contaminated"] = test[flag.to_numpy()]

    if cfg["w_cls"] > 0:
        drop = None
        if args.external_groups:
            eg = pd.read_csv(args.external_groups)
            drop = set(eg.loc[eg.has_copy_in_brisc_train.astype(bool), "id"])
        for spec in args.external:
            name, path = spec.split("=", 1)
            ext = pd.read_csv(path, keep_default_na=False)
            if (ext.split == "test").any():
                ext = ext[ext.split == "test"]
            ext = ext.assign(mask_path="", has_mask=0)
            sets[name] = ext
            if drop is not None:
                sets[f"{name}_no_overlap"] = ext[~ext.id.isin(drop)]

    metrics = {"run": run.name, "epoch": ckpt["epoch"], "temperature": temp, "tta": args.tta,
               "has_cls": cfg["w_cls"] > 0, "sets": {}}
    for name, df in sets.items():
        if df.empty:
            continue
        print(f"Evaluating {name} ({len(df)} images)")
        metrics["sets"][name], pred = _eval_set(name, df, model, cfg, device, temp, out, args.tta, args.n_boot)
        if name == "brisc_test" and cfg["w_seg"] > 0:
            plot_overlays(model, df, pred, cfg, device, out / "examples_brisc_test.png")

    sm = metrics["sets"]
    if cfg["w_seg"] > 0 and "brisc_test_clean" in sm and "brisc_test_contaminated" in sm:
        metrics["class_matched_leakage_check"] = class_matched_dice(sm["brisc_test_clean"]["per_class"],
                                                                    sm["brisc_test_contaminated"]["per_class"])
    write_json(metrics, out / "metrics.json")
    md = to_markdown(metrics, run.name)
    (out / "metrics.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
