"""Combine repeated runs (different seeds) into the numbers a paper would report.

    python -m brainmri.seeds --runs-dir runs --out results

Expects run folders named <config>_s<seed> (e.g. multitask_s42, cls_only_s43), each
evaluated with brainmri.evaluate. Writes results/SEEDS.md and results/seeds.json with:

1. Mean ± SD across seeds of accuracy, macro-F1 and Dice for every config and test set.
2. Multi-task vs classification-only, paired on the same images:
   per-seed accuracy difference with an exact McNemar test, and a paired bootstrap 95% CI
   of the difference in seed-averaged accuracy (image-level resampling).
3. The leakage effect on segmentation: Dice on contaminated test images minus Dice on clean
   test images re-weighted to the contaminated class mix, with a class-stratified bootstrap
   95% CI, per seed and on seed-averaged per-image Dice.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

RUN_RE = re.compile(r"^(?P<cfg>.+)_s(?P<seed>\d+)$")


def find_runs(runs_dir: Path) -> dict[str, dict[int, Path]]:
    runs: dict[str, dict[int, Path]] = {}
    for d in sorted(runs_dir.iterdir()):
        m = RUN_RE.match(d.name)
        if m and (d / "eval" / "metrics.json").exists():
            runs.setdefault(m["cfg"], {})[int(m["seed"])] = d
    return runs


def _pred(run: Path, test_set: str) -> pd.DataFrame | None:
    f = run / "eval" / f"predictions_{test_set}.csv"
    return pd.read_csv(f) if f.exists() else None


# ---------- 1. mean ± sd ----------

def summary_table(runs: dict[str, dict[int, Path]]) -> pd.DataFrame:
    rows = []
    for cfg, seeds in runs.items():
        per_seed = {s: json.loads((r / "eval" / "metrics.json").read_text()) for s, r in seeds.items()}
        sets = sorted({k for m in per_seed.values() for k in m["sets"]})
        for ts in sets:
            vals = {"accuracy": [], "macro_f1": [], "dice": []}
            for m in per_seed.values():
                r = m["sets"].get(ts, {})
                c, sg = r.get("classification", {}), r.get("segmentation", {})
                for k, v in (("accuracy", c.get("accuracy")), ("macro_f1", c.get("macro_f1")), ("dice", sg.get("dice"))):
                    if v is not None:
                        vals[k].append(v)
            row = {"config": cfg, "test_set": ts, "n_seeds": len(per_seed)}
            for k, v in vals.items():
                row[f"{k}_mean"] = float(np.mean(v)) if v else np.nan
                row[f"{k}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# ---------- 2. paired model comparison ----------

def paired_comparison(runs, a: str, b: str, test_set: str, n_boot: int = 2000, seed: int = 0) -> dict | None:
    common = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    if not common:
        return None
    per_seed, corr_a, corr_b = [], [], []
    ids = None
    for s in common:
        pa, pb = _pred(runs[a][s], test_set), _pred(runs[b][s], test_set)
        if pa is None or pb is None:
            continue
        m = pa.merge(pb, on="id", suffixes=("_a", "_b"))
        m = m[m.label_a >= 0].sort_values("id")
        ca = (m.pred_a == m.label_a).to_numpy()
        cb = (m.pred_b == m.label_b).to_numpy()
        n01, n10 = int((~ca & cb).sum()), int((ca & ~cb).sum())  # b right only / a right only
        p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        per_seed.append({"seed": s, "n": int(len(m)), f"acc_{a}": float(ca.mean()), f"acc_{b}": float(cb.mean()),
                         "difference": float(ca.mean() - cb.mean()), f"only_{a}_correct": n10,
                         f"only_{b}_correct": n01, "mcnemar_p": float(p)})
        if ids is None:
            ids = m.id.to_numpy()
        if np.array_equal(ids, m.id.to_numpy()):
            corr_a.append(ca)
            corr_b.append(cb)
    if not per_seed:
        return None
    out = {"test_set": test_set, "a": a, "b": b, "per_seed": per_seed,
           "same_sign_in_seeds": f"{sum(r['difference'] > 0 for r in per_seed)}/{len(per_seed)} favour {a}"}
    if corr_a:
        da = np.mean(corr_a, axis=0) - np.mean(corr_b, axis=0)  # per image, seed-averaged
        rng = np.random.default_rng(seed)
        boots = [da[rng.integers(0, len(da), len(da))].mean() for _ in range(n_boot)]
        out["seed_averaged_difference"] = float(da.mean())
        out["seed_averaged_difference_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    return out


# ---------- 3. leakage effect with CI ----------

def _class_matched(clean: pd.DataFrame, cont: pd.DataFrame) -> float:
    num = den = 0.0
    cont_sum = 0.0
    for c, g in cont.groupby("label"):
        cl = clean[clean.label == c]
        if cl.empty:
            continue
        num += len(g) * cl.dice.mean()
        cont_sum += g.dice.sum()
        den += len(g)
    return (cont_sum - num) / den if den else np.nan


def leakage_effect(clean: pd.DataFrame, cont: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    clean = clean[clean.dice.notna()]
    cont = cont[cont.dice.notna()]
    est = _class_matched(clean, cont)
    rng = np.random.default_rng(seed)
    groups_cl = {c: g for c, g in clean.groupby("label")}
    groups_co = {c: g for c, g in cont.groupby("label")}
    boots = []
    for _ in range(n_boot):
        cl = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31))) for g in groups_cl.values()])
        co = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31))) for g in groups_co.values()])
        boots.append(_class_matched(cl, co))
    return {"difference": float(est), "ci95": [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))],
            "n_contaminated": int(len(cont)), "n_clean": int(len(clean)),
            "raw_difference": float(cont.dice.mean() - clean.dice.mean())}


def _trains_segmentation(run: Path) -> bool:
    """False for runs whose segmentation loss was switched off: their Dice is meaningless."""
    f = run / "config.yaml"
    if not f.exists():
        return True
    import yaml

    return float(yaml.safe_load(f.read_text()).get("w_seg", 1.0)) > 0


def leakage_all(runs, n_boot: int = 2000) -> dict:
    out = {}
    for cfg, seeds in runs.items():
        seeds = {s: r for s, r in seeds.items() if _trains_segmentation(r)}
        per, cleans, conts = [], [], []
        for s, r in sorted(seeds.items()):
            cl, co = _pred(r, "brisc_test_clean"), _pred(r, "brisc_test_contaminated")
            if cl is None or co is None or cl.dice.notna().sum() == 0:
                continue
            per.append({"seed": s, **leakage_effect(cl, co, n_boot)})
            cleans.append(cl.set_index("id")[["label", "dice"]])
            conts.append(co.set_index("id")[["label", "dice"]])
        if not per:
            continue
        res = {"per_seed": per}
        if len(per) > 1:  # average each image's Dice over seeds, then one bootstrap
            avg_cl = _avg(cleans)
            avg_co = _avg(conts)
            res["seed_averaged"] = leakage_effect(avg_cl, avg_co, n_boot)
        out[cfg] = res
    return out


def _avg(frames: list[pd.DataFrame]) -> pd.DataFrame:
    dice = pd.concat([f["dice"] for f in frames], axis=1).mean(axis=1)
    return pd.DataFrame({"id": dice.index, "label": frames[0]["label"].reindex(dice.index).to_numpy(),
                         "dice": dice.to_numpy()})


# ---------- report ----------

def _ms(m, s):
    if m != m:
        return "–"
    return f"{m:.3f}" if s != s else f"{m:.3f} ± {s:.3f}"


def to_markdown(tab: pd.DataFrame, comps: list[dict], leak: dict) -> str:
    L = ["# Results across seeds", "", "_Generated by `python -m brainmri.seeds`._", "",
         "## Mean ± SD across seeds", "", "| config | test set | seeds | accuracy | macro-F1 | Dice |", "|---|---|---|---|---|---|"]
    order = ["brisc_test", "brisc_test_clean", "brisc_test_contaminated"]
    tab = tab.assign(_o=tab.test_set.map(lambda s: order.index(s) if s in order else 9)).sort_values(["config", "_o", "test_set"])
    for _, r in tab.iterrows():
        L.append(f"| {r.config} | {r.test_set} | {r.n_seeds} | {_ms(r.accuracy_mean, r.accuracy_sd)} | "
                 f"{_ms(r.macro_f1_mean, r.macro_f1_sd)} | {_ms(r.dice_mean, r.dice_sd)} |")
    for c in comps:
        if not c:
            continue
        L += ["", f"## {c['a']} vs {c['b']} on `{c['test_set']}` (paired, same images)", "",
              f"| seed | n | acc {c['a']} | acc {c['b']} | difference | only {c['a']} right | only {c['b']} right | McNemar p |",
              "|---|---|---|---|---|---|---|---|"]
        for r in c["per_seed"]:
            L.append(f"| {r['seed']} | {r['n']} | {r['acc_' + c['a']]:.3f} | {r['acc_' + c['b']]:.3f} | {r['difference']:+.3f} | "
                     f"{r['only_' + c['a'] + '_correct']} | {r['only_' + c['b'] + '_correct']} | {r['mcnemar_p']:.3g} |")
        if "seed_averaged_difference" in c:
            lo, hi = c["seed_averaged_difference_ci95"]
            L += ["", f"Seed-averaged difference: **{c['seed_averaged_difference']:+.3f}** (95% CI {lo:+.3f} to {hi:+.3f}); "
                      f"{c['same_sign_in_seeds']}."]
    if leak:
        L += ["", "## Leakage effect on segmentation (class-matched)", "",
              "Dice on contaminated test images minus Dice on clean test images re-weighted to the same class mix.",
              "", "| config | seed | raw difference | class-matched difference (95% CI) | n contaminated |", "|---|---|---|---|---|"]
        for cfg, res in leak.items():
            for r in res["per_seed"]:
                L.append(f"| {cfg} | {r['seed']} | {r['raw_difference']:+.3f} | {r['difference']:+.3f} "
                         f"({r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f}) | {r['n_contaminated']} |")
            if "seed_averaged" in res:
                r = res["seed_averaged"]
                L.append(f"| {cfg} | **seed-averaged** | {r['raw_difference']:+.3f} | **{r['difference']:+.3f}** "
                         f"({r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f}) | {r['n_contaminated']} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--compare", nargs=2, default=["multitask", "cls_only"])
    ap.add_argument("--sets", nargs="+", default=["bdneuro_no_overlap", "brisc_test_clean"])
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    runs = find_runs(Path(args.runs_dir))
    if not runs:
        raise SystemExit(f"No evaluated runs named <config>_s<seed> in {args.runs_dir}")
    print({k: sorted(v) for k, v in runs.items()})
    tab = summary_table(runs)
    comps = [paired_comparison(runs, *args.compare, ts, args.n_boot) for ts in args.sets]
    leak = leakage_all(runs, args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = to_markdown(tab, comps, leak)
    (out / "SEEDS.md").write_text(md)
    (out / "seeds.json").write_text(json.dumps({"summary": tab.to_dict("records"), "comparisons": comps,
                                                "leakage": leak}, indent=2, default=float))
    print(md)


if __name__ == "__main__":
    main()
