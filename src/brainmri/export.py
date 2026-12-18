"""Export a slim checkpoint for the demo app (fp16 weights + config + calibration temperature).

    python -m brainmri.export --run runs/multitask --out app/model.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="app/model.pt")
    args = ap.parse_args()
    run = Path(args.run)
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    temp = 1.0
    m = run / "eval" / "metrics.json"
    if m.exists():
        temp = json.loads(m.read_text()).get("temperature", 1.0)
    slim = {
        "model": {k: (v.half() if v.is_floating_point() else v) for k, v in ckpt["model"].items()},
        "config": ckpt["config"],
        "epoch": ckpt["epoch"],
        "temperature": temp,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, args.out)
    print(f"Saved {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB, temperature={temp:.3f})")


if __name__ == "__main__":
    main()
