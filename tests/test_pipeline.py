"""End-to-end check on a tiny synthetic BRISC-like dataset (CPU, ~1 minute).

    pytest -q
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from make_synthetic import make  # noqa: E402

from brainmri.audit import run_audit  # noqa: E402
from brainmri.constants import normalise_class_name  # noqa: E402
from brainmri.external import index_folder_dataset  # noqa: E402
from brainmri.indexing import build_index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ws")
    info = make(tmp / "data")
    df, summary = build_index(info["brisc"], cache_dir=tmp / "outputs" / "cache")
    df.to_csv(tmp / "outputs" / "index.csv", index=False)
    ext = index_folder_dataset(info["external"], "ext")
    ext.to_csv(tmp / "outputs" / "ext_index.csv", index=False)
    audit = run_audit(df, tmp / "outputs" / "audit", external=ext, cache_dir=tmp / "outputs" / "cache")
    return {"tmp": tmp, "info": info, "df": df, "summary": summary, "ext": ext, "audit": audit}


def test_class_names():
    assert normalise_class_name("No Tumor") == "no_tumor"
    assert normalise_class_name("notumor") == "no_tumor"
    assert normalise_class_name("Pituitary_Tumor") == "pituitary"
    assert normalise_class_name("axial") is None


def test_every_mask_is_linked_despite_different_filenames(ws):
    s = ws["summary"]
    assert s["segmentation_images"] == ws["info"]["n_seg"]
    assert s["unlinked_segmentation_images"] == 0
    assert s["linked_by_pixels"] > 0 and s["linked_by_near_duplicate"] > 0
    df = ws["df"]
    tumour = df[(df.class_name != "no_tumor") & (df.source != "seg")]
    # only the planted leak copies (made after the seg folder) lack a mask
    assert (tumour.mask_path == "").sum() <= ws["info"]["n_planted"]
    assert (tumour[tumour.mask_path == ""].has_mask == 0).all()
    assert (df[df.class_name == "no_tumor"].has_mask == 1).all()  # empty mask is known


def test_audit_finds_planted_leakage(ws):
    a = ws["audit"]
    assert a["test_with_near_or_exact_copy_in_train"] == ws["info"]["n_planted"]
    assert a["train_test_pairs_with_label_conflict"] == 0
    assert a["external_with_copy_in_brisc_train"] == ws["info"]["n_external_overlap"]


def test_external_index(ws):
    ext = ws["ext"]
    assert set(ext.class_name) == {"glioma", "meningioma", "pituitary", "no_tumor"}
    assert set(ext.split) == {"train", "test"}


def _run(args, cwd):
    r = subprocess.run([sys.executable, "-m", *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


@pytest.mark.parametrize("cfg", ["multitask", "cls_only", "seg_only"])
def test_train_and_evaluate(ws, cfg):
    tmp = ws["tmp"]
    run = tmp / "runs" / cfg
    common = ["--index", str(tmp / "outputs" / "index.csv")]
    _run(["brainmri.train", "--config", str(ROOT / "configs" / f"{cfg}.yaml"), *common,
          "--audit-dir", str(tmp / "outputs" / "audit"), "--out", str(run), "--no-pretrained",
          "--epochs", "2", "--batch-size", "4", "--img-size", "64", "--num-workers", "0", "--device", "cpu"], tmp)
    assert (run / "best.pt").exists()
    _run(["brainmri.evaluate", "--run", str(run), *common, "--audit-dir", str(tmp / "outputs" / "audit"),
          "--external", f"ext={tmp / 'outputs' / 'ext_index.csv'}",
          "--external-groups", str(tmp / "outputs" / "audit" / "external_groups.csv"),
          "--device", "cpu", "--n-boot", "50"], tmp)
    m = json.loads((run / "eval" / "metrics.json").read_text())
    assert "brisc_test_clean" in m["sets"] and "brisc_test_contaminated" in m["sets"]
    n_cont = m["sets"]["brisc_test_contaminated"]["n_images"]
    # seg_only is scored only on images with a known mask, so planted tumour copies drop out
    assert n_cont == ws["info"]["n_planted"] if cfg != "seg_only" else 0 < n_cont <= ws["info"]["n_planted"]
    if cfg != "seg_only":
        assert "ext" in m["sets"] and "ext_no_overlap" in m["sets"]
        assert m["sets"]["ext"]["n_images"] - m["sets"]["ext_no_overlap"]["n_images"] == 2
    if cfg != "cls_only":
        assert "dice" in m["sets"]["brisc_test"]["segmentation"]


def test_report(ws):
    tmp = ws["tmp"]
    runs = [str(tmp / "runs" / c) for c in ("multitask", "cls_only", "seg_only")]
    _run(["brainmri.report", "--runs", *runs, "--audit-dir", str(tmp / "outputs" / "audit"),
          "--out", str(tmp / "results")], tmp)
    text = (tmp / "results" / "RESULTS.md").read_text()
    assert "Duplicate audit" in text and "multitask" in text


def test_export_and_demo_inference(ws):
    import cv2
    import numpy as np

    from brainmri.demo import load_exported, overlay, predict_image

    tmp = ws["tmp"]
    _run(["brainmri.export", "--run", str(tmp / "runs" / "multitask"), "--out", str(tmp / "model.pt")], tmp)
    model, cfg, temp = load_exported(tmp / "model.pt")
    img_path = ws["df"].image_path.iloc[0]
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    probs, prob_map = predict_image(model, cfg, temp, gray)
    assert probs.shape == (4,) and abs(probs.sum() - 1) < 1e-4
    assert prob_map.shape == gray.shape
    ov = overlay(gray, (prob_map > 0.5).astype(np.uint8))
    assert ov.shape == (*gray.shape, 3)


def test_mask_binarisation_handles_0_1_and_0_255():
    import numpy as np

    from brainmri.data import binarise_mask

    m255 = np.array([[0, 255], [128, 10]], np.uint8)
    m01 = np.array([[0, 1], [1, 0]], np.uint8)
    assert binarise_mask(m255).tolist() == [[0, 1], [1, 0]]
    assert binarise_mask(m01).tolist() == [[0, 1], [1, 0]]
