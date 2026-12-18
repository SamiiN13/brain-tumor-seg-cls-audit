"""Streamlit demo: upload a brain MRI slice, get the tumour mask and the predicted class.

Local:   streamlit run app/streamlit_app.py
Weights: app/model.pt (from `python -m brainmri.export`), or set HF_REPO_ID to download
         model.pt from a Hugging Face model repo.
Research demo only. Not for diagnosis.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brainmri.constants import CLASSES  # noqa: E402
from brainmri.demo import load_exported, overlay, predict_image  # noqa: E402

LABELS = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary tumour", "no_tumor": "No tumour"}
def _hf_repo_id() -> str:
    """HF model repo with model.pt: Streamlit secret or environment variable HF_REPO_ID."""
    try:
        if "HF_REPO_ID" in st.secrets:
            return str(st.secrets["HF_REPO_ID"])
    except Exception:  # no secrets file locally
        pass
    return os.environ.get("HF_REPO_ID", "")


@st.cache_resource
def load_model():
    path = ROOT / "app" / "model.pt"
    repo = _hf_repo_id()
    if not path.exists() and repo:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo, "model.pt"))
    if not path.exists():
        st.error("No model found. Put model.pt in app/ or set the HF_REPO_ID secret (Hugging Face repo holding model.pt).")
        st.stop()
    return load_exported(path)


st.set_page_config(page_title="Brain tumour MRI: segmentation + classification", layout="wide")
st.title("Brain tumour MRI: segmentation + classification")
st.caption("Multi-task U-Net (ResNet-34 encoder) trained on BRISC 2025. Research demo, not a medical device.")

model, cfg, temp = load_model()
with st.sidebar:
    thr = st.slider("Mask threshold", 0.1, 0.9, 0.5, 0.05)
    st.markdown("Training run: `{}` · image size {} · temperature {:.2f}".format(cfg.get("name"), cfg["img_size"], temp))

up = st.file_uploader("Upload a T1 contrast-enhanced MRI slice (jpg/png)", type=["jpg", "jpeg", "png"])
if up is None:
    st.info("Upload an image to start.")
    st.stop()

gray = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
if gray is None:
    st.error("Could not read that file as an image.")
    st.stop()

probs, prob_map = predict_image(model, cfg, temp, gray)
mask = (prob_map > thr).astype(np.uint8)
top = int(probs.argmax())

c1, c2, c3 = st.columns([1, 1, 0.8])
c1.image(gray, caption="Input", width="stretch", clamp=True)
c2.image(overlay(gray, mask), caption="Predicted tumour region", width="stretch")
with c3:
    st.subheader(LABELS[CLASSES[top]])
    st.write(f"Confidence: **{probs[top]:.1%}**")
    for i in np.argsort(-probs):
        st.progress(float(probs[i]), text=f"{LABELS[CLASSES[i]]}: {probs[i]:.1%}")
    st.write(f"Predicted tumour area: {100 * mask.mean():.2f}% of the slice")
    if CLASSES[top] == "no_tumor" and mask.sum() > 0.001 * mask.size:
        st.warning("The class head says no tumour but the mask head found a region. Treat this result as uncertain.")
    elif CLASSES[top] != "no_tumor" and mask.sum() == 0:
        st.warning("The class head found a tumour but the mask head found no region. Treat this result as uncertain.")
