"""Streamlit front end: drop in a chest X-ray, get a verdict + heat map."""
import io
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from dataset import prepare_pil
from gradcam import grad_cam, overlay
from model import load_checkpoint

CKPT = "outputs/model.pt"

st.set_page_config(page_title="Pneumonia X-ray Screening", page_icon="🫁", layout="wide")


@st.cache_resource
def get_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ckpt = load_checkpoint(path, device)
    return net, ckpt, device


st.title("🫁 Pneumonia Detection from Chest X-rays")
st.caption("Research and education only — not a medical device, and not a substitute for a radiologist.")

if not Path(CKPT).exists():
    st.error(f"No trained model at `{CKPT}`. Run `python train.py` first.")
    st.stop()

net, ckpt, device = get_model(CKPT)
default_thr = float(ckpt.get("threshold", 0.5))

with st.sidebar:
    st.subheader("Model")
    st.write(f"backbone: `{ckpt['arch']}`")
    st.write(f"device: `{device.type}`")
    vm = ckpt.get("val_metrics", {})
    if vm:
        st.metric("Validation AUC", f"{vm.get('auc', float('nan')):.4f}")
        st.write(f"sensitivity {vm.get('sensitivity', 0):.3f} · specificity {vm.get('specificity', 0):.3f}")
    thr = st.slider("Decision threshold", 0.05, 0.95, default_thr, 0.01,
                    help="Lower = catches more pneumonia, more false alarms. "
                         "Higher = fewer false alarms, more missed cases.")
    show_cam = st.checkbox("Show Grad-CAM heat map", value=True)

files = st.file_uploader("Upload chest X-ray image(s)", type=["jpg", "jpeg", "png", "bmp"],
                         accept_multiple_files=True)

for f in files or []:
    img = Image.open(io.BytesIO(f.read()))
    x = prepare_pil(img)
    cam, prob = grad_cam(net, ckpt["arch"], x, device)
    pneumonia = prob >= thr

    st.divider()
    c1, c2, c3 = st.columns([1, 1, 1.1])
    with c1:
        st.image(img, caption=f.name, use_container_width=True)
    with c2:
        if show_cam:
            st.image(overlay(x, cam), caption="Grad-CAM — regions driving the score",
                     use_container_width=True)
    with c3:
        if pneumonia:
            st.error(f"### PNEUMONIA\nprobability **{prob:.1%}**")
        else:
            st.success(f"### NORMAL\nprobability of pneumonia **{prob:.1%}**")
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption(f"threshold {thr:.2f} · margin {abs(prob - thr):.1%}")
        if abs(prob - thr) < 0.10:
            st.warning("Borderline — this one is close to the decision boundary.")
