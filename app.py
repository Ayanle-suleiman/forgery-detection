"""Image Forgery and Tampering Detection: Streamlit prototype (Objective 3).

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from features import load_rgb, ela_to_display, noise_to_display  # noqa: E402
from gradcam import overlay_heatmap, draw_box  # noqa: E402
from inference import Detector, forensic_views  # noqa: E402

RUNS = ROOT / "runs"
SAMPLES = ROOT / "sample_images"
IMG_TYPES = ["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"]

st.set_page_config(page_title="Image Forgery Detector", page_icon="🔍", layout="wide")


# ------------------------------------------------------------------ cached helpers

def find_checkpoints() -> list[Path]:
    ckpts = sorted(RUNS.glob("*/best.pt"))
    # real models first, the demo model last
    return sorted(ckpts, key=lambda p: ("demo" in p.parent.name, p.parent.name))


@st.cache_resource(show_spinner="Loading model...")
def get_detector(ckpt_path: str, mtime: float) -> Detector:   # mtime: reload if the file changes
    return Detector(ckpt_path)


@st.cache_data(show_spinner=False, max_entries=16)
def analyse(ckpt_path: str, mtime: float, image_bytes: bytes):
    det = get_detector(ckpt_path, mtime)
    img = load_rgb(io.BytesIO(image_bytes))
    res = det.analyse(img, max_pixels=1600 * 1600)
    views = forensic_views(img)
    return {
        "rgb": np.asarray(img), "prob": res.prob, "cam": res.cam, "box": res.box,
        "n_tiles": res.n_tiles, "seconds": res.seconds,
        "ela": ela_to_display(views["ela"]), "noise": noise_to_display(views["noise"]),
        "edges": views["edges"],
    }


def to_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ sidebar

st.sidebar.title("🔍 Forgery Detector")
ckpts = find_checkpoints()
if not ckpts:
    st.error("No trained model found. Put a `best.pt` file in `runs/<name>/` (see README).")
    st.stop()

choice = st.sidebar.selectbox("Model", ckpts, format_func=lambda p: p.parent.name)
mtime = choice.stat().st_mtime
try:
    det = get_detector(str(choice), mtime)
except Exception as e:  # broken or incompatible file
    st.error(f"Could not load {choice}: {e}")
    st.stop()

cfg = det.config
st.sidebar.markdown(
    f"**Architecture:** `{cfg['arch']}`  \n**Input:** `{cfg['mode']}`  \n"
    f"**Trained on:** `{Path(str(cfg.get('data', '?'))).name}` ({cfg.get('n_train', '?')} images)"
)
vm = det.val_metrics
if vm:
    auc = vm.get("auc", float("nan"))
    st.sidebar.markdown(
        f"**Validation:** AUC {auc:.3f} · accuracy {vm.get('accuracy', 0):.3f} · F1 {vm.get('f1', 0):.3f}"
    )
if "demo" in choice.parent.name:
    st.sidebar.warning("This is the demo model. It was trained only on a tiny synthetic set "
                       "to test the pipeline. It is NOT accurate on real photos.")

threshold = st.sidebar.slider("Decision threshold (P(tampered) ≥ threshold → tampered)",
                              0.01, 0.99, float(round(det.threshold, 2)), 0.01,
                              help="Default = threshold chosen on validation data when the model was trained.")
show_box = st.sidebar.checkbox("Show suspicious-region box", value=True)
heat_alpha = st.sidebar.slider("Heatmap strength", 0.1, 0.9, 0.45, 0.05)

# ------------------------------------------------------------------ main

st.title("Image Forgery and Tampering Detection")
st.caption("Upload a photo. The CNN checks it for copy-move, splicing or removal edits, "
           "gives a confidence score and highlights where it found suspicious traces.")

source = st.radio("Image source", ["Upload my own", "Use a sample image"], horizontal=True)
image_bytes, image_name = None, None
if source == "Upload my own":
    up = st.file_uploader("Choose an image", type=IMG_TYPES)
    if up is not None:
        image_bytes, image_name = up.getvalue(), up.name
else:
    samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower().lstrip(".") in IMG_TYPES)
    if not samples:
        st.info("No sample images found in sample_images/.")
    else:
        pick = st.selectbox("Sample", samples, format_func=lambda p: p.name)
        image_bytes, image_name = pick.read_bytes(), pick.name

if image_bytes is None:
    st.info("Waiting for an image...")
    st.stop()

try:
    with st.spinner("Analysing at full resolution..."):
        r = analyse(str(choice), mtime, image_bytes)
except Exception as e:
    st.error(f"Could not analyse this image: {e}")
    st.stop()

prob = r["prob"]
tampered = prob >= threshold
confidence = prob if tampered else 1 - prob

c1, c2, c3 = st.columns(3)
c1.metric("Verdict", "⚠️ Tampered" if tampered else "✅ Authentic")
c2.metric("Confidence", f"{confidence:.1%}",
          help="Probability of the shown verdict. It can be below 50% if you move the threshold far from 0.5.")
c3.metric("P(tampered)", f"{prob:.3f}", help=f"Threshold {threshold:.2f}")
st.progress(min(max(prob, 0.0), 1.0), text=f"Probability of tampering: {prob:.1%}")

h, w = r["rgb"].shape[:2]
note = f"{w}×{h} px · analysed at full resolution"
if r["n_tiles"] > 1:
    note += f" in {r['n_tiles']} tiles"
st.caption(f"{image_name} · {note} · {r['seconds']:.2f} s")

overlay = overlay_heatmap(r["rgb"], r["cam"], heat_alpha)
if show_box and tampered and r["box"] is not None:
    overlay = draw_box(overlay, r["box"])

left, right = st.columns(2)
with left:
    st.subheader("Original")
    st.image(r["rgb"])
with right:
    st.subheader("Where the model looked (Grad-CAM)")
    st.image(overlay)
    if tampered and r["box"] is not None:
        x, y, bw, bh = r["box"]
        st.caption(f"Most suspicious region: x={x}, y={y}, {bw}×{bh} px (red box). "
                   "Red/yellow = areas that pushed the score towards 'tampered'.")
    elif not tampered:
        st.caption("Image judged authentic, so no region is marked. "
                   "The heatmap still shows what the model paid most attention to.")
    st.download_button("Download heatmap (PNG)", to_png(overlay),
                       file_name=f"{Path(image_name).stem}_gradcam.png", mime="image/png")

st.subheader("Forensic clues")
t1, t2, t3 = st.tabs(["Error Level Analysis (ELA)", "Noise residual (SRM)", "Edge map"])
with t1:
    st.image(r["ela"])
    st.caption("Re-save the photo as JPEG (quality 90) and show the difference, brightened. "
               "Edited areas often have a different error level from their surroundings.")
with t2:
    st.image(r["noise"])
    st.caption("High-pass SRM filters remove the picture content and keep the noise. "
               "A pasted region may have a different noise texture.")
with t3:
    st.image(r["edges"])
    st.caption("Canny edges. Unnatural, very sharp or doubled outlines can hint at a paste.")

with st.expander("Limitations - please read"):
    st.markdown(
        "- Grad-CAM shows **where the model looked**, not a pixel-perfect outline of the edit.\n"
        "- Heavy re-compression, resizing, screenshots and social-media uploads can erase the traces.\n"
        "- AI-generated images are out of scope.\n"
        "- A score is evidence, not proof. Check important images with other methods too."
    )
