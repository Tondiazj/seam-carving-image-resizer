import io
import numpy as np
import streamlit as st
from PIL import Image

from seamcarve import seam_carve_width, to_float01, energy_sobel


st.set_page_config(page_title="Seam Carving – Content-Aware Resizer", layout="wide")

st.title("Seam Carving – Content-Aware Image Resizer")
st.write(
    "Upload an image, choose how many **vertical seams** to remove, and see the result. "
    "This uses **Sobel energy + dynamic programming + seam backtracking**."
)

with st.sidebar:
    st.header("Controls")
    uploaded = st.file_uploader("Upload an image (PNG/JPG)", type=["png", "jpg", "jpeg"])

    preview_max_w = st.slider("Preview max width (faster)", 300, 1200, 800, 50)
    remove_n = st.slider("Seams to remove (width reduction)", 1, 300, 80, 1)
    show_energy = st.checkbox("Show energy map", value=True)
    run_btn = st.button("Run seam carving")


def pil_to_np_rgb(pil_img: Image.Image) -> np.ndarray:
    return np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0


def np_to_pil(img01: np.ndarray) -> Image.Image:
    img01 = np.clip(img01, 0.0, 1.0)
    return Image.fromarray((img01 * 255).astype(np.uint8))


def resize_for_preview(pil_img: Image.Image, max_w: int) -> Image.Image:
    w, h = pil_img.size
    if w <= max_w:
        return pil_img
    new_h = int(h * (max_w / w))
    return pil_img.resize((max_w, new_h), Image.LANCZOS)


if uploaded is None:
    st.info("Upload an image to begin.")
    st.stop()

# Load & preview-friendly resize
orig_pil = Image.open(uploaded)
orig_pil = resize_for_preview(orig_pil, preview_max_w)
orig_np = pil_to_np_rgb(orig_pil)

H, W, _ = orig_np.shape
max_remove = max(1, W - 2)
if remove_n > max_remove:
    remove_n = max_remove

col1, col2 = st.columns(2)
with col1:
    st.subheader("Original")
    st.image(orig_pil, use_container_width=True)
    st.caption(f"Shape: {orig_np.shape}")

with col2:
    st.subheader("Energy map (preview)")
    if show_energy:
        e = energy_sobel(orig_np)
        e_norm = (e - e.min()) / (e.max() - e.min() + 1e-9)
        st.image(e_norm, clamp=True, use_container_width=True)
    else:
        st.caption("Energy map hidden (enable in sidebar).")

st.divider()

if not run_btn:
    st.stop()

progress = st.progress(0)
status = st.empty()

def progress_cb(done, total):
    progress.progress(int(done / total * 100))
    status.write(f"Removing seams: {done}/{total}")

with st.spinner("Carving..."):
    carved, first_seam_vis, _ = seam_carve_width(orig_np, remove_n, progress_cb=progress_cb)

progress.empty()
status.empty()

c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("First seam overlay")
    st.image(np_to_pil(first_seam_vis), use_container_width=True)

with c2:
    st.subheader("Result")
    st.image(np_to_pil(carved), use_container_width=True)
    st.caption(f"New shape: {carved.shape}")

with c3:
    st.subheader("Comparison")
    st.metric("Width", f"{W} → {carved.shape[1]}", delta=f"-{remove_n}")
    st.metric("Height", f"{H}", delta="0")

# Download
out_pil = np_to_pil(carved)
buf = io.BytesIO()
out_pil.save(buf, format="PNG")
st.download_button(
    "Download result (PNG)",
    data=buf.getvalue(),
    file_name="seam_carved.png",
    mime="image/png",
)
