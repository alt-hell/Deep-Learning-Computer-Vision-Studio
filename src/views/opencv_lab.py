import cv2
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import streamlit as st

from src.vision_utils import get_builtin_images, run_opencv_pipeline
from src.ui_styles import render_kpi_card, render_section_header, render_architecture_ribbon
from src.plotly_theme import apply_atelier_theme, PALETTE


def render_opencv_lab():
    render_section_header(
        "SECTION 02 · CLASSICAL COMPUTER VISION",
        "OpenCV Multi-Stage Vision & Cascade Verification Studio",
        "Tune HSV colour isolation, morphological opening, Sobel/Canny edges, CLAHE contrast enhancement, and Haar + Eye-Cascade false-positive suppression in real time.",
    )

    render_architecture_ribbon([
        ("Resize 256x256", "BGR Tensor Normalization", PALETTE["sky"]),
        ("CLAHE (Optional)", "LAB Luminance Equalization", PALETTE["cerulean"]),
        ("HSV + Morphology", "inRange Mask + Erode/Dilate", PALETTE["cobalt"]),
        ("Sobel / Canny", "Gradient Edge Extraction", PALETTE["royal"]),
        ("Haar + Eye Gate", "ROI Verification Filter", PALETTE["navy"]),
    ])

    ctrl_col, vis_col = st.columns([0.92, 1.48], gap="large")
    builtin = get_builtin_images()

    with ctrl_col:
        st.markdown("#### Pipeline Parameters")
        img_source = st.selectbox(
            "Image Source",
            options=["astronaut", "coffee", "chelsea", "rocket", "colorwheel", "Upload Custom Image..."],
            index=0,
        )

        bgr_img = builtin["astronaut"]
        if img_source == "Upload Custom Image...":
            uploaded = st.file_uploader("Upload JPG or PNG", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                pil_img = Image.open(uploaded).convert("RGB")
                bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        else:
            bgr_img = builtin[img_source]

        preset_col1, preset_col2, preset_col3 = st.columns(3)
        if "hsv_preset" not in st.session_state:
            st.session_state.hsv_preset = (0, 22, 90, 255, 60, 255)
        if preset_col1.button("Warm Orange", width="stretch"):
            st.session_state.hsv_preset = (0, 22, 90, 255, 60, 255)
        if preset_col2.button("Cool Blue", width="stretch"):
            st.session_state.hsv_preset = (88, 128, 70, 255, 50, 255)
        if preset_col3.button("Deep Green", width="stretch"):
            st.session_state.hsv_preset = (35, 85, 60, 255, 50, 255)

        h0, h1, s0, s1, v0, v1 = st.session_state.hsv_preset
        hue_range = st.slider("HSV Hue Range (0–179)", 0, 179, (h0, h1))
        sat_range = st.slider("HSV Saturation Range", 0, 255, (s0, s1))
        val_range = st.slider("HSV Value Range", 0, 255, (v0, v1))

        m1, m2 = st.columns(2)
        morph_k = m1.select_slider("Morph Kernel", options=[3, 5, 7, 9], value=5)
        morph_iters = m2.slider("Morph Iterations", 1, 4, 1)

        edge_mode = st.radio("Edge Detector", ["Sobel", "Canny"], horizontal=True, key="cv_edge_mode")
        canny_low, canny_high = (60, 150)
        if edge_mode == "Canny":
            canny_low, canny_high = st.slider("Canny Thresholds", 10, 250, (60, 150))

        st.markdown("#### Face Detection & Enhancement")
        use_clahe = st.toggle("Enable CLAHE Contrast Boost", value=True)
        verify_eyes = st.toggle("Enable Eye-Cascade False-Positive Gate", value=True)
        min_neighbors = st.slider("Haar minNeighbors", 1, 10, 2 if img_source == "astronaut" else 5)
        scale_factor = st.slider("Haar scaleFactor", 1.05, 1.40, 1.10, step=0.05)

    res = run_opencv_pipeline(
        bgr_img,
        size=256,
        hsv_lower=(hue_range[0], sat_range[0], val_range[0]),
        hsv_upper=(hue_range[1], sat_range[1], val_range[1]),
        morph_k=morph_k,
        morph_iters=morph_iters,
        edge_mode=edge_mode,
        canny_low=canny_low,
        canny_high=canny_high,
        use_clahe=use_clahe,
        scale_factor=scale_factor,
        min_neighbors=min_neighbors,
        verify_eyes=verify_eyes,
    )

    with vis_col:
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Verified Faces", str(res["verified_faces"]), f"Raw Haar: {res['raw_faces']}", PALETTE["cobalt"])
        with k2:
            rejected = max(0, res["raw_faces"] - res["verified_faces"])
            render_kpi_card("Rejected Spurious", str(rejected), "Filtered via Eye ROI" if verify_eyes else "Eye gate off", PALETTE["navy"])
        with k3:
            render_kpi_card("HSV Mask Area", f"{res['mask_coverage_pct']:.1f}%", f"{morph_k}x{morph_k} opening", PALETTE["cerulean"])
        with k4:
            render_kpi_card("Edge Density", f"{res['edge_density_pct']:.1f}%", f"{edge_mode} operator", PALETTE["sky"])

        st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

        r1 = st.columns(3, gap="medium")
        r1[0].image(res["original_rgb"], caption="1 · Input (256x256)" + (" + CLAHE" if use_clahe else ""), width="stretch")
        r1[1].image(res["hsv_rgb"], caption="2 · HSV Colour Space", width="stretch")
        r1[2].image(res["masked_rgb"], caption="3 · HSV Colour Isolation", width="stretch")

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        r2 = st.columns(3, gap="medium")
        r2[0].image(res["morphology_gray"], caption=f"4 · Morphology ({morph_k}x{morph_k})", width="stretch")
        r2[1].image(res["edges_gray"], caption=f"5 · {edge_mode} Edge Map", width="stretch")
        r2[2].image(res["faces_rgb"], caption=f"6 · Haar Detection ({res['verified_faces']} verified)", width="stretch")

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

        gray_sweep = cv2.cvtColor(cv2.resize(bgr_img, (256, 256)), cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        mn_vals = list(range(1, 11))
        det_counts = [
            len(face_cascade.detectMultiScale(gray_sweep, scaleFactor=float(scale_factor), minNeighbors=m))
            for m in mn_vals
        ]
        fig_sweep = go.Figure()
        fig_sweep.add_trace(
            go.Scatter(
                x=mn_vals,
                y=det_counts,
                mode="lines+markers",
                line=dict(color=PALETTE["cobalt"], width=2.5),
                marker=dict(size=8, color=PALETTE["navy"]),
                name="Raw Haar Detections",
            )
        )
        fig_sweep.add_vline(x=min_neighbors, line_dash="dash", line_color=PALETTE["cerulean"], annotation_text=f"Active={min_neighbors}")
        fig_sweep.update_layout(xaxis_title="minNeighbors Consensus Threshold", yaxis_title="Candidate Boxes")
        apply_atelier_theme(fig_sweep, "Haar Cascade Sensitivity Sweep (False Positives vs Consensus)", height=265)
        st.plotly_chart(fig_sweep, width="stretch")
