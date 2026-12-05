import cv2
import numpy as np
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from tensorflow.keras.models import Model

from components.digit_canvas import digit_canvas
from src.vision_utils import preprocess_drawn_digit
from src.ui_styles import render_kpi_card, render_section_header, render_architecture_ribbon
from src.plotly_theme import apply_atelier_theme, PALETTE, HEATMAP_CRIMSON


def render_mnist_lab(X_test_m: np.ndarray, y_test_m: np.ndarray, cnn_enh, cnn_base, ann_base, metrics: dict):
    s3 = metrics["step3_mnist"]

    render_section_header(
        "MODULE 03 · DEEP COMPUTER VISION",
        "MNIST Digit Canvas, 3-Model Showdown & Conv1 Feature-Map X-Ray",
        "Draw your own digit, upload an image, or inspect the exact test digits rescued by the Augmented BatchNorm CNN (99.12% vs 97.28% baseline CNN & 95.47% ANN).",
    )

    render_architecture_ribbon([
        ("Input 28x28x1", "Augmentation (Train Only)", PALETTE["bronze"]),
        ("Block 1: 2xConv2D(32)", "BN · ReLU · MaxPool · Drop(0.2)", PALETTE["ember"]),
        ("Block 2: 2xConv2D(64)", "BN · ReLU · MaxPool · Drop(0.25)", PALETTE["crimson"]),
        ("Dense(128) + BN", "ReLU · Drop(0.35)", PALETTE["ivory"]),
        ("Softmax(10)", "Digits 0–9", PALETTE["red"]),
    ])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Enhanced CNN", f"{s3['cnn_enh_acc']*100:.2f}%", f"Only {s3['cnn_enh_errors']}/4000 errors", PALETTE["red"])
    with k2:
        render_kpi_card("Standard CNN Base", f"{s3['cnn_base_acc']*100:.2f}%", f"{s3['cnn_base_errors']}/4000 errors", PALETTE["bronze"], "rgba(194,136,109,0.16)", "#E6C3B3")
    with k3:
        render_kpi_card("Dense ANN Baseline", f"{s3['ann_acc']*100:.2f}%", f"{s3['ann_errors']}/4000 errors", PALETTE["taupe"], "rgba(168,149,141,0.16)", "#D6C8C2")
    with k4:
        render_kpi_card("Rescued Digits", str(len(s3["fixed_by_enhanced_indices"])), "Base CNN missed -> Enh nailed", PALETTE["ember"], "rgba(217,119,87,0.16)", "#F3B39B")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    in_col, pred_col = st.columns([0.95, 1.35], gap="large")

    digit_tensor = None
    true_label_info = "Live Custom Input"

    with in_col:
        input_mode = st.radio(
            "Input Mode",
            ["Draw Digit Live", "Test Set & Rescued Cases", "Upload Image"],
            horizontal=True,
            key="mnist_input_mode",
        )

        if input_mode == "Draw Digit Live":
            stroke_w = st.slider("Brush Thickness", 10, 30, 18)
            drawn_data = digit_canvas(key="mnist_pad", stroke_width=stroke_w)
            if drawn_data:
                digit_tensor = preprocess_drawn_digit(drawn_data)
            else:
                st.info("Draw a digit (0–9) in the canvas above, or switch to Test Set & Rescued Cases.")
                idx0 = s3["fixed_by_enhanced_indices"][0]
                digit_tensor = X_test_m[idx0 : idx0 + 1]
                true_label_info = f"Sample Showcase · Test #{idx0} (True: {y_test_m[idx0]})"

        elif input_mode == "Test Set & Rescued Cases":
            subset_choice = st.selectbox(
                "Filter Test Digits (4,000 total)",
                [
                    f"Rescued by Enhanced CNN ({len(s3['fixed_by_enhanced_indices'])} digits)",
                    "All 4,000 Test Digits",
                    f"Remaining Enhanced Errors ({len(s3['enhanced_error_indices'])} digits)",
                ],
            )
            if "Rescued" in subset_choice:
                pool = s3["fixed_by_enhanced_indices"] or [0]
            elif "Remaining" in subset_choice:
                pool = s3["enhanced_error_indices"] or [0]
            else:
                pool = list(range(len(X_test_m)))

            pos_in_pool = st.slider("Select Digit Index", 0, len(pool) - 1, 0)
            chosen_idx = pool[pos_in_pool]
            raw_digit = X_test_m[chosen_idx, :, :, 0].copy()

            st.markdown("##### Robustness Stress-Test")
            rot_deg = st.slider("Rotate (°)", -30, 30, 0)
            noise_lvl = st.slider("Gaussian Noise", 0.0, 0.35, 0.0, step=0.02)

            if rot_deg != 0:
                M = cv2.getRotationMatrix2D((14, 14), rot_deg, 1.0)
                raw_digit = cv2.warpAffine(raw_digit, M, (28, 28), borderValue=0.0)
            if noise_lvl > 0:
                rng = np.random.default_rng(chosen_idx + abs(rot_deg))
                raw_digit = np.clip(raw_digit + rng.normal(0, noise_lvl, (28, 28)), 0.0, 1.0)

            digit_tensor = raw_digit.reshape(1, 28, 28, 1).astype("float32")
            true_label_info = f"Test #{chosen_idx} · True Label: {y_test_m[chosen_idx]}"

        else:
            up_file = st.file_uploader("Upload Handwritten Digit (PNG/JPG)", type=["png", "jpg", "jpeg"])
            if up_file is not None:
                pil = Image.open(up_file)
                digit_tensor = preprocess_drawn_digit(pil)
                true_label_info = f"Uploaded: {up_file.name}"
            else:
                digit_tensor = X_test_m[0:1]
                true_label_info = f"Fallback Sample · Test #0 (True: {y_test_m[0]})"

        st.image(
            cv2.resize((digit_tensor[0, :, :, 0] * 255).astype(np.uint8), (140, 140), interpolation=cv2.INTER_NEAREST),
            caption=f"28x28 Normalized Input ({true_label_info})",
            width=140,
        )

    probs_enh = cnn_enh.predict(digit_tensor, verbose=0)[0]
    probs_base = cnn_base.predict(digit_tensor, verbose=0)[0]
    probs_ann = ann_base.predict(digit_tensor, verbose=0)[0]

    p_enh, c_enh = int(np.argmax(probs_enh)), float(np.max(probs_enh))
    p_base, c_base = int(np.argmax(probs_base)), float(np.max(probs_base))
    p_ann, c_ann = int(np.argmax(probs_ann)), float(np.max(probs_ann))

    with pred_col:
        st.markdown(
            f"""
            <div class="glass-panel" style="border-color: rgba(239,68,68,0.45);">
              <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                  <div style="font-size:0.73rem; color:#A8958D; text-transform:uppercase; letter-spacing:0.08em;">Enhanced CNN Prediction</div>
                  <div style="font-family:'Space Grotesk',sans-serif; font-size:2.05rem; font-weight:700; color:#EF4444; line-height:1.1;">
                    Digit {p_enh} <span style="font-size:1.05rem; color:#F5EFEA;">({c_enh*100:.2f}%)</span>
                  </div>
                </div>
                <div style="display:flex; gap:12px;">
                  <div style="background:rgba(16,11,10,0.85); padding:8px 12px; border-radius:10px; border:1px solid rgba(194,136,109,0.35);">
                    <div style="font-size:0.70rem; color:#A8958D;">Base CNN</div>
                    <div style="font-family:'JetBrains Mono',monospace; font-weight:700; color:#C2886D;">{p_base} ({c_base*100:.1f}%)</div>
                  </div>
                  <div style="background:rgba(16,11,10,0.85); padding:8px 12px; border-radius:10px; border:1px solid rgba(168,149,141,0.30);">
                    <div style="font-size:0.70rem; color:#A8958D;">ANN Baseline</div>
                    <div style="font-family:'JetBrains Mono',monospace; font-weight:700; color:#D6C8C2;">{p_ann} ({c_ann*100:.1f}%)</div>
                  </div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        digits = [str(d) for d in range(10)]
        fig_probs = go.Figure()
        fig_probs.add_trace(go.Bar(name="Enhanced CNN", x=digits, y=probs_enh * 100, marker_color=PALETTE["red"]))
        fig_probs.add_trace(go.Bar(name="Standard CNN", x=digits, y=probs_base * 100, marker_color="rgba(194,136,109,0.58)"))
        fig_probs.add_trace(go.Bar(name="ANN Baseline", x=digits, y=probs_ann * 100, marker_color="rgba(168,149,141,0.38)"))
        fig_probs.update_layout(barmode="group", xaxis_title="Digit Class (0–9)", yaxis_title="Probability (%)", yaxis_range=[0, 108])
        apply_atelier_theme(fig_probs, "10-Class Softmax Probability Distribution", height=300)
        st.plotly_chart(fig_probs, width="stretch")

    tab_xray, tab_curves, tab_cm = st.tabs([
        "Live Conv1 Feature-Map X-Ray",
        "Training Progression & Accuracy",
        "Confusion Matrix (4,000 Test Digits)",
    ])

    with tab_xray:
        act_layer = cnn_enh.get_layer("act1")
        feat_extractor = Model(inputs=cnn_enh.inputs, outputs=act_layer.output)
        fmaps = feat_extractor.predict(digit_tensor, verbose=0)[0]

        fig_fm = make_subplots(rows=2, cols=8, subplot_titles=[f"F{i+1}" for i in range(16)], horizontal_spacing=0.02, vertical_spacing=0.08)
        for i in range(16):
            r, c = divmod(i, 8)
            fig_fm.add_trace(
                go.Heatmap(z=np.flipud(fmaps[:, :, i]), colorscale=HEATMAP_CRIMSON, showscale=False),
                row=r + 1,
                col=c + 1,
            )
            fig_fm.update_xaxes(showticklabels=False, showgrid=False, row=r + 1, col=c + 1)
            fig_fm.update_yaxes(showticklabels=False, showgrid=False, row=r + 1, col=c + 1)
        apply_atelier_theme(fig_fm, f"First 16 Post-ReLU Activation Maps (conv1 -> bn1 -> act1) for Predicted Digit '{p_enh}'", height=340)
        st.plotly_chart(fig_fm, width="stretch")

    with tab_curves:
        fig_mc = go.Figure()
        fig_mc.add_trace(go.Scatter(y=s3["cnn_enh_history"]["val_accuracy"], name="Enhanced CNN Val Acc", line=dict(color=PALETTE["red"], width=2.5)))
        fig_mc.add_trace(go.Scatter(y=s3["cnn_enh_history"]["accuracy"], name="Enhanced CNN Train Acc", line=dict(color=PALETTE["bronze"], width=1.8, dash="dot")))
        fig_mc.add_trace(go.Scatter(y=s3["cnn_base_history"]["val_accuracy"], name="Baseline CNN Val Acc", line=dict(color=PALETTE["taupe"], width=2.0, dash="dash")))
        fig_mc.update_layout(xaxis_title="Epoch", yaxis_title="Accuracy", yaxis_range=[0.85, 1.005])
        apply_atelier_theme(fig_mc, "Validation Accuracy Across Epochs (Baseline vs Enhanced CNN)", height=330)
        st.plotly_chart(fig_mc, width="stretch")

    with tab_cm:
        cm_enh = np.array(s3["cnn_enh_cm"])
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_enh,
                x=digits,
                y=digits,
                text=cm_enh,
                texttemplate="%{text}",
                colorscale=HEATMAP_CRIMSON,
                showscale=False,
            )
        )
        fig_cm.update_layout(xaxis_title="Predicted Digit", yaxis_title="True Digit")
        fig_cm.update_yaxes(autorange="reversed")
        apply_atelier_theme(fig_cm, f"Enhanced CNN Confusion Matrix ({s3['cnn_enh_acc']*100:.2f}% · {s3['cnn_enh_errors']} Errors)", height=420)
        st.plotly_chart(fig_cm, width="stretch")
