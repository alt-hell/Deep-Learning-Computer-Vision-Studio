import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.ui_styles import render_kpi_card, render_section_header, render_architecture_ribbon
from src.plotly_theme import apply_atelier_theme, PALETTE, HEATMAP_CLASSIC


def render_wine_lab(wine_bundle: dict, enh_model, base_model, metrics: dict):
    s1 = metrics["step1_wine"]
    feature_names = wine_bundle["feature_names"]
    target_names = wine_bundle["target_names"]
    df = wine_bundle["df"]

    render_section_header(
        "SECTION 01 · TABULAR CLASSIFICATION",
        "Wine Sommelier ANN — Regularized Neural Classifier",
        "Adjust 13 chemical measurements or load real test samples to compare the Baseline ANN (94.44%) against the Enhanced BatchNorm+L2 ANN (100.00%).",
    )

    render_architecture_ribbon([
        ("Input Layer", "13 Chemical Features", PALETTE["sky"]),
        ("Dense(64) + L2", "BatchNorm · ReLU · Drop(0.25)", PALETTE["cerulean"]),
        ("Dense(32) + L2", "BatchNorm · ReLU · Drop(0.15)", PALETTE["cobalt"]),
        ("Dense(3) Softmax", "3 Cultivars (Sum = 1)", PALETTE["navy"]),
    ])

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("Enhanced Test Acc", f"{s1['enhanced_acc']*100:.2f}%", f"{s1['enhanced_correct']}/{s1['total_test']} test samples", PALETTE["cobalt"])
    with k2:
        render_kpi_card("Baseline Test Acc", f"{s1['baseline_acc']*100:.2f}%", f"{s1['baseline_correct']}/{s1['total_test']} test samples", PALETTE["sky"], "#EDF3FA", "#1E3A5F")
    with k3:
        render_kpi_card("5-Fold CV Stability", f"{s1['cv_enhanced_mean']*100:.2f}%", f"±{s1['cv_enhanced_std']*100:.2f}% std (vs ±{s1['cv_baseline_std']*100:.2f}%)", PALETTE["cerulean"], "#E8EFF7", "#1E3A5F")
    with k4:
        render_kpi_card("Trainable Params", f"{s1['enhanced_params']:,}", f"vs {s1['baseline_params']:,} baseline", PALETTE["navy"], "#E8EFF7", "#13263E")

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    X_test_s = wine_bundle["X_test_s"]
    y_test = wine_bundle["y_test"]
    base_preds = np.argmax(base_model.predict(X_test_s, verbose=0), axis=1)
    hard_positions = np.where(base_preds != y_test)[0]

    if "wine_vals" not in st.session_state:
        st.session_state.wine_vals = wine_bundle["X_test"][0].tolist()
        st.session_state.wine_true_label = target_names[int(y_test[0])]

    pcol1, pcol2, pcol3, pcol4, pcol5 = st.columns(5, gap="small")
    for btn_col, cls_idx in zip([pcol1, pcol2, pcol3], [0, 1, 2]):
        if btn_col.button(f"Cultivar {cls_idx}", width="stretch"):
            pos = int(np.where(y_test == cls_idx)[0][0])
            st.session_state.wine_vals = wine_bundle["X_test"][pos].tolist()
            st.session_state.wine_true_label = target_names[cls_idx]
    if pcol4.button("Baseline-Missed", width="stretch"):
        pos = int(hard_positions[0]) if len(hard_positions) > 0 else 0
        st.session_state.wine_vals = wine_bundle["X_test"][pos].tolist()
        st.session_state.wine_true_label = target_names[int(y_test[pos])]
    if pcol5.button("Random Sample", width="stretch"):
        pos = int(np.random.randint(0, len(y_test)))
        st.session_state.wine_vals = wine_bundle["X_test"][pos].tolist()
        st.session_state.wine_true_label = target_names[int(y_test[pos])]

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.markdown("#### Chemical Feature Controls")
        updated_vals = []
        c_a, c_b = st.columns(2, gap="medium")
        for i, fname in enumerate(feature_names):
            col_min = float(df[fname].min())
            col_max = float(df[fname].max())
            step = round((col_max - col_min) / 100.0, 4) or 0.01
            target_col = c_a if i < 7 else c_b
            val = target_col.slider(
                fname.replace("_", " ").title(),
                min_value=col_min,
                max_value=col_max,
                value=float(np.clip(st.session_state.wine_vals[i], col_min, col_max)),
                step=step,
                key=f"wine_slider_{fname}",
            )
            updated_vals.append(val)
        st.session_state.wine_vals = updated_vals

    vec = np.array(updated_vals, dtype=np.float32).reshape(1, -1)
    vec_scaled = wine_bundle["scaler"].transform(vec)
    enh_probs = enh_model.predict(vec_scaled, verbose=0)[0]
    base_probs = base_model.predict(vec_scaled, verbose=0)[0]

    enh_cls = int(np.argmax(enh_probs))
    base_cls = int(np.argmax(base_probs))

    with right_col:
        st.markdown("#### Live Cultivar Prediction & PCA Manifold")
        st.markdown(
            f"""
            <div class="classic-card" style="border-left: 4px solid #2B5B9E;">
              <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#5A718B; text-transform:uppercase; letter-spacing:0.08em;">Enhanced ANN Prediction</div>
                  <div style="font-family:'Libre Baskerville',Georgia,serif; font-size:1.58rem; font-weight:700; color:#1E3A5F;">
                    {target_names[enh_cls].replace('_', ' ').title()} ({enh_probs[enh_cls]*100:.2f}%)
                  </div>
                </div>
                <div style="text-align:right;">
                  <div style="font-size:0.80rem; color:#5A718B;">Baseline ANN: <b style="color:#13263E;">{target_names[base_cls]}</b> ({base_probs[base_cls]*100:.1f}%)</div>
                  <div style="font-size:0.80rem; color:#5A718B;">Preset Truth: <b style="color:#13263E;">{st.session_state.wine_true_label}</b></div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_p = go.Figure()
        labels_nice = [t.replace("_", " ").title() for t in target_names]
        fig_p.add_trace(
            go.Bar(
                name="Enhanced ANN",
                y=labels_nice,
                x=enh_probs * 100,
                orientation="h",
                marker_color=PALETTE["cobalt"],
                text=[f"{p*100:.1f}%" for p in enh_probs],
                textposition="auto",
            )
        )
        fig_p.add_trace(
            go.Bar(
                name="Baseline ANN",
                y=labels_nice,
                x=base_probs * 100,
                orientation="h",
                marker_color=PALETTE["mist"],
                text=[f"{p*100:.1f}%" for p in base_probs],
                textposition="auto",
            )
        )
        fig_p.update_layout(barmode="group", xaxis_range=[0, 110], xaxis_title="Softmax Probability (%)")
        apply_atelier_theme(fig_p, "Cultivar Softmax Distribution", height=255)
        st.plotly_chart(fig_p, width="stretch")

        pca_coords = wine_bundle["pca_coords"]
        user_pca = wine_bundle["pca"].transform(vec_scaled)[0]
        y_all = df["target"].values
        colors_cls = [PALETTE["navy"], PALETTE["cobalt"], PALETTE["sky"]]

        fig_pca = go.Figure()
        for c_i in range(3):
            mask = y_all == c_i
            fig_pca.add_trace(
                go.Scatter(
                    x=pca_coords[mask, 0],
                    y=pca_coords[mask, 1],
                    mode="markers",
                    name=target_names[c_i],
                    marker=dict(size=8, color=colors_cls[c_i], opacity=0.84, line=dict(width=0.9, color="#FFFFFF")),
                )
            )
        fig_pca.add_trace(
            go.Scatter(
                x=[user_pca[0]],
                y=[user_pca[1]],
                mode="markers+text",
                name="Active Sample",
                text=["ACTIVE"],
                textposition="top center",
                textfont=dict(color="#1E3A5F", size=11, family="JetBrains Mono"),
                marker=dict(size=15, symbol="diamond", color="#2B5B9E", line=dict(width=1.8, color="#FFFFFF")),
            )
        )
        fig_pca.update_layout(xaxis_title="PCA Component 1", yaxis_title="PCA Component 2")
        apply_atelier_theme(fig_pca, "2D Chemical Manifold (178 Wines + Active Sample)", height=315)
        st.plotly_chart(fig_pca, width="stretch")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    tab_curve, tab_cm = st.tabs(["Training Curves (Baseline vs Enhanced)", "Confusion Matrices"])
    with tab_curve:
        fig_h = go.Figure()
        fig_h.add_trace(go.Scatter(y=s1["enhanced_history"]["val_accuracy"], name="Enhanced Val Acc", line=dict(color=PALETTE["cobalt"], width=2.5)))
        fig_h.add_trace(go.Scatter(y=s1["enhanced_history"]["accuracy"], name="Enhanced Train Acc", line=dict(color=PALETTE["navy"], width=1.8, dash="dot")))
        fig_h.add_trace(go.Scatter(y=s1["baseline_history"]["val_accuracy"], name="Baseline Val Acc", line=dict(color=PALETTE["sky"], width=2, dash="dash")))
        fig_h.update_layout(xaxis_title="Epoch", yaxis_title="Accuracy", yaxis_range=[0.3, 1.05])
        apply_atelier_theme(fig_h, "Learning Curve Convergence", height=325)
        st.plotly_chart(fig_h, width="stretch")

    with tab_cm:
        cm_c1, cm_c2 = st.columns(2, gap="large")
        for col, title, cm_data in [
            (cm_c1, f"Baseline ANN ({s1['baseline_acc']*100:.2f}%)", np.array(s1["baseline_cm"])),
            (cm_c2, f"Enhanced ANN ({s1['enhanced_acc']*100:.2f}%)", np.array(s1["enhanced_cm"])),
        ]:
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_data,
                    x=target_names,
                    y=target_names,
                    text=cm_data,
                    texttemplate="%{text}",
                    colorscale=HEATMAP_CLASSIC,
                    showscale=False,
                )
            )
            fig_cm.update_layout(xaxis_title="Predicted", yaxis_title="True")
            fig_cm.update_yaxes(autorange="reversed")
            apply_atelier_theme(fig_cm, title, height=300)
            col.plotly_chart(fig_cm, width="stretch")
