import plotly.graph_objects as go
import streamlit as st
from src.ui_styles import render_kpi_card, render_section_header
from src.plotly_theme import apply_atelier_theme, PALETTE


def render_overview(metrics: dict):
    s1 = metrics["step1_wine"]
    s3 = metrics["step3_mnist"]
    s4 = metrics["step4_melbourne"]
    s5 = metrics["step5_qa"]

    c1, c2, c3, c4, c5 = st.columns(5, gap="medium")
    with c1:
        delta_w = (s1["enhanced_acc"] - s1["baseline_acc"]) * 100
        render_kpi_card(
            "Section 01 · Wine ANN",
            f"{s1['enhanced_acc']*100:.2f}%",
            f"+{delta_w:.2f}% vs {s1['baseline_acc']*100:.2f}% base",
            accent=PALETTE["cobalt"],
        )
    with c2:
        render_kpi_card(
            "Section 02 · OpenCV",
            "CLAHE + Gate",
            "0 False Positives",
            accent=PALETTE["royal"],
            delta_bg="#E8EFF7",
            delta_fg="#13263E",
        )
    with c3:
        err_drop = (1 - s3["cnn_enh_errors"] / max(1, s3["cnn_base_errors"])) * 100
        render_kpi_card(
            "Section 03 · MNIST CNN",
            f"{s3['cnn_enh_acc']*100:.2f}%",
            f"-{err_drop:.1f}% errors ({s3['cnn_enh_errors']}/4000)",
            accent=PALETTE["cobalt"],
        )
    with c4:
        rmse_drop = s4["baseline_rmse"] - s4["enhanced_rmse"]
        render_kpi_card(
            "Section 04 · Melbourne",
            f"{s4['enhanced_rmse']:.3f} °C",
            f"-{rmse_drop:.3f} °C vs GRU base",
            accent=PALETTE["cerulean"],
            delta_bg="#EDF3FA",
            delta_fg="#1E3A5F",
        )
    with c5:
        render_kpi_card(
            "Section 05 · SQuAD v2",
            f"{s5['v2_correct']}/{s5['total']} ({s5['v2_acc']*100:.0f}%)",
            "Hinglish + Abstention",
            accent=PALETTE["navy"],
        )

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)

    render_section_header(
        "SECTION 00 · BENCHMARK LEDGER",
        "Baseline vs. Enhanced Accuracy Across All Five Modules",
        "Controlled evaluations conducted on identical held-out test splits with strict train/test isolation.",
    )

    col_left, col_right = st.columns([1.18, 1.0], gap="large")

    with col_left:
        tasks = ["Wine ANN\n(Test Acc)", "MNIST\n(ANN to CNN)", "MNIST\n(Base to Enh CNN)", "Transformer QA\n(10-Q Suite)"]
        base_vals = [
            s1["baseline_acc"] * 100,
            s3["ann_acc"] * 100,
            s3["cnn_base_acc"] * 100,
            s5["v1_acc"] * 100,
        ]
        enh_vals = [
            s1["enhanced_acc"] * 100,
            s3["cnn_base_acc"] * 100,
            s3["cnn_enh_acc"] * 100,
            s5["v2_acc"] * 100,
        ]

        fig_acc = go.Figure()
        fig_acc.add_trace(
            go.Bar(
                name="Baseline",
                x=tasks,
                y=base_vals,
                marker_color="#D6E3F2",
                marker_line=dict(color="#89ADD9", width=1.0),
                text=[f"{v:.2f}%" for v in base_vals],
                textposition="outside",
            )
        )
        fig_acc.add_trace(
            go.Bar(
                name="Enhanced",
                x=tasks,
                y=enh_vals,
                marker_color=["#2B5B9E", "#4A7EC0", "#1E3A5F", "#13263E"],
                text=[f"{v:.2f}%" for v in enh_vals],
                textposition="outside",
            )
        )
        fig_acc.update_layout(barmode="group", yaxis_range=[82, 106], yaxis_title="Accuracy (%)")
        apply_atelier_theme(fig_acc, "Classification & QA Accuracy Progression (%)", height=375)
        st.plotly_chart(fig_acc, width="stretch")

    with col_right:
        models_t = ["Naive\n(t+1 = t)", "Baseline\nGRU(32)", "Enhanced\nSeasonal Conv-GRU"]
        rmses = [s4["naive_rmse"], s4["baseline_rmse"], s4["enhanced_rmse"]]
        maes = [s4["naive_mae"], s4["baseline_mae"], s4["enhanced_mae"]]

        fig_temp = go.Figure()
        fig_temp.add_trace(
            go.Bar(
                name="RMSE (°C)",
                x=models_t,
                y=rmses,
                marker_color=["#D6E3F2", "#4A7EC0", "#1E3A5F"],
                text=[f"{v:.3f}°C" for v in rmses],
                textposition="outside",
            )
        )
        fig_temp.add_trace(
            go.Bar(
                name="MAE (°C)",
                x=models_t,
                y=maes,
                marker_color=["#E8EFF7", "#89ADD9", "#2B5B9E"],
                text=[f"{v:.3f}°C" for v in maes],
                textposition="outside",
            )
        )
        fig_temp.update_layout(barmode="group", yaxis_range=[1.2, 2.88], yaxis_title="Error (°C · Lower is Better)")
        apply_atelier_theme(fig_temp, "Section 04 · Forecast Error Reduction (°C)", height=375)
        st.plotly_chart(fig_temp, width="stretch")

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    render_section_header(
        "ARCHITECTURAL SUMMARY",
        "Refinements & Generalization Gains",
        "Concise overview of the regularization, augmentation, and modeling choices behind each upgrade.",
    )

    upgrades = [
        (
            "01 · Wine Tabular ANN",
            f"{s1['baseline_acc']*100:.2f}% -> {s1['enhanced_acc']*100:.2f}%",
            PALETTE["cobalt"],
            "Expanded capacity (13->64->32->3) paired with L2 weight decay (1e-3), BatchNormalization, Dropout (0.25/0.15), ReduceLROnPlateau, and EarlyStopping. 5-fold Stratified CV variance dropped from ±2.08% to ±1.12%.",
        ),
        (
            "02 · OpenCV Vision Pipeline",
            "CLAHE + Eye-Cascade Gate",
            PALETTE["royal"],
            "Added LAB-space CLAHE local contrast normalization, tunable Canny vs. Sobel edge maps, dynamic HSV/morphology filtering, and secondary Eye-Cascade ROI verification to reject background false positives.",
        ),
        (
            "03 · MNIST Handwritten CNN",
            f"{s3['cnn_base_acc']*100:.2f}% -> {s3['cnn_enh_acc']*100:.2f}%",
            PALETTE["cobalt"],
            f"Double-Conv VGG-style blocks (32x2 -> 64x2) with BatchNorm, Dropout, training-only affine augmentation (rotation, shift, zoom), and LR decay cut errors on the 4,000 test digits from {s3['cnn_base_errors']} down to {s3['cnn_enh_errors']}.",
        ),
        (
            "04 · Melbourne Temperature RNN",
            f"{s4['baseline_rmse']:.3f} °C -> {s4['enhanced_rmse']:.3f} °C",
            PALETTE["cerulean"],
            "Injected cyclical day-of-year sin/cos seasonality alongside scaled temperatures into a causal Conv1D(32) + stacked GRU(48->24) hybrid with ReduceLROnPlateau, cutting RMSE by 0.356 °C below naive persistence.",
        ),
        (
            "05 · Transformer Extractive QA",
            f"{s5['v1_correct']}/10 -> {s5['v2_correct']}/10",
            PALETTE["navy"],
            "Upgraded from SQuAD v1.1 DistilBERT (which forced '1983' on an unanswerable Taj Mahal query and scored 0.066 on Hinglish) to multilingual mDeBERTa-v3 SQuAD v2.0 with native abstention and cross-lingual transfer.",
        ),
    ]

    cols = st.columns(2, gap="large")
    for idx, (title, badge, color, desc) in enumerate(upgrades):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="classic-card" style="border-left: 4px solid {color};">
                  <div style="display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:8px;">
                    <span style="font-family:'Libre Baskerville',Georgia,serif; font-weight:700; font-size:1.05rem; color:#13263E;">{title}</span>
                    <span style="font-family:'JetBrains Mono',monospace; font-size:0.73rem; font-weight:600; color:{color}; background:#E8EFF7; border:1px solid {color}33; padding:3px 9px; border-radius:4px;">{badge}</span>
                  </div>
                  <p style="margin:0; font-size:0.89rem; color:#4B6480; line-height:1.65;">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
