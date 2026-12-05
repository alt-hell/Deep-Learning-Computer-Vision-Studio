import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui_styles import render_kpi_card, render_section_header, render_architecture_ribbon
from src.plotly_theme import apply_atelier_theme, PALETTE


def render_melbourne_lab(mel_bundle: dict, rnn_enh, metrics: dict):
    s4 = metrics["step4_melbourne"]
    test_dates = mel_bundle["test_dates"]
    y_test_c = mel_bundle["y_test_c"]
    base_c = np.array(s4["base_preds_c"])
    enh_c = np.array(s4["enh_preds_c"])

    render_section_header(
        "MODULE 04 · SEQUENTIAL TIME-SERIES FORECASTING",
        "Melbourne Climate Forecaster — Seasonal Conv1D + Stacked GRU",
        "Forecast tomorrow's minimum temperature (°C) from a 30-day history using cyclical day-of-year seasonality and a causal Conv1D + dual-GRU architecture.",
    )

    render_architecture_ribbon([
        ("30x3 Sequence", "Temp + sin/cos(DOY)", PALETTE["bronze"]),
        ("Conv1D(32, k=3)", "Causal Local Trend Filter", PALETTE["ember"]),
        ("GRU(48) + Drop", "Return Sequences (0.15)", PALETTE["crimson"]),
        ("GRU(24) + Dense(16)", "Temporal State Compression", PALETTE["ivory"]),
        ("Dense(1) °C", "Next-Day Min Temp", PALETTE["red"]),
    ])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Enhanced RMSE", f"{s4['enhanced_rmse']:.4f} °C", f"MAE: {s4['enhanced_mae']:.4f} °C", PALETTE["red"])
    with k2:
        render_kpi_card("Baseline GRU(32)", f"{s4['baseline_rmse']:.4f} °C", f"MAE: {s4['baseline_mae']:.4f} °C", PALETTE["bronze"], "rgba(194,136,109,0.16)", "#E6C3B3")
    with k3:
        render_kpi_card("Naive Persistence", f"{s4['naive_rmse']:.4f} °C", f"MAE: {s4['naive_mae']:.4f} °C", PALETTE["taupe"], "rgba(168,149,141,0.16)", "#D6C8C2")
    with k4:
        gain = s4["naive_rmse"] - s4["enhanced_rmse"]
        render_kpi_card("RMSE Improvement", f"-{gain:.4f} °C", "vs Naive (strict no-leakage)", PALETTE["ember"], "rgba(217,119,87,0.16)", "#F3B39B")

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    tab_sim, tab_hist, tab_res = st.tabs([
        "Live 30-Day Weather Simulator",
        "Test Set Forecast Explorer (1989–1990)",
        "Error Residuals & Training Loss",
    ])

    with tab_sim:
        sim_l, sim_r = st.columns([0.9, 1.35], gap="large")
        with sim_l:
            st.markdown("#### Scenario Controls")
            max_idx = len(mel_bundle["X_test_mv"]) - 1
            preset = st.selectbox(
                "Choose Seasonal Window",
                [
                    "Summer Peak (Jan)",
                    "Autumn Transition (Apr)",
                    "Winter Cold Snap (Jul)",
                    "Spring Warming (Oct)",
                    "Custom Test Day Index",
                ],
            )
            default_pos = 10
            if "Summer" in preset:
                default_pos = 0
            elif "Autumn" in preset:
                default_pos = 90
            elif "Winter" in preset:
                default_pos = 185
            elif "Spring" in preset:
                default_pos = 280

            win_idx = st.slider("30-Day Test Window Index", 0, max_idx, min(default_pos, max_idx))
            anomaly = st.slider("Inject Temperature Anomaly (°C)", -6.0, 6.0, 0.0, step=0.2)
            trend_slope = st.slider("Recent 7-Day Cooling/Warming Drift (°C)", -4.0, 4.0, 0.0, step=0.2)

        X_win_mv = mel_bundle["X_test_mv"][win_idx : win_idx + 1].copy()
        scaler = mel_bundle["scaler"]
        orig_temps = scaler.inverse_transform(X_win_mv[0, :, 0].reshape(-1, 1)).ravel()

        drift_vec = np.zeros(30)
        drift_vec[-7:] = np.linspace(0.0, trend_slope, 7)
        sim_temps = np.clip(orig_temps + anomaly + drift_vec, 0.0, 30.0)
        sim_scaled = scaler.transform(sim_temps.reshape(-1, 1)).ravel()
        X_win_mv[0, :, 0] = sim_scaled

        pred_sim_scaled = rnn_enh.predict(X_win_mv, verbose=0)
        pred_sim_c = float(scaler.inverse_transform(pred_sim_scaled)[0, 0])
        naive_sim_c = float(sim_temps[-1])
        actual_next_c = float(y_test_c[win_idx]) if (anomaly == 0 and trend_slope == 0) else None
        target_date = pd.to_datetime(test_dates.iloc[win_idx]).strftime("%Y-%m-%d")

        with sim_r:
            actual_txt = f"Actual Day 31: <b>{actual_next_c:.2f} °C</b>" if actual_next_c is not None else "Simulated Perturbed Scenario"
            st.markdown(
                f"""
                <div class="glass-panel" style="border-color:rgba(239,68,68,0.45);">
                  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                    <div>
                      <div style="font-size:0.73rem; color:#A8958D; text-transform:uppercase;">Forecast for {target_date} (Day 31)</div>
                      <div style="font-family:'Space Grotesk',sans-serif; font-size:1.85rem; font-weight:700; color:#EF4444;">
                        {pred_sim_c:.2f} °C <span style="font-size:0.95rem; color:#C8B9B2;">(Enhanced Conv-GRU)</span>
                      </div>
                    </div>
                    <div style="text-align:right; font-size:0.85rem; color:#D6C8C2;">
                      <div>Naive Persistence: <b style="color:#C2886D;">{naive_sim_c:.2f} °C</b></div>
                      <div style="color:#F5EFEA;">{actual_txt}</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            days_x = list(range(-29, 1))
            fig_sim = go.Figure()
            fig_sim.add_trace(
                go.Scatter(
                    x=days_x,
                    y=sim_temps,
                    mode="lines+markers",
                    name="30-Day Input Window",
                    line=dict(color=PALETTE["bronze"], width=2.2),
                    marker=dict(size=5),
                )
            )
            fig_sim.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[sim_temps[-1], pred_sim_c],
                    mode="lines+markers",
                    name="Enhanced Conv-GRU Forecast",
                    line=dict(color=PALETTE["red"], width=2.6, dash="dot"),
                    marker=dict(size=10, symbol="diamond", color=PALETTE["red"]),
                )
            )
            fig_sim.add_trace(
                go.Scatter(
                    x=[1],
                    y=[naive_sim_c],
                    mode="markers",
                    name="Naive (t+1 = t)",
                    marker=dict(size=10, symbol="x", color=PALETTE["taupe"]),
                )
            )
            if actual_next_c is not None:
                fig_sim.add_trace(
                    go.Scatter(
                        x=[1],
                        y=[actual_next_c],
                        mode="markers",
                        name="Ground Truth",
                        marker=dict(size=11, symbol="star", color=PALETTE["ivory"]),
                    )
                )
            fig_sim.update_layout(xaxis_title="Relative Day (0 = Today, +1 = Forecast)", yaxis_title="Min Temperature (°C)")
            apply_atelier_theme(fig_sim, "30-Day Look-Back Window -> Day 31 Prediction", height=320)
            st.plotly_chart(fig_sim, width="stretch")

    with tab_hist:
        n_days = st.slider("Visible Test Horizon (Days)", 60, len(y_test_c), 240, step=20)
        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=test_dates[:n_days], y=y_test_c[:n_days], name="Actual Temp (°C)", line=dict(color="#A8958D", width=1.6)))
        fig_f.add_trace(go.Scatter(x=test_dates[:n_days], y=base_c[:n_days], name="Baseline GRU(32)", line=dict(color=PALETTE["bronze"], width=1.6, dash="dot")))
        fig_f.add_trace(go.Scatter(x=test_dates[:n_days], y=enh_c[:n_days], name="Enhanced Seasonal Conv-GRU", line=dict(color=PALETTE["red"], width=2.2)))
        fig_f.update_layout(xaxis_title="Date", yaxis_title="Minimum Temp (°C)", xaxis_rangeslider_visible=True)
        apply_atelier_theme(fig_f, "Melbourne Test Set Forecast Comparison (1989–1990)", height=410)
        st.plotly_chart(fig_f, width="stretch")

    with tab_res:
        c_r1, c_r2 = st.columns(2)
        with c_r1:
            err_base = y_test_c - base_c
            err_enh = y_test_c - enh_c
            fig_e = go.Figure()
            fig_e.add_trace(go.Histogram(x=err_base, name="Baseline GRU Error", opacity=0.45, marker_color=PALETTE["bronze"], nbinsx=35))
            fig_e.add_trace(go.Histogram(x=err_enh, name="Enhanced Conv-GRU Error", opacity=0.78, marker_color=PALETTE["red"], nbinsx=35))
            fig_e.update_layout(barmode="overlay", xaxis_title="Forecast Residual (Actual - Predicted °C)", yaxis_title="Count")
            apply_atelier_theme(fig_e, "Forecast Residual Distribution", height=330)
            st.plotly_chart(fig_e, width="stretch")

        with c_r2:
            fig_l = go.Figure()
            fig_l.add_trace(go.Scatter(y=s4["enh_history"]["val_loss"], name="Enhanced Val MSE", line=dict(color=PALETTE["red"], width=2.4)))
            fig_l.add_trace(go.Scatter(y=s4["base_history"]["val_loss"], name="Baseline Val MSE", line=dict(color=PALETTE["bronze"], width=2.0, dash="dash")))
            fig_l.update_layout(xaxis_title="Epoch", yaxis_title="Validation MSE (Scaled)")
            apply_atelier_theme(fig_l, "Validation Convergence Curve", height=330)
            st.plotly_chart(fig_l, width="stretch")
