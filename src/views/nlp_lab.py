import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_utils import INDIA_PARAGRAPHS, MASKED_EXAMPLES, GEN_PROMPTS
from src.ui_styles import render_kpi_card, render_section_header, render_architecture_ribbon
from src.plotly_theme import apply_atelier_theme, PALETTE


def _highlight_span(text: str, answer: str) -> str:
    if not answer or answer.startswith("[ABSTAINED"):
        return html.escape(text)
    escaped = html.escape(text)
    ans_esc = html.escape(answer.strip())
    idx = escaped.lower().find(ans_esc.lower())
    if idx == -1:
        return escaped
    before = escaped[:idx]
    match = escaped[idx : idx + len(ans_esc)]
    after = escaped[idx + len(ans_esc) :]
    return f'{before}<span class="qa-highlight">{match}</span>{after}'


def render_nlp_lab(qa_v1, qa_v2, unmasker, text_gen, metrics: dict):
    s5 = metrics["step5_qa"]

    render_section_header(
        "SECTION 05 · TRANSFORMER NLP SUITE",
        "Extractive QA (SQuAD v2.0), Fill-Mask & Causal Text Generation",
        "Compare SQuAD v1.1 DistilBERT (9/10) against multilingual mDeBERTa-v3 SQuAD v2.0 (10/10) with native unanswerable abstention and Hinglish understanding.",
    )

    render_architecture_ribbon([
        ("Bidirectional Encoder", "DistilBERT Fill-Mask", PALETTE["sky"]),
        ("SQuAD v1.1 Baseline", "Always Extracts Span (9/10)", PALETTE["cerulean"]),
        ("mDeBERTa-v3 SQuAD v2", "Abstention + Hinglish (10/10)", PALETTE["cobalt"]),
        ("Causal Decoder", "DistilGPT2 Temperature Sweep", PALETTE["navy"]),
    ])

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("mDeBERTa-v3 SQuAD v2", f"{s5['v2_correct']}/{s5['total']} ({s5['v2_acc']*100:.0f}%)", "100% Benchmark Suite", PALETTE["cobalt"])
    with k2:
        render_kpi_card("DistilBERT SQuAD v1", f"{s5['v1_correct']}/{s5['total']} ({s5['v1_acc']*100:.0f}%)", "Forced span on Q4", PALETTE["sky"])
    with k3:
        q2_row = next(r for r in s5["rows"] if r["id"] == "Q2")
        render_kpi_card("Hinglish Q2 Score", f"{q2_row['v2_score']*100:.1f}%", f"vs {q2_row['v1_score']*100:.2f}% DistilBERT", PALETTE["cerulean"])
    with k4:
        q4_row = next(r for r in s5["rows"] if r["id"] == "Q4")
        render_kpi_card("Unanswerable Q4", "ABSTAINED", f"Confidence {q4_row['v2_score']*100:.1f}%", PALETTE["navy"])

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    tab_qa, tab_mask, tab_gen = st.tabs([
        "Extractive QA & Abstention Duel",
        "Fill-Mask Token Explorer",
        "Causal Text Generator (Temperature Lab)",
    ])

    with tab_qa:
        topic_choice = st.selectbox("Select Knowledge Paragraph", list(INDIA_PARAGRAPHS.keys()) + ["Custom Context..."])
        if topic_choice == "Custom Context...":
            context_txt = st.text_area("Context Passage", value=INDIA_PARAGRAPHS["ISRO"], height=125)
        else:
            context_txt = INDIA_PARAGRAPHS[topic_choice]

        preset_qs = {
            "ISRO": "ISRO ka headquarters kahan hai?",
            "Taj Mahal": "How many tourists visit the Taj Mahal each year?",
            "Indian Railways": "Between which two places did India's first passenger train run?",
            "UPI": "Who regulates the UPI payment system?",
            "Mumbai": "Which state has Mumbai as its capital city?",
        }
        default_q = preset_qs.get(topic_choice, "When was ISRO founded?")
        c_q1, c_q2, c_q3 = st.columns([2.2, 0.9, 0.9], gap="small")
        if "custom_q" not in st.session_state:
            st.session_state.custom_q = default_q
        if c_q2.button("Hinglish Probe", width="stretch"):
            st.session_state.custom_q = "ISRO ka headquarters kahan hai?"
        if c_q3.button("Unanswerable Probe", width="stretch"):
            st.session_state.custom_q = "How many tourists visit the Taj Mahal each year?"

        question_txt = c_q1.text_input("Ask a Question (English, Hinglish, or Unanswerable)", value=default_q if topic_choice != "ISRO" else st.session_state.custom_q)

        if question_txt.strip() and context_txt.strip():
            r_v1 = qa_v1(question=question_txt, context=context_txt)
            r_v2 = qa_v2(question=question_txt, context=context_txt, handle_impossible_answer=True)
            ans2 = r_v2["answer"].strip()
            is_abstained = ans2 == ""

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            col_v1, col_v2 = st.columns(2, gap="large")
            with col_v1:
                st.markdown(
                    f"""
                    <div class="classic-card" style="border-top: 3px solid #89ADD9;">
                      <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#5A718B; text-transform:uppercase;">Baseline · DistilBERT SQuAD v1.1</div>
                      <div style="font-family:'Libre Baskerville',Georgia,serif; font-size:1.30rem; font-weight:700; color:#1E3A5F; margin:6px 0;">
                        {html.escape(r_v1['answer'])}
                      </div>
                      <div style="font-family:'JetBrains Mono',monospace; font-size:0.8rem; color:#5A718B;">Confidence: {r_v1['score']:.4f} (Cannot Abstain)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_v2:
                v2_disp = "ABSTAINED — Unanswerable from Context" if is_abstained else ans2
                v2_col = "#2B5B9E" if is_abstained else "#13263E"
                st.markdown(
                    f"""
                    <div class="classic-card" style="border-top: 3px solid {v2_col};">
                      <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#5A718B; text-transform:uppercase;">Enhanced · mDeBERTa-v3 SQuAD v2.0</div>
                      <div style="font-family:'Libre Baskerville',Georgia,serif; font-size:1.30rem; font-weight:700; color:{v2_col}; margin:6px 0;">
                        {html.escape(v2_disp)}
                      </div>
                      <div style="font-family:'JetBrains Mono',monospace; font-size:0.8rem; color:#5A718B;">Confidence: {r_v2['score']:.4f}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div class="classic-card" style="background:#FDFBF7;">
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#2B5B9E; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:8px;">Highlighted Evidence Span (Enhanced Model)</div>
                  <div style="font-size:0.97rem; line-height:1.72; color:#13263E;">{_highlight_span(context_txt, ans2)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Full 10-Question Benchmark Scoreboard (9/10 -> 10/10)", expanded=False):
            df_bench = pd.DataFrame(s5["rows"])
            st.dataframe(df_bench, width="stretch", hide_index=True)

            fig_qa = go.Figure()
            fig_qa.add_trace(go.Bar(name="DistilBERT v1.1", x=[r["id"] for r in s5["rows"]], y=[r["v1_score"] for r in s5["rows"]], marker_color=PALETTE["mist"]))
            fig_qa.add_trace(go.Bar(name="mDeBERTa-v3 SQuAD v2", x=[r["id"] for r in s5["rows"]], y=[r["v2_score"] for r in s5["rows"]], marker_color=PALETTE["cobalt"]))
            fig_qa.update_layout(barmode="group", yaxis_title="Confidence Score", yaxis_range=[0, 1.08])
            apply_atelier_theme(fig_qa, "Confidence Comparison Across Q1–Q10", height=310)
            st.plotly_chart(fig_qa, width="stretch")

    with tab_mask:
        mask_preset = st.selectbox("Select Masked Sentence or Write Your Own", MASKED_EXAMPLES + ["Custom Sentence..."])
        if mask_preset == "Custom Sentence...":
            mask_sent = st.text_input("Sentence containing [MASK]", value="Deep learning models learn patterns from [MASK].")
        else:
            mask_sent = st.text_input("Edit Masked Sentence", value=mask_preset)

        if "[MASK]" in mask_sent:
            preds = unmasker(mask_sent)[:5]
            tokens = [p["token_str"].strip() for p in preds]
            scores = [p["score"] * 100 for p in preds]

            fig_m = go.Figure(
                go.Bar(
                    x=scores[::-1],
                    y=tokens[::-1],
                    orientation="h",
                    marker=dict(color=scores[::-1], colorscale=[[0, "#D6E3F2"], [1, "#1E3A5F"]]),
                    text=[f"{s:.2f}%" for s in scores[::-1]],
                    textposition="auto",
                )
            )
            fig_m.update_layout(xaxis_title="Token Probability (%)", xaxis_range=[0, max(scores) * 1.2 + 5])
            apply_atelier_theme(fig_m, f"Top-5 Bidirectional Predictions · {mask_sent}", height=315)
            st.plotly_chart(fig_m, width="stretch")
        else:
            st.warning("Include `[MASK]` in the sentence to run DistilBERT fill-mask inference.")

    with tab_gen:
        g_col1, g_col2 = st.columns([1.0, 1.25], gap="large")
        with g_col1:
            prompt_sel = st.selectbox("Prompt Preset", GEN_PROMPTS + ["Custom Prompt..."])
            if prompt_sel == "Custom Prompt...":
                prompt_txt = st.text_input("Enter Prompt", value="Neural networks are transforming")
            else:
                prompt_txt = st.text_input("Edit Prompt", value=prompt_sel)
            temp_val = st.slider("Sampling Temperature (T)", 0.2, 1.8, 0.7, step=0.1)
            max_toks = st.slider("Max New Tokens", 15, 60, 32, step=5)
            run_gen = st.button("Generate Continuations", width="stretch")

        with g_col2:
            if run_gen or "gen_cache" not in st.session_state:
                out_main = text_gen(prompt_txt, max_new_tokens=max_toks, do_sample=True, temperature=float(temp_val))[0]["generated_text"]
                out_low = text_gen(prompt_txt, max_new_tokens=max_toks, do_sample=True, temperature=0.4)[0]["generated_text"]
                out_high = text_gen(prompt_txt, max_new_tokens=max_toks, do_sample=True, temperature=1.5)[0]["generated_text"]
                st.session_state.gen_cache = (temp_val, out_main, out_low, out_high)

            t_used, out_main, out_low, out_high = st.session_state.gen_cache
            st.markdown(
                f"""
                <div class="classic-card" style="border-left: 4px solid #2B5B9E;">
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#2B5B9E; text-transform:uppercase;">Selected Temperature (T = {t_used:.1f})</div>
                  <p style="margin:8px 0 0 0; font-size:0.95rem; color:#13263E; line-height:1.65;">{html.escape(out_main)}</p>
                </div>
                <div class="classic-card" style="border-left: 4px solid #1E3A5F;">
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#1E3A5F; text-transform:uppercase;">Conservative Reference (T = 0.4)</div>
                  <p style="margin:8px 0 0 0; font-size:0.91rem; color:#4B6480; line-height:1.6;">{html.escape(out_low)}</p>
                </div>
                <div class="classic-card" style="border-left: 4px solid #89ADD9;">
                  <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; color:#5A718B; text-transform:uppercase;">High-Entropy / Noisy Reference (T = 1.5)</div>
                  <p style="margin:8px 0 0 0; font-size:0.91rem; color:#4B6480; line-height:1.6;">{html.escape(out_high)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
