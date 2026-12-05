import os
import json
import warnings

if os.path.exists("D:/hf_cache"):
    os.environ.setdefault("HF_HOME", "D:/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")

import streamlit as st
import tensorflow as tf
from tensorflow import keras
from transformers import pipeline

from components.motion_hero import render_motion_hero
from src.ui_styles import inject_atelier_css, inject_mouse_motion_fx
from src.data_utils import load_wine_bundle, load_melbourne_bundle
from src.views.overview import render_overview
from src.views.wine_lab import render_wine_lab
from src.views.opencv_lab import render_opencv_lab
from src.views.mnist_lab import render_mnist_lab
from src.views.melbourne_lab import render_melbourne_lab
from src.views.nlp_lab import render_nlp_lab

st.set_page_config(
    page_title="Sohail Ansari · Deep Learning Studio",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_atelier_css()
inject_mouse_motion_fx()


@st.cache_data(show_spinner=False)
def get_metrics():
    with open("outputs/benchmark_metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def get_wine_data():
    return load_wine_bundle()


@st.cache_data(show_spinner=False)
def get_mnist_test():
    _, (X_te_full, y_te_full) = keras.datasets.mnist.load_data()
    X_test_m = X_te_full[:4000].astype("float32").reshape(-1, 28, 28, 1) / 255.0
    y_test_m = y_te_full[:4000]
    return X_test_m, y_test_m


@st.cache_data(show_spinner=False)
def get_melbourne_data():
    return load_melbourne_bundle(look_back=30)


@st.cache_resource(show_spinner=False)
def get_keras_models():
    return {
        "wine_enh": keras.models.load_model("ann_wine_model.h5", compile=False),
        "wine_base": keras.models.load_model("outputs/baselines/ann_wine_baseline.h5", compile=False),
        "cnn_enh": keras.models.load_model("cnn_mnist_model.h5", compile=False),
        "cnn_base": keras.models.load_model("outputs/baselines/cnn_mnist_baseline.h5", compile=False),
        "ann_mnist": keras.models.load_model("outputs/baselines/ann_mnist_baseline.h5", compile=False),
        "rnn_enh": keras.models.load_model("rnn_temperature_model.h5", compile=False),
    }


@st.cache_resource(show_spinner="Initializing Hugging Face Transformers (DistilBERT, mDeBERTa-v3 SQuAD v2, DistilGPT2)...")
def get_nlp_pipelines():
    qa_v1 = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
    qa_v2 = pipeline("question-answering", model="timpal0l/mdeberta-v3-base-squad2")
    unmasker = pipeline("fill-mask", model="distilbert-base-uncased")
    text_gen = pipeline("text-generation", model="distilgpt2")
    return qa_v1, qa_v2, unmasker, text_gen


metrics = get_metrics()
models = get_keras_models()

s1 = metrics["step1_wine"]
s3 = metrics["step3_mnist"]
s4 = metrics["step4_melbourne"]
s5 = metrics["step5_qa"]

with st.sidebar:
    st.markdown(
        """
        <div style="padding:8px 4px 12px 4px;">
          <div style="font-family:'JetBrains Mono',monospace; font-size:0.70rem; letter-spacing:0.14em; color:#EF4444; text-transform:uppercase;">
            AUTHORED BY
          </div>
          <div style="font-family:'Space Grotesk',sans-serif; font-size:1.30rem; font-weight:700; color:#F5EFEA; margin-top:2px;">
            Sohail Ansari
          </div>
          <div style="font-size:0.78rem; color:#A8958D; margin-top:2px;">
            Deep Learning &amp; Vision Studio · Set C
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="glass-panel" style="padding:12px 14px; font-size:0.81rem;">
          <div style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:#A8958D; letter-spacing:0.1em; margin-bottom:8px;">MODEL BENCHMARKS</div>
          <div style="display:flex; justify-content:space-between; margin-bottom:7px;">
            <span style="color:#C8B9B2;">01 Wine ANN</span>
            <span style="font-family:'JetBrains Mono',monospace; color:#EF4444; font-weight:700;">{s1['baseline_acc']*100:.1f}% -> {s1['enhanced_acc']*100:.1f}%</span>
          </div>
          <div style="display:flex; justify-content:space-between; margin-bottom:7px;">
            <span style="color:#C8B9B2;">03 MNIST CNN</span>
            <span style="font-family:'JetBrains Mono',monospace; color:#F87171; font-weight:700;">{s3['cnn_base_acc']*100:.2f}% -> {s3['cnn_enh_acc']*100:.2f}%</span>
          </div>
          <div style="display:flex; justify-content:space-between; margin-bottom:7px;">
            <span style="color:#C8B9B2;">04 Melbourne</span>
            <span style="font-family:'JetBrains Mono',monospace; color:#C2886D; font-weight:700;">{s4['baseline_rmse']:.2f}° -> {s4['enhanced_rmse']:.2f}°C</span>
          </div>
          <div style="display:flex; justify-content:space-between;">
            <span style="color:#C8B9B2;">05 SQuAD QA</span>
            <span style="font-family:'JetBrains Mono',monospace; color:#F5EFEA; font-weight:700;">{s5['v1_correct']}/10 -> {s5['v2_correct']}/10</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Engineering Notes", expanded=False):
        st.markdown(
            """
            - **Inductive Bias:** Weight sharing lets CNNs beat flat ANNs cleanly while augmentation + BatchNorm cut MNIST errors by 67.9%.
            - **No-Leakage Discipline:** All scalers and augmentations are fit strictly on training partitions.
            - **Sequence Hybrids:** Cyclical `sin/cos` DOY + causal `Conv1D` + stacked `GRU` beats naive persistence by 0.356 °C RMSE.
            - **Abstention & Hinglish:** Multilingual `mDeBERTa-v3` SQuAD v2.0 resolves unanswerable hallucination and Hinglish confidence.
            """
        )

    st.markdown(
        """
        <div style="margin-top:12px; padding:11px 13px; border-radius:12px; background:rgba(22,16,14,0.75); border:1px solid rgba(220,38,38,0.22); font-size:0.76rem; color:#A8958D;">
          <b style="color:#F5EFEA;">Developer:</b> Sohail Ansari<br/>
          <b style="color:#F5EFEA;">Engine:</b> TensorFlow {tfv} · Streamlit<br/>
          <b style="color:#F5EFEA;">Models:</b> <code>ann_wine_model.h5</code>, <code>cnn_mnist_model.h5</code>, <code>rnn_temperature_model.h5</code>
        </div>
        """.format(tfv=tf.__version__),
        unsafe_allow_html=True,
    )

# Interactive React + Framer Motion Hero Stage
render_motion_hero(
    author="Sohail Ansari",
    metrics_summary={
        "wine": f"{s1['enhanced_acc']*100:.2f}%",
        "mnist": f"{s3['cnn_enh_acc']*100:.2f}%",
        "temp": f"{s4['enhanced_rmse']:.3f} °C",
        "qa": f"{s5['v2_correct']}/{s5['total']}",
    },
)

NAV_OPTIONS = [
    "00 · Overview",
    "01 · Wine ANN",
    "02 · OpenCV Vision",
    "03 · MNIST CNN",
    "04 · Melbourne GRU",
    "05 · Transformer NLP",
]

active_page = st.radio(
    "Studio Module",
    NAV_OPTIONS,
    horizontal=True,
    label_visibility="collapsed",
    key="studio_nav",
)

if active_page == NAV_OPTIONS[0]:
    render_overview(metrics)
elif active_page == NAV_OPTIONS[1]:
    wine_bundle = get_wine_data()
    render_wine_lab(wine_bundle, models["wine_enh"], models["wine_base"], metrics)
elif active_page == NAV_OPTIONS[2]:
    render_opencv_lab()
elif active_page == NAV_OPTIONS[3]:
    X_test_m, y_test_m = get_mnist_test()
    render_mnist_lab(X_test_m, y_test_m, models["cnn_enh"], models["cnn_base"], models["ann_mnist"], metrics)
elif active_page == NAV_OPTIONS[4]:
    mel_bundle = get_melbourne_data()
    render_melbourne_lab(mel_bundle, models["rnn_enh"], metrics)
elif active_page == NAV_OPTIONS[5]:
    qa_v1, qa_v2, unmasker, text_gen = get_nlp_pipelines()
    render_nlp_lab(qa_v1, qa_v2, unmasker, text_gen, metrics)
