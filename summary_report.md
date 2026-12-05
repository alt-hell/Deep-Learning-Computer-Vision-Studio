# Deep Learning  (Set C) — Summary Report

## Five Tasks and Datasets
This project implements and enhances five standalone Deep Learning and Computer Vision mini-projects (`DeepLearning_Practical_Exam_SetC.ipynb` and `app.py`):

1. **ANN (Tabular Classification):** Multi-class classification on the scikit-learn **Wine Recognition dataset** (178 samples, 13 chemical features, 3 cultivars), upgraded from a `13→16→8→3` baseline to a regularized `13→64→32→3` network with L2 decay, `BatchNormalization`, `Dropout`, and `ReduceLROnPlateau`.
2. **OpenCV (Image Processing & Detection):** Colour-space and edge pipelines across five `skimage` RGB images (`astronaut`, `coffee`, `chelsea`, `rocket`, `colorwheel`), enhanced with LAB-space **CLAHE**, tunable Canny/Sobel edges, and an **Eye-Cascade ROI verification gate** to suppress false positives.
3. **CNN vs ANN Baseline (Image Classification):** Digit recognition on 20,000 training and 4,000 test samples from **MNIST**, comparing a Dense ANN baseline (`95.47%`), a 2-block CNN (`97.28%`), and an **Augmented Double-Conv BatchNorm CNN (`99.12%`)**.
4. **RNN / GRU (Time-Series Forecasting):** Univariate and seasonal forecasting on **Melbourne Daily Minimum Temperatures** (3,650 days, 1981–1990) using a chronological 80/20 split, `MinMaxScaler` fit on training data only, 30-day look-back windows, cyclical `sin/cos(DOY)` features, and a causal `Conv1D + Stacked GRU(48→24)` network.
5. **Transformers (Pre-trained NLP Inference):** Zero-shot inference via Hugging Face pipelines (`distilbert-base-uncased` fill-mask, `distilgpt2` generation, and an Extractive QA upgrade from `distilbert-base-cased-distilled-squad` to multilingual `timpal0l/mdeberta-v3-base-squad2` for SQuAD v2.0 abstention and Hinglish support).

## Results Achieved (Baseline → Enhanced)
- **Step 1 (Wine ANN):** **94.44% → 100.00%** test accuracy (36/36 correct; 5-fold CV std halved from ±2.08% to ±1.12%), saved to `ann_wine_model.h5`.
- **Step 2 (OpenCV):** Eliminated background false positives even at `minNeighbors=2` via Eye-Cascade verification and LAB CLAHE contrast normalization.
- **Step 3 (MNIST CNN):** **95.47%** (ANN) → **97.28%** (Standard CNN, 109 errors) → **99.12%** (Enhanced CNN, 35 errors — rescuing **85** misclassified digits), saved to `cnn_mnist_model.h5`.
- **Step 4 (Melbourne RNN):** Naive **2.4859 °C RMSE** → Baseline `GRU(32)` **2.3090 °C RMSE** → Enhanced Seasonal `Conv1D + GRU` **2.1298 °C RMSE**, saved to `rnn_temperature_model.h5`.
- **Step 5 (Transformers QA):** **9/10 (90%) → 10/10 (100%)** QA accuracy, abstaining cleanly on the unanswerable Taj Mahal query (`0.9739` confidence) and answering Hinglish Q2 at `0.8748` confidence.

## Interactive Studio Delivery
All five models and visualizations are published in a custom dark-glassmorphic Streamlit application (`app.py`) featuring live Wine PCA projection, real-time OpenCV tuning, an interactive HTML5 MNIST drawing canvas with live `conv1` activation X-rays, a 30-day weather anomaly simulator, and live SQuAD v2.0 extractive QA highlighting.
