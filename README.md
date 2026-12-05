# Deep Learning Practical Exam — Set C

Five standalone, reproducible Deep Learning and Computer Vision mini-projects built in a single executed Jupyter notebook (`DeepLearning_Practical_Exam_SetC.ipynb`), with saved Keras models, OpenCV visual outputs, comparative metrics, and reflection.

## Steps & Datasets Covered

1. **Step 1 — ANN (Tabular Classification)**
   - **Dataset:** Wine Recognition Dataset (`sklearn.datasets.load_wine` / [UCI Wine Dataset](https://archive.ics.uci.edu/dataset/109/wine)) — 178 wines, 13 chemical features, 3 classes.
   - **Model:** Keras Sequential `13 -> 16 (ReLU) -> 8 (ReLU) -> 3 (Softmax)` saved to `ann_wine_model.h5`.
2. **Step 2 — OpenCV (Colour Spaces, Morphology, Edges & Face Detection)**
   - **Dataset:** 5 RGB images from `skimage.data` (`astronaut`, `coffee`, `chelsea`, `rocket`, `colorwheel`).
   - **Outputs:** 256×256 resized images, HSV conversions, HSV colour masks, 5×5 erosion+dilation morphology masks, Sobel X/Y edge maps, and Haar-cascade face detections saved in `outputs/`.
3. **Step 3 — CNN vs ANN Baseline (Image Classification)**
   - **Dataset:** MNIST Handwritten Digits (`tensorflow.keras.datasets.mnist`) — 20,000 training / 4,000 test samples (28×28 grayscale, 10 classes).
   - **Models:** Conv2D+MaxPooling CNN (`56,714` params) vs Dense ANN baseline (`109,386` params), feature map visualisation, and misclassified digits analysis; CNN saved to `cnn_mnist_model.h5`.
4. **Step 4 — RNN / GRU (Time-Series Forecasting)**
   - **Dataset:** [Daily Minimum Temperatures in Melbourne](https://raw.githubusercontent.com/jbrownlee/Datasets/master/daily-min-temperatures.csv) — 3,650 daily observations (1981–1990).
   - **Model:** `GRU(32) -> Dense(1)` with `look_back=30` compared against a naive persistence baseline (`t+1 = t`) and a bonus `LSTM(32)` model; GRU saved to `rnn_temperature_model.h5`.
5. **Step 5 — Hugging Face Transformers (Pre-trained NLP Inference)**
   - **Models:** `distilbert-base-uncased` (Fill-Mask), `distilbert-base-cased-distilled-squad` (Extractive QA on 5 India-themed paragraphs including 1 unanswerable and 1 Hinglish question), and `distilgpt2` (Causal Text Generation with `temperature=0.5` vs `1.5`).

## Results Summary

| Step / Topic | Task Type | Dataset Used | Key Metric | Result Achieved |
|---|---|---|---|---|
| **Step 1 — ANN** | Multi-class Classification | Wine Recognition (178 rows, 13 features) | Test Accuracy | **94.44%** (34/36) |
| **Step 2 — OpenCV** | Preprocessing & Face Detection | 5 `skimage` RGB images | Faces Detected | **1 face** (`astronaut`, `minNeighbors=5`) |
| **Step 3 — CNN** | Image Classification (CNN vs ANN) | MNIST (20,000 train / 4,000 test) | Test Accuracy | **CNN 97.60%** vs **ANN 95.35%** |
| **Step 4 — RNN (GRU)** | Time-series Regression | Melbourne Daily Min Temp (3,650 days) | Test RMSE (°C) | **GRU 2.295 °C** vs **Naive 2.486 °C** |
| **Step 5 — Transformers** | Pre-trained NLP Inference | 5 India paragraphs, 10 QA, 5 masks, 3 prompts | QA Accuracy (manual) | **9/10 (90%)** |

## Repository Structure

```text
deep-learning-practical-exam-set-c/
├── DeepLearning_Practical_Exam_SetC.ipynb   # Fully executed notebook (Steps 1–6)
├── ann_wine_model.h5                        # Saved Step 1 ANN model
├── cnn_mnist_model.h5                       # Saved Step 3 CNN model
├── rnn_temperature_model.h5                 # Saved Step 4 GRU model
├── outputs/                                 # Step 2 OpenCV processed images & grids
├── summary_report.md                        # ~450-word exam summary & reflection
├── requirements.txt                         # Python dependencies
└── README.md                                # Project documentation
```

## How to Install & Run

1. **Create/activate a Python 3.10–3.11 environment** and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. **Launch Jupyter and run all cells top-to-bottom:**
   ```bash
   jupyter notebook DeepLearning_Practical_Exam_SetC.ipynb
   ```
   *(First run downloads MNIST ~11 MB, Melbourne CSV ~68 KB, and Hugging Face DistilBERT/DistilGPT2 weights ~700 MB.)*

## Video Walkthrough

- **Recorded Video (Face + Screen):** *[Pending upload — paste your Google Drive ("Anyone with link can view") or YouTube Unlisted URL here before final submission]*
