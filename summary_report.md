# Deep Learning Practical Exam (Set C) — Summary Report

## Five Tasks and Datasets
This project implements five standalone Deep Learning and Computer Vision mini-projects in a single reproducible notebook (`DeepLearning_Practical_Exam_SetC.ipynb`):

1. **ANN (Tabular Classification):** Multi-class classification on the scikit-learn **Wine Recognition dataset** (178 samples, 13 chemical features, 3 cultivars) using a 13→16→8→3 Keras Sequential network with `StandardScaler` fit strictly on training data and Softmax output.
2. **OpenCV (Image Processing & Detection):** Colour-space and edge pipelines across five `scikit-image` RGB images (`astronaut`, `coffee`, `chelsea`, `rocket`, `colorwheel`), performing 256×256 resizing, BGR→HSV conversion, warm orange/red HSV masking, 5×5 erosion+dilation morphology, Sobel X/Y edge detection, and Haar-cascade frontal face detection.
3. **CNN vs ANN Baseline (Image Classification):** Digit recognition on 20,000 training and 4,000 test samples from **MNIST** (28×28 grayscale, 10 classes), comparing a two-block Conv2D+MaxPooling CNN against a flattened Dense ANN baseline, visualising layer-1 feature maps and misclassifications.
4. **RNN / GRU (Time-Series Forecasting):** Univariate forecasting on **Melbourne Daily Minimum Temperatures** (3,650 days, 1981–1990) using a chronological 80/20 split, `MinMaxScaler` fit on training data only, 30-day look-back windows, and a `GRU(32)` network evaluated against a naive persistence baseline and an `LSTM(32)` comparison.
5. **Transformers (Pre-trained NLP Inference):** Zero-shot inference via Hugging Face pipelines (`distilbert-base-uncased` fill-mask, `distilbert-base-cased-distilled-squad` extractive QA, and `distilgpt2` text generation) on five India-themed paragraphs (ISRO, Taj Mahal, Indian Railways, UPI, Mumbai), including unanswerable and Hinglish questions.

## Key Concepts Learned
Comparing **inductive bias and parameter efficiency** across architectures stood out most. On MNIST, local weight sharing let the CNN beat the ANN using roughly half the parameters (**56,714** vs **109,386**). Likewise, probing **extractive QA failure modes**—where a SQuAD v1.1 model forced the span `"1983"` on an unanswerable Taj Mahal query yet answered Hinglish *"ISRO ka headquarters kahan hai?"* correctly at low confidence (`0.0664`)—highlighted how tokenization and training assumptions shape model behaviour.

## Results Achieved
- **Step 1 (Wine ANN):** **94.44%** test accuracy (34/36 correct), saved to `ann_wine_model.h5`.
- **Step 2 (OpenCV):** Saved all 25 processed images, 5×5 summary grid, and detections in `outputs/`; detected **1** face on `astronaut` (`minNeighbors=5`) and showed false-positive suppression from `minNeighbors=2` (2 detections) to `8` (1 detection).
- **Step 3 (MNIST CNN vs ANN):** CNN achieved **97.60%** accuracy vs **95.35%** for the ANN baseline, saved to `cnn_mnist_model.h5`.
- **Step 4 (Melbourne GRU):** Reached **2.2951 °C RMSE** (1.8167 °C MAE), beating the naive baseline (**2.4859 °C RMSE**, 1.9513 °C MAE) and matching `LSTM(32)` (2.2936 °C RMSE), saved to `rnn_temperature_model.h5`.
- **Step 5 (Transformers):** Achieved **9/10 (90%)** QA accuracy and showed coherence vs noise trade-offs between `temperature=0.5` and `1.5` in `distilgpt2`.

## Next Steps
With more time and GPU compute, I would build a **multilingual ed-tech doubt-solver** pairing a CNN handwritten-equation OCR front-end with a Retrieval-Augmented Generation (RAG) textbook pipeline using SQuAD v2.0 abstention and multilingual embeddings for Hinglish queries.
