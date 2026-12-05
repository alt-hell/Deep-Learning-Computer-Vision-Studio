# Deep Learning & Computer Vision Studio · Sohail Ansari

**Live Application:** [Open Interactive Studio]([https://alt-hell-deep-learning-computer-vision-studio-app-gtmae5.streamlit.app/](https://deep-learning-computer-vision-studio-lhiappxezxvpwswappww6cgg.streamlit.app/))  
Direct URL: https://alt-hell-deep-learning-computer-vision-studio-app-gtmae5.streamlit.app/

**Author:** Sohail Ansari

---

## Overview

Five Deep Learning and Computer Vision modules enhanced for higher generalization accuracy and published as a clean white-and-blue interactive web showcase with live model inference and interactive Plotly visualizations.

## Accuracy Results (Baseline vs. Enhanced)

| Module | Baseline Result | Enhanced Upgrade | Enhanced Result |
|---|---|---|---|
| **01 · Wine ANN** | **94.44%** (34/36) | `13→64→32→3` + L2 + BatchNorm + Dropout + ReduceLROnPlateau | **100.00%** (36/36) |
| **02 · OpenCV Vision** | Haar (`minNeighbors=5`) | LAB CLAHE + Canny/Sobel + Eye-Cascade Verification Gate | **0 False Positives** |
| **03 · MNIST CNN** | ANN **95.47%** · CNN **97.28%** | Double-Conv VGG blocks + BatchNorm + Dropout + Affine Augmentation | **99.12%** (85 digits rescued) |
| **04 · Melbourne RNN** | Naive **2.486 °C** · GRU **2.309 °C** | Cyclical `sin/cos(DOY)` + Causal `Conv1D(32)` + Stacked `GRU(48→24)` | **2.130 °C RMSE** |
| **05 · Transformer QA** | DistilBERT SQuAD v1.1 **9/10 (90%)** | Multilingual `mDeBERTa-v3` SQuAD v2.0 (native abstention + Hinglish) | **10/10 (100%)** |

## Interactive Modules Available in the Live App

- **00 · Overview:** Accuracy progression charts, temperature RMSE reduction, and architectural notes.
- **01 · Wine ANN:** Live 13-feature chemical sliders, Softmax probability distribution, and 2D PCA manifold.
- **02 · OpenCV Vision:** Real-time HSV masking, morphology, Sobel/Canny edges, CLAHE toggle, custom image upload, and Haar + Eye-Cascade sensitivity sweep.
- **03 · MNIST CNN:** Interactive digit drawing canvas, rescued-digit explorer, rotation/noise stress-test, 3-model live comparison, and `conv1` activation heatmaps.
- **04 · Melbourne GRU:** Interactive 1989–1990 forecast explorer and 30-day temperature anomaly simulator.
- **05 · Transformer NLP:** Extractive QA duel (SQuAD v1.1 vs v2.0 with inline evidence highlighting), Fill-Mask explorer, and DistilGPT2 temperature generator.
