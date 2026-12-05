# Deep Learning & Computer Vision Studiov · Sohail Ansari

Five reproducible Deep Learning and Computer Vision mini-projects upgraded for **higher accuracy** and packaged with a bespoke dark-espresso, obsidian-black, and crimson **Streamlit Interactive Studio** (`app.py`) featuring React + Framer Motion cursor-reactive animations.

**Author:** Sohail Ansari

## Baseline vs. Enhanced Accuracy Results

| Step / Topic | Baseline Result | Enhanced Architecture / Upgrade | Enhanced Result |
|---|---|---|---|
| **01 · Wine ANN** | **94.44%** (34/36) | `13→64→32→3` + L2 + BatchNorm + Dropout + ReduceLROnPlateau | **100.00%** (36/36) |
| **02 · OpenCV Vision** | Haar (`minNeighbors=5`) | LAB CLAHE + Canny/Sobel + Eye-Cascade False-Positive Gate | **0 False Positives** |
| **03 · MNIST CNN** | ANN **95.47%** · CNN **97.28%** (109 err) | Double-Conv VGG blocks + BatchNorm + Dropout + Affine Augmentation | **99.12%** (35 err · 85 rescued) |
| **04 · Melbourne RNN** | Naive **2.486 °C** · GRU **2.309 °C** | Seasonal `sin/cos(DOY)` + Causal `Conv1D(32)` + Stacked `GRU(48→24)` | **2.130 °C RMSE** |
| **05 · Transformer QA** | DistilBERT SQuAD v1.1 **9/10 (90%)** | Multilingual `timpal0l/mdeberta-v3-base-squad2` (SQuAD v2.0 abstention) | **10/10 (100%)** |

## Interactive Streamlit Studio (`app.py`)

Features a custom dark-brown / black / crimson interface (`.streamlit/config.toml` + `components/motion_hero/` React & Framer Motion stage + mouse spotlight/3D tilt + Plotly dark telemetry):
1. **00 · Overview:** Before-vs-after KPIs, accuracy progression charts, temperature RMSE ladder, and engineering blueprints.
2. **01 · Wine ANN:** Live 13-feature chemical sliders, preset/hard-case loaders, Softmax distribution, and 2D PCA manifold.
3. **02 · OpenCV Vision:** Real-time HSV masking, morphology, Sobel/Canny edges, CLAHE toggle, custom image upload, and Haar + Eye-Cascade sensitivity sweep.
4. **03 · MNIST CNN:** Custom HTML5 drawing pad, rescued-digit inspector, rotation/noise stress-test, 3-model live showdown, and live `conv1` activation heatmaps.
5. **04 · Melbourne GRU:** Interactive 1989–1990 Plotly explorer + 30-day what-if temperature anomaly simulator.
6. **05 · Transformer NLP:** Extractive QA duel (SQuAD v1.1 vs v2.0 with inline evidence highlighting), Fill-Mask token chart, and DistilGPT2 temperature lab.

## How to Run Locally

Use the `tensorflow-env` Python environment (`D:\PythonEnvironments\tensorflow-env`):

```powershell
conda activate D:\PythonEnvironments\tensorflow-env
streamlit run app.py
```

Or run directly without activating conda:

```powershell
& "D:\PythonEnvironments\tensorflow-env\Scripts\streamlit.exe" run app.py --server.port 8501
```

Then open **http://localhost:8501** in your browser.
