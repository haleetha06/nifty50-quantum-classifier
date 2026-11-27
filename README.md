# Regime-Aware NIFTY 50 Market Direction Classification Using a Qiskit Variational Quantum Classifier (VQC)

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3119/)
[![Qiskit 2.4.2](https://img.shields.io/badge/Qiskit-2.4.2-6129A0.svg)](https://qiskit.org/)
[![Qiskit ML 0.9.1](https://img.shields.io/badge/Qiskit--ML-0.9.1-8A2BE2.svg)](https://qiskit-community.github.io/qiskit-machine-learning/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 1. Project Objective
This repository implements a rigorous, reproducible machine-learning and quantum-machine-learning (QML) research prototype designed to classify the next-day market direction of the **NIFTY 50** equity index using:
1. A 4-qubit **Variational Quantum Classifier (VQC)** built with modern Qiskit 2.x and Qiskit Machine Learning.
2. A classical **Support Vector Machine (SVM)** baseline with an RBF kernel.

The primary task is binary direction classification:
- **`UP = 1`** if $\text{Close}_{t+1} > \text{Close}_t$
- **`DOWN = 0`** otherwise

The study is strictly empirical. It predicts market direction—not price levels, profitability, or trading strategies—and tests whether a small parameterized quantum circuit can extract predictive directional signals comparable to a classical SVM.

---

## 2. Research Questions
1. **Primary Research Question**:
   > Can a 4-qubit Qiskit-based Variational Quantum Classifier classify next-day NIFTY 50 market direction, and how does its performance compare with an RBF Support Vector Machine baseline trained on the exact same population?
2. **Secondary Research Question**:
   > Does VQC classification performance vary systematically across different market-volatility regimes (Low, Medium, High)?

---

## 3. Dataset Source & Validation
The dataset consists exclusively of official daily historical index records from the National Stock Exchange of India (NSE) covering **January 1, 2015 to September 22, 2026** (2,905 raw daily observations across 12 yearly CSV files stored in `data/raw/`).

- **Raw Fields**: `Index Name`, `Date`, `Open`, `High`, `Low`, `Close`
- **Duplicate Trading Dates**: Exactly 0
- **Missing OHLC Values**: Exactly 0
- **Combined Clean File**: `data/processed/nifty50_combined.csv`

---

## 4. Feature Engineering & Target Definition
To feed a 4-qubit quantum circuit without dimensionality inflation, exactly **four primary causal indicators** are engineered at trading day $t$:

| Feature | Mathematical Definition | Financial Representation |
| :--- | :--- | :--- |
| **Daily Return** | $Return_t = \frac{Close_t - Close_{t-1}}{Close_{t-1}}$ | Short-term price change |
| **20-Day Volatility** | $\sigma_{20, t} = \text{std}(Return_{t-19}, \dots, Return_t)$ | Recent market variability |
| **14-Day RSI** | Relative Strength Index (Wilder's EMA $\alpha=1/14$) | Momentum & overbought/oversold dynamics |
| **10-Day MA Deviation** | $MADev_{10, t} = \frac{Close_t - SMA10_t}{SMA10_t}$ | Detrended distance from 10-day moving average |

- **Target**: $\text{Target}_t = (\text{Close}_{t+1} > \text{Close}_t)$
- The first 20 trading days are discarded for rolling indicator warmup.
- The final day (2026-09-22) is discarded because its future closing price is unknown.
- **Total usable observations**: **2,884 days**.

---

## 5. Strict Temporal Leakage Prevention
To guarantee valid time-series benchmarking:
1. **No Future Lookahead**: Indicators use only backward-looking causal rolling windows ($t-k+1$ to $t$).
2. **Strict Chronological Splits**: No random shuffling of observations.
3. **Train-Only Scaling**: The primary `StandardScaler` is fitted **strictly on the primary training subset**. Validation and test data are scaled using this fixed training transformation.
4. **Train-Only Regime Thresholds**: Volatility percentiles (33rd and 67th) are derived exclusively from the primary training subset.
5. **No Test Peeking**: The final test set (2025–2026) is evaluated once per model after all training is complete.

---

## 6. Chronological Data Splits & Fairness Protocol

```
2015-01-30                               2022-12-30   2023-01-02       2024-12-31   2025-01-01       2026-09-21
|=================== TRAIN ===================|======== VALIDATION ========|=========== TEST ===========|
[Primary Subset: N=300]                                   (N=495)                       (N=427)
```

- **Full Train Period**: `2015-01-30` to `2022-12-30` (1,962 samples: 1,050 UP / 912 DOWN)
- **Primary Training Subset ($N=300$)**: First 300 trading days (`2015-01-30` to `2016-04-20`: 146 UP / 154 DOWN)
- **Validation Set ($N=495$)**: `2023-01-02` to `2024-12-31` (278 UP / 217 DOWN)
- **Test Set ($N=427$)**: `2025-01-01` to `2026-09-21` (212 UP / 215 DOWN)

### Scientific Fairness Guarantee
- **Primary Comparison**: Both the **Primary SVM** and **Primary VQC** are trained on the **exact same 300-sample chronological subset** using the exact same primary scaler.
- **Secondary Benchmark**: A secondary `SVM-Full` model trained on all 1,962 training samples is reported separately as an upper-bound classical reference.

---

## 7. Model Architectures

### Classical Baseline: Support Vector Classifier (SVM)
- **Library**: `scikit-learn` (`sklearn.svm.SVC`)
- **Kernel**: Radial Basis Function (`rbf`)
- **Hyperparameters**: $C = 1.0$, $\gamma = \text{"scale"}$ (fixed baseline, no hyperparameter search)
- **Random Seed**: `42`

### Quantum Model: 4-Qubit Variational Quantum Classifier (VQC)
- **Framework**: Qiskit 2.4.2 & Qiskit Machine Learning 0.9.1
- **Feature Map**: Modern Qiskit 2.x functional API `qiskit.circuit.library.zz_feature_map(feature_dimension=4, reps=1, entanglement='linear')`
- **Variational Ansatz**: Modern Qiskit 2.x functional API `qiskit.circuit.library.real_amplitudes(num_qubits=4, reps=1, entanglement='linear')`
- **Trainable Parameters**: Exactly **8 parameters** ($R_y(\theta)$ rotation angles across 4 qubits and 1 layer)
- **Entanglement**: Linear $CX$ gates between adjacent qubits
- **Simulation**: `QMLSampler(shots=None)` in exact statevector simulation mode
- **Classical Optimizer**: `COBYLA(maxiter=80, tol=1e-4)` from `qiskit_algorithms.optimizers`
- **Initial Point**: Deterministic parameter vector generated via seed `42`

---

## 8. Empirical Results

### Final Test Set Performance (2025-01-01 to 2026-09-21, N=427)

| Model | Training Population | Accuracy | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Primary SVM** | Exact Primary Subset ($N=300$) | **0.5386** | **0.5688** | 0.2925 | 0.3863 |
| **Primary VQC** | Exact Primary Subset ($N=300$) | 0.4941 | 0.4908 | **0.5047** | **0.4977** |
| *Secondary SVM-Full* | Full Training Period ($N=1,962$) | 0.5269 | 0.5176 | 0.6934 | 0.5927 |

#### Key Analytical Findings:
1. **Balanced Recall vs Conservative Precision**: The Primary SVM exhibited conservative behavior, predicting DOWN more often (Recall on UP: 0.2925, F1: 0.3863). The Primary VQC produced balanced directional predictions, yielding a higher **F1-Score (0.4977)** on the primary population.
2. **Sample Efficiency**: Scaling the classical model to 1,962 samples (`SVM-Full`) increased F1 to 0.5927, confirming the importance of historical training depth in noisy financial time series.

### Volatility-Regime Analysis (Test Set Breakdown)
Using fixed training thresholds (Low $\le 0.008780$, Medium $0.008780 < \sigma \le 0.010569$, High $> 0.010569$):

| Regime | Test Samples | SVM Accuracy | VQC Accuracy | SVM F1 | VQC F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Low Volatility** | 319 | **0.5486** | 0.4984 | 0.2258 | **0.4839** |
| **Medium Volatility** | 34 | **0.5588** | **0.5588** | **0.6154** | **0.6154** |
| **High Volatility** | 74 | **0.4865** | 0.4459 | **0.6042** | 0.4938 |

- In the **Medium Volatility regime**, both SVM and VQC matched performance identically with **55.88% accuracy and 0.6154 F1-score**.
- In the **Low Volatility regime**, VQC achieved significantly higher F1 (0.4839 vs 0.2258) due to better balanced class recall.

---

## 9. Generated Figures (`results/figures/`)
All figures are saved in high resolution (300 DPI) for capstone presentation:
1. `nifty50_timeline.png`: Historical closing price of the NIFTY 50 index (2015–2026).
2. `target_distribution.png`: UP/DOWN class distribution across train, validation, and test splits.
3. `split_timeline.png`: Chronological partitions highlighting the primary training window.
4. `vqc_loss_history.png`: COBYLA classical optimizer convergence curve over 80 iterations.
5. `metric_comparison.png`: Bar chart comparing Accuracy, Precision, Recall, and F1 across models.
6. `svm_confusion_matrix.png`: Confusion matrix heatmap for the Primary SVM baseline.
7. `vqc_confusion_matrix.png`: Confusion matrix heatmap for the Primary VQC.
8. `regime_comparison.png`: Side-by-side Accuracy and F1 breakdown across volatility regimes.
9. `vqc_circuit.png`: High-resolution circuit diagram showing 4 qubits, `zz_feature_map`, `real_amplitudes`, and entanglers.

---

## 10. Repository Structure

```
nifty50-quantum-classifier/
├── PROJECT_SPEC.md                    # Formal research specification
├── requirements.txt                   # Pinned dependency versions
├── README.md                          # Comprehensive documentation
├── data/
│   ├── raw/                           # 12 Raw official NIFTY 50 CSV files
│   └── processed/
│       └── nifty50_combined.csv       # Concatenated and validated dataset
├── src/
│   ├── __init__.py
│   ├── data_loader.py                 # Data ingestion & integrity checks
│   ├── feature_engineering.py         # 4 causal indicators & target creation
│   ├── preprocessing.py               # Chronological splitting & train-only scaling
│   ├── classical_model.py             # Fixed SVM baseline & secondary SVM-Full
│   ├── qiskit_vqc.py                  # 4-qubit modern Qiskit VQC architecture
│   ├── regime_analysis.py             # Empirical volatility regime segmentation
│   ├── evaluation.py                  # Metrics, classification reports & 9 plots
│   └── main.py                        # Single-command end-to-end pipeline
└── results/
    ├── figures/                       # 9 Presentation-ready PNG figures
    ├── metrics/                       # model_comparison.csv, regime_comparison.csv, etc.
    └── models/                        # Serialized scaler, SVM models, and VQC weights
```

---

## 11. How to Reproduce
Run the entire pipeline end-to-end with a single command:

```bash
python -m src.main
```

Expected execution runtime: **~65–70 seconds** on a standard laptop.

---

## 12. Streamlit Dashboard

Launch with:

```bash
streamlit run app.py
```
*(or `python -m streamlit run app.py`)*

The Streamlit application is an inference-only academic demonstration interface. It loads the previously trained VQC artifacts and does not retrain the model.

---

## 13. Limitations & Ethical Notice
- **Non-Profitability**: Binary directional classification accuracy in financial time series does not translate directly to trading profitability due to execution costs, slippage, and spread.
- **No Quantum Superiority Claim**: The experimental results demonstrate functional execution of a Variational Quantum Classifier on simulated statevectors; they do not claim quantum supremacy or advantage over optimized deep learning models.
- **Regime Analysis**: Volatility-regime breakdowns are descriptive post-hoc observations, not causal mechanisms.
