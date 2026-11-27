"""Next-Day NIFTY 50 Market Direction Classification Using a Variational Quantum Classifier (VQC)

Streamlit Academic Demonstration Interface (Inference & Research Explorer).
The existing research backend is locked. This app performs read-only loading and forward inference.
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt

# Qiskit and QML imports
from qiskit_machine_learning.algorithms import VQC
from qiskit_algorithms.optimizers import OptimizerResult
from src.qiskit_vqc import build_vqc_circuit, get_compatible_sampler
from src.feature_engineering import create_features_and_target, FEATURE_NAMES

# Page configuration
st.set_page_config(
    page_title="NIFTY 50 Quantum VQC Explorer",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling (Academic Dark Mode, Glassmorphic Cards)
st.markdown(
    """
    <style>
    /* Global Typography & Background */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Header card */
    .header-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    .header-title {
        font-size: 26px;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 6px;
    }
    .header-subtitle {
        font-size: 14px;
        color: #94a3b8;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .header-desc {
        font-size: 15px;
        color: #cbd5e1;
        line-height: 1.5;
        margin-bottom: 16px;
    }
    
    /* Chips row */
    .chip-container {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 10px;
    }
    .chip {
        background-color: rgba(56, 189, 248, 0.1);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 13px;
        font-weight: 600;
    }
    .chip-purple {
        background-color: rgba(168, 85, 247, 0.1);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.3);
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 13px;
        font-weight: 600;
    }
    
    /* Generic Card */
    .glass-card {
        background-color: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 18px;
        margin-bottom: 18px;
    }
    
    /* Prediction Badges */
    .badge-up {
        background-color: rgba(34, 197, 94, 0.2);
        color: #4ade80;
        border: 2px solid #22c55e;
        padding: 12px 24px;
        border-radius: 8px;
        font-size: 24px;
        font-weight: 700;
        text-align: center;
        display: inline-block;
        margin: 10px 0;
    }
    .badge-down {
        background-color: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 2px solid #ef4444;
        padding: 12px 24px;
        border-radius: 8px;
        font-size: 24px;
        font-weight: 700;
        text-align: center;
        display: inline-block;
        margin: 10px 0;
    }
    
    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 18px;
        border-radius: 6px;
        font-weight: 600;
    }
    
    /* Table font */
    table {
        font-size: 14px;
    }
    
    /* Sidebar text */
    .sidebar-info {
        background-color: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 12px;
        margin-top: 20px;
        font-size: 13px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# CACHED ARTIFACT & MODEL LOADERS (NO RETRAINING)
# ==============================================================================

@st.cache_resource
def load_saved_scaler(scaler_path: str = "results/models/scaler.joblib"):
    """Load the locked StandardScaler fitted on the primary training subset."""
    if not os.path.exists(scaler_path):
        st.error(f"Scaler artifact not found at {scaler_path}")
        return None
    return joblib.load(scaler_path)


@st.cache_resource
def load_saved_svm(svm_path: str = "results/models/svm_primary_model.joblib"):
    """Load the trained primary SVM baseline model."""
    if not os.path.exists(svm_path):
        st.error(f"SVM model artifact not found at {svm_path}")
        return None
    return joblib.load(svm_path)


@st.cache_resource
def load_saved_svm_full(svm_path: str = "results/models/svm_full_model.joblib"):
    """Load the trained secondary SVM-Full reference model."""
    if not os.path.exists(svm_path):
        return None
    return joblib.load(svm_path)


@st.cache_resource
def load_vqc_inference_model(weights_path: str = "results/models/vqc_weights.npy"):
    """Reconstruct exact 4-qubit VQC architecture and inject saved weights without calling fit()."""
    if not os.path.exists(weights_path):
        st.error(f"VQC weights artifact not found at {weights_path}")
        return None, None

    weights = np.load(weights_path)  # shape: (8,), dtype: float64
    fm, ansatz, num_params = build_vqc_circuit()
    sampler, sampler_mode = get_compatible_sampler()

    vqc = VQC(
        feature_map=fm,
        ansatz=ansatz,
        sampler=sampler,
    )

    # Inject saved parameters into fitted state without calling fit() or optimizer
    opt_result = OptimizerResult()
    opt_result.x = weights
    vqc._fit_result = opt_result
    vqc._num_classes = 2
    vqc._target_encoder.fit(np.array([[0], [1]]))

    return vqc, weights


@st.cache_data
def load_processed_dataset(data_path: str = "data/processed/nifty50_combined.csv"):
    """Load processed dataset and prepare test-set dataframe with features and targets."""
    if not os.path.exists(data_path):
        st.error(f"Processed dataset not found at {data_path}")
        return None, None
    raw_df = pd.read_csv(data_path, parse_dates=["Date"])
    clean_df = create_features_and_target(raw_df)

    test_mask = clean_df["Date"] >= "2025-01-01"
    test_df = clean_df[test_mask].copy().reset_index(drop=True)
    return clean_df, test_df


@st.cache_data
def load_metrics_tables():
    """Load locked experiment metrics tables."""
    model_comp_path = "results/metrics/model_comparison.csv"
    regime_comp_path = "results/metrics/regime_comparison.csv"
    reports_path = "results/metrics/classification_reports.txt"
    loss_path = "results/metrics/vqc_training_history.csv"

    df_model = pd.read_csv(model_comp_path) if os.path.exists(model_comp_path) else None
    df_regime = pd.read_csv(regime_comp_path) if os.path.exists(regime_comp_path) else None
    loss_df = pd.read_csv(loss_path) if os.path.exists(loss_path) else None

    reports_text = ""
    if os.path.exists(reports_path):
        with open(reports_path, "r", encoding="utf-8") as f:
            reports_text = f.read()

    return df_model, df_regime, loss_df, reports_text


# Load artifacts
scaler = load_saved_scaler()
svm_model = load_saved_svm()
svm_full_model = load_saved_svm_full()
vqc_model, vqc_weights = load_vqc_inference_model()
clean_df, test_df = load_processed_dataset()
df_model_comp, df_regime_comp, df_vqc_loss, classification_reports_text = load_metrics_tables()


# ==============================================================================
# HEADER COMPONENT
# ==============================================================================

st.markdown(
    """
    <div class="header-card">
        <div class="header-subtitle">Quantum Computing Capstone Project</div>
        <div class="header-title">Next-Day NIFTY 50 Market Direction Classification Using a Variational Quantum Classifier</div>
        <div class="header-desc">
            This academic prototype uses four engineered NIFTY 50 technical features and a 4-qubit Variational Quantum
            Classifier (VQC) to classify the next trading day's market direction as <strong>UP (1)</strong> or <strong>DOWN (0)</strong>.<br>
            <em>This dashboard performs forward inference using the previously trained VQC. It does not retrain the model.</em>
        </div>
        <div class="chip-container">
            <span class="chip">NIFTY 50 Index</span>
            <span class="chip">4 Causal Features</span>
            <span class="chip-purple">4 Qubits</span>
            <span class="chip-purple">8 Trainable Parameters</span>
            <span class="chip">VQC vs Classical SVM</span>
            <span class="chip">Strict Chronological Split</span>
            <span class="chip-purple">Exact Statevector Simulation</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# SIDEBAR / PREDICTION CONTROLS
# ==============================================================================

st.sidebar.markdown("### Prediction Input")
input_mode = st.sidebar.radio(
    "Select Input Mode:",
    ["Historical Test Sample", "Hypothetical Feature Input"],
    index=0,
    help="Historical Test Sample draws authentic observations from the held-out test set (2025–2026). Hypothetical Feature Input allows manual scenario analysis.",
)

selected_features_raw = None
selected_date_str = None
actual_outcome_val = None
raw_market_info = None

if input_mode == "Historical Test Sample" and test_df is not None:
    st.sidebar.markdown("#### Test Set Date Picker")
    date_options = test_df["Date"].dt.strftime("%Y-%m-%d").tolist()
    default_idx = 0
    chosen_date_str = st.sidebar.selectbox("Test Date (2025-01-01 to 2026-09-21):", date_options, index=default_idx)

    # Retrieve row
    row = test_df[test_df["Date"].dt.strftime("%Y-%m-%d") == chosen_date_str].iloc[0]
    selected_date_str = chosen_date_str
    actual_outcome_val = int(row["target"])

    selected_features_raw = np.array([
        float(row["daily_return"]),
        float(row["volatility_20"]),
        float(row["rsi_14"]),
        float(row["ma_dev_10"]),
    ])

    raw_market_info = {
        "Open": float(row.get("Open", np.nan)),
        "High": float(row.get("High", np.nan)),
        "Low": float(row.get("Low", np.nan)),
        "Close": float(row.get("Close", np.nan)),
    }

    st.sidebar.caption("Historical test sample — actual next-day outcome is known.")

else:
    st.sidebar.markdown("#### Hypothetical Indicator Values")
    st.sidebar.caption("Provide values within reasonable empirical ranges:")

    # Defaults based on primary training distribution medians
    f0 = st.sidebar.number_input("Daily Return (t):", min_value=-0.100, max_value=0.100, value=0.0041, step=0.001, format="%.4f")
    f1 = st.sidebar.number_input("20-Day Volatility (t):", min_value=0.0010, max_value=0.0500, value=0.0067, step=0.0005, format="%.4f")
    f2 = st.sidebar.number_input("14-Day RSI (t):", min_value=5.0, max_value=95.0, value=40.68, step=0.5, format="%.2f")
    f3 = st.sidebar.number_input("10-Day MA Deviation (t):", min_value=-0.150, max_value=0.150, value=-0.0016, step=0.001, format="%.4f")

    selected_features_raw = np.array([f0, f1, f2, f3])
    selected_date_str = "Hypothetical Scenario"
    actual_outcome_val = None
    raw_market_info = None

predict_clicked = st.sidebar.button("Predict Next-Day Direction", type="primary", use_container_width=True)

st.sidebar.markdown(
    """
    <div class="sidebar-info">
        <strong>Model:</strong> 4-Qubit VQC<br>
        <strong>Ansatz:</strong> Real Amplitudes (8 params)<br>
        <strong>Feature Map:</strong> ZZ Feature Map (reps=1)<br>
        <strong>Training:</strong> Pre-trained / Loaded<br>
        <strong>Inference:</strong> Forward evaluation (No fit)<br>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# INFERENCE ENGINE EXECUTION
# ==============================================================================

# Prepare feature arrays with proper feature names to match StandardScaler
feat_df_raw = pd.DataFrame([selected_features_raw], columns=FEATURE_NAMES)
feat_matrix_scaled = scaler.transform(feat_df_raw) if scaler is not None else feat_df_raw.to_numpy()

# Forward pass on VQC (using verified loaded-weight inference)
vqc_pred_class = None
vqc_proba_down = None
vqc_proba_up = None

if vqc_model is not None:
    try:
        preds = vqc_model.predict(feat_matrix_scaled)
        # Handle 0-D scalar array returned by Qiskit VQC when n_samples == 1
        preds_flat = np.asarray(preds).reshape(-1)
        vqc_pred_class = int(preds_flat[0])
        probas = vqc_model.predict_proba(feat_matrix_scaled)
        probas_2d = np.asarray(probas).reshape(-1, 2)
        vqc_proba_down = float(probas_2d[0, 0])
        vqc_proba_up = float(probas_2d[0, 1])
    except Exception as exc:
        st.sidebar.error(f"VQC inference error: {exc}")

# Forward pass on SVM baseline
svm_pred_class = None
svm_margin_dist = None
if svm_model is not None:
    svm_preds = svm_model.predict(feat_matrix_scaled)
    svm_pred_class = int(np.asarray(svm_preds).reshape(-1)[0])
    svm_margin_dist = float(np.asarray(svm_model.decision_function(feat_matrix_scaled)).reshape(-1)[0])


# ==============================================================================
# MAIN CONTENT TABS
# ==============================================================================

tab_overview, tab_pipeline, tab_predict, tab_results, tab_regimes = st.tabs([
    "1. Overview",
    "2. Quantum Pipeline",
    "3. Prediction",
    "4. Results & Evidence",
    "5. Volatility Regimes",
])


# ------------------------------------------------------------------------------
# TAB 1: OVERVIEW
# ------------------------------------------------------------------------------
with tab_overview:
    st.markdown("### Problem Statement & Operational Definition")
    st.markdown(
        """
        > **Primary Research Question:** Can a 4-qubit Qiskit-based Variational Quantum Classifier (VQC) classify next-day
        > NIFTY 50 market direction, and how does its performance compare with an RBF Support Vector Machine (SVM) baseline
        > trained on the exact same population?

        **Operational Definition:** For each trading day $t$, the classifier predicts the binary direction of the next trading day's closing price:
        - **`UP = 1`** if $\\text{Close}_{t+1} > \\text{Close}_t$
        - **`DOWN = 0`** otherwise
        
        The model uses **strictly causal information** available at or before day $t$. Future prices, returns, or technical indicators are never leaked into the input features.
        """
    )

    st.markdown("### End-to-End Quantum Machine Learning Pipeline")
    st.markdown(
        """
        ```
        [ NIFTY 50 HISTORICAL DAILY DATA (2015–2026) ]
                               │
                               ▼
        [ CAUSAL FEATURE ENGINEERING: 4 TECHNICAL INDICATORS ]
        (Daily Return, 20-Day Volatility, 14-Day RSI, 10-Day MA Deviation)
                               │
                               ▼
        [ LEAKAGE-FREE CHRONOLOGICAL SPLIT & STANDARD SCALING ]
        (StandardScaler fitted strictly on Primary Training Subset: N=300)
                               │
                               ▼
        [ 4-QUBIT QUANTUM ENCODING: ZZ FEATURE MAP (reps=1, linear) ]
        (Encodes continuous standardized features into quantum Hilbert space)
                               │
                               ▼
        [ PARAMETERIZED ANSATZ: REAL AMPLITUDES (reps=1, linear) ]
        (8 trainable Ry rotation parameters + 3 CX entangling gates)
                               │
                               ▼
        [ QUANTUM SAMPLER / EXACT STATEVECTOR SIMULATION ]
        (QMLSampler exact statevector forward pass → Parity measurement)
                               │
                               ▼
        [ PREDICTED MARKET DIRECTION: UP (1) vs DOWN (0) ]
        ```
        """
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Dataset Evidence")
        st.markdown(
            """
            - **Source:** Official National Stock Exchange of India (NSE) NIFTY 50 daily index records (`data/raw/`).
            - **Period:** January 1, 2015 to September 22, 2026.
            - **Raw Observations:** 2,905 daily rows across 12 yearly files.
            - **Data Integrity:** Exactly 0 missing OHLC values, 0 duplicate dates.
            - **Warmup Adjustment:** 20 trading days discarded for rolling indicators, final unlabelled day removed.
            - **Usable Observations:** **2,884 days** (1,540 UP [53.40%] / 1,344 DOWN [46.60%]).
            """
        )
    with col2:
        st.markdown("#### The Four Causal Model Features")
        st.markdown(
            """
            1. **Daily Return ($Close_t / Close_{t-1} - 1$):** Measures immediate daily price momentum.
            2. **20-Day Volatility ($\sigma_{20, t}$):** 20-day rolling standard deviation of daily returns; measures recent market volatility.
            3. **14-Day RSI:** Relative Strength Index with Wilder's exponential smoothing ($\alpha = 1/14$); represents momentum and overbought/oversold dynamics.
            4. **10-Day MA Deviation ($(Close_t - SMA10_t) / SMA10_t$):** Normalized detrended distance from the 10-day moving average.
            """
        )

    st.markdown("---")
    st.markdown("#### Reproducibility Metadata & Software Environment")
    rep_col1, rep_col2, rep_col3 = st.columns(3)
    with rep_col1:
        st.markdown("**Installed Stack:**")
        st.code("Python: 3.11.9\nQiskit: 2.4.2\nQiskit-ML: 0.9.1\nQiskit-Algorithms: 0.4.0\nScikit-Learn: 1.9.1")
    with rep_col2:
        st.markdown("**Experimental Splits:**")
        st.code("Primary Train: N=300 (2015-01-30 to 2016-04-20)\nFull Train:    N=1962 (2015-01-30 to 2022-12-30)\nValidation:    N=495 (2023-01-02 to 2024-12-31)\nTest Set:      N=427 (2025-01-01 to 2026-09-21)")
    with rep_col3:
        st.markdown("**Original Training Command:**")
        st.code("python -m src.main\n# Runtime: ~65s\n# Seed: 42 (COBYLA, maxiter=80)")
        st.caption("Shown for reproducibility only. This application does not invoke training.")


# ------------------------------------------------------------------------------
# TAB 2: QUANTUM PIPELINE
# ------------------------------------------------------------------------------
with tab_pipeline:
    st.markdown("### Quantum Pipeline Architecture Deep Dive")
    st.markdown("This tab details how the 4 classical features are encoded, entangled, and measured in the 4-qubit VQC.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 9A. Input Features (Current Selection)")
        feat_df = pd.DataFrame({
            "Feature": ["Daily Return", "20-Day Volatility", "14-Day RSI", "10-Day MA Deviation"],
            "Raw Value": [f"{v:.6f}" for v in selected_features_raw],
        })
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    with col_b:
        st.markdown("#### 9B. Feature Standardization")
        scaled_vals = feat_matrix_scaled[0]
        scaling_df = pd.DataFrame({
            "Feature": ["Daily Return", "20-Day Volatility", "14-Day RSI", "10-Day MA Deviation"],
            "Raw Value": [f"{selected_features_raw[i]:.6f}" for i in range(4)],
            "Scaled Value (z-score)": [f"{scaled_vals[i]:.6f}" for i in range(4)],
        })
        st.dataframe(scaling_df, use_container_width=True, hide_index=True)
        st.caption("StandardScaler fitted strictly on the primary training subset (N=300).")

    st.markdown("---")
    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("#### 9C. Feature-to-Qubit Mapping")
        st.markdown(
            """
            Each continuous feature is assigned to a dedicated qubit register:
            - **Qubit 0 ($q_0$):** `daily_return`
            - **Qubit 1 ($q_1$):** `volatility_20`
            - **Qubit 2 ($q_2$):** `rsi_14`
            - **Qubit 3 ($q_3$):** `ma_dev_10`
            
            *Dimension:* Exactly 4 classical features $\\rightarrow$ 4 quantum qubits.
            """
        )
    with col_d:
        st.markdown("#### 9D. Quantum Feature Map: ZZFeatureMap")
        st.markdown(
            """
            - **Feature Dimension:** 4
            - **Repetitions:** 1 (shallow for NISQ/local statevector simulation)
            - **Entanglement Pattern:** Linear ($q_0 \\leftrightarrow q_1, q_1 \\leftrightarrow q_2, q_2 \\leftrightarrow q_3$)
            - **Gates:** Hadamard layer $H^{\\otimes 4}$, phase rotations $R_z(2x_i)$, and two-qubit interactions $CX - R_z(2(\\pi - x_i)(\\pi - x_j)) - CX$.
            """
        )

    st.markdown("---")
    st.markdown("#### 9E. Authentic VQC Architecture Circuit Diagram")
    circuit_img_path = "results/figures/vqc_circuit.png"
    if os.path.exists(circuit_img_path):
        st.image(circuit_img_path, caption="Actual VQC architecture used by the experiment (results/figures/vqc_circuit.png)", use_container_width=True)
    else:
        st.warning(f"Circuit image not found at {circuit_img_path}")

    st.markdown("---")
    col_f, col_g = st.columns(2)
    with col_f:
        st.markdown("#### 9F. Optimized Trainable Parameters (RealAmplitudes)")
        if vqc_weights is not None:
            param_names = [f"θ{i}" for i in range(len(vqc_weights))]
            weights_df = pd.DataFrame({
                "Parameter": param_names,
                "Learned Angle (rad)": [round(float(w), 6) for w in vqc_weights],
                "Gate Assignment": [
                    "q0 - Ry Layer 1", "q1 - Ry Layer 1", "q2 - Ry Layer 1", "q3 - Ry Layer 1",
                    "q0 - Ry Layer 2", "q1 - Ry Layer 2", "q2 - Ry Layer 2", "q3 - Ry Layer 2",
                ]
            })
            st.dataframe(weights_df, use_container_width=True, hide_index=True)
            st.caption("Optimized VQC parameters saved from the completed training run (results/models/vqc_weights.npy).")
    with col_g:
        st.markdown("#### 9G. Optimizer Convergence History")
        loss_img_path = "results/figures/vqc_loss_history.png"
        if os.path.exists(loss_img_path):
            st.image(loss_img_path, caption="COBYLA optimizer objective loss history over 80 iterations (results/figures/vqc_loss_history.png)", use_container_width=True)

    st.markdown("---")
    st.markdown("#### 9H. Quantum Measurement & Binary Classification Output")
    st.markdown(
        """
        The output quantum state $|\\psi(x, \\theta)\\rangle$ is sampled using Qiskit's exact statevector simulator.
        The measured bitstrings are mapped to binary classes via parity interpretation:
        $$P(\\text{Class} = c) = \\sum_{b: \\text{parity}(b) = c} |\\langle b | \\psi(x, \\theta)\\rangle|^2$$
        The classifier assigns:
        $$\\hat{y} = \\arg\\max_{c \\in \\{0, 1\\}} P(\\text{Class} = c)$$
        """
    )
    if vqc_proba_down is not None and vqc_proba_up is not None:
        p_col1, p_col2 = st.columns(2)
        p_col1.metric("P(DOWN | x, θ)", f"{vqc_proba_down:.4f}")
        p_col2.metric("P(UP | x, θ)", f"{vqc_proba_up:.4f}")


# ------------------------------------------------------------------------------
# TAB 3: PREDICTION
# ------------------------------------------------------------------------------
with tab_predict:
    st.markdown("### Interactive Model Inference")
    st.markdown(
        f"**Active Input Source:** `{input_mode}` — *Date / Context:* `{selected_date_str}`"
    )

    if raw_market_info is not None:
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Open", f"{raw_market_info['Open']:,.2f}")
        m_col2.metric("High", f"{raw_market_info['High']:,.2f}")
        m_col3.metric("Low", f"{raw_market_info['Low']:,.2f}")
        m_col4.metric("Close", f"{raw_market_info['Close']:,.2f}")

    st.markdown("#### 10C. Model Prediction Results")

    res_col1, res_col2 = st.columns(2)

    with res_col1:
        st.markdown(
            """
            <div class="glass-card">
                <div style="font-size: 13px; text-transform: uppercase; color: #c084fc; font-weight: 700; letter-spacing: 0.5px;">Quantum Model (Primary VQC)</div>
            """,
            unsafe_allow_html=True,
        )
        if vqc_pred_class is not None:
            if vqc_pred_class == 1:
                st.markdown('<div class="badge-up">PREDICTED: UP (1)</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="badge-down">PREDICTED: DOWN (0)</div>', unsafe_allow_html=True)

            st.markdown(
                f"""
                <div style="margin-top: 10px; font-size: 14px;">
                    <strong>Measurement Probabilities:</strong><br>
                    • P(DOWN): <code>{vqc_proba_down:.4f}</code><br>
                    • P(UP): <code>{vqc_proba_up:.4f}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("VQC prediction unavailable.")
        st.markdown('<div style="font-size: 12px; color: #94a3b8; margin-top: 8px;">Prediction generated by the trained Qiskit VQC.</div></div>', unsafe_allow_html=True)

    with res_col2:
        st.markdown(
            """
            <div class="glass-card">
                <div style="font-size: 13px; text-transform: uppercase; color: #38bdf8; font-weight: 700; letter-spacing: 0.5px;">Classical Baseline (Primary SVM)</div>
            """,
            unsafe_allow_html=True,
        )
        if svm_pred_class is not None:
            if svm_pred_class == 1:
                st.markdown('<div class="badge-up">PREDICTED: UP (1)</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="badge-down">PREDICTED: DOWN (0)</div>', unsafe_allow_html=True)

            st.markdown(
                f"""
                <div style="margin-top: 10px; font-size: 14px;">
                    <strong>Decision Function Margin:</strong><br>
                    • Distance to hyperplane: <code>{svm_margin_dist:+.4f}</code><br>
                    <em>(Sign indicates class: &gt;0 is UP, &le;0 is DOWN)</em>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("SVM prediction unavailable.")
        st.markdown('<div style="font-size: 12px; color: #94a3b8; margin-top: 8px;">Trained on the exact same 300-sample primary subset.</div></div>', unsafe_allow_html=True)

    # Historical outcome verification
    if actual_outcome_val is not None:
        st.markdown("#### Historical Outcome Verification")
        outcome_label = "UP (1)" if actual_outcome_val == 1 else "DOWN (0)"
        vqc_correct = (vqc_pred_class == actual_outcome_val)
        svm_correct = (svm_pred_class == actual_outcome_val)

        ver_col1, ver_col2, ver_col3 = st.columns(3)
        ver_col1.metric("Actual Next-Day Direction", outcome_label)
        ver_col2.metric("VQC Classified Correctly?", "YES ✅" if vqc_correct else "NO ❌")
        ver_col3.metric("SVM Classified Correctly?", "YES ✅" if svm_correct else "NO ❌")
        st.caption("Historical test sample — actual next-day outcome is known from the validated dataset.")

    st.markdown("---")
    st.markdown("#### 10D. Actual Input Passed to Inference")
    trans_col1, trans_col2 = st.columns(2)
    with trans_col1:
        st.markdown("**Raw Engineered Features ($x$):**")
        st.dataframe(
            pd.DataFrame({
                "Feature": FEATURE_NAMES,
                "Value": selected_features_raw,
            }),
            use_container_width=True,
            hide_index=True,
        )
    with trans_col2:
        st.markdown("**Standardized Features ($\mathbf{z} = (x - \mu)/\sigma$):**")
        st.dataframe(
            pd.DataFrame({
                "Feature": FEATURE_NAMES,
                "Scaled Value": feat_matrix_scaled[0],
            }),
            use_container_width=True,
            hide_index=True,
        )


# ------------------------------------------------------------------------------
# TAB 4: RESULTS & EVIDENCE
# ------------------------------------------------------------------------------
with tab_results:
    st.markdown("### Empirical Research Results (Held-Out Test Set: 2025–2026, N=427)")
    st.markdown(
        """
        The primary experiment evaluates the **Primary VQC (N=300)** against the **Primary SVM (N=300)** trained on the
        exact same 300-sample population. A secondary benchmark, **SVM-Full (N=1,962)**, is included as an upper-bound reference.
        """
    )

    if df_model_comp is not None:
        st.markdown("#### Model Comparison Table (results/metrics/model_comparison.csv)")
        st.dataframe(
            df_model_comp.style.format({
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### 11A. Majority-Class Reference Baseline")
    st.markdown(
        """
        - **Test Set Size:** 427 observations (212 UP, 215 DOWN).
        - **Always Predicting Majority Class (DOWN):** **50.35%** ($215 / 427$).
        - **Primary SVM Accuracy:** **53.86%** (+3.51% over majority baseline).
        - **Primary VQC Accuracy:** **49.41%** (-0.94% vs majority baseline; F1: **0.4977** vs SVM F1: **0.3863**).
        
        *Note:* Financial market direction classification tests whether technical indicators possess predictive signal.
        The observed results are presented neutrally as empirical findings under this experimental setup.
        """
    )

    st.markdown("---")
    st.markdown("#### 11B & 11C. Confusion Matrices & Metric Visualizations")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        svm_cm_path = "results/figures/svm_confusion_matrix.png"
        if os.path.exists(svm_cm_path):
            st.image(svm_cm_path, caption="SVM Confusion Matrix (results/figures/svm_confusion_matrix.png)", use_container_width=True)
    with f_col2:
        vqc_cm_path = "results/figures/vqc_confusion_matrix.png"
        if os.path.exists(vqc_cm_path):
            st.image(vqc_cm_path, caption="VQC Confusion Matrix (results/figures/vqc_confusion_matrix.png)", use_container_width=True)

    metric_comp_path = "results/figures/metric_comparison.png"
    if os.path.exists(metric_comp_path):
        st.image(metric_comp_path, caption="Performance Metric Comparison (results/figures/metric_comparison.png)", use_container_width=True)

    with st.expander("View Full Classification Reports (results/metrics/classification_reports.txt)"):
        st.text(classification_reports_text)


# ------------------------------------------------------------------------------
# TAB 5: VOLATILITY REGIMES
# ------------------------------------------------------------------------------
with tab_regimes:
    st.markdown("### Market Volatility Regime Analysis")
    st.markdown(
        """
        To address the secondary research question, market conditions are segmented into three volatility regimes using
        the 20-day rolling volatility ($\sigma_{20}$).
        
        **Strict Leakage Prevention Protocol:**
        - Volatility percentile thresholds (33rd and 67th) were calculated **strictly on the primary training subset**.
        - Thresholds: **Low Volatility** $\le 0.008780$, **Medium Volatility** $(0.008780, 0.010569]$, **High Volatility** $> 0.010569$.
        - These fixed thresholds were applied without modification to the held-out test set.
        """
    )

    if df_regime_comp is not None:
        st.markdown("#### Regime Comparison Table (results/metrics/regime_comparison.csv)")
        st.dataframe(
            df_regime_comp.style.format({
                "SVM Accuracy": "{:.4f}",
                "VQC Accuracy": "{:.4f}",
                "SVM F1": "{:.4f}",
                "VQC F1": "{:.4f}",
            }),
            use_container_width=True,
            hide_index=True,
        )

    regime_fig_path = "results/figures/regime_comparison.png"
    if os.path.exists(regime_fig_path):
        st.image(regime_fig_path, caption="Model Performance Across Volatility Regimes (results/figures/regime_comparison.png)", use_container_width=True)

    st.markdown(
        """
        > **Descriptive Findings:**
        > - In the **Medium Volatility** regime ($N=34$), both SVM and VQC matched identical performance: **55.88% accuracy** and **0.6154 F1-score**.
        > - In the **Low Volatility** regime ($N=319$), VQC achieved a higher F1-score (**0.4839** vs SVM's **0.2258**) due to more balanced recall on UP moves.
        > - In the **High Volatility** regime ($N=74$), SVM achieved a higher F1-score (**0.6042** vs VQC's **0.4938**).
        >
        > *Methodological Note:* Regime analysis is descriptive and exploratory. It does not establish causal mechanisms.
        """
    )


# ==============================================================================
# FOOTER / ACADEMIC DISCLAIMER
# ==============================================================================

st.markdown("---")
st.markdown(
    """
    <div style="background-color: rgba(15, 23, 42, 0.8); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 18px; margin-top: 24px; text-align: center;">
        <div style="font-weight: 700; color: #f8fafc; font-size: 15px; margin-bottom: 6px;">
            Academic Research Prototype — Demonstration Only
        </div>
        <div style="font-size: 13px; color: #94a3b8; line-height: 1.5;">
            Predictions are experimental results from a 4-qubit Variational Quantum Classifier capstone project and <strong>do not constitute financial advice</strong>.<br>
            This dashboard demonstrates the completed research experiment and does not provide trading or investment recommendations.
        </div>
        <div style="font-size: 12px; color: #64748b; margin-top: 10px;">
            NIFTY 50 VQC Academic Research Prototype • Qiskit 2.4.2 & Qiskit Machine Learning 0.9.1 • MIT License
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
