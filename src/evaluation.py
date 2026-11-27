"""Evaluation, metric reporting, and figure generation module."""

import os
import logging
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from qiskit.circuit import QuantumCircuit

logger = logging.getLogger(__name__)

# Style settings for presentation-ready figures
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
})


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> Dict[str, float]:
    """Calculate standard binary classification metrics."""
    return {
        "Model": model_name,
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def save_reports_and_metrics(
    y_test: np.ndarray,
    model_predictions: Dict[str, np.ndarray],
    save_dir: str = "results/metrics",
) -> pd.DataFrame:
    """Compute and save comparison table and full classification reports."""
    os.makedirs(save_dir, exist_ok=True)
    metrics_list = []
    reports_text = []

    for name, preds in model_predictions.items():
        metrics = calculate_metrics(y_test, preds, name)
        metrics_list.append(metrics)

        report = classification_report(
            y_test,
            preds,
            target_names=["DOWN (0)", "UP (1)"],
            zero_division=0,
        )
        reports_text.append(f"==================================================\nMODEL: {name}\n==================================================\n{report}\n\n")

    df_metrics = pd.DataFrame(metrics_list)
    comparison_path = os.path.join(save_dir, "model_comparison.csv")
    df_metrics.to_csv(comparison_path, index=False)
    logger.info("Model comparison saved to %s", comparison_path)

    reports_path = os.path.join(save_dir, "classification_reports.txt")
    with open(reports_path, "w", encoding="utf-8") as f:
        f.writelines(reports_text)
    logger.info("Classification reports saved to %s", reports_path)

    return df_metrics


# --- VISUALIZATION FUNCTIONS (9 FIGURES) ---

def plot_nifty_timeline(df: pd.DataFrame, save_path: str = "results/figures/nifty50_timeline.png"):
    """Figure 1: NIFTY 50 closing-price timeline."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(df["Date"], df["Close"], color="#1f77b4", linewidth=1.5, label="NIFTY 50 Close")
    ax.set_title("NIFTY 50 Historical Daily Closing Price (2015 – 2026)", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Index Level (Points)")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", save_path)


def plot_target_distribution(
    y_train_primary: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    save_path: str = "results/figures/target_distribution.png",
):
    """Figure 2: UP vs DOWN class distribution across splits."""
    splits = ["Primary Train\n(N=300)", "Validation\n(N=495)", "Test\n(N=427)"]
    down_counts = [np.sum(y_train_primary == 0), np.sum(y_val == 0), np.sum(y_test == 0)]
    up_counts = [np.sum(y_train_primary == 1), np.sum(y_val == 1), np.sum(y_test == 1)]

    x = np.arange(len(splits))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, down_counts, width, label="DOWN (0)", color="#d62728", alpha=0.85)
    bars2 = ax.bar(x + width/2, up_counts, width, label="UP (1)", color="#2ca02c", alpha=0.85)

    for bar in list(bars1) + list(bars2):
        height = bar.get_height()
        ax.annotate(f"{height}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Sample Count")
    ax.set_title("Target Direction Distribution (UP vs DOWN) Across Splits", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.legend(loc="upper right")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", save_path)


def plot_split_timeline(df: pd.DataFrame, save_path: str = "results/figures/split_timeline.png"):
    """Figure 3: Train/validation/test chronological timeline."""
    fig, ax = plt.subplots(figsize=(10, 4.5))

    # Masks
    m_train_full = (df["Date"] >= "2015-01-01") & (df["Date"] <= "2022-12-31")
    m_val = (df["Date"] >= "2023-01-01") & (df["Date"] <= "2024-12-31")
    m_test = df["Date"] >= "2025-01-01"

    ax.plot(df.loc[m_train_full, "Date"], df.loc[m_train_full, "Close"], color="#4a7bb0", label="Train (2015–2022)")
    ax.plot(df.loc[m_val, "Date"], df.loc[m_val, "Close"], color="#ff7f0e", label="Validation (2023–2024)")
    ax.plot(df.loc[m_test, "Date"], df.loc[m_test, "Close"], color="#2ca02c", label="Test (2025–2026)")

    # Highlight primary training window
    df_train_prim = df[m_train_full].iloc[:300]
    ax.axvspan(df_train_prim["Date"].min(), df_train_prim["Date"].max(), color="#1f77b4", alpha=0.25, label="Primary Train (N=300)")

    ax.set_title("Chronological Train / Validation / Test Partitions", fontweight="bold")
    ax.set_xlabel("Trading Date")
    ax.set_ylabel("NIFTY 50 Close")
    ax.legend(loc="upper left")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", save_path)


def plot_vqc_loss_history(loss_history: List[float], save_path: str = "results/figures/vqc_loss_history.png"):
    """Figure 4: VQC training/optimization loss history."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    iterations = range(1, len(loss_history) + 1)
    ax.plot(iterations, loss_history, color="#9467bd", linewidth=1.8, marker="o", markersize=3, label="Cross-Entropy Loss")
    ax.set_title("VQC Classical Optimizer Convergence (COBYLA)", fontweight="bold")
    ax.set_xlabel("Objective Evaluation / Iteration")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", save_path)


def plot_metric_comparison(df_metrics: pd.DataFrame, save_path: str = "results/figures/metric_comparison.png"):
    """Figure 5: SVM vs VQC metric comparison bar chart."""
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1"]
    models = df_metrics["Model"].tolist()

    x = np.arange(len(metrics_to_plot))
    width = 0.8 / len(models)
    colors = ["#1f77b4", "#9467bd", "#aec7e8"]

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, model in enumerate(models):
        values = df_metrics.loc[df_metrics["Model"] == model, metrics_to_plot].values[0]
        offset = (i - len(models)/2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=model, color=colors[i % len(colors)], alpha=0.85)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5)

    ax.set_ylabel("Score")
    ax.set_title("Final Test Set Performance Comparison", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower right")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", save_path)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, model_title: str, save_path: str):
    """Figures 6 & 7: Confusion matrix heatmaps."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["DOWN (0)", "UP (1)"],
        yticklabels=["DOWN (0)", "UP (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix: {model_title}", fontweight="bold")
    ax.set_xlabel("Predicted Direction")
    ax.set_ylabel("Actual Direction")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", save_path)


def plot_regime_comparison(df_regime: pd.DataFrame, save_path: str = "results/figures/regime_comparison.png"):
    """Figure 8: Performance across volatility regimes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    regimes = df_regime["Regime"].tolist()
    x = np.arange(len(regimes))
    width = 0.35

    # Accuracy subplot
    ax1.bar(x - width/2, df_regime["SVM Accuracy"], width, label="Primary SVM", color="#1f77b4", alpha=0.85)
    ax1.bar(x + width/2, df_regime["VQC Accuracy"], width, label="Primary VQC", color="#9467bd", alpha=0.85)
    ax1.set_title("Accuracy by Volatility Regime", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes)
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0, 1.0)
    ax1.legend()

    # F1 subplot
    ax2.bar(x - width/2, df_regime["SVM F1"], width, label="Primary SVM", color="#1f77b4", alpha=0.85)
    ax2.bar(x + width/2, df_regime["VQC F1"], width, label="Primary VQC", color="#9467bd", alpha=0.85)
    ax2.set_title("F1-Score by Volatility Regime", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(regimes)
    ax2.set_ylabel("F1-Score")
    ax2.set_ylim(0, 1.0)
    ax2.legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info("Saved %s", save_path)


def plot_quantum_circuit(
    feature_map: QuantumCircuit,
    ansatz: QuantumCircuit,
    save_path: str = "results/figures/vqc_circuit.png",
):
    """Figure 9: Quantum circuit diagram showing 4 qubits, feature map, and ansatz."""
    full_circuit = QuantumCircuit(4)
    full_circuit.compose(feature_map, inplace=True)
    full_circuit.barrier()
    full_circuit.compose(ansatz, inplace=True)
    full_circuit.measure_all()

    fig = full_circuit.draw(output="mpl", style="iqp")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved quantum circuit diagram to %s", save_path)
