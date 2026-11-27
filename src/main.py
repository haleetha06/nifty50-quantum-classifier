"""Master execution pipeline for Regime-Aware NIFTY 50 Direction Classification."""

import os
import sys
import time
import logging
import pandas as pd
import numpy as np

# Module imports
from src.data_loader import load_and_combine_data
from src.feature_engineering import create_features_and_target
from src.preprocessing import prepare_dataset_splits
from src.classical_model import train_evaluate_svm
from src.qiskit_vqc import train_evaluate_vqc, build_vqc_circuit
from src.regime_analysis import compute_regime_thresholds, evaluate_regimes
from src.evaluation import (
    save_reports_and_metrics,
    plot_nifty_timeline,
    plot_target_distribution,
    plot_split_timeline,
    plot_vqc_loss_history,
    plot_metric_comparison,
    plot_confusion_matrix,
    plot_regime_comparison,
    plot_quantum_circuit,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("MAIN_PIPELINE")


def run_pipeline(
    raw_dir: str = "data/raw",
    processed_csv: str = "data/processed/nifty50_combined.csv",
    results_dir: str = "results",
    primary_train_samples: int = 300,
    maxiter_vqc: int = 80,
    random_seed: int = 42,
):
    """Execute the end-to-end experimental research pipeline."""
    start_time = time.time()
    logger.info("================================================================================")
    logger.info("STARTING NIFTY 50 VQC VS SVM EMPIRICAL EXPERIMENT")
    logger.info("================================================================================")

    # 1. Ingestion & Validation
    logger.info("[Step 1/8] Ingesting and validating raw CSV files...")
    df_raw = load_and_combine_data(raw_dir=raw_dir, output_path=processed_csv)

    # 2. Feature Engineering & Target
    logger.info("[Step 2/8] Engineering 4 causal technical indicators and next-day target...")
    df_clean = create_features_and_target(df_raw)

    # 3. Chronological Splitting & Leakage-Free Scaling
    logger.info("[Step 3/8] Chronological dataset splitting and primary scaler fitting...")
    splits = prepare_dataset_splits(
        df_clean,
        primary_train_samples=primary_train_samples,
        scaler_save_dir=os.path.join(results_dir, "models"),
    )

    # 4. Train Primary Classical Baseline (Fixed SVM, N=300)
    logger.info("[Step 4/8] Training Primary Classical SVM (Fixed RBF, N=%d)...", primary_train_samples)
    svm_primary = train_evaluate_svm(
        X_train=splits.X_train_primary,
        y_train=splits.y_train_primary,
        X_val=splits.X_val_primary_scaled,
        y_val=splits.y_val,
        X_test=splits.X_test_primary_scaled,
        model_name="Primary SVM (N=300)",
        save_path=os.path.join(results_dir, "models", "svm_primary_model.joblib"),
        random_state=random_seed,
    )

    # Secondary Benchmark: SVM-Full (N=1962)
    logger.info("Training Secondary Benchmark: SVM-Full (N=%d)...", len(splits.X_train_full))
    svm_full = train_evaluate_svm(
        X_train=splits.X_train_full,
        y_train=splits.y_train_full,
        X_val=splits.X_val_full_scaled,
        y_val=splits.y_val,
        X_test=splits.X_test_full_scaled,
        model_name="Secondary SVM-Full (N=1962)",
        save_path=os.path.join(results_dir, "models", "svm_full_model.joblib"),
        random_state=random_seed,
    )

    # 5. Train Quantum Model (4-Qubit VQC, N=300)
    logger.info("[Step 5/8] Training 4-Qubit Qiskit VQC on exact primary sample (N=%d)...", primary_train_samples)
    vqc_results = train_evaluate_vqc(
        X_train=splits.X_train_primary,
        y_train=splits.y_train_primary,
        X_val=splits.X_val_primary_scaled,
        y_val=splits.y_val,
        X_test=splits.X_test_primary_scaled,
        maxiter=maxiter_vqc,
        random_seed=random_seed,
        save_dir=results_dir,
    )

    # 6. Final Test Set Evaluation & Metrics
    logger.info("[Step 6/8] Evaluating models on untouched Test Set (N=%d)...", len(splits.y_test))
    model_preds = {
        "Primary SVM (N=300)": svm_primary.test_preds,
        "Primary VQC (N=300)": vqc_results.test_preds,
        "Secondary SVM-Full (N=1962)": svm_full.test_preds,
    }
    df_metrics = save_reports_and_metrics(
        y_test=splits.y_test,
        model_predictions=model_preds,
        save_dir=os.path.join(results_dir, "metrics"),
    )

    # 7. Volatility Regime Analysis
    logger.info("[Step 7/8] Performing volatility regime analysis...")
    train_volatility_primary = df_clean.iloc[:primary_train_samples]["volatility_20"]
    thresholds = compute_regime_thresholds(train_volatility_primary)

    df_regime = evaluate_regimes(
        y_test=splits.y_test,
        svm_preds=svm_primary.test_preds,
        vqc_preds=vqc_results.test_preds,
        test_volatility=splits.df_test_raw["volatility_20"],
        thresholds=thresholds,
        output_path=os.path.join(results_dir, "metrics", "regime_comparison.csv"),
    )

    # 8. Visualizations Generation (9 Figures)
    logger.info("[Step 8/8] Rendering all 9 presentation-ready visualizations...")
    figures_dir = os.path.join(results_dir, "figures")
    plot_nifty_timeline(df_raw, os.path.join(figures_dir, "nifty50_timeline.png"))
    plot_target_distribution(splits.y_train_primary, splits.y_val, splits.y_test, os.path.join(figures_dir, "target_distribution.png"))
    plot_split_timeline(df_clean, os.path.join(figures_dir, "split_timeline.png"))
    plot_vqc_loss_history(vqc_results.loss_history, os.path.join(figures_dir, "vqc_loss_history.png"))
    plot_metric_comparison(df_metrics, os.path.join(figures_dir, "metric_comparison.png"))
    plot_confusion_matrix(splits.y_test, svm_primary.test_preds, "Primary SVM (N=300)", os.path.join(figures_dir, "svm_confusion_matrix.png"))
    plot_confusion_matrix(splits.y_test, vqc_results.test_preds, "Primary VQC (N=300)", os.path.join(figures_dir, "vqc_confusion_matrix.png"))
    plot_regime_comparison(df_regime, os.path.join(figures_dir, "regime_comparison.png"))
    plot_quantum_circuit(vqc_results.feature_map, vqc_results.ansatz, os.path.join(figures_dir, "vqc_circuit.png"))

    elapsed = time.time() - start_time
    logger.info("================================================================================")
    logger.info("PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN %.2f SECONDS", elapsed)
    logger.info("================================================================================")
    print("\n--- FINAL TEST SET PERFORMANCE COMPARISON ---")
    print(df_metrics.to_string(index=False))
    print("\n--- REGIME-WISE PERFORMANCE BREAKDOWN ---")
    print(df_regime.to_string(index=False))
    print(f"\nTotal Pipeline Execution Time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    run_pipeline()
