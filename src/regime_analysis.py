"""Market volatility regime analysis module."""

import os
import logging
from typing import Dict
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

logger = logging.getLogger(__name__)


def compute_regime_thresholds(train_volatility: pd.Series) -> Dict[str, float]:
    """Calculate the 33rd and 67th percentiles of 20-day volatility strictly on training data.

    Args:
        train_volatility: 20-day rolling volatility series from the primary training population.

    Returns:
        dict: Thresholds for low and medium regimes.
    """
    p33 = float(train_volatility.quantile(0.33))
    p67 = float(train_volatility.quantile(0.67))

    logger.info("=== VOLATILITY REGIME THRESHOLDS (Primary Train Only) ===")
    logger.info("33rd Percentile (Low Threshold): %.6f", p33)
    logger.info("67th Percentile (High Threshold): %.6f", p67)

    return {"p33": p33, "p67": p67}


def assign_regimes(volatility: pd.Series, thresholds: Dict[str, float]) -> pd.Series:
    """Assign Low, Medium, or High regime label using fixed training thresholds.

    Args:
        volatility: Volatility series to segment.
        thresholds: Dictionary with 'p33' and 'p67' threshold values.

    Returns:
        pd.Series: Categorical series with values ['Low', 'Medium', 'High'].
    """
    p33 = thresholds["p33"]
    p67 = thresholds["p67"]

    conditions = [
        volatility <= p33,
        (volatility > p33) & (volatility <= p67),
        volatility > p67,
    ]
    choices = ["Low", "Medium", "High"]

    return pd.Series(np.select(conditions, choices, default="Unknown"), index=volatility.index)


def evaluate_regimes(
    y_test: np.ndarray,
    svm_preds: np.ndarray,
    vqc_preds: np.ndarray,
    test_volatility: pd.Series,
    thresholds: Dict[str, float],
    output_path: str = "results/metrics/regime_comparison.csv",
) -> pd.DataFrame:
    """Evaluate SVM and VQC performance broken down across the three volatility regimes on the test set.

    Args:
        y_test: Ground truth test labels.
        svm_preds: Primary SVM test predictions.
        vqc_preds: Primary VQC test predictions.
        test_volatility: Test set 20-day rolling volatility series.
        thresholds: Fixed training thresholds dict.
        output_path: CSV destination path.

    Returns:
        pd.DataFrame: Regime comparison table.
    """
    regimes = assign_regimes(test_volatility, thresholds)
    regime_order = ["Low", "Medium", "High"]

    rows = []
    for regime in regime_order:
        mask = (regimes == regime).to_numpy()
        samples = int(np.sum(mask))

        if samples == 0:
            logger.warning("No samples found for regime %s", regime)
            continue

        y_sub = y_test[mask]
        svm_sub = svm_preds[mask]
        vqc_sub = vqc_preds[mask]

        svm_acc = float(accuracy_score(y_sub, svm_sub))
        svm_f1 = float(f1_score(y_sub, svm_sub, zero_division=0))
        vqc_acc = float(accuracy_score(y_sub, vqc_sub))
        vqc_f1 = float(f1_score(y_sub, vqc_sub, zero_division=0))

        rows.append({
            "Regime": regime,
            "Samples": samples,
            "SVM Accuracy": round(svm_acc, 4),
            "VQC Accuracy": round(vqc_acc, 4),
            "SVM F1": round(svm_f1, 4),
            "VQC F1": round(vqc_f1, 4),
        })

    df_results = pd.DataFrame(rows)
    logger.info("=== REGIME-WISE EVALUATION RESULTS ===\n%s", df_results.to_string(index=False))

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df_results.to_csv(output_path, index=False)
        logger.info("Regime comparison saved to %s", output_path)

    return df_results
