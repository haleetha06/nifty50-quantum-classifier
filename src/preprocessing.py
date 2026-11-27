"""Preprocessing and leakage-free dataset splitting module."""

import os
import logging
from dataclasses import dataclass
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

logger = logging.getLogger(__name__)

FEATURE_COLS = ["daily_return", "volatility_20", "rsi_14", "ma_dev_10"]
TARGET_COL = "target"


@dataclass
class DatasetSplits:
    """Container holding chronological splits and scalers."""
    # Primary training subset (N=300)
    X_train_primary: np.ndarray
    y_train_primary: np.ndarray
    dates_train_primary: pd.Series
    
    # Full training set (N=1962) for secondary benchmark
    X_train_full: np.ndarray
    y_train_full: np.ndarray
    dates_train_full: pd.Series
    
    # Validation set (N=495)
    X_val_primary_scaled: np.ndarray
    X_val_full_scaled: np.ndarray
    y_val: np.ndarray
    dates_val: pd.Series
    
    # Test set (N=427)
    X_test_primary_scaled: np.ndarray
    X_test_full_scaled: np.ndarray
    y_test: np.ndarray
    dates_test: pd.Series
    df_test_raw: pd.DataFrame
    
    # Scalers
    scaler_primary: StandardScaler
    scaler_full: StandardScaler


def prepare_dataset_splits(
    df: pd.DataFrame,
    primary_train_samples: int = 300,
    scaler_save_dir: str = "results/models",
) -> DatasetSplits:
    """Perform chronological train/validation/test splitting and leakage-free scaling.

    Args:
        df: DataFrame with features, target, and Date column.
        primary_train_samples: Number of samples from the start of Train for primary models.
        scaler_save_dir: Directory to save the fitted scaler joblib file.

    Returns:
        DatasetSplits: Structured dataclass with all scaled arrays and metadata.
    """
    df_sorted = df.copy().sort_values("Date").reset_index(drop=True)

    # Fixed chronological masks
    train_mask = (df_sorted["Date"] >= "2015-01-01") & (df_sorted["Date"] <= "2022-12-31")
    val_mask = (df_sorted["Date"] >= "2023-01-01") & (df_sorted["Date"] <= "2024-12-31")
    test_mask = df_sorted["Date"] >= "2025-01-01"

    train_df = df_sorted[train_mask].copy().reset_index(drop=True)
    val_df = df_sorted[val_mask].copy().reset_index(drop=True)
    test_df = df_sorted[test_mask].copy().reset_index(drop=True)

    # Primary training subset: chronological subset from the start of train period
    primary_train_df = train_df.iloc[:primary_train_samples].copy().reset_index(drop=True)

    logger.info("=== CHRONOLOGICAL DATA SPLIT SUMMARY ===")
    logger.info(
        "Full Train: %d samples (%s to %s) | UP: %d (%.2f%%), DOWN: %d (%.2f%%)",
        len(train_df),
        train_df["Date"].min().strftime("%Y-%m-%d"),
        train_df["Date"].max().strftime("%Y-%m-%d"),
        (train_df[TARGET_COL] == 1).sum(),
        (train_df[TARGET_COL] == 1).mean() * 100,
        (train_df[TARGET_COL] == 0).sum(),
        (train_df[TARGET_COL] == 0).mean() * 100,
    )
    logger.info(
        "Primary Train Subset: %d samples (%s to %s) | UP: %d (%.2f%%), DOWN: %d (%.2f%%)",
        len(primary_train_df),
        primary_train_df["Date"].min().strftime("%Y-%m-%d"),
        primary_train_df["Date"].max().strftime("%Y-%m-%d"),
        (primary_train_df[TARGET_COL] == 1).sum(),
        (primary_train_df[TARGET_COL] == 1).mean() * 100,
        (primary_train_df[TARGET_COL] == 0).sum(),
        (primary_train_df[TARGET_COL] == 0).mean() * 100,
    )
    logger.info(
        "Validation: %d samples (%s to %s) | UP: %d (%.2f%%), DOWN: %d (%.2f%%)",
        len(val_df),
        val_df["Date"].min().strftime("%Y-%m-%d"),
        val_df["Date"].max().strftime("%Y-%m-%d"),
        (val_df[TARGET_COL] == 1).sum(),
        (val_df[TARGET_COL] == 1).mean() * 100,
        (val_df[TARGET_COL] == 0).sum(),
        (val_df[TARGET_COL] == 0).mean() * 100,
    )
    logger.info(
        "Test: %d samples (%s to %s) | UP: %d (%.2f%%), DOWN: %d (%.2f%%)",
        len(test_df),
        test_df["Date"].min().strftime("%Y-%m-%d"),
        test_df["Date"].max().strftime("%Y-%m-%d"),
        (test_df[TARGET_COL] == 1).sum(),
        (test_df[TARGET_COL] == 1).mean() * 100,
        (test_df[TARGET_COL] == 0).sum(),
        (test_df[TARGET_COL] == 0).mean() * 100,
    )

    # 1. Primary Scaler: Fit strictly on primary_train_df (N=300)
    scaler_primary = StandardScaler()
    X_train_primary_scaled = scaler_primary.fit_transform(primary_train_df[FEATURE_COLS])
    X_val_primary_scaled = scaler_primary.transform(val_df[FEATURE_COLS])
    X_test_primary_scaled = scaler_primary.transform(test_df[FEATURE_COLS])

    # 2. Secondary Full Scaler: Fit strictly on train_df (N=1962)
    scaler_full = StandardScaler()
    X_train_full_scaled = scaler_full.fit_transform(train_df[FEATURE_COLS])
    X_val_full_scaled = scaler_full.transform(val_df[FEATURE_COLS])
    X_test_full_scaled = scaler_full.transform(test_df[FEATURE_COLS])

    # Save primary scaler artifact
    os.makedirs(scaler_save_dir, exist_ok=True)
    scaler_path = os.path.join(scaler_save_dir, "scaler.joblib")
    joblib.dump(scaler_primary, scaler_path)
    logger.info("Primary scaler saved to %s", scaler_path)

    return DatasetSplits(
        X_train_primary=X_train_primary_scaled,
        y_train_primary=primary_train_df[TARGET_COL].to_numpy(dtype=int),
        dates_train_primary=primary_train_df["Date"],
        X_train_full=X_train_full_scaled,
        y_train_full=train_df[TARGET_COL].to_numpy(dtype=int),
        dates_train_full=train_df["Date"],
        X_val_primary_scaled=X_val_primary_scaled,
        X_val_full_scaled=X_val_full_scaled,
        y_val=val_df[TARGET_COL].to_numpy(dtype=int),
        dates_val=val_df["Date"],
        X_test_primary_scaled=X_test_primary_scaled,
        X_test_full_scaled=X_test_full_scaled,
        y_test=test_df[TARGET_COL].to_numpy(dtype=int),
        dates_test=test_df["Date"],
        df_test_raw=test_df,
        scaler_primary=scaler_primary,
        scaler_full=scaler_full,
    )


if __name__ == "__main__":
    from src.data_loader import load_and_combine_data
    from src.feature_engineering import create_features_and_target
    raw_df = load_and_combine_data()
    clean_df = create_features_and_target(raw_df)
    splits = prepare_dataset_splits(clean_df)
