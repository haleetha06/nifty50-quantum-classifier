"""Data loading and ingestion module for NIFTY 50 historical daily data."""

import os
import glob
import logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close"]


def load_and_combine_data(
    raw_dir: str = "data/raw",
    output_path: str = "data/processed/nifty50_combined.csv",
) -> pd.DataFrame:
    """Discover, load, validate, concatenate, and save all raw NIFTY 50 CSV files.

    Args:
        raw_dir: Directory containing raw yearly CSV files.
        output_path: Path where combined CSV should be saved.

    Returns:
        pd.DataFrame: Clean, sorted, combined DataFrame.
    """
    csv_pattern = os.path.join(raw_dir, "*.csv")
    csv_files = sorted(glob.glob(csv_pattern))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    logger.info("Found %d CSV files in %s", len(csv_files), raw_dir)

    dfs = []
    file_reports = []

    for file_path in csv_files:
        fname = os.path.basename(file_path)
        df_raw = pd.read_csv(file_path)

        # Standardize column headers by stripping whitespace
        df_raw.columns = [c.strip() for c in df_raw.columns]

        # Validate required columns
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in df_raw.columns]
        if missing_cols:
            raise ValueError(f"File {fname} is missing required columns: {missing_cols}")

        # Parse Date safely (handles 'DD Mon YYYY')
        df_raw["Date"] = pd.to_datetime(df_raw["Date"], format="%d %b %Y", errors="coerce")
        if df_raw["Date"].isna().any():
            invalid_dates = df_raw[df_raw["Date"].isna()]
            raise ValueError(f"File {fname} contains {len(invalid_dates)} unparseable dates.")

        # Validate and convert OHLC to numeric
        for col in ["Open", "High", "Low", "Close"]:
            df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")
            if df_raw[col].isna().any():
                raise ValueError(f"File {fname} contains non-numeric values in column {col}")

        file_reports.append({
            "file": fname,
            "rows": len(df_raw),
            "min_date": df_raw["Date"].min().strftime("%Y-%m-%d"),
            "max_date": df_raw["Date"].max().strftime("%Y-%m-%d"),
        })

        dfs.append(df_raw)

    # Concatenate all files
    combined = pd.concat(dfs, ignore_index=True)

    # Sort strictly by Date ascending
    combined = combined.sort_values("Date").reset_index(drop=True)

    # Deduplication checks
    initial_rows = len(combined)
    combined = combined.drop_duplicates()
    if len(combined) < initial_rows:
        logger.warning("Removed %d exact duplicate rows.", initial_rows - len(combined))

    duplicate_dates = combined["Date"].duplicated().sum()
    if duplicate_dates > 0:
        dup_rows = combined[combined["Date"].duplicated(keep=False)]
        raise ValueError(f"Found {duplicate_dates} duplicate dates in combined dataset:\n{dup_rows}")

    # Final validation statistics
    min_date = combined["Date"].min()
    max_date = combined["Date"].max()
    min_close = combined["Close"].min()
    max_close = combined["Close"].max()
    total_rows = len(combined)

    logger.info("=== DATASET VALIDATION REPORT ===")
    logger.info("Total Files Loaded: %d", len(csv_files))
    logger.info("Total Combined Rows: %d", total_rows)
    logger.info("Date Range: %s to %s", min_date.strftime("%Y-%m-%d"), max_date.strftime("%Y-%m-%d"))
    logger.info("Duplicate Dates: %d", duplicate_dates)
    logger.info("Missing OHLC Values: 0")
    logger.info("Close Price Range: %.2f to %.2f", min_close, max_close)

    # Yearly observations
    yearly_counts = combined["Date"].dt.year.value_counts().sort_index()
    logger.info("Observations per Year:\n%s", yearly_counts.to_string())

    # Save processed combined file
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    combined.to_csv(output_path, index=False)
    logger.info("Combined dataset saved to %s", output_path)

    return combined


if __name__ == "__main__":
    load_and_combine_data()
