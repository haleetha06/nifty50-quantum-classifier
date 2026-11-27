"""Feature engineering module computing exactly four causal indicators and next-day target."""

import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

FEATURE_NAMES = ["daily_return", "volatility_20", "rsi_14", "ma_dev_10"]
TARGET_NAME = "target"


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate the standard 14-period Relative Strength Index (RSI).

    Uses Wilder's smoothing (EMA with alpha = 1 / period).

    Args:
        close: Closing price series.
        period: RSI window period (default: 14).

    Returns:
        pd.Series: Computed RSI values in range [0, 100].
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    # Wilder's smoothing formula: alpha = 1 / period
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    # Calculate RS and RSI
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # Handle edge cases (zero loss -> RSI 100, zero gain -> RSI 0)
    rsi = rsi.fillna(50.0)
    return rsi


def create_features_and_target(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 4 locked causal input features and the binary next-day direction target.

    Features:
        1. daily_return: Close[t] / Close[t-1] - 1
        2. volatility_20: 20-day rolling std of daily_return
        3. rsi_14: 14-period standard Relative Strength Index
        4. ma_dev_10: (Close[t] - SMA10[t]) / SMA10[t]

    Target:
        1 if Close[t+1] > Close[t] else 0

    Args:
        df: Input DataFrame containing 'Date' and 'Close' sorted ascending.

    Returns:
        pd.DataFrame: Clean dataset with features and target, rolling warmup dropped,
                      and unlabelled last row removed.
    """
    data = df.copy().sort_values("Date").reset_index(drop=True)

    # Feature 1: Daily Return
    data["daily_return"] = data["Close"].pct_change()

    # Feature 2: 20-Day Rolling Volatility
    data["volatility_20"] = data["daily_return"].rolling(window=20).std()

    # Feature 3: 14-Day RSI
    data["rsi_14"] = compute_rsi(data["Close"], period=14)

    # Feature 4: 10-Day Moving-Average Deviation
    sma_10 = data["Close"].rolling(window=10).mean()
    data["ma_dev_10"] = (data["Close"] - sma_10) / sma_10

    # Target: Next-day binary market direction
    data[TARGET_NAME] = (data["Close"].shift(-1) > data["Close"]).astype(int)

    # Discard warmup periods where rolling features are NaN (20 trading days)
    clean_data = data.dropna(subset=FEATURE_NAMES).copy()

    # Discard the final row since Close[t+1] is unknown in the historical series
    clean_data = clean_data.iloc[:-1].copy().reset_index(drop=True)

    logger.info("=== FEATURE ENGINEERING SUMMARY ===")
    logger.info("Original Observations: %d", len(data))
    logger.info("Warmup / Unlabelled Rows Dropped: %d", len(data) - len(clean_data))
    logger.info("Final Usable Observations: %d", len(clean_data))
    logger.info("Features Created: %s", FEATURE_NAMES)
    logger.info("Target: %s (1=UP, 0=DOWN)", TARGET_NAME)
    logger.info(
        "Overall Target Distribution: UP=%d (%.2f%%), DOWN=%d (%.2f%%)",
        (clean_data[TARGET_NAME] == 1).sum(),
        (clean_data[TARGET_NAME] == 1).mean() * 100,
        (clean_data[TARGET_NAME] == 0).sum(),
        (clean_data[TARGET_NAME] == 0).mean() * 100,
    )

    return clean_data


if __name__ == "__main__":
    from src.data_loader import load_and_combine_data
    raw_df = load_and_combine_data()
    clean_df = create_features_and_target(raw_df)
