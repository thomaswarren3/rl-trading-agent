
import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    ROLLING_WINDOW_DAYS
)

def compute_features(df):
    """
    Computes technical indicators using strictly rolling windows.
    No global statistics are used — every calculation only looks backward.
    This prevents look-ahead bias.
    """
    df = df.copy()
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    result = []

    for ticker in df["ticker"].unique():
        stock = df[df["ticker"] == ticker].copy()
        stock = stock.sort_values("date").reset_index(drop=True)

        w = ROLLING_WINDOW_DAYS  # 20 days

        # ── Price Returns (percentage changes, not absolutes) ──────────
        stock["returns"]        = stock["close"].pct_change()
        stock["log_return"]     = np.log(stock["close"] / stock["close"].shift(1))
        stock["high_low_range"] = (stock["high"] - stock["low"]) / stock["close"]
        stock["close_open"]     = (stock["close"] - stock["open"]) / stock["open"]

        # ── Moving Averages ────────────────────────────────────────────
        stock["sma_20"]  = stock["close"].rolling(window=w).mean()
        stock["ema_20"]  = stock["close"].ewm(span=w, adjust=False).mean()

        # Price position relative to moving averages (normalized)
        stock["close_to_sma20"] = (stock["close"] - stock["sma_20"]) / stock["sma_20"]
        stock["close_to_ema20"] = (stock["close"] - stock["ema_20"]) / stock["ema_20"]

        # ── Bollinger Bands ────────────────────────────────────────────
        rolling_std         = stock["close"].rolling(window=w).std()
        stock["bb_upper"]   = stock["sma_20"] + (2 * rolling_std)
        stock["bb_lower"]   = stock["sma_20"] - (2 * rolling_std)
        stock["bb_width"]   = (stock["bb_upper"] - stock["bb_lower"]) / stock["sma_20"]
        stock["bb_position"] = (stock["close"] - stock["bb_lower"]) / (stock["bb_upper"] - stock["bb_lower"])

        # ── MACD ───────────────────────────────────────────────────────
        ema_12              = stock["close"].ewm(span=12, adjust=False).mean()
        ema_26              = stock["close"].ewm(span=26, adjust=False).mean()
        stock["macd"]       = ema_12 - ema_26
        stock["macd_signal"] = stock["macd"].ewm(span=9, adjust=False).mean()
        stock["macd_hist"]  = stock["macd"] - stock["macd_signal"]

        # Normalize MACD by price to make it scale-invariant
        stock["macd_norm"]  = stock["macd"] / stock["close"]

        # ── RSI ────────────────────────────────────────────────────────
        delta   = stock["close"].diff()
        gain    = delta.clip(lower=0).rolling(window=w).mean()
        loss    = (-delta.clip(upper=0)).rolling(window=w).mean()
        rs      = gain / (loss + 1e-10)
        stock["rsi"] = 100 - (100 / (1 + rs))
        stock["rsi_normalized"] = (stock["rsi"] - 50) / 50  # center around 0

        # ── Volume Features ────────────────────────────────────────────
        stock["volume_change"]  = stock["volume"].pct_change()
        stock["volume_sma20"]   = stock["volume"].rolling(window=w).mean()
        stock["volume_ratio"]   = stock["volume"] / (stock["volume_sma20"] + 1e-10)

        # ── Volatility ─────────────────────────────────────────────────
        stock["volatility_20"]  = stock["returns"].rolling(window=w).std()

        # ATR for slippage modeling later
        tr1 = stock["high"] - stock["low"]
        tr2 = abs(stock["high"] - stock["close"].shift(1))
        tr3 = abs(stock["low"]  - stock["close"].shift(1))
        stock["atr"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1).rolling(window=w).mean()
        stock["atr_normalized"] = stock["atr"] / stock["close"]

        # ── Rolling Normalization of Close Price ───────────────────────
        # Use rolling mean/std so we never use future data for normalization
        rolling_mean        = stock["close"].rolling(window=w).mean()
        rolling_std_close   = stock["close"].rolling(window=w).std()
        stock["close_normalized"] = (stock["close"] - rolling_mean) / (rolling_std_close + 1e-10)

        result.append(stock)

    combined = pd.concat(result, ignore_index=True)

    # Drop rows where indicators couldn't be computed (first ~26 rows per ticker)
    combined = combined.dropna()
    combined = combined.sort_values(["date", "ticker"]).reset_index(drop=True)

    return combined


def process_split(split_name):
    """Loads raw data, computes features, saves to processed folder."""
    input_path  = os.path.join(RAW_DATA_PATH, f"{split_name}.csv")
    output_path = os.path.join(PROCESSED_DATA_PATH, f"{split_name}_features.csv")

    print(f"\nProcessing {split_name} split...")

    df = pd.read_csv(input_path, parse_dates=["date"])
    print(f"  Loaded {len(df)} raw rows")

    featured = compute_features(df)
    print(f"  After feature engineering: {len(featured)} rows")
    print(f"  Features created: {len(featured.columns)} columns")
    print(f"  Columns: {list(featured.columns)}")

    os.makedirs(PROCESSED_DATA_PATH, exist_ok=True)
    featured.to_csv(output_path, index=False)
    print(f"  Saved to {output_path}")

    return featured


def main():
    print("=" * 50)
    print("Feature Engineering Pipeline")
    print("No look-ahead bias — rolling windows only")
    print("=" * 50)

    train = process_split("train")
    val   = process_split("val")
    test  = process_split("test")

    print("\n" + "=" * 50)
    print("Feature engineering complete. Summary:")
    print(f"  Train: {len(train)} rows, {len(train.columns)} features")
    print(f"  Val:   {len(val)} rows,   {len(val.columns)} features")
    print(f"  Test:  {len(test)} rows,  {len(test.columns)} features")
    print("=" * 50)


if __name__ == "__main__":
    main()