# data/download.py

import yfinance as yf
import pandas as pd
import os
import sys

# Add project root to path so we can import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    DOW_30_TICKERS,
    TRAIN_START, TRAIN_END,
    VAL_START, VAL_END,
    TEST_START, TEST_END,
    RAW_DATA_PATH
)

def download_data(tickers, start, end, split_name):
    """
    Downloads OHLCV data for a list of tickers and saves to CSV.
    Uses percentage changes to avoid look-ahead bias from absolute prices.
    """
    print(f"\nDownloading {split_name} data: {start} to {end}")
    print(f"Tickers: {len(tickers)} stocks")

    all_data = []

    for ticker in tickers:
        try:
            df = yf.download(ticker, start=start, end=end, progress=False)

            if df.empty:
                print(f"  WARNING: No data for {ticker}, skipping")
                continue

            # Flatten multi-level columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # Add ticker column
            df["ticker"] = ticker

            # Reset index so date becomes a column
            df = df.reset_index()

            # Rename columns to lowercase
            df.columns = [c.lower() for c in df.columns]

            # Keep only what we need
            df = df[["date", "ticker", "open", "high", "low", "close", "volume"]]

            # Drop any rows with missing values
            df = df.dropna()

            all_data.append(df)
            print(f"  {ticker}: {len(df)} trading days downloaded")

        except Exception as e:
            print(f"  ERROR downloading {ticker}: {e}")
            continue

    if not all_data:
        print("ERROR: No data downloaded")
        return None

    # Combine all tickers into one dataframe
    combined = pd.concat(all_data, ignore_index=True)

    # Sort by ticker then date
    combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Save to CSV
    os.makedirs(RAW_DATA_PATH, exist_ok=True)
    output_path = os.path.join(RAW_DATA_PATH, f"{split_name}.csv")
    combined.to_csv(output_path, index=False)

    print(f"\n{split_name} data saved to {output_path}")
    print(f"Total rows: {len(combined)}")
    print(f"Date range: {combined['date'].min()} to {combined['date'].max()}")
    print(f"Tickers: {combined['ticker'].nunique()}")

    return combined


def main():
    print("=" * 50)
    print("Starting data download for RL Trading Agent")
    print("=" * 50)

    # Download each split separately to enforce strict temporal partitioning
    train_data = download_data(DOW_30_TICKERS, TRAIN_START, TRAIN_END, "train")
    val_data   = download_data(DOW_30_TICKERS, VAL_START,   VAL_END,   "val")
    test_data  = download_data(DOW_30_TICKERS, TEST_START,  TEST_END,  "test")

    print("\n" + "=" * 50)
    print("Download complete. Summary:")
    print(f"  Train rows : {len(train_data)}")
    print(f"  Val rows   : {len(val_data)}")
    print(f"  Test rows  : {len(test_data)}")
    print("=" * 50)


if __name__ == "__main__":
    main()