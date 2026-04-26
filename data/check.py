
import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import PROCESSED_DATA_PATH

df = pd.read_csv(os.path.join(PROCESSED_DATA_PATH, "train_features.csv"), parse_dates=["date"])

print("=" * 50)
print("TRAIN DATA SANITY CHECK")
print("=" * 50)

print(f"\nShape: {df.shape}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Tickers: {sorted(df['ticker'].unique())}")
print(f"\nFeatures:\n{list(df.columns)}")
print(f"\nSample row for AAPL:")
print(df[df['ticker'] == 'AAPL'].iloc[0])
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
print(f"\nBasic stats:")
print(df[["returns", "rsi", "macd_norm", "volatility_20", "bb_position"]].describe())