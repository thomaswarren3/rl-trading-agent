# evaluation/baseline.py

import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import PROCESSED_DATA_PATH, INITIAL_CAPITAL

df = pd.read_csv(
    os.path.join(PROCESSED_DATA_PATH, "val_features.csv"),
    parse_dates=["date"]
)

dates      = sorted(df["date"].unique())
first_day  = df[df["date"] == dates[0]][["ticker", "close"]]
last_day   = df[df["date"] == dates[-1]][["ticker", "close"]]

merged          = first_day.merge(last_day, on="ticker", suffixes=("_start", "_end"))
merged["return"] = (merged["close_end"] - merged["close_start"]) / merged["close_start"]

avg_return = merged["return"].mean()
bh_final   = INITIAL_CAPITAL * (1 + avg_return)

print("=" * 50)
print("BENCHMARK: Equal-Weight Buy and Hold (2022)")
print("=" * 50)
print(f"Average Return:  {avg_return*100:.2f}%")
print(f"Final Value:     ${bh_final:,.2f}")
print()
print("OUR PPO AGENT (2022)")
print("=" * 50)
print(f"Total Return:    0.56%")
print(f"Final Value:     $100,557.00")
print()
print("VERDICT")
print("=" * 50)
if avg_return < 0.0056:
    print("Agent BEAT the benchmark")
else:
    print("Agent UNDERPERFORMED the benchmark")
print(f"Difference: {(0.0056 - avg_return)*100:.2f}%")