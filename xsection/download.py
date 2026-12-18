# xsection/download.py
#
# Downloads split/dividend-adjusted daily OHLCV for every ticker that was
# in the S&P 500 at any point since PRICE_START, plus SPY as a benchmark.
# Stocks that were delisted or acquired often have no data on Yahoo —
# the script reports coverage so the remaining survivorship bias is visible.

import os
import sys
import time

import pandas as pd
import yfinance as yf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xsection.config import DATA_DIR, PRICES_PATH, PRICE_START
from xsection.universe import load_membership

CHUNK = 100


def download_chunk(tickers, start):
    raw = yf.download(
        tickers, start=start, auto_adjust=True, group_by="ticker",
        progress=False, threads=True,
    )
    frames = []
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            continue
        df = raw[t].dropna(subset=["Close"])
        if df.empty:
            continue
        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        df["ticker"] = t
        frames.append(df[["date", "ticker", "open", "high", "low", "close", "volume"]])
    return frames


def main():
    membership = load_membership()
    tickers    = sorted(membership["yf_ticker"].unique()) + ["SPY"]
    print(f"Downloading {len(tickers)} tickers from {PRICE_START}...")

    frames = []
    for i in range(0, len(tickers), CHUNK):
        chunk = tickers[i:i + CHUNK]
        got   = download_chunk(chunk, PRICE_START)
        frames.extend(got)
        print(f"  {i + len(chunk):>4}/{len(tickers)}  ({len(got)}/{len(chunk)} with data)")
        time.sleep(1)

    prices = pd.concat(frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None)
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    prices.to_pickle(PRICES_PATH)

    have    = set(prices["ticker"])
    missing = membership[~membership["yf_ticker"].isin(have)]
    current_missing = missing["end_date"].isna().sum()

    print(f"\nRows: {len(prices):,}   Tickers with data: {len(have)}")
    print(f"Date range: {prices['date'].min().date()} to {prices['date'].max().date()}")
    print(f"Missing: {len(missing)} tickers ({current_missing} current members)")
    print(f"  mostly delisted/acquired names, e.g. {list(missing['yf_ticker'][:12])}")
    print(f"Saved to {PRICES_PATH}")


if __name__ == "__main__":
    main()
