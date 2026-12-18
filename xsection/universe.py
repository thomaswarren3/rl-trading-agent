# xsection/universe.py
#
# Point-in-time S&P 500 membership, so the backtest only holds stocks
# that were actually in the index on each date (avoids survivorship bias).
# Source: github.com/fja05680/sp500 (sp500_ticker_start_end.csv).

import base64
import io
import os
import sys

import pandas as pd
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xsection.config import DATA_DIR, MEMBERSHIP_PATH, PRICE_START

# raw.githubusercontent.com is blocked on some networks; the API is not
API_URL = "https://api.github.com/repos/fja05680/sp500/contents/sp500_ticker_start_end.csv"


def fetch_membership():
    resp = requests.get(API_URL, timeout=30)
    resp.raise_for_status()
    text = base64.b64decode(resp.json()["content"]).decode()
    df   = pd.read_csv(io.StringIO(text), parse_dates=["start_date", "end_date"])

    # Drop membership spells that ended before our price history starts —
    # old reused tickers (e.g. AAL in 1996) would map to the wrong company
    df = df[df["end_date"].isna() | (df["end_date"] >= pd.Timestamp(PRICE_START))]

    # yfinance uses '-' for share classes (BRK.B -> BRK-B)
    df["yf_ticker"] = df["ticker"].str.replace(".", "-", regex=False)
    return df.reset_index(drop=True)


def members_on(membership, date):
    """Tickers in the index on a given date."""
    date = pd.Timestamp(date)
    m = membership
    mask = (m["start_date"] <= date) & (m["end_date"].isna() | (m["end_date"] > date))
    return set(m.loc[mask, "yf_ticker"])


def load_membership():
    return pd.read_csv(MEMBERSHIP_PATH, parse_dates=["start_date", "end_date"])


def main():
    df = fetch_membership()
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(MEMBERSHIP_PATH, index=False)

    print(f"Membership spells since {PRICE_START}: {len(df)}")
    print(f"Unique tickers:   {df['yf_ticker'].nunique()}")
    print(f"Current members:  {df['end_date'].isna().sum()}")
    print(f"Latest change:    {max(df['start_date'].max(), df['end_date'].max()).date()}")
    for d in ["2012-01-03", "2018-01-02", "2025-01-02"]:
        print(f"  Members on {d}: {len(members_on(df, d))}")
    print(f"Saved to {MEMBERSHIP_PATH}")


if __name__ == "__main__":
    main()
