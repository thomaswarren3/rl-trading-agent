# xsection/features.py
#
# Builds a weekly (date, ticker) panel of features and forward returns.
#
# Timing — no look-ahead:
#   - Features use data up to and including the signal date's close (Friday).
#   - Trades fill at the NEXT trading day's open, not the signal close.
#   - ret_1w is open-to-open from that fill to the next rebalance's fill.
#   - Features are computed once on the full history, so there are no gaps
#     at split boundaries.

import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xsection.config import (
    BACKTEST_START, FEATURES_PATH, MIN_HISTORY, MIN_PRICE,
    PRICES_PATH, REBALANCE_FREQ, TARGET_WEEKS,
)
from xsection.universe import load_membership

FEATURES = [
    "mom_12_1", "mom_6_1", "mom_3m", "rev_1m", "rev_1w",
    "vol_20", "vol_60", "beta_252", "max_ret_21",
    "dist_52w_high", "dist_52w_low", "close_to_sma200",
    "rsi_14", "volume_trend", "log_dollar_vol", "amihud",
]


def wide(prices, col):
    return prices.pivot(index="date", columns="ticker", values=col).sort_index()


def daily_features(close, volume, spy_ret):
    """Each output is a dates x tickers frame using only past data."""
    ret = close.pct_change(fill_method=None)
    f = {}
    f["mom_12_1"] = close.shift(21) / close.shift(252) - 1
    f["mom_6_1"]  = close.shift(21) / close.shift(126) - 1
    f["mom_3m"]   = close / close.shift(63) - 1
    f["rev_1m"]   = close / close.shift(21) - 1
    f["rev_1w"]   = close / close.shift(5) - 1

    f["vol_20"]     = ret.rolling(20, min_periods=15).std()
    f["vol_60"]     = ret.rolling(60, min_periods=45).std()
    f["max_ret_21"] = ret.rolling(21, min_periods=15).max()

    cov = ret.rolling(252, min_periods=200).cov(spy_ret)
    f["beta_252"] = cov.div(spy_ret.rolling(252, min_periods=200).var(), axis=0)

    f["dist_52w_high"]   = close / close.rolling(252, min_periods=200).max() - 1
    f["dist_52w_low"]    = close / close.rolling(252, min_periods=200).min() - 1
    f["close_to_sma200"] = close / close.rolling(200, min_periods=150).mean() - 1

    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / (loss + 1e-12))

    dollar_vol = close * volume
    f["volume_trend"]   = volume.rolling(20).mean() / (volume.rolling(120).mean() + 1)
    f["log_dollar_vol"] = np.log1p(dollar_vol.rolling(20, min_periods=15).mean())
    f["amihud"]         = (ret.abs() / (dollar_vol + 1)).rolling(21, min_periods=15).mean() * 1e9
    return f


def weekly_dates(index):
    """Last trading day of each week."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period(REBALANCE_FREQ)).max().values)


def next_open_prices(open_, close, dates):
    """
    Fill price for a trade decided at each signal date: the next trading
    day's open. If a stock has no further bars (delisted), use its last
    close so the position is exited at the last known price.
    """
    idx       = open_.index
    pos       = idx.searchsorted(dates, side="right")
    valid     = pos < len(idx)
    fills     = pd.DataFrame(np.nan, index=dates, columns=open_.columns)
    fills.loc[dates[valid]] = open_.iloc[pos[valid]].values
    last_close = close.ffill().reindex(dates)
    return fills.fillna(last_close.where(fills.isna()))


def clean_prices(prices, membership):
    """
    Yahoo serves some reused tickers with another company's (or corrupt)
    history, e.g. PARA showing $3,600 in 2023. Drops:
      - zero-volume rows (stale quotes carried forward)
      - tickers whose price moves >100x within two years while they were
        an index member — not plausible for an S&P 500 stock
    """
    prices = prices[prices["volume"] > 0]

    bad = []
    close = wide(prices, "close")
    for t, spells in membership.groupby("yf_ticker"):
        if t not in close:
            continue
        in_spell = pd.Series(False, index=close.index)
        for _, s in spells.iterrows():
            end = s["end_date"] if pd.notna(s["end_date"]) else close.index[-1]
            in_spell |= (close.index >= s["start_date"] - pd.DateOffset(years=1)) & \
                        (close.index <= end)
        c = close[t].where(in_spell).dropna()
        if len(c) and (c.rolling(504, min_periods=100).max() /
                       c.rolling(504, min_periods=100).min()).max() > 100:
            bad.append(t)

    print(f"Excluded {len(bad)} tickers with corrupt history: {bad}")
    return prices[~prices["ticker"].isin(bad)]


def build_panel():
    membership = load_membership()
    prices = clean_prices(pd.read_pickle(PRICES_PATH), membership)
    close  = wide(prices, "close")
    open_  = wide(prices, "open")
    volume = wide(prices, "volume")

    spy_close = close.pop("SPY")
    open_  = open_.drop(columns="SPY")
    volume = volume.drop(columns="SPY")
    spy_ret = spy_close.pct_change(fill_method=None)

    feats = daily_features(close, volume, spy_ret)
    history = close.notna().cumsum()

    dates = weekly_dates(close.index)
    dates = dates[dates >= pd.Timestamp(BACKTEST_START) - pd.DateOffset(years=3)]

    fills  = next_open_prices(open_, close, dates)
    ret_1w = fills.shift(-1) / fills - 1
    fwd    = (fills.shift(-TARGET_WEEKS) / fills - 1)

    rows = []
    for d in dates:
        m = membership
        members = m.loc[(m["start_date"] <= d) &
                        (m["end_date"].isna() | (m["end_date"] > d)), "yf_ticker"]
        tick = close.columns.intersection(members)

        frame = pd.DataFrame({k: v.loc[d, tick] for k, v in feats.items()})
        frame["close"]   = close.loc[d, tick]
        frame["history"] = history.loc[d, tick]
        frame["ret_1w"]  = ret_1w.loc[d, tick]
        frame[f"fwd_{TARGET_WEEKS}w"] = fwd.loc[d, tick]
        frame["date"]    = d
        rows.append(frame.rename_axis("ticker").reset_index())

    panel = pd.concat(rows, ignore_index=True)

    # Eligibility uses only information available at the signal date
    panel = panel[(panel["close"] >= MIN_PRICE) &
                  (panel["history"] >= MIN_HISTORY)]
    panel = panel.dropna(subset=FEATURES)

    # Cross-sectional percentile ranks centred on 0 — removes market-wide
    # level shifts so the model learns relative, not absolute, signals
    g = panel.groupby("date")
    for c in FEATURES:
        panel[f"r_{c}"] = g[c].rank(pct=True) - 0.5
    panel["label"] = g[f"fwd_{TARGET_WEEKS}w"].rank(pct=True) - 0.5

    spy_fills = next_open_prices(spy_close.to_frame(), spy_close.to_frame(), dates)["SPY"]
    spy = pd.DataFrame({
        "date":       dates,
        "spy_ret_1w": (spy_fills.shift(-1) / spy_fills - 1).values,
        "spy_above_sma200": (spy_close > spy_close.rolling(200).mean()).reindex(dates).values,
    })
    return panel.reset_index(drop=True), spy


def main():
    panel, spy = build_panel()
    pd.to_pickle({"panel": panel, "spy": spy}, FEATURES_PATH)

    per_week = panel.groupby("date").size()
    print(f"Panel rows: {len(panel):,}   weeks: {panel['date'].nunique()}")
    print(f"Dates: {panel['date'].min().date()} to {panel['date'].max().date()}")
    print(f"Stocks per week: min {per_week.min()}, median {int(per_week.median())}, max {per_week.max()}")
    print(f"ret_1w stats:\n{panel['ret_1w'].describe()}")
    print(f"Saved to {FEATURES_PATH}")


if __name__ == "__main__":
    main()
