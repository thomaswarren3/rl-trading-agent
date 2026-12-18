# xsection/baselines.py
#
# Simple, well-documented strategies that any model has to beat.
# Each returns a weekly net-return series indexed by signal date.

import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xsection.backtest import run_backtest
from xsection.config import COST_BPS


def equal_weight(panel):
    """Every eligible index member, equal weight, rebalanced weekly."""
    return run_backtest(panel.assign(_one=1.0), "_one", top_fraction=1.0)["net"]


def momentum(panel):
    """Top decile by 12-month return, skipping the most recent month."""
    return run_backtest(panel, "mom_12_1")["net"]


def low_volatility(panel):
    """Top decile by lowest 60-day volatility."""
    return run_backtest(panel.assign(_lowvol=-panel["vol_60"]), "_lowvol")["net"]


def spy_buy_hold(spy):
    return spy.set_index("date")["spy_ret_1w"]


def spy_trend(spy):
    """Hold SPY while it closes above its 200-day average, else cash."""
    s       = spy.set_index("date")
    held    = s["spy_above_sma200"].astype(bool)
    switch  = held.ne(held.shift()).astype(float)
    switch.iloc[0] = float(held.iloc[0])
    return s["spy_ret_1w"].where(held, 0.0) - switch * COST_BPS / 1e4


BASELINES = {
    "EW universe":  lambda p, s: equal_weight(p),
    "Momentum 12-1": lambda p, s: momentum(p),
    "Low vol":      lambda p, s: low_volatility(p),
    "SPY":          lambda p, s: spy_buy_hold(s),
    "SPY trend":    lambda p, s: spy_trend(s),
}
