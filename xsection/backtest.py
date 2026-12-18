# xsection/backtest.py
#
# Weekly long-only backtest, performance metrics, and the Deflated Sharpe
# Ratio (Bailey & Lopez de Prado, 2014), which discounts a Sharpe for how
# many strategy variants were tried before finding it.

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xsection.config import COST_BPS, OUT_DIR, TOP_FRACTION, TRIAL_LOG_PATH

PERIODS = 52


def run_backtest(panel, score_col, top_fraction=TOP_FRACTION, cost_bps=COST_BPS,
                 rebalance_every=1, hold_fraction=None):
    """
    Every `rebalance_every` weeks: hold `top_fraction` of eligible stocks by
    score, equal weight. With `hold_fraction`, existing holdings are kept
    while they rank inside the top `hold_fraction`, and only the freed
    slots are refilled — this cuts turnover from rank noise.
    Between rebalances weights drift with returns; a holding that drops out
    of the eligible set (left the index, price < $5) is sold.
    Costs are charged on turnover against the drifted previous portfolio.
    Returns a weekly DataFrame: date, gross, cost, net, turnover, n_held.
    """
    df   = panel.dropna(subset=[score_col, "ret_1w"])
    prev = pd.Series(dtype=float)
    out  = []

    for i, (d, g) in enumerate(df.groupby("date", sort=True)):
        g = g.set_index("ticker")

        if i % rebalance_every == 0:
            k    = max(1, int(round(len(g) * top_fraction)))
            keep = []
            if hold_fraction is not None and len(prev):
                pct  = g[score_col].rank(ascending=False, pct=True)
                keep = [t for t in prev.index
                        if t in pct.index and pct[t] <= hold_fraction]
                keep = sorted(keep, key=lambda t: -g.at[t, score_col])[:k]
            fill = g.drop(index=keep)[score_col].nlargest(k - len(keep)).index
            held = list(keep) + list(fill)
            w    = pd.Series(1.0 / len(held), index=held)
        else:
            w = prev[prev.index.isin(g.index)]
            w = w / w.sum()

        turnover = w.sub(prev, fill_value=0).abs().sum()
        cost     = turnover * cost_bps / 1e4
        r        = g.loc[w.index, "ret_1w"]
        gross    = float((w * r).sum())

        # Drift weights to the end of the week for next week's turnover
        drifted = w * (1 + r)
        prev    = drifted / drifted.sum()

        out.append({"date": d, "gross": gross, "cost": cost,
                    "net": gross - cost, "turnover": turnover, "n_held": len(w)})
    return pd.DataFrame(out).set_index("date")


def metrics(returns):
    r      = pd.Series(returns).dropna()
    equity = (1 + r).cumprod()
    years  = len(r) / PERIODS
    sr_w   = r.mean() / r.std() if r.std() > 0 else 0.0
    return {
        "cagr":      equity.iloc[-1] ** (1 / years) - 1,
        "vol":       r.std() * np.sqrt(PERIODS),
        "sharpe":    sr_w * np.sqrt(PERIODS),
        "max_dd":    (equity / equity.cummax() - 1).min(),
        "sharpe_w":  sr_w,
        "skew":      stats.skew(r),
        "kurt":      stats.kurtosis(r, fisher=False),
        "n_weeks":   len(r),
    }


def information_coefficient(panel, score_col, target_col):
    """Weekly Spearman correlation between score and realised forward return."""
    df = panel.dropna(subset=[score_col, target_col])
    ic = df.groupby("date").apply(
        lambda g: stats.spearmanr(g[score_col], g[target_col])[0],
        include_groups=False,
    )
    return ic.mean(), ic.mean() / ic.std() * np.sqrt(len(ic)), ic


def deflated_sharpe(sr_w, n_obs, skew, kurt, trial_sharpes_w):
    """
    Probability the true Sharpe is > 0 after accounting for the number of
    trials. sr_w and trial_sharpes_w are per-period (weekly) Sharpes.
    """
    n = len(trial_sharpes_w)
    if n > 1:
        var_sr = np.var(trial_sharpes_w, ddof=1)
        gamma  = 0.5772156649
        sr0    = np.sqrt(var_sr) * (
            (1 - gamma) * stats.norm.ppf(1 - 1 / n)
            + gamma * stats.norm.ppf(1 - 1 / (n * np.e))
        )
    else:
        sr0 = 0.0
    denom = np.sqrt(1 - skew * sr_w + (kurt - 1) / 4 * sr_w ** 2)
    return float(stats.norm.cdf((sr_w - sr0) * np.sqrt(n_obs - 1) / denom))


def log_trial(name, params, m):
    """Every variant evaluated gets logged — the count feeds the DSR."""
    os.makedirs(OUT_DIR, exist_ok=True)
    row = pd.DataFrame([{
        "time": datetime.now().isoformat(timespec="seconds"),
        "name": name, "params": params,
        "sharpe": m["sharpe"], "sharpe_w": m["sharpe_w"], "n_weeks": m["n_weeks"],
    }])
    header = not os.path.exists(TRIAL_LOG_PATH)
    row.to_csv(TRIAL_LOG_PATH, mode="a", header=header, index=False)


def load_trials():
    if not os.path.exists(TRIAL_LOG_PATH):
        return pd.DataFrame(columns=["name", "params", "sharpe_w"])
    return pd.read_csv(TRIAL_LOG_PATH)
