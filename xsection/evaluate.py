# xsection/evaluate.py
#
# Runs the LightGBM ranker and all baselines over the same period and
# prints a comparison. By default everything from HOLDOUT_START onward is
# excluded. Run with --holdout exactly once, when the design is final.
#
#   python xsection/evaluate.py
#   python xsection/evaluate.py --holdout

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xsection.backtest import (
    deflated_sharpe, information_coefficient, load_trials, log_trial,
    metrics, run_backtest,
)
from xsection.baselines import BASELINES
from xsection.config import (
    COST_BPS, DATA_DIR, FEATURES_PATH, HOLD_FRACTION, HOLDOUT_START,
    MIN_TRAIN_WEEKS, OUT_DIR, PARAMS_TAG, PURGE_WEEKS, REBALANCE_EVERY,
    RETRAIN_EVERY, SEEDS, TARGET_WEEKS, TOP_FRACTION,
)
from xsection.model import PARAMS, X_COLS, feature_importance, walk_forward


def scored_panel(panel, tag):
    """
    Walk-forward scores, cached on disk. The cache is reused only if every
    setting that affects the model's predictions is unchanged, so
    portfolio-construction changes don't trigger a 15-minute retrain.
    """
    key = repr((PARAMS, X_COLS, SEEDS, TARGET_WEEKS, PURGE_WEEKS, RETRAIN_EVERY,
                MIN_TRAIN_WEEKS, len(panel), panel["date"].max()))
    path = os.path.join(DATA_DIR, f"scores_{tag}.pkl")
    if os.path.exists(path):
        cached = pd.read_pickle(path)
        if cached["key"] == key:
            print(f"Using cached model scores ({path})")
            return cached["scored"]
    print("Walk-forward LightGBM...")
    scored = walk_forward(panel)
    pd.to_pickle({"key": key, "scored": scored}, path)
    return scored


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true",
                    help="evaluate on the locked holdout period (do this once)")
    args = ap.parse_args()

    data  = pd.read_pickle(FEATURES_PATH)
    panel, spy = data["panel"], data["spy"]
    holdout = pd.Timestamp(HOLDOUT_START)

    if not args.holdout:
        # Drop holdout weeks, and the last week whose return ends inside it
        cutoff = holdout - pd.Timedelta(days=7)
        panel  = panel[panel["date"] < cutoff]
        spy    = spy[spy["date"] < cutoff]
        # Labels that peek into the holdout can't be used for training
        fwd_end = panel["date"] + pd.Timedelta(weeks=TARGET_WEEKS + 1)
        panel.loc[fwd_end >= holdout, "label"] = np.nan
    else:
        print("!" * 60)
        print("HOLDOUT EVALUATION — results from here must not feed back")
        print("into the design. Record them and move on to paper trading.")
        print("!" * 60)

    scored = scored_panel(panel, "holdout" if args.holdout else "dev")

    start = scored["date"].min()
    if args.holdout:
        start = max(start, holdout)
    end = scored["date"].max()
    scored = scored[scored["date"] >= start]
    panel  = panel[panel["date"] >= start]
    spy    = spy[(spy["date"] >= start) & (spy["date"] <= end)]

    # ── Strategy returns over the common period ─────────────────────
    portfolio = dict(rebalance_every=REBALANCE_EVERY, hold_fraction=HOLD_FRACTION)
    results = {
        "LightGBM": run_backtest(scored, "lgbm", **portfolio),
        "LightGBM weekly": run_backtest(scored, "lgbm"),
    }
    series = {k: v["net"] for k, v in results.items()}
    for name, fn in BASELINES.items():
        series[name] = fn(panel, spy)
    series = {k: v.dropna() for k, v in series.items()}

    seed_sharpes = [metrics(run_backtest(scored, f"lgbm_s{s}", **portfolio)["net"])["sharpe"]
                    for s in SEEDS]

    m_lgbm = metrics(series["LightGBM"])
    if not args.holdout:
        log_trial("lgbm", PARAMS_TAG, m_lgbm)
    trials = load_trials()
    trials = trials[trials["name"] == "lgbm"]["sharpe_w"].values

    rows = []
    for name, r in series.items():
        m = metrics(r)
        n_trials = trials if name.startswith("LightGBM") else [m["sharpe_w"]]
        rows.append({
            "strategy": name,
            "CAGR":     m["cagr"] * 100,
            "Vol":      m["vol"] * 100,
            "Sharpe":   m["sharpe"],
            "MaxDD":    m["max_dd"] * 100,
            "DSR":      deflated_sharpe(m["sharpe_w"], m["n_weeks"],
                                        m["skew"], m["kurt"], n_trials),
        })
    table = pd.DataFrame(rows).set_index("strategy")

    period = "HOLDOUT" if args.holdout else "DEVELOPMENT"
    print(f"\n{'=' * 66}")
    print(f"{period} PERIOD  {start.date()} to {end.date()}  "
          f"({len(series['LightGBM'])} weeks)")
    print(f"LightGBM: top {TOP_FRACTION:.0%} of eligible S&P 500 members, "
          f"rebalanced every {REBALANCE_EVERY}w, kept while in top {HOLD_FRACTION:.0%}, "
          f"{COST_BPS} bps cost")
    print(f"'LightGBM weekly' = same scores traded weekly with no buffer (v1)")
    print("=" * 66)
    print(table.round(2).to_string())
    print("\nDSR = probability the true Sharpe > 0 after deflating for the "
          f"{len(trials)} LightGBM trial(s) logged")

    print()
    for name, res in results.items():
        print(f"{name:<16} turnover {res['turnover'].mean() * 52:.1f}x/yr   "
              f"cost drag {res['cost'].mean() * 52 * 100:.2f}%/yr   "
              f"gross CAGR {metrics(res['gross'])['cagr'] * 100:.1f}%")
    print(f"Per-seed Sharpe: {', '.join(f'{s:.2f}' for s in seed_sharpes)}")

    for col, label in [("lgbm", "LightGBM"), ("mom_12_1", "Momentum")]:
        src = scored if col == "lgbm" else panel
        ic, t, _ = information_coefficient(src, col, f"fwd_{TARGET_WEEKS}w")
        print(f"IC vs {TARGET_WEEKS}w fwd return — {label:<9} mean {ic:+.4f}  t-stat {t:+.2f}")

    yearly = pd.DataFrame({
        k: (1 + series[k]).groupby(series[k].index.year).prod() - 1
        for k in ["LightGBM", "EW universe", "SPY"]
    }) * 100
    yearly["LGBM - EW"] = yearly["LightGBM"] - yearly["EW universe"]
    print("\nCalendar-year returns (%):")
    print(yearly.round(1).to_string())

    if not args.holdout:
        print("\nFeature importance (gain share, full-sample fit):")
        print(feature_importance(panel).round(3).to_string())

    # ── Save ────────────────────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = "holdout" if args.holdout else "dev"
    table.to_csv(os.path.join(OUT_DIR, f"summary_{tag}.csv"))
    pd.DataFrame(series).to_csv(os.path.join(OUT_DIR, f"weekly_returns_{tag}.csv"))

    fig, ax = plt.subplots(figsize=(12, 6))
    for name, r in series.items():
        ax.plot((1 + r).cumprod(), label=name,
                linewidth=2.2 if name == "LightGBM" else 1.2)
    ax.set_yscale("log")
    ax.set_title(f"Growth of $1 — {period.lower()} period, net of costs")
    ax.grid(True, alpha=0.3)
    ax.legend()
    path = os.path.join(OUT_DIR, f"equity_{tag}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"\nSaved table, weekly returns and {path}")


if __name__ == "__main__":
    main()
