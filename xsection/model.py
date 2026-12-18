# xsection/model.py
#
# Walk-forward LightGBM ranker.
#   - Expanding training window, retrained every RETRAIN_EVERY weeks.
#   - Purge: a training row's label (TARGET_WEEKS forward return) must be
#     fully known before the first prediction date it is used for.
#   - Hyperparameters are fixed up front, not tuned on backtest results.
#   - Trained once per seed; the score is the average across seeds.

import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xsection.config import MIN_TRAIN_WEEKS, PURGE_WEEKS, RETRAIN_EVERY, SEEDS
from xsection.features import FEATURES

X_COLS = [f"r_{c}" for c in FEATURES]

PARAMS = dict(
    objective="regression",
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=500,
    subsample=0.7,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=5.0,
    n_jobs=-1,
    verbose=-1,
)


def walk_forward(panel, seeds=SEEDS):
    """
    Returns panel rows from the first prediction date onward with one
    score column per seed ('lgbm_s{seed}') plus their mean ('lgbm').
    """
    weeks  = np.array(sorted(panel["date"].unique()))
    by_wk  = {d: g for d, g in panel.groupby("date")}
    labelled = panel.dropna(subset=["label"])
    preds  = []

    starts = range(MIN_TRAIN_WEEKS, len(weeks), RETRAIN_EVERY)
    for n, i in enumerate(starts, 1):
        # Label of week j needs prices through week j + TARGET_WEEKS,
        # so only weeks before i - PURGE_WEEKS are known at week i
        train_end = weeks[i - PURGE_WEEKS]
        train     = labelled[labelled["date"] < train_end]
        test      = pd.concat([by_wk[d] for d in weeks[i:i + RETRAIN_EVERY]])

        out = test[["date", "ticker"]].copy()
        for s in seeds:
            m = lgb.LGBMRegressor(random_state=s, **PARAMS)
            m.fit(train[X_COLS], train["label"])
            out[f"lgbm_s{s}"] = m.predict(test[X_COLS])
        preds.append(out)

        print(f"  retrain {n:>2}/{len(starts)}  train<{pd.Timestamp(train_end).date()} "
              f"({len(train):,} rows)  predict {pd.Timestamp(weeks[i]).date()}"
              f"..{pd.Timestamp(weeks[min(i + RETRAIN_EVERY, len(weeks)) - 1]).date()}")

    scores = pd.concat(preds, ignore_index=True)
    scores["lgbm"] = scores[[f"lgbm_s{s}" for s in seeds]].mean(axis=1)
    return panel.merge(scores, on=["date", "ticker"], how="inner")


def feature_importance(panel, seed=0):
    """Gain importance from one model fit on all labelled data (for reading only)."""
    labelled = panel.dropna(subset=["label"])
    m = lgb.LGBMRegressor(random_state=seed, importance_type="gain", **PARAMS)
    m.fit(labelled[X_COLS], labelled["label"])
    imp = pd.Series(m.feature_importances_, index=FEATURES)
    return (imp / imp.sum()).sort_values(ascending=False)
