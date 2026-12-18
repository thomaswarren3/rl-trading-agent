# xsection/config.py
#
# Cross-sectional stock ranking pipeline (S&P 500, weekly rebalance).
# Separate from the RL code in envs/ and training/.

import os

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "xs")
OUT_DIR  = os.path.join(ROOT, "evaluation", "xs")

MEMBERSHIP_PATH = os.path.join(DATA_DIR, "membership.csv")
PRICES_PATH     = os.path.join(DATA_DIR, "prices.pkl")
FEATURES_PATH   = os.path.join(DATA_DIR, "features.pkl")
TRIAL_LOG_PATH  = os.path.join(OUT_DIR, "trial_log.csv")

# ── Dates ────────────────────────────────────────────────────
# Prices start a year before the backtest so 12-month features exist.
PRICE_START    = "2009-01-01"
BACKTEST_START = "2012-01-01"

# Locked holdout: never evaluated during development.
# Only run with --holdout once, after the design is final.
HOLDOUT_START  = "2025-11-01"

# ── Portfolio ────────────────────────────────────────────────
REBALANCE_FREQ = "W-FRI"   # signals at Friday close
TOP_FRACTION   = 0.10      # hold the top decile
REBALANCE_EVERY = 4        # weeks between trades (matches TARGET_WEEKS)
HOLD_FRACTION  = 0.20      # keep a holding while it stays in the top 20%
COST_BPS       = 10        # one-way cost per unit of turnover (0.10%)
MIN_PRICE      = 5.0       # skip penny stocks at signal time
MIN_HISTORY    = 260       # trading days of history required

# ── Model ────────────────────────────────────────────────────
TARGET_WEEKS   = 4         # forward return horizon for the label
PURGE_WEEKS    = TARGET_WEEKS  # gap between train labels and test dates
RETRAIN_EVERY  = 13        # weeks between retrains (quarterly)
MIN_TRAIN_WEEKS = 156      # 3 years before the first prediction
SEEDS          = [0, 1, 2, 3, 4]

# Bump this whenever anything above or in model.PARAMS changes, so each
# variant is logged as its own trial for the Deflated Sharpe Ratio
PARAMS_TAG     = "v2: v1 + rebalance every 4w, hold buffer top20%"
