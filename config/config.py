

# ── Stock Universe ──────────────────────────────────────────
DOW_30_TICKERS = [
    "AXP", "AMGN", "AAPL", "BA", "CAT", "CSCO", "CVX",
    "GS", "HD", "HON", "IBM", "INTC", "JNJ", "KO", "JPM",
    "MCD", "MMM", "MRK", "MSFT", "NKE", "PG", "TRV",
    "UNH", "CRM", "VZ", "V", "WBA", "WMT", "DIS", "DOW"
]

# ── Date Ranges ─────────────────────────────────────────────
TRAIN_START = "2015-01-01"
TRAIN_END   = "2021-12-31"
VAL_START   = "2022-01-01"
VAL_END     = "2022-12-31"
TEST_START  = "2023-01-01"
TEST_END    = "2024-12-31"

# ── Rolling Window Parameters ────────────────────────────────
ROLLING_WINDOW_DAYS    = 20
TRAIN_WINDOW_DAYS      = 63
VALIDATION_WINDOW_DAYS = 63

# ── Agent Parameters ─────────────────────────────────────────
H_MAX            = 10
INITIAL_CAPITAL  = 100_000
TRANSACTION_COST = 0.001

# ── Technical Indicators ─────────────────────────────────────
INDICATORS = ["macd", "rsi_30", "cci_30", "dx_30"]

# ── Paths ────────────────────────────────────────────────────
RAW_DATA_PATH       = "data/raw/"
PROCESSED_DATA_PATH = "data/processed/"