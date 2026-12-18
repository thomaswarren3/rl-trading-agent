> **Pre-audit notes from runs 1 to 8. These results are invalid. See README.md.**

# RL Trading Agent — Project Handoff Document
*Last updated: May 2026*
*Architecture: FROZEN — no further tuning based on backtest observations*

---

## Project Goal
Build a deep reinforcement learning agent that trades the Dow 30
on Alpaca's paper trading API. Target: beat buy-and-hold benchmark
consistently across multiple market regimes. Long-term goal is to
add an LLM sentiment layer and eventually trade with real money.

---

## Stack
- Python 3.10.11 in a venv
- FinRL 0.3.7
- Stable Baselines3 2.3.2 — PPO, A2C, DDPG
- Gymnasium — environment interface
- yfinance — historical data
- Alpaca paper trading API — next phase
- PyTorch with CUDA 12.1 (RTX 4050 Laptop, 6GB VRAM)
- VS Code, GitHub repo: rl-trading-agent (private)

---

## Project Structure

```

rl-trading-agent/
├── config/config.py
├── data/
│   ├── download.py
│   ├── features.py
│   └── check.py
├── envs/
│   ├── trading_env.py
│   └── test_env.py
├── training/
│   ├── train.py
│   └── rolling_train.py        # main script — FROZEN
├── evaluation/
│   ├── evaluate.py
│   ├── baseline.py
│   └── rolling_evaluate.py
├── evaluation/plots/           # gitignored
├── evaluation/rolling/         # gitignored
├── models/                     # gitignored
└── HANDOFF.md

```

---

## Current Config (config/config.py)
```python
DOW_30_TICKERS      # 29 stocks (WBA delisted)
TRAIN: 2015-2021
VAL:   2022
TEST:  2023-2025
ROLLING_WINDOW_DAYS    = 20
TRAIN_WINDOW_DAYS      = 63
VALIDATION_WINDOW_DAYS = 63
H_MAX                  = 50
INITIAL_CAPITAL        = 100_000
TRANSACTION_COST       = 0.0005
```

---

## Features (32 total, rolling-window based — no look-ahead bias)

```

date, ticker, open, high, low, close, volume,
returns, log_return, high_low_range, close_open,
sma_20, ema_20, close_to_sma20, close_to_ema20,
bb_upper, bb_lower, bb_width, bb_position,
macd, macd_signal, macd_hist, macd_norm,
rsi, rsi_normalized,
volume_change, volume_sma20, volume_ratio,
volatility_20, atr, atr_normalized, close_normalized

```

---

## Environment Design (envs/trading_env.py)
- **Observation:** 494-dim `[balance] + [29 holdings] + [29×16 features]`
- **Action:** `Box(-50, 50, shape=(29,))`
- **Reward:** Log return with ATR-based slippage penalty
  - `slippage = TRANSACTION_COST + (atr_normalized × 0.1)`
- **Turbulence:** Clips actions to [-1,1] if avg stock moves >5%
- **Sells before buys**, safety checks on all inputs

---

## Rolling Ensemble — FROZEN Architecture

### Algorithm Configs
```python
PPO: lr=1e-4, n_steps=2048, batch=128, epochs=10,
     gamma=0.99, gae=0.95, clip=0.2, ent=0.05,
     net=[256,256,128], device=cuda

A2C: lr=1e-4, n_steps=16, gamma=0.99, gae=0.95,
     ent=0.05, net=[256,256,128], device=cuda

DDPG: lr=1e-4, batch=128, gamma=0.99,
      buffer=100_000,
      noise=Normal(0, 0.1) from env.action_space.shape[-1],
      net=[256,256,128], device=cuda
```

### Three-Stage DDPG Filter — FROZEN VALUES
```python
DDPG_MIN_SHARPE            = 0.5
DDPG_MAX_RETURN_RATIO      = 4.0
DDPG_CONTRARIAN_MIN_SHARPE = 1.0
```

**Filter 1:** DDPG Sharpe < 0.5 → blocked
**Filter 2:** DDPG return > 4x best non-DDPG return → blocked
**Filter 3:** All non-DDPG negative + DDPG positive + Sharpe < 1.0 → blocked

**Evidence for each filter:**
- F1: Run 4 Q4 at +0.16 Sharpe → -6.49% (worst ever)
- F2: Multiple runs Q6 at +13% val return → +1% trading (12-22x ratios)
- F3: Run 7 Q4 — all others negative, DDPG +0.56 Sharpe → -9.66%

**CRITICAL: Do not tune these values further.**
They were set based on 2022-2024 observations. Changing them
based on new observations would continue the meta-overfitting problem.

### Other Loop Parameters — FROZEN
- Scaled timesteps: `200k + (quarter × 10k)` capped at 400k
- Growing window (all history to cursor)
- Anomaly bootstrap: COVID crash + 2022 bear upweighted
- Hard drawdown circuit breaker: -15% from peak → hold cash

---

## Pre-Run Commands (Windows)
```bash
# Prevent sleep — ALWAYS run before long training
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

# After run
powercfg /change standby-timeout-ac 30
powercfg /change monitor-timeout-ac 15
```

---

## All Eight Runs — Results Summary

| Run | Return | Sharpe | Max DD | Notes |
|-----|--------|--------|--------|-------|
| 1 | +18% | 0.41 | -15% | No DDPG (VRAM issue) |
| 2 | +24% | 0.77 | -8% | No DDPG (API conflict) |
| 3 | +13% | 0.33 | -10% | No DDPG, CPU throttled |
| 4 | +6% | 0.10 | -14% | DDPG working, Q4 disaster -6.49% |
| 5 | +34% | 0.81 | -16% | DDPG filter 1 added |
| 6 | +30% | 1.10 | -5% | DDPG filter 2 added |
| 7 | +15% | 0.24 | -14% | Filter 3 needed, Q4 -9.66% |
| **8** | **+94%** | **1.46** | **-11%** | All 3 filters, 2025 data, FROZEN |

---

## Honest Assessment of Run 8 Results

### What Can Be Trusted
- **2025 quarters (Q12-Q15)** are genuinely clean out-of-sample data
  we never tuned against:
  - Q12: +5.42% (PPO, DDPG blocked 5.7x)
  - Q13: +13.41% (A2C, DDPG blocked)
  - Q14: +21.55% (DDPG correctly selected at 1.52x ratio)
  - Q15: +0.02% (17 days only)
- Filter decisions in 2025 were all correct despite never being
  tuned on 2025 data — suggests the logic generalizes
- Q8 DDPG at +5.89% (2.59x ratio, +4.34 Sharpe) demonstrates
  the filter correctly allows DDPG through when genuinely trained

### What Cannot Be Fully Trusted
- **2022-2024 results are contaminated** by iterative tuning
  We ran 8 versions and made architectural changes based on
  observed failures in this exact period — this is meta-overfitting
- **Q13/Q14 extraordinary returns** (+13%, +21%) could reflect
  genuine alpha OR lucky random seed + strong bull market alignment
- **Specific threshold values** (0.5, 4.0, 1.0) were set based on
  observed failures — may not be optimal on all future data

### The Right Frame
The system has sound architectural principles grounded in academic
papers. The specific tuning is somewhat overfit to 2022-2024.
The only honest evaluation is live paper trading.

---

## Run 8 — Full Quarter Breakdown
| Q | Period | Algo | Sharpe | Return | Portfolio |
|---|--------|------|--------|--------|-----------|
| 1 | May-Aug 2022 | PPO | -0.77 | +0.81% | $100,811 |
| 2 | Aug-Oct 2022 | PPO | +0.77 | +4.28% | $105,126 |
| 3 | Nov 22-Mar 23 | PPO | +0.58 | -1.58% | $103,464 |
| 4 | Mar-Jun 2023 | PPO | -0.52 | -0.25% | $103,206 |
| 5 | Jun-Aug 2023 | A2C | -0.12 | +4.84% | $108,199 |
| 6 | Sep-Nov 2023 | PPO | +0.05 | +1.88% | $110,236 |
| 7 | Dec 23-Mar 24 | A2C | +2.54 | +5.45% | $116,240 |
| 8 | Mar-Jun 2024 | DDPG | +4.34 | +5.89% | $123,086 |
| 9 | Jun-Sep 2024 | A2C | -0.61 | +3.08% | $126,877 |
| 10 | Sep-Dec 2024 | PPO | +3.36 | +7.35% | $136,207 |
| 11 | Dec 24-Mar 25 | A2C | +2.68 | -2.26% | $133,122 |
| 12 | Mar-Jun 2025 | PPO | +0.75 | +5.42% | $140,339 |
| 13 | Jun-Sep 2025 | A2C | +1.23 | +13.41% | $159,161 |
| 14 | Sep-Dec 2025 | DDPG | +2.72 | +21.55% | $193,467 |
| 15 | Dec 2025 | PPO | +1.04 | +0.02% | $193,511 |

---

## Structural Market Patterns (Consistent Across All Runs)
- **Q3 (Nov 22-Mar 23):** Always slightly negative
- **Q6 (Sep-Nov 23):** DDPG consistently overfits (12-22x ratios)
- **Q8 (Mar-Jun 24):** Historically negative, fixed in Runs 6+8
- **Q9-Q10 (Jun-Dec 24):** Strongest 2024 quarters
- **Q11 (Dec 24-Mar 25):** New structural weakness identified
- **Q14 (Sep-Dec 25):** Extraordinary DDPG quarter

---

## What's Built and Working
- [x] Data pipeline (no look-ahead bias, through 2025)
- [x] Custom Gymnasium environment with ATR slippage
- [x] PPO + A2C + DDPG rolling ensemble
- [x] 63-day growing window quarterly retraining
- [x] Sharpe-based agent selection
- [x] Three-stage DDPG filter (FROZEN)
- [x] Anomaly bootstrapping
- [x] Hard drawdown circuit breaker
- [x] Scaled timesteps (200k → 400k)
- [x] Real-time progress callbacks
- [x] Full evaluation and visualization suite

---

## NEXT PHASE — Alpaca Paper Trading

This is the priority. Paper trading provides genuinely forward-looking
data that cannot be overfitted to under any circumstances.

### Setup Steps
1. Verify Alpaca paper trading API keys are in .env
2. Build `trading/paper_trade.py` — connects live agent to Alpaca
3. Use the most recent trained model from `models/` folder
4. Run during market hours (9:30am-4pm ET, Mon-Fri)
5. Monitor for 3-6 months before evaluating

### What to Build
```python
# paper_trade.py needs to:
# 1. Load trained PPO/A2C/DDPG model
# 2. Pull live market data from Alpaca
# 3. Compute features using rolling windows
# 4. Get agent action
# 5. Submit orders via Alpaca API
# 6. Log everything for evaluation
```

### Key Alpaca Endpoints
- Market data: `alpaca-trade-api` or new `alpaca-py` library
- Paper trading base URL: `https://paper-api.alpaca.markets`
- API keys in `.env` as ALPACA_API_KEY and ALPACA_SECRET_KEY

---

## After Paper Trading — LLM Sentiment Layer

The biggest remaining architectural addition from the papers.
**Do not start this until paper trading is established.**

- Source: financial news API (NewsAPI, Alpaca news endpoint)
- Model: FinBERT for sentiment scoring
- Integration: anonymize tickers + dates, feed as additional
  state features
- Reference: https://github.com/TauricResearch/TradingAgents
- Expected impact: statistically significant Sharpe improvement
  per the papers — the biggest remaining alpha source

---

## Paper Compliance Audit (Final State)
| Requirement | Status |
|-------------|--------|
| Log return reward | ✅ |
| Strict temporal partitioning | ✅ |
| Rolling window normalization | ✅ |
| Percentage changes not absolutes | ✅ |
| 63-day growing window | ✅ |
| Sharpe-based selection | ✅ |
| PPO + A2C + DDPG ensemble | ✅ (filtered) |
| Anomaly bootstrapping | ✅ |
| Turbulence detection | ✅ |
| ATR-based slippage | ✅ |
| Hard drawdown circuit breaker | ✅ |
| Weekly timeframe features | ❌ |
| Walk-forward validation | ❌ |
| LLM sentiment layer | ❌ Phase 3 |

---

## Known Issues / Watch Outs
- **DDPG sleep throttling** — if laptop sleeps during DDPG training
  it can take 300-600 minutes instead of 30. Always run powercfg
  commands before starting. Q15 took 632 minutes due to this.
- **Architecture is frozen** — do not tune thresholds or add filters
  based on new backtest observations. Only Alpaca paper trading
  results should inform future changes.
- **2022-2024 results are development data** — treat 2025 results
  and Alpaca paper trading as the honest signal.
- **WBA removed** — delisted from Dow, 29 stocks total.
- **websockets conflict** — alpaca-trade-api warning, harmless.

---

## How to Resume in a New Chat
1. Share this HANDOFF.md
2. State the focus:
   - "Build Alpaca paper trading connection"
   - "Start LLM sentiment layer"
   - "Evaluate paper trading results after X months"
3. New Claude will have full context to continue

---

## Commands Reference
```bash
# Activate environment
venv\Scripts\activate

# Prevent sleep
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

# Data pipeline
python data/download.py
python data/features.py
python data/check.py

# Training (architecture frozen — only run for new time periods)
python training/rolling_train.py

# Evaluation
python evaluation/rolling_evaluate.py
python evaluation/evaluate.py
python evaluation/baseline.py

# Restore sleep
powercfg /change standby-timeout-ac 30
powercfg /change monitor-timeout-ac 15

# Git
git add .
git commit -m "message"
git push origin main
```