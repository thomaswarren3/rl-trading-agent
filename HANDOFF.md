# RL Trading Agent — Project Handoff Document
*Last updated: April 29 2026*

---

## Project Goal
Build a deep reinforcement learning agent that trades the Dow 30
on Alpaca's paper trading API. Target: beat buy-and-hold benchmark
consistently across multiple market regimes. Long-term goal is to
add an LLM sentiment layer and eventually trade with real money.

---

## Stack
- Python 3.10.11 in a venv
- FinRL 0.3.7 — environment scaffolding
- Stable Baselines3 2.3.2 — RL training (PPO, A2C, DDPG)
- Gymnasium — environment interface
- yfinance — historical data
- Alpaca paper trading API — live execution (paper trading only so far)
- PyTorch with CUDA 12.1 (RTX 4050 Laptop GPU, 6GB VRAM)
- VS Code, GitHub repo: rl-trading-agent (private)

---

## Project Structure

```
rl-trading-agent/
├── config/
│   └── config.py               # all parameters in one place
├── data/
│   ├── download.py             # pulls OHLCV from yfinance
│   ├── features.py             # rolling window feature engineering
│   └── check.py                # data sanity check
├── envs/
│   ├── trading_env.py          # custom Gymnasium environment
│   └── test_env.py             # environment smoke test
├── training/
│   ├── train.py                # single PPO training script
│   └── rolling_train.py        # quarterly rolling ensemble loop ✅ main script
├── evaluation/
│   ├── evaluate.py             # single model equity curves
│   ├── baseline.py             # buy-and-hold comparison
│   └── rolling_evaluate.py     # full rolling results visualization
├── evaluation/plots/           # saved charts (gitignored)
├── evaluation/rolling/         # rolling run CSVs (gitignored)
├── models/                     # saved models (gitignored)
└── HANDOFF.md                  # this file
```

---

## Key Architectural Decisions (from paper research)

### What the Papers Told Us
- **Reward function:** Log return `log(P_t+1 / P_t)` with transaction
  cost penalty — scale invariant, handles profit/loss symmetrically
- **State space:** Percentage changes and normalized values only —
  no absolute prices to prevent look-ahead bias
- **Window strategy:** 63-day growing train window, 63-day validation
  window, Sharpe-based agent selection, quarterly rebalancing
- **Ensemble:** PPO + A2C + DDPG, select best by Sharpe ratio each quarter
- **LLM layer:** Anonymize named entities and dates, use percentage
  changes not absolute values, integrate as sentiment filter
- **Failure modes to avoid:** Look-ahead bias in normalization,
  market-specific overfitting, catastrophic forgetting

### Look-Ahead Bias Prevention (Critical)
- All features computed with rolling windows only — never global stats
- Strict chronological split: train 2015-2021, val 2022, test 2023-2024
- Percentage changes not absolute prices fed to agent
- Rolling window normalization using only past data

### Current Config (config/config.py)
```python
DOW_30_TICKERS      # 29 stocks (WBA delisted, removed)
TRAIN: 2015-2021
VAL:   2022
TEST:  2023-2024
ROLLING_WINDOW_DAYS    = 20
TRAIN_WINDOW_DAYS      = 63
VALIDATION_WINDOW_DAYS = 63
H_MAX                  = 50
INITIAL_CAPITAL        = 100_000
TRANSACTION_COST       = 0.0005
```

---

## Features (32 total, all rolling-window based)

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
- **Observation space:** 494-dimensional vector
  `[balance] + [29 holdings] + [29 stocks × 16 features]`
- **Action space:** `Box(-50, 50, shape=(29,))` — shares to buy/sell
- **Reward:** Log return with 0.05% transaction cost penalty
- **Turbulence detection:** If avg stock moves >5% clips actions to [-1,1]
- **Sells execute before buys** to free up cash first
- **Safety checks:** nan_to_num on observations, balance/price > 0
- **Known gap:** ATR computed but not yet wired into slippage model

---

## Rolling Ensemble Config (training/rolling_train.py)

### Algorithm Configs
```python
PPO: lr=1e-4, n_steps=2048, batch=128, epochs=10,
     gamma=0.99, gae=0.95, clip=0.2, ent=0.05,
     net=[256,256,128], device=cuda

A2C: lr=1e-4, n_steps=16, gamma=0.99, gae=0.95,
     ent=0.05, net=[256,256,128], device=cuda

DDPG: lr=1e-4, batch=128, gamma=0.99,
      buffer_size=100_000,
      action_noise=Normal(0, 0.1),
      n_actions derived from env.action_space.shape[-1],
      net=[256,256,128], device=cuda
```

### Rolling Loop Parameters
- Scaled timesteps: `base(200k) + (quarter_num × 10k)` capped at 400k
- Growing window: all history up to cursor
- Anomaly bootstrapping: COVID crash + 2022 bear upweighted
- Hard drawdown circuit breaker: holds cash if >15% from peak
- **DDPG minimum Sharpe threshold: 0.5** — critical fix from Run 5

### Pre-Run Commands (Windows)
```bash
# Prevent sleep during long training runs
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

# Restore after
powercfg /change standby-timeout-ac 30
powercfg /change monitor-timeout-ac 15
```

---

## Results — All Five Runs

| Metric | Run 1 | Run 2 | Run 3 | Run 4 | **Run 5** |
|--------|-------|-------|-------|-------|-----------|
| Total Return | +18.02% | +24.05% | +13.08% | +6.34% | **+33.56%** |
| Final Value | $118,019 | $124,050 | $113,079 | $106,340 | **$133,563** |
| Sharpe Ratio | 0.41 | 0.77 | 0.33 | 0.10 | **0.81** |
| Max Drawdown | -15.26% | -8.07% | -9.82% | -13.90% | -15.80% |
| DDPG working | ❌ | ❌ | ❌ | ⚠️ Broken | ✅ Filtered |
| Buy & Hold | ~+38% | ~+38% | ~+38% | ~+38% | ~+38% |

### Run 5 Quarter Breakdown ✅ Current Best
| Q | Period | Algo | Val Sharpe | Return | Portfolio |
|---|--------|------|------------|--------|-----------|
| 1 | May-Aug 2022 | A2C | -1.63 | +3.65% | $103,647 |
| 2 | Aug-Oct 2022 | A2C | +1.96 | +5.70% | $109,549 |
| 3 | Nov 22-Mar 23 | A2C | +0.85 | -0.66% | $108,822 |
| 4 | Mar-Jun 2023 | A2C | -0.26 | +2.64% | $111,691 |
| 5 | Jun-Aug 2023 | PPO | +0.21 | +0.47% | $112,217 |
| 6 | Sep-Nov 2023 | DDPG | +2.94 | +1.05% | $113,396 |
| 7 | Dec 23-Mar 24 | PPO | +4.45 | +4.43% | $118,423 |
| 8 | Mar-Jun 2024 | PPO | +2.56 | -0.81% | $117,467 |
| 9 | Jun-Sep 2024 | DDPG | +0.91 | +7.97% | $126,824 |
| 10 | Sep-Dec 2024 | PPO | +3.17 | +5.87% | $134,265 |
| 11 | Dec 2024 | DDPG | +2.97 | -0.52% | $133,563 |

### Key Observations
- DDPG filtered 6/11 quarters — threshold prevented all bad selections
- Q6 and Q11 DDPG overfitting still present (high val return → low trade)
- A2C dominated early bear market (Q1-Q4) — best capital preservation ever
- PPO dominated recovery/bull phase (Q7, Q8, Q10) — strong trending
- Q7 Sharpe +4.45 highest validation Sharpe across all runs
- Q9 DDPG +7.97% — best DDPG quarter when filter let it through correctly
- Bear market (Q1-Q5): +12.4% total — far better than all previous runs
- Bull market (Q6-Q10): +19.4% — strong compounding from high base

---

## DDPG Behavior Analysis (Critical for Run 6)

DDPG shows a bimodal pattern — excellent when genuinely trained,
catastrophic when overfitting. The threshold fixes selection noise
but a secondary return filter is needed for extreme overfitting:

| Condition | Action | Evidence |
|-----------|--------|---------|
| DDPG Sharpe < 0.5 | Filter ✅ | Prevents Q4 Run 4 (-6.49%) |
| DDPG Sharpe > 0.5, return normal | Select ✅ | Q9 Run 5 (+7.97%) |
| DDPG Sharpe > 0.5, return extreme (3x best) | Still overfitting ❌ | Q6 (+13% → +1.05%) |

**Run 6 fix:** Add secondary filter — if DDPG val return > 3x best
PPO/A2C val return, treat as overfitting and don't select.

---

## Structural Market Patterns Observed

After 5 runs these patterns are consistent enough to note:
- **Q3 (Nov 22-Mar 23):** Always -0.66% to -1.26% except Run 2 (+3.11%)
- **Q6 (Sep-Nov 23):** DDPG wins when selected but often overfits
- **Q8 (Mar-Jun 24):** Always negative, structural market difficulty
- **Q9-Q10 (Jun-Dec 24):** Always the strongest quarters, +4-8% each
- **Q11:** Always near zero (only 19 trading days)

---

## What's Built and Working
- [x] Data pipeline (download + feature engineering, no look-ahead bias)
- [x] Custom Gymnasium trading environment
- [x] Single PPO training with CUDA acceleration
- [x] Quarterly rolling ensemble (PPO + A2C + DDPG)
- [x] Sharpe-based agent selection each quarter
- [x] Growing window retraining
- [x] Anomaly bootstrapping (COVID crash + 2022 bear)
- [x] Hard drawdown circuit breaker (-15%)
- [x] Scaled timesteps per quarter (200k → 400k)
- [x] Real-time training progress callback
- [x] DDPG minimum Sharpe threshold (0.5)
- [x] DDPG action noise derived from env.action_space.shape[-1]
- [x] Full rolling results visualization with algorithm coloring

## What's Next (in priority order)

### Immediate — Run 6
1. **DDPG extreme return filter** — if DDPG val return > 3x best
   PPO/A2C val return, skip selection (overfitting signal)
2. **ATR-based slippage** in trading_env.py
   - `slippage = base_cost + (atr_norm × 0.1)`
3. **Extend data** — download 2025 data and extend test period

### Medium Term
4. **Weekly timeframe features** in features.py
5. **Walk-forward validation** — average across multiple shorter windows
6. **LLM sentiment layer** (Phase 4)
   - Financial news → FinBERT or fine-tuned LLaMA
   - Anonymize tickers + dates, feed as state features
   - Reference: https://github.com/TauricResearch/TradingAgents

### Long Term
7. **Live paper trading** on Alpaca
8. **Real money** — only after sustained paper trading outperformance

---

## Paper Compliance Audit
| Requirement | Status |
|-------------|--------|
| Log return reward with cost penalty | ✅ |
| Strict chronological splits | ✅ |
| Rolling window normalization only | ✅ |
| Percentage changes not absolute prices | ✅ |
| 63-day growing window retraining | ✅ |
| Sharpe-based ensemble selection | ✅ |
| PPO + A2C + DDPG ensemble | ✅ (with threshold) |
| Anomaly bootstrapping | ✅ |
| Turbulence detection | ✅ |
| Hard drawdown circuit breaker | ✅ |
| DDPG overfitting filter | ⚠️ Threshold only, need return filter |
| ATR-based slippage modeling | ❌ Not wired in yet |
| Weekly multi-timeframe features | ❌ Not started |
| Walk-forward validation | ❌ Not started |
| LLM sentiment layer | ❌ Phase 4 |

---

## Known Issues / Watch Outs
- **DDPG extreme validation return** — when DDPG shows +13-18% val
  return with high Sharpe it's memorizing not generalizing. Secondary
  return filter needed for Run 6.
- **Q8 structural weakness** — Mar-Jun 2024 consistently negative
  across all runs. Market pattern the ensemble can't handle yet.
- **Q6 DDPG overfitting** — consistent across runs, same root cause
  as above.
- **Battery throttling** — always use powercfg commands and stay
  plugged in. Throttling caused 326-minute DDPG run in Run 4 Q9.
- **WBA removed** — delisted from Dow, 29 stocks total.
- **websockets conflict** — alpaca-trade-api warning, harmless.

---

## How to Resume in a New Chat
1. Share this HANDOFF.md
2. State what to work on:
   - "Run 6 with DDPG return filter"
   - "Implement ATR slippage"
   - "Add weekly timeframe features"
   - "Start LLM sentiment layer"
   - "Connect to Alpaca paper trading"

---

## Commands Reference
```bash
# Activate environment (Windows)
venv\Scripts\activate

# Prevent sleep before long runs
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

# Data pipeline
python data/download.py
python data/features.py
python data/check.py

# Training
python training/train.py
python training/rolling_train.py

# Evaluation
python evaluation/evaluate.py
python evaluation/baseline.py
python evaluation/rolling_evaluate.py

# Restore sleep settings after run
powercfg /change standby-timeout-ac 30
powercfg /change monitor-timeout-ac 15

# Git
git add .
git commit -m "message"
git push origin main
```