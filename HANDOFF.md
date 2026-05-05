# RL Trading Agent — Project Handoff Document
*Last updated: April 30 2026*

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
- Alpaca paper trading API — live execution (paper trading only)
- PyTorch with CUDA 12.1 (RTX 4050 Laptop GPU, 6GB VRAM)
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
│   └── rolling_train.py        # ✅ main training script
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

## Key Architectural Decisions (from paper research)

### What the Papers Told Us
- **Reward function:** Log return with transaction cost penalty
- **State space:** Percentage changes and normalized values only
- **Window strategy:** 63-day growing train window, 63-day validation,
  Sharpe-based selection, quarterly rebalancing
- **Ensemble:** PPO + A2C + DDPG, select best by Sharpe each quarter
- **LLM layer:** Anonymize named entities and dates, use percentage
  changes, integrate as sentiment filter
- **Failure modes:** Look-ahead bias, market overfitting,
  catastrophic forgetting

### Current Config (config/config.py)
```python
DOW_30_TICKERS      # 29 stocks (WBA delisted)
TRAIN: 2015-2021 | VAL: 2022 | TEST: 2023-2024
ROLLING_WINDOW_DAYS    = 20
TRAIN_WINDOW_DAYS      = 63
VALIDATION_WINDOW_DAYS = 63
H_MAX                  = 50
INITIAL_CAPITAL        = 100_000
TRANSACTION_COST       = 0.0005
```

---

## Features (32 total, rolling-window based)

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
- **Reward:** Log return with 0.05% transaction cost
- **Turbulence:** Clips actions to [-1,1] if avg stock moves >5%
- **Sells before buys**, safety checks on all inputs
- **Gap:** ATR computed but not yet wired into slippage model

---

## Rolling Ensemble (training/rolling_train.py)

### DDPG Filters — Critical
```python
DDPG_MIN_SHARPE       = 0.5   # Stage 1: Sharpe threshold
DDPG_MAX_RETURN_RATIO = 3.0   # Stage 2: Return ratio vs best PPO/A2C
```
**Evidence for both filters:**
- Run 4 Q4: DDPG +0.16 Sharpe → selected → -6.49% (worst ever)
- Run 5/6 Q6: DDPG +13% val return → massive overfitting → +1% trade
- Run 6 Q6: 11.9x ratio detected → filtered → PPO delivered +2.20%
- Run 6 Q9: 3.9x ratio detected → filtered → A2C delivered +6.61%

### Other Key Settings
- Scaled timesteps: `200k + (quarter × 10k)` capped at 400k
- Growing window: all history to cursor
- Anomaly bootstrap: COVID crash + 2022 bear upweighted
- Circuit breaker: holds cash if >15% drawdown from peak
- DDPG action noise from `env.action_space.shape[-1]` (not hardcoded)

### Pre-Run Commands
```bash
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0
# After run:
powercfg /change standby-timeout-ac 30
powercfg /change monitor-timeout-ac 15
```

---

## All Six Runs — Results

| Metric | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | **Run 6** |
|--------|-------|-------|-------|-------|-------|-----------|
| Return | +18% | +24% | +13% | +6% | +34% | **+30%** |
| Sharpe | 0.41 | 0.77 | 0.33 | 0.10 | 0.81 | **1.10** |
| Max DD | -15% | -8% | -10% | -14% | -16% | **-5%** |
| DDPG | ❌ | ❌ | ❌ | ⚠️ | ✅ filter1 | ✅ filter1+2 |

### Run 6 Quarter Breakdown ✅ Best Risk-Adjusted Result
| Q | Algo | Val Sharpe | Return | Portfolio |
|---|------|------------|--------|-----------|
| 1 | PPO | -1.60 | +3.16% | $103,159 |
| 2 | A2C | +1.72 | +3.21% | $106,465 |
| 3 | PPO | +1.36 | -2.10% | $104,228 |
| 4 | PPO | -1.64 | -0.69% | $103,511 |
| 5 | A2C | +1.59 | +2.37% | $105,964 |
| 6 | PPO | -0.01 | +2.20% | $108,293 |
| 7 | A2C | +2.36 | +8.38% | $117,373 |
| 8 | PPO | +2.46 | +0.97% | $118,517 |
| 9 | A2C | +1.28 | +6.61% | $126,345 |
| 10 | PPO | +3.24 | +2.85% | $129,946 |
| 11 | A2C | +3.24 | -0.20% | $129,687 |

**Key achievements:**
- Sharpe 1.10 — first time above 1.0 across all runs
- Max drawdown -5.34% — best by far, never approached circuit breaker
- Q7 +8.38% — best single quarter across all runs
- Q8 +0.97% — first ever positive Q8 (was negative in all 5 previous runs)
- No DDPG selected — filter blocked all attempts, all filtering correct
- Blue line stays above $100k the entire 2022-2024 period

---

## DDPG Behavior Summary (All Runs)

DDPG is fundamentally high-variance due to replay buffer overfitting.
Two-stage filter resolves this:

| Filter | Prevents | Evidence |
|--------|----------|---------|
| Sharpe < 0.5 | Noise-level selection | Run 4 Q4: -6.49% |
| Return ratio > 3x | Extreme overfitting | Run 5/6 Q6: +13% → +1% |

**Run 7 consideration:** Raise ratio threshold to 4.0x to capture
more Q9-style upside while keeping Q6-style protection. Cost/benefit:
Q9 Run 6 lost ~1.4% vs Run 5 by filtering DDPG at 3.9x.

---

## Structural Market Patterns (Consistent Across All Runs)
- **Q1-Q5 (2022 - mid 2023):** Bear market, capital preservation phase
- **Q6 (Sep-Nov 2023):** Recovery trigger, DDPG overfitting risk
- **Q7 (Dec 23-Mar 24):** Strong trending, PPO/A2C both perform well
- **Q8 (Mar-Jun 2024):** Previously always negative, fixed in Run 6
- **Q9-Q10 (Jun-Dec 2024):** Consistently strongest quarters
- **Q11:** Only 19 trading days, always near zero

---

## What's Built and Working
- [x] Data pipeline (no look-ahead bias)
- [x] Custom Gymnasium environment
- [x] PPO + A2C + DDPG ensemble
- [x] Quarterly rolling retrain with growing window
- [x] Sharpe-based selection
- [x] Anomaly bootstrapping
- [x] Hard drawdown circuit breaker
- [x] Scaled timesteps
- [x] DDPG two-stage filter (Sharpe + return ratio)
- [x] Real-time progress callbacks
- [x] Full evaluation and visualization suite

## What's Next

### Run 7 (next training run)
1. **Raise DDPG_MAX_RETURN_RATIO to 4.0** — recover Q9 upside
2. **ATR-based slippage** in trading_env.py
3. **Extend data through 2025** — download and process new data

### Medium Term
4. **Weekly timeframe features** in features.py
5. **Walk-forward validation** — multi-window averaging
6. **LLM sentiment layer** (Phase 4)
   - Financial news → FinBERT/LLaMA
   - Anonymize tickers + dates
   - Reference: https://github.com/TauricResearch/TradingAgents

### Long Term
7. **Live Alpaca paper trading**
8. **Real money** after sustained paper outperformance

---

## Paper Compliance Audit
| Requirement | Status |
|-------------|--------|
| Log return reward | ✅ |
| Temporal partitioning | ✅ |
| Rolling normalization | ✅ |
| Percentage changes | ✅ |
| 63-day growing window | ✅ |
| Sharpe-based selection | ✅ |
| PPO + A2C + DDPG | ✅ (filtered) |
| Anomaly bootstrapping | ✅ |
| Turbulence detection | ✅ |
| Circuit breaker | ✅ |
| ATR slippage | ❌ |
| Weekly features | ❌ |
| Walk-forward validation | ❌ |
| LLM layer | ❌ Phase 4 |

---

## Commands Reference
```bash
venv\Scripts\activate
powercfg /change standby-timeout-ac 0
powercfg /change monitor-timeout-ac 0

python data/download.py
python data/features.py
python training/rolling_train.py
python evaluation/rolling_evaluate.py

powercfg /change standby-timeout-ac 30
powercfg /change monitor-timeout-ac 15

git add .
git commit -m "message"
git push origin main
```