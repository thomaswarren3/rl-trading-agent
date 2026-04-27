# RL Trading Agent — Project Handoff Document
*Last updated: April 27 2026*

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
- Stable Baselines3 — RL training (PPO, A2C, DDPG)
- Gymnasium — environment interface
- yfinance — historical data
- Alpaca paper trading API — live execution (paper trading only so far)
- PyTorch with CUDA (RTX 4050 Laptop GPU, 6GB VRAM)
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
│   └── rolling_train.py        # quarterly rolling ensemble loop
├── evaluation/
│   ├── evaluate.py             # equity curves, Sharpe, drawdown plots
│   ├── baseline.py             # buy-and-hold benchmark comparison
│   └── rolling_evaluate.py     # full rolling results visualization
├── evaluation/plots/           # saved chart images (gitignored)
├── evaluation/rolling/         # rolling run CSVs (gitignored)
├── models/                     # saved model .zip files (gitignored)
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
- LLM inputs (future): anonymize ticker names and dates

### Current Config (config/config.py)
```python
DOW_30_TICKERS      # 29 stocks (WBA delisted, removed)
TRAIN: 2015-2021
VAL:   2022
TEST:  2023-2024
ROLLING_WINDOW_DAYS = 20     # technical indicators
TRAIN_WINDOW_DAYS   = 63     # quarterly
VALIDATION_WINDOW_DAYS = 63  # quarterly
H_MAX               = 50     # max shares per trade
INITIAL_CAPITAL     = 100_000
TRANSACTION_COST    = 0.0005  # 0.05% per trade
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
- **Turbulence detection:** If avg stock moves >5% in a day,
  clip actions to [-1, 1] to reduce position sizing
- **Sells execute before buys** to free up cash first
- **Safety checks:** nan_to_num on observations,
  balance/price > 0 check before buying
- **Known gap:** Transaction cost is flat — ATR-based slippage
  modeling is built into features but not yet wired into cost model

---

## Training Configurations

### Single Run (training/train.py)
```python
PPO(
    policy        = "MlpPolicy",
    learning_rate = 1e-4,
    n_steps       = 2048,
    batch_size    = 128,
    n_epochs      = 10,
    gamma         = 0.99,
    gae_lambda    = 0.95,
    clip_range    = 0.2,
    ent_coef      = 0.05,
    vf_coef       = 0.5,
    max_grad_norm = 0.5,
    device        = "cuda",
    net_arch      = [256, 256, 128]
)
TOTAL_TIMESTEPS = 500_000
```

### Rolling Ensemble (training/rolling_train.py)
- Trains PPO + A2C + DDPG every quarter on growing window
- Validates each agent on next 63 days, selects best by Sharpe ratio
- Trades with selected agent for following quarter
- Scaled timesteps: `base + (quarter_num × 10_000)` capped at 400k
- Anomaly bootstrapping: COVID crash + 2022 bear market upweighted
- Hard drawdown circuit breaker: holds cash if portfolio drops >15% from peak
- DDPG config: `buffer_size=100_000, optimize_memory_usage=True`
  (fixes 4GB VRAM overflow on RTX 4050)
- Real-time progress callback: prints every 50k steps with ETA

---

## Results

### Single PPO Run — 500k timesteps
- Val 2022: +9.73% return, Sharpe +0.48 — beats benchmark by ~14%
- Test 2023-2024: ~+8% return vs benchmark +27.82%
- Max Drawdown: -18.41%
- Diagnosis: Agent trades actively, captures bear market avoidance,
  but gets whipsawed in choppy 2024 conditions

### Rolling Ensemble Run 1 ✅ Current Best
**Period: 2022-01-01 to 2024-12-31, 11 quarters**
- **Total Return: +18.02%**
- **Final Value: $118,018**
- **Sharpe Ratio: 0.41**
- **Max Drawdown: -15.26%**
- Buy & Hold over same period: ~+38% but with -18% max drawdown

**Quarter-by-quarter breakdown:**
| Q | Trade Period | Selected | Val Sharpe | Return | Portfolio |
|---|-------------|----------|------------|--------|-----------|
| 1 | May-Aug 2022 | DDPG | -0.89 | -0.63% | $99,368 |
| 2 | Aug-Oct 2022 | PPO | +1.03 | +1.86% | $101,213 |
| 3 | Nov 22-Mar 23 | PPO | +1.37 | -1.26% | $99,938 |
| 4 | Mar-Jun 2023 | A2C | -1.08 | +0.90% | $100,838 |
| 5 | Jun-Aug 2023 | A2C | +1.44 | +0.35% | $101,194 |
| 6 | Sep-Nov 2023 | DDPG | +1.58 | +6.76% | $108,032 |
| 7 | Dec 23-Mar 24 | A2C | +3.09 | +2.11% | $110,308 |
| 8 | Mar-Jun 2024 | A2C | +0.26 | -1.30% | $108,879 |
| 9 | Jun-Sep 2024 | A2C | -0.07 | +4.72% | $114,020 |
| 10 | Sep-Dec 2024 | A2C | +3.66 | +3.99% | $118,568 |
| 11 | Dec 2024 | PPO | +2.86 | -0.46% | $118,019 |

**Key observations:**
- A2C selected 6/11 quarters — best performer in choppy/transitional markets
- PPO selected in sustained trend quarters (Q2, Q3, Q11)
- DDPG won Q6 (+6.76%) — best single quarter, but handicapped by VRAM
  issue in most other quarters (buffer fix now applied for next run)
- Bear market phase (Q1-Q5): +1.7% total vs buy-and-hold -15%
- Recovery phase (Q6-Q10): +17.4% total, strong compounding
- Validation Sharpe trended from -0.89 (Q1) to +3.66 (Q10) —
  growing window working as papers described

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
- [x] Scaled timesteps per quarter
- [x] Real-time training progress callback
- [x] Evaluation with equity curves, drawdown, rolling Sharpe plots
- [x] Buy-and-hold benchmark comparison
- [x] Full rolling results visualization with algorithm coloring

---

## What's Next (in priority order)

### Immediate (next run)
1. **Run rolling_train.py again** with all fixes now in place —
   DDPG buffer fix, scaled timesteps, anomaly bootstrapping properly
   placed, circuit breaker. Expect meaningfully better DDPG performance
   and improved overall Sharpe.

### Short Term
2. **ATR-based slippage modeling** in trading_env.py
   - Wire ATR into transaction cost: `slippage = base_cost + (atr_norm × 0.1)`
   - Makes cost model realistic, reduces overtrading in volatile stocks
3. **Weekly timeframe features** in features.py
   - Add weekly OHLCV aggregated alongside daily
   - Papers showed multi-timeframe dramatically improves stability
4. **Lower circuit breaker threshold** from -15% to -12%
5. **Walk-forward validation** — average Sharpe across multiple
   shorter windows instead of one 63-day window, reduces overfitting
   to validation period

### Medium Term
6. **LLM sentiment layer** (Phase 4)
   - Source: financial news API (NewsAPI, Alpaca news, or SEC filings)
   - Model: FinBERT for sentiment, or fine-tuned LLaMA
   - Integration: anonymize tickers + dates, feed as additional
     state features or action gate
   - Reference implementation: TradingAgents repo
     (https://github.com/TauricResearch/TradingAgents)
   - Expected impact: papers showed statistically significant
     Sharpe improvement, biggest remaining alpha source

### Long Term
7. **Live paper trading** on Alpaca
   - Connect trading_env.py signals to Alpaca API
   - Run agent in real market hours with fake money
   - Monitor for 3-6 months before considering real capital
8. **Real money trading** — only after sustained paper trading outperformance

---

## Known Issues / Watch Outs
- **Validation-trading gap** — validation Sharpe consistently higher
  than realized trading returns, suggests mild overfitting to val window.
  Walk-forward validation will help.
- **DDPG VRAM issue** — fixed with buffer_size=100_000 but not yet
  tested in a full run. Should dramatically improve DDPG performance.
- **Bull market participation gap** — ensemble made +18% vs buy-and-hold
  +38% in 2023-2024 bull run. Agent is too conservative in strong uptrends.
  Scaled timesteps and better DDPG should help.
- **Q11 only 19 trading days** — cursor ran out of data, not meaningful.
- **websockets version conflict** — alpaca-trade-api warning, harmless.
- **WBA removed from tickers** — delisted from Dow, 29 stocks total.

---

## Paper Compliance Audit
| Requirement | Status |
|-------------|--------|
| Log return reward with cost penalty | ✅ Implemented |
| Strict chronological splits | ✅ Implemented |
| Rolling window normalization only | ✅ Implemented |
| Percentage changes not absolute prices | ✅ Implemented |
| 63-day growing window retraining | ✅ Implemented |
| Sharpe-based ensemble selection | ✅ Implemented |
| PPO + A2C + DDPG ensemble | ✅ Implemented |
| Anomaly bootstrapping | ✅ Implemented |
| Turbulence detection | ✅ Implemented |
| Hard drawdown circuit breaker | ✅ Implemented |
| ATR-based slippage modeling | ⚠️ ATR computed, not wired in yet |
| Weekly multi-timeframe features | ❌ Not started |
| Walk-forward validation | ❌ Not started |
| LLM sentiment layer | ❌ Phase 4 |

---

## How to Resume in a New Chat
1. Share this HANDOFF.md with the new Claude instance
2. Say what you want to work on next, e.g.:
   - "Run rolling_train.py with all fixes and analyze results"
   - "Implement ATR-based slippage modeling"
   - "Add weekly timeframe features"
   - "Start the LLM sentiment layer"
3. New Claude will have full context to continue seamlessly

---

## Commands Reference
```bash
# Activate environment (Windows)
venv\Scripts\activate

# Data pipeline
python data/download.py
python data/features.py
python data/check.py

# Training
python training/train.py              # single PPO run
python training/rolling_train.py      # full rolling ensemble

# Evaluation
python evaluation/evaluate.py         # single model charts
python evaluation/baseline.py         # buy-and-hold comparison
python evaluation/rolling_evaluate.py # rolling ensemble charts

# Git
git add .
git commit -m "message"
git push origin main
```

---

## GPU Notes (RTX 4050 Laptop, 6GB VRAM)
- CUDA confirmed working: `torch.cuda.is_available() == True`
- PyTorch installed with CUDA 12.1 support
- DDPG buffer overflow fixed: `buffer_size=100_000`
- Each quarter takes ~30-40 minutes for 3 agents at 200k steps
- Full 11-quarter run takes ~6-7 hours
- To check GPU usage during training: `nvidia-smi` in separate terminal