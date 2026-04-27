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

## Training Configurations

### Single Run (training/train.py)
```python
PPO(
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
- Validates each agent on next 63 days, selects best by Sharpe
- Trades with selected agent for following quarter
- Scaled timesteps: `base(200k) + (quarter_num × 10k)` capped at 400k
- Anomaly bootstrapping: COVID crash + 2022 bear upweighted in training
- Hard drawdown circuit breaker: holds cash if portfolio drops >15% from peak
- Real-time progress callback: prints every 50k steps with ETA
- **DDPG fix for Run 3:** `optimize_memory_usage=False,
  handle_timeout_termination=False` — fixes ReplayBuffer conflict

### GPU Notes (RTX 4050 Laptop, 6GB VRAM)
- CUDA confirmed working
- PyTorch installed with CUDA 12.1
- Keep laptop plugged in during training — battery saver throttles
  CPU dramatically (Q11 went from 10min to 72min when unplugged)
- Each quarter ~20-25 minutes for PPO+A2C (DDPG adds ~20min when working)
- Full 11-quarter run ~4-5 hours plugged in, 8+ hours on battery

---

## Results

### Run 1 — All fixes, DDPG broken (VRAM overflow)
- Total Return: +18.02% | Sharpe: 0.41 | Max DD: -15.26%
- DDPG worked in Q6 (+6.76%) but failed most quarters

### Run 2 — Scaled timesteps + anomaly bootstrap, DDPG broken (API conflict) ✅ Current Best
- **Total Return: +24.05%**
- **Final Value: $124,050**
- **Sharpe Ratio: 0.77**
- **Max Drawdown: -8.07%**
- Buy & Hold same period: ~+38%, Max DD ~-18%

**Quarter-by-quarter breakdown:**
| Q | Period | Selected | Val Sharpe | Return | Portfolio |
|---|--------|----------|------------|--------|-----------|
| 1 | May-Aug 2022 | PPO | -1.19 | -0.03% | $99,972 |
| 2 | Aug-Oct 2022 | A2C | +0.69 | -1.88% | $98,094 |
| 3 | Nov 22-Mar 23 | A2C | +2.02 | +3.11% | $101,141 |
| 4 | Mar-Jun 2023 | PPO | -1.07 | -1.26% | $99,868 |
| 5 | Jun-Aug 2023 | PPO | +1.16 | +0.56% | $100,423 |
| 6 | Sep-Nov 2023 | PPO | -0.35 | +4.60% | $105,041 |
| 7 | Dec 23-Mar 24 | PPO | +3.01 | +3.20% | $108,400 |
| 8 | Mar-Jun 2024 | PPO | +3.65 | -1.06% | $107,251 |
| 9 | Jun-Sep 2024 | A2C | -1.29 | +8.63% | $116,506 |
| 10 | Sep-Dec 2024 | A2C | +2.33 | +7.31% | $125,025 |
| 11 | Dec 2024 | PPO | +1.93 | -0.78% | $124,050 |

**Key observations:**
- PPO dominated Q5-Q8 (trending/uncertain conditions)
- A2C dominated Q9-Q10 (strong bull run, +8.63% and +7.31%)
- Max drawdown cut nearly in half vs Run 1 (-15.26% → -8.07%)
- Sharpe nearly doubled (0.41 → 0.77)
- Q11 A2C training took 72min vs normal 10min — laptop throttled
  when unplugged, results still valid
- DDPG failed all 11 quarters due to API conflict — fix ready for Run 3

**Chart observations (rolling_full_results.png Run 1):**
- Blue ensemble line stays near $100k through 2022 bear market
  while buy-and-hold drops to $88k
- Lines converge in early 2023 then ensemble breaks away mid-2023
- Q9 and Q10 bars are the biggest positive quarters (+8.63%, +7.31%)
- Buy-and-hold still outperforms on raw return but with much worse
  drawdowns throughout 2022

  **Chart observations (rolling_full_results.png Run 2):**
- Ensemble line visibly smoother than Run 1 — tight to $100k through
  entire 2022 bear market while buy-and-hold crashes to $88k
- Drawdown panel is the standout — ensemble barely goes below -4%
  the entire 2022-2024 period, buy-and-hold hits -17% in late 2022
- Circuit breaker never triggered — ensemble stayed well above -15%
  threshold throughout, significant improvement vs Run 1's -15.26% DD
- Algorithm rotation visible in bar chart: PPO (green) dominates
  Q5-Q8 in uncertain/trending conditions, A2C (orange) takes over
  for Q9-Q10 capturing the summer-fall 2024 bull run
- Q9 (+8.63%) and Q10 (+7.31%) are the biggest bars — both A2C,
  both capturing strong directional moves
- Negative quarters (Q2, Q4, Q8) all small and quickly recovered —
  no sustained drawdown periods unlike Run 1
- Buy-and-hold still wins on raw return (~$138k vs $124k) but the
  risk profile comparison strongly favors the ensemble

---

## Run 3 Plan (next run)
Priority fixes:
1. **DDPG fix** — `optimize_memory_usage=False, handle_timeout_termination=False`
   Expected impact: DDPG back in competition, should win several quarters
   and push total return toward +30%
2. **ATR-based slippage** — wire ATR into transaction cost model
3. **Keep laptop plugged in** the entire run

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
- [x] Full rolling results visualization with algorithm coloring
- [x] Buy-and-hold benchmark comparison

## What's Next (in priority order)

### Immediate
1. **Run 3** with DDPG fix — expect +30%+ total return
2. **ATR-based slippage** in trading_env.py
3. **Weekly timeframe features** in features.py

### Medium Term
4. **LLM sentiment layer** (Phase 4)
   - Financial news API → FinBERT or fine-tuned LLaMA
   - Anonymize tickers + dates, feed as state features
   - Reference: https://github.com/TauricResearch/TradingAgents
   - Biggest remaining alpha source per the papers

### Long Term
5. **Live paper trading** on Alpaca
6. **Real money** — only after sustained paper trading outperformance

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
| PPO + A2C + DDPG ensemble | ⚠️ DDPG broken, fix ready |
| Anomaly bootstrapping | ✅ |
| Turbulence detection | ✅ |
| Hard drawdown circuit breaker | ✅ |
| ATR-based slippage modeling | ❌ Not wired in yet |
| Weekly multi-timeframe features | ❌ Not started |
| Walk-forward validation | ❌ Not started |
| LLM sentiment layer | ❌ Phase 4 |

---

## Known Issues / Watch Outs
- **DDPG broken** — `optimize_memory_usage=True` conflicts with
  `handle_timeout_termination=True` in this SB3 version.
  Fix: set both to False in make_agent()
- **Validation-trading gap** — still present, walk-forward
  validation will reduce it
- **Bull market participation gap** — +24% vs +38% buy-and-hold.
  DDPG fix and LLM layer should close this further
- **Battery throttling** — keep plugged in during training runs
- **WBA removed** — delisted from Dow, 29 stocks total
- **websockets conflict** — alpaca-trade-api warning, harmless

---

## How to Resume in a New Chat
1. Share this HANDOFF.md
2. State what to work on:
   - "Run 3 with DDPG fix" 
   - "Implement ATR slippage"
   - "Add weekly timeframe features"
   - "Start LLM sentiment layer"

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
python training/train.py
python training/rolling_train.py

# Evaluation
python evaluation/evaluate.py
python evaluation/baseline.py
python evaluation/rolling_evaluate.py

# Git
git add .
git commit -m "message"
git push origin main
```