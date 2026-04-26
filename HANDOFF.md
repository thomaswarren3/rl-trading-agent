# RL Trading Agent — Project Handoff Document
*Last updated: April 25 2026*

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
- Alpaca paper trading API — live execution
- PyTorch with CUDA (RTX 4050 Laptop GPU)
- VS Code, GitHub repo: rl-trading-agent (private)

---

## Project Structure
rl-trading-agent/
├── config/config.py        # all parameters in one place
├── data/
│   ├── download.py         # pulls OHLCV from yfinance
│   ├── features.py         # rolling window feature engineering
│   └── check.py            # data sanity check
├── envs/
│   ├── trading_env.py      # custom Gymnasium environment
│   └── test_env.py         # environment smoke test
├── training/
│   └── train.py            # PPO training script
├── evaluation/
│   ├── evaluate.py         # equity curves, Sharpe, drawdown plots
│   └── baseline.py         # buy-and-hold benchmark comparison
├── models/                 # saved model .zip files (gitignored)
└── HANDOFF.md              # this file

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
ROLLING_WINDOW_DAYS = 20    # technical indicators
TRAIN_WINDOW_DAYS   = 63    # quarterly
H_MAX               = 50    # max shares per trade
INITIAL_CAPITAL     = 100_000
TRANSACTION_COST    = 0.0005
INDICATORS          = ["macd", "rsi_30", "cci_30", "dx_30"]
```

---

## Features (32 total, all rolling-window based)
date, ticker, open, high, low, close, volume,
returns, log_return, high_low_range, close_open,
sma_20, ema_20, close_to_sma20, close_to_ema20,
bb_upper, bb_lower, bb_width, bb_position,
macd, macd_signal, macd_hist, macd_norm,
rsi, rsi_normalized,
volume_change, volume_sma20, volume_ratio,
volatility_20, atr, atr_normalized, close_normalized

---

## Environment Design (envs/trading_env.py)
- **Observation space:** 494-dimensional vector
  [balance] + [29 holdings] + [29 stocks × 16 features]
- **Action space:** Box(-50, 50, shape=(29,)) — shares to buy/sell
- **Reward:** Log return with 0.05% transaction cost penalty
- **Turbulence detection:** If avg stock moves >5% in a day, 
  clip actions to [-1, 1] to reduce position sizing
- **Sells execute before buys** to free up cash first
- **Safety checks:** nan_to_num on observations, 
  balance/price checks before buying

---

## Training Configuration (training/train.py)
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
    ent_coef      = 0.05,   # higher entropy = more exploration
    vf_coef       = 0.5,
    max_grad_norm = 0.5,
    device        = "cuda", # RTX 4050
    net_arch      = [256, 256, 128]
)
TOTAL_TIMESTEPS = 500_000
```

---

## Results So Far

### Run 1 — 100k timesteps, H_MAX=10, tc=0.001, ent_coef=0.01
- Val 2022:  +0.56% return, Sharpe -1.28 — agent held cash, barely traded
- Test 2023-2024: +3.17% vs benchmark +27.82% — missed entire bull market
- Diagnosis: Too conservative, reward penalty discouraged trading

### Run 2 — 500k timesteps, H_MAX=50, tc=0.0005, ent_coef=0.05 ✅ Current best
- Val 2022:  +9.73% return, Sharpe +0.48 — beats benchmark by ~14%
- Test 2023-2024: ~+8% return vs benchmark +27.82%
- Max Drawdown: -18.41% val, -15% test
- Agent now actively trades, tracks bull market early but gets 
  whipsawed in 2024 choppy conditions

---

## What's Built and Working
- [x] Data pipeline (download + feature engineering, no look-ahead bias)
- [x] Custom Gymnasium trading environment
- [x] PPO training with CUDA acceleration
- [x] Evaluation with equity curves, drawdown, rolling Sharpe plots
- [x] Buy-and-hold benchmark comparison

## What's Next (in order)
1. **Quarterly rolling retrain loop** — biggest remaining gap vs papers
   - Growing window retraining every 63 days
   - Sharpe-based agent selection
   - Directly fixes regime change/catastrophic forgetting problem
2. **Ensemble: add A2C and DDPG** alongside PPO
3. **ATR-based slippage modeling** in the environment
4. **Bootstrapped anomaly data** — explicitly include 2020 crash, 
   2022 bear, 2023 bull in training batches
5. **LLM sentiment layer** (Phase 4) — anonymized news signals

---

## Known Issues / Watch Outs
- Agent gets whipsawed in choppy 2024 conditions — too reactive 
  to short-term volatility signals
- Max drawdown of 18% is high — needs risk controls
- No rolling retrain yet — trained once on static window
- alpaca-trade-api has websockets version conflict (harmless warning)
- WBA removed from tickers (delisted from Dow)

---

## How to Resume in a New Chat
1. Share this HANDOFF.md with the new Claude instance
2. Say: "I'm building an RL trading agent, here's the handoff doc. 
   We're implementing the quarterly rolling retrain loop next."
3. New Claude will have full context to continue seamlessly

---

## Commands Reference
```bash
# Activate environment
venv\Scripts\activate

# Run data pipeline
python data/download.py
python data/features.py

# Train
python training/train.py

# Evaluate
python evaluation/evaluate.py
python evaluation/baseline.py

# Commit
git add .
git commit -m "message"
git push origin main
```
