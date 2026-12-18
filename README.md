# RL Trading Agent

A deep reinforcement learning system that trades the Dow 30, plus a second,
cross-sectional ML pipeline built to check whether a simpler approach does
better. Built with Claude Code, with most of the work going into finding
out whether the results are real.

**Short version:** an early version backtested at +94%. An audit found that
most of that came from simulator bugs. With honest fills the RL agent trails
buy-and-hold, and so does the LightGBM pipeline. This README explains how
that was found and what each system does.

---

## 1. RL agent (`envs/`, `training/`)

- **Environment.** A custom Gymnasium environment over 29 Dow stocks. Each
  day the agent sees its cash and holdings plus 16 technical features per
  stock (494 inputs) and chooses buy/sell share counts for every stock.
  The reward is the daily log return after costs.
- **Costs.** A base fee plus slippage that scales with each stock's
  average true range, so volatile stocks cost more to trade.
- **Rolling quarterly retrain.** Each quarter it trains PPO, A2C and DDPG
  (Stable-Baselines3) on all data so far, scores them on the most recent
  quarter, and trades the next quarter with the best one. Nothing from the
  traded quarter is used to choose the model, so the same procedure could
  run live.
- **DDPG filters.** DDPG is high-variance, so it is only picked if it
  clears three checks: a minimum Sharpe, a cap on its return relative to
  PPO/A2C, and a stricter Sharpe when it is the only positive model.
- **Circuit breaker.** If the portfolio falls more than 15% from its peak,
  it holds cash for a quarter.

### What the audit found

Version 8 reported +94% (Sharpe 1.46) over May 2022 – Dec 2025. A review
for logic errors found:

| Problem | Effect |
|---|---|
| Orders filled at the same close the features were computed from | Look-ahead: the agent traded on prices it couldn't have traded at |
| Features computed separately per data split | Each split lost its first ~20 days to indicator warm-up, silently skipping all of Jan 2022 and Jan 2023 |
| Buys paid only the base fee | Volatility slippage applied to sells only |
| Circuit-breaker peak never reset | After one trip it could never trade again |
| "Anomaly bootstrapping" of crash periods | Did nothing: duplicate rows overwrote identical cells |

Run 9 fixes all of these: orders fill at the next day's open, features are
computed on the full history and then split, and both sides pay slippage.

### Results with the fixes (run 9, seed 0)

Through 12 of 15 quarters (Apr 2022 – Apr 2025):

| | Return |
|---|---|
| Run 9 | **−19.9%** |
| Equal-weight buy-and-hold, same 29 stocks | **+11.7%** |

Every algorithm's return is logged each quarter, which allows the
selection rule itself to be tested (`evaluation/selection_test.py`):

| Rule | Total |
|---|---|
| Best algorithm in hindsight (upper bound) | +8.5% |
| Always PPO | −17.4% |
| Actual selection | −19.9% |
| Even three-way split | −28.2% |
| Always DDPG | −46.3% |

Picking by last quarter's validation score chose the quarter's best model
42% of the time, against 33% by chance. Even perfect hindsight selection
trails buy-and-hold, so the models themselves don't have an edge once fills
and costs are realistic. The remaining quarters and additional seeds are
still to run.

## 2. Cross-sectional ranking (`xsection/`)

The more standard approach in quantitative finance: rather than one agent
managing a fixed basket, a model scores every stock each week and the
portfolio holds the top 10%.

- **Universe.** S&P 500 with point-in-time membership, so the backtest
  only trades a company while it was actually in the index. 651 tickers
  from 2009, after removing corrupt price histories.
- **Model.** LightGBM regression on 16 cross-sectionally ranked features
  (momentum, reversal, volatility, volume and others), predicting 4-week
  forward returns. Walk-forward training with a purge gap so labels never
  overlap the test period, averaged over 5 seeds.
- **Portfolio.** Rebalanced every 4 weeks, with a buffer that keeps a
  holding while it stays in the top 20%. Fills at the next open, 10 bps
  cost.
- **Honest evaluation.** Every experiment is logged so the result can be
  corrected for the number of trials (Deflated Sharpe Ratio), and data
  from Nov 2025 onward is a locked holdout that hasn't been touched.

Development period 2013–Oct 2025, after costs:

| Strategy | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| LightGBM ranker | 12.4% | 0.66 | −41% |
| Equal-weight S&P 500 members | 12.9% | 0.79 | −38% |
| Momentum 12-1 | 12.6% | 0.68 | −35% |
| Low volatility | 10.1% | 0.82 | −30% |
| SPY | 14.7% | 0.91 | −33% |

The ranker has a small positive signal (information coefficient +0.008,
t = 1.8) but doesn't beat simply holding the index. Further tuning would
mostly fit noise, so the holdout remains unused.

## Lessons

- A great backtest is a claim to check, not a result. The +94% was mostly
  look-ahead in the simulator.
- Always compare against the simplest baseline on the same dates. Both
  pipelines lose to buy-and-hold.
- Log every candidate, not just the winner, so the selection process can
  be tested too.

---

## Layout

```
config/config.py            dates, tickers, capital, costs
data/download.py            Dow 30 daily prices (yfinance)
data/features.py            technical indicators, computed once then split
envs/trading_env.py         Gymnasium trading environment
training/rolling_train.py   quarterly retrain loop (main RL script)
evaluation/selection_test.py  tests the model-selection rule
xsection/                   cross-sectional LightGBM pipeline
HANDOFF.md                  notes from runs 1-8 (pre-audit)
```

## Running

Python 3.10, CUDA optional (only DDPG uses the GPU).

```bash
pip install -r requirements.txt

# RL agent
python data/download.py
python data/features.py
python training/rolling_train.py --seed 0 --tag run9
python training/rolling_train.py --seed 0 --tag run9 --resume   # continue a stopped run
python evaluation/selection_test.py evaluation/rolling/run9_seed0

# Cross-sectional pipeline
python xsection/universe.py
python xsection/download.py
python xsection/features.py
python xsection/evaluate.py
```

One seed of the RL loop takes about 3 hours on an RTX 4050 laptop:
PPO and A2C train on one CPU thread each and DDPG on CUDA, all three in
parallel. The script keeps Windows awake while it runs.
