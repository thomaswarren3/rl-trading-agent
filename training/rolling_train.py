# training/rolling_train.py

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO, A2C, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback

from config.config import (
    PROCESSED_DATA_PATH,
    INITIAL_CAPITAL,
    TRAIN_WINDOW_DAYS,
    VALIDATION_WINDOW_DAYS,
)
from envs.trading_env import StockTradingEnv

# ── DDPG Selection Filters ─────────────────────────────────────────────────────
# DDPG is high-variance — needs two filters to be safe:
#
# Filter 1 — Minimum Sharpe (prevents noise-level selection)
# Run 4 Q4: DDPG selected at +0.16 Sharpe → traded -6.49% (worst ever)
#
# Filter 2 — Maximum return ratio (prevents extreme overfitting)
# Run 4 Q6: DDPG val +13.01% → traded +0.72% (18x gap)
# Run 5 Q6: DDPG val +13.21% → traded +1.05% (12x gap)
# Run 5 Q11: DDPG val +18.80% → traded -0.52%
# When DDPG val return >> PPO/A2C val return, it's memorizing not learning
DDPG_MIN_SHARPE       = 0.5   # minimum Sharpe to be eligible for selection
DDPG_MAX_RETURN_RATIO = 3.0   # max ratio of DDPG return vs best PPO/A2C return


# ── Metrics ────────────────────────────────────────────────────────────────────
def calculate_sharpe(value_history, risk_free_rate=0.02):
    values  = np.array(value_history)
    returns = np.diff(values) / values[:-1]
    if len(returns) < 2 or np.std(returns) == 0:
        return 0.0
    daily_rf = risk_free_rate / 252
    excess   = returns - daily_rf
    return float(np.mean(excess) / (np.std(excess) + 1e-10) * np.sqrt(252))


def calculate_max_drawdown(value_history):
    values   = np.array(value_history)
    peak     = np.maximum.accumulate(values)
    drawdown = (values - peak) / peak
    return float(np.min(drawdown))


# ── Anomaly Bootstrapping ──────────────────────────────────────────────────────
def get_anomaly_dates(full_df):
    """
    Returns a dataframe of anomalous market periods to bootstrap into training.
    Adding a second copy of these periods upweights them so agents don't forget
    how to handle crashes and bear markets — fixes catastrophic forgetting.
    """
    anomalies = [
        ("2020-02-01", "2020-05-01"),  # COVID crash and recovery
        ("2022-01-01", "2022-10-01"),  # rate hike bear market
    ]
    frames = []
    for start, end in anomalies:
        mask = (full_df["date"] >= pd.Timestamp(start)) & \
               (full_df["date"] <= pd.Timestamp(end))
        frames.append(full_df[mask])
    return pd.concat(frames, ignore_index=True) if frames else None


# ── Environment Factory ────────────────────────────────────────────────────────
def make_env(df, mode="train"):
    def _init():
        return StockTradingEnv(df, mode=mode)
    return DummyVecEnv([_init])


# ── Progress Callback ──────────────────────────────────────────────────────────
class ProgressCallback(BaseCallback):
    """Prints live updates every N steps during training."""
    def __init__(self, algo_name, total_steps, print_freq=50_000):
        super().__init__()
        self.algo_name   = algo_name
        self.total_steps = total_steps
        self.print_freq  = print_freq
        self.start_time  = None

    def _on_training_start(self):
        self.start_time = datetime.now()

    def _on_step(self):
        if self.n_calls % self.print_freq == 0 and self.n_calls > 0:
            elapsed  = (datetime.now() - self.start_time).seconds
            pct      = self.n_calls / self.total_steps * 100
            eta_secs = (elapsed / max(self.n_calls, 1)) * \
                       (self.total_steps - self.n_calls)
            eta_mins = int(eta_secs // 60)
            print(
                f"      {self.algo_name} | "
                f"{self.n_calls:>7,}/{self.total_steps:,} "
                f"({pct:.0f}%) | "
                f"Elapsed: {elapsed//60}m {elapsed%60}s | "
                f"ETA: {eta_mins}m"
            )
        return True


# ── Agent Factory ──────────────────────────────────────────────────────────────
def make_agent(algo_name, env, n_stocks):
    """Creates a fresh agent of the given algorithm type."""

    if algo_name == "PPO":
        return PPO(
            policy        = "MlpPolicy",
            env           = env,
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
            verbose       = 0,
            policy_kwargs = dict(net_arch=[256, 256, 128])
        )

    elif algo_name == "A2C":
        return A2C(
            policy        = "MlpPolicy",
            env           = env,
            learning_rate = 1e-4,
            n_steps       = 16,
            gamma         = 0.99,
            gae_lambda    = 0.95,
            ent_coef      = 0.05,
            vf_coef       = 0.5,
            max_grad_norm = 0.5,
            device        = "cuda",
            verbose       = 0,
            policy_kwargs = dict(net_arch=[256, 256, 128])
        )

    elif algo_name == "DDPG":
        # Derive action dimensions from env to avoid shape mismatches
        n_actions    = env.action_space.shape[-1]
        action_noise = NormalActionNoise(
            mean  = np.zeros(n_actions),
            sigma = 0.1 * np.ones(n_actions)
        )
        return DDPG(
            policy        = "MlpPolicy",
            env           = env,
            learning_rate = 1e-4,
            batch_size    = 128,
            gamma         = 0.99,
            buffer_size   = 100_000,
            action_noise  = action_noise,
            device        = "cuda",
            verbose       = 0,
            policy_kwargs = dict(net_arch=[256, 256, 128])
        )

    raise ValueError(f"Unknown algorithm: {algo_name}")


# ── Train One Agent ────────────────────────────────────────────────────────────
def train_agent(algo_name, train_df, timesteps=200_000):
    """Trains a single agent on the given dataframe."""
    env      = make_env(train_df, mode="train")
    n_stocks = train_df["ticker"].nunique()
    model    = make_agent(algo_name, env, n_stocks)
    callback = ProgressCallback(algo_name, timesteps, print_freq=50_000)
    model.learn(
        total_timesteps = timesteps,
        callback        = callback,
        progress_bar    = False
    )
    return model


# ── Validate One Agent ─────────────────────────────────────────────────────────
def validate_agent(model, val_df):
    """Runs model on validation data, returns metrics."""
    env     = StockTradingEnv(val_df, mode="val")
    obs, _  = env.reset()
    done    = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

    sharpe   = calculate_sharpe(env.value_history)
    drawdown = calculate_max_drawdown(env.value_history)
    ret      = (env.value_history[-1] / INITIAL_CAPITAL - 1) * 100

    return {
        "sharpe":   sharpe,
        "drawdown": drawdown,
        "return":   ret,
        "final":    env.value_history[-1],
    }


# ── Execute One Trading Quarter ────────────────────────────────────────────────
def trade_quarter(model, trade_df):
    """Runs the selected model on one quarter of trading data."""
    env     = StockTradingEnv(trade_df, mode="trade")
    obs, _  = env.reset()
    done    = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    return env.value_history, info


# ── Main Rolling Train Loop ────────────────────────────────────────────────────
def rolling_train(
    full_df,
    start_date,
    end_date,
    algos           = ["PPO", "A2C", "DDPG"],
    train_timesteps = 200_000,
):
    """
    Implements the quarterly rolling retrain loop from the papers.

    For each quarter:
      1. Train all agents on growing window of historical data
      2. Bootstrap anomaly periods into training
      3. Validate each agent on the next 63 days
      4. Select best agent by Sharpe ratio with two-stage DDPG filter
      5. Apply hard drawdown circuit breaker (-15%)
      6. Trade with selected agent for the following quarter
      7. Roll forward and repeat

    NOTE: Before running, prevent Windows sleep with:
        powercfg /change standby-timeout-ac 0
        powercfg /change monitor-timeout-ac 0
    Restore after with:
        powercfg /change standby-timeout-ac 30
        powercfg /change monitor-timeout-ac 15
    """

    print("=" * 60)
    print("QUARTERLY ROLLING RETRAIN LOOP")
    print(f"Trading period: {start_date} to {end_date}")
    print(f"Algorithms:     {algos}")
    print(f"Base timesteps: {train_timesteps:,}")
    print(f"DDPG min Sharpe: {DDPG_MIN_SHARPE} | max return ratio: {DDPG_MAX_RETURN_RATIO}x")
    print("=" * 60)

    # Get all unique sorted trading dates
    all_dates = sorted(full_df["date"].unique())
    all_dates = [d for d in all_dates
                 if pd.Timestamp(d) <= pd.Timestamp(end_date)]

    # Find start index
    start_ts  = pd.Timestamp(start_date)
    start_idx = next(
        (i for i, d in enumerate(all_dates)
         if pd.Timestamp(d) >= start_ts), None
    )

    if start_idx is None or \
       start_idx < TRAIN_WINDOW_DAYS + VALIDATION_WINDOW_DAYS:
        raise ValueError(
            f"Not enough history before {start_date}. "
            f"Need at least "
            f"{TRAIN_WINDOW_DAYS + VALIDATION_WINDOW_DAYS} days."
        )

    # Pre-compute anomaly data once outside the loop
    anomaly_df = get_anomaly_dates(full_df)

    # ── Results tracking ───────────────────────────────────────────────
    all_portfolio_values = [INITIAL_CAPITAL]
    all_trade_dates      = []
    quarter_log          = []
    current_value        = INITIAL_CAPITAL
    quarter_num          = 0
    cursor               = start_idx

    while cursor < len(all_dates):
        quarter_num += 1

        # ── Define windows ─────────────────────────────────────────────
        train_end_idx   = cursor
        train_start_idx = 0  # growing window

        val_start_idx = cursor
        val_end_idx   = min(cursor + VALIDATION_WINDOW_DAYS, len(all_dates))

        trade_start_idx = val_end_idx
        trade_end_idx   = min(
            val_end_idx + TRAIN_WINDOW_DAYS, len(all_dates)
        )

        if val_end_idx >= len(all_dates):
            print(f"\nQ{quarter_num}: Not enough data for validation, stopping.")
            break
        if trade_start_idx >= len(all_dates):
            print(f"\nQ{quarter_num}: Not enough data for trading, stopping.")
            break

        train_dates = all_dates[train_start_idx:train_end_idx]
        val_dates   = all_dates[val_start_idx:val_end_idx]
        trade_dates = all_dates[trade_start_idx:trade_end_idx]

        # Scale timesteps with quarter number
        scaled_timesteps = min(
            train_timesteps + (quarter_num * 10_000),
            400_000
        )

        quarter_start = datetime.now()
        print(f"\n{'─'*60}")
        print(f"Quarter {quarter_num} — started {quarter_start.strftime('%H:%M:%S')}")
        print(f"  Train:  {train_dates[0]}  →  {train_dates[-1]}  ({len(train_dates)} days)")
        print(f"  Val:    {val_dates[0]}  →  {val_dates[-1]}  ({len(val_dates)} days)")
        print(f"  Trade:  {trade_dates[0]}  →  {trade_dates[-1]}  ({len(trade_dates)} days)")
        print(f"  Timesteps this quarter: {scaled_timesteps:,}")

        # Slice dataframes
        train_df = full_df[full_df["date"].isin(train_dates)].copy()
        val_df   = full_df[full_df["date"].isin(val_dates)].copy()
        trade_df = full_df[full_df["date"].isin(trade_dates)].copy()

        # ── Bootstrap anomaly periods ──────────────────────────────────
        if anomaly_df is not None:
            anomaly_in_window = anomaly_df[
                anomaly_df["date"].isin(train_dates)
            ]
            if len(anomaly_in_window) > 0:
                train_df = pd.concat(
                    [train_df, anomaly_in_window],
                    ignore_index=True
                ).sort_values(["date", "ticker"]).reset_index(drop=True)
                print(f"  Bootstrapped {len(anomaly_in_window)} anomaly rows")

        # ── Train all agents ───────────────────────────────────────────
        print(f"\n  Training {len(algos)} agents ({scaled_timesteps:,} steps each)...")
        trained_models = {}
        val_results    = {}

        for algo in algos:
            print(f"    Training {algo}...")
            try:
                t_start              = datetime.now()
                model                = train_agent(algo, train_df, scaled_timesteps)
                elapsed_m            = (datetime.now() - t_start).seconds // 60
                trained_models[algo] = model
                print(f"    {algo} done ({elapsed_m}m)")
            except Exception as e:
                print(f"    {algo} FAILED: {e}")
                continue

        # ── Validate all agents ────────────────────────────────────────
        print(f"\n  Validating on {val_dates[0]} → {val_dates[-1]}...")
        for algo, model in trained_models.items():
            try:
                metrics           = validate_agent(model, val_df)
                val_results[algo] = metrics
                print(
                    f"    {algo:6s} | Sharpe: {metrics['sharpe']:+.4f} | "
                    f"Return: {metrics['return']:+.2f}% | "
                    f"Drawdown: {metrics['drawdown']*100:.2f}%"
                )
            except Exception as e:
                print(f"    {algo}: validation failed: {e}")

        if not val_results:
            print("  No agents validated, skipping quarter.")
            cursor = trade_start_idx
            continue

        # ── Select best agent by Sharpe — two-stage DDPG filter ────────
        raw_best = max(val_results, key=lambda a: val_results[a]["sharpe"])

        # Get best non-DDPG return for ratio check
        non_ddpg_returns = [
            m["return"] for a, m in val_results.items() if a != "DDPG"
        ]
        best_non_ddpg_return = max(non_ddpg_returns) if non_ddpg_returns else 0

        def ddpg_is_eligible(metrics):
            """Two-stage DDPG filter."""
            # Stage 1: minimum Sharpe
            if metrics["sharpe"] < DDPG_MIN_SHARPE:
                return False
            # Stage 2: return ratio — only when non-DDPG return is positive
            if best_non_ddpg_return > 0:
                ratio = metrics["return"] / best_non_ddpg_return
                if ratio > DDPG_MAX_RETURN_RATIO:
                    return False
            return True

        filtered_results = {
            a: m for a, m in val_results.items()
            if a != "DDPG" or ddpg_is_eligible(m)
        }

        # Fallback if everything filtered
        if not filtered_results:
            print(f"  ⚠️  All algorithms filtered, using full results")
            filtered_results = val_results

        best_algo   = max(filtered_results, key=lambda a: filtered_results[a]["sharpe"])
        best_sharpe = val_results[best_algo]["sharpe"]
        best_model  = trained_models[best_algo]

        # Log filter actions
        if raw_best == "DDPG" and best_algo != "DDPG":
            ddpg_sharpe = val_results["DDPG"]["sharpe"]
            ddpg_return = val_results["DDPG"]["return"]
            if ddpg_sharpe < DDPG_MIN_SHARPE:
                reason = f"Sharpe {ddpg_sharpe:+.4f} < min {DDPG_MIN_SHARPE}"
            else:
                ratio  = ddpg_return / best_non_ddpg_return \
                         if best_non_ddpg_return > 0 else 0
                reason = f"return ratio {ratio:.1f}x > max {DDPG_MAX_RETURN_RATIO}x"
            print(f"  ⚠️  DDPG filtered ({reason}), using {best_algo} instead")

        print(f"\n  ✅ Selected: {best_algo} (Sharpe: {best_sharpe:+.4f})")

        # ── Hard drawdown circuit breaker ──────────────────────────────
        peak_value = max(all_portfolio_values)
        current_dd = (current_value - peak_value) / peak_value
        if current_dd < -0.15:
            print(
                f"  ⚠️  Drawdown {current_dd*100:.1f}% exceeds -15% threshold. "
                f"Holding cash this quarter."
            )
            cursor = trade_start_idx
            quarter_log.append({
                "quarter":         quarter_num,
                "trade_start":     str(trade_dates[0]),
                "trade_end":       str(trade_dates[-1]),
                "best_algo":       "CASH",
                "val_sharpe":      best_sharpe,
                "quarter_return":  0.0,
                "portfolio_value": current_value,
            })
            continue

        # ── Trade with selected agent ──────────────────────────────────
        print(f"  Trading {trade_dates[0]} → {trade_dates[-1]}...")
        try:
            trade_values, final_info = trade_quarter(best_model, trade_df)

            scale_factor  = current_value / INITIAL_CAPITAL
            scaled_values = [v * scale_factor for v in trade_values[1:]]

            all_portfolio_values.extend(scaled_values)
            all_trade_dates.extend(trade_dates[:len(scaled_values)])

            quarter_return = (scaled_values[-1] / current_value - 1) * 100
            current_value  = scaled_values[-1]

            elapsed_q = (datetime.now() - quarter_start).seconds // 60
            print(
                f"  Quarter return: {quarter_return:+.2f}% | "
                f"Portfolio: ${current_value:,.2f} | "
                f"Time: {elapsed_q}m"
            )

            quarter_log.append({
                "quarter":         quarter_num,
                "trade_start":     str(trade_dates[0]),
                "trade_end":       str(trade_dates[-1]),
                "best_algo":       best_algo,
                "val_sharpe":      best_sharpe,
                "quarter_return":  quarter_return,
                "portfolio_value": current_value,
            })

        except Exception as e:
            print(f"  Trading failed: {e}")

        cursor = trade_start_idx

    # ── Final Results ──────────────────────────────────────────────────
    total_return = (current_value / INITIAL_CAPITAL - 1) * 100
    sharpe       = calculate_sharpe(all_portfolio_values)
    drawdown     = calculate_max_drawdown(all_portfolio_values)

    print(f"\n{'='*60}")
    print("ROLLING RETRAIN COMPLETE")
    print(f"{'='*60}")
    print(f"  Total Return:   {total_return:+.2f}%")
    print(f"  Final Value:    ${current_value:,.2f}")
    print(f"  Sharpe Ratio:   {sharpe:.4f}")
    print(f"  Max Drawdown:   {drawdown*100:.2f}%")
    print(f"  Quarters run:   {quarter_num}")
    print(f"{'='*60}")

    print("\nQuarter-by-quarter breakdown:")
    print(f"{'Q':<4} {'Algo':<8} {'Val Sharpe':<14} {'Return':<12} {'Portfolio'}")
    print("─" * 60)
    for q in quarter_log:
        print(
            f"  {q['quarter']:<3} {q['best_algo']:<8} "
            f"{q['val_sharpe']:+.4f}        "
            f"{q['quarter_return']:+.2f}%       "
            f"${q['portfolio_value']:,.0f}"
        )

    return all_portfolio_values, all_trade_dates, quarter_log


# ── Entry Point ────────────────────────────────────────────────────────────────
def main():
    print("Loading data...")

    dfs = []
    for split in ["train", "val", "test"]:
        path = os.path.join(PROCESSED_DATA_PATH, f"{split}_features.csv")
        df   = pd.read_csv(path, parse_dates=["date"])
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)
    full_df = full_df.sort_values(["date", "ticker"]).reset_index(drop=True)

    print(f"Full dataset: {len(full_df)} rows")
    print(f"Date range:   {full_df['date'].min()} to {full_df['date'].max()}")
    print(f"Tickers:      {full_df['ticker'].nunique()}")

    portfolio_values, trade_dates, quarter_log = rolling_train(
        full_df         = full_df,
        start_date      = "2022-01-01",
        end_date        = "2024-12-31",
        algos           = ["PPO", "A2C", "DDPG"],
        train_timesteps = 200_000,
    )

    os.makedirs("evaluation/rolling", exist_ok=True)

    results_df = pd.DataFrame({
        "date":            trade_dates[:len(portfolio_values)-1],
        "portfolio_value": portfolio_values[1:]
    })
    results_df.to_csv("evaluation/rolling/portfolio_history.csv", index=False)

    log_df = pd.DataFrame(quarter_log)
    log_df.to_csv("evaluation/rolling/quarter_log.csv", index=False)

    print("\nResults saved to evaluation/rolling/")


if __name__ == "__main__":
    main()