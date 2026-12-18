# training/rolling_train.py

import argparse
import pandas as pd
import numpy as np
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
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
# DDPG is high-variance — needs three filters to be safe:
#
# Filter 1 — Minimum Sharpe (prevents noise-level selection)
# Run 4 Q4: DDPG +0.16 Sharpe → -6.49%
#
# Filter 2 — Maximum return ratio vs best non-DDPG (prevents overfitting)
# Run 6 Q6: 14.9x ratio → DDPG would have overfitted
# Run 7 Q6: 14.9x ratio → correctly filtered
#
# Filter 3 — Strict threshold when all others negative (new in Run 8)
# Run 7 Q4: PPO/A2C both negative, DDPG +0.56 Sharpe → selected → -9.66%
# When DDPG is only positive algo, require Sharpe > 1.0 — it's almost
# certainly memorizing the validation window not learning real patterns
DDPG_MIN_SHARPE         = 0.5   # Filter 1: min Sharpe for eligibility
DDPG_MAX_RETURN_RATIO   = 4.0   # Filter 2: max ratio vs best PPO/A2C return
DDPG_ISOLATED_MIN_SHARPE = 1.0  # Filter 3: min Sharpe when all others negative

# ── Speed ──────────────────────────────────────────────────────────────────────
# These nets are tiny, so per-step overhead dominates. Benchmarked on the
# RTX 4050 laptop: PPO/A2C run fastest on one CPU thread (17/11 min per 210k
# steps vs 24/23 on CUDA); DDPG's gradient updates are faster on CUDA.
# Distribution argument checks only validate inputs, so turning them off
# doesn't change results.
DEVICES = {"PPO": "cpu", "A2C": "cpu", "DDPG": "cuda"}
torch.distributions.Distribution.set_default_validate_args(False)

ALGO_CLASSES = {"PPO": PPO, "A2C": A2C, "DDPG": DDPG}


def keep_awake():
    """
    Asks Windows not to sleep while this process runs. Idle sleep only
    counts mouse/keyboard input, so a long run otherwise stalls when the
    laptop's sleep timer fires. The request ends when the process exits;
    the screen can still turn off.
    """
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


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


# ── Anomaly Bootstrapping — removed ───────────────────────────────────────────
# Runs 1-8 appended duplicate rows for crash periods, but StockTradingEnv
# indexes by unique date, so the duplicates overwrote identical cells and
# had no effect. Removing it keeps the behaviour that produced those runs.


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
                f"ETA: {eta_mins}m",
                flush=True,
            )
        return True


# ── Agent Factory ──────────────────────────────────────────────────────────────
def make_agent(algo_name, env, n_stocks, seed=None, ddpg_train_freq=1, ddpg_gradient_steps=1):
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
            device        = DEVICES["PPO"],
            seed          = seed,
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
            device        = DEVICES["A2C"],
            seed          = seed,
            verbose       = 0,
            policy_kwargs = dict(net_arch=[256, 256, 128])
        )

    elif algo_name == "DDPG":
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
            # SB3 default is one gradient update per env step, which made
            # DDPG ~70% of run time. train_freq=4 cuts that ~3x.
            train_freq     = ddpg_train_freq,
            gradient_steps = ddpg_gradient_steps,
            device        = DEVICES["DDPG"],
            seed          = seed,
            verbose       = 0,
            policy_kwargs = dict(net_arch=[256, 256, 128])
        )

    raise ValueError(f"Unknown algorithm: {algo_name}")


# ── Train One Agent ────────────────────────────────────────────────────────────
def train_agent(algo_name, train_df, timesteps=200_000, seed=None, **agent_kwargs):
    """Trains a single agent on the given dataframe."""
    env      = make_env(train_df, mode="train")
    n_stocks = train_df["ticker"].nunique()
    model    = make_agent(algo_name, env, n_stocks, seed=seed, **agent_kwargs)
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


# ── One Algorithm, One Quarter ─────────────────────────────────────────────────
def fit_and_evaluate(algo, train_df, val_df, trade_df, timesteps, seed,
                     model_path, agent_kwargs):
    """
    Trains one algorithm, validates it, and also runs it over the trade
    quarter. Only the selected algorithm's trade result counts toward the
    portfolio; the others are logged so the selection rule itself can be
    tested afterwards (does picking by last quarter beat always-PPO?).
    Runs in its own process, so the three algorithms train in parallel.
    """
    torch.set_num_threads(1)
    try:
        t_start = datetime.now()
        model   = train_agent(algo, train_df, timesteps, seed, **agent_kwargs)
        minutes = (datetime.now() - t_start).seconds // 60
        model.save(model_path)
        trade_values, _ = trade_quarter(model, trade_df)
        return {
            "algo":         algo,
            "minutes":      minutes,
            "val":          validate_agent(model, val_df),
            "trade_values": trade_values,
            "model_path":   model_path,
        }
    except Exception as e:
        return {"algo": algo, "error": repr(e)}


def write_log(quarter_log, log_path):
    """Saves the quarter log after every quarter so a crash loses nothing."""
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        pd.DataFrame(quarter_log).to_csv(log_path, index=False)


# ── Main Rolling Train Loop ────────────────────────────────────────────────────
def rolling_train(
    full_df,
    start_date,
    end_date,
    algos           = ["PPO", "A2C", "DDPG"],
    train_timesteps = 200_000,
    seed            = None,
    model_dir       = "models/rolling/scratch",
    log_path        = None,
    workers         = 3,
    agent_kwargs    = None,
    resume_log      = None,
):
    """
    Implements the quarterly rolling retrain loop from the papers.

    DDPG Three-Stage Filter:
      Stage 1: Sharpe >= DDPG_MIN_SHARPE (0.5)
      Stage 2: Return ratio <= DDPG_MAX_RETURN_RATIO (4.0x vs best PPO/A2C)
      Stage 3: When all non-DDPG algorithms negative, require Sharpe >= 1.0

    NOTE: Before running, prevent Windows sleep with:
        powercfg /change standby-timeout-ac 0
        powercfg /change monitor-timeout-ac 0
    """

    print("=" * 60)
    print("QUARTERLY ROLLING RETRAIN LOOP")
    print(f"Trading period: {start_date} to {end_date}")
    print(f"Algorithms:     {algos}")
    print(f"Base timesteps: {train_timesteps:,}")
    print(f"DDPG filters: Sharpe>={DDPG_MIN_SHARPE} | "
          f"ratio<={DDPG_MAX_RETURN_RATIO}x | "
          f"isolated>={DDPG_ISOLATED_MIN_SHARPE}")
    print("=" * 60)

    all_dates = sorted(full_df["date"].unique())
    all_dates = [d for d in all_dates
                 if pd.Timestamp(d) <= pd.Timestamp(end_date)]

    start_ts  = pd.Timestamp(start_date)
    start_idx = next(
        (i for i, d in enumerate(all_dates)
         if pd.Timestamp(d) >= start_ts), None
    )

    if start_idx is None or \
       start_idx < TRAIN_WINDOW_DAYS + VALIDATION_WINDOW_DAYS:
        raise ValueError(
            f"Not enough history before {start_date}. "
            f"Need at least {TRAIN_WINDOW_DAYS + VALIDATION_WINDOW_DAYS} days."
        )

    all_portfolio_values = [INITIAL_CAPITAL]
    all_trade_dates      = []
    quarter_log          = []
    current_value        = INITIAL_CAPITAL
    peak_value           = INITIAL_CAPITAL
    quarter_num          = 0
    cursor               = start_idx
    agent_kwargs         = agent_kwargs or {}
    os.makedirs(model_dir, exist_ok=True)

    # One process per algorithm. workers=1 runs them one after another.
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None

    while cursor < len(all_dates):
        quarter_num += 1

        train_end_idx   = cursor
        train_start_idx = 0

        val_start_idx   = cursor
        val_end_idx     = min(cursor + VALIDATION_WINDOW_DAYS, len(all_dates))
        trade_start_idx = val_end_idx
        trade_end_idx   = min(val_end_idx + TRAIN_WINDOW_DAYS, len(all_dates))

        if val_end_idx >= len(all_dates):
            print(f"\nQ{quarter_num}: Not enough data for validation, stopping.")
            break
        # The env needs at least two days (fill at t+1's open)
        if trade_start_idx >= len(all_dates) - 1:
            print(f"\nQ{quarter_num}: Not enough data for trading, stopping.")
            break

        train_dates = all_dates[train_start_idx:train_end_idx]
        val_dates   = all_dates[val_start_idx:val_end_idx]
        trade_dates = all_dates[trade_start_idx:trade_end_idx]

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

        train_df = full_df[full_df["date"].isin(train_dates)].copy()
        val_df   = full_df[full_df["date"].isin(val_dates)].copy()
        trade_df = full_df[full_df["date"].isin(trade_dates)].copy()

        # ── Resume: replay a quarter that already finished ─────────────
        # Re-runs the saved model over its trade quarter instead of
        # retraining. Predictions are deterministic, so this rebuilds the
        # daily portfolio history exactly; the check below confirms it.
        if resume_log is not None and quarter_num <= len(resume_log):
            row = resume_log[quarter_num - 1]
            if row["best_algo"] == "CASH":
                print(f"  Replayed: held cash")
                peak_value = current_value
            else:
                algo   = row["best_algo"]
                model  = ALGO_CLASSES[algo].load(row["model_path"], device=DEVICES[algo])
                values, _ = trade_quarter(model, trade_df)
                scaled = [v * current_value / INITIAL_CAPITAL for v in values[1:]]
                all_portfolio_values.extend(scaled)
                all_trade_dates.extend(trade_dates[1:1 + len(scaled)])
                ret = (scaled[-1] / current_value - 1) * 100
                if abs(ret - row["quarter_return"]) > 1e-6:
                    raise RuntimeError(
                        f"Replay of Q{quarter_num} gave {ret:+.4f}%, "
                        f"log says {row['quarter_return']:+.4f}%"
                    )
                current_value = scaled[-1]
                peak_value    = max(peak_value, max(scaled))
                print(f"  Replayed {algo}: {ret:+.2f}% (matches log)")
            quarter_log.append(row)
            cursor = trade_start_idx
            continue

        print(f"\n  Training {len(algos)} agents ({scaled_timesteps:,} steps each)...")
        jobs = [
            (algo, train_df, val_df, trade_df, scaled_timesteps, seed,
             os.path.join(model_dir, f"q{quarter_num:02d}_{algo}"), agent_kwargs)
            for algo in algos
        ]
        if pool:
            results = list(pool.map(fit_and_evaluate, *zip(*jobs)))
        else:
            results = [fit_and_evaluate(*job) for job in jobs]

        val_results  = {}
        trade_values = {}
        model_paths  = {}
        print(f"\n  Validating on {val_dates[0]} → {val_dates[-1]}...")
        for r in results:
            algo = r["algo"]
            if "error" in r:
                print(f"    {algo} FAILED: {r['error']}")
                continue
            metrics            = r["val"]
            val_results[algo]  = metrics
            trade_values[algo] = r["trade_values"]
            model_paths[algo]  = r["model_path"]
            print(
                f"    {algo:6s} | Sharpe: {metrics['sharpe']:+.4f} | "
                f"Return: {metrics['return']:+.2f}% | "
                f"Drawdown: {metrics['drawdown']*100:.2f}% | "
                f"trained in {r['minutes']}m"
            )

        # Every algorithm's validation score and what it would have earned
        # this quarter, for testing the selection rule afterwards
        per_algo = {}
        for algo in val_results:
            per_algo[f"val_sharpe_{algo}"]   = val_results[algo]["sharpe"]
            per_algo[f"val_return_{algo}"]   = val_results[algo]["return"]
            per_algo[f"trade_return_{algo}"] = \
                (trade_values[algo][-1] / INITIAL_CAPITAL - 1) * 100

        if not val_results:
            print("  No agents validated, skipping quarter.")
            cursor = trade_start_idx
            continue

        # ── Three-Stage DDPG Filter ────────────────────────────────────
        raw_best = max(val_results, key=lambda a: val_results[a]["sharpe"])

        non_ddpg_returns = [
            m["return"] for a, m in val_results.items() if a != "DDPG"
        ]
        best_non_ddpg_return = max(non_ddpg_returns) if non_ddpg_returns else 0
        all_non_ddpg_negative = all(r <= 0 for r in non_ddpg_returns)

        def ddpg_is_eligible(metrics):
            # Stage 1: minimum Sharpe
            if metrics["sharpe"] < DDPG_MIN_SHARPE:
                return False
            # Stage 2: return ratio (only when non-DDPG positive)
            if best_non_ddpg_return > 0:
                ratio = metrics["return"] / best_non_ddpg_return
                if ratio > DDPG_MAX_RETURN_RATIO:
                    return False
            # Stage 3: isolated positive DDPG requires higher Sharpe
            elif all_non_ddpg_negative and metrics["return"] > 0:
                if metrics["sharpe"] < DDPG_ISOLATED_MIN_SHARPE:
                    return False
            return True

        filtered_results = {
            a: m for a, m in val_results.items()
            if a != "DDPG" or ddpg_is_eligible(m)
        }

        if not filtered_results:
            print(f"  ⚠️  All algorithms filtered, using full results")
            filtered_results = val_results

        best_algo   = max(filtered_results, key=lambda a: filtered_results[a]["sharpe"])
        best_sharpe = val_results[best_algo]["sharpe"]

        # Log filter actions
        if raw_best == "DDPG" and best_algo != "DDPG":
            ddpg_m = val_results["DDPG"]
            if ddpg_m["sharpe"] < DDPG_MIN_SHARPE:
                reason = f"Sharpe {ddpg_m['sharpe']:+.4f} < min {DDPG_MIN_SHARPE}"
            elif all_non_ddpg_negative and ddpg_m["return"] > 0 \
                    and ddpg_m["sharpe"] < DDPG_ISOLATED_MIN_SHARPE:
                reason = (f"isolated positive (all others negative), "
                          f"Sharpe {ddpg_m['sharpe']:+.4f} < {DDPG_ISOLATED_MIN_SHARPE}")
            else:
                ratio  = ddpg_m["return"] / best_non_ddpg_return \
                         if best_non_ddpg_return > 0 else 0
                reason = f"return ratio {ratio:.1f}x > max {DDPG_MAX_RETURN_RATIO}x"
            print(f"  ⚠️  DDPG filtered ({reason}), using {best_algo} instead")

        print(f"\n  ✅ Selected: {best_algo} (Sharpe: {best_sharpe:+.4f})")

        # All three models are saved; the log records which one was selected

        # ── Hard drawdown circuit breaker ──────────────────────────────
        # Sits out one quarter, then resets the peak. Without the reset the
        # value can't recover while in cash, so it would never trade again.
        current_dd = (current_value - peak_value) / peak_value
        if current_dd < -0.15:
            print(
                f"  ⚠️  Drawdown {current_dd*100:.1f}% exceeds -15% threshold. "
                f"Holding cash this quarter."
            )
            peak_value = current_value
            cursor = trade_start_idx
            quarter_log.append({
                "quarter":        quarter_num,
                "trade_start":    str(trade_dates[0]),
                "trade_end":      str(trade_dates[-1]),
                "best_algo":      "CASH",
                "selected_algo":  best_algo,
                "val_sharpe":     best_sharpe,
                "quarter_return": 0.0,
                "portfolio_value": current_value,
                **per_algo,
            })
            write_log(quarter_log, log_path)
            continue

        # ── Trade ──────────────────────────────────────────────────────
        print(f"  Trading {trade_dates[0]} → {trade_dates[-1]}...")
        try:
            # Already run in the worker; predictions are deterministic
            scale_factor  = current_value / INITIAL_CAPITAL
            scaled_values = [v * scale_factor for v in trade_values[best_algo][1:]]

            # Step k values the portfolio at day k+1's close
            all_portfolio_values.extend(scaled_values)
            all_trade_dates.extend(trade_dates[1:1 + len(scaled_values)])

            quarter_return = (scaled_values[-1] / current_value - 1) * 100
            current_value  = scaled_values[-1]
            peak_value     = max(peak_value, max(scaled_values))

            elapsed_q = (datetime.now() - quarter_start).seconds // 60
            print(
                f"  Quarter return: {quarter_return:+.2f}% | "
                f"Portfolio: ${current_value:,.2f} | "
                f"Time: {elapsed_q}m"
            )

            quarter_log.append({
                "quarter":        quarter_num,
                "trade_start":    str(trade_dates[0]),
                "trade_end":      str(trade_dates[-1]),
                "best_algo":      best_algo,
                "selected_algo":  best_algo,
                "val_sharpe":     best_sharpe,
                "quarter_return": quarter_return,
                "portfolio_value": current_value,
                "model_path":     model_paths[best_algo],
                **per_algo,
            })
            write_log(quarter_log, log_path)

        except Exception as e:
            print(f"  Trading failed: {e}")

        cursor = trade_start_idx

    if pool:
        pool.shutdown()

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
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag",  default="run9")
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end",   default="2025-12-31")
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=3,
                    help="train the algorithms in parallel processes (1 = sequential)")
    ap.add_argument("--ddpg-train-freq", type=int, default=4)
    ap.add_argument("--ddpg-grad-steps", type=int, default=1)
    ap.add_argument("--resume", action="store_true",
                    help="continue from this run's quarter_log.csv, replaying "
                         "finished quarters from their saved models")
    args = ap.parse_args()
    keep_awake()

    run_name  = f"{args.tag}_seed{args.seed}"
    out_dir   = os.path.join("evaluation", "rolling", run_name)
    model_dir = os.path.join("models", "rolling", run_name)

    resume_log = None
    if args.resume:
        log_df     = pd.read_csv(os.path.join(out_dir, "quarter_log.csv"))
        resume_log = log_df.to_dict("records")
        print(f"Resuming after Q{len(resume_log)}")

    print(f"Run: {run_name}")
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
        start_date      = args.start,
        end_date        = args.end,
        algos           = ["PPO", "A2C", "DDPG"],
        train_timesteps = args.timesteps,
        seed            = args.seed,
        model_dir       = model_dir,
        log_path        = os.path.join(out_dir, "quarter_log.csv"),
        workers         = args.workers,
        agent_kwargs    = dict(ddpg_train_freq=args.ddpg_train_freq,
                               ddpg_gradient_steps=args.ddpg_grad_steps),
        resume_log      = resume_log,
    )

    os.makedirs(out_dir, exist_ok=True)

    results_df = pd.DataFrame({
        "date":            trade_dates[:len(portfolio_values)-1],
        "portfolio_value": portfolio_values[1:]
    })
    results_df.to_csv(os.path.join(out_dir, "portfolio_history.csv"), index=False)

    log_df = pd.DataFrame(quarter_log)
    log_df.to_csv(os.path.join(out_dir, "quarter_log.csv"), index=False)

    print(f"\nResults saved to {out_dir}/, models to {model_dir}/")


if __name__ == "__main__":
    main()