# evaluation/evaluate.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from config.config import PROCESSED_DATA_PATH, INITIAL_CAPITAL
from envs.trading_env import StockTradingEnv


def find_latest_model():
    """Finds the most recently saved model in the models folder."""
    models_dir = "models"
    if not os.path.exists(models_dir):
        raise FileNotFoundError("No models folder found. Train a model first.")

    zips = [f for f in os.listdir(models_dir) if f.endswith(".zip")]
    if not zips:
        raise FileNotFoundError("No saved models found. Train a model first.")

    latest = sorted(zips)[-1]
    path   = os.path.join(models_dir, latest.replace(".zip", ""))
    print(f"Loading model: {latest}")
    return path


def run_evaluation(model, df, split_name):
    """Runs the model on a dataset and collects full trade history."""
    env       = StockTradingEnv(df, mode="eval")
    obs, info = env.reset()
    done      = False

    portfolio_values = [INITIAL_CAPITAL]
    dates            = []
    actions_taken    = []

    step = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        portfolio_values.append(info["portfolio_value"])
        dates.append(env.dates[min(step, len(env.dates)-1)])
        actions_taken.append(action.copy())
        step += 1

    # Calculate metrics
    values   = np.array(portfolio_values)
    returns  = np.diff(values) / values[:-1]

    sharpe   = calculate_sharpe(portfolio_values)
    drawdown = calculate_max_drawdown(portfolio_values)
    total_r  = (portfolio_values[-1] / INITIAL_CAPITAL - 1) * 100

    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS — {split_name.upper()}")
    print(f"{'='*60}")
    print(f"  Final Portfolio Value: ${portfolio_values[-1]:,.2f}")
    print(f"  Total Return:          {total_r:.2f}%")
    print(f"  Sharpe Ratio:          {sharpe:.4f}")
    print(f"  Max Drawdown:          {drawdown*100:.2f}%")
    print(f"  Annualized Volatility: {np.std(returns)*np.sqrt(252)*100:.2f}%")
    print(f"{'='*60}")

    return portfolio_values, dates, actions_taken


def calculate_sharpe(value_history, risk_free_rate=0.02):
    values  = np.array(value_history)
    returns = np.diff(values) / values[:-1]
    if len(returns) == 0 or np.std(returns) == 0:
        return 0.0
    daily_rf   = risk_free_rate / 252
    excess     = returns - daily_rf
    sharpe     = np.mean(excess) / (np.std(excess) + 1e-10)
    return sharpe * np.sqrt(252)


def calculate_max_drawdown(value_history):
    values   = np.array(value_history)
    peak     = np.maximum.accumulate(values)
    drawdown = (values - peak) / peak
    return float(np.min(drawdown))


def calculate_buyhold(df):
    """Calculates equal-weight buy and hold baseline."""
    dates     = sorted(df["date"].unique())
    first_day = df[df["date"] == dates[0]][["ticker", "close"]]
    last_day  = df[df["date"] == dates[-1]][["ticker", "close"]]
    merged    = first_day.merge(last_day, on="ticker", suffixes=("_start", "_end"))
    avg_r     = ((merged["close_end"] - merged["close_start"]) / merged["close_start"]).mean()

    # Build daily buy-and-hold curve
    daily_values = []
    for date in dates:
        day_df    = df[df["date"] == date][["ticker", "close"]]
        merged_d  = first_day.merge(day_df, on="ticker", suffixes=("_start", ""))
        day_r     = ((merged_d["close"] - merged_d["close_start"]) / merged_d["close_start"]).mean()
        daily_values.append(INITIAL_CAPITAL * (1 + day_r))

    return daily_values, avg_r * 100


def plot_results(agent_values, bh_values, dates, split_name):
    """Plots equity curves, drawdown, and action distribution."""
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle(f"RL Trading Agent — {split_name} Evaluation", fontsize=14, fontweight="bold")

    # Trim to matching length
    min_len    = min(len(agent_values), len(bh_values), len(dates))
    agent_vals = agent_values[:min_len]
    bh_vals    = bh_values[:min_len]
    plot_dates = dates[:min_len]

    # ── Plot 1: Equity Curves ──────────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(plot_dates, agent_vals, label="PPO Agent", color="#2196F3", linewidth=2)
    ax1.plot(plot_dates, bh_vals,    label="Buy & Hold", color="#FF5722", linewidth=2, linestyle="--")
    ax1.axhline(y=INITIAL_CAPITAL, color="gray", linestyle=":", linewidth=1, label="Initial Capital")
    ax1.set_title("Portfolio Value Over Time")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    # ── Plot 2: Drawdown ───────────────────────────────────────────────
    ax2 = axes[1]
    agent_arr  = np.array(agent_vals)
    bh_arr     = np.array(bh_vals)
    agent_peak = np.maximum.accumulate(agent_arr)
    bh_peak    = np.maximum.accumulate(bh_arr)
    agent_dd   = (agent_arr - agent_peak) / agent_peak * 100
    bh_dd      = (bh_arr - bh_peak) / bh_peak * 100

    ax2.fill_between(plot_dates, agent_dd, 0, alpha=0.4, color="#2196F3", label="PPO Agent")
    ax2.fill_between(plot_dates, bh_dd,    0, alpha=0.4, color="#FF5722", label="Buy & Hold")
    ax2.set_title("Drawdown")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # ── Plot 3: Rolling Sharpe ─────────────────────────────────────────
    ax3 = axes[2]
    window = 63
    agent_returns = np.diff(agent_arr) / agent_arr[:-1]
    if len(agent_returns) >= window:
        rolling_sharpe = [
            np.mean(agent_returns[i:i+window]) / (np.std(agent_returns[i:i+window]) + 1e-10) * np.sqrt(252)
            for i in range(len(agent_returns) - window)
        ]
        ax3.plot(plot_dates[window:window+len(rolling_sharpe)], rolling_sharpe, color="#4CAF50", linewidth=1.5)
        ax3.axhline(y=0, color="gray", linestyle="--", linewidth=1)
        ax3.set_title("Rolling 63-Day Sharpe Ratio")
        ax3.set_ylabel("Sharpe Ratio")
        ax3.grid(True, alpha=0.3)

    # Format x-axis dates
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()

    os.makedirs("evaluation/plots", exist_ok=True)
    save_path = f"evaluation/plots/{split_name}_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to: {save_path}")
    plt.show()


def main():
    # Load model
    model_path = find_latest_model()
    model      = PPO.load(model_path)

    # Evaluate on validation set
    print("\nEvaluating on validation set (2022)...")
    val_df = pd.read_csv(
        os.path.join(PROCESSED_DATA_PATH, "val_features.csv"),
        parse_dates=["date"]
    )

    agent_values, dates, actions = run_evaluation(model, val_df, "Validation 2022")
    bh_values, bh_return         = calculate_buyhold(val_df)

    print(f"\nBuy & Hold Return: {bh_return:.2f}%")
    print(f"Agent outperformance: {((agent_values[-1]/INITIAL_CAPITAL - 1)*100) - bh_return:.2f}%")

    plot_results(agent_values, bh_values, dates, "Validation_2022")

    # Also evaluate on test set
    print("\nEvaluating on test set (2023-2024)...")
    test_df = pd.read_csv(
        os.path.join(PROCESSED_DATA_PATH, "test_features.csv"),
        parse_dates=["date"]
    )

    test_values, test_dates, test_actions = run_evaluation(model, test_df, "Test 2023-2024")
    bh_test_values, bh_test_return        = calculate_buyhold(test_df)

    print(f"\nBuy & Hold Return: {bh_test_return:.2f}%")
    print(f"Agent outperformance: {((test_values[-1]/INITIAL_CAPITAL - 1)*100) - bh_test_return:.2f}%")

    plot_results(test_values, bh_test_values, test_dates, "Test_2023-2024")


if __name__ == "__main__":
    main()