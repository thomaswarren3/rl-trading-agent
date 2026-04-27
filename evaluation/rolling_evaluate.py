# evaluation/rolling_evaluate.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import PROCESSED_DATA_PATH, INITIAL_CAPITAL


def calculate_buyhold(df, start_date, end_date):
    """Builds daily buy-and-hold equity curve."""
    df      = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
    dates   = sorted(df["date"].unique())
    first   = df[df["date"] == dates[0]][["ticker", "close"]]
    values  = []

    for date in dates:
        day    = df[df["date"] == date][["ticker", "close"]]
        merged = first.merge(day, on="ticker", suffixes=("_start", ""))
        ret    = ((merged["close"] - merged["close_start"]) /
                  merged["close_start"]).mean()
        values.append(INITIAL_CAPITAL * (1 + ret))

    return dates, values


def plot_rolling_results():
    # Load results
    portfolio_path = "evaluation/rolling/portfolio_history.csv"
    quarter_path   = "evaluation/rolling/quarter_log.csv"

    if not os.path.exists(portfolio_path):
        print("No rolling results found. Run rolling_train.py first.")
        return

    portfolio_df = pd.read_csv(portfolio_path, parse_dates=["date"])
    quarter_df   = pd.read_csv(quarter_path)

    print(f"Portfolio history: {len(portfolio_df)} days")
    print(f"Quarters logged:   {len(quarter_df)}")

    # Load full feature data for buy-and-hold comparison
    dfs = []
    for split in ["train", "val", "test"]:
        path = os.path.join(PROCESSED_DATA_PATH, f"{split}_features.csv")
        dfs.append(pd.read_csv(path, parse_dates=["date"]))
    full_df = pd.concat(dfs, ignore_index=True)

    start_date = portfolio_df["date"].min()
    end_date   = portfolio_df["date"].max()

    print(f"Date range: {start_date} to {end_date}")

    # Build buy-and-hold curve
    bh_dates, bh_values = calculate_buyhold(full_df, start_date, end_date)

    # Align lengths
    agent_values = portfolio_df["portfolio_value"].values
    agent_dates  = portfolio_df["date"].values
    min_len      = min(len(agent_values), len(bh_values))
    agent_values = agent_values[:min_len]
    agent_dates  = agent_dates[:min_len]
    bh_values    = bh_values[:min_len]
    bh_dates     = bh_dates[:min_len]

    # ── Metrics ────────────────────────────────────────────────────────
    agent_returns = np.diff(agent_values) / agent_values[:-1]
    bh_returns    = np.diff(np.array(bh_values)) / np.array(bh_values[:-1])

    def sharpe(returns, rf=0.02):
        excess = returns - rf/252
        return np.mean(excess) / (np.std(excess) + 1e-10) * np.sqrt(252)

    def max_dd(values):
        v    = np.array(values)
        peak = np.maximum.accumulate(v)
        return float(np.min((v - peak) / peak)) * 100

    agent_total = (agent_values[-1] / INITIAL_CAPITAL - 1) * 100
    bh_total    = (bh_values[-1] / INITIAL_CAPITAL - 1) * 100

    print(f"\n{'='*55}")
    print(f"FINAL COMPARISON: Rolling Ensemble vs Buy & Hold")
    print(f"{'='*55}")
    print(f"{'Metric':<25} {'Ensemble':>12} {'Buy&Hold':>12}")
    print(f"{'─'*55}")
    print(f"{'Total Return':<25} {agent_total:>11.2f}% {bh_total:>11.2f}%")
    print(f"{'Sharpe Ratio':<25} {sharpe(agent_returns):>12.4f} {sharpe(bh_returns):>12.4f}")
    print(f"{'Max Drawdown':<25} {max_dd(agent_values):>11.2f}% {max_dd(bh_values):>11.2f}%")
    print(f"{'Final Value':<25} ${agent_values[-1]:>10,.2f} ${bh_values[-1]:>10,.2f}")
    print(f"{'='*55}")

    # ── Plot ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle(
        "Rolling Ensemble — Full Results 2022-2024",
        fontsize=14, fontweight="bold"
    )

    # Plot 1: Equity curves
    ax1 = axes[0]
    ax1.plot(agent_dates, agent_values,
             label="Rolling Ensemble", color="#2196F3", linewidth=2)
    ax1.plot(bh_dates, bh_values,
             label="Buy & Hold", color="#FF5722",
             linewidth=2, linestyle="--")
    ax1.axhline(y=INITIAL_CAPITAL, color="gray",
                linestyle=":", linewidth=1, label="Initial Capital")

    # Mark quarter boundaries and selected algorithms
    colors = {"PPO": "#4CAF50", "A2C": "#FF9800", "DDPG": "#9C27B0", "CASH": "#607D8B"}
    for _, row in quarter_df.iterrows():
        trade_start = pd.Timestamp(row["trade_start"])
        color       = colors.get(row["best_algo"], "gray")
        ax1.axvline(x=trade_start, color=color, alpha=0.3, linewidth=1)
        ax1.text(
            trade_start, ax1.get_ylim()[0] if ax1.get_ylim()[0] > 0 else INITIAL_CAPITAL * 0.97,
            row["best_algo"][:1],
            fontsize=7, color=color, alpha=0.7
        )

    ax1.set_title("Portfolio Value — Rolling Ensemble vs Buy & Hold")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, p: f"${x:,.0f}")
    )

    # Add legend for algorithm colors
    from matplotlib.patches import Patch
    algo_legend = [Patch(color=c, label=a) for a, c in colors.items()]
    ax1.legend(
        handles=ax1.get_legend_handles_labels()[0] + algo_legend,
        labels=ax1.get_legend_handles_labels()[1] + list(colors.keys()),
        loc="upper left", fontsize=8
    )

    # Plot 2: Drawdown comparison
    ax2 = axes[1]
    a_arr  = np.array(agent_values)
    b_arr  = np.array(bh_values)
    a_peak = np.maximum.accumulate(a_arr)
    b_peak = np.maximum.accumulate(b_arr)
    a_dd   = (a_arr - a_peak) / a_peak * 100
    b_dd   = (b_arr - b_peak) / b_peak * 100

    ax2.fill_between(agent_dates, a_dd, 0,
                     alpha=0.5, color="#2196F3", label="Ensemble")
    ax2.fill_between(bh_dates, b_dd, 0,
                     alpha=0.5, color="#FF5722", label="Buy & Hold")
    ax2.axhline(y=-15, color="red", linestyle="--",
                linewidth=1, label="-15% Circuit Breaker")
    ax2.set_title("Drawdown Comparison")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Quarter-by-quarter returns
    ax3 = axes[2]
    q_nums    = [q["quarter"] for q in quarter_df.to_dict("records")]
    q_returns = [q["quarter_return"] for q in quarter_df.to_dict("records")]
    q_algos   = [q["best_algo"] for q in quarter_df.to_dict("records")]
    bar_colors = [colors.get(a, "gray") for a in q_algos]

    bars = ax3.bar(q_nums, q_returns, color=bar_colors, alpha=0.8, edgecolor="white")
    ax3.axhline(y=0, color="gray", linewidth=1)
    ax3.set_title("Quarter-by-Quarter Returns (color = selected algorithm)")
    ax3.set_xlabel("Quarter")
    ax3.set_ylabel("Return (%)")
    ax3.set_xticks(q_nums)
    ax3.grid(True, alpha=0.3, axis="y")

    # Label bars with algorithm name
    for bar, algo, ret in zip(bars, q_algos, q_returns):
        ax3.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + (0.1 if ret >= 0 else -0.3),
            algo[:1], ha="center", va="bottom", fontsize=8
        )

    # Format x-axis dates on top two plots
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()

    os.makedirs("evaluation/plots", exist_ok=True)
    save_path = "evaluation/plots/rolling_full_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to: {save_path}")
    plt.show()


if __name__ == "__main__":
    plot_rolling_results()