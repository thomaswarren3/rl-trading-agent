
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import (
    H_MAX,
    INITIAL_CAPITAL,
    TRANSACTION_COST,
    ROLLING_WINDOW_DAYS
)

# Features the agent will observe (no raw prices, no absolutes)
FEATURE_COLUMNS = [
    "returns",
    "log_return",
    "high_low_range",
    "close_open",
    "close_to_sma20",
    "close_to_ema20",
    "bb_width",
    "bb_position",
    "macd_norm",
    "macd_hist",
    "rsi_normalized",
    "volume_change",
    "volume_ratio",
    "volatility_20",
    "atr_normalized",
    "close_normalized",
]


class StockTradingEnv(gym.Env):
    """
    A multi-stock trading environment following OpenAI Gym interface.

    State space:
        - Portfolio balance (normalized)
        - Current holdings for each stock (normalized)
        - Technical features for each stock (FEATURE_COLUMNS)

    Action space:
        - For each stock: -H_MAX to +H_MAX (negative = sell, positive = buy)

    Reward:
        - Log return of portfolio value with transaction cost penalty
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, df, mode="train"):
        super().__init__()

        self.df      = df.copy().reset_index(drop=True)
        self.mode    = mode
        self.tickers = sorted(df["ticker"].unique())
        self.n_stocks = len(self.tickers)
        self.dates   = sorted(df["date"].unique())
        self.n_days  = len(self.dates)

        # Number of features per stock
        self.n_features = len(FEATURE_COLUMNS)

        # ── Action Space ───────────────────────────────────────────────
        # For each stock: integer from -H_MAX to +H_MAX
        # Negative = sell shares, Positive = buy shares, 0 = hold
        self.action_space = spaces.Box(
            low=-H_MAX,
            high=H_MAX,
            shape=(self.n_stocks,),
            dtype=np.float32
        )

        # ── Observation Space ──────────────────────────────────────────
        # [balance] + [holdings per stock] + [features per stock]
        obs_size = 1 + self.n_stocks + (self.n_stocks * self.n_features)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_size,),
            dtype=np.float32
        )

        # Build a lookup table: date -> {ticker -> feature_row}
        self._build_data_lookup()

        # Tracking variables (set in reset)
        self.current_step    = 0
        self.balance         = INITIAL_CAPITAL
        self.holdings        = np.zeros(self.n_stocks)
        self.portfolio_value = INITIAL_CAPITAL
        self.prev_value      = INITIAL_CAPITAL
        self.trade_history   = []
        self.value_history   = []

    def _build_data_lookup(self):
        """Pre-builds a fast lookup: date_idx -> array of features per ticker."""
        self.date_to_idx = {d: i for i, d in enumerate(self.dates)}
        self.ticker_to_idx = {t: i for i, t in enumerate(self.tickers)}

        # Shape: (n_days, n_stocks, n_features)
        self.feature_array = np.zeros(
            (self.n_days, self.n_stocks, self.n_features), dtype=np.float32
        )
        # Shape: (n_days, n_stocks) — close prices for portfolio valuation
        self.close_array = np.zeros(
            (self.n_days, self.n_stocks), dtype=np.float32
        )
        # Shape: (n_days, n_stocks) — open prices for order fills
        self.open_array = np.zeros(
            (self.n_days, self.n_stocks), dtype=np.float32
        )

        for _, row in self.df.iterrows():
            d_idx = self.date_to_idx[row["date"]]
            t_idx = self.ticker_to_idx[row["ticker"]]
            self.feature_array[d_idx, t_idx] = [row[f] for f in FEATURE_COLUMNS]
            self.close_array[d_idx, t_idx]   = row["close"]
            self.open_array[d_idx, t_idx]    = row["open"]

    def _get_observation(self):
        """Builds the observation vector for the current step."""
        features = self.feature_array[self.current_step]  # (n_stocks, n_features)

        # Normalize balance and holdings relative to initial capital
        norm_balance  = self.balance / INITIAL_CAPITAL
        norm_holdings = self.holdings / H_MAX

        obs = np.concatenate([
            [norm_balance],
            norm_holdings,
            features.flatten()
        ]).astype(np.float32)

        # Replace any NaN or Inf with 0 (safety net)
        obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)

        return obs

    def _get_current_prices(self):
        """Returns close prices for all stocks at current step."""
        return self.close_array[self.current_step]

    def _calculate_portfolio_value(self, prices):
        """Total portfolio value = cash balance + market value of holdings."""
        return self.balance + np.sum(self.holdings * prices)

    def _calculate_turbulence(self):
        """
        Simple turbulence measure: average absolute return across stocks today.
        High turbulence = volatile market = agent should be cautious.
        """
        if self.current_step == 0:
            return 0.0
        returns = self.feature_array[self.current_step, :, 0]  # returns column
        return float(np.mean(np.abs(returns)))

    def _slippage(self, i):
        """ATR-based cost rate — more volatile stocks cost more to trade."""
        atr_idx  = FEATURE_COLUMNS.index("atr_normalized")
        atr_norm = self.feature_array[self.current_step, i, atr_idx]
        return TRANSACTION_COST + (atr_norm * 0.05)

    def step(self, action):
        """
        Execute one trading step.
        The agent observes day t's close; orders fill at day t+1's open,
        and the portfolio is valued at day t+1's close. Trading at the
        same close the features were computed from isn't achievable live.
        1. Clip actions to valid range
        2. Execute sells first (free up cash)
        3. Execute buys (limited by available cash)
        4. Calculate reward as log return
        5. Move to next day
        """
        prices = self.open_array[self.current_step + 1]

        # Clip and round actions to integers
        action = np.clip(action, -H_MAX, H_MAX)
        action = np.round(action).astype(int)

        # Turbulence check — reduce position sizing in volatile markets
        turbulence = self._calculate_turbulence()
        if turbulence > 0.05:  # if avg stock moved >5% today, be cautious
            action = np.clip(action, -1, 1)

        # ── Execute Sells First ────────────────────────────────────────
        for i, shares in enumerate(action):
            if shares < 0:
                shares_to_sell = min(abs(shares), int(self.holdings[i]))
                if shares_to_sell > 0:
                    sale_value      = shares_to_sell * prices[i]
                    transaction_fee = sale_value * self._slippage(i)
                    self.balance   += sale_value - transaction_fee
                    self.holdings[i] -= shares_to_sell

        # ── Execute Buys ───────────────────────────────────────────────
        for i, shares in enumerate(action):
            if shares > 0:
                slippage       = self._slippage(i)
                cost_per_share = prices[i] * (1 + slippage)
                if cost_per_share <= 0 or self.balance <= 0:
                    continue
                max_affordable  = int(self.balance // cost_per_share)
                shares_to_buy   = min(shares, max_affordable)
                if shares_to_buy > 0:
                    # Same ATR slippage as sells (buys used to pay only the base fee)
                    total_cost        = shares_to_buy * prices[i]
                    transaction_fee   = total_cost * slippage
                    self.balance     -= total_cost + transaction_fee
                    self.holdings[i] += shares_to_buy

        # ── Calculate Reward ───────────────────────────────────────────
        new_value = self._calculate_portfolio_value(
            self.close_array[self.current_step + 1]
        )

        # Log return reward — scale invariant, handles profit/loss symmetrically
        if self.prev_value > 0:
            reward = np.log(new_value / self.prev_value + 1e-10)
        else:
            reward = 0.0

        self.portfolio_value = new_value
        self.prev_value      = new_value

        # Track history
        self.value_history.append(new_value)

        # ── Move to Next Step ──────────────────────────────────────────
        # Each step values the portfolio at the next day's close, so the
        # final step lands on the last day and every day is counted
        self.current_step += 1
        terminated = self.current_step >= self.n_days - 1
        truncated  = False

        obs  = self._get_observation()
        info = {
            "portfolio_value": new_value,
            "balance":         self.balance,
            "holdings":        self.holdings.copy(),
            "turbulence":      turbulence,
            "step":            self.current_step,
        }

        return obs, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        """Reset environment to initial state."""
        super().reset(seed=seed)

        self.current_step    = 0
        self.balance         = INITIAL_CAPITAL
        self.holdings        = np.zeros(self.n_stocks)
        self.portfolio_value = INITIAL_CAPITAL
        self.prev_value      = INITIAL_CAPITAL
        self.trade_history   = []
        self.value_history   = [INITIAL_CAPITAL]

        obs  = self._get_observation()
        info = {"portfolio_value": INITIAL_CAPITAL}

        return obs, info

    def render(self, mode="human"):
        """Prints current portfolio state."""
        prices = self._get_current_prices()
        print(f"Step:            {self.current_step}/{self.n_days}")
        print(f"Date:            {self.dates[self.current_step]}")
        print(f"Balance:         ${self.balance:,.2f}")
        print(f"Portfolio Value: ${self.portfolio_value:,.2f}")
        print(f"Return:          {((self.portfolio_value / INITIAL_CAPITAL) - 1) * 100:.2f}%")

        for i, ticker in enumerate(self.tickers):
            if self.holdings[i] > 0:
                print(f"  {ticker}: {int(self.holdings[i])} shares @ ${prices[i]:.2f}")