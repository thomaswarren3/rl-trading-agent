

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

from config.config import (
    PROCESSED_DATA_PATH,
    INITIAL_CAPITAL,
    TRAIN_WINDOW_DAYS,
)
from envs.trading_env import StockTradingEnv


# ── Custom Callback ────────────────────────────────────────────────────────────
class TrainingCallback(BaseCallback):
    """
    Logs portfolio value and reward during training so we can
    track whether the agent is actually learning.
    """
    def __init__(self, check_freq=1000, verbose=1):
        super().__init__(verbose)
        self.check_freq   = check_freq
        self.episode_rewards = []
        self.best_reward  = -np.inf

    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            # Get recent mean reward from the logger
            if len(self.episode_rewards) > 0:
                mean_reward = np.mean(self.episode_rewards[-10:])
                print(f"  Step {self.n_calls:>7,} | Mean Reward: {mean_reward:.6f}")

        return True  # return False to stop training early

    def _on_rollout_end(self):
        # Collect episode rewards for tracking
        if hasattr(self.locals, 'rewards'):
            self.episode_rewards.extend(self.locals['rewards'])


# ── Data Loading ───────────────────────────────────────────────────────────────
def load_data(split):
    path = os.path.join(PROCESSED_DATA_PATH, f"{split}_features.csv")
    df   = pd.read_csv(path, parse_dates=["date"])
    print(f"Loaded {split}: {len(df)} rows, {df['ticker'].nunique()} tickers")
    return df


# ── Environment Factory ────────────────────────────────────────────────────────
def make_env(df, mode="train"):
    """Wraps our environment in a DummyVecEnv for Stable Baselines3."""
    def _init():
        return StockTradingEnv(df, mode=mode)
    return DummyVecEnv([_init])


# ── Sharpe Ratio ───────────────────────────────────────────────────────────────
def calculate_sharpe(value_history, risk_free_rate=0.02):
    """
    Calculates annualized Sharpe ratio from portfolio value history.
    This is what we use to evaluate and select the best model.
    """
    values  = np.array(value_history)
    returns = np.diff(values) / values[:-1]

    if len(returns) == 0 or np.std(returns) == 0:
        return 0.0

    daily_rf    = risk_free_rate / 252
    excess      = returns - daily_rf
    sharpe      = np.mean(excess) / (np.std(excess) + 1e-10)
    annualized  = sharpe * np.sqrt(252)

    return annualized


# ── Max Drawdown ───────────────────────────────────────────────────────────────
def calculate_max_drawdown(value_history):
    """Calculates the maximum peak-to-trough decline."""
    values      = np.array(value_history)
    peak        = np.maximum.accumulate(values)
    drawdown    = (values - peak) / peak
    return float(np.min(drawdown))


# ── Validation ─────────────────────────────────────────────────────────────────
def validate_model(model, val_df):
    """
    Runs the trained model on validation data.
    Returns Sharpe ratio, final return, and max drawdown.
    """
    env         = StockTradingEnv(val_df, mode="val")
    obs, info   = env.reset()
    done        = False

    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    sharpe      = calculate_sharpe(env.value_history)
    drawdown    = calculate_max_drawdown(env.value_history)
    final_value = env.value_history[-1]
    total_return = (final_value / INITIAL_CAPITAL - 1) * 100

    return {
        "sharpe":       sharpe,
        "max_drawdown": drawdown,
        "final_value":  final_value,
        "total_return": total_return,
    }


# ── Main Training Loop ─────────────────────────────────────────────────────────
def train():
    print("=" * 60)
    print("RL Trading Agent — PPO Training")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # Load data
    print("\nLoading data...")
    train_df = load_data("train")
    val_df   = load_data("val")

    # Create training environment
    print("\nCreating training environment...")
    train_env = make_env(train_df, mode="train")

    obs_shape = train_env.observation_space.shape
    act_shape = train_env.action_space.shape
    print(f"Observation space: {obs_shape}")
    print(f"Action space:      {act_shape}")

    # ── PPO Agent Configuration ────────────────────────────────────────
    # These hyperparameters are based on the FinRL paper recommendations
    model = PPO(
        policy          = "MlpPolicy",
        env             = train_env,
        device          = "cuda",      # use GPU if available
        learning_rate   = 1e-4,       # conservative lr for stability
        n_steps         = 2048,       # steps per rollout
        batch_size      = 128,        # minibatch size
        n_epochs        = 10,         # epochs per update
        gamma           = 0.99,       # discount factor
        gae_lambda      = 0.95,       # GAE smoothing
        clip_range      = 0.2,        # PPO clipping
        ent_coef        = 0.05,       # entropy bonus — encourages exploration
        vf_coef         = 0.5,        # value function loss weight
        max_grad_norm   = 0.5,        # gradient clipping
        verbose         = 0,          # we handle our own logging
        tensorboard_log = "./logs/",  # for visualizing training later
        policy_kwargs   = dict(
            net_arch = [256, 256, 128]  # 3-layer MLP
        )
    )

    print(f"\nPPO agent created")
    print(f"Network architecture: [256, 256, 128]")
    print(f"Learning rate: 1e-4")

    # ── Training ───────────────────────────────────────────────────────
    TOTAL_TIMESTEPS = 500_000  # start modest, we'll increase this later

    print(f"\nTraining for {TOTAL_TIMESTEPS:,} timesteps...")
    print("(This will take a few minutes)\n")

    callback = TrainingCallback(check_freq=5000)

    model.learn(
        total_timesteps     = TOTAL_TIMESTEPS,
        callback            = callback,
        progress_bar        = True,
    )

    print("\nTraining complete.")

    # ── Validation ─────────────────────────────────────────────────────
    print("\nRunning validation...")
    val_metrics = validate_model(model, val_df)

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)
    print(f"  Sharpe Ratio:   {val_metrics['sharpe']:.4f}")
    print(f"  Total Return:   {val_metrics['total_return']:.2f}%")
    print(f"  Final Value:    ${val_metrics['final_value']:,.2f}")
    print(f"  Max Drawdown:   {val_metrics['max_drawdown']*100:.2f}%")
    print("=" * 60)

    # ── Save Model ─────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path  = f"models/ppo_trading_{timestamp}"
    model.save(model_path)
    print(f"\nModel saved to: {model_path}.zip")

    # Save validation metrics alongside the model
    metrics_path = f"{model_path}_metrics.txt"
    with open(metrics_path, "w") as f:
        f.write(f"Training timesteps: {TOTAL_TIMESTEPS}\n")
        f.write(f"Sharpe Ratio:       {val_metrics['sharpe']:.4f}\n")
        f.write(f"Total Return:       {val_metrics['total_return']:.2f}%\n")
        f.write(f"Final Value:        ${val_metrics['final_value']:,.2f}\n")
        f.write(f"Max Drawdown:       {val_metrics['max_drawdown']*100:.2f}%\n")
    print(f"Metrics saved to:  {metrics_path}")

    return model, val_metrics


if __name__ == "__main__":
    model, metrics = train()