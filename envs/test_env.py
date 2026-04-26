# envs/test_env.py

import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import PROCESSED_DATA_PATH
from envs.trading_env import StockTradingEnv

# Load training data
df = pd.read_csv(
    os.path.join(PROCESSED_DATA_PATH, "train_features.csv"),
    parse_dates=["date"]
)

print("Creating environment...")
env = StockTradingEnv(df, mode="train")

print(f"Observation space: {env.observation_space.shape}")
print(f"Action space:      {env.action_space.shape}")
print(f"Number of stocks:  {env.n_stocks}")
print(f"Number of days:    {env.n_days}")

# Reset and take a few random steps
obs, info = env.reset()
print(f"\nInitial observation shape: {obs.shape}")
print(f"Initial portfolio value:   ${info['portfolio_value']:,.2f}")

print("\nTaking 5 random steps...")
for i in range(5):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"  Step {i+1}: reward={reward:.6f}, portfolio=${info['portfolio_value']:,.2f}, turbulence={info['turbulence']:.4f}")

print("\nRunning full episode with random actions...")
obs, info = env.reset()
total_reward = 0
while True:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    if terminated or truncated:
        break

print(f"Episode complete.")
print(f"Total reward:      {total_reward:.4f}")
print(f"Final value:       ${info['portfolio_value']:,.2f}")
print(f"Total return:      {((info['portfolio_value'] / 100000) - 1) * 100:.2f}%")
print("\nEnvironment test passed!")