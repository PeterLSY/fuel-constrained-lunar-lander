"""Train SB3's DQN on the original LunarLander-v3 (no fuel limit).

    python -m scripts.sb3_dqn_baseline --seed 0 --total-steps 500000

Baseline for the main comparison. Writes progress.csv, the model and eval.json to
runs/sb3_dqn_seed<seed>/, in the same format as sb3_ppo_reference.py.
"""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from fuel_lander.evaluation.episodes import run_episodes, summarize

ENV_ID = "LunarLander-v3"
EVAL_SEED = 10_000

# rl-baselines3-zoo's tuned DQN settings for LunarLander
DQN_HPARAMS = dict(
    learning_rate=6.3e-4,
    batch_size=128,
    buffer_size=50_000,
    learning_starts=0,
    gamma=0.99,
    target_update_interval=250,
    train_freq=4,
    gradient_steps=-1,
    exploration_fraction=0.12,
    exploration_final_eps=0.1,
    policy_kwargs=dict(net_arch=[256, 256]),
)


class CsvLogger(BaseCallback):
    """Write the mean return of the last 100 training episodes every log_every steps.

    DQN ends a "rollout" every train_freq steps, so unlike the PPO logger this one
    logs on a fixed step interval instead of at the end of each rollout.
    """

    def __init__(self, path, log_every=10_000):
        super().__init__()
        self.path = path
        self.log_every = log_every
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(["steps", "mean_return", "mean_length"])

    def _on_step(self):
        if self.num_timesteps % self.log_every == 0:
            episodes = self.model.ep_info_buffer
            if len(episodes) > 0:
                mean_return = float(np.mean([ep["r"] for ep in episodes]))
                mean_length = float(np.mean([ep["l"] for ep in episodes]))
            else:
                mean_return = mean_length = float("nan")
            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow([self.num_timesteps, mean_return, mean_length])
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    # the networks are small, so the CPU is usually as fast as a GPU here
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    torch.set_num_threads(1)

    out_dir = Path(args.out_dir or f"runs/sb3_dqn_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = make_vec_env(ENV_ID, n_envs=1, seed=args.seed)
    model = DQN("MlpPolicy", env, seed=args.seed, device=args.device, **DQN_HPARAMS)
    model.learn(args.total_steps, callback=CsvLogger(out_dir / "progress.csv"))
    model.save(out_dir / "model")

    def act(obs):
        action, _ = model.predict(obs, deterministic=True)
        return int(action)

    stats = run_episodes(act, gym.make(ENV_ID), args.eval_episodes, seed=EVAL_SEED)
    summary = summarize(stats)
    with open(out_dir / "eval.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
