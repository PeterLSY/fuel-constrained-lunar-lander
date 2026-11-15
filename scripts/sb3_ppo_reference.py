"""Train SB3's PPO with the same settings as our from-scratch PPO.

    python -m scripts.sb3_ppo_reference --seed 0 --total-steps 1000000

This is only a reference to check fuel_lander.agents.ppo against. It writes the
same files as train_ppo.py to runs/sb3_ppo_seed<seed>/.
"""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from fuel_lander.agents.ppo import LUNAR_LANDER_HPARAMS
from fuel_lander.evaluation.episodes import run_episodes, summarize

ENV_ID = "LunarLander-v3"
EVAL_SEED = 10_000


class CsvLogger(BaseCallback):
    """Write the mean return of the last 100 training episodes after every rollout."""

    def __init__(self, path):
        super().__init__()
        self.path = path
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(["steps", "mean_return", "mean_length"])

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        episodes = self.model.ep_info_buffer
        if len(episodes) > 0:
            mean_return = float(np.mean([ep["r"] for ep in episodes]))
            mean_length = float(np.mean([ep["l"] for ep in episodes]))
        else:
            mean_return = mean_length = float("nan")
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([self.num_timesteps, mean_return, mean_length])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    torch.set_num_threads(1)

    out_dir = Path(args.out_dir or f"runs/sb3_ppo_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    env = make_vec_env(ENV_ID, n_envs=args.n_envs, seed=args.seed)
    model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", **LUNAR_LANDER_HPARAMS)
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
