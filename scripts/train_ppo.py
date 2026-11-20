"""Train the from-scratch PPO on LunarLander-v3.

    python -m scripts.train_ppo --seed 0 --total-steps 1000000
    python -m scripts.train_ppo --seed 0 --capacity 260      # with a fuel tank

Writes progress.csv, model.pt and eval.json to runs/ppo_seed<seed>/, or to
runs/ppo_tank<capacity>_seed<seed>/ when a tank is used.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch

from fuel_lander.agents.ppo import LUNAR_LANDER_HPARAMS, PPO
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.evaluation.episodes import run_episodes, summarize

ENV_ID = "LunarLander-v3"
EVAL_SEED = 10_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--capacity", type=float, default=None, help="fuel tank size")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    # the networks are tiny, more threads only add overhead
    torch.set_num_threads(1)

    if args.capacity is None:
        name = f"ppo_seed{args.seed}"
    else:
        name = f"ppo_tank{args.capacity:g}_seed{args.seed}"
    out_dir = Path(args.out_dir or f"runs/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_env():
        if args.capacity is None:
            return gym.make(ENV_ID)
        return make_fuel_lander(capacity=args.capacity)

    agent = PPO(make_env, n_envs=args.n_envs, seed=args.seed, **LUNAR_LANDER_HPARAMS)
    agent.learn(args.total_steps, log_path=out_dir / "progress.csv")
    agent.save(out_dir / "model.pt")

    stats = run_episodes(agent.predict, make_env(), args.eval_episodes, seed=EVAL_SEED)
    summary = summarize(stats)
    with open(out_dir / "eval.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
