"""Train the from-scratch PPO on LunarLander-v3.

    python -m scripts.train_ppo --seed 0 --total-steps 1000000

Writes progress.csv, model.pt and eval.json to runs/ppo_seed<seed>/.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch

from fuel_lander.agents.ppo import LUNAR_LANDER_HPARAMS, PPO
from fuel_lander.evaluation.episodes import run_episodes, summarize

ENV_ID = "LunarLander-v3"
EVAL_SEED = 10_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    # the networks are tiny, more threads only add overhead
    torch.set_num_threads(1)

    out_dir = Path(args.out_dir or f"runs/ppo_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    agent = PPO(
        lambda: gym.make(ENV_ID), n_envs=args.n_envs, seed=args.seed, **LUNAR_LANDER_HPARAMS
    )
    agent.learn(args.total_steps, log_path=out_dir / "progress.csv")
    agent.save(out_dir / "model.pt")

    stats = run_episodes(agent.predict, gym.make(ENV_ID), args.eval_episodes, seed=EVAL_SEED)
    summary = summarize(stats)
    with open(out_dir / "eval.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    main()
