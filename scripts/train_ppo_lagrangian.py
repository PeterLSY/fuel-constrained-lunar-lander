"""Train the from-scratch PPO-Lagrangian on LunarLander with a fuel tank.

    python -m scripts.train_ppo_lagrangian --seed 0 --capacity 260 --cost-limit 120

--capacity is the size of the tank (hard limit), --cost-limit is the budget d for
the expected fuel per episode that the Lagrangian tries to keep. Writes
progress.csv, model.pt and eval.json to runs/ppo_lag_d<cost-limit>_seed<seed>/.
eval.json has the results for both the sampled and the greedy policy.
"""

import argparse
import json
from pathlib import Path

import torch

from fuel_lander.agents.ppo import LUNAR_LANDER_HPARAMS
from fuel_lander.agents.ppo_lagrangian import PPOLagrangian
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.evaluation.episodes import run_episodes, summarize

EVAL_SEED = 10_000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--capacity", type=float, default=260)
    parser.add_argument("--cost-limit", type=float, default=120)
    parser.add_argument("--lambda-lr", type=float, default=0.001)
    parser.add_argument("--lambda-init", type=float, default=0.0)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    # the networks are tiny, more threads only add overhead
    torch.set_num_threads(1)

    out_dir = Path(args.out_dir or f"runs/ppo_lag_d{args.cost_limit:g}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_env():
        return make_fuel_lander(capacity=args.capacity)

    agent = PPOLagrangian(
        make_env,
        cost_limit=args.cost_limit,
        lambda_lr=args.lambda_lr,
        lambda_init=args.lambda_init,
        n_envs=args.n_envs,
        seed=args.seed,
        **LUNAR_LANDER_HPARAMS,
    )
    agent.learn(args.total_steps, log_path=out_dir / "progress.csv")
    agent.save(out_dir / "model.pt")

    # The constraint is learned for the sampled policy. Always taking the most likely
    # action fires the engines more often and burns more fuel, so evaluate both ways.
    results = {
        "final_lambda": agent.lam,
        "capacity": args.capacity,
        "cost_limit": args.cost_limit,
    }
    for name, deterministic in [("sampled", False), ("greedy", True)]:

        def act(obs):
            return agent.predict(obs, deterministic=deterministic)

        stats = run_episodes(act, make_env(), args.eval_episodes, seed=EVAL_SEED)
        summary = summarize(stats)
        # share of evaluation episodes that burned more than the budget
        summary["violation_rate"] = float((stats["fuel"] > args.cost_limit).mean())
        results[name] = summary
        print(name, summary)

    with open(out_dir / "eval.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
