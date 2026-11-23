"""Train the from-scratch PPO on LunarLander-v3.

    python -m scripts.train_ppo --seed 0 --total-steps 1000000
    python -m scripts.train_ppo --seed 0 --capacity 260      # with a fuel tank
    python -m scripts.train_ppo --seed 0 --capacity 100 --shield

With --shield the fuel-reserve shield is on during training and in every evaluation.

Writes to runs/ppo_seed<seed>/, or to runs/ppo_tank<capacity>_seed<seed>/ when a tank
is used (ppo_tank<capacity>_shield_seed<seed>/ with the shield):
    progress.csv      training curve (return, fuel per episode)
    evaluations.csv   success rate etc. about every --eval-every steps (PeriodicEval)
    model.pt          final model
    eval.json         final model, sampled and greedy

--cost-limit is the budget d. Plain PPO does not use it for training, it is only there
to report the violation rate.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch

from fuel_lander.agents.ppo import LUNAR_LANDER_HPARAMS, PPO
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.envs.shield import make_shielded_lander
from fuel_lander.evaluation.episodes import evaluate
from fuel_lander.evaluation.periodic import PeriodicEval

ENV_ID = "LunarLander-v3"
EVAL_SEED = 10_000


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--capacity", type=float, default=None, help="fuel tank size")
    parser.add_argument("--cost-limit", type=float, default=None, help="budget d (reporting)")
    parser.add_argument("--shield", action="store_true", help="train and test with the shield")
    parser.add_argument("--shield-margin", type=float, default=0.2)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)
    if args.shield and args.capacity is None:
        parser.error("--shield needs a fuel tank, give --capacity")

    # the networks are tiny, more threads only add overhead
    torch.set_num_threads(1)

    name = "ppo"
    if args.capacity is not None:
        name += f"_tank{args.capacity:g}"
    if args.shield:
        name += "_shield"
    out_dir = Path(args.out_dir or f"runs/{name}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_env():
        if args.capacity is None:
            return gym.make(ENV_ID)
        if args.shield:
            return make_shielded_lander(args.capacity, margin=args.shield_margin)
        return make_fuel_lander(capacity=args.capacity)

    agent = PPO(make_env, n_envs=args.n_envs, seed=args.seed, **LUNAR_LANDER_HPARAMS)
    evals = PeriodicEval(
        make_env,
        out_dir / "evaluations.csv",
        eval_every=args.eval_every,
        cost_limit=args.cost_limit,
    )
    agent.learn(args.total_steps, log_path=out_dir / "progress.csv", callback=evals)
    evals.finish(agent)
    agent.save(out_dir / "model.pt")

    results = {
        "capacity": args.capacity,
        "cost_limit": args.cost_limit,
        "shield": args.shield,
        "shield_margin": args.shield_margin if args.shield else None,
        "total_steps": args.total_steps,
        "seed": args.seed,
    }
    results.update(
        evaluate(agent.predict, make_env, args.eval_episodes, EVAL_SEED, args.cost_limit)
    )
    with open(out_dir / "eval.json", "w") as f:
        json.dump(results, f, indent=2)

    for mode in ("sampled", "greedy"):
        s = results[mode]
        print(
            f"{mode:<7} success {s['success_rate']:.2f} | return {s['mean_return']:7.1f} | "
            f"fuel {s['mean_fuel']:6.1f} | crash {s['crash_rate']:.2f}"
        )


if __name__ == "__main__":
    main()
