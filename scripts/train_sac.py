"""Train the from-scratch SAC or SAC-Lagrangian on the continuous LunarLander.

    python -m scripts.train_sac --seed 0 --capacity 100 --cutoff --wind 5
    python -m scripts.train_sac --seed 0 --capacity 100 --cutoff --wind 5 --beta 0.3
    python -m scripts.train_sac --seed 0 --capacity 100 --cutoff --lagrangian --cost-limit 70

This is the stretch goal of the proposal: the engines have a throttle and the fuel is
proportional to it (fuel_lander/envs/continuous.py). --beta trains on the reward
r - beta * fuel (fixed penalty). --lagrangian learns the multiplier for the budget
--cost-limit instead. Every evaluation runs without the penalty. Without --capacity it is
the plain LunarLander with continuous actions, and the fuel is not counted.

Writes to runs/sac_tank<capacity>_seed<seed>/, or runs/sac_lag_tank<capacity>_d<cost-limit>_
seed<seed>/ with --lagrangian, with _beta<beta>, _cutoff and _wind<level> in the name when
those are used:
    progress.csv      training curve (return, fuel per episode, alpha, lambda)
    evaluations.csv   success rate etc. about every --eval-every steps (PeriodicEval)
    model.pt          final policy
    eval.json         final policy, sampled and greedy (greedy is the mean action)
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch

from fuel_lander.agents.sac import LUNAR_LANDER_SAC_HPARAMS, SAC
from fuel_lander.agents.sac_lagrangian import SACLagrangian
from fuel_lander.envs.continuous import make_continuous_fuel_lander
from fuel_lander.envs.fuel import ENV_ID
from fuel_lander.envs.penalty import FuelPenalty
from fuel_lander.envs.wind import wind_kwargs
from fuel_lander.evaluation.episodes import evaluate
from fuel_lander.evaluation.periodic import PeriodicEval

EVAL_SEED = 10_000


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=300_000)
    parser.add_argument("--capacity", type=float, default=None, help="fuel tank size")
    parser.add_argument("--cost-limit", type=float, default=None, help="budget d")
    parser.add_argument("--beta", type=float, default=0.0, help="fixed fuel penalty")
    parser.add_argument("--lagrangian", action="store_true", help="SAC-Lagrangian")
    parser.add_argument("--lambda-lr", type=float, default=1e-4)
    parser.add_argument("--lambda-init", type=float, default=0.0)
    parser.add_argument("--cutoff", action="store_true", help="engines off when standing still")
    parser.add_argument("--wind", type=float, default=0.0, help="wind level (envs/wind.py)")
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2, help="torch threads")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)
    if (args.cutoff or args.beta > 0 or args.lagrangian) and args.capacity is None:
        parser.error("--cutoff, --beta and --lagrangian need a fuel tank, give --capacity")
    if args.lagrangian and args.cost_limit is None:
        parser.error("--lagrangian needs the budget, give --cost-limit")
    if args.lagrangian and args.beta > 0:
        parser.error("use either --beta or --lagrangian")

    # Unlike PPO, every step trains on a batch of 256 with bigger networks, so a few
    # threads do help here.
    torch.set_num_threads(args.threads)

    name = "sac"
    if args.lagrangian:
        name += "_lag"
    if args.capacity is not None:
        name += f"_tank{args.capacity:g}"
    if args.lagrangian:
        name += f"_d{args.cost_limit:g}"
    if args.beta > 0:
        name += f"_beta{args.beta:g}"
    if args.cutoff:
        name += "_cutoff"
    if args.wind > 0:
        name += f"_wind{args.wind:g}"
    out_dir = Path(args.out_dir or f"runs/{name}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_eval_env():
        if args.capacity is None:
            return gym.make(ENV_ID, continuous=True, **wind_kwargs(args.wind))
        return make_continuous_fuel_lander(
            args.capacity, cutoff=args.cutoff, **wind_kwargs(args.wind)
        )

    def make_train_env():
        env = make_eval_env()
        return FuelPenalty(env, args.beta) if args.beta > 0 else env

    hparams = dict(LUNAR_LANDER_SAC_HPARAMS)
    # a buffer for more transitions than the run collects would only take memory
    hparams["buffer_size"] = min(hparams["buffer_size"], args.total_steps)
    if args.lagrangian:
        agent = SACLagrangian(
            make_train_env,
            cost_limit=args.cost_limit,
            lambda_lr=args.lambda_lr,
            lambda_init=args.lambda_init,
            seed=args.seed,
            **hparams,
        )
    else:
        agent = SAC(make_train_env, seed=args.seed, **hparams)
    evals = PeriodicEval(
        make_eval_env,
        out_dir / "evaluations.csv",
        eval_every=args.eval_every,
        cost_limit=args.cost_limit,
    )
    agent.learn(args.total_steps, log_path=out_dir / "progress.csv", callback=evals)
    evals.finish(agent)
    agent.save(out_dir / "model.pt")

    results = {
        "algo": "sac_lagrangian" if args.lagrangian else "sac",
        "capacity": args.capacity,
        "cost_limit": args.cost_limit,
        "beta": args.beta,
        "final_lambda": agent.lam if args.lagrangian else None,
        "lambda_lr": args.lambda_lr if args.lagrangian else None,
        "cutoff": args.cutoff,
        "wind": args.wind,
        "total_steps": args.total_steps,
        "seed": args.seed,
    }
    results.update(
        evaluate(agent.predict, make_eval_env, args.eval_episodes, EVAL_SEED, args.cost_limit)
    )
    with open(out_dir / "eval.json", "w") as f:
        json.dump(results, f, indent=2)

    if args.lagrangian:
        print(f"final lambda {agent.lam:.3f}")
    for mode in ("sampled", "greedy"):
        s = results[mode]
        print(
            f"{mode:<7} success {s['success_rate']:.2f} | return {s['mean_return']:7.1f} | "
            f"fuel {s['mean_fuel']:6.1f} | crash {s['crash_rate']:.2f}"
        )


if __name__ == "__main__":
    main()
