"""Train SB3's PPO with the same settings as our from-scratch PPO.

    python -m scripts.sb3_ppo_reference --seed 0 --total-steps 1000000
    python -m scripts.sb3_ppo_reference --seed 0 --cutoff     # for the budget calibration

A reference to check fuel_lander.agents.ppo against, and the unconstrained agent the
budgets are calibrated on. There is no fuel limit. --cutoff turns the engines off while
the lander stands still (the same rule as the tank env, with a tank that never runs dry)
and --wind sets a fixed wind level.

Writes to runs/sb3_ppo[_cutoff][_wind<level>]_seed<seed>/: progress.csv, model.zip and
eval.json (final model, sampled and greedy).
"""

import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from fuel_lander.agents.ppo import LUNAR_LANDER_HPARAMS
from fuel_lander.evaluation.callbacks import MONITOR_KWARGS, ProgressLogger
from fuel_lander.evaluation.episodes import evaluate, sb3_act
from scripts.calibrate_budgets import make_env

EVAL_SEED = 10_000


def run_name(seed, cutoff=False, wind=0.0):
    """Name of the run directory, e.g. sb3_ppo_cutoff_seed0."""
    name = "sb3_ppo"
    if cutoff:
        name += "_cutoff"
    if wind:
        name += f"_wind{wind:g}"
    return f"{name}_seed{seed}"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--cutoff", action="store_true", help="engines off when standing still")
    parser.add_argument("--wind", type=float, default=0.0, help="wind level, 0-20")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)

    torch.set_num_threads(1)

    out_dir = Path(args.out_dir or f"runs/{run_name(args.seed, args.cutoff, args.wind)}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_train_env():
        return make_env(args.wind, args.cutoff)

    # only the env with the cut-off has info["fuel_used"] for the Monitor
    env = make_vec_env(
        make_train_env,
        n_envs=args.n_envs,
        seed=args.seed,
        monitor_kwargs=MONITOR_KWARGS if args.cutoff else None,
    )
    model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", **LUNAR_LANDER_HPARAMS)
    model.learn(args.total_steps, callback=ProgressLogger(out_dir / "progress.csv"))
    model.save(out_dir / "model")

    results = {
        "algo": "ppo",
        "cutoff": args.cutoff,
        "wind": args.wind,
        "total_steps": args.total_steps,
        "seed": args.seed,
    }
    results.update(evaluate(sb3_act(model), make_train_env, args.eval_episodes, EVAL_SEED))
    with open(out_dir / "eval.json", "w") as f:
        json.dump(results, f, indent=2)
    for mode in ("sampled", "greedy"):
        s = results[mode]
        print(
            f"{mode:<7} success {s['success_rate']:.2f} | return {s['mean_return']:7.1f} | "
            f"fuel {s['mean_fuel']:6.1f}"
        )


if __name__ == "__main__":
    main()
