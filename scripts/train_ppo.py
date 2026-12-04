"""Train the from-scratch PPO on LunarLander-v3.

    python -m scripts.train_ppo --seed 0 --total-steps 1000000
    python -m scripts.train_ppo --seed 0 --capacity 260      # with a fuel tank
    python -m scripts.train_ppo --seed 0 --capacity 100 --shield
    python -m scripts.train_ppo --seed 0 --capacity 100 --cutoff --wind 5

With --shield the fuel-reserve shield is on, --cutoff turns the engines off while the
lander stands still and --wind sets the wind level (fuel_lander/envs/wind.py). All three
apply to training and to every evaluation.

    python -m scripts.train_ppo --seed 0 --capacity 100 --wind 5 --random-wind 0 5 --widen-to 15
    python -m scripts.train_ppo --seed 0 --capacity 100 --no-fuel-obs

--random-wind trains on a wind level drawn from the range for every episode (domain
randomization). With --widen-to the upper end grows to that value during the first
--widen-steps steps (default: half of the run). Evaluations stay at the fixed --wind.
--no-fuel-obs leaves the fuel fraction out of the observation (ablation).

Writes to runs/ppo_seed<seed>/, or to runs/ppo_tank<capacity>_seed<seed>/ when a tank
is used, with _shield, _nofuelobs, _cutoff, _rwind<range> and _wind<level> in the name
when those are used:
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
from fuel_lander.envs.shield import MARGIN, make_shielded_lander
from fuel_lander.envs.wind import RandomWind, wind_kwargs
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
    parser.add_argument("--shield-margin", type=float, default=MARGIN)
    parser.add_argument("--cutoff", action="store_true", help="engines off when standing still")
    parser.add_argument("--wind", type=float, default=0.0, help="wind level (envs/wind.py)")
    parser.add_argument(
        "--random-wind",
        type=float,
        nargs=2,
        default=None,
        metavar=("LOW", "HIGH"),
        help="train on a new wind level every episode",
    )
    parser.add_argument("--widen-to", type=float, default=None, help="HIGH grows to this value")
    parser.add_argument("--widen-steps", type=int, default=None, help="default: half the run")
    parser.add_argument("--no-fuel-obs", action="store_true", help="observation without the fuel")
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)
    if (args.shield or args.cutoff or args.no_fuel_obs) and args.capacity is None:
        parser.error("--shield, --cutoff and --no-fuel-obs need a fuel tank, give --capacity")
    if args.random_wind is None and (args.widen_to is not None or args.widen_steps is not None):
        parser.error("--widen-to and --widen-steps need --random-wind")

    # the networks are tiny, more threads only add overhead
    torch.set_num_threads(1)

    widen_steps = None
    if args.widen_to is not None:
        widen_steps = args.widen_steps or args.total_steps // 2

    name = "ppo"
    if args.capacity is not None:
        name += f"_tank{args.capacity:g}"
    if args.shield:
        name += "_shield"
    if args.no_fuel_obs:
        name += "_nofuelobs"
    if args.cutoff:
        name += "_cutoff"
    if args.random_wind is not None:
        name += "_rwind{:g}-{:g}".format(*args.random_wind)
        if args.widen_to is not None:
            name += f"to{args.widen_to:g}"
    if args.wind > 0:
        name += f"_wind{args.wind:g}"
    out_dir = Path(args.out_dir or f"runs/{name}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_lander(**wind):
        if args.capacity is None:
            return gym.make(ENV_ID, **wind)
        env_kwargs = dict(cutoff=args.cutoff, observe_fuel=not args.no_fuel_obs, **wind)
        if args.shield:
            return make_shielded_lander(args.capacity, margin=args.shield_margin, **env_kwargs)
        return make_fuel_lander(args.capacity, **env_kwargs)

    def make_env():
        """The env of every evaluation, with the fixed wind level."""
        return make_lander(**wind_kwargs(args.wind))

    def make_train_env():
        if args.random_wind is None:
            return make_env()
        low, high = args.random_wind
        # RandomWind counts the steps of one env, the run is split over n_envs of them
        steps = (widen_steps or 0) // args.n_envs
        return RandomWind(
            make_lander(), low, high, final_high=args.widen_to, curriculum_steps=steps
        )

    agent = PPO(make_train_env, n_envs=args.n_envs, seed=args.seed, **LUNAR_LANDER_HPARAMS)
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
        "cutoff": args.cutoff,
        "wind": args.wind,
        "random_wind": args.random_wind,
        "widen_to": args.widen_to,
        "widen_steps": widen_steps,
        "observe_fuel": args.capacity is not None and not args.no_fuel_obs,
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
