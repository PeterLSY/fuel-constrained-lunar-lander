"""Test saved PPO models again on new episodes.

    python -m scripts.evaluate_models "models/ppo_lag_tank100_d70_cutoff_wind5_seed*"
    python -m scripts.evaluate_models "models/ppo_tank100_cutoff_wind5_seed*" --episodes 200

Arguments are glob patterns of run directories (quote them on Windows) with the model.pt
and eval.json of train_ppo or train_ppo_lagrangian. Each pattern is one group of agents.
The tank, cut-off, wind, shield, budget and observation are read from the eval.json, so
every agent is tested in the setting it was trained in. Nothing is trained here.

The default is 1000 episodes from seed 30000 on. These are other episodes than the 100 of
eval.json (seeds 10000+) and the 20 of the evaluations during training (seeds 20000+).
Prints the mean +- 95% CI over the agents of a group. Results go to runs/model_eval.json
unless --out is given.
"""

import argparse
import glob
import json
from pathlib import Path

import gymnasium as gym
import torch

from fuel_lander.agents.ppo import load_actor_critic
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.envs.shield import MARGIN, make_shielded_lander
from fuel_lander.envs.wind import wind_kwargs
from fuel_lander.evaluation.episodes import evaluate
from fuel_lander.evaluation.stats import mean_ci

ENV_ID = "LunarLander-v3"
EVAL_SEED = 30_000
METRICS = ["success_rate", "mean_fuel", "violation_rate", "crash_rate", "dry_crash_rate"]


def env_maker(settings):
    """make_env() for the setting a run was trained in, from its eval.json."""
    wind = wind_kwargs(settings.get("wind", 0.0))
    capacity = settings.get("capacity")
    if capacity is None:
        return lambda: gym.make(ENV_ID, **wind)
    kwargs = dict(
        cutoff=settings.get("cutoff", False),
        # runs from before the option have no entry, they all saw the fuel
        observe_fuel=settings.get("observe_fuel", True),
        **wind,
    )
    if settings.get("shield"):
        margin = settings.get("shield_margin") or MARGIN
        return lambda: make_shielded_lander(capacity, margin=margin, **kwargs)
    return lambda: make_fuel_lander(capacity, **kwargs)


def make_policy(net):
    def act(obs, deterministic):
        with torch.no_grad():
            dist = net.dist(torch.as_tensor(obs, dtype=torch.float32))
        if deterministic:
            return int(dist.logits.argmax())
        return int(dist.sample())

    return act


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", help="glob patterns of run directories")
    parser.add_argument("--episodes", type=int, default=1000, help="test episodes per agent")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="seed of the first episode")
    parser.add_argument("--cost-limit", type=float, default=None, help="default: of the run")
    parser.add_argument("--out", type=str, default="runs/model_eval.json")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)

    groups = {}
    for pattern in args.groups:
        run_dirs = [d for d in sorted(glob.glob(pattern)) if (Path(d) / "model.pt").exists()]
        if not run_dirs:
            raise SystemExit(f"no run directories with a model.pt found for {pattern}")
        print(f"{pattern}: {len(run_dirs)} agents x {args.episodes} episodes from seed {args.seed}")

        runs = {}
        for run_dir in run_dirs:
            with open(Path(run_dir) / "eval.json") as f:
                settings = json.load(f)
            cost_limit = args.cost_limit
            if cost_limit is None:
                cost_limit = settings.get("cost_limit")
            net = load_actor_critic(Path(run_dir) / "model.pt")
            runs[Path(run_dir).as_posix()] = evaluate(
                make_policy(net), env_maker(settings), args.episodes, args.seed, cost_limit
            )
        groups[pattern] = runs

        for mode in ("sampled", "greedy"):
            mean, half = {}, {}
            for key in METRICS:
                # no violation rate without a budget
                values = [run[mode].get(key, float("nan")) for run in runs.values()]
                mean[key], half[key] = mean_ci(values)
            print(
                f"  {mode:<7} success {mean['success_rate']:.1%} +- {half['success_rate']:.1%} | "
                f"fuel {mean['mean_fuel']:.1f} +- {half['mean_fuel']:.1f} | "
                f"over d {mean['violation_rate']:.1%} | crash {mean['crash_rate']:.1%} | "
                f"out-of-fuel crash {mean['dry_crash_rate']:.1%}"
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"episodes_per_agent": args.episodes, "seed": args.seed, "groups": groups}, f)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
