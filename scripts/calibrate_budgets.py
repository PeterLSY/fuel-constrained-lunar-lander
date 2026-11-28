"""Calibrate the tight / medium / loose fuel budgets.

    python -m scripts.calibrate_budgets
    python -m scripts.calibrate_budgets --algo dqn --wind 10
    python -m scripts.calibrate_budgets --agents "runs/sb3_ppo_cutoff_seed*" --cutoff

Loads every trained unconstrained agent in runs/sb3_<algo>_seed*/ (or --agents), measures
how much fuel it burns per episode on LunarLander-v3 (no tank), and reports each budget as
a fraction of that. The proposal sets the budgets to about 40% / 70% / 100% of what an
unconstrained PPO agent burns.

Without the engine cut-off an agent can keep firing after it has landed, so measure with
--cutoff, on agents trained with it (sb3_ppo_reference --cutoff). --wind is the wind level
of fuel_lander.envs.wind (level 10 = wind_power 10, turbulence_power 1.0). --mode picks
greedy (the default) or sampled actions.
Results go to runs/budget_calibration_<algo>[_cutoff]_<mode>_wind<level>.json.
"""

import argparse
import glob
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN, PPO

from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.envs.wind import wind_kwargs
from fuel_lander.evaluation.episodes import MODES, run_episodes
from fuel_lander.evaluation.stats import mean_ci

ENV_ID = "LunarLander-v3"
EVAL_SEED = 10_000
RUNS = Path("runs")
BUDGETS = {"tight": 100, "medium": 180, "loose": 260}
TARGET_FRACTIONS = {"tight": 0.4, "medium": 0.7, "loose": 1.0}
ALGOS = {"ppo": PPO, "dqn": DQN}
# "no tank": a tank that never runs dry, only there for the cut-off and info["fuel_used"]
NO_TANK = 1e9


def budget_table(fuels, budgets=BUDGETS):
    """For each budget: its fraction of the mean fuel, and the share of episodes that
    burned more than the budget (an unconstrained agent with that tank would run dry).
    Also suggests the budget that would hit the proposal's target fraction exactly."""
    fuels = np.asarray(fuels, dtype=float)
    mean_fuel = fuels.mean()
    return {
        name: {
            "budget": budget,
            "fraction_of_mean_fuel": float(budget / mean_fuel),
            "episodes_over_budget": float((fuels > budget).mean()),
            "target_fraction": TARGET_FRACTIONS[name],
            "suggested_budget": float(round(TARGET_FRACTIONS[name] * mean_fuel)),
        }
        for name, budget in budgets.items()
    }


def make_env(wind=0.0, cutoff=False):
    """LunarLander-v3 without a fuel limit (8-D observation), optionally with the cut-off."""
    if cutoff:
        return make_fuel_lander(NO_TANK, observe_fuel=False, cutoff=True, **wind_kwargs(wind))
    return gym.make(ENV_ID, **wind_kwargs(wind))


def default_out(algo, mode, wind, cutoff):
    tag = "_cutoff" if cutoff else ""
    return RUNS / f"budget_calibration_{algo}{tag}_{mode}_wind{wind:g}.json"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(ALGOS), default="ppo")
    parser.add_argument("--agents", type=str, default=None, help="default: runs/sb3_<algo>_seed*")
    parser.add_argument("--cutoff", action="store_true", help="engines off when standing still")
    parser.add_argument("--wind", type=float, default=0.0, help="wind level, 0-20")
    parser.add_argument("--mode", choices=list(MODES), default="greedy")
    parser.add_argument("--episodes", type=int, default=100, help="test episodes per seed")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="seed of the first episode")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args(argv)

    pattern = args.agents or str(RUNS / f"sb3_{args.algo}_seed*")
    run_dirs = [Path(d) for d in sorted(glob.glob(pattern))]
    run_dirs = [d for d in run_dirs if (d / "model.zip").exists()]
    if not run_dirs:
        raise SystemExit(f"no trained models in {pattern}/model.zip")
    deterministic = MODES[args.mode]

    per_seed, all_fuels = {}, []
    for d in run_dirs:
        model = ALGOS[args.algo].load(d / "model.zip", device="cpu")

        def act(obs, model=model):
            action, _ = model.predict(obs, deterministic=deterministic)
            return int(action)

        # sampled actions use torch's generator, reset it so every agent is reproducible
        torch.manual_seed(args.seed)
        stats = run_episodes(act, make_env(args.wind, args.cutoff), args.episodes, args.seed)
        per_seed[d.name] = {
            "mean_fuel": float(stats["fuel"].mean()),
            "success_rate": float(stats["success"].mean()),
            "mean_return": float(stats["return"].mean()),
        }
        all_fuels.extend(stats["fuel"].tolist())
        print(
            f"{d.name:<22} fuel {per_seed[d.name]['mean_fuel']:6.1f} | "
            f"success {per_seed[d.name]['success_rate']:.2f}"
        )

    fuel_mean, fuel_ci = mean_ci([s["mean_fuel"] for s in per_seed.values()])
    success_mean, success_ci = mean_ci([s["success_rate"] for s in per_seed.values()])
    fuels = np.array(all_fuels)
    table = budget_table(fuels)

    cutoff = ", cut-off" if args.cutoff else ""
    print(
        f"\n{len(run_dirs)} seeds x {args.episodes} episodes, {args.mode}, "
        f"wind level {args.wind:g}{cutoff}"
    )
    print(f"mean fuel    {fuel_mean:6.1f} +- {fuel_ci:.1f}  (95% CI over seeds)")
    print(f"success rate {success_mean:6.2f} +- {success_ci:.2f}")
    print(
        f"fuel per episode: median {np.median(fuels):.1f}, "
        f"5-95th percentile {np.percentile(fuels, 5):.1f}-{np.percentile(fuels, 95):.1f}\n"
    )
    print(f"{'budget':<8}{'units':>6}{'% of mean':>11}{'target':>8}{'eps over':>10}{'suggest':>9}")
    for name, row in table.items():
        print(
            f"{name:<8}{row['budget']:>6}{row['fraction_of_mean_fuel']:>10.0%}"
            f"{row['target_fraction']:>8.0%}{row['episodes_over_budget']:>10.0%}"
            f"{row['suggested_budget']:>9.0f}"
        )

    out = Path(args.out or default_out(args.algo, args.mode, args.wind, args.cutoff))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(
            {
                "algo": args.algo,
                "agents": pattern,
                "cutoff": args.cutoff,
                "wind_level": args.wind,
                "mode": args.mode,
                "episodes_per_seed": args.episodes,
                "per_seed": per_seed,
                "mean_fuel": fuel_mean,
                "mean_fuel_ci95": fuel_ci,
                "success_rate": success_mean,
                "success_rate_ci95": success_ci,
                "fuel_percentiles": {
                    p: float(np.percentile(fuels, p)) for p in (5, 25, 50, 75, 95)
                },
                "budgets": table,
            },
            f,
            indent=2,
        )
    print(f"\nsaved {out}")
    return out


if __name__ == "__main__":
    main()
