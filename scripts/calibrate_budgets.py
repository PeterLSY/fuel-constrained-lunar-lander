"""Calibrate the tight / medium / loose fuel budgets.

    python -m scripts.calibrate_budgets
    python -m scripts.calibrate_budgets --algo dqn --wind-power 10

Loads every trained unconstrained agent in runs/sb3_<algo>_seed*/, measures how much
fuel it burns per episode on LunarLander-v3 (no tank), and reports each budget as a
fraction of that. The proposal sets the budgets to about 40% / 70% / 100% of what an
unconstrained PPO agent burns. Results go to runs/budget_calibration_<algo>.json.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN, PPO

from fuel_lander.evaluation.episodes import run_episodes

ENV_ID = "LunarLander-v3"
EVAL_SEED = 10_000
RUNS = Path("runs")
BUDGETS = {"tight": 100, "medium": 180, "loose": 260}
TARGET_FRACTIONS = {"tight": 0.4, "medium": 0.7, "loose": 1.0}
ALGOS = {"ppo": PPO, "dqn": DQN}

# two-sided 95% t critical values by degrees of freedom; 1.96 beyond the table
T_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
}


def mean_ci(values):
    """Mean and half-width of the 95% confidence interval (t distribution)."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        return float(values.mean()), float("nan")
    half = T_95.get(n - 1, 1.96) * values.std(ddof=1) / np.sqrt(n)
    return float(values.mean()), float(half)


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


def make_env(wind_power):
    if wind_power > 0:
        return gym.make(ENV_ID, enable_wind=True, wind_power=wind_power, turbulence_power=1.0)
    return gym.make(ENV_ID)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(ALGOS), default="ppo")
    parser.add_argument("--episodes", type=int, default=100, help="test episodes per seed")
    parser.add_argument("--wind-power", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="seed of the first episode")
    args = parser.parse_args()

    run_dirs = sorted(RUNS.glob(f"sb3_{args.algo}_seed*"))
    run_dirs = [d for d in run_dirs if (d / "model.zip").exists()]
    if not run_dirs:
        raise SystemExit(f"no trained models in {RUNS}/sb3_{args.algo}_seed*/model.zip")

    per_seed, all_fuels = {}, []
    for d in run_dirs:
        model = ALGOS[args.algo].load(d / "model.zip", device="cpu")

        def act(obs, model=model):
            action, _ = model.predict(obs, deterministic=True)
            return int(action)

        stats = run_episodes(act, make_env(args.wind_power), args.episodes, seed=args.seed)
        per_seed[d.name] = {
            "mean_fuel": float(stats["fuel"].mean()),
            "success_rate": float(stats["success"].mean()),
            "mean_return": float(stats["return"].mean()),
        }
        all_fuels.extend(stats["fuel"].tolist())
        print(
            f"{d.name:<18} fuel {per_seed[d.name]['mean_fuel']:6.1f} | "
            f"success {per_seed[d.name]['success_rate']:.2f}"
        )

    fuel_mean, fuel_ci = mean_ci([s["mean_fuel"] for s in per_seed.values()])
    success_mean, success_ci = mean_ci([s["success_rate"] for s in per_seed.values()])
    fuels = np.array(all_fuels)
    table = budget_table(fuels)

    print(f"\n{len(run_dirs)} seeds x {args.episodes} episodes, wind {args.wind_power}")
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

    out = RUNS / f"budget_calibration_{args.algo}.json"
    with open(out, "w") as f:
        json.dump(
            {
                "algo": args.algo,
                "wind_power": args.wind_power,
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


if __name__ == "__main__":
    main()
