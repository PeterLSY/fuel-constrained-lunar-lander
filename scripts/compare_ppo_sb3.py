"""Compare the from-scratch PPO with the SB3 reference.

    python -m scripts.compare_ppo_sb3

Reads runs/ppo_seed*/ and runs/sb3_ppo_seed*/, prints the evaluation results
and saves the learning curves to runs/ppo_vs_sb3.png.
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path("runs")
GROUPS = {"ours": "ppo_seed*", "SB3": "sb3_ppo_seed*"}


def load_curve(path):
    steps, returns = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            steps.append(int(row["steps"]))
            returns.append(float(row["mean_return"]))
    return np.array(steps), np.array(returns)


def load_eval(path):
    with open(path) as f:
        data = json.load(f)
    # train_ppo saves a sampled and a greedy result, the SB3 reference only a greedy one
    return data.get("greedy", data)


def main():
    fig, ax = plt.subplots(figsize=(7, 4))

    for label, pattern in GROUPS.items():
        run_dirs = sorted(RUNS.glob(pattern))
        if not run_dirs:
            print(f"no runs found for {label}")
            continue

        print(f"\n{label}")
        evals = [load_eval(d / "eval.json") for d in run_dirs]
        for d, e in zip(run_dirs, evals):
            print(
                f"  {d.name:<16} return {e['mean_return']:7.1f} | "
                f"success {e['success_rate']:.2f} | fuel {e['mean_fuel']:6.1f}"
            )
        for key in ["mean_return", "success_rate", "mean_fuel"]:
            values = np.array([e[key] for e in evals])
            print(f"  {key:<13} {values.mean():8.2f} +- {values.std():.2f}")

        curves = [load_curve(d / "progress.csv") for d in run_dirs]
        steps = curves[0][0]
        returns = np.stack([c[1] for c in curves])
        mean, std = returns.mean(axis=0), returns.std(axis=0)
        ax.plot(steps, mean, label=f"{label} ({len(run_dirs)} seeds)")
        ax.fill_between(steps, mean - std, mean + std, alpha=0.2)

    ax.axhline(200, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("environment steps")
    ax.set_ylabel("mean return (last 100 training episodes)")
    ax.set_title("PPO on LunarLander-v3")
    ax.legend(loc="lower right")
    fig.tight_layout()

    out = RUNS / "ppo_vs_sb3.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
