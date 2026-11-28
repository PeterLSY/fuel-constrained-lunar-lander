"""Plot return, fuel and lambda during training, one line per run.

    python -m scripts.plot_lagrangian "runs/ppo_lag_tank260_d120_seed*" --cost-limit 120

Arguments are run directories or glob patterns (quote them on Windows). Plain PPO
runs can be included as well, their lambda is drawn as 0. Saves
runs/lagrangian_curves.png unless --out is given.
"""

import argparse
import csv
import glob
from pathlib import Path

import matplotlib.pyplot as plt

PANELS = [
    ("mean_return", "mean return (last 100 episodes)"),
    ("mean_cost", "mean fuel per episode"),
    ("lambda", "lambda"),
]


def load_progress(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    data = {"steps": [int(r["steps"]) for r in rows]}
    for key, _ in PANELS:
        data[key] = [float(r.get(key, 0.0)) for r in rows]
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="run directories or glob patterns")
    parser.add_argument("--cost-limit", type=float, default=None, help="draw the budget")
    parser.add_argument("--out", type=str, default="runs/lagrangian_curves.png")
    args = parser.parse_args()

    run_dirs = []
    for pattern in args.runs:
        run_dirs += sorted(glob.glob(pattern))
    if not run_dirs:
        raise SystemExit("no run directories found")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for run_dir in run_dirs:
        data = load_progress(Path(run_dir) / "progress.csv")
        for ax, (key, _) in zip(axes, PANELS):
            ax.plot(data["steps"], data[key], label=Path(run_dir).name)

    for ax, (_, title) in zip(axes, PANELS):
        ax.set_title(title)
        ax.set_xlabel("environment steps")
    if args.cost_limit is not None:
        axes[1].axhline(args.cost_limit, color="gray", linestyle="--", linewidth=1)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
