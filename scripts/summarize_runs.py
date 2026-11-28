"""Summarize trained runs: one row per group of seeds, mean +- 95% CI over seeds.

    python -m scripts.summarize_runs "runs/sb3_ppo_beta0.3_seed*" "runs/ppo_lag_tank260_d70_seed*"
    python -m scripts.summarize_runs "lag 70=runs/ppo_lag_tank260_d70_seed*" --cost-limit 70 --plot

Each argument is a glob pattern (quote it on Windows), optionally prefixed with a label
and "=". Every run directory needs an eval.json. Formats that are understood:

- {"sampled": {...}, "greedy": {...}} from train_ppo_lagrangian and the SB3 scripts that
  use fuel_lander.evaluation.episodes.evaluate,
- a single summary (older scripts, evaluated greedily), used for --mode greedy only.

With --model best the "best" section is used instead (the best checkpoint during training,
written by train_sb3_penalty). Runs without one are skipped.

Violation rates are computed at --cost-limit from the per-episode fuel when eval.json has
it, otherwise taken from eval.json if it was evaluated at the same budget. Steps to 70%
success come from evaluations.csv (written by EvalLogger) where it exists.
Writes runs/summary.json, and runs/summary_curves.png with --plot.
"""

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np

from fuel_lander.evaluation.stats import mean_ci, read_evaluations, steps_to_success

# (key, column header, format of the mean, format of the CI)
COLUMNS = [
    ("success_rate", "success", "{:.0%}", "{:.0%}"),
    ("mean_return", "return", "{:.0f}", "{:.0f}"),
    ("mean_fuel", "fuel", "{:.1f}", "{:.1f}"),
    ("violation_rate", "violation", "{:.0%}", "{:.0%}"),
    ("crash_rate", "crash", "{:.0%}", "{:.0%}"),
    ("dry_crash_rate", "dry crash", "{:.0%}", "{:.0%}"),
]


def parse_group(arg):
    """'label=pattern' or 'pattern' -> (label, pattern). The default label is the
    pattern's last part without the seed suffix."""
    if "=" in arg:
        label, pattern = arg.split("=", 1)
        return label.strip(), pattern
    label = re.sub(r"_seed\*?$", "", Path(arg).name)
    return label, arg


def eval_section(data, mode, model="final"):
    """The summary for this evaluation mode, or None if the run was not evaluated that way."""
    if model == "best":
        data = data.get("best", {})
    if mode in data:
        return data[mode]
    if mode == "greedy" and "mean_return" in data:
        return data
    return None


def violation_rate(section, cost_limit):
    if cost_limit is None:
        return section.get("violation_rate", float("nan"))
    episodes = section.get("episodes")
    if episodes and "fuel" in episodes:
        return float((np.asarray(episodes["fuel"]) > cost_limit).mean())
    if section.get("cost_limit") == cost_limit:
        return section["violation_rate"]
    return float("nan")


def run_metrics(run_dir, mode, cost_limit=None, threshold=0.7, model="final"):
    """Metrics of one run as a dict of floats (nan where they are not available)."""
    run_dir = Path(run_dir)
    with open(run_dir / "eval.json") as f:
        section = eval_section(json.load(f), mode, model)
    if section is None:
        return None
    metrics = {key: float(section.get(key, float("nan"))) for key, *_ in COLUMNS}
    metrics["violation_rate"] = float(violation_rate(section, cost_limit))

    metrics["steps_to_success"] = float("nan")
    evaluations = run_dir / "evaluations.csv"
    if evaluations.exists():
        rows = read_evaluations(evaluations)
        if rows:
            metrics["steps_to_success"] = steps_to_success(
                rows["steps"], rows["success_rate"], threshold
            )
    return metrics


def summarize_group(run_dirs, mode, cost_limit=None, threshold=0.7, model="final"):
    """Per-seed metrics and their mean and CI for one group of runs."""
    per_run = {}
    for d in run_dirs:
        metrics = run_metrics(d, mode, cost_limit, threshold, model)
        if metrics is not None:
            per_run[Path(d).name] = metrics
    keys = [key for key, *_ in COLUMNS] + ["steps_to_success"]
    summary = {}
    for key in keys:
        values = [m[key] for m in per_run.values()]
        mean, ci = mean_ci(values)
        summary[key] = {"mean": mean, "ci95": ci, "n": int(np.sum(~np.isnan(values)))}
    return {"runs": per_run, "summary": summary}


def format_cell(stat, mean_fmt, ci_fmt):
    if np.isnan(stat["mean"]):
        return "-"
    cell = mean_fmt.format(stat["mean"])
    if not np.isnan(stat["ci95"]):
        cell += " +- " + ci_fmt.format(stat["ci95"])
    return cell


def format_steps(stat, n_runs):
    if stat["n"] == 0:
        return "-"
    cell = f"{stat['mean'] / 1e6:.2f}M"
    if not np.isnan(stat["ci95"]):
        cell += f" +- {stat['ci95'] / 1e6:.2f}M"
    if stat["n"] < n_runs:
        cell += f" ({stat['n']}/{n_runs})"
    return cell


def load_curve(path, key):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    steps = np.array([float(r["steps"]) for r in rows])
    values = np.array([float(r[key]) for r in rows])
    return steps, values


def plot_curves(groups, out):
    """Mean training return and evaluation success over seeds, one line per group."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [
        (axes[0], "progress.csv", "mean_return", "mean return (last 100 training episodes)"),
        (axes[1], "evaluations.csv", "success_rate", "success rate (evaluation during training)"),
    ]
    for ax, filename, key, ylabel in panels:
        for label, run_dirs in groups.items():
            curves = [
                load_curve(Path(d) / filename, key)
                for d in run_dirs
                if (Path(d) / filename).exists()
            ]
            curves = [c for c in curves if len(c[0])]
            if not curves:
                continue
            # seeds of one group log at the same steps, cut to the shortest run
            n = min(len(c[0]) for c in curves)
            steps = curves[0][0][:n]
            values = np.stack([c[1][:n] for c in curves])
            mean = np.nanmean(values, axis=0)
            ax.plot(steps, mean, label=f"{label} ({len(curves)})")
            if len(curves) > 1:
                std = np.nanstd(values, axis=0)
                ax.fill_between(steps, mean - std, mean + std, alpha=0.2)
        ax.set_xlabel("environment steps")
        ax.set_ylabel(ylabel)
    axes[1].axhline(0.7, color="gray", linestyle="--", linewidth=1)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", help="[label=]glob pattern of run directories")
    parser.add_argument("--mode", choices=["sampled", "greedy"], default="sampled")
    parser.add_argument("--model", choices=["final", "best"], default="final")
    parser.add_argument("--cost-limit", type=float, default=None, help="budget d")
    parser.add_argument("--threshold", type=float, default=0.7, help="success for sample eff.")
    parser.add_argument("--out", type=str, default="runs/summary.json")
    parser.add_argument("--plot", action="store_true", help="also save learning curves")
    args = parser.parse_args()

    groups = {}
    for arg in args.groups:
        label, pattern = parse_group(arg)
        run_dirs = [d for d in sorted(glob.glob(pattern)) if (Path(d) / "eval.json").exists()]
        if not run_dirs:
            print(f"no runs with an eval.json for {pattern}")
            continue
        groups[label] = run_dirs
    if not groups:
        raise SystemExit("nothing to summarize")

    budget = "" if args.cost_limit is None else f", violation at d = {args.cost_limit:g}"
    print(f"{args.model} model, {args.mode} policy, mean +- 95% CI over seeds{budget}\n")
    header = ["group", "seeds"] + [h for _, h, *_ in COLUMNS]
    header.append(f"steps to {args.threshold:.0%}")
    rows = [header]

    results = {}
    for label, run_dirs in groups.items():
        result = summarize_group(run_dirs, args.mode, args.cost_limit, args.threshold, args.model)
        results[label] = result
        n_runs = len(result["runs"])
        stats = result["summary"]
        row = [label, str(n_runs)]
        row += [format_cell(stats[key], m, c) for key, _, m, c in COLUMNS]
        row.append(format_steps(stats["steps_to_success"], n_runs))
        rows.append(row)

    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for i, row in enumerate(rows):
        print(
            "  ".join(
                cell.ljust(w) if j == 0 else cell.rjust(w)
                for j, (cell, w) in enumerate(zip(row, widths))
            )
        )
        if i == 0:
            print("  ".join("-" * w for w in widths))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(
            {
                "mode": args.mode,
                "model": args.model,
                "cost_limit": args.cost_limit,
                "threshold": args.threshold,
                "groups": results,
            },
            f,
            indent=2,
        )
    print(f"\nsaved {out}")
    if args.plot:
        print(f"saved {plot_curves(groups, out.with_name('summary_curves.png'))}")


if __name__ == "__main__":
    main()
