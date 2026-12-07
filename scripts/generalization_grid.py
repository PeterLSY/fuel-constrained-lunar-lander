"""Generalization grid: every trained model on 3 tanks x 5 wind levels.

    python -m scripts.generalization_grid                  # evaluate what is missing, then plot
    python -m scripts.generalization_grid --plot-only      # only the summary and the heat maps
    python -m scripts.generalization_grid --models "models/ppo_lag_*_seed*" --episodes 20

Every model in models/ was trained at the main setting (tank 100, cut-off, wind level 5).
Here each one flies --episodes episodes in every cell of tanks 80 / 100 / 120 x wind levels
0 / 5 / 10 / 15 / 20, with the cut-off on and sampled actions (DQN greedy, as in every DQN
result). The episodes start from the same seeds (10_000+) as the models' own evaluation, so
the tank 100 / wind 5 cell repeats it. Shield models fly with their shield and the margin
from their eval.json, SAC models on the continuous lander, and models trained without the
fuel in the observation fly without it.

Writes runs/grid/<model>.json for every model (an interrupted run continues where it
stopped), runs/grid/summary.json with the mean +- 95% CI over seeds of every agent and
cell, and the heat maps to docs/figures/.
"""

import argparse
import glob
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from fuel_lander.envs.continuous import make_continuous_fuel_lander
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.envs.shield import make_shielded_lander
from fuel_lander.envs.wind import wind_kwargs
from fuel_lander.evaluation.episodes import run_episodes, summarize
from fuel_lander.evaluation.stats import mean_ci
from scripts.demo import MODEL_FILES, make_policy

TANKS = (80, 100, 120)
WINDS = (0, 5, 10, 15, 20)
COST_LIMIT = 70
EVAL_SEED = 10_000
# the setting every model was trained at, outlined in the heat maps
TRAIN_TANK, TRAIN_WIND = 100, 5
METRICS = (
    "success_rate",
    "mean_return",
    "mean_fuel",
    "crash_rate",
    "dry_crash_rate",
    "violation_rate",
)

# (label, agent) for the heat maps; agent is the model directory without _seed<k>
MAIN_AGENTS = [
    ("PPO", "ppo_tank100_cutoff_wind5"),
    ("PPO + shield", "ppo_tank100_shield_cutoff_wind5"),
    ("PPO + penalty (beta 1)", "sb3_ppo_beta1_tank100_cutoff_wind5"),
    ("PPO-Lagrangian", "ppo_lag_tank100_d70_cutoff_wind5"),
    ("PPO-Lagrangian + shield", "ppo_lag_tank100_d70_shield_cutoff_wind5"),
    ("PPO + penalty (beta 2)", "sb3_ppo_beta2_tank100_cutoff_wind5"),
    ("SAC", "sac_tank100_cutoff_wind5"),
    ("SAC-Lagrangian", "sac_lag_tank100_d70_cutoff_wind5"),
    ("DQN + penalty (beta 0.1), greedy", "sb3_dqn_beta0.1_tank100_cutoff_wind5"),
]
RANDOM_WIND_AGENTS = [
    ("PPO, trained at wind 5", "ppo_tank100_cutoff_wind5"),
    ("PPO, random wind in training", "ppo_tank100_cutoff_rwind0-5to15_wind5"),
    ("PPO-Lagrangian, trained at wind 5", "ppo_lag_tank100_d70_cutoff_wind5"),
    ("PPO-Lagrangian, random wind in training", "ppo_lag_tank100_d70_cutoff_rwind0-5to15_wind5"),
]
# file name: agents, metric
FIGURES = {
    "grid_success.png": (MAIN_AGENTS, "success_rate"),
    "grid_fuel.png": (MAIN_AGENTS, "mean_fuel"),
    "grid_dry_crash.png": (MAIN_AGENTS, "dry_crash_rate"),
    "grid_random_wind.png": (RANDOM_WIND_AGENTS, "success_rate"),
}
# metric: name, color scale from, to, format of a cell
METRIC_STYLE = {
    "success_rate": ("success rate", 0.0, 1.0, "{:.0%}"),
    "mean_fuel": ("mean fuel used", 0.0, 120.0, "{:.0f}"),
    "dry_crash_rate": ("out-of-fuel crash rate", 0.0, 1.0, "{:.0%}"),
}
# one hue, light to dark (sequential blue of the dataviz reference palette)
SEQUENTIAL_BLUE = [
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
]  # fmt: skip
TEXT_DARK = "#1a1a1a"
TEXT_LIGHT = "#ffffff"


def kind_of(name):
    """Kind of model from its directory name: sac, sb3_ppo, sb3_dqn, or our ppo."""
    for prefix in ("sb3_ppo", "sb3_dqn", "sac"):
        if name.startswith(prefix):
            return prefix
    return "ppo"


def agent_name(run_dir):
    """The model directory without _seed<k>: all seeds of one agent share it."""
    return re.sub(r"_seed\d+$", "", Path(run_dir).name)


def cell_key(tank, wind):
    return f"tank{tank:g}_wind{wind:g}"


def make_env(kind, tank, wind, shield_margin=None, observe_fuel=True):
    """The env of one grid cell for a kind of model, with the cut-off on."""
    kwargs = dict(cutoff=True, observe_fuel=observe_fuel, **wind_kwargs(wind))
    if kind == "sac":
        return make_continuous_fuel_lander(tank, **kwargs)
    if shield_margin is not None:
        return make_shielded_lander(tank, margin=shield_margin, **kwargs)
    return make_fuel_lander(tank, **kwargs)


def load_model(run_dir):
    """act(obs) -> action (sampled, DQN greedy), the kind, the shield margin or None, and
    whether the model was trained with the fuel in its observation."""
    run_dir = Path(run_dir)
    kind = kind_of(run_dir.name)
    with open(run_dir / "eval.json") as f:
        config = json.load(f)
    margin = config.get("shield_margin") if config.get("shield") else None
    # runs from before the option have no entry, they all saw the fuel
    observe_fuel = config.get("observe_fuel", True)
    policy = make_policy(kind, run_dir / MODEL_FILES[kind])
    return (lambda obs: policy(obs, False)), kind, margin, observe_fuel


def evaluate_model(run_dir, tanks=TANKS, winds=WINDS, n_episodes=100, seed=EVAL_SEED):
    """Fly one model in every cell. Returns its summary per cell and the per-episode fuel."""
    torch.set_num_threads(1)
    act, kind, margin, observe_fuel = load_model(run_dir)
    cells = {}
    for tank in tanks:
        for wind in winds:
            env = make_env(kind, tank, wind, margin, observe_fuel)
            # same as fuel_lander.evaluation.episodes.evaluate, so sampling is reproducible
            torch.manual_seed(seed)
            stats = run_episodes(act, env, n_episodes, seed)
            env.close()
            summary = summarize(stats, COST_LIMIT)
            summary["episodes"] = {
                "fuel": [float(x) for x in stats["fuel"]],
                "success": [bool(x) for x in stats["success"]],
            }
            cells[cell_key(tank, wind)] = summary
    return {
        "model": Path(run_dir).name,
        "agent": agent_name(run_dir),
        "kind": kind,
        "shield_margin": margin,
        "n_episodes": n_episodes,
        "seed": seed,
        "cells": cells,
    }


def is_complete(path, tanks, winds, n_episodes, seed):
    """True if a saved result has every cell with the same episodes."""
    if not path.exists():
        return False
    with open(path) as f:
        result = json.load(f)
    same = result.get("n_episodes") == n_episodes and result.get("seed") == seed
    return same and all(cell_key(t, w) in result["cells"] for t in tanks for w in winds)


def run_grid(run_dirs, out_dir, tanks, winds, n_episodes, seed, workers):
    """Evaluate every model without a complete result in out_dir, in parallel."""
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [
        d
        for d in run_dirs
        if not is_complete(out_dir / f"{Path(d).name}.json", tanks, winds, n_episodes, seed)
    ]
    print(f"{len(run_dirs)} models, {len(todo)} to evaluate, {workers} at a time")
    if not todo:
        return
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(evaluate_model, str(d), tanks, winds, n_episodes, seed) for d in todo
        ]
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            with open(out_dir / f"{result['model']}.json", "w") as f:
                json.dump(result, f)
            minutes = (time.time() - start) / 60
            print(f"[{i}/{len(todo)}] {result['model']}  ({minutes:.1f} min)", flush=True)


def summarize_grid(results):
    """Mean and 95% CI over the seeds of every agent, per cell and metric."""
    by_agent = {}
    for result in results:
        by_agent.setdefault(result["agent"], []).append(result)
    summary = {}
    for agent, runs in sorted(by_agent.items()):
        cells = {}
        for key in runs[0]["cells"]:
            cells[key] = {}
            for metric in METRICS:
                mean, ci = mean_ci([run["cells"][key][metric] for run in runs])
                cells[key][metric] = {"mean": float(mean), "ci95": float(ci)}
        summary[agent] = {"seeds": len(runs), "cells": cells}
    return summary


def plot_heatmaps(summary, agents, metric, out, tanks=TANKS, winds=WINDS):
    """Small multiples, one heat map (tank x wind) per agent. Returns the path or None."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    agents = [(label, agent) for label, agent in agents if agent in summary]
    if not agents:
        return None
    name, low, high, fmt = METRIC_STYLE[metric]
    cmap = LinearSegmentedColormap.from_list("sequential_blue", SEQUENTIAL_BLUE)
    columns = 3 if len(agents) > 4 else 2
    rows = -(-len(agents) // columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=((3.7 if columns == 3 else 4.6) * columns, 2.3 * rows + 0.6),
        squeeze=False,
        layout="constrained",
    )  # fmt: skip

    for index, ax in enumerate(axes.flat):
        if index >= len(agents):
            ax.set_visible(False)
            continue
        label, agent = agents[index]
        cells = summary[agent]["cells"]
        values = np.array([[cells[cell_key(t, w)][metric]["mean"] for w in winds] for t in tanks])
        mesh = ax.pcolormesh(
            values, cmap=cmap, vmin=low, vmax=high, edgecolors="white", linewidth=2
        )
        for i in range(len(tanks)):
            for j in range(len(winds)):
                value = values[i, j]
                dark_cell = (value - low) / (high - low) > 0.55
                ax.text(
                    j + 0.5, i + 0.5, fmt.format(value), ha="center", va="center", fontsize=8.5,
                    color=TEXT_LIGHT if dark_cell else TEXT_DARK,
                )  # fmt: skip
        if TRAIN_TANK in tanks and TRAIN_WIND in winds:
            corner = (winds.index(TRAIN_WIND), tanks.index(TRAIN_TANK))
            ax.add_patch(Rectangle(corner, 1, 1, fill=False, edgecolor=TEXT_DARK, linewidth=1.6))
        ax.set_xticks(np.arange(len(winds)) + 0.5, [f"{w:g}" for w in winds])
        ax.set_yticks(np.arange(len(tanks)) + 0.5, [f"{t:g}" for t in tanks])
        ax.tick_params(length=0, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{label} ({summary[agent]['seeds']} seeds)", fontsize=9.5, loc="left")
        if index // columns == rows - 1 or index + columns >= len(agents):
            ax.set_xlabel("wind level", fontsize=8.5)
        if index % columns == 0:
            ax.set_ylabel("tank", fontsize=8.5)

    fig.colorbar(mesh, ax=axes, shrink=0.7, label=name)
    fig.suptitle(
        f"{name.capitalize()} by tank and wind level, mean over seeds. "
        f"Outlined: the training setting (tank {TRAIN_TANK}, wind {TRAIN_WIND}).",
        fontsize=10,
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def print_table(summary, tanks, winds):
    """Success rate per agent and cell, as text."""
    header = "".join(f"{f'{t:g}/{w:g}':>8}" for t in tanks for w in winds)
    print(f"\nsuccess rate, mean over seeds (columns: tank/wind)\n{'agent':<48}{header}")
    for agent, data in summary.items():
        row = "".join(
            f"{data['cells'][cell_key(t, w)]['success_rate']['mean']:>8.0%}"
            for t in tanks
            for w in winds
        )
        print(f"{agent:<48}{row}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="models/*_seed*", help="glob of models")
    parser.add_argument("--tanks", type=float, nargs="+", default=list(TANKS))
    parser.add_argument("--winds", type=float, nargs="+", default=list(WINDS))
    parser.add_argument("--episodes", type=int, default=100, help="episodes per cell")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="seed of the first episode")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out-dir", type=str, default="runs/grid")
    parser.add_argument("--figures-dir", type=str, default="docs/figures")
    parser.add_argument("--plot-only", action="store_true", help="use the saved results only")
    args = parser.parse_args(argv)

    tanks, winds = tuple(args.tanks), tuple(args.winds)
    out_dir = Path(args.out_dir)
    run_dirs = sorted(d for d in glob.glob(args.models) if (Path(d) / "eval.json").exists())
    if not run_dirs:
        raise SystemExit(f"no models with an eval.json in {args.models}")
    if not args.plot_only:
        run_grid(run_dirs, out_dir, tanks, winds, args.episodes, args.seed, args.workers)

    results = []
    for d in run_dirs:
        path = out_dir / f"{Path(d).name}.json"
        if is_complete(path, tanks, winds, args.episodes, args.seed):
            with open(path) as f:
                results.append(json.load(f))
    summary = summarize_grid(results)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(
            {"tanks": tanks, "winds": winds, "episodes": args.episodes, "agents": summary},
            f,
            indent=2,
        )
    print_table(summary, tanks, winds)
    print(f"\nsaved {out_dir / 'summary.json'}")
    for filename, (agents, metric) in FIGURES.items():
        out = Path(args.figures_dir) / filename
        path = plot_heatmaps(summary, agents, metric, out, tanks, winds)
        if path:
            print(f"saved {path}")
    return summary


if __name__ == "__main__":
    main()
