"""How the episodes of every agent end: the failure modes behind the success rate.

    python -m scripts.failure_modes               # fly the models, then table and figure
    python -m scripts.failure_modes --plot-only   # from the saved result

Every model of the main agents (5 seeds each) flies --episodes test episodes in three
settings: the one it was trained at (tank 100, wind level 5), a smaller tank (80) and a
strong wind (level 15). Episodes, cut-off and actions are those of the generalization grid
(scripts/generalization_grid.py), so "landed on the pad" is its success rate and "crash,
tank empty" its out-of-fuel crash rate. The other crashes are split here into hitting the
ground with fuel left and flying out of the screen (fuel_lander/evaluation/flights.py).

A second table has the descent speed and the tilt at which the lander comes down, for the
landings on the pad and for the two kinds of crash. It tells a landing that was too hard
from one that only lacked the fuel for the last metre. For the agents with a shield the
crashes with fuel left are also split by how many steps the shield changed.

Writes runs/failure_modes.json (every model, and the mean over the seeds of every agent)
and docs/figures/failure_modes.png.
"""

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from fuel_lander.evaluation.flights import OUTCOME_LABELS, OUTCOMES, fly_episodes, outcome_shares
from scripts.generalization_grid import (
    EVAL_SEED,
    MAIN_AGENTS,
    agent_name,
    cell_key,
    load_model,
    make_env,
)

# label, tank, wind level
SETTINGS = [
    ("trained setting (tank 100, wind 5)", 100, 5),
    ("smaller tank (80, wind 5)", 80, 5),
    ("strong wind (tank 100, wind 15)", 100, 15),
]

# One colour per outcome, from the palette of the other figures. In this order the
# neighbours in a bar stay apart for colour-blind readers too.
OUTCOME_COLORS = {
    "on_pad": "#257de0",
    "off_pad": "#f2a600",
    "dry_crash": "#ec4647",
    "ground_crash": "#6a4ce2",
    "left_screen": "#f47230",
    "time_out": "#00b894",
}
TEXT_DARK = "#1a1a1a"
# a share (%) gets its number in the bar from this width on
MIN_LABEL = 7
# the outcomes of the touchdown table, and the fewest episodes a median is shown for
TOUCHDOWN_OUTCOMES = ("on_pad", "dry_crash", "ground_crash")
MIN_EPISODES = 10
# from this many changed steps on, the shield counts as having taken over the flight
SHIELD_STEPS = 10


def fly_model(run_dir, settings=SETTINGS, n_episodes=100, seed=EVAL_SEED):
    """Share of every outcome and the mean fuel of one model, per setting."""
    torch.set_num_threads(1)
    act, kind, margin, observe_fuel = load_model(run_dir)
    cells = {}
    for _, tank, wind in settings:
        env = make_env(kind, tank, wind, margin, observe_fuel)
        # seeded like the grid, so the sampled actions and with them the episodes are the same
        torch.manual_seed(seed)
        flights = fly_episodes(act, env, n_episodes, seed)
        env.close()
        cells[cell_key(tank, wind)] = {
            **outcome_shares(flights),
            "mean_fuel": float(np.mean([flight["fuel"] for flight in flights])),
            # per episode, the medians of an agent are taken over all its seeds
            "episodes": {
                "outcome": [flight["outcome"] for flight in flights],
                "touch_speed": [flight["touch_speed"] for flight in flights],
                "touch_tilt": [flight["touch_tilt"] for flight in flights],
                # steps in which a shield changed the action
                "shield_steps": [int(flight["override"].sum()) for flight in flights],
            },
        }
    return {"model": Path(run_dir).name, "agent": agent_name(run_dir), "cells": cells}


def fly_models(run_dirs, settings, n_episodes, seed, workers):
    """fly_model for every run directory, several at a time. Sorted by model name."""
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fly_model, str(d), settings, n_episodes, seed) for d in run_dirs]
        for i, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            print(f"[{i}/{len(run_dirs)}] {results[-1]['model']}", flush=True)
    return sorted(results, key=lambda result: result["model"])


def touchdown_medians(runs):
    """Median descent speed (m/s) and tilt (degrees) per outcome, over the episodes of all seeds.

    runs are the "episodes" entries of one agent and setting.
    """
    medians = {}
    for name in OUTCOMES:
        speed, tilt = [], []
        for run in runs:
            ended = np.array(run["outcome"]) == name
            speed += list(np.array(run["touch_speed"])[ended])
            tilt += list(np.array(run["touch_tilt"])[ended])
        if speed:
            medians[name] = {
                "episodes": len(speed),
                "speed": float(np.median(speed)),
                "tilt": float(np.median(tilt)),
            }
    return medians


def shield_split(runs, outcome="ground_crash", min_steps=SHIELD_STEPS):
    """The episodes with this outcome, split by whether the shield changed min_steps steps or more.

    Returns {"taken_over": ..., "other": ...}, each with the number of episodes and their
    median tilt (None without episodes), or None if no shield ever changed a step.
    """
    steps, tilt = [], []
    shielded = False
    for run in runs:
        shielded = shielded or any(run["shield_steps"])
        ended = np.array(run["outcome"]) == outcome
        steps += list(np.array(run["shield_steps"])[ended])
        tilt += list(np.array(run["touch_tilt"])[ended])
    if not shielded:
        return None
    steps, tilt = np.array(steps), np.array(tilt)
    split = {}
    for name, part in (("taken_over", steps >= min_steps), ("other", steps < min_steps)):
        split[name] = {
            "episodes": int(part.sum()),
            "tilt": float(np.median(tilt[part])) if part.any() else None,
        }
    return split


def summarize(results):
    """Per agent and setting: the mean over the seeds of every share, and the touchdowns."""
    by_agent = {}
    for result in results:
        by_agent.setdefault(result["agent"], []).append(result["cells"])
    summary = {}
    for agent, runs in by_agent.items():
        cells = {}
        for key in runs[0]:
            cells[key] = {
                name: float(np.mean([run[key][name] for run in runs]))
                for name in (*OUTCOMES, "mean_fuel")
            }
            episodes = [run[key]["episodes"] for run in runs]
            cells[key]["touchdown"] = touchdown_medians(episodes)
            cells[key]["shield_crashes"] = shield_split(episodes)
        summary[agent] = {"seeds": len(runs), "cells": cells}
    return summary


def print_tables(summary, settings=SETTINGS, agents=MAIN_AGENTS):
    """One table per setting, in Markdown: the share of every outcome, mean over seeds."""
    for title, tank, wind in settings:
        print(f"\n{title}\n")
        print("| agent | " + " | ".join(OUTCOME_LABELS[name] for name in OUTCOMES) + " |")
        print("|---|" + "---|" * len(OUTCOMES))
        for label, agent in agents:
            if agent not in summary:
                continue
            cell = summary[agent]["cells"][cell_key(tank, wind)]
            print(f"| {label} | " + " | ".join(f"{cell[name]:.0%}" for name in OUTCOMES) + " |")

        print("\nmedian descent speed and tilt at the ground (episodes)\n")
        print("| agent | " + " | ".join(OUTCOME_LABELS[n] for n in TOUCHDOWN_OUTCOMES) + " |")
        print("|---|" + "---|" * len(TOUCHDOWN_OUTCOMES))
        for label, agent in agents:
            if agent not in summary:
                continue
            medians = summary[agent]["cells"][cell_key(tank, wind)]["touchdown"]
            row = []
            for name in TOUCHDOWN_OUTCOMES:
                m = medians.get(name)
                if m is None or m["episodes"] < MIN_EPISODES:
                    row.append("-")
                else:
                    row.append(f"{m['speed']:.1f} m/s, {m['tilt']:.0f} deg ({m['episodes']})")
            print(f"| {label} | " + " | ".join(row) + " |")

        print("\ncrashes with fuel left of the agents with a shield: episodes, median tilt\n")
        print(f"| agent | shield changed {SHIELD_STEPS} steps or more | fewer |")
        print("|---|---|---|")
        for label, agent in agents:
            if agent not in summary:
                continue
            split = summary[agent]["cells"][cell_key(tank, wind)]["shield_crashes"]
            if split is None:
                continue
            row = [
                f"{part['episodes']}, {part['tilt']:.0f} deg" if part["episodes"] else "0"
                for part in (split["taken_over"], split["other"])
            ]
            print(f"| {label} | " + " | ".join(row) + " |")


def plot_outcomes(summary, out, settings=SETTINGS, agents=MAIN_AGENTS):
    """One stacked bar per agent and setting: how its episodes ended. Returns the path or None."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agents = [(label, agent) for label, agent in agents if agent in summary]
    if not agents:
        return None
    fig, axes = plt.subplots(
        1,
        len(settings),
        figsize=(3.9 * len(settings) + 1.9, 0.42 * len(agents) + 1.6),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    # room between the panels, or the 100 of one runs into the 0 of the next
    fig.get_layout_engine().set(wspace=0.06)
    # the first agent on top
    rows = np.arange(len(agents))[::-1]
    for ax, (title, tank, wind) in zip(axes[0], settings):
        left = np.zeros(len(agents))
        for name in OUTCOMES:
            shares = np.array(
                [100 * summary[agent]["cells"][cell_key(tank, wind)][name] for _, agent in agents]
            )
            ax.barh(
                rows, shares, left=left, height=0.68, color=OUTCOME_COLORS[name],
                edgecolor="white", linewidth=1.5, label=OUTCOME_LABELS[name],
            )  # fmt: skip
            for row, start, share in zip(rows, left, shares):
                if share >= MIN_LABEL:
                    ax.text(
                        start + share / 2, row, f"{share:.0f}", ha="center", va="center",
                        fontsize=8, color=TEXT_DARK if name == "off_pad" else "white",
                    )  # fmt: skip
            left += shares
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlim(0, 100)
        ax.set_xlabel("episodes (%)", fontsize=9)
        ax.set_yticks(rows, [label for label, _ in agents], fontsize=9)
        ax.tick_params(length=0, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncols=len(OUTCOMES), frameon=False,
        fontsize=9, handlelength=1.2, columnspacing=1.4,
    )  # fmt: skip
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="models/*_seed*", help="glob of models")
    parser.add_argument("--episodes", type=int, default=100, help="per model and setting")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="seed of the first episode")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--out", type=str, default="runs/failure_modes.json")
    parser.add_argument("--figure", type=str, default="docs/figures/failure_modes.png")
    parser.add_argument("--plot-only", action="store_true", help="use the saved result only")
    args = parser.parse_args(argv)

    out = Path(args.out)
    if args.plot_only:
        with open(out) as f:
            summary = json.load(f)["agents"]
    else:
        shown = {agent for _, agent in MAIN_AGENTS}
        run_dirs = sorted(
            d
            for d in glob.glob(args.models)
            if agent_name(d) in shown and (Path(d) / "eval.json").exists()
        )
        if not run_dirs:
            raise SystemExit(f"no models of the main agents in {args.models}")
        print(f"{len(run_dirs)} models x {len(SETTINGS)} settings x {args.episodes} episodes")
        results = fly_models(run_dirs, SETTINGS, args.episodes, args.seed, args.workers)
        summary = summarize(results)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(
                {
                    "episodes": args.episodes,
                    "seed": args.seed,
                    "settings": SETTINGS,
                    "models": results,
                    "agents": summary,
                },
                f,
                indent=2,
            )
        print(f"saved {out}")

    print_tables(summary)
    path = plot_outcomes(summary, args.figure)
    if path:
        print(f"\nsaved {path}")
    return summary


if __name__ == "__main__":
    main()
