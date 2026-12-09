"""Flight paths and engine use of the agents on the same test episodes.

    python -m scripts.plot_trajectories

Writes two figures to docs/figures/:

    trajectories.png   the paths of the first --paths episodes, flown by the models of
                       --model-seed, on the tank of the training and on a smaller one,
                       coloured by how the episode ended
    thrust.png         fuel burned per frame and fuel left against the height, mean over
                       the seeds (--episodes episodes each), band = 95% confidence interval

It also prints the values behind thrust.png and how often the shield changed the action.

Wind level 5, cut-off on, sampled actions and test seeds 10000+, like the tables. The
flights are seeded like the generalization grid, so they are the episodes behind its
numbers.
"""

import argparse
import glob
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_H, VIEWPORT_W
from matplotlib.lines import Line2D

from fuel_lander.evaluation.flights import OUTCOME_LABELS, OUTCOMES, fly_episodes
from fuel_lander.evaluation.stats import t_critical
from scripts.failure_modes import OUTCOME_COLORS, TEXT_DARK
from scripts.generalization_grid import EVAL_SEED, load_model, make_env
from scripts.make_figures import BLUE, ORANGE

# label, model directory without _seed<k>, colour and line style in thrust.png
AGENTS = [
    ("PPO", "ppo_tank100_cutoff_wind5", BLUE, "-"),
    ("PPO + shield", "ppo_tank100_shield_cutoff_wind5", BLUE, "--"),
    ("PPO-Lagrangian", "ppo_lag_tank100_d70_cutoff_wind5", ORANGE, "-"),
]
# the tank of the training first
TANKS = (100, 80)
WIND = 5

# observation units -> metres
WIDTH_SCALE = VIEWPORT_W / SCALE / 2
HEIGHT_SCALE = VIEWPORT_H / SCALE / 2
# the pad is x from -0.2 to 0.2 in the observation
PAD_HALF_WIDTH = 0.2 * WIDTH_SCALE
# height above the pad in metres, the lander starts at about 9.3
HEIGHT_BINS = np.arange(0.0, 9.51, 0.5)


def fly_agent(agent, tank, n_episodes, seed=EVAL_SEED, models_dir="models"):
    """The flights of every model of an agent on a tank: {training seed: list of flights}."""
    flights = {}
    for run_dir in sorted(glob.glob(f"{models_dir}/{agent}_seed*")):
        act, kind, margin, observe_fuel = load_model(run_dir)
        env = make_env(kind, tank, WIND, margin, observe_fuel)
        torch.manual_seed(seed)
        model_seed = int(re.search(r"_seed(\d+)$", run_dir).group(1))
        flights[model_seed] = fly_episodes(act, env, n_episodes, seed)
        env.close()
    return flights


def height_profile(flights, key, bins=HEIGHT_BINS, min_steps=20):
    """Mean of "burn" or "fuel_left" in every height bin, over the steps in the air.

    Steps with a leg on the ground are left out, there the cut-off or the landing decides.
    A bin with fewer than min_steps steps is nan.
    """
    height, values = [], []
    for flight in flights:
        in_air = ~flight["legs"]
        height.append(flight["y"][:-1][in_air] * HEIGHT_SCALE)
        values.append(flight[key][: len(in_air)][in_air])
    height, values = np.concatenate(height), np.concatenate(values)

    index = np.digitize(height, bins) - 1
    profile = np.full(len(bins) - 1, np.nan)
    for i in range(len(bins) - 1):
        in_bin = values[index == i]
        if len(in_bin) >= min_steps:
            profile[i] = in_bin.mean()
    return profile


def seed_mean(runs, key):
    """Mean over the seeds of height_profile, and its 95% CI half width (None for one seed)."""
    per_seed = np.array([height_profile(flights, key) for flights in runs.values()])
    with warnings.catch_warnings():
        # a bin that is empty for every seed stays nan
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(per_seed, axis=0)
        if len(per_seed) < 2:
            return mean, None
        spread = np.nanstd(per_seed, axis=0, ddof=1)
    return mean, t_critical(len(per_seed) - 1) * spread / np.sqrt(len(per_seed))


def print_profiles(flights):
    """The lines of thrust.png as numbers, one column per height bin, from the ground up."""
    print()
    print("height bin from (m)       " + " ".join(f"{low:5.1f}" for low in HEIGHT_BINS[:-1]))
    for tank in TANKS:
        for label, agent, *_ in AGENTS:
            runs = flights[(agent, tank)]
            for key, name in (("burn", "burn"), ("fuel_left", "left")):
                mean, _ = seed_mean(runs, key)
                digits = 2 if key == "burn" else 1
                row = " ".join(f"{value:5.{digits}f}" for value in mean)
                print(f"{label:15} {tank:3} {name}  {row}")
    print()
    print("share of the steps in which the shield changed the action")
    for tank in TANKS:
        for label, agent, *_ in AGENTS:
            every = [flight for runs in flights[(agent, tank)].values() for flight in runs]
            if any(flight["override"].any() for flight in every):
                share = np.mean([flight["override"].mean() for flight in every])
                print(f"{label}, tank {tank}: {share:.1%}")


def plot_paths(flights, out, n_paths=30, model_seed=0):
    """One panel per tank and agent with the paths of the first n_paths episodes.

    flights[(agent, tank)] is what fly_agent returns. Returns the path of the figure.
    """
    fig, axes = plt.subplots(
        len(TANKS),
        len(AGENTS),
        figsize=(3.9 * len(AGENTS), 2.2 * len(TANKS) + 0.8),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    seen = set()
    for i, tank in enumerate(TANKS):
        for j, (label, agent, *_) in enumerate(AGENTS):
            ax = axes[i, j]
            paths = flights[(agent, tank)][model_seed][:n_paths]
            # the landings first, so the failures are drawn on top of them
            for flight in sorted(paths, key=lambda f: OUTCOMES.index(f["outcome"])):
                color = OUTCOME_COLORS[flight["outcome"]]
                x, y = flight["x"] * WIDTH_SCALE, flight["y"] * HEIGHT_SCALE
                ax.plot(x, y, color=color, linewidth=0.9, alpha=0.7)
                ax.scatter(
                    x[-1], y[-1], s=18, color=color, edgecolors="white", linewidths=0.7, zorder=3
                )
                seen.add(flight["outcome"])
            ax.plot(
                [-PAD_HALF_WIDTH, PAD_HALF_WIDTH], [0, 0], color=TEXT_DARK, linewidth=3,
                solid_capstyle="butt", zorder=2,
            )  # fmt: skip
            on_pad = sum(flight["outcome"] == "on_pad" for flight in paths)
            ax.set_title(
                f"{label}, tank {tank}: {on_pad} of {len(paths)} on the pad",
                loc="left",
                fontsize=9.5,
            )
            ax.set_aspect("equal")
            ax.set_xlim(-WIDTH_SCALE, WIDTH_SCALE)
            # no ticks at the ends, they would run into those of the next panel
            ax.set_xticks([-8, -4, 0, 4, 8])
            # the ground next to the pad can be lower than the pad
            ax.set_ylim(-2.5, 10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8.5)
            if i == len(TANKS) - 1:
                ax.set_xlabel("distance from the middle of the pad (m)", fontsize=9)
            if j == 0:
                ax.set_ylabel("height (m)", fontsize=9)

    handles = [
        Line2D([], [], color=OUTCOME_COLORS[name], linewidth=2, label=OUTCOME_LABELS[name])
        for name in OUTCOMES
        if name in seen
    ]
    handles.append(Line2D([], [], color=TEXT_DARK, linewidth=3, label="pad"))
    fig.legend(
        handles=handles, loc="outside upper center", ncols=len(handles), frameon=False, fontsize=9
    )
    return save(fig, out)


def plot_thrust(flights, out):
    """Fuel burned per frame and fuel left against the height, one column per tank."""
    centres = (HEIGHT_BINS[:-1] + HEIGHT_BINS[1:]) / 2
    rows = [("burn", "Fuel burned per frame"), ("fuel_left", "Fuel left in the tank")]
    fig, axes = plt.subplots(
        len(rows), len(TANKS), figsize=(5.2 * len(TANKS), 3.1 * len(rows)), sharex=True,
        sharey="row", squeeze=False, layout="constrained",
    )  # fmt: skip
    for i, (key, title) in enumerate(rows):
        for j, tank in enumerate(TANKS):
            ax = axes[i, j]
            for label, agent, color, linestyle in AGENTS:
                mean, half = seed_mean(flights[(agent, tank)], key)
                ax.plot(centres, mean, color=color, linestyle=linestyle, linewidth=2, label=label)
                if half is not None:
                    ax.fill_between(
                        centres, mean - half, mean + half, color=color, alpha=0.15, linewidth=0
                    )
            ax.set_title(f"{title}, tank {tank}", loc="left", fontsize=11)
            # the lander comes down, so the height runs from high to low
            ax.set_xlim(HEIGHT_BINS[-1], 0)
            ax.set_ylim(bottom=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
            ax.set_axisbelow(True)
            if i == len(rows) - 1:
                ax.set_xlabel("height above the pad (m)")
    axes[0, 0].legend(frameon=False, fontsize=9, handlelength=2.6)
    return save(fig, out)


def save(fig, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"saved {out}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100, help="per model, for thrust.png")
    parser.add_argument("--paths", type=int, default=30, help="episodes in trajectories.png")
    parser.add_argument("--model-seed", type=int, default=0, help="models in trajectories.png")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="seed of the first episode")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--figures-dir", type=str, default="docs/figures")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)
    n_episodes = max(args.episodes, args.paths)
    flights = {}
    for label, agent, *_ in AGENTS:
        for tank in TANKS:
            print(f"flying {label} on tank {tank}", flush=True)
            flights[(agent, tank)] = fly_agent(agent, tank, n_episodes, args.seed, args.models_dir)
            if args.model_seed not in flights[(agent, tank)]:
                raise SystemExit(f"no model of {agent} with seed {args.model_seed}")

    figures = Path(args.figures_dir)
    plot_paths(flights, figures / "trajectories.png", args.paths, args.model_seed)
    plot_thrust(flights, figures / "thrust.png")
    print_profiles(flights)
    return flights


if __name__ == "__main__":
    main()
