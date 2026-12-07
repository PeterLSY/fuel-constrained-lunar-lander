"""Draw the figures of the report from the saved runs.

    python -m scripts.make_figures

Reads evaluations.csv and progress.csv of the runs in models/, or in runs/ for the ones
that are not copied there, and writes docs/figures/*.png:

    main_comparison.png   PPO and PPO-Lagrangian, with and without the shield
    lambda.png            lambda and the fuel of the training episodes, every seed
    fixed_lambda.png      lambda fixed at 1, 2, 3 against the learned one
    no_fuel_obs.png       with and without the fuel in the observation
    sac_comparison.png    SAC with a fixed penalty against SAC-Lagrangian

Success rate and fuel are from the test episodes during training (20 sampled episodes per
evaluation). Lines are the mean over the seeds, bands the 95% confidence interval. A
figure is skipped when one of its runs is missing.
"""

import csv
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fuel_lander.evaluation.stats import read_evaluations, t_critical

OUT_DIR = Path("docs/figures")
BUDGET = 70

# One colour per way of handling the fuel: blue for none or a fixed penalty, orange for a
# learned lambda. BLUES goes from light to dark for a penalty that grows.
BLUE = "#257de0"
ORANGE = "#f47230"
BLUES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
GRAY = "#666666"


def find_runs(name):
    """Run directories of all seeds of an agent, from models/ or else from runs/.

    Only finished runs count, a run that is still training has no eval.json yet.
    """
    for base in ("models", "runs"):
        finished = sorted(glob.glob(f"{base}/{name}_seed*/eval.json"))
        if finished:
            return [str(Path(path).parent) for path in finished]
    return []


def eval_curves(run_dirs, key):
    """Steps and one row of values per seed, from the evaluations during training."""
    rows = [read_evaluations(Path(run_dir) / "evaluations.csv") for run_dir in run_dirs]
    n = min(len(r["steps"]) for r in rows)
    return rows[0]["steps"][:n], np.array([r[key][:n] for r in rows])


def progress_curves(run_dirs, key):
    """The same from progress.csv, which is about the training episodes."""
    steps, values = [], []
    for run_dir in run_dirs:
        with open(Path(run_dir) / "progress.csv") as f:
            rows = list(csv.DictReader(f))
        steps.append([int(r["steps"]) for r in rows])
        values.append([float(r[key]) for r in rows])
    n = min(len(v) for v in values)
    return np.array(steps[0][:n]), np.array([v[:n] for v in values])


def draw(ax, steps, values, color, label, linestyle="-", band=True):
    """Mean over the seeds, with the 95% confidence interval as a band."""
    x = steps / 1e6
    mean = values.mean(axis=0)
    ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=2, label=label)
    if band and len(values) > 1:
        n = len(values)
        half = t_critical(n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n)
        ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.15, linewidth=0)


def reference(ax, y, text):
    """A horizontal line for the budget or the 70% mark, labelled right of the plot."""
    ax.axhline(y, color=GRAY, linewidth=1, linestyle=":")
    ax.annotate(
        text,
        xy=(1, y),
        xycoords=("axes fraction", "data"),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=GRAY,
        annotation_clip=False,
    )


def finish(ax, title):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel("environment steps (millions)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0)
    ax.set_xlim(left=0)


def save(fig, filename):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / filename, dpi=200)
    plt.close(fig)
    print(f"saved {OUT_DIR / filename}")


def comparison(agents, filename, legend_loc="lower right"):
    """Success rate and fuel during training, one line per agent.

    agents is a list of (run name, label, colour, line style, draw the band).
    """
    runs = [(find_runs(name), *rest) for name, *rest in agents]
    if not all(run_dirs for run_dirs, *_ in runs):
        print(f"skipped {filename}, runs are missing")
        return

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for run_dirs, label, color, linestyle, band in runs:
        steps, success = eval_curves(run_dirs, "success_rate")
        draw(left, steps, 100 * success, color, label, linestyle, band)
        steps, fuel = eval_curves(run_dirs, "mean_fuel")
        draw(right, steps, fuel, color, label, linestyle, band)

    left.set_ylim(0, 100)
    reference(left, 70, "70%")
    reference(right, BUDGET, f"budget d = {BUDGET}")
    finish(left, "Success rate (%)")
    finish(right, "Fuel per episode")
    left.legend(frameon=False, fontsize=9, loc=legend_loc, handlelength=2.6)
    save(fig, filename)


def main_comparison():
    comparison(
        [
            ("ppo_tank100_cutoff_wind5", "PPO", BLUE, "-", True),
            ("ppo_tank100_shield_cutoff_wind5", "PPO + shield", BLUE, "--", True),
            ("ppo_lag_tank100_d70_cutoff_wind5", "PPO-Lagrangian", ORANGE, "-", True),
            (
                "ppo_lag_tank100_d70_shield_cutoff_wind5",
                "PPO-Lagrangian + shield",
                ORANGE,
                "--",
                True,
            ),
        ],
        "main_comparison.png",
    )


def fixed_lambda():
    comparison(
        [
            ("ppo_lag_tank100_d70_fixed1_cutoff_wind5", "lambda fixed at 1", BLUES[0], "-", True),
            ("ppo_lag_tank100_d70_fixed2_cutoff_wind5", "lambda fixed at 2", BLUE, "-", True),
            ("ppo_lag_tank100_d70_fixed3_cutoff_wind5", "lambda fixed at 3", BLUES[3], "-", True),
            ("ppo_lag_tank100_d70_cutoff_wind5", "learned lambda", ORANGE, "-", True),
        ],
        "fixed_lambda.png",
        legend_loc="upper left",
    )


def no_fuel_observation():
    comparison(
        [
            ("ppo_tank100_cutoff_wind5", "PPO", BLUE, "-", True),
            ("ppo_tank100_nofuelobs_cutoff_wind5", "PPO, fuel not observed", BLUE, "--", True),
            ("ppo_lag_tank100_d70_cutoff_wind5", "PPO-Lagrangian", ORANGE, "-", True),
            (
                "ppo_lag_tank100_d70_nofuelobs_cutoff_wind5",
                "PPO-Lagrangian, fuel not observed",
                ORANGE,
                "--",
                True,
            ),
        ],
        "no_fuel_obs.png",
    )


def sac_comparison():
    # five lines are too many for five bands, only the learned lambda gets one
    comparison(
        [
            ("sac_tank100_cutoff_wind5", "SAC, no penalty", BLUES[0], "-", False),
            ("sac_tank100_beta0.3_cutoff_wind5", "SAC, beta = 0.3", BLUES[1], "-", False),
            ("sac_tank100_beta1_cutoff_wind5", "SAC, beta = 1", BLUES[2], "-", False),
            ("sac_tank100_beta2_cutoff_wind5", "SAC, beta = 2", BLUES[3], "-", False),
            ("sac_lag_tank100_d70_cutoff_wind5", "SAC-Lagrangian", ORANGE, "-", True),
        ],
        "sac_comparison.png",
    )


def lambda_curves():
    """Fuel of the training episodes and lambda, every seed and the mean."""
    agents = [
        ("ppo_lag_tank100_d70_cutoff_wind5", "PPO-Lagrangian"),
        ("sac_lag_tank100_d70_cutoff_wind5", "SAC-Lagrangian"),
    ]
    runs = [(find_runs(name), label) for name, label in agents]
    if not all(run_dirs for run_dirs, _ in runs):
        print("skipped lambda.png, runs are missing")
        return

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for (run_dirs, label), (left, right) in zip(runs, axes):
        for ax, key in ((left, "mean_cost"), (right, "lambda")):
            steps, values = progress_curves(run_dirs, key)
            for i, seed_values in enumerate(values):
                ax.plot(
                    steps / 1e6,
                    seed_values,
                    color=ORANGE,
                    linewidth=0.9,
                    alpha=0.5,
                    label="one seed" if i == 0 else None,
                )
            ax.plot(steps / 1e6, values.mean(axis=0), color=ORANGE, linewidth=2.2, label="mean")
        reference(left, BUDGET, f"budget d = {BUDGET}")
        finish(left, f"{label}: fuel of the training episodes")
        finish(right, f"{label}: lambda")
    axes[0, 1].legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "lambda.png")


def main():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": "#b3b3b3",
            "axes.labelcolor": "#444444",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
        }
    )
    main_comparison()
    lambda_curves()
    fixed_lambda()
    no_fuel_observation()
    sac_comparison()


if __name__ == "__main__":
    main()
