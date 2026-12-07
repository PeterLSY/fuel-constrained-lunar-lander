import json

import numpy as np
import pytest

from scripts import generalization_grid as grid

MODELS = "models"

# one model of every kind, and the eval.json section its grid cell has to repeat
ONE_OF_EACH = [
    ("ppo_tank100_cutoff_wind5_seed0", ("sampled",)),
    ("ppo_lag_tank100_d70_shield_cutoff_wind5_seed0", ("sampled",)),
    # trained without the fuel in the observation, 8 inputs
    ("ppo_lag_tank100_d70_nofuelobs_cutoff_wind5_seed0", ("sampled",)),
    ("sac_tank100_cutoff_wind5_seed0", ("sampled",)),
    ("sb3_ppo_beta1_tank100_cutoff_wind5_seed0", ("sampled",)),
    # DQN flies its best checkpoint, greedily
    ("sb3_dqn_beta0.1_tank100_cutoff_wind5_seed0", ("best", "greedy")),
]


def test_kind_and_agent_names():
    assert grid.kind_of("ppo_lag_tank100_d70_cutoff_wind5_seed0") == "ppo"
    assert grid.kind_of("sac_lag_tank100_d70_cutoff_wind5_seed3") == "sac"
    assert grid.kind_of("sb3_ppo_beta2_tank100_cutoff_wind5_seed1") == "sb3_ppo"
    assert grid.kind_of("sb3_dqn_beta1_tank100_cutoff_wind5_seed4") == "sb3_dqn"
    assert grid.agent_name("models/sb3_ppo_beta2_tank100_cutoff_wind5_seed1") == (
        "sb3_ppo_beta2_tank100_cutoff_wind5"
    )


def test_cell_envs():
    env = grid.make_env("ppo", 80, 15)
    assert env.get_wrapper_attr("cutoff") and env.get_wrapper_attr("capacity") == 80
    assert env.unwrapped.wind_power == 15
    shielded = grid.make_env("ppo", 100, 5, shield_margin=0.1)
    assert shielded.get_wrapper_attr("margin") == 0.1
    sac = grid.make_env("sac", 120, 0)
    assert sac.action_space.shape == (2,) and not sac.unwrapped.enable_wind
    assert env.observation_space.shape == (9,)
    assert grid.make_env("ppo", 80, 15, observe_fuel=False).observation_space.shape == (8,)


@pytest.mark.parametrize("model, section", ONE_OF_EACH)
def test_training_cell_repeats_the_models_own_evaluation(model, section):
    """At tank 100 / wind 5 the grid flies the same episodes as the model's eval.json."""
    result = grid.evaluate_model(f"{MODELS}/{model}", tanks=(100,), winds=(5,), n_episodes=5)
    with open(f"{MODELS}/{model}/eval.json") as f:
        expected = json.load(f)
    for key in section:
        expected = expected[key]
    fuel = result["cells"]["tank100_wind5"]["episodes"]["fuel"]
    assert fuel == pytest.approx(expected["episodes"]["fuel"][:5])


def fake_result(agent, seed, success):
    cells = {}
    for tank in grid.TANKS:
        for wind in grid.WINDS:
            cells[grid.cell_key(tank, wind)] = {m: success for m in grid.METRICS}
            cells[grid.cell_key(tank, wind)]["mean_fuel"] = 80.0
    return {"model": f"{agent}_seed{seed}", "agent": agent, "cells": cells}


def test_summary_and_heatmaps(tmp_path):
    agent = grid.MAIN_AGENTS[0][1]
    results = [fake_result(agent, 0, 0.6), fake_result(agent, 1, 0.8)]
    summary = grid.summarize_grid(results)
    cell = summary[agent]["cells"]["tank80_wind20"]
    assert summary[agent]["seeds"] == 2
    assert cell["success_rate"]["mean"] == pytest.approx(0.7)
    assert cell["success_rate"]["ci95"] > 0

    out = grid.plot_heatmaps(summary, grid.MAIN_AGENTS, "success_rate", tmp_path / "s.png")
    assert out.exists() and out.stat().st_size > 10_000
    # agents without results are left out, and a figure with none is not written
    assert grid.plot_heatmaps({}, grid.MAIN_AGENTS, "success_rate", tmp_path / "x.png") is None


def test_main_runs_and_resumes(tmp_path, capsys):
    model = f"{MODELS}/sb3_ppo_beta1_tank100_cutoff_wind5_seed0"
    args = ["--models", model, "--tanks", "80", "100", "--winds", "5", "--episodes", "2",
            "--workers", "1", "--out-dir", str(tmp_path / "grid"),
            "--figures-dir", str(tmp_path / "fig")]  # fmt: skip
    summary = grid.main(args)
    cells = summary["sb3_ppo_beta1_tank100_cutoff_wind5"]["cells"]
    assert set(cells) == {"tank80_wind5", "tank100_wind5"}
    assert np.isfinite(cells["tank80_wind5"]["mean_fuel"]["mean"])
    assert (tmp_path / "grid" / "summary.json").exists()
    assert (tmp_path / "fig" / "grid_success.png").exists()

    # the second time nothing is evaluated again
    grid.main(args)
    assert "0 to evaluate" in capsys.readouterr().out
