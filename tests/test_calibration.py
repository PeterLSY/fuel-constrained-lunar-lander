import json

import numpy as np

from fuel_lander.envs.fuel import NOOP
from scripts import calibrate_budgets, sb3_ppo_reference
from scripts.calibrate_budgets import budget_table, make_env


def test_budget_table_fractions():
    fuels = np.array([200.0, 300.0])  # mean 250
    table = budget_table(fuels, {"tight": 100, "medium": 250, "loose": 400})
    assert np.isclose(table["tight"]["fraction_of_mean_fuel"], 0.4)
    assert table["tight"]["episodes_over_budget"] == 1.0
    assert table["medium"]["episodes_over_budget"] == 0.5
    assert table["loose"]["episodes_over_budget"] == 0.0
    assert table["tight"]["suggested_budget"] == 100  # 40% of 250
    assert table["medium"]["suggested_budget"] == 175  # 70% of 250


def test_calibration_env_without_and_with_cutoff():
    plain = make_env()
    obs, _ = plain.reset(seed=0)
    assert obs.shape == (8,) and not plain.unwrapped.enable_wind

    # no fuel limit and the same 8-D observation, but with the cut-off and the wind level
    env = make_env(wind=5, cutoff=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,)
    assert env.unwrapped.wind_power == 5 and env.unwrapped.turbulence_power == 0.5
    assert env.cutoff and env.capacity == calibrate_budgets.NO_TANK
    _, _, _, _, info = env.step(NOOP)
    assert "engine_cutoff" in info and not info["fuel_blocked"]

    # wind level 10 is the wind_power 10 / turbulence 1.0 of the Nov 15 calibration
    env = make_env(wind=10)
    assert (env.unwrapped.wind_power, env.unwrapped.turbulence_power) == (10, 1.0)


def test_run_names():
    assert sb3_ppo_reference.run_name(0) == "sb3_ppo_seed0"
    assert sb3_ppo_reference.run_name(3, cutoff=True, wind=5) == "sb3_ppo_cutoff_wind5_seed3"
    out = calibrate_budgets.default_out("ppo", "sampled", 5.0, cutoff=True)
    assert out.name == "budget_calibration_ppo_cutoff_sampled_wind5.json"


def test_reference_and_calibration_with_cutoff(tmp_path):
    run = tmp_path / "sb3_ppo_cutoff_seed0"
    sb3_ppo_reference.main(
        ["--total-steps", "1024", "--n-envs", "1", "--cutoff", "--eval-episodes", "2",
         "--out-dir", str(run)]
    )  # fmt: skip
    with open(run / "eval.json") as f:
        results = json.load(f)
    assert results["cutoff"] is True
    assert results["sampled"]["n_episodes"] == results["greedy"]["n_episodes"] == 2

    out = tmp_path / "calibration.json"
    args = ["--agents", str(tmp_path / "sb3_ppo_cutoff_seed*"), "--cutoff", "--mode", "sampled",
            "--episodes", "2", "--out", str(out)]  # fmt: skip
    calibrate_budgets.main(args)
    with open(out) as f:
        first = json.load(f)
    assert first["cutoff"] is True and first["mode"] == "sampled"
    assert list(first["per_seed"]) == ["sb3_ppo_cutoff_seed0"]

    # sampled actions are reproducible
    calibrate_budgets.main(args)
    with open(out) as f:
        assert json.load(f)["per_seed"] == first["per_seed"]
