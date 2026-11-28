import csv
import json
import math
from types import SimpleNamespace

import gymnasium as gym
import pytest

from fuel_lander.envs.fuel import MAIN_ENGINE, NOOP, SIDE_ENGINES, make_fuel_lander
from fuel_lander.envs.penalty import FuelPenalty, make_penalized_lander
from fuel_lander.evaluation.callbacks import ProgressLogger
from scripts import summarize_runs, train_sb3_penalty

LEFT, RIGHT = SIDE_ENGINES


def paired_steps(beta, actions, capacity=260, seed=0):
    """Step a plain tank env and a penalized one side by side with the same actions."""
    plain = make_fuel_lander(capacity)
    shaped = make_penalized_lander(capacity, beta)
    plain.reset(seed=seed)
    shaped.reset(seed=seed)
    out = []
    for action in actions:
        _, r_plain, term_p, trunc_p, info_p = plain.step(action)
        _, r_shaped, term_s, trunc_s, info_s = shaped.step(action)
        assert (term_p, trunc_p) == (term_s, trunc_s)
        assert not (term_p or trunc_p)
        out.append((r_plain, r_shaped, info_p, info_s))
    return out


def test_penalty_subtracts_beta_times_fuel_cost():
    actions = [MAIN_ENGINE, LEFT, NOOP, RIGHT, MAIN_ENGINE]
    for r_plain, r_shaped, info_p, info_s in paired_steps(0.3, actions):
        assert r_shaped == pytest.approx(r_plain - 0.3 * info_p["fuel_cost"])
        assert info_s["raw_reward"] == pytest.approx(r_plain)
        assert info_s["fuel_cost"] == info_p["fuel_cost"]


def test_beta_zero_leaves_reward_unchanged():
    for r_plain, r_shaped, _, _ in paired_steps(0.0, [MAIN_ENGINE, LEFT, NOOP]):
        assert r_shaped == r_plain


def test_blocked_action_is_not_penalized():
    # a 1-unit tank: the first main-engine frame burns it, the second is blocked
    steps = paired_steps(1.0, [MAIN_ENGINE, MAIN_ENGINE], capacity=1)
    r_plain, r_shaped, _, info = steps[1]
    assert info["fuel_blocked"] and info["fuel_cost"] == 0.0
    assert r_shaped == r_plain


def test_raw_return_accumulates_and_resets():
    env = make_penalized_lander(260, beta=1.0)
    _, info = env.reset(seed=0)
    assert info["raw_return"] == 0.0
    total = 0.0
    for action in [MAIN_ENGINE, MAIN_ENGINE, LEFT]:
        _, _, _, _, info = env.step(action)
        total += info["raw_reward"]
        assert info["raw_return"] == pytest.approx(total)
    _, info = env.reset(seed=1)
    assert info["raw_return"] == 0.0


def test_needs_fuel_wrapper_and_valid_beta():
    env = FuelPenalty(gym.make("LunarLander-v3"), beta=0.3)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="FuelWrapper"):
        env.step(NOOP)
    for beta in (-0.1, float("nan")):
        with pytest.raises(ValueError):
            make_penalized_lander(260, beta)


@pytest.mark.parametrize("algo", ["ppo", "dqn"])
def test_train_script_smoke(tmp_path, algo):
    out = tmp_path / algo
    train_sb3_penalty.main(
        ["--algo", algo, "--beta", "0.3", "--total-steps", "1024", "--n-envs", "2" if algo ==
         "ppo" else "1", "--eval-every", "512", "--eval-episodes", "2", "--out-dir", str(out)]
    )  # fmt: skip
    for name in ["progress.csv", "evaluations.csv", "model.zip", "best_model.zip", "eval.json"]:
        assert (out / name).exists(), name

    with open(out / "eval.json") as f:
        results = json.load(f)
    assert results["beta"] == 0.3 and results["capacity"] == 260
    for section in (results, results["best"]):
        for mode in ("sampled", "greedy"):
            assert section[mode]["n_episodes"] == 2
            assert "violation_rate" in section[mode]

    with open(out / "progress.csv") as f:
        rows = list(csv.DictReader(f))
    assert rows and not math.isnan(float(rows[-1]["mean_cost"]))

    # the summary script reads both the final and the best model
    for model in ("final", "best"):
        group = summarize_runs.summarize_group([out], "greedy", cost_limit=70, model=model)
        assert list(group["runs"]) == [algo]


def test_run_name():
    assert train_sb3_penalty.run_name("ppo", 0.3, 0) == "sb3_ppo_beta0.3_seed0"
    name = train_sb3_penalty.run_name("dqn", 1.0, 4, capacity=100, cutoff=True, wind=5)
    assert name == "sb3_dqn_beta1_tank100_cutoff_wind5_seed4"


def test_train_script_with_cutoff_and_wind(tmp_path):
    out = tmp_path / "run"
    train_sb3_penalty.main(
        ["--algo", "ppo", "--beta", "1", "--capacity", "100", "--cutoff", "--wind", "5",
         "--total-steps", "1024", "--n-envs", "1", "--eval-every", "1024", "--eval-episodes",
         "2", "--out-dir", str(out)]
    )  # fmt: skip
    with open(out / "eval.json") as f:
        results = json.load(f)
    assert (results["capacity"], results["cutoff"], results["wind"]) == (100, True, 5)
    assert all(fuel <= 100 for fuel in results["sampled"]["episodes"]["fuel"])


def test_progress_logs_return_without_penalty(tmp_path):
    # Monitor's "r" is the shaped return, raw_return the one without the penalty
    episodes = [
        {"r": -150.0, "l": 100, "fuel_used": 50.0, "raw_return": -100.0},
        {"r": -50.0, "l": 300, "fuel_used": 150.0, "raw_return": 100.0},
    ]
    logger = ProgressLogger(tmp_path / "progress.csv")
    logger.model = SimpleNamespace(ep_info_buffer=episodes)
    logger.num_timesteps = 4096
    logger._on_rollout_end()

    # the plain tank env (no raw_return) still logs Monitor's return
    plain = ProgressLogger(tmp_path / "plain.csv")
    plain.model = SimpleNamespace(ep_info_buffer=[{"r": -150.0, "l": 100, "fuel_used": 50.0}])
    plain.num_timesteps = 4096
    plain._on_rollout_end()

    with open(tmp_path / "progress.csv") as f:
        row = next(csv.DictReader(f))
    assert float(row["mean_return"]) == 0.0
    assert float(row["mean_cost"]) == 100.0
    assert float(row["mean_length"]) == 200.0
    with open(tmp_path / "plain.csv") as f:
        assert float(next(csv.DictReader(f))["mean_return"]) == -150.0
