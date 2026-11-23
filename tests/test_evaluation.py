import csv
import json
import math
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from fuel_lander.envs.fuel import MAIN_ENGINE, make_fuel_lander
from fuel_lander.evaluation import episodes
from fuel_lander.evaluation.callbacks import (
    EVAL_COLUMNS,
    MONITOR_KWARGS,
    EvalLogger,
    ProgressLogger,
)
from fuel_lander.evaluation.stats import mean_ci, read_evaluations, steps_to_success, t_critical
from scripts import summarize_runs

# scripted episodes: (how it ends, steps, fuel used, step at which the tank blocked an engine)
SCRIPTS = {
    "pad": ("pad", 3, 40.0, None),
    "off_pad": ("off_pad", 4, 80.0, None),
    "crash": ("crash", 2, 20.0, None),
    "dry_crash": ("crash", 5, 70.0, 3),
    "timeout": ("timeout", 6, 90.0, None),
}


class ScriptedLander(gym.Env):
    """Stand-in for LunarLander: episode `seed` plays the script order[seed]."""

    observation_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    action_space = gym.spaces.Discrete(4)

    def __init__(self, order):
        self.order = order
        self.helipad_x1, self.helipad_x2 = -1.0, 1.0
        self.lander = SimpleNamespace(awake=True, position=SimpleNamespace(x=0.0))

    def reset(self, seed=None, options=None):
        self.end, self.n_steps, self.fuel, self.blocked_at = SCRIPTS[self.order[seed]]
        self.t = 0
        self.lander.awake = True
        self.lander.position.x = 0.0
        return np.zeros(2, dtype=np.float32), {"fuel_used": 0.0}

    def step(self, action):
        self.t += 1
        last = self.t == self.n_steps
        info = {
            "fuel_used": self.fuel * self.t / self.n_steps,
            "fuel_blocked": self.t == self.blocked_at,
        }
        terminated = last and self.end != "timeout"
        truncated = last and self.end == "timeout"
        if terminated and self.end in ("pad", "off_pad"):
            self.lander.awake = False
            self.lander.position.x = 0.0 if self.end == "pad" else 5.0
        return np.zeros(2, dtype=np.float32), 1.0, terminated, truncated, info


ORDER = ["pad", "off_pad", "crash", "dry_crash", "timeout"]


def test_run_episodes_outcomes():
    stats = episodes.run_episodes(lambda obs: 0, ScriptedLander(ORDER), len(ORDER), seed=0)
    assert stats["success"].tolist() == [True, False, False, False, False]
    assert stats["landed"].tolist() == [True, True, False, False, False]
    assert stats["crash"].tolist() == [False, False, True, True, False]
    assert stats["dry_crash"].tolist() == [False, False, False, True, False]
    assert stats["length"].tolist() == [3, 4, 2, 5, 6]
    assert stats["return"].tolist() == [3.0, 4.0, 2.0, 5.0, 6.0]
    # the fuel the env reports wins over counting actions
    assert stats["fuel"].tolist() == [40.0, 80.0, 20.0, 70.0, 90.0]


def test_summarize_rates_and_violation():
    stats = episodes.run_episodes(lambda obs: 0, ScriptedLander(ORDER), len(ORDER), seed=0)
    summary = episodes.summarize(stats, cost_limit=70)
    assert summary["success_rate"] == pytest.approx(0.2)
    assert summary["landed_rate"] == pytest.approx(0.4)
    assert summary["crash_rate"] == pytest.approx(0.4)
    assert summary["dry_crash_rate"] == pytest.approx(0.2)
    assert summary["mean_fuel"] == pytest.approx(60.0)
    # 80 and 90 are above d = 70, exactly 70 is not a violation
    assert summary["violation_rate"] == pytest.approx(0.4)
    assert summary["cost_limit"] == 70.0
    assert summary["n_episodes"] == 5


def test_summarize_stays_compatible():
    # stats as older code builds them: no crash keys, no budget
    stats = {key: np.array([1.0, 3.0]) for key in ["return", "length", "success", "fuel"]}
    summary = episodes.summarize(stats)
    assert set(summary) == {"mean_return", "success_rate", "mean_fuel", "mean_length", "n_episodes"}


def test_evaluate_both_modes():
    calls = []

    def act(obs, deterministic):
        calls.append(deterministic)
        return 0

    results = episodes.evaluate(act, lambda: ScriptedLander(ORDER), 5, seed=0, cost_limit=70)
    assert set(results) == {"sampled", "greedy"}
    assert set(calls) == {False, True}
    for summary in results.values():
        assert summary["episodes"]["fuel"] == [40.0, 80.0, 20.0, 70.0, 90.0]
        assert summary["episodes"]["success"] == [True, False, False, False, False]
        assert summary["violation_rate"] == pytest.approx(0.4)
    json.dumps(results)  # must be writable to eval.json


def test_run_episodes_on_real_tank():
    env = make_fuel_lander(capacity=5)
    stats = episodes.run_episodes(lambda obs: MAIN_ENGINE, env, 3)
    assert np.all(stats["fuel"] <= 5)
    for i in range(3):
        assert not (stats["landed"][i] and stats["crash"][i])
        assert stats["success"][i] <= stats["landed"][i]
        assert stats["dry_crash"][i] <= stats["crash"][i]
    # always firing empties a 5-unit tank on the first frames, so any crash is a dry one
    assert np.array_equal(stats["dry_crash"], stats["crash"])


def test_mean_ci():
    mean, half = mean_ci([1.0, 2.0, 3.0])
    assert mean == 2.0
    assert half == pytest.approx(4.303 / math.sqrt(3))
    assert math.isnan(mean_ci([5.0])[1])
    assert mean_ci([1.0, float("nan"), 3.0])[0] == 2.0
    assert all(math.isnan(x) for x in mean_ci([]))


def test_t_critical():
    assert t_critical(4) == 2.776
    assert t_critical(22) == 2.086  # next smaller tabulated value
    assert t_critical(500) == 1.96


def test_steps_to_success():
    steps = [50_000, 100_000, 150_000, 200_000]
    assert steps_to_success(steps, [0.1, 0.65, 0.7, 0.9]) == 150_000
    assert steps_to_success(steps, [0.1, 0.8, 0.5, 0.9]) == 100_000  # first crossing
    assert math.isnan(steps_to_success(steps, [0.1, 0.2, 0.3, 0.4]))
    assert steps_to_success(steps, [0.1, 0.2, 0.5, 0.6], threshold=0.5) == 150_000


def test_sb3_callbacks(tmp_path):
    env = make_vec_env(
        lambda: make_fuel_lander(capacity=260), n_envs=2, seed=0, monitor_kwargs=MONITOR_KWARGS
    )
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=64, n_epochs=1, seed=0, device="cpu")
    progress = ProgressLogger(tmp_path / "progress.csv")
    evals = EvalLogger(
        lambda: make_fuel_lander(capacity=260),
        tmp_path / "evaluations.csv",
        eval_every=512,
        n_episodes=1,
        cost_limit=70,
        best_model_path=tmp_path / "best_model",
    )
    model.learn(1536, callback=[progress, evals])

    rows = read_evaluations(tmp_path / "evaluations.csv")
    assert list(rows) == EVAL_COLUMNS
    assert rows["steps"].tolist() == [512, 1024, 1536]
    assert (tmp_path / "best_model.zip").exists()

    with open(tmp_path / "progress.csv") as f:
        progress_rows = list(csv.DictReader(f))
    assert list(progress_rows[0]) == ["steps", "mean_return", "mean_length", "mean_cost"]
    assert len(progress_rows) == 3  # one per rollout of 2 x 256 steps
    # an untrained lander finishes episodes quickly, so fuel is logged
    assert not math.isnan(float(progress_rows[-1]["mean_cost"]))


def write_run(path, eval_data, success_curve=None):
    path.mkdir(parents=True)
    with open(path / "eval.json", "w") as f:
        json.dump(eval_data, f)
    if success_curve is not None:
        with open(path / "evaluations.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(EVAL_COLUMNS)
            for steps, success in success_curve:
                writer.writerow([steps, success] + [0.0] * (len(EVAL_COLUMNS) - 2))


def mode_summary(success, fuels):
    return {
        "success_rate": success,
        "mean_return": 200.0,
        "mean_fuel": float(np.mean(fuels)),
        "crash_rate": 1 - success,
        "dry_crash_rate": 0.0,
        "episodes": {"fuel": fuels},
    }


def test_summarize_runs(tmp_path):
    write_run(
        tmp_path / "pen_seed0",
        {"sampled": mode_summary(0.8, [60, 80]), "greedy": mode_summary(0.6, [90, 90])},
        success_curve=[(100, 0.5), (200, 0.75)],
    )
    write_run(
        tmp_path / "pen_seed1",
        {"sampled": mode_summary(1.0, [60, 60]), "greedy": mode_summary(0.6, [90, 90])},
        success_curve=[(100, 0.2), (200, 0.4)],
    )
    # older flat format, evaluated greedily
    write_run(
        tmp_path / "old_seed0",
        {"mean_return": 100.0, "success_rate": 0.5, "mean_fuel": 150.0, "mean_length": 300.0},
    )

    label, pattern = summarize_runs.parse_group(str(tmp_path / "pen_seed*"))
    assert label == "pen"
    assert summarize_runs.parse_group("lag 70=runs/x_seed*") == ("lag 70", "runs/x_seed*")

    pen = summarize_runs.summarize_group(
        [tmp_path / "pen_seed0", tmp_path / "pen_seed1"], "sampled", cost_limit=70
    )["summary"]
    assert pen["success_rate"]["mean"] == pytest.approx(0.9)
    assert pen["violation_rate"]["mean"] == pytest.approx(0.25)  # 1/2 and 0/2
    assert pen["steps_to_success"]["mean"] == 200  # only seed 0 reached 70%
    assert pen["steps_to_success"]["n"] == 1

    old = summarize_runs.summarize_group([tmp_path / "old_seed0"], "greedy")["summary"]
    assert old["success_rate"]["mean"] == 0.5
    assert math.isnan(old["violation_rate"]["mean"])
    assert summarize_runs.summarize_group([tmp_path / "old_seed0"], "sampled")["runs"] == {}
