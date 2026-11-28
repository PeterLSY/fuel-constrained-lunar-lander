import json
import math

import pytest
import torch

from fuel_lander.agents.ppo import PPO
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.envs.shield import MARGIN
from fuel_lander.evaluation.callbacks import EVAL_COLUMNS
from fuel_lander.evaluation.periodic import PeriodicEval
from fuel_lander.evaluation.stats import read_evaluations
from scripts import compare_ppo_sb3, summarize_runs, train_ppo, train_ppo_lagrangian


def make_env():
    return make_fuel_lander(capacity=260)


def make_agent():
    # one update is 2 x 64 = 128 steps
    return PPO(make_env, n_envs=2, n_steps=64, batch_size=32, n_epochs=1, seed=0)


def test_periodic_eval_rows(tmp_path):
    path = tmp_path / "evaluations.csv"
    agent = make_agent()
    evals = PeriodicEval(make_env, path, eval_every=200, n_episodes=1, cost_limit=70)
    agent.learn(640, verbose=False, callback=evals)
    evals.finish(agent)

    rows = read_evaluations(path)
    assert list(rows) == EVAL_COLUMNS
    # 200, 400 and 600 are passed by the updates that end at 256, 512 and 640 steps.
    # The last one is the end of training, so finish has nothing left to do.
    assert rows["steps"].tolist() == [256, 512, 640]
    assert all(v in (0.0, 1.0) for v in rows["violation_rate"])  # one episode per test


def test_finish_logs_the_final_policy(tmp_path):
    path = tmp_path / "evaluations.csv"
    agent = make_agent()
    evals = PeriodicEval(make_env, path, eval_every=10_000, n_episodes=1)
    agent.learn(256, verbose=False, callback=evals)
    assert read_evaluations(path) == {}

    evals.finish(agent)
    evals.finish(agent)  # a second call must not add another row
    rows = read_evaluations(path)
    assert rows["steps"].tolist() == [256]
    # no budget given, so there is no violation rate
    assert math.isnan(rows["violation_rate"][0])


def test_evaluations_do_not_change_training(tmp_path):
    path = tmp_path / "evaluations.csv"
    plain = make_agent()
    plain.learn(384, verbose=False)

    tested = make_agent()
    evals = PeriodicEval(make_env, path, eval_every=128, n_episodes=2)
    tested.learn(384, verbose=False, callback=evals)

    assert len(read_evaluations(path)["steps"]) == 3
    for a, b in zip(plain.net.parameters(), tested.net.parameters()):
        assert torch.equal(a, b)


def test_train_scripts_write_what_summarize_runs_reads(tmp_path):
    short_run = ["--total-steps", "1024", "--n-envs", "1", "--eval-every", "512",
                 "--eval-episodes", "2", "--cost-limit", "70"]  # fmt: skip
    lag = tmp_path / "ppo_lag_d70_seed0"
    train_ppo_lagrangian.main(short_run + ["--out-dir", str(lag)])
    plain = tmp_path / "ppo_tank260_seed0"
    train_ppo.main(short_run + ["--capacity", "260", "--out-dir", str(plain)])

    for out in (lag, plain):
        for name in ["progress.csv", "evaluations.csv", "model.pt", "eval.json"]:
            assert (out / name).exists(), name
        assert read_evaluations(out / "evaluations.csv")["steps"].tolist() == [1024]

        with open(out / "eval.json") as f:
            results = json.load(f)
        assert set(results) >= {"sampled", "greedy"}
        assert results["sampled"]["n_episodes"] == 2

        for mode in ("sampled", "greedy"):
            metrics = summarize_runs.run_metrics(out, mode, cost_limit=70)
            for key in ["success_rate", "mean_fuel", "violation_rate", "crash_rate"]:
                assert not math.isnan(metrics[key]), key
        # a different budget works too, the fuel of every episode is in eval.json
        assert not math.isnan(summarize_runs.run_metrics(out, "sampled", 100)["violation_rate"])


def test_shield_option(tmp_path):
    short_run = ["--total-steps", "1024", "--n-envs", "1", "--eval-episodes", "2",
                 "--capacity", "100", "--cost-limit", "80", "--shield"]  # fmt: skip
    runs = {
        tmp_path / "ppo_lag_d80_shield_seed0": train_ppo_lagrangian,
        tmp_path / "ppo_tank100_shield_seed0": train_ppo,
    }
    for out, script in runs.items():
        script.main(short_run + ["--out-dir", str(out)])
        with open(out / "eval.json") as f:
            results = json.load(f)
        assert results["shield"] is True
        assert results["shield_margin"] == MARGIN  # the shield's own default
        assert results["sampled"]["n_episodes"] == 2

    # there is nothing to shield without a tank
    with pytest.raises(SystemExit):
        train_ppo.main(["--shield", "--out-dir", str(tmp_path / "no_tank")])


def test_cutoff_and_wind_options(tmp_path):
    short_run = ["--total-steps", "1024", "--n-envs", "1", "--eval-episodes", "2",
                 "--capacity", "100", "--cost-limit", "70", "--cutoff", "--wind", "5"]  # fmt: skip
    runs = {
        tmp_path / "ppo_lag_tank100_d70_cutoff_wind5_seed0": train_ppo_lagrangian,
        tmp_path / "ppo_tank100_cutoff_wind5_seed0": train_ppo,
    }
    for out, script in runs.items():
        script.main(short_run + ["--out-dir", str(out)])
        with open(out / "eval.json") as f:
            results = json.load(f)
        assert results["cutoff"] is True
        assert results["wind"] == 5

    # the cut-off is part of the fuel wrapper
    with pytest.raises(SystemExit):
        train_ppo.main(["--cutoff", "--out-dir", str(tmp_path / "no_tank")])


def test_default_run_names(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    short_run = ["--total-steps", "1024", "--n-envs", "1", "--eval-episodes", "2",
                 "--capacity", "100", "--cost-limit", "70", "--cutoff", "--wind", "5"]  # fmt: skip
    train_ppo_lagrangian.main(short_run + ["--shield", "--lambda-kp", "0.02"])
    # a fixed lambda must not land in the directory of a run that learns it
    train_ppo_lagrangian.main(short_run + ["--lambda-lr", "0", "--lambda-init", "2"])
    train_ppo.main(short_run)
    names = sorted(p.name for p in (tmp_path / "runs").iterdir())
    assert names == [
        "ppo_lag_tank100_d70_fixed2_cutoff_wind5_seed0",
        "ppo_lag_tank100_d70_pid_shield_cutoff_wind5_seed0",
        "ppo_tank100_cutoff_wind5_seed0",
    ]
    with open(tmp_path / "runs" / names[0] / "eval.json") as f:
        assert json.load(f)["final_lambda"] == 2.0


def test_pid_options(tmp_path):
    out = tmp_path / "ppo_lag_d70_pid_seed0"
    train_ppo_lagrangian.main(
        ["--total-steps", "1024", "--n-envs", "1", "--eval-episodes", "2", "--cost-limit", "70",
         "--lambda-kp", "0.02", "--lambda-kd", "0.05", "--cost-smoothing", "0.5",
         "--out-dir", str(out)]
    )  # fmt: skip
    with open(out / "eval.json") as f:
        results = json.load(f)
    assert results["lambda_kp"] == 0.02
    assert results["lambda_kd"] == 0.05
    assert results["cost_smoothing"] == 0.5
    assert results["final_lambda"] >= 0.0


def test_train_ppo_without_tank(tmp_path):
    out = tmp_path / "ppo_seed0"
    train_ppo.main(
        ["--total-steps", "1024", "--n-envs", "1", "--eval-episodes", "2", "--out-dir", str(out)]
    )
    with open(out / "eval.json") as f:
        results = json.load(f)
    assert "violation_rate" not in results["greedy"]
    assert results["greedy"]["dry_crash_rate"] == 0.0
    # compare_ppo_sb3 uses the greedy result, like the SB3 reference
    assert compare_ppo_sb3.load_eval(out / "eval.json") == results["greedy"]
