import json

import pytest

from scripts import evaluate_models, train_ppo, train_ppo_lagrangian

SHORT_RUN = ["--total-steps", "1024", "--n-envs", "1", "--eval-episodes", "2",
             "--capacity", "100", "--cost-limit", "70", "--cutoff", "--wind", "5"]  # fmt: skip


def test_same_episodes_give_the_results_of_training(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    train_ppo.main(SHORT_RUN)
    train_ppo.main(SHORT_RUN + ["--seed", "1"])
    # 8 observations and a shield: the env has to be built from the eval.json of the run
    train_ppo_lagrangian.main(SHORT_RUN + ["--no-fuel-obs", "--shield"])
    capsys.readouterr()

    # the seed and the number of episodes of the test at the end of training
    patterns = ["runs/ppo_tank100_cutoff_wind5_seed*", "runs/ppo_lag_*"]
    evaluate_models.main(patterns + ["--episodes", "2", "--seed", "10000", "--out", "out.json"])
    with open("out.json") as f:
        results = json.load(f)

    assert list(results["groups"]) == patterns
    plain, lag = results["groups"].values()
    assert list(plain) == [f"runs/ppo_tank100_cutoff_wind5_seed{seed}" for seed in (0, 1)]
    assert list(lag) == ["runs/ppo_lag_tank100_d70_shield_nofuelobs_cutoff_wind5_seed0"]
    for run_dir, again in {**plain, **lag}.items():
        with open(f"{run_dir}/eval.json") as f:
            trained = json.load(f)
        for mode in ("sampled", "greedy"):
            assert again[mode] == trained[mode]

    printed = capsys.readouterr().out
    assert "2 agents x 2 episodes from seed 10000" in printed
    assert "1 agents x 2 episodes from seed 10000" in printed


def test_other_episodes_and_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train_ppo.main(SHORT_RUN)
    evaluate_models.main(["runs/ppo_*", "--episodes", "3", "--cost-limit", "50"])
    with open("runs/model_eval.json") as f:
        results = json.load(f)
    assert results["episodes_per_agent"] == 3 and results["seed"] == 30_000
    (run,) = results["groups"]["runs/ppo_*"].values()
    assert run["sampled"]["n_episodes"] == 3
    assert run["sampled"]["cost_limit"] == 50

    with pytest.raises(SystemExit):
        evaluate_models.main(["runs/nothing_*"])


def test_env_without_a_tank():
    env = evaluate_models.env_maker({"capacity": None, "wind": 0.0})()
    assert env.observation_space.shape == (8,)
    env = evaluate_models.env_maker({"capacity": 100.0, "cutoff": True, "wind": 5.0})()
    assert env.observation_space.shape == (9,)
    env = evaluate_models.env_maker({"capacity": 100.0, "observe_fuel": False})()
    assert env.observation_space.shape == (8,)
