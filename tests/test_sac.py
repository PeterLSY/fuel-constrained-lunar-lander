import json
import math

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Normal, TanhTransform, TransformedDistribution

from fuel_lander.agents.sac import SAC, Actor, QNetwork, ReplayBuffer, load_actor, soft_update
from fuel_lander.agents.sac_lagrangian import SACLagrangian
from fuel_lander.envs.continuous import ContinuousFuelWrapper, make_continuous_fuel_lander
from fuel_lander.evaluation.periodic import PeriodicEval
from fuel_lander.evaluation.stats import read_evaluations
from scripts import summarize_runs, train_sac


def make_env():
    return make_continuous_fuel_lander(capacity=100)


def small_agent(cls=SAC, **kwargs):
    settings = dict(batch_size=32, buffer_size=1000, learning_starts=50, hidden=(32, 32), seed=0)
    settings.update(kwargs)
    return cls(make_env, **settings)


def test_actor_log_prob_has_the_tanh_correction():
    torch.manual_seed(0)
    actor = Actor(obs_dim=9, action_dim=2, hidden=(32, 32))
    obs = torch.randn(16, 9)
    actions, logps = actor.sample(obs)
    assert actions.shape == (16, 2) and logps.shape == (16,)
    assert actions.abs().max() < 1.0

    mean, log_std = actor(obs)
    dist = TransformedDistribution(Normal(mean, log_std.exp()), [TanhTransform()])
    torch.testing.assert_close(logps, dist.log_prob(actions).sum(-1), atol=1e-4, rtol=1e-4)
    assert actor.mean_action(obs).abs().max() < 1.0


def test_replay_buffer_keeps_the_newest():
    buffer = ReplayBuffer(capacity=3, obs_dim=2, action_dim=1, seed=0)
    for i in range(5):
        buffer.add([i, i], [i], reward=i, cost=10 * i, next_obs=[i + 1, i + 1], done=i == 4)
    assert buffer.size == 3
    assert sorted(buffer.rewards.tolist()) == [2.0, 3.0, 4.0]

    batch = buffer.sample(8)
    assert batch["obs"].shape == (8, 2) and batch["actions"].shape == (8, 1)
    assert batch["rewards"].shape == (8,)
    # every field belongs to the same transition
    torch.testing.assert_close(batch["costs"], 10 * batch["rewards"])
    torch.testing.assert_close(batch["next_obs"][:, 0], batch["rewards"] + 1)
    torch.testing.assert_close(batch["dones"], (batch["rewards"] == 4).float())


def test_soft_update():
    source, target = QNetwork(3, 1, (4,)), QNetwork(3, 1, (4,))
    before = [p.clone() for p in target.parameters()]
    soft_update(target, source, tau=0.25)
    for old, new, src in zip(before, target.parameters(), source.parameters()):
        torch.testing.assert_close(new, 0.75 * old + 0.25 * src)


def test_random_actions_and_no_update_before_learning_starts():
    agent = small_agent(learning_starts=40)
    before = [p.clone() for p in agent.actor.parameters()]
    agent.learn(40, verbose=False)
    assert agent.total_steps == 40 and agent.buffer.size == 40
    assert all(torch.equal(b, p) for b, p in zip(before, agent.actor.parameters()))
    # uniform random actions fill the whole range, the untrained policy stays near 0
    assert np.abs(agent.buffer.actions[:40]).max() > 0.9


def test_short_training_run():
    agent = small_agent()
    before = {
        "actor": [p.clone() for p in agent.actor.parameters()],
        "q1": [p.clone() for p in agent.q1.parameters()],
        "q1_target": [p.clone() for p in agent.q1_target.parameters()],
    }
    agent.learn(120, verbose=False)
    assert agent.total_steps == 120

    stats = agent.update()
    assert set(stats) == set(agent.stat_names())
    assert all(np.isfinite(v) for v in stats.values())
    for name, old in before.items():
        new = list(getattr(agent, name).parameters())
        assert any(not torch.equal(a, b) for a, b in zip(old, new)), name
    assert agent.alpha != 1.0  # the entropy coefficient is tuned as well


def test_time_limit_is_not_stored_as_done():
    def short_episodes():
        return gym.make("LunarLander-v3", continuous=True, max_episode_steps=5)

    agent = SAC(short_episodes, batch_size=8, buffer_size=100, learning_starts=1000, seed=0)
    agent.learn(20, verbose=False)
    assert len(agent.recent_lengths) == 4 and set(agent.recent_lengths) == {5}
    # nothing crashes within 5 steps, so every end was the time limit
    assert agent.buffer.dones[:20].sum() == 0


def test_predict():
    agent = small_agent()
    obs, _ = make_env().reset(seed=0)
    greedy = agent.predict(obs)
    assert greedy.shape == (2,) and np.abs(greedy).max() <= 1.0
    np.testing.assert_array_equal(agent.predict(obs), greedy)

    torch.manual_seed(0)
    first = agent.predict(obs, deterministic=False)
    second = agent.predict(obs, deterministic=False)
    assert not np.array_equal(first, second)


def test_cost_critic_learns_the_cost():
    agent = small_agent(cost_critic=True)
    before = [p.clone() for p in agent.qc.parameters()]
    agent.learn(120, verbose=False)
    assert "cost_critic_loss" in agent.stat_names()
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.qc.parameters()))
    # FuelWrapper's cost ends up in the buffer
    assert agent.buffer.costs[:120].max() > 0


def test_save_and_load(tmp_path):
    agent = small_agent()
    path = tmp_path / "model.pt"
    agent.save(path)
    actor = load_actor(path)
    obs = torch.randn(10, 9)
    with torch.no_grad():
        assert torch.equal(actor.mean_action(obs), agent.actor.mean_action(obs))


def test_lagrangian_dual_ascent_per_episode():
    agent = small_agent(SACLagrangian, cost_limit=70, lambda_lr=0.01)
    assert agent.lam == 0.0
    agent.episode_finished(90)
    assert agent.lam == pytest.approx(0.2)
    agent.episode_finished(60)
    assert agent.lam == pytest.approx(0.1)
    agent.episode_finished(10)
    assert agent.lam == 0.0  # never negative


def test_lagrangian_actor_objective_adds_the_cost():
    agent = small_agent(SACLagrangian, cost_limit=70, lambda_init=1.5)
    plain = SAC.actor_objective
    obs, actions, logps = torch.randn(6, 9), torch.rand(6, 2) * 2 - 1, torch.randn(6)
    alpha = torch.tensor(0.3)
    with torch.no_grad():
        expected = plain(agent, obs, actions, logps, alpha) + 1.5 * agent.qc(obs, actions)
        torch.testing.assert_close(agent.actor_objective(obs, actions, logps, alpha), expected)
        agent.lam = 0.0
        torch.testing.assert_close(
            agent.actor_objective(obs, actions, logps, alpha),
            plain(agent, obs, actions, logps, alpha),
        )


def test_lagrangian_skips_the_random_episodes(tmp_path):
    def short_episodes():
        env = gym.make("LunarLander-v3", continuous=True, max_episode_steps=10)
        return ContinuousFuelWrapper(env, capacity=100)

    # a budget of 0 raises lambda after every episode that burned anything
    agent = SACLagrangian(
        short_episodes,
        cost_limit=0.0,
        lambda_lr=1.0,
        batch_size=8,
        buffer_size=200,
        learning_starts=30,
        hidden=(16, 16),
        seed=0,
    )
    agent.learn(30, verbose=False)
    assert len(agent.recent_costs) == 3 and sum(agent.recent_costs) > 0
    assert agent.lam == 0.0
    agent.learn(60, log_path=tmp_path / "progress.csv", verbose=False, log_every=20)
    assert agent.lam > 0.0
    with open(tmp_path / "progress.csv") as f:
        assert "lambda" in f.readline().strip().split(",")


def test_progress_and_periodic_eval(tmp_path):
    agent = small_agent(learning_starts=60)
    log_path = tmp_path / "progress.csv"
    evals = PeriodicEval(make_env, tmp_path / "evaluations.csv", eval_every=50, n_episodes=1)
    agent.learn(130, log_path=log_path, verbose=False, callback=evals, log_every=25)
    evals.finish(agent)

    with open(tmp_path / "progress.csv") as f:
        rows = [line.strip().split(",") for line in f]
    # the first rows are written before any update and still have every column
    assert all(len(row) == len(rows[0]) for row in rows)
    assert [int(row[0]) for row in rows[1:]] == [25, 50, 75, 100, 125, 130]
    assert read_evaluations(tmp_path / "evaluations.csv")["steps"].tolist() == [50, 100, 130]


def test_train_script(tmp_path):
    short_run = ["--total-steps", "400", "--eval-every", "200", "--eval-episodes", "2",
                 "--capacity", "100", "--cutoff", "--wind", "5", "--threads", "1"]  # fmt: skip
    runs = {
        "sac": short_run,
        "penalty": short_run + ["--beta", "0.3", "--cost-limit", "70"],
        "lag": short_run + ["--lagrangian", "--cost-limit", "70"],
    }
    for name, args in runs.items():
        out = tmp_path / name
        train_sac.main(args + ["--out-dir", str(out)])
        for file in ["progress.csv", "evaluations.csv", "model.pt", "eval.json"]:
            assert (out / file).exists(), file
        with open(out / "eval.json") as f:
            results = json.load(f)
        assert results["cutoff"] is True and results["wind"] == 5
        assert results["sampled"]["n_episodes"] == 2
        assert (results["final_lambda"] is not None) == (name == "lag")
        metrics = summarize_runs.run_metrics(out, "sampled", cost_limit=70)
        assert not math.isnan(metrics["mean_fuel"])
        assert not math.isnan(metrics["violation_rate"])

    with open(tmp_path / "penalty" / "eval.json") as f:
        assert json.load(f)["beta"] == 0.3


def test_train_script_names_and_checks(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    short_run = ["--total-steps", "200", "--eval-episodes", "1", "--threads", "1"]
    tank = ["--capacity", "100", "--cutoff", "--wind", "5"]
    train_sac.main(short_run)
    train_sac.main(short_run + tank + ["--beta", "0.3"])
    train_sac.main(short_run + tank + ["--lagrangian", "--cost-limit", "70"])
    names = sorted(p.name for p in (tmp_path / "runs").iterdir())
    assert names == [
        "sac_lag_tank100_d70_cutoff_wind5_seed0",
        "sac_seed0",
        "sac_tank100_beta0.3_cutoff_wind5_seed0",
    ]

    for bad in (
        ["--cutoff"],  # no tank
        ["--beta", "0.3"],
        ["--capacity", "100", "--lagrangian"],  # no budget
        ["--capacity", "100", "--lagrangian", "--cost-limit", "70", "--beta", "0.3"],
    ):
        with pytest.raises(SystemExit):
            train_sac.main(short_run + bad)
