import numpy as np
import pytest
import torch

from fuel_lander.agents.ppo import PPO, load_actor_critic
from fuel_lander.agents.ppo_lagrangian import PPOLagrangian
from fuel_lander.envs.fuel import make_fuel_lander

CAPACITY = 50


def make_env():
    return make_fuel_lander(capacity=CAPACITY)


def make_agent(**kwargs):
    settings = dict(cost_limit=20, n_envs=2, n_steps=64, batch_size=32, n_epochs=2, seed=0)
    settings.update(kwargs)
    return PPOLagrangian(make_env, **settings)


def test_lambda_goes_up_when_over_the_limit():
    agent = make_agent(cost_limit=20, lambda_lr=0.01)
    agent.update_lambda([30.0, 40.0])  # mean 35, 15 over the limit
    assert agent.lam == 0.01 * 15


def test_lambda_goes_down_but_not_below_zero():
    agent = make_agent(cost_limit=20, lambda_lr=0.01, lambda_init=0.5)
    agent.update_lambda([10.0])
    assert np.isclose(agent.lam, 0.4)
    for _ in range(10):
        agent.update_lambda([10.0])
    assert agent.lam == 0.0


def test_lambda_unchanged_without_finished_episodes():
    agent = make_agent(lambda_init=0.3)
    agent.update_lambda([])
    assert agent.lam == 0.3


def test_without_p_and_d_terms_lambda_is_dual_ascent():
    agent = make_agent(cost_limit=20, lambda_lr=0.01)
    expected = 0.0
    for cost in [30.0, 50.0, 5.0, 5.0, 5.0, 25.0]:
        agent.update_lambda([cost])
        expected = max(0.0, expected + 0.01 * (cost - 20))
        assert agent.lam == pytest.approx(expected)
        assert agent.lam == agent.lam_integral


def test_proportional_term():
    agent = make_agent(cost_limit=20, lambda_lr=0.01, lambda_kp=0.1)
    agent.update_lambda([30.0])  # 10 over the limit: integral 0.1, P term 1.0
    assert agent.lam == pytest.approx(1.1)
    agent.update_lambda([20.0])  # at the limit the P term is gone, the integral stays
    assert agent.lam == pytest.approx(0.1)
    agent.update_lambda([15.0])  # 5 under: integral 0.05, P term -0.5, clipped at 0
    assert agent.lam == 0.0
    assert agent.lam_integral == pytest.approx(0.05)


def test_derivative_term_only_acts_on_rising_cost():
    agent = make_agent(cost_limit=20, lambda_lr=0.0, lambda_kd=0.1)
    agent.update_lambda([30.0])  # first rollout, there is no earlier cost
    assert agent.lam == 0.0
    agent.update_lambda([40.0])  # up by 10
    assert agent.lam == pytest.approx(1.0)
    agent.update_lambda([35.0])  # going down
    assert agent.lam == 0.0


def test_cost_smoothing_for_p_term():
    agent = make_agent(cost_limit=20, lambda_lr=0.0, lambda_kp=1.0, cost_smoothing=0.5)
    agent.update_lambda([30.0])  # the first cost is used as it is
    assert agent.lam == pytest.approx(10.0)
    agent.update_lambda([50.0])  # the average moves halfway, to 40
    assert agent.lam == pytest.approx(20.0)


def test_policy_advantages_formula():
    agent = make_agent(lambda_init=0.5)
    rollout = {
        "advantages": np.array([[1.0, 2.0]], dtype=np.float32),
        "cost_advantages": np.array([[4.0, -2.0]], dtype=np.float32),
    }
    expected = [[(1.0 - 0.5 * 4.0) / 1.5, (2.0 + 0.5 * 2.0) / 1.5]]
    np.testing.assert_allclose(agent.policy_advantages(rollout), expected, rtol=1e-6)


def test_rollout_has_cost_data():
    agent = make_agent()
    rollout = agent.collect_rollout()
    assert rollout["cost_advantages"].shape == (64, 2)
    assert rollout["cost_returns"].shape == (64, 2)
    # a tank of 50 cannot give an episode that costs more than 50
    assert all(0.0 <= c <= CAPACITY + 1e-6 for c in rollout["episode_costs"])


def test_update_trains_the_cost_critic():
    agent = make_agent()
    before = [p.clone() for p in agent.net.cost_critic.parameters()]

    stats = agent.update(agent.collect_rollout())

    assert all(np.isfinite(v) for v in stats.values())
    assert "cost_value_loss" in stats and "lambda" in stats
    changed = [not torch.equal(b, p) for b, p in zip(before, agent.net.cost_critic.parameters())]
    assert any(changed)


def test_lambda_zero_updates_the_policy_like_plain_ppo():
    # Same rollout and same starting weights: with lambda = 0 the cost critic must not
    # change what happens to the actor and the reward critic.
    lag = make_agent(cost_limit=1e9)  # limit is never reached, lambda stays 0
    ppo = PPO(make_env, n_envs=2, n_steps=64, batch_size=32, n_epochs=2, seed=0)
    ppo.net.actor.load_state_dict(lag.net.actor.state_dict())
    ppo.net.critic.load_state_dict(lag.net.critic.state_dict())

    rollout = lag.collect_rollout()
    torch.manual_seed(123)
    lag.update(rollout)
    torch.manual_seed(123)
    ppo.update(rollout)

    assert lag.lam == 0.0
    for a, b in zip(lag.net.actor.parameters(), ppo.net.actor.parameters()):
        assert torch.equal(a, b)
    for a, b in zip(lag.net.critic.parameters(), ppo.net.critic.parameters()):
        assert torch.equal(a, b)


def test_save_and_load_with_cost_critic(tmp_path):
    agent = make_agent()
    path = tmp_path / "model.pt"
    agent.save(path)
    net = load_actor_critic(path)

    obs = torch.randn(10, 9)
    with torch.no_grad():
        assert torch.equal(net.actor(obs), agent.net.actor(obs))
        assert torch.equal(net.cost_critic(obs), agent.net.cost_critic(obs))
