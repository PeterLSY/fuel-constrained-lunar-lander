import gymnasium as gym
import numpy as np
import pytest
import torch

from fuel_lander.agents.ppo import PPO, ActorCritic, compute_gae, load_actor_critic


def make_env():
    return gym.make("LunarLander-v3")


def test_gae_lambda_one_gives_discounted_return():
    # one env, three steps, episode ends on the last step
    rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    values = np.array([[0.5], [0.4], [0.3]], dtype=np.float32)
    dones = np.array([[0.0], [0.0], [1.0]], dtype=np.float32)
    last_values = np.array([10.0], dtype=np.float32)  # must be ignored, episode is over

    adv, ret = compute_gae(rewards, values, dones, last_values, gamma=0.9, gae_lambda=1.0)

    expected = np.array([1 + 0.9 * 2 + 0.81 * 3, 2 + 0.9 * 3, 3.0])
    np.testing.assert_allclose(ret[:, 0], expected, rtol=1e-5)
    np.testing.assert_allclose(adv[:, 0], expected - values[:, 0], rtol=1e-5)


def test_gae_lambda_zero_gives_td_error():
    rewards = np.array([[1.0], [2.0]], dtype=np.float32)
    values = np.array([[0.5], [0.4]], dtype=np.float32)
    dones = np.zeros((2, 1), dtype=np.float32)
    last_values = np.array([2.0], dtype=np.float32)

    adv, _ = compute_gae(rewards, values, dones, last_values, gamma=0.9, gae_lambda=0.0)

    # not done at the end, so the last step bootstraps from last_values
    expected = [1 + 0.9 * 0.4 - 0.5, 2 + 0.9 * 2.0 - 0.4]
    np.testing.assert_allclose(adv[:, 0], expected, rtol=1e-5)


def test_gae_does_not_leak_across_episodes():
    # episode ends at step 0, so step 0 must not see anything from step 1
    rewards = np.array([[1.0], [100.0]], dtype=np.float32)
    values = np.array([[0.0], [50.0]], dtype=np.float32)
    dones = np.array([[1.0], [0.0]], dtype=np.float32)
    last_values = np.array([7.0], dtype=np.float32)

    adv, _ = compute_gae(rewards, values, dones, last_values, gamma=0.99, gae_lambda=0.95)

    assert adv[0, 0] == pytest.approx(1.0)


def test_actor_critic_shapes():
    net = ActorCritic(obs_dim=8, n_actions=4)
    obs = torch.zeros(5, 8)
    assert net.dist(obs).logits.shape == (5, 4)
    assert net.value(obs).shape == (5,)


def test_short_training_run():
    agent = PPO(make_env, n_envs=2, n_steps=64, batch_size=32, n_epochs=2, seed=0)
    before = [p.clone() for p in agent.net.parameters()]

    rollout = agent.collect_rollout()
    assert rollout["obs"].shape == (64, 2, 8)
    assert rollout["advantages"].shape == (64, 2)
    assert agent.total_steps == 128

    stats = agent.update(rollout)
    assert all(np.isfinite(v) for v in stats.values())
    changed = [not torch.equal(b, p) for b, p in zip(before, agent.net.parameters())]
    assert any(changed)


def test_save_and_load(tmp_path):
    agent = PPO(make_env, n_envs=1, n_steps=16, seed=0)
    path = tmp_path / "model.pt"
    agent.save(path)
    net = load_actor_critic(path)

    obs = torch.randn(10, 8)
    with torch.no_grad():
        assert torch.equal(net.actor(obs), agent.net.actor(obs))
        assert torch.equal(net.critic(obs), agent.net.critic(obs))
