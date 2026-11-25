import gymnasium as gym
import numpy as np
import pytest

from fuel_lander.agents.ppo import PPO
from fuel_lander.envs.fuel import NOOP, make_fuel_lander
from fuel_lander.envs.shield import make_shielded_lander
from fuel_lander.envs.wind import RandomWind, turbulence, wind_kwargs


def levels(env, n, seed=0):
    """Wind levels of n episodes, each one stepped a few times."""
    out = []
    for ep in range(n):
        _, info = env.reset(seed=seed if ep == 0 else None)
        out.append(info["wind_level"])
        for _ in range(5):
            env.step(NOOP)
    return out


def drift(env, seed=0, steps=50):
    """Horizontal position after falling without engines."""
    obs, _ = env.reset(seed=seed)
    for _ in range(steps):
        obs, _, terminated, truncated, _ = env.step(NOOP)
        assert not (terminated or truncated)
    return float(obs[0])


def test_wind_kwargs():
    assert wind_kwargs(0) == {}
    assert wind_kwargs(10) == dict(enable_wind=True, wind_power=10.0, turbulence_power=1.0)
    assert wind_kwargs(5)["turbulence_power"] == 0.5
    with pytest.raises(ValueError):
        wind_kwargs(-1)
    with pytest.raises(ValueError):
        wind_kwargs(25)


def test_fixed_wind_env_starts_like_the_calm_one():
    # The same seed gives the same terrain and the same start, wind or not. reset() already
    # simulates one frame, so the first observation differs by one frame of wind.
    calm = make_fuel_lander(capacity=100)
    windy = make_fuel_lander(capacity=100, **wind_kwargs(15))
    assert windy.unwrapped.wind_power == 15.0
    assert windy.unwrapped.turbulence_power == 1.5
    obs_calm, _ = calm.reset(seed=4)
    obs_windy, _ = windy.reset(seed=4)
    np.testing.assert_allclose(obs_windy, obs_calm, atol=0.02)


def test_wind_pushes_the_lander_sideways():
    calm = drift(make_fuel_lander(capacity=100))
    windy = drift(make_fuel_lander(capacity=100, **wind_kwargs(15)))
    assert abs(windy - calm) > 0.02


def test_random_wind_sets_the_level_of_every_episode():
    env = RandomWind(make_fuel_lander(capacity=100), low=2, high=8)
    base = env.unwrapped
    assert base.enable_wind
    seen = []
    for ep in range(30):
        _, info = env.reset(seed=ep)
        level = info["wind_level"]
        assert 2 <= level <= 8
        assert base.wind_power == level
        assert base.turbulence_power == turbulence(level)
        _, _, _, _, info = env.step(NOOP)
        assert info["wind_level"] == level
        seen.append(level)
    # spread over the range, not one value
    assert min(seen) < 3.5 and max(seen) > 6.5


def test_random_wind_is_reproducible():
    first = levels(RandomWind(make_fuel_lander(capacity=100), 0, 10), 8, seed=3)
    again = levels(RandomWind(make_fuel_lander(capacity=100), 0, 10), 8, seed=3)
    other = levels(RandomWind(make_fuel_lander(capacity=100), 0, 10), 8, seed=4)
    assert first == again
    assert first != other
    assert len(set(first)) == 8  # resets without a seed keep drawing new levels


def test_random_wind_does_not_change_the_start_or_the_observation():
    plain = make_fuel_lander(capacity=100)
    env = RandomWind(make_fuel_lander(capacity=100), 0, 20)
    assert env.observation_space == plain.observation_space
    obs_plain, _ = plain.reset(seed=6)
    obs, _ = env.reset(seed=6)
    np.testing.assert_allclose(obs, obs_plain, atol=0.02)


def test_zero_range_is_the_calm_env():
    calm = make_fuel_lander(capacity=100)
    env = RandomWind(make_fuel_lander(capacity=100), low=0, high=0)
    obs_calm, _ = calm.reset(seed=2)
    obs, info = env.reset(seed=2)
    assert info["wind_level"] == 0.0
    for _ in range(60):
        obs_calm, reward_calm, _, _, _ = calm.step(NOOP)
        obs, reward, _, _, _ = env.step(NOOP)
    np.testing.assert_array_equal(obs, obs_calm)
    assert reward == reward_calm


def test_random_wind_moves_the_lander():
    calm = drift(make_fuel_lander(capacity=100))
    windy = drift(RandomWind(make_fuel_lander(capacity=100), low=15, high=15))
    assert abs(windy - calm) > 0.02


def test_curriculum_widens_the_range():
    env = RandomWind(
        make_fuel_lander(capacity=100), low=0, high=5, final_high=15, curriculum_steps=200
    )
    assert env.current_high == 5.0

    early = levels(env, 10)  # 50 steps
    assert max(early) <= 5 + 10 * 50 / 200
    assert env.current_high == pytest.approx(5 + 10 * 50 / 200)

    levels(env, 40, seed=None)  # 200 more steps, the curriculum is over
    assert env.current_high == 15.0
    late = levels(env, 60, seed=None)
    assert max(late) <= 15
    assert max(late) > 10  # levels the first range never gave
    assert min(late) < 5  # calm episodes are still part of the mix


def test_invalid_ranges():
    env = make_fuel_lander(capacity=100)
    with pytest.raises(ValueError):
        RandomWind(env, low=5, high=2)
    with pytest.raises(ValueError):
        RandomWind(env, low=-1, high=2)
    with pytest.raises(ValueError):
        RandomWind(env, low=0, high=25)
    with pytest.raises(ValueError):
        RandomWind(env, low=0, high=10, final_high=5, curriculum_steps=100)
    with pytest.raises(ValueError):
        RandomWind(env, low=0, high=5, final_high=15)  # no curriculum_steps


def test_works_on_the_original_env_and_with_the_shield():
    env = RandomWind(gym.make("LunarLander-v3"), 0, 10)
    obs, info = env.reset(seed=0)
    assert obs.shape == (8,) and 0 <= info["wind_level"] <= 10

    env = RandomWind(make_shielded_lander(capacity=100), 0, 10)
    env.reset(seed=0)
    _, _, _, _, info = env.step(NOOP)
    assert "shield_active" in info and "fuel_cost" in info and "wind_level" in info
    assert env.get_wrapper_attr("fuel_remaining") == 100.0


def test_works_with_our_ppo():
    def make_env():
        return RandomWind(make_fuel_lander(capacity=60), 0, 5, final_high=15, curriculum_steps=64)

    agent = PPO(make_env, n_envs=2, n_steps=128, batch_size=32, n_epochs=2, seed=0)
    rollout = agent.collect_rollout()
    assert rollout["obs"].shape == (128, 2, 9)
    assert all(env.current_high == 15.0 for env in agent.envs)
    stats = agent.update(rollout)
    assert all(np.isfinite(v) for v in stats.values())
