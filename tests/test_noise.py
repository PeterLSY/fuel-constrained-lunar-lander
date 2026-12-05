import gymnasium as gym
import numpy as np
import pytest

from fuel_lander.envs.continuous import make_continuous_fuel_lander
from fuel_lander.envs.fuel import MAIN_ENGINE, NOOP, make_fuel_lander
from fuel_lander.envs.noise import SensorNoise
from fuel_lander.envs.shield import FuelShield, make_shielded_lander
from fuel_lander.envs.wind import wind_kwargs
from fuel_lander.evaluation.episodes import run_episodes


def rollout(env, actions, seed=0):
    """Observations, rewards and infos of a fixed action sequence."""
    obs, info = env.reset(seed=seed)
    out = [(obs, 0.0, info)]
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        assert not (terminated or truncated)
        out.append((obs, reward, info))
    return out


ACTIONS = [NOOP, MAIN_ENGINE, 1, 3, MAIN_ENGINE, NOOP] * 8


def test_only_position_and_velocity_are_noisy():
    clean = rollout(make_fuel_lander(capacity=100), ACTIONS)
    noisy = rollout(SensorNoise(make_fuel_lander(capacity=100), std=0.05), ACTIONS)

    diffs = np.array([n[0] - c[0] for n, c in zip(noisy, clean)])
    assert np.all(diffs[:, :4] != 0)
    np.testing.assert_array_equal(diffs[:, 4:], 0.0)  # angle, spin, legs, fuel
    assert noisy[0][0].dtype == np.float32 and noisy[0][0].shape == (9,)


def test_the_lander_flies_as_before():
    # same actions: same true state, reward and fuel, only the observation differs
    clean = rollout(make_fuel_lander(capacity=100, **wind_kwargs(10)), ACTIONS)
    noisy = rollout(SensorNoise(make_fuel_lander(capacity=100, **wind_kwargs(10)), 0.2), ACTIONS)
    for (obs_c, reward_c, info_c), (_, reward_n, info_n) in zip(clean, noisy):
        np.testing.assert_array_equal(info_n["true_observation"], obs_c)
        assert reward_n == reward_c
        assert info_n["fuel_used"] == info_c["fuel_used"]


def test_noise_has_the_requested_size():
    env = SensorNoise(make_fuel_lander(capacity=1000), std=0.05, velocity_std=0.2)
    errors = []
    for seed in range(40):
        obs, info = env.reset(seed=seed)
        for _ in range(50):
            obs, _, _, _, info = env.step(NOOP)
            errors.append(obs[:4] - info["true_observation"][:4])
    errors = np.array(errors)
    np.testing.assert_allclose(errors.mean(axis=0), 0.0, atol=0.02)
    np.testing.assert_allclose(errors.std(axis=0), [0.05, 0.05, 0.2, 0.2], rtol=0.1)


def test_velocity_std_defaults_to_std():
    env = SensorNoise(make_fuel_lander(capacity=100), std=0.1)
    np.testing.assert_array_equal(env.std, [0.1, 0.1, 0.1, 0.1])


def test_zero_noise_changes_nothing():
    clean = rollout(make_fuel_lander(capacity=100), ACTIONS)
    same = rollout(SensorNoise(make_fuel_lander(capacity=100), std=0.0), ACTIONS)
    for (obs_c, _, _), (obs_s, _, _) in zip(clean, same):
        np.testing.assert_array_equal(obs_s, obs_c)


def test_noise_is_reproducible():
    first = rollout(SensorNoise(make_fuel_lander(capacity=100), 0.05), ACTIONS, seed=3)
    again = rollout(SensorNoise(make_fuel_lander(capacity=100), 0.05), ACTIONS, seed=3)
    other = rollout(SensorNoise(make_fuel_lander(capacity=100), 0.05), ACTIONS, seed=4)
    for (a, _, _), (b, _, _) in zip(first, again):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[5][0], other[5][0])

    # a reset without a seed goes on with new noise
    env = SensorNoise(make_fuel_lander(capacity=100), 0.05)
    obs_a, info_a = env.reset(seed=3)
    obs_b, info_b = env.reset()
    noise_a = obs_a - info_a["true_observation"]
    noise_b = obs_b - info_b["true_observation"]
    assert not np.array_equal(noise_a, noise_b)


def test_cutoff_and_outer_noise_use_the_true_state():
    # around the finished env the shield does not see the noise: it acts exactly as without
    plain = make_shielded_lander(capacity=70, cutoff=True)
    noisy = SensorNoise(make_shielded_lander(capacity=70, cutoff=True), std=0.3)
    plain.reset(seed=1)
    noisy.reset(seed=1)
    for action in [MAIN_ENGINE] * 30 + [NOOP] * 20:
        _, _, _, _, info_p = plain.step(action)
        _, _, _, _, info_n = noisy.step(action)
        assert info_n["shield_action"] == info_p["shield_action"]
        assert info_n["shield_reserve"] == info_p["shield_reserve"]


def test_shield_on_top_gets_the_noisy_sensors():
    plain = make_shielded_lander(capacity=70)
    noisy = FuelShield(SensorNoise(make_fuel_lander(capacity=70), std=0.3))
    plain.reset(seed=1)
    noisy.reset(seed=1)
    reserves = []
    for _ in range(10):
        _, _, _, _, info_p = plain.step(NOOP)
        _, _, _, _, info_n = noisy.step(NOOP)
        reserves.append(info_n["shield_reserve"] - info_p["shield_reserve"])
    assert np.abs(reserves).max() > 1.0
    assert noisy.get_wrapper_attr("fuel_remaining") == 70.0


def test_works_on_the_original_and_the_continuous_env():
    env = SensorNoise(gym.make("LunarLander-v3"), 0.05)
    obs, info = env.reset(seed=0)
    assert obs.shape == (8,) and not np.array_equal(obs, info["true_observation"])

    env = SensorNoise(make_continuous_fuel_lander(capacity=100, cutoff=True), 0.05)
    obs, _ = env.reset(seed=0)
    obs, _, _, _, info = env.step(np.array([1.0, 0.0], dtype=np.float32))
    assert obs.shape == (9,) and info["fuel_cost"] > 0


def test_evaluation_still_measures_the_true_landing():
    # run_episodes reads success and fuel from the simulation, not from the observation
    def pilot(obs):
        return MAIN_ENGINE if obs[3] < -0.3 else NOOP

    clean = run_episodes(pilot, make_fuel_lander(capacity=100, cutoff=True), 5, seed=7)
    noisy = run_episodes(
        pilot, SensorNoise(make_fuel_lander(capacity=100, cutoff=True), 0.2), 5, seed=7
    )
    assert set(noisy) == set(clean)
    # the pilot sees other numbers, so it flies differently
    assert not np.array_equal(noisy["fuel"], clean["fuel"])


def test_invalid_arguments():
    with pytest.raises(ValueError):
        SensorNoise(make_fuel_lander(capacity=100), std=-0.1)
    with pytest.raises(ValueError):
        SensorNoise(make_fuel_lander(capacity=100), std=0.1, velocity_std=-1)
