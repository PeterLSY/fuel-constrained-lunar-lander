import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from fuel_lander.envs import fuel
from fuel_lander.envs.continuous import (
    ContinuousFuelWrapper,
    engine_power,
    make_continuous_fuel_lander,
)
from fuel_lander.envs.penalty import FuelPenalty
from fuel_lander.evaluation import episodes

OFF = np.array([-1.0, 0.0], dtype=np.float32)
FULL = np.array([1.0, 0.0], dtype=np.float32)
BOTH = np.array([1.0, 1.0], dtype=np.float32)


def plain_env():
    return gym.make("LunarLander-v3", continuous=True)


def test_engine_power_follows_gymnasium():
    assert engine_power([-1.0, 0.0]) == (0.0, 0.0)
    assert engine_power([0.0, 0.5]) == (0.0, 0.0)  # both thresholds have to be passed
    assert engine_power([1.0, 0.0]) == (1.0, 0.0)
    assert engine_power([0.2, 0.0])[0] == pytest.approx(0.6)
    assert engine_power([1e-6, 0.0])[0] == pytest.approx(0.5, abs=1e-5)  # never below 50%
    assert engine_power([0.0, -0.8]) == (0.0, 0.8)
    assert engine_power([0.0, 0.51])[1] == pytest.approx(0.51)
    assert engine_power([2.0, -3.0]) == (1.0, 1.0)  # outside the action range


def test_observation_has_fuel_fraction():
    env = make_continuous_fuel_lander(capacity=50)
    assert env.observation_space.shape == (9,)
    obs, info = env.reset(seed=0)
    assert obs.shape == (9,) and obs.dtype == np.float32
    assert obs[-1] == 1.0
    assert info["fuel_used"] == 0.0 and info["fuel_remaining"] == 50.0

    obs, _, _, _, info = env.step(FULL)
    assert obs[-1] == pytest.approx(49 / 50)
    assert info["fuel_remaining"] == 49.0


def test_first_eight_dims_are_unchanged():
    env, plain = make_continuous_fuel_lander(capacity=200), plain_env()
    env.reset(seed=3)
    plain.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(40):
        action = rng.uniform(-1, 1, size=2).astype(np.float32)
        obs, reward, _, _, _ = env.step(action)
        plain_obs, plain_reward, _, _, _ = plain.step(action)
        np.testing.assert_array_equal(obs[:8], plain_obs)
        assert reward == plain_reward


def test_cost_is_proportional_to_the_power():
    env = make_continuous_fuel_lander(capacity=200)
    env.reset(seed=0)
    used = 0.0
    for action, cost in [
        (FULL, 1.0),
        ([0.2, 0.0], 0.6),
        ([-0.5, 1.0], 0.1),
        ([-0.5, -0.6], 0.06),
        ([-0.5, 0.3], 0.0),
        (BOTH, 1.1),  # both engines can fire in the same frame
    ]:
        _, _, _, _, info = env.step(np.array(action, dtype=np.float32))
        used += cost
        assert info["fuel_cost"] == pytest.approx(cost)
        assert info["fuel_used"] == pytest.approx(used)
        assert not info["fuel_blocked"]
    # at full power the costs are the ones of the discrete env
    assert (fuel.MAIN_COST, fuel.SIDE_COST) == (1.0, 0.1)


def test_empty_tank_switches_the_engine_off():
    env = make_continuous_fuel_lander(capacity=1.2)
    reference = plain_env()
    env.reset(seed=1)
    reference.reset(seed=1)
    env.step(FULL)
    reference.step(FULL)

    # 0.2 left, a frame at full power needs 1.0
    obs, reward, _, _, info = env.step(FULL)
    ref_obs, ref_reward, _, _, _ = reference.step(OFF)
    assert info["fuel_blocked"] and info["fuel_cost"] == 0.0
    assert info["fuel_used"] == pytest.approx(1.0)
    np.testing.assert_array_equal(obs[:8], ref_obs)
    assert reward == ref_reward


def test_main_engine_is_served_first():
    env = make_continuous_fuel_lander(capacity=1.05)
    env.reset(seed=0)
    _, _, _, _, info = env.step(BOTH)  # 1.0 for the main engine, 0.05 left for 0.1
    assert info["fuel_cost"] == pytest.approx(1.0)
    assert info["fuel_blocked"]

    env = make_continuous_fuel_lander(capacity=0.3)
    env.reset(seed=0)
    _, _, _, _, info = env.step(BOTH)  # not enough for the main engine, enough for the side
    assert info["fuel_cost"] == pytest.approx(0.1)
    assert info["fuel_blocked"]


def test_fuel_used_never_exceeds_capacity():
    env = make_continuous_fuel_lander(capacity=5)
    env.reset(seed=0)
    rng = np.random.default_rng(1)
    for _ in range(80):
        _, _, terminated, _, info = env.step(rng.uniform(-1, 1, size=2).astype(np.float32))
        assert info["fuel_used"] <= 5 + 1e-6
        assert info["fuel_remaining"] >= 0.0
        if terminated:
            break


def test_reset_refills_the_tank():
    env = make_continuous_fuel_lander(capacity=10)
    env.reset(seed=0)
    for _ in range(5):
        env.step(FULL)
    assert env.fuel_used == pytest.approx(5.0)
    obs, info = env.reset(seed=1)
    assert env.fuel_used == 0.0 and obs[-1] == 1.0


def land(env, seed=0):
    """Lower the lander onto the pad at a slow constant speed until it stands on both legs."""
    obs, _ = env.reset(seed=seed)
    body = env.unwrapped.lander
    while not (obs[6] and obs[7]):
        body.linearVelocity = (0.0, -1.0)
        body.angle, body.angularVelocity = 0.0, 0.0
        obs, _, _, _, _ = env.step(OFF)
    for _ in range(20):  # let the legs settle
        obs, _, terminated, _, _ = env.step(OFF)
        assert not terminated
    assert fuel.standing_still(obs)
    return obs


def test_cutoff_stops_the_engines_on_the_ground():
    env = make_continuous_fuel_lander(capacity=200, cutoff=True)
    land(env)
    used = env.fuel_used
    for _ in range(100):
        _, _, terminated, _, info = env.step(BOTH)
        assert info["engine_cutoff"]
        assert info["fuel_cost"] == 0.0
        assert not info["fuel_blocked"]
        if terminated:
            break
    assert terminated and not env.unwrapped.lander.awake
    assert env.fuel_used == used


def test_without_cutoff_the_same_pilot_burns_the_tank():
    env = make_continuous_fuel_lander(capacity=200)
    land(env)
    for _ in range(100):
        _, _, terminated, _, info = env.step(FULL)
        assert not info["engine_cutoff"]
        if terminated:
            break
    assert env.fuel_used > 50


def test_cutoff_changes_nothing_in_flight():
    plain = make_continuous_fuel_lander(capacity=200)
    cut = make_continuous_fuel_lander(capacity=200, cutoff=True)
    plain.reset(seed=9)
    cut.reset(seed=9)
    rng = np.random.default_rng(0)
    for _ in range(60):
        action = rng.uniform(-1, 1, size=2).astype(np.float32)
        obs_p, reward_p, _, _, _ = plain.step(action)
        obs_c, reward_c, _, _, info = cut.step(action)
        np.testing.assert_array_equal(obs_c, obs_p)
        assert reward_c == reward_p
        assert not info["engine_cutoff"]


def test_without_fuel_observation_and_wind():
    env = make_continuous_fuel_lander(capacity=50, observe_fuel=False, enable_wind=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,)
    assert env.unwrapped.enable_wind


def test_invalid_arguments():
    with pytest.raises(ValueError):
        ContinuousFuelWrapper(gym.make("LunarLander-v3"), capacity=50)  # discrete actions
    for capacity in (0, -1, float("inf")):
        with pytest.raises(ValueError):
            make_continuous_fuel_lander(capacity=capacity)


def test_action_of_the_caller_is_not_changed():
    env = make_continuous_fuel_lander(capacity=0.3)
    env.reset(seed=0)
    for dtype in (np.float32, np.float64):
        action = np.array([1.0, 0.2], dtype=dtype)
        env.step(action)  # blocked, the wrapper passes on (-1, 0)
        np.testing.assert_array_equal(action, np.array([1.0, 0.2], dtype=dtype))


def test_sb3_env_checker():
    check_env(make_continuous_fuel_lander(capacity=50), skip_render_check=True)


def test_fuel_penalty_on_top():
    env = FuelPenalty(make_continuous_fuel_lander(capacity=50), beta=0.5)
    reference = plain_env()
    env.reset(seed=2)
    reference.reset(seed=2)
    _, reward, _, _, info = env.step(np.array([0.2, 1.0], dtype=np.float32))
    _, ref_reward, _, _, _ = reference.step(np.array([0.2, 1.0], dtype=np.float32))
    assert info["fuel_cost"] == pytest.approx(0.7)
    assert reward == pytest.approx(ref_reward - 0.5 * 0.7)


def test_run_episodes_takes_the_fuel_from_info():
    env = make_continuous_fuel_lander(capacity=30)
    stats = episodes.run_episodes(lambda obs: FULL, env, n_episodes=2, seed=0)
    # full power all the time empties the tank, and nothing more than the tank is counted
    np.testing.assert_allclose(stats["fuel"], 30.0)
