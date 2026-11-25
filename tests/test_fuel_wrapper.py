import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from fuel_lander.agents.ppo import PPO
from fuel_lander.envs import fuel
from fuel_lander.envs.fuel import MAIN_ENGINE, NOOP, FuelWrapper, make_fuel_lander
from fuel_lander.envs.penalty import make_penalized_lander
from fuel_lander.envs.shield import make_shielded_lander
from fuel_lander.evaluation import episodes

LEFT, RIGHT = fuel.SIDE_ENGINES


def run(env, actions, seed=0):
    """Reset with seed, play the actions, return the list of (obs, reward, info)."""
    env.reset(seed=seed)
    out = []
    for action in actions:
        obs, reward, terminated, truncated, info = env.step(action)
        assert not (terminated or truncated)
        out.append((obs, reward, info))
    return out


def test_observation_has_fuel_fraction():
    env = make_fuel_lander(capacity=50)
    assert env.observation_space.shape == (9,)
    assert env.observation_space.low[-1] == 0.0
    assert env.observation_space.high[-1] == 1.0

    obs, info = env.reset(seed=0)
    assert obs.shape == (9,)
    assert obs.dtype == np.float32
    assert obs[-1] == 1.0
    assert info["fuel_used"] == 0.0
    assert info["fuel_remaining"] == 50.0
    assert env.observation_space.contains(obs)

    obs, _, _, _, _ = env.step(MAIN_ENGINE)
    assert obs[-1] == pytest.approx(49 / 50)
    assert env.observation_space.contains(obs)


def test_first_eight_dims_are_unchanged():
    plain = gym.make("LunarLander-v3")
    wrapped = make_fuel_lander(capacity=50)
    obs_plain, _ = plain.reset(seed=3)
    obs_wrapped, _ = wrapped.reset(seed=3)
    np.testing.assert_array_equal(obs_wrapped[:8], obs_plain)


def test_cost_per_action():
    env = make_fuel_lander(capacity=50)
    steps = run(env, [NOOP, MAIN_ENGINE, LEFT, RIGHT, MAIN_ENGINE])
    costs = [info["fuel_cost"] for _, _, info in steps]
    assert costs == [0.0, 1.0, 0.1, 0.1, 1.0]

    _, _, info = steps[-1]
    assert info["fuel_used"] == pytest.approx(2.2)
    assert info["fuel_remaining"] == pytest.approx(47.8)
    assert not any(info["fuel_blocked"] for _, _, info in steps)


def test_empty_tank_turns_firing_into_noop():
    # 3 units: three main-engine frames, after that nothing fires
    wrapped = run(make_fuel_lander(capacity=3), [MAIN_ENGINE] * 5 + [LEFT, RIGHT, NOOP])
    plain = run(gym.make("LunarLander-v3"), [MAIN_ENGINE] * 3 + [NOOP] * 5)

    blocked = [info["fuel_blocked"] for _, _, info in wrapped]
    assert blocked == [False, False, False, True, True, True, True, False]
    assert [info["fuel_cost"] for _, _, info in wrapped][3:] == [0.0] * 5
    assert wrapped[-1][2]["fuel_used"] == 3.0
    assert wrapped[-1][2]["fuel_remaining"] == 0.0

    # same physics and reward as really sending no-ops to the original env
    for (obs_w, reward_w, _), (obs_p, reward_p, _) in zip(wrapped, plain):
        np.testing.assert_array_equal(obs_w[:8], obs_p)
        assert reward_w == reward_p
    assert all(obs[-1] == 0.0 for obs, _, _ in wrapped[2:])


def test_engine_needs_fuel_for_the_whole_frame():
    # 0.5 units is not enough for the main engine, but pays for five side-engine frames
    env = make_fuel_lander(capacity=0.5)
    steps = run(env, [MAIN_ENGINE] + [LEFT] * 6)
    blocked = [info["fuel_blocked"] for _, _, info in steps]
    assert blocked == [True] + [False] * 5 + [True]
    assert steps[-1][2]["fuel_used"] == pytest.approx(0.5)


def test_fuel_used_never_exceeds_capacity():
    env = make_fuel_lander(capacity=7.35)
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    for _ in range(200):
        _, _, terminated, truncated, info = env.step(rng.integers(4))
        assert info["fuel_used"] <= 7.35 + 1e-9
        assert info["fuel_remaining"] >= 0.0
        if terminated or truncated:
            break
    assert info["fuel_used"] > 7.0  # random actions do drain the tank


def test_no_rounding_drift_with_side_engines():
    # 3000 side-engine frames are exactly 300 units, 0.1 added 3000 times is not
    env = FuelWrapper(gym.make("LunarLander-v3"), capacity=300)
    env.reset(seed=0)
    env.side_frames = 2999
    assert env.fuel_remaining == pytest.approx(0.1)

    _, _, _, _, info = env.step(LEFT)
    assert not info["fuel_blocked"]
    assert info["fuel_remaining"] == 0.0
    _, _, _, _, info = env.step(LEFT)
    assert info["fuel_blocked"]


def test_reset_refills_the_tank():
    env = make_fuel_lander(capacity=2)
    run(env, [MAIN_ENGINE] * 3)
    obs, info = env.reset(seed=1)
    assert obs[-1] == 1.0
    assert info["fuel_remaining"] == 2.0

    _, _, _, _, info = env.step(MAIN_ENGINE)
    assert not info["fuel_blocked"]


def test_without_fuel_observation():
    env = make_fuel_lander(capacity=2, observe_fuel=False)
    assert env.observation_space.shape == (8,)
    steps = run(env, [MAIN_ENGINE] * 3)
    assert all(obs.shape == (8,) for obs, _, _ in steps)
    # the tank still works
    assert steps[-1][2]["fuel_blocked"]


def test_wind_settings_are_passed_on():
    env = make_fuel_lander(capacity=10, enable_wind=True, wind_power=10.0, turbulence_power=1.0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (9,)
    assert env.unwrapped.enable_wind
    assert env.unwrapped.wind_power == 10.0


def test_invalid_arguments():
    with pytest.raises(ValueError):
        make_fuel_lander(capacity=0)
    with pytest.raises(ValueError):
        make_fuel_lander(capacity=-5)
    with pytest.raises(ValueError):
        make_fuel_lander(capacity=float("inf"))
    with pytest.raises(ValueError):
        make_fuel_lander(capacity=float("nan"))
    with pytest.raises(ValueError):
        FuelWrapper(gym.make("LunarLander-v3", continuous=True), capacity=100)


def test_costs_match_evaluation_code():
    assert fuel.MAIN_COST == episodes.MAIN_COST
    assert fuel.SIDE_COST == episodes.SIDE_COST
    assert fuel.MAIN_ENGINE == episodes.MAIN_ENGINE
    assert fuel.SIDE_ENGINES == episodes.SIDE_ENGINES


def test_sb3_env_checker():
    check_env(make_fuel_lander(capacity=100))


def test_works_with_our_ppo():
    agent = PPO(lambda: make_fuel_lander(capacity=20), n_envs=2, n_steps=64, batch_size=32, seed=0)
    assert agent.obs_dim == 9

    rollout = agent.collect_rollout()
    assert rollout["obs"].shape == (64, 2, 9)
    fractions = rollout["obs"][:, :, -1]
    assert fractions.min() >= 0.0 and fractions.max() <= 1.0
    assert fractions.min() < 1.0

    stats = agent.update(rollout)
    assert all(np.isfinite(v) for v in stats.values())


def test_run_episodes_counts_only_burned_fuel():
    # a policy that always fires the main engine keeps asking for it after the tank is empty
    stats = episodes.run_episodes(lambda obs: MAIN_ENGINE, make_fuel_lander(capacity=5), 3)
    assert stats["fuel"].tolist() == [5.0, 5.0, 5.0]
    assert (stats["length"] > 5).all()


def test_run_episodes_without_tank_counts_actions():
    stats = episodes.run_episodes(lambda obs: MAIN_ENGINE, gym.make("LunarLander-v3"), 2)
    np.testing.assert_array_equal(stats["fuel"], stats["length"])


def land(env, seed=0):
    """Lower the lander onto the pad at a slow constant speed until it stands on both legs."""
    obs, _ = env.reset(seed=seed)
    body = env.unwrapped.lander
    while not (obs[6] and obs[7]):
        body.linearVelocity = (0.0, -1.0)
        body.angle, body.angularVelocity = 0.0, 0.0
        obs, _, _, _, _ = env.step(NOOP)
    for _ in range(20):  # let the legs settle
        obs, _, terminated, _, _ = env.step(NOOP)
        assert not terminated
    assert fuel.standing_still(obs)
    return obs


def test_standing_still():
    obs = np.zeros(9, dtype=np.float32)
    assert not fuel.standing_still(obs)  # in the air
    obs[6] = 1.0
    assert not fuel.standing_still(obs)  # one leg
    obs[7] = 1.0
    assert fuel.standing_still(obs)
    obs[2] = 0.06
    assert not fuel.standing_still(obs)  # sliding
    obs[2], obs[3] = 0.0, -0.06
    assert not fuel.standing_still(obs)  # still coming down
    obs[3] = -0.04
    assert fuel.standing_still(obs)


def test_cutoff_stops_the_engines_on_the_ground():
    # a pilot that never stops firing: with the cutoff the lander goes to sleep on the pad
    env = make_fuel_lander(capacity=200, cutoff=True)
    land(env)
    used = env.fuel_used
    for _ in range(100):
        _, _, terminated, _, info = env.step(MAIN_ENGINE)
        assert info["engine_cutoff"]
        assert info["fuel_cost"] == 0.0
        assert not info["fuel_blocked"]  # that one is for the empty tank
        if terminated:
            break
    assert terminated and not env.unwrapped.lander.awake
    assert env.fuel_used == used


def test_without_cutoff_the_same_pilot_burns_the_tank():
    # off unless asked for, so results from before the cut-off can be reproduced
    assert FuelWrapper(gym.make("LunarLander-v3"), capacity=200).cutoff is False
    env = make_fuel_lander(capacity=200)
    land(env)
    for _ in range(100):
        _, _, terminated, _, info = env.step(MAIN_ENGINE)
        assert not info["engine_cutoff"]
        if terminated:
            break
    assert env.fuel_used > 50


def test_cutoff_changes_nothing_in_flight():
    plain = make_fuel_lander(capacity=200)
    cut = make_fuel_lander(capacity=200, cutoff=True)
    plain.reset(seed=9)
    cut.reset(seed=9)
    rng = np.random.default_rng(0)
    for _ in range(60):
        action = int(rng.integers(4))
        obs_p, reward_p, _, _, _ = plain.step(action)
        obs_c, reward_c, _, _, info = cut.step(action)
        np.testing.assert_array_equal(obs_c, obs_p)
        assert reward_c == reward_p
        assert not info["engine_cutoff"]


def test_engines_work_again_when_the_lander_moves():
    env = make_fuel_lander(capacity=200, cutoff=True)
    land(env)
    _, _, _, _, info = env.step(MAIN_ENGINE)
    assert info["engine_cutoff"]

    env.unwrapped.lander.linearVelocity = (1.0, 0.0)  # a push, it slides
    _, _, _, _, info = env.step(NOOP)
    _, _, _, _, info = env.step(MAIN_ENGINE)
    assert not info["engine_cutoff"]
    assert info["fuel_cost"] == 1.0


def test_fuel_scale():
    # default: the fraction of the tank
    env = make_fuel_lander(capacity=260)
    obs, _ = env.reset(seed=0)
    assert obs[-1] == 1.0

    # fixed scale: the same amount of fuel looks the same in every tank
    big = make_fuel_lander(capacity=260, fuel_scale=100)
    small = make_fuel_lander(capacity=100, fuel_scale=100)
    assert big.observation_space.high[-1] == pytest.approx(2.6)
    assert small.observation_space.high[-1] == 1.0
    obs, _ = big.reset(seed=0)
    assert obs[-1] == pytest.approx(2.6)
    assert big.observation_space.contains(obs)
    for _ in range(160):
        obs, _, _, _, info = big.step(MAIN_ENGINE)
    assert info["fuel_remaining"] == 100.0
    assert obs[-1] == pytest.approx(1.0)
    obs_small, _ = small.reset(seed=0)
    assert obs_small[-1] == 1.0

    with pytest.raises(ValueError):
        make_fuel_lander(capacity=100, fuel_scale=0)
    with pytest.raises(ValueError):
        make_fuel_lander(capacity=100, fuel_scale=float("inf"))


def test_options_reach_the_wrapped_envs():
    for env in [
        make_shielded_lander(capacity=100, cutoff=True, fuel_scale=50),
        make_penalized_lander(100, beta=0.3, cutoff=True, fuel_scale=50),
    ]:
        assert env.get_wrapper_attr("cutoff") is True
        obs, _ = env.reset(seed=0)
        assert obs[-1] == pytest.approx(2.0)
