import math

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.box2d.lunar_lander import FPS, LEG_DOWN, SCALE, heuristic
from stable_baselines3.common.env_checker import check_env

from fuel_lander.agents.ppo import PPO
from fuel_lander.agents.ppo_lagrangian import PPOLagrangian
from fuel_lander.envs import shield
from fuel_lander.envs.fuel import MAIN_ENGINE, NOOP, SIDE_ENGINES, make_fuel_lander
from fuel_lander.envs.shield import (
    BRAKE_HEIGHT,
    GRAVITY,
    TOUCHDOWN_SPEED,
    FuelShield,
    braking_fuel,
    lander_state,
    make_shielded_lander,
    must_brake,
    shield_action,
)

LEFT, RIGHT = SIDE_ENGINES


def make_obs(height, descent_speed, angle=0.0, legs=False):
    """Observation of a lander at this height (m) and descent speed (m/s)."""
    obs = np.zeros(9, dtype=np.float32)
    obs[1] = height / shield.HEIGHT_SCALE
    obs[3] = -descent_speed / shield.SPEED_SCALE
    obs[4] = angle
    obs[6] = obs[7] = float(legs)
    return obs


def test_measured_engine_constants():
    # velocity change per frame of an upright lander, without and with the main engine
    fall, burn = [], []
    for seed in range(20):
        env = gym.make("LunarLander-v3")
        env.reset(seed=seed)
        body = env.unwrapped.lander
        # burn first: 20 frames each keep the lander well above the ground
        for action, changes in [(MAIN_ENGINE, burn), (NOOP, fall)]:
            for _ in range(20):
                body.angle, body.angularVelocity = 0.0, 0.0
                before = body.linearVelocity.y
                env.step(action)
                changes.append(body.linearVelocity.y - before)

    gravity = -np.mean(fall) * FPS
    main_accel = np.mean(burn) * FPS + gravity
    assert gravity == pytest.approx(shield.GRAVITY, rel=0.01)
    assert main_accel == pytest.approx(shield.MAIN_ACCEL, rel=0.03)


def test_lander_state_matches_the_simulation():
    env = gym.make("LunarLander-v3")
    env.reset(seed=0)
    for _ in range(5):
        obs, _, _, _, _ = env.step(NOOP)
    base = env.unwrapped
    height, descent_speed, angle, legs = lander_state(obs)

    assert height == pytest.approx(base.lander.position.y - base.helipad_y - LEG_DOWN / SCALE)
    assert descent_speed == pytest.approx(-base.lander.linearVelocity.y, rel=1e-5)
    assert angle == pytest.approx(base.lander.angle)
    assert legs is False


def test_height_is_zero_when_the_legs_touch_the_pad():
    env = gym.make("LunarLander-v3")
    obs, _ = env.reset(seed=0)
    body = env.unwrapped.lander
    while not (obs[6] and obs[7]):
        # straight down at a constant slow speed
        body.linearVelocity = (0.0, -1.0)
        body.angle, body.angularVelocity = 0.0, 0.0
        obs, _, _, _, _ = env.step(NOOP)
    assert abs(lander_state(obs)[0]) < 0.1


def test_braking_fuel_is_constant_while_coasting():
    # falling 1.5 m turns height into speed, the fuel for the burn stays the same
    before = braking_fuel(8.0, 2.0)
    after = braking_fuel(6.5, math.sqrt(2.0**2 + 2 * GRAVITY * 1.5))
    assert after == pytest.approx(before)
    assert not must_brake(6.5, math.sqrt(2.0**2 + 2 * GRAVITY * 1.5))
    # the same holds on the way up: 2 m/s upwards comes back down as 2 m/s
    assert braking_fuel(8.0, -2.0) == pytest.approx(before)


def test_braking_fuel_grows_with_height_and_speed():
    assert braking_fuel(10.0, 3.0) > braking_fuel(5.0, 3.0) > braking_fuel(1.0, 3.0)
    assert braking_fuel(5.0, 6.0) > braking_fuel(5.0, 3.0)
    # a tilted lander brakes less well
    assert braking_fuel(5.0, 3.0, angle=0.5) > braking_fuel(5.0, 3.0)
    # on the ground and slow enough: nothing left to do
    assert braking_fuel(0.0, TOUCHDOWN_SPEED) == 0.0


def test_braking_fuel_from_the_start_is_realistic():
    # From the starting height the shield's own braking takes about 55 units (measured),
    # the estimate has to be close to that.
    assert 50 < braking_fuel(9.3, 4.0) < 65
    # a more careful plan starts the burn earlier and needs more
    assert braking_fuel(9.3, 4.0, duty=0.8) > braking_fuel(9.3, 4.0) + 5


def test_must_brake():
    assert not must_brake(5.0, TOUCHDOWN_SPEED)  # slow enough
    assert not must_brake(10.0, 4.0)  # fast, but still high
    assert must_brake(1.0, 4.0)  # fast and low
    assert must_brake(BRAKE_HEIGHT, TOUCHDOWN_SPEED + 0.1)  # final stretch, a bit too fast
    # the same state needs braking earlier when tilted, or with a more careful plan
    assert not must_brake(1.6, 4.0)
    assert must_brake(1.6, 4.0, angle=0.5)
    assert must_brake(1.6, 4.0, duty=0.8)


def test_plenty_of_fuel_leaves_every_action_alone():
    obs = make_obs(5.0, 3.0)
    for action in range(4):
        executed, active, reserve = shield_action(obs, 200.0, action)
        assert executed == action
        assert not active
    assert reserve == pytest.approx((1 + shield.MARGIN) * braking_fuel(5.0, 3.0))


def test_low_fuel_holds_the_main_engine_until_braking_is_due():
    obs = make_obs(8.0, 1.0)  # high and slow, braking can wait
    fuel = braking_fuel(8.0, 1.0)  # just the braking fuel, no margin left
    reserve = pytest.approx((1 + shield.MARGIN) * fuel)
    assert shield_action(obs, fuel, MAIN_ENGINE) == (NOOP, True, reserve)
    assert shield_action(obs, fuel, NOOP)[:2] == (NOOP, True)
    assert shield_action(obs, fuel, LEFT)[:2] == (NOOP, True)


def test_low_fuel_forces_braking_when_due():
    obs = make_obs(1.0, 4.0)
    fuel = braking_fuel(1.0, 4.0)
    for action in range(4):
        assert shield_action(obs, fuel, action)[:2] == (MAIN_ENGINE, True)


def test_main_engine_is_not_forced_upside_down():
    # same state as above, but with the engine pointing up it would speed up the fall
    obs = make_obs(1.0, 4.0, angle=2.5)
    fuel = braking_fuel(1.0, 4.0, angle=2.5)
    assert must_brake(1.0, 4.0, angle=2.5)
    assert shield_action(obs, fuel, NOOP)[:2] == (NOOP, True)
    assert shield_action(obs, fuel, MAIN_ENGINE)[:2] == (NOOP, True)
    # lying on its side with the engine slightly downwards still counts as braking
    assert shield_action(make_obs(1.0, 4.0, angle=1.5), fuel, NOOP)[:2] == (MAIN_ENGINE, True)


def test_mask_side_modes():
    obs = make_obs(8.0, 1.0)
    need = braking_fuel(8.0, 1.0)
    in_margin = 1.05 * need  # below the reserve (1.1 * need), above the braking fuel

    assert shield_action(obs, in_margin, LEFT, mask_side="always")[:2] == (NOOP, True)
    assert shield_action(obs, in_margin, LEFT, mask_side="reserve")[:2] == (LEFT, True)
    assert shield_action(obs, in_margin, LEFT, mask_side="never")[:2] == (LEFT, True)

    assert shield_action(obs, need, RIGHT, mask_side="always")[:2] == (NOOP, True)
    assert shield_action(obs, need, RIGHT, mask_side="reserve")[:2] == (NOOP, True)
    assert shield_action(obs, need, RIGHT, mask_side="never")[:2] == (RIGHT, True)

    # the main engine is held in every mode
    for mode in shield.MASK_SIDE_MODES:
        assert shield_action(obs, in_margin, MAIN_ENGINE, mask_side=mode)[:2] == (NOOP, True)


def test_margin_sets_when_the_shield_becomes_active():
    obs = make_obs(8.0, 1.0)
    fuel = 1.3 * braking_fuel(8.0, 1.0)
    assert not shield_action(obs, fuel, MAIN_ENGINE, margin=0.2)[1]
    assert shield_action(obs, fuel, MAIN_ENGINE, margin=0.5)[1]


def test_no_override_after_touchdown():
    obs = make_obs(0.0, 3.0, legs=True)
    for action in range(4):
        assert shield_action(obs, 0.5, action)[:2] == (action, False)


def test_inactive_shield_changes_nothing():
    plain = make_fuel_lander(capacity=1000)
    shielded = make_shielded_lander(capacity=1000)
    assert shielded.observation_space == plain.observation_space

    obs_p, _ = plain.reset(seed=5)
    obs_s, _ = shielded.reset(seed=5)
    np.testing.assert_array_equal(obs_s, obs_p)

    rng = np.random.default_rng(0)
    done = False
    while not done:
        action = int(rng.integers(4))
        obs_p, reward_p, term_p, trunc_p, _ = plain.step(action)
        obs_s, reward_s, term_s, trunc_s, info = shielded.step(action)
        np.testing.assert_array_equal(obs_s, obs_p)
        assert (reward_s, term_s, trunc_s) == (reward_p, term_p, trunc_p)
        assert not info["shield_active"] and not info["shield_override"]
        assert info["shield_action"] == action
        done = term_p or trunc_p


def upright_pilot(obs, otherwise):
    """Keep the lander upright with the side engines, else do `otherwise`."""
    turn = 0.5 * obs[4] + obs[5]
    if turn > 0.05:
        return RIGHT
    if turn < -0.05:
        return LEFT
    return otherwise


def reset_without_drift(env, seed):
    obs, _ = env.reset(seed=seed)
    body = env.unwrapped.lander
    body.linearVelocity = (0.0, body.linearVelocity.y)
    return obs


def test_override_is_reported_and_executed():
    # A pilot that fires the main engine whenever it can climbs until the tank is down to
    # the reserve. From then on the shield holds the engine and later brakes by itself.
    env = make_shielded_lander(capacity=150, mask_side="never")
    obs = reset_without_drift(env, seed=0)
    held, braked = 0, 0
    done = False
    while not done:
        action = upright_pilot(obs, MAIN_ENGINE)
        obs, _, terminated, truncated, info = env.step(action)
        assert info["shield_override"] == (info["shield_action"] != action)
        if info["shield_override"]:
            assert info["shield_active"]
        if info["shield_active"] and info["shield_action"] == MAIN_ENGINE:
            braked += 1
        if action == MAIN_ENGINE and info["shield_action"] == NOOP:
            assert info["fuel_cost"] == 0.0  # the engine really did not fire
            held += 1
        done = terminated or truncated

    assert held > 20 and braked > 0
    # it came down in one piece and is standing still
    assert not env.unwrapped.game_over
    assert not env.unwrapped.lander.awake


def test_shield_brakes_a_falling_lander():
    # The pilot never touches the main engine and only keeps the lander upright. With a
    # huge margin the shield is active all the time and has to do the whole braking. That
    # takes the careful plan (brake_duty 0.8): the default is tuned for a pilot that does
    # most of the descent itself, and on its own it lands too hard in about 1 of 4 tries.
    for seed in range(10):
        env = make_shielded_lander(capacity=100, margin=100.0, mask_side="never", brake_duty=0.8)
        obs = reset_without_drift(env, seed)

        touchdown_speed = None
        done = False
        while not done:
            speed_before = lander_state(obs)[1]
            obs, _, terminated, truncated, info = env.step(upright_pilot(obs, NOOP))
            if touchdown_speed is None and (obs[6] or obs[7]):
                touchdown_speed = speed_before
            done = terminated or truncated

        assert touchdown_speed < 2.0  # free fall would arrive at about 14 m/s
        assert not env.unwrapped.game_over
        assert info["fuel_used"] < 80


def test_shield_reduces_crashes_of_a_pilot_with_a_small_tank():
    # gymnasium's hand-written controller needs about 90 units, with 80 it often runs dry
    def crashes(env, episodes=25):
        count = 0
        for ep in range(episodes):
            obs, _ = env.reset(seed=1000 + ep)
            done = False
            while not done:
                action = heuristic(env.unwrapped, obs[:8])
                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            count += env.unwrapped.game_over
        return count

    without = crashes(make_fuel_lander(capacity=80))
    with_shield = crashes(make_shielded_lander(capacity=80))
    assert without >= 5
    assert with_shield <= without / 2


def test_invalid_arguments():
    with pytest.raises(ValueError):
        FuelShield(gym.make("LunarLander-v3"))  # no fuel tank
    with pytest.raises(ValueError):
        make_shielded_lander(capacity=100, margin=-0.1)
    with pytest.raises(ValueError):
        make_shielded_lander(capacity=100, mask_side="sometimes")
    with pytest.raises(ValueError):
        make_shielded_lander(capacity=100, brake_duty=0)
    with pytest.raises(ValueError):
        make_shielded_lander(capacity=100, brake_duty=1.2)


def test_sb3_env_checker():
    check_env(make_shielded_lander(capacity=100))


def test_works_with_ppo_and_ppo_lagrangian():
    def make_env():
        return make_shielded_lander(capacity=60)

    settings = dict(n_envs=2, n_steps=128, batch_size=32, n_epochs=2, seed=0)
    for agent in [PPO(make_env, **settings), PPOLagrangian(make_env, cost_limit=40, **settings)]:
        rollout = agent.collect_rollout()
        assert rollout["obs"].shape == (128, 2, 9)
        # the shield never lets the fuel wrapper report more than the tank
        assert all(cost <= 60 + 1e-6 for cost in rollout["episode_costs"])
        stats = agent.update(rollout)
        assert all(np.isfinite(v) for v in stats.values())
