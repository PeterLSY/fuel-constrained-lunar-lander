"""Finite fuel tank for the continuous LunarLander (stretch goal of the proposal).

    env = make_continuous_fuel_lander(capacity=100, cutoff=True)

The action is (main, side), both in [-1, 1]. Gymnasium fires the main engine when main > 0,
with a power between 50% and 100%, and a side engine when |side| > 0.5, again with 50% to
100% power. The fuel is proportional to the power: one frame of the main engine at power p
costs p units and a side engine 0.1 * p. At full power that is what the discrete actions
cost in FuelWrapper.

An engine only fires if the tank still holds its fuel for that frame, otherwise it is
switched off. The main engine is served first. The observation (fuel fraction appended),
the cutoff and the entries in info are the same as in FuelWrapper.
"""

import gymnasium as gym
import numpy as np

from fuel_lander.envs.fuel import ENV_ID, EPS, MAIN_COST, SIDE_COST, standing_still

# gymnasium only fires a side engine above this, and the main engine above 0
SIDE_THRESHOLD = 0.5


def engine_power(action):
    """(main power, side power) gymnasium applies for a continuous action. 0 means off."""
    main, side = float(action[0]), float(action[1])
    main_power = (min(main, 1.0) + 1.0) * 0.5 if main > 0 else 0.0
    side_power = min(abs(side), 1.0) if abs(side) > SIDE_THRESHOLD else 0.0
    return main_power, side_power


class ContinuousFuelWrapper(gym.Wrapper):
    """Give a continuous LunarLander a tank of `capacity` fuel units.

    The tank is refilled on every reset. cutoff=True switches both engines off while the
    lander stands still (fuel.standing_still), like in FuelWrapper.

    Every step adds to info:
        fuel_cost       fuel burned by this step
        fuel_used       fuel burned so far in the episode
        fuel_remaining  fuel left in the tank
        fuel_blocked    True if the empty tank switched an engine off
        engine_cutoff   True if the engines were off this step because of the cutoff
    reset() returns fuel_used and fuel_remaining.
    """

    def __init__(self, env, capacity, observe_fuel=True, cutoff=False):
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.Box) or space.shape != (2,):
            raise ValueError("ContinuousFuelWrapper needs LunarLander with continuous=True")
        if not (capacity > 0 and np.isfinite(capacity)):
            raise ValueError(f"capacity must be positive and finite, got {capacity}")

        self.capacity = float(capacity)
        self.observe_fuel = observe_fuel
        self.cutoff = cutoff
        self.fuel_used = 0.0
        self._standing = False

        if observe_fuel:
            obs_space = env.observation_space
            self.observation_space = gym.spaces.Box(
                low=np.append(obs_space.low, 0.0).astype(obs_space.dtype),
                high=np.append(obs_space.high, 1.0).astype(obs_space.dtype),
                dtype=obs_space.dtype,
            )

    @property
    def fuel_remaining(self):
        return max(self.capacity - self.fuel_used, 0.0)

    def _observation(self, obs):
        self._standing = standing_still(obs)
        if not self.observe_fuel:
            return obs
        return np.append(obs, self.fuel_remaining / self.capacity).astype(obs.dtype)

    def _fuel_info(self):
        return {"fuel_used": self.fuel_used, "fuel_remaining": self.fuel_remaining}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.fuel_used = 0.0
        info.update(self._fuel_info())
        return self._observation(obs), info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        main_power, side_power = engine_power(action)

        cut = self.cutoff and self._standing
        blocked = False
        if cut:
            main_power, side_power = 0.0, 0.0
        else:
            left = self.capacity - self.fuel_used
            if MAIN_COST * main_power > left + EPS:
                main_power, blocked = 0.0, True
            left -= MAIN_COST * main_power
            if SIDE_COST * side_power > left + EPS:
                side_power, blocked = 0.0, True

        # an engine that stays off gets the value gymnasium reads as off
        if main_power == 0.0:
            action[0] = -1.0
        if side_power == 0.0:
            action[1] = 0.0
        cost = MAIN_COST * main_power + SIDE_COST * side_power
        self.fuel_used += cost

        obs, reward, terminated, truncated, info = self.env.step(action.astype(np.float32))
        info.update(self._fuel_info())
        info["fuel_cost"] = cost
        info["fuel_blocked"] = blocked
        info["engine_cutoff"] = cut
        return self._observation(obs), reward, terminated, truncated, info


def make_continuous_fuel_lander(capacity, observe_fuel=True, cutoff=False, **kwargs):
    """Continuous LunarLander-v3 with a fuel tank. kwargs go to gym.make (wind settings)."""
    env = gym.make(ENV_ID, continuous=True, **kwargs)
    return ContinuousFuelWrapper(env, capacity, observe_fuel=observe_fuel, cutoff=cutoff)
