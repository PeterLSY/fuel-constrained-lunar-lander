"""Finite fuel tank for LunarLander.

    env = FuelWrapper(gym.make("LunarLander-v3"), capacity=120)

Firing the main engine costs 1 unit of fuel per frame and a side engine 0.1. An engine
only fires if the tank still holds the fuel for that frame, otherwise the action is
replaced by a no-op. The fraction of fuel left is appended to the observation
(8-D -> 9-D). The reward is not changed.
"""

import gymnasium as gym
import numpy as np

ENV_ID = "LunarLander-v3"

NOOP = 0
MAIN_ENGINE = 2
SIDE_ENGINES = (1, 3)

# fuel cost per frame from the proposal
MAIN_COST = 1.0
SIDE_COST = 0.1

# tolerance when comparing fuel amounts, far below the smallest cost
EPS = 1e-9


def fuel_cost(action):
    """Fuel that firing this action for one frame costs (0 for the no-op)."""
    if action == MAIN_ENGINE:
        return MAIN_COST
    if action in SIDE_ENGINES:
        return SIDE_COST
    return 0.0


class FuelWrapper(gym.Wrapper):
    """Give a discrete LunarLander a tank of `capacity` fuel units.

    The tank is refilled on every reset. With observe_fuel=False the observation is
    left as it is (used for the ablation without fuel information).

    Every step adds to info:
        fuel_cost       fuel burned by this step (0 if the action was blocked)
        fuel_used       fuel burned so far in the episode
        fuel_remaining  fuel left in the tank
        fuel_blocked    True if a firing action was replaced by a no-op this step
    reset() returns the same keys except fuel_cost and fuel_blocked.
    """

    def __init__(self, env, capacity, observe_fuel=True):
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.Discrete) or space.n != 4:
            raise ValueError("FuelWrapper needs the discrete LunarLander (4 actions)")
        # an infinite tank would put nan (inf / inf) in the observation
        if not (capacity > 0 and np.isfinite(capacity)):
            raise ValueError(f"capacity must be positive and finite, got {capacity}")

        self.capacity = float(capacity)
        self.observe_fuel = observe_fuel
        self.main_frames = 0
        self.side_frames = 0

        if observe_fuel:
            obs_space = env.observation_space
            self.observation_space = gym.spaces.Box(
                low=np.append(obs_space.low, 0.0).astype(obs_space.dtype),
                high=np.append(obs_space.high, 1.0).astype(obs_space.dtype),
                dtype=obs_space.dtype,
            )

    @property
    def fuel_used(self):
        # computed from frame counts, so adding 0.1 many times cannot drift
        return self.main_frames * MAIN_COST + self.side_frames * SIDE_COST

    @property
    def fuel_remaining(self):
        return max(self.capacity - self.fuel_used, 0.0)

    def _observation(self, obs):
        if not self.observe_fuel:
            return obs
        fraction = self.fuel_remaining / self.capacity
        return np.append(obs, fraction).astype(obs.dtype)

    def _fuel_info(self):
        return {"fuel_used": self.fuel_used, "fuel_remaining": self.fuel_remaining}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.main_frames = 0
        self.side_frames = 0
        info.update(self._fuel_info())
        return self._observation(obs), info

    def step(self, action):
        action = int(action)
        cost = fuel_cost(action)
        blocked = cost > 0 and self.fuel_used + cost > self.capacity + EPS
        if blocked:
            action, cost = NOOP, 0.0
        elif action == MAIN_ENGINE:
            self.main_frames += 1
        elif action in SIDE_ENGINES:
            self.side_frames += 1

        obs, reward, terminated, truncated, info = self.env.step(action)
        info.update(self._fuel_info())
        info["fuel_cost"] = cost
        info["fuel_blocked"] = blocked
        return self._observation(obs), reward, terminated, truncated, info


def make_fuel_lander(capacity, observe_fuel=True, **kwargs):
    """LunarLander-v3 with a fuel tank. kwargs go to gym.make (wind settings, render_mode)."""
    return FuelWrapper(gym.make(ENV_ID, **kwargs), capacity, observe_fuel=observe_fuel)
