"""Finite fuel tank for LunarLander.

    env = FuelWrapper(gym.make("LunarLander-v3"), capacity=120)

Firing the main engine costs 1 unit of fuel per frame and a side engine 0.1. An engine
only fires if the tank still holds the fuel for that frame, otherwise the action is
replaced by a no-op. The fraction of fuel left is appended to the observation
(8-D -> 9-D). The reward is not changed.

With cutoff=True the engines are also off while the lander stands still on both legs.
Without it a trained agent keeps firing on the pad until the tank is empty, because the
episode only ends when the lander stops moving, and most of the fuel it uses is burned
after the landing.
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

# The lander stands still when both legs touch the ground and both velocities are below
# this, in observation units (0.25 m/s sideways, 0.375 m/s up or down).
STILL_SPEED = 0.05


def fuel_cost(action):
    """Fuel that firing this action for one frame costs (0 for the no-op)."""
    if action == MAIN_ENGINE:
        return MAIN_COST
    if action in SIDE_ENGINES:
        return SIDE_COST
    return 0.0


def standing_still(obs):
    """True if both legs are on the ground and the lander hardly moves."""
    on_legs = bool(obs[6] and obs[7])
    return on_legs and abs(obs[2]) < STILL_SPEED and abs(obs[3]) < STILL_SPEED


class FuelWrapper(gym.Wrapper):
    """Give a discrete LunarLander a tank of `capacity` fuel units.

    The tank is refilled on every reset. With observe_fuel=False the observation is
    left as it is (used for the ablation without fuel information).

    cutoff: if True, every firing action is a no-op while the lander stands still (see
        standing_still). It depends only on the current observation, and the engines
        work again as soon as the lander moves.
    fuel_scale: the fuel observation is fuel_remaining / fuel_scale. The default is the
        capacity, so the observation is the fraction left. With a fixed number the same
        amount of fuel gives the same observation in tanks of different size.

    Every step adds to info:
        fuel_cost       fuel burned by this step (0 if the action was blocked)
        fuel_used       fuel burned so far in the episode
        fuel_remaining  fuel left in the tank
        fuel_blocked    True if the empty tank replaced a firing action by a no-op
        engine_cutoff   True if the engines were off this step because of the cutoff
    reset() returns fuel_used and fuel_remaining.
    """

    def __init__(self, env, capacity, observe_fuel=True, cutoff=False, fuel_scale=None):
        super().__init__(env)
        space = env.action_space
        if not isinstance(space, gym.spaces.Discrete) or space.n != 4:
            raise ValueError("FuelWrapper needs the discrete LunarLander (4 actions)")
        # an infinite tank would put nan (inf / inf) in the observation
        if not (capacity > 0 and np.isfinite(capacity)):
            raise ValueError(f"capacity must be positive and finite, got {capacity}")

        if fuel_scale is not None and not (fuel_scale > 0 and np.isfinite(fuel_scale)):
            raise ValueError(f"fuel_scale must be positive and finite, got {fuel_scale}")

        self.capacity = float(capacity)
        self.observe_fuel = observe_fuel
        self.cutoff = cutoff
        self.fuel_scale = self.capacity if fuel_scale is None else float(fuel_scale)
        self.main_frames = 0
        self.side_frames = 0
        self._standing = False

        if observe_fuel:
            obs_space = env.observation_space
            full_tank = self.capacity / self.fuel_scale
            self.observation_space = gym.spaces.Box(
                low=np.append(obs_space.low, 0.0).astype(obs_space.dtype),
                high=np.append(obs_space.high, full_tank).astype(obs_space.dtype),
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
        self._standing = standing_still(obs)
        if not self.observe_fuel:
            return obs
        return np.append(obs, self.fuel_remaining / self.fuel_scale).astype(obs.dtype)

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
        cut = self.cutoff and self._standing
        blocked = cost > 0 and not cut and self.fuel_used + cost > self.capacity + EPS
        if cut or blocked:
            action, cost = NOOP, 0.0
        elif action == MAIN_ENGINE:
            self.main_frames += 1
        elif action in SIDE_ENGINES:
            self.side_frames += 1

        obs, reward, terminated, truncated, info = self.env.step(action)
        info.update(self._fuel_info())
        info["fuel_cost"] = cost
        info["fuel_blocked"] = blocked
        info["engine_cutoff"] = cut
        return self._observation(obs), reward, terminated, truncated, info


def make_fuel_lander(capacity, observe_fuel=True, cutoff=False, fuel_scale=None, **kwargs):
    """LunarLander-v3 with a fuel tank. kwargs go to gym.make (wind settings, render_mode)."""
    env = gym.make(ENV_ID, **kwargs)
    return FuelWrapper(
        env, capacity, observe_fuel=observe_fuel, cutoff=cutoff, fuel_scale=fuel_scale
    )
