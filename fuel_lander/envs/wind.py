"""Wind settings and wind randomization for LunarLander.

    env = make_fuel_lander(capacity=100, **wind_kwargs(5))        # fixed wind level 5
    env = RandomWind(make_fuel_lander(capacity=100), 0, 5)        # new level every episode

Gymnasium's wind model has two parts: a sideways force of up to wind_power and a torque of
up to turbulence_power. We use one number for both, the wind level:

    wind_power = level        turbulence_power = level / 10

so the levels 0 to 20 cover the ranges of the proposal (wind_power 0-20, turbulence 0-2).
The wind does not act while a leg touches the ground.
"""

import gymnasium as gym
import numpy as np

TURBULENCE_PER_WIND = 0.1
MAX_LEVEL = 20.0


def turbulence(level):
    """turbulence_power that goes with a wind level."""
    return TURBULENCE_PER_WIND * level


def wind_kwargs(level):
    """Arguments for gym.make (or make_fuel_lander) that give a fixed wind level."""
    if not 0 <= level <= MAX_LEVEL:
        raise ValueError(f"wind level must be between 0 and {MAX_LEVEL:g}, got {level}")
    if level == 0:
        return {}
    return dict(enable_wind=True, wind_power=float(level), turbulence_power=turbulence(level))


class RandomWind(gym.Wrapper):
    """Domain randomization: every episode gets a wind level drawn uniformly from a range.

    The range is [low, high]. As a curriculum it can widen during training: with
    final_high and curriculum_steps the upper end grows linearly from high to final_high
    over the first curriculum_steps steps taken in this env (with n_envs parallel envs
    each one sees total_steps / n_envs steps).

    The level is not part of the observation. It is in info["wind_level"], after reset and
    after every step. reset(seed=...) also seeds the levels, so runs are reproducible.
    """

    def __init__(self, env, low=0.0, high=5.0, final_high=None, curriculum_steps=0):
        super().__init__(env)
        if final_high is None:
            final_high = high
        if not 0 <= low <= high <= final_high <= MAX_LEVEL:
            raise ValueError(
                f"need 0 <= low <= high <= final_high <= {MAX_LEVEL:g}, "
                f"got {low}, {high}, {final_high}"
            )
        if final_high > high and curriculum_steps <= 0:
            raise ValueError("a range that widens to final_high needs curriculum_steps > 0")

        self.low = float(low)
        self.high = float(high)
        self.final_high = float(final_high)
        self.curriculum_steps = curriculum_steps
        self.steps = 0
        self.level = 0.0
        self._rng = np.random.default_rng()
        # reset() only sets up the wind pattern when wind is enabled
        self.env.unwrapped.enable_wind = True

    @property
    def current_high(self):
        """Upper end of the range at this point of the curriculum."""
        if self.final_high == self.high:
            return self.high
        progress = min(self.steps / self.curriculum_steps, 1.0)
        return self.high + progress * (self.final_high - self.high)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            # own stream, so the levels do not depend on what the env draws
            self._rng = np.random.default_rng([seed, 0x77696E64])
        self.level = float(self._rng.uniform(self.low, self.current_high))
        base = self.env.unwrapped
        base.wind_power = self.level
        base.turbulence_power = turbulence(self.level)

        obs, info = self.env.reset(seed=seed, options=options)
        info["wind_level"] = self.level
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        info["wind_level"] = self.level
        return obs, reward, terminated, truncated, info
