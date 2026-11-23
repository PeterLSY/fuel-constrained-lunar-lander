"""Fixed fuel penalty on the reward, the baseline way of handling the fuel limit.

    env = FuelPenalty(make_fuel_lander(capacity=260), beta=0.3)

Trains on the shaped reward r_t - beta * c_t, where c_t is info["fuel_cost"] from
FuelWrapper (0 when the empty tank blocked the action). Use it for training only and
evaluate on the plain tank env, so returns are comparable across beta values and with
the other methods.
"""

import gymnasium as gym

from fuel_lander.envs.fuel import make_fuel_lander


class FuelPenalty(gym.Wrapper):
    """Subtract beta * fuel_cost from every reward. Must wrap a FuelWrapper.

    Adds to info:
        raw_reward  the reward before the penalty
        raw_return  sum of raw rewards so far in the episode (SB3's Monitor sums the
                    shaped reward, log this one to get comparable learning curves)
    """

    def __init__(self, env, beta):
        super().__init__(env)
        if not beta >= 0:
            raise ValueError(f"beta must be >= 0, got {beta}")
        self.beta = float(beta)
        self.raw_return = 0.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.raw_return = 0.0
        info["raw_return"] = 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if "fuel_cost" not in info:
            raise ValueError("FuelPenalty needs a FuelWrapper underneath (no fuel_cost in info)")
        self.raw_return += reward
        info["raw_reward"] = reward
        info["raw_return"] = self.raw_return
        return obs, reward - self.beta * info["fuel_cost"], terminated, truncated, info


def make_penalized_lander(capacity, beta, observe_fuel=True, **kwargs):
    """LunarLander-v3 with a fuel tank and the reward r - beta * fuel_cost."""
    return FuelPenalty(make_fuel_lander(capacity, observe_fuel=observe_fuel, **kwargs), beta)
