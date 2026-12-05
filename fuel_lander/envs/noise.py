"""Sensor noise for testing: Gaussian noise on the observed position and velocity.

    env = SensorNoise(make_fuel_lander(capacity=100, cutoff=True), std=0.05)

Only what the agent sees changes, the lander itself flies as before. The noise is added
to the first four numbers of the observation (x, y, vx, vy), in observation units. The
angle, the leg contacts and the fuel are passed on as they are.

Where the wrapper sits decides who gets the noisy numbers. Around the finished env, as
above, only the agent does: the engine cut-off and the shield still work on the true
state. To give the shield the noisy sensors too, put it on top:

    env = FuelShield(SensorNoise(make_fuel_lander(capacity=100, cutoff=True), std=0.05))

The proposal uses the noise for testing only, the agents are trained without it.
"""

import gymnasium as gym
import numpy as np

# x, y, vx, vy
NOISY = slice(0, 4)


class SensorNoise(gym.Wrapper):
    """Add Gaussian noise with standard deviation `std` to the observed position and velocity.

    std is in observation units (the lander starts at y of about 1.4 and the pad is 0.4
    wide). velocity_std sets a different value for vx and vy, by default it is std too.

    reset(seed=...) also seeds the noise, so an evaluation is reproducible. The noise has
    its own random stream: the same seed gives the same terrain, start and wind with and
    without it. info["true_observation"] has the observation before the noise.
    """

    def __init__(self, env, std=0.05, velocity_std=None):
        super().__init__(env)
        if velocity_std is None:
            velocity_std = std
        if std < 0 or velocity_std < 0:
            raise ValueError(f"std must not be negative, got {std} and {velocity_std}")
        if env.observation_space.shape[0] < 4:
            raise ValueError("SensorNoise needs a LunarLander observation")
        self.std = np.array([std, std, velocity_std, velocity_std], dtype=np.float64)
        self._rng = np.random.default_rng()

    def _noisy(self, obs, info):
        info["true_observation"] = obs
        noisy = obs.copy()
        noisy[NOISY] += self._rng.normal(0.0, self.std).astype(obs.dtype)
        return noisy

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            # own stream, so the noise does not change what the env draws
            self._rng = np.random.default_rng([seed, 0x6E6F697365])
        obs, info = self.env.reset(seed=seed, options=options)
        return self._noisy(obs, info), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._noisy(obs, info), reward, terminated, truncated, info
