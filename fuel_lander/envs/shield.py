"""Rule-based fuel-reserve shield for the fuel-limited LunarLander.

    env = FuelShield(make_fuel_lander(capacity=100))

The shield keeps enough fuel in the tank for a final braking burn. Every step it
estimates, from altitude and vertical speed, how much fuel that burn needs (the
reserve). While the tank holds more than the reserve plus a margin, the agent's action
goes through unchanged. Once it does not, the shield is active:

- the main engine is forced on when braking can not wait any longer,
- before that the main engine is held off, because firing early wastes the reserve,
- side engines are masked (see mask_side).

The shield only looks after the vertical speed. It does not steer towards the pad, does
not keep the lander upright and does not know the terrain next to the pad.

The defaults (brake duty 0.95, margin 0.1) were tuned in Week 3, see docs/environment.md.
"""

import math

import gymnasium as gym
from gymnasium.envs.box2d.lunar_lander import FPS, SCALE, VIEWPORT_H

from fuel_lander.envs.fuel import MAIN_COST, MAIN_ENGINE, NOOP, SIDE_ENGINES, make_fuel_lander

# Measured on LunarLander-v3 (tests/test_shield.py checks them), in m/s^2. The main engine
# value is the mean, the thrust of a single frame varies between 50% and 150% of it.
GRAVITY = 9.98
MAIN_ACCEL = 17.45

# The braking plan assumes the main engine fires on this share of the frames. The rest
# covers the thrust noise. A lower value starts the burn earlier, which is safer for the
# touchdown but costs fuel and takes the lander away from the agent for longer.
BRAKE_DUTY = 0.95
# the shield becomes active when the fuel left is at most (1 + MARGIN) times the reserve
MARGIN = 0.1
# Descent speed (m/s) the burn brakes down to. Landings up to about 2.3 m/s survive.
TOUCHDOWN_SPEED = 1.5
# The burn reaches TOUCHDOWN_SPEED this far (m) above the pad, the rest is a slow descent.
BRAKE_HEIGHT = 0.3
# smallest braking deceleration used in the estimates, for a strongly tilted lander
MIN_DECEL = 1.0

# observation -> metres and metres per second
HEIGHT_SCALE = VIEWPORT_H / SCALE / 2
SPEED_SCALE = FPS / HEIGHT_SCALE

MASK_SIDE_MODES = ("always", "reserve", "never")


def lander_state(obs):
    """(height above the pad in m, descent speed in m/s, angle, leg contact) from an observation."""
    height = float(obs[1]) * HEIGHT_SCALE
    descent_speed = -float(obs[3]) * SPEED_SCALE
    legs = bool(obs[6] or obs[7])
    return height, descent_speed, float(obs[4]), legs


def brake_decel(angle, duty=BRAKE_DUTY):
    """Deceleration (m/s^2) of the braking plan, lower when the lander is tilted."""
    return max(duty * MAIN_ACCEL * math.cos(angle) - GRAVITY, MIN_DECEL)


def must_brake(height, descent_speed, angle=0.0, duty=BRAKE_DUTY):
    """True if the lander has to fire the main engine now to follow the braking plan."""
    if descent_speed <= TOUCHDOWN_SPEED:
        return False
    stop_distance = (descent_speed**2 - TOUCHDOWN_SPEED**2) / (2 * brake_decel(angle, duty))
    return height <= stop_distance + BRAKE_HEIGHT


def braking_fuel(height, descent_speed, angle=0.0, duty=BRAKE_DUTY):
    """Fuel the braking plan needs from this state until touchdown.

    The plan is to fall freely, brake with brake_decel down to TOUCHDOWN_SPEED at
    BRAKE_HEIGHT and then hold that speed. Falling does not change the estimate, so it
    stays constant while the lander coasts.
    """
    decel = brake_decel(angle, duty)
    # speed^2 the lander would have at BRAKE_HEIGHT without braking (energy)
    fall = max(height - BRAKE_HEIGHT, 0.0)
    energy = descent_speed**2 + 2 * GRAVITY * fall
    burn_time = 0.0
    if energy > TOUCHDOWN_SPEED**2:
        burn_distance = (energy - TOUCHDOWN_SPEED**2) / (2 * (decel + GRAVITY))
        burn_start_speed = math.sqrt(TOUCHDOWN_SPEED**2 + 2 * decel * burn_distance)
        # if the burn should already have started, the current speed is what counts
        burn_time = (max(burn_start_speed, descent_speed) - TOUCHDOWN_SPEED) / decel

    # holding TOUCHDOWN_SPEED over the last stretch takes just enough thrust to cancel gravity
    hover_time = min(max(height, 0.0), BRAKE_HEIGHT) / TOUCHDOWN_SPEED
    hover_duty = GRAVITY / (MAIN_ACCEL * max(math.cos(angle), 0.5))

    frames = (duty * burn_time + hover_duty * hover_time) * FPS
    return frames * MAIN_COST


def shield_action(obs, fuel_remaining, action, margin=MARGIN, mask_side="reserve", duty=BRAKE_DUTY):
    """Decide what the shield does with the agent's action.

    Returns (action to execute, active, reserve). reserve is the estimated braking fuel
    including the margin, active is True when the tank is down to it.
    """
    height, descent_speed, angle, legs = lander_state(obs)
    need = braking_fuel(height, descent_speed, angle, duty)
    reserve = need * (1 + margin)
    if legs or fuel_remaining > reserve:
        return action, False, reserve

    # upside down the main engine pushes the lander towards the ground, so it is not forced
    if must_brake(height, descent_speed, angle, duty) and math.cos(angle) > 0:
        return MAIN_ENGINE, True, reserve
    if action == MAIN_ENGINE:
        return NOOP, True, reserve
    if action in SIDE_ENGINES:
        masked = mask_side == "always" or (mask_side == "reserve" and fuel_remaining <= need)
        if masked:
            return NOOP, True, reserve
    return action, True, reserve


class FuelShield(gym.Wrapper):
    """Fuel-reserve shield around a LunarLander with a FuelWrapper.

    margin: the shield becomes active when the fuel left is at most (1 + margin) times
        the estimated braking fuel.
    mask_side: what happens to side engine actions while the shield is active.
        "reserve"  masked only when the fuel is down to the braking fuel itself, so the
                   margin can still be spent on keeping the lander upright
        "always"   masked whenever the shield is active
        "never"    left to the agent
    brake_duty: share of the frames the braking plan fires the main engine (BRAKE_DUTY).

    Observation and reward are not changed. Every step adds to info:
        shield_active    True if the tank was down to the reserve
        shield_override  True if the executed action is not the one the agent chose
        shield_action    the action that was passed on to the environment
        shield_reserve   the reserve (braking fuel plus margin) before the step
    """

    def __init__(self, env, margin=MARGIN, mask_side="reserve", brake_duty=BRAKE_DUTY):
        super().__init__(env)
        if margin < 0:
            raise ValueError(f"margin must not be negative, got {margin}")
        if mask_side not in MASK_SIDE_MODES:
            raise ValueError(f"mask_side must be one of {MASK_SIDE_MODES}, got {mask_side!r}")
        if not 0 < brake_duty <= 1:
            raise ValueError(f"brake_duty must be in (0, 1], got {brake_duty}")
        try:
            env.get_wrapper_attr("fuel_remaining")
        except AttributeError:
            raise ValueError("FuelShield needs an environment with a FuelWrapper") from None

        self.margin = margin
        self.mask_side = mask_side
        self.brake_duty = brake_duty
        self._obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._obs = obs
        return obs, info

    def step(self, action):
        action = int(action)
        fuel_remaining = self.env.get_wrapper_attr("fuel_remaining")
        executed, active, reserve = shield_action(
            self._obs, fuel_remaining, action, self.margin, self.mask_side, self.brake_duty
        )

        obs, reward, terminated, truncated, info = self.env.step(executed)
        self._obs = obs
        info["shield_active"] = active
        info["shield_override"] = executed != action
        info["shield_action"] = executed
        info["shield_reserve"] = reserve
        return obs, reward, terminated, truncated, info


def make_shielded_lander(
    capacity, margin=MARGIN, mask_side="reserve", brake_duty=BRAKE_DUTY, **kwargs
):
    """LunarLander-v3 with a fuel tank and the shield. kwargs go to make_fuel_lander."""
    env = make_fuel_lander(capacity, **kwargs)
    return FuelShield(env, margin=margin, mask_side=mask_side, brake_duty=brake_duty)
