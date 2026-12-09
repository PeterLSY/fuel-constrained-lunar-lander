"""Fly episodes and keep what happened in them.

    flights = fly_episodes(act, env, n_episodes=30, seed=10_000)
    outcome_shares(flights)      # {"on_pad": 0.8, "dry_crash": 0.1, ...}

run_episodes (episodes.py) only keeps the totals of an episode. The trajectory plots and
the failure-mode table need every step: where the lander was, how much fuel the step
burned and how much was left. Every episode ends in one of OUTCOMES.

The episodes are those of run_episodes: episode i is reset with seed + i and the policy is
asked once per step, so with the same torch seed the sampled actions are the same too.
"""

import numpy as np
from gymnasium.envs.box2d.lunar_lander import FPS, SCALE, VIEWPORT_H, VIEWPORT_W

from fuel_lander.evaluation.episodes import landed_on_pad

# how an episode can end, in the order of the tables and figures
OUTCOMES = ("on_pad", "off_pad", "dry_crash", "ground_crash", "left_screen", "time_out")
OUTCOME_LABELS = {
    "on_pad": "landed on the pad",
    "off_pad": "landed next to the pad",
    "dry_crash": "crash, tank empty",
    "ground_crash": "crash, fuel left",
    "left_screen": "left the screen",
    "time_out": "time out",
}

# observation -> metres per second (sideways, up)
SPEED_X = FPS / (VIEWPORT_W / SCALE / 2)
SPEED_Y = FPS / (VIEWPORT_H / SCALE / 2)


def classify(env, obs, terminated, ran_dry):
    """How a finished episode ended, one of OUTCOMES.

    on_pad and off_pad are at rest, on the pad or next to it. Every other way the env ends
    an episode is a crash: dry_crash if the empty tank blocked an engine before it (the
    out-of-fuel crash of run_episodes), left_screen if the lander flew out sideways with
    fuel left, ground_crash if it hit the ground with fuel left. time_out is the step
    limit of the env.
    """
    if not terminated:
        return "time_out"
    if landed_on_pad(env):
        return "on_pad"
    if not env.unwrapped.lander.awake:
        return "off_pad"
    if ran_dry:
        return "dry_crash"
    # the env ends the episode when x leaves [-1, 1]
    if abs(obs[0]) >= 1.0:
        return "left_screen"
    return "ground_crash"


def touchdown(observations):
    """Descent speed (m/s), sideways speed (m/s) and tilt (degrees) when the lander comes down.

    Taken one step before a leg first touches the ground, when the lander still flies, or
    at the end of the episode if no leg ever touched.
    """
    legs = (observations[:, 6] + observations[:, 7]) > 0
    contact = int(np.argmax(legs)) if legs.any() else len(observations) - 1
    before = observations[max(contact - 1, 0)]
    return (
        float(-before[3] * SPEED_Y),
        float(abs(before[2]) * SPEED_X),
        float(abs(np.degrees(before[4]))),
    )


def fly(act, env, seed):
    """One episode with the policy act(obs) -> action. The env needs a fuel tank.

    Returns a dict. x, y and fuel_left have one entry per step plus the state at the end,
    legs, burn and override one per step:

        x, y        position in observation units (the pad is at y = 0, x from -0.2 to 0.2)
        legs        True if a leg touched the ground before the step
        burn        fuel burned by the step
        fuel_left   fuel in the tank
        override    True if a shield changed the action of the step
        outcome     one of OUTCOMES
        fuel        fuel used in the episode
        touch_speed, touch_sideways, touch_tilt    see touchdown
    """
    obs, info = env.reset(seed=seed)
    observations, fuel_left = [obs], [info["fuel_remaining"]]
    burn, override = [], []
    ran_dry = False
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(act(obs))
        observations.append(obs)
        burn.append(info["fuel_cost"])
        fuel_left.append(info["fuel_remaining"])
        override.append(info.get("shield_override", False))
        ran_dry = ran_dry or info["fuel_blocked"]
        done = terminated or truncated

    observations = np.array(observations, dtype=float)
    speed, sideways, tilt = touchdown(observations)
    return {
        "x": observations[:, 0],
        "y": observations[:, 1],
        "legs": (observations[:-1, 6] + observations[:-1, 7]) > 0,
        "burn": np.array(burn, dtype=float),
        "fuel_left": np.array(fuel_left, dtype=float),
        "override": np.array(override, dtype=bool),
        "outcome": classify(env, obs, terminated, ran_dry),
        "fuel": float(info["fuel_used"]),
        "touch_speed": speed,
        "touch_sideways": sideways,
        "touch_tilt": tilt,
    }


def fly_episodes(act, env, n_episodes, seed):
    """n_episodes flights, episode i is reset with seed + i."""
    return [fly(act, env, seed + i) for i in range(n_episodes)]


def outcome_shares(flights):
    """Share of the episodes that ended in each of OUTCOMES."""
    ended = [flight["outcome"] for flight in flights]
    return {name: ended.count(name) / len(ended) for name in OUTCOMES}
