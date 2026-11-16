"""Run evaluation episodes and collect per-episode statistics."""

import numpy as np

MAIN_ENGINE = 2
SIDE_ENGINES = (1, 3)

# fuel cost per frame from the proposal
MAIN_COST = 1.0
SIDE_COST = 0.1


def landed_on_pad(env):
    """True if the lander is at rest between the two flags."""
    base = env.unwrapped
    x = base.lander.position.x
    return (not base.lander.awake) and base.helipad_x1 <= x <= base.helipad_x2


def run_episodes(act, env, n_episodes=100, seed=0):
    """Run n_episodes with the policy act(obs) -> action.

    Episode i is reset with seed + i, so two policies evaluated with the same seed
    start from the same initial states. Returns a dict of arrays, one entry per
    episode: return, length, success (landed on the pad) and fuel used.
    """
    returns, lengths, successes, fuels = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, steps, fuel = 0.0, 0, 0.0
        done = False
        while not done:
            action = act(obs)
            if action == MAIN_ENGINE:
                fuel += MAIN_COST
            elif action in SIDE_ENGINES:
                fuel += SIDE_COST
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            steps += 1
            done = terminated or truncated

        # With a fuel tank, firing actions are blocked once it is empty, so the actions
        # above overcount. FuelWrapper reports what was really burned.
        if "fuel_used" in info:
            fuel = info["fuel_used"]

        returns.append(total)
        lengths.append(steps)
        successes.append(terminated and landed_on_pad(env))
        fuels.append(fuel)

    return {
        "return": np.array(returns),
        "length": np.array(lengths),
        "success": np.array(successes),
        "fuel": np.array(fuels),
    }


def summarize(stats):
    """Mean of each statistic as plain floats (easy to print or dump to json)."""
    return {
        "mean_return": float(stats["return"].mean()),
        "success_rate": float(stats["success"].mean()),
        "mean_fuel": float(stats["fuel"].mean()),
        "mean_length": float(stats["length"].mean()),
        "n_episodes": int(len(stats["return"])),
    }
