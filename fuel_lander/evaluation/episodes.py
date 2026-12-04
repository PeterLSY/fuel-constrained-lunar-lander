"""Run evaluation episodes and collect per-episode statistics."""

import numpy as np
import torch

MAIN_ENGINE = 2
SIDE_ENGINES = (1, 3)

# fuel cost per frame from the proposal
MAIN_COST = 1.0
SIDE_COST = 0.1

# the two ways to pick an action from a stochastic policy
MODES = {"sampled": False, "greedy": True}


def landed_on_pad(env):
    """True if the lander is at rest between the two flags."""
    base = env.unwrapped
    x = base.lander.position.x
    return (not base.lander.awake) and base.helipad_x1 <= x <= base.helipad_x2


def run_episodes(act, env, n_episodes=100, seed=0):
    """Run n_episodes with the policy act(obs) -> action.

    Episode i is reset with seed + i, so two policies evaluated with the same seed
    start from the same initial states. Returns a dict of arrays, one entry per
    episode:

        return     sum of the env's rewards
        length     number of steps
        success    at rest on the pad
        landed     at rest anywhere
        crash      ended without coming to rest (hit the ground or left the screen)
        dry_crash  crash in an episode where the empty tank blocked an engine
                   (the out-of-fuel crash of the proposal, always False without a tank)
        fuel       fuel used
    """
    keys = ["return", "length", "success", "landed", "crash", "dry_crash", "fuel"]
    stats = {key: [] for key in keys}
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, steps, fuel, ran_dry = 0.0, 0, 0.0, False
        done = False
        while not done:
            action = act(obs)
            # a continuous action is an array, its fuel comes from info (below)
            discrete = np.ndim(action) == 0
            if discrete and action == MAIN_ENGINE:
                fuel += MAIN_COST
            elif discrete and action in SIDE_ENGINES:
                fuel += SIDE_COST
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            steps += 1
            ran_dry = ran_dry or info.get("fuel_blocked", False)
            done = terminated or truncated

        # With a fuel tank, firing actions are blocked once it is empty, so the actions
        # above overcount. FuelWrapper reports what was really burned.
        if "fuel_used" in info:
            fuel = info["fuel_used"]

        landed = terminated and not env.unwrapped.lander.awake
        crash = terminated and not landed
        stats["return"].append(total)
        stats["length"].append(steps)
        stats["success"].append(terminated and landed_on_pad(env))
        stats["landed"].append(landed)
        stats["crash"].append(crash)
        stats["dry_crash"].append(crash and ran_dry)
        stats["fuel"].append(fuel)

    return {key: np.array(values) for key, values in stats.items()}


def summarize(stats, cost_limit=None):
    """Mean of each statistic as plain floats (easy to print or dump to json).

    With a cost_limit (the budget d) the share of episodes that burned more than d is
    added as violation_rate. The constraint is on the mean fuel, so a policy that meets
    it on average still exceeds d in some episodes: report both.
    """
    summary = {
        "mean_return": float(stats["return"].mean()),
        "success_rate": float(stats["success"].mean()),
        "mean_fuel": float(stats["fuel"].mean()),
        "mean_length": float(stats["length"].mean()),
        "n_episodes": int(len(stats["return"])),
    }
    # older callers may pass stats without these keys
    for key, name in [
        ("landed", "landed_rate"),
        ("crash", "crash_rate"),
        ("dry_crash", "dry_crash_rate"),
    ]:
        if key in stats:
            summary[name] = float(stats[key].mean())
    if cost_limit is not None:
        summary["cost_limit"] = float(cost_limit)
        summary["violation_rate"] = float((stats["fuel"] > cost_limit).mean())
    return summary


def evaluate(act, make_env, n_episodes=100, seed=0, cost_limit=None, modes=("sampled", "greedy")):
    """Evaluate a policy with sampled and with greedy actions.

    act(obs, deterministic) -> action. Both modes fly the same initial states. The
    torch seed is reset before each mode, so sampled actions are reproducible.
    Returns {mode: summary}, each summary also holding the per-episode fuel and success
    under "episodes", so violation rates for other budgets can be computed later.
    """
    results = {}
    for mode in modes:
        deterministic = MODES[mode]
        torch.manual_seed(seed)
        stats = run_episodes(lambda obs: act(obs, deterministic), make_env(), n_episodes, seed)
        summary = summarize(stats, cost_limit)
        summary["episodes"] = {
            "fuel": stats["fuel"].tolist(),
            "success": stats["success"].astype(bool).tolist(),
        }
        results[mode] = summary
    return results


def sb3_act(model):
    """act(obs, deterministic) for a Stable-Baselines3 model.

    For PPO "sampled" draws from the policy. For DQN it is epsilon-greedy with the
    model's final exploration rate, so for DQN the greedy result is the main one.
    """

    def act(obs, deterministic):
        action, _ = model.predict(obs, deterministic=deterministic)
        return int(action)

    return act
