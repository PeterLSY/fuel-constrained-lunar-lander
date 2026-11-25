"""Evaluate trained from-scratch agents with and without the fuel-reserve shield.

    python -m scripts.evaluate_shield "runs/ppo_tank260_seed*" --capacities 80 100 120
    python -m scripts.evaluate_shield "runs/ppo_tank100_seed*" --capacities 100 --cutoff --wind 5

Arguments are run directories or glob patterns (quote them on Windows) that contain a
model.pt from train_ppo or train_ppo_lagrangian. Every agent flies the same episodes
with each tank size, once without and once with the shield. Nothing is trained here, the
shield is only added at test time. Results go to runs/shield_eval.json unless --out is
given.
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from fuel_lander.agents.ppo import load_actor_critic
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.envs.shield import BRAKE_DUTY, MARGIN, MASK_SIDE_MODES, FuelShield
from fuel_lander.envs.wind import wind_kwargs
from fuel_lander.evaluation.episodes import landed_on_pad

EVAL_SEED = 10_000
METRICS = ["success", "landed", "crash", "dry_crash", "fuel", "active", "override"]


def run_episodes(act, env, n_episodes, seed):
    """Per-episode statistics as a dict of arrays.

    success    at rest on the pad
    landed     at rest anywhere
    crash      hit the ground or left the screen
    dry_crash  crash in an episode where the empty tank blocked an engine
    fuel       fuel used
    active     share of the steps with the shield active
    override   share of the steps where the shield changed the action
    """
    stats = {name: [] for name in METRICS}
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        steps, active, override, ran_dry = 0, 0, 0, False
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(act(obs))
            steps += 1
            ran_dry = ran_dry or info["fuel_blocked"]
            active += info.get("shield_active", False)
            override += info.get("shield_override", False)
            done = terminated or truncated

        landed = terminated and not env.unwrapped.lander.awake
        crash = terminated and not landed
        stats["success"].append(terminated and landed_on_pad(env))
        stats["landed"].append(landed)
        stats["crash"].append(crash)
        stats["dry_crash"].append(crash and ran_dry)
        stats["fuel"].append(info["fuel_used"])
        stats["active"].append(active / steps)
        stats["override"].append(override / steps)
    return {name: np.array(values, dtype=float) for name, values in stats.items()}


def make_policy(net, greedy):
    def act(obs):
        with torch.no_grad():
            dist = net.dist(torch.as_tensor(obs, dtype=torch.float32))
        if greedy:
            return int(dist.logits.argmax())
        return int(dist.sample())

    return act


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="run directories or glob patterns")
    parser.add_argument("--capacities", type=float, nargs="+", default=[80, 100, 120, 160, 260])
    parser.add_argument("--margin", type=float, default=MARGIN)
    parser.add_argument("--brake-duty", type=float, default=BRAKE_DUTY)
    parser.add_argument("--mask-side", choices=MASK_SIDE_MODES, default="reserve")
    parser.add_argument("--wind", type=float, default=0.0, help="wind level (envs/wind.py)")
    parser.add_argument("--cutoff", action="store_true", help="engines off when standing still")
    parser.add_argument("--episodes", type=int, default=100, help="test episodes per agent")
    parser.add_argument("--greedy", action="store_true", help="most likely action, not sampled")
    parser.add_argument("--seed", type=int, default=EVAL_SEED, help="seed of the first episode")
    parser.add_argument("--out", type=str, default="runs/shield_eval.json")
    args = parser.parse_args()

    run_dirs = []
    for pattern in args.runs:
        run_dirs += sorted(glob.glob(pattern))
    run_dirs = [d for d in run_dirs if (Path(d) / "model.pt").exists()]
    if not run_dirs:
        raise SystemExit("no run directories with a model.pt found")

    def make_env(capacity, shielded):
        env = make_fuel_lander(capacity, cutoff=args.cutoff, **wind_kwargs(args.wind))
        if shielded:
            env = FuelShield(
                env, margin=args.margin, mask_side=args.mask_side, brake_duty=args.brake_duty
            )
        return env

    policy = "greedy" if args.greedy else "sampled"
    print(
        f"{len(run_dirs)} agents x {args.episodes} episodes, {policy} policy, "
        f"wind {args.wind:g}, cutoff {'on' if args.cutoff else 'off'}, "
        f"margin {args.margin:g}, brake duty {args.brake_duty:g}, mask_side {args.mask_side}\n"
    )
    print(
        f"{'tank':>5} {'shield':>7} | {'success':>7} {'landed':>7} {'crash':>6} {'dry crash':>9} "
        f"| {'fuel':>6} {'active':>7} {'override':>8}"
    )

    results = []
    for capacity in args.capacities:
        for shielded in (False, True):
            # one row per agent, so the mean over agents can be reported
            per_agent = {name: [] for name in METRICS}
            for run_dir in run_dirs:
                # the same sampled actions for both settings as long as nothing differs
                torch.manual_seed(args.seed)
                net = load_actor_critic(Path(run_dir) / "model.pt")
                stats = run_episodes(
                    make_policy(net, args.greedy),
                    make_env(capacity, shielded),
                    args.episodes,
                    args.seed,
                )
                for name in METRICS:
                    per_agent[name].append(float(stats[name].mean()))

            row = {name: float(np.mean(values)) for name, values in per_agent.items()}
            results.append(
                {"capacity": capacity, "shield": shielded, **row, "per_agent": per_agent}
            )
            print(
                f"{capacity:>5g} {'yes' if shielded else 'no':>7} | {row['success']:>7.0%} "
                f"{row['landed']:>7.0%} {row['crash']:>6.0%} {row['dry_crash']:>9.0%} "
                f"| {row['fuel']:>6.1f} {row['active']:>7.0%} {row['override']:>8.0%}"
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(
            {
                "runs": run_dirs,
                "episodes_per_agent": args.episodes,
                "policy": policy,
                "wind": args.wind,
                "cutoff": args.cutoff,
                "margin": args.margin,
                "brake_duty": args.brake_duty,
                "mask_side": args.mask_side,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
