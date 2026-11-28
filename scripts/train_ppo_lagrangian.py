"""Train the from-scratch PPO-Lagrangian on LunarLander with a fuel tank.

    python -m scripts.train_ppo_lagrangian --seed 0 --capacity 260 --cost-limit 120

--capacity is the size of the tank (hard limit), --cost-limit is the budget d for
the expected fuel per episode that the Lagrangian tries to keep. With --shield the
fuel-reserve shield is on during training and in every evaluation.

    python -m scripts.train_ppo_lagrangian --seed 0 --cost-limit 70 --lambda-kp 0.02

--lambda-kp and --lambda-kd turn on the PID update of lambda (--lambda-lr is its integral
gain), see fuel_lander/agents/ppo_lagrangian.py.

    python -m scripts.train_ppo_lagrangian --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5

--cutoff turns the engines off while the lander stands still and --wind sets the wind
level (fuel_lander/envs/wind.py). Both apply to training and to every evaluation.

    python -m scripts.train_ppo_lagrangian --seed 0 --cost-limit 70 --lambda-lr 0 --lambda-init 2

--lambda-lr 0 keeps lambda at --lambda-init, which is PPO with a fixed penalty.

Writes to runs/ppo_lag_tank<capacity>_d<cost-limit>_seed<seed>/, with _fixed<lambda>, _pid,
_shield, _cutoff and _wind<level> in the name when those are used:
    progress.csv      training curve (return, fuel per episode, lambda)
    evaluations.csv   success rate etc. about every --eval-every steps (PeriodicEval)
    model.pt          final model
    eval.json         final model, sampled and greedy
"""

import argparse
import json
from pathlib import Path

import torch

from fuel_lander.agents.ppo import LUNAR_LANDER_HPARAMS
from fuel_lander.agents.ppo_lagrangian import PPOLagrangian
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.envs.shield import MARGIN, make_shielded_lander
from fuel_lander.envs.wind import wind_kwargs
from fuel_lander.evaluation.episodes import evaluate
from fuel_lander.evaluation.periodic import PeriodicEval

EVAL_SEED = 10_000


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--capacity", type=float, default=260)
    parser.add_argument("--cost-limit", type=float, default=120)
    parser.add_argument("--lambda-lr", type=float, default=0.001)
    parser.add_argument("--lambda-init", type=float, default=0.0)
    parser.add_argument("--lambda-kp", type=float, default=0.0, help="proportional gain (PID)")
    parser.add_argument("--lambda-kd", type=float, default=0.0, help="derivative gain (PID)")
    parser.add_argument("--cost-smoothing", type=float, default=0.0, help="for the P and D terms")
    parser.add_argument("--shield", action="store_true", help="train and test with the shield")
    parser.add_argument("--shield-margin", type=float, default=MARGIN)
    parser.add_argument("--cutoff", action="store_true", help="engines off when standing still")
    parser.add_argument("--wind", type=float, default=0.0, help="wind level (envs/wind.py)")
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)

    # the networks are tiny, more threads only add overhead
    torch.set_num_threads(1)

    name = f"ppo_lag_tank{args.capacity:g}_d{args.cost_limit:g}"
    if args.lambda_lr == 0:
        # lambda never changes, keep these runs apart from the ones that learn it
        name += f"_fixed{args.lambda_init:g}"
    if args.lambda_kp > 0 or args.lambda_kd > 0:
        name += "_pid"
    if args.shield:
        name += "_shield"
    if args.cutoff:
        name += "_cutoff"
    if args.wind > 0:
        name += f"_wind{args.wind:g}"
    out_dir = Path(args.out_dir or f"runs/{name}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    env_kwargs = dict(cutoff=args.cutoff, **wind_kwargs(args.wind))

    def make_env():
        if args.shield:
            return make_shielded_lander(args.capacity, margin=args.shield_margin, **env_kwargs)
        return make_fuel_lander(args.capacity, **env_kwargs)

    agent = PPOLagrangian(
        make_env,
        cost_limit=args.cost_limit,
        lambda_lr=args.lambda_lr,
        lambda_init=args.lambda_init,
        lambda_kp=args.lambda_kp,
        lambda_kd=args.lambda_kd,
        cost_smoothing=args.cost_smoothing,
        n_envs=args.n_envs,
        seed=args.seed,
        **LUNAR_LANDER_HPARAMS,
    )
    evals = PeriodicEval(
        make_env,
        out_dir / "evaluations.csv",
        eval_every=args.eval_every,
        cost_limit=args.cost_limit,
    )
    agent.learn(args.total_steps, log_path=out_dir / "progress.csv", callback=evals)
    evals.finish(agent)
    agent.save(out_dir / "model.pt")

    # The constraint is learned for the sampled policy. Always taking the most likely
    # action fires the engines more often and burns more fuel, so evaluate both ways.
    results = {
        "final_lambda": agent.lam,
        "lambda_lr": args.lambda_lr,
        "lambda_kp": args.lambda_kp,
        "lambda_kd": args.lambda_kd,
        "cost_smoothing": args.cost_smoothing,
        "capacity": args.capacity,
        "cost_limit": args.cost_limit,
        "shield": args.shield,
        "shield_margin": args.shield_margin if args.shield else None,
        "cutoff": args.cutoff,
        "wind": args.wind,
        "total_steps": args.total_steps,
        "seed": args.seed,
    }
    results.update(
        evaluate(agent.predict, make_env, args.eval_episodes, EVAL_SEED, args.cost_limit)
    )
    with open(out_dir / "eval.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"final lambda {agent.lam:.3f}")
    for mode in ("sampled", "greedy"):
        s = results[mode]
        print(
            f"{mode:<7} success {s['success_rate']:.2f} | return {s['mean_return']:7.1f} | "
            f"fuel {s['mean_fuel']:6.1f} | violation {s['violation_rate']:.2f} | "
            f"dry crash {s['dry_crash_rate']:.2f}"
        )


if __name__ == "__main__":
    main()
