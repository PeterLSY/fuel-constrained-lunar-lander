"""Train SB3 PPO or DQN on the fuel tank env with a fixed fuel penalty.

    python -m scripts.train_sb3_penalty --algo ppo --beta 0.3 --seed 0
    python -m scripts.train_sb3_penalty --algo dqn --beta 1.0 --seed 0 --total-steps 1000000

The agent trains on r - beta * fuel_cost (fuel_lander.envs.penalty), with a tank of
--capacity. All evaluation is on the plain tank env, so returns do not include the
penalty. --cost-limit is the budget d and is only used to report the violation rate.

Writes to runs/sb3_<algo>_beta<beta>_seed<seed>/:
    progress.csv      training curve (return without the penalty, fuel per episode)
    evaluations.csv   success rate etc. every --eval-every steps (EvalLogger)
    model.zip         final model, best_model.zip the best one during training
    eval.json         final model, sampled and greedy, plus "best" for best_model.zip
"""

import argparse
import json
from pathlib import Path

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env

from fuel_lander.agents.ppo import LUNAR_LANDER_HPARAMS
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.envs.penalty import make_penalized_lander
from fuel_lander.evaluation.callbacks import PENALTY_MONITOR_KWARGS, EvalLogger, ProgressLogger
from fuel_lander.evaluation.episodes import evaluate, sb3_act
from scripts.sb3_dqn_baseline import DQN_HPARAMS

EVAL_SEED = 10_000

ALGOS = {
    # PPO: Suyang's settings, the same as the from-scratch PPO and PPO-Lagrangian
    "ppo": dict(cls=PPO, hparams=LUNAR_LANDER_HPARAMS, n_envs=16, total_steps=2_000_000,
                log_every=None),
    # DQN: one env, the rollouts are only train_freq steps, so log on a step interval
    "dqn": dict(cls=DQN, hparams=DQN_HPARAMS, n_envs=1, total_steps=1_000_000,
                log_every=10_000),
}  # fmt: skip


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=list(ALGOS), default="ppo")
    parser.add_argument("--beta", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--capacity", type=float, default=260)
    parser.add_argument("--cost-limit", type=float, default=70, help="budget d (reporting)")
    parser.add_argument("--total-steps", type=int, default=None, help="default: 2M PPO, 1M DQN")
    parser.add_argument("--n-envs", type=int, default=None, help="default: 16 PPO, 1 DQN")
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args(argv)

    # the networks are tiny, more threads only add overhead
    torch.set_num_threads(1)

    algo = ALGOS[args.algo]
    total_steps = args.total_steps or algo["total_steps"]
    n_envs = args.n_envs or algo["n_envs"]
    out_dir = Path(args.out_dir or f"runs/sb3_{args.algo}_beta{args.beta:g}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_eval_env():
        return make_fuel_lander(capacity=args.capacity)

    env = make_vec_env(
        lambda: make_penalized_lander(args.capacity, args.beta),
        n_envs=n_envs,
        seed=args.seed,
        monitor_kwargs=PENALTY_MONITOR_KWARGS,
    )
    model = algo["cls"]("MlpPolicy", env, seed=args.seed, device="cpu", **algo["hparams"])
    # DQN's "sampled" actions are epsilon-greedy, so pick its best checkpoint greedily
    callbacks = [
        ProgressLogger(out_dir / "progress.csv", log_every=algo["log_every"]),
        EvalLogger(
            make_eval_env,
            out_dir / "evaluations.csv",
            eval_every=args.eval_every,
            deterministic=args.algo == "dqn",
            cost_limit=args.cost_limit,
            best_model_path=out_dir / "best_model",
        ),
    ]
    model.learn(total_steps, callback=callbacks)
    model.save(out_dir / "model")

    results = {
        "algo": args.algo,
        "beta": args.beta,
        "capacity": args.capacity,
        "cost_limit": args.cost_limit,
        "total_steps": total_steps,
        "seed": args.seed,
    }
    results.update(
        evaluate(sb3_act(model), make_eval_env, args.eval_episodes, EVAL_SEED, args.cost_limit)
    )
    best = algo["cls"].load(out_dir / "best_model.zip", device="cpu")
    results["best"] = evaluate(
        sb3_act(best), make_eval_env, args.eval_episodes, EVAL_SEED, args.cost_limit
    )

    with open(out_dir / "eval.json", "w") as f:
        json.dump(results, f, indent=2)
    for name, section in [("final", results), ("best", results["best"])]:
        for mode in ("sampled", "greedy"):
            s = section[mode]
            print(
                f"{name:<5} {mode:<7} success {s['success_rate']:.2f} | "
                f"return {s['mean_return']:7.1f} | fuel {s['mean_fuel']:6.1f} | "
                f"violation {s['violation_rate']:.2f} | dry crash {s['dry_crash_rate']:.2f}"
            )


if __name__ == "__main__":
    main()
