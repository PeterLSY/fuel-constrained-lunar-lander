"""Train SB3's DQN on the original LunarLander-v3 (no fuel limit).

    python -m scripts.sb3_dqn_baseline --seed 0 --total-steps 500000

Baseline for the main comparison. DQN often reaches a good policy and then partly
forgets it (2 of 5 seeds had 0-2% success at 500k steps although every seed reached a
training return of 185-230 before), so the policy is evaluated greedily every
--eval-every steps on separate seeds and the best checkpoint is kept.

Writes to runs/sb3_dqn_seed<seed>/:
    progress.csv      training curve (mean return of the last 100 training episodes)
    evaluations.csv   greedy success rate etc. every --eval-every steps
    model.zip         final model, best_model.zip the best one during training
    eval.json         final model, sampled and greedy, plus "best" for best_model.zip.
                      For DQN "sampled" is epsilon-greedy, greedy is the main result.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env

from fuel_lander.evaluation.callbacks import EvalLogger, ProgressLogger
from fuel_lander.evaluation.episodes import evaluate, sb3_act

ENV_ID = "LunarLander-v3"
EVAL_SEED = 10_000

# rl-baselines3-zoo's tuned DQN settings for LunarLander
DQN_HPARAMS = dict(
    learning_rate=6.3e-4,
    batch_size=128,
    buffer_size=50_000,
    learning_starts=0,
    gamma=0.99,
    target_update_interval=250,
    train_freq=4,
    gradient_steps=-1,
    exploration_fraction=0.12,
    exploration_final_eps=0.1,
    policy_kwargs=dict(net_arch=[256, 256]),
)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--out-dir", type=str, default=None)
    # the networks are small, so the CPU is usually as fast as a GPU here
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args(argv)

    torch.set_num_threads(1)

    out_dir = Path(args.out_dir or f"runs/sb3_dqn_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_eval_env():
        return gym.make(ENV_ID)

    env = make_vec_env(ENV_ID, n_envs=1, seed=args.seed)
    model = DQN("MlpPolicy", env, seed=args.seed, device=args.device, **DQN_HPARAMS)
    # DQN ends a "rollout" every train_freq steps, so log on a fixed step interval
    callbacks = [
        ProgressLogger(out_dir / "progress.csv", log_every=10_000),
        EvalLogger(
            make_eval_env,
            out_dir / "evaluations.csv",
            eval_every=args.eval_every,
            deterministic=True,
            best_model_path=out_dir / "best_model",
        ),
    ]
    model.learn(args.total_steps, callback=callbacks)
    model.save(out_dir / "model")

    results = {"algo": "dqn", "total_steps": args.total_steps, "seed": args.seed}
    results.update(evaluate(sb3_act(model), make_eval_env, args.eval_episodes, EVAL_SEED))
    best = DQN.load(out_dir / "best_model.zip", device=args.device)
    results["best"] = evaluate(sb3_act(best), make_eval_env, args.eval_episodes, EVAL_SEED)

    with open(out_dir / "eval.json", "w") as f:
        json.dump(results, f, indent=2)
    for name, section in [("final", results), ("best", results["best"])]:
        s = section["greedy"]
        print(
            f"{name:<5} greedy success {s['success_rate']:.2f} | "
            f"return {s['mean_return']:7.1f} | fuel {s['mean_fuel']:6.1f} | "
            f"crash {s['crash_rate']:.2f}"
        )


if __name__ == "__main__":
    main()
