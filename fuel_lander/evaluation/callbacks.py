"""Stable-Baselines3 callbacks that log training progress for our metrics.

    model.learn(
        total_steps,
        callback=[
            ProgressLogger(out_dir / "progress.csv"),
            EvalLogger(make_env, out_dir / "evaluations.csv", cost_limit=70,
                       best_model_path=out_dir / "best_model"),
        ],
    )

For the fuel to show up in progress.csv the training env needs a Monitor that records
fuel_used: make_vec_env(..., monitor_kwargs=MONITOR_KWARGS). With a FuelPenalty env use
PENALTY_MONITOR_KWARGS, so the return is logged without the penalty.
"""

import csv

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from fuel_lander.evaluation.episodes import run_episodes, sb3_act, summarize

# let SB3's Monitor keep the fuel of each finished training episode
MONITOR_KWARGS = dict(info_keywords=("fuel_used",))
# and the return before the fuel penalty (FuelPenalty puts it in info)
PENALTY_MONITOR_KWARGS = dict(info_keywords=("fuel_used", "raw_return"))

# evaluation episodes during training use their own seeds, so picking the best
# checkpoint on them does not leak into the final evaluation (seeds 10_000+)
CALLBACK_EVAL_SEED = 20_000

EVAL_COLUMNS = [
    "steps",
    "success_rate",
    "mean_return",
    "mean_fuel",
    "crash_rate",
    "dry_crash_rate",
    "violation_rate",
]


class ProgressLogger(BaseCallback):
    """Write the mean return, length and fuel of the last 100 training episodes.

    Columns match the from-scratch PPO logs (steps, mean_return, mean_length, mean_cost),
    so scripts/plot_lagrangian.py can read them. With log_every=None a row is written
    after every rollout (PPO); DQN rollouts are only a few steps, so pass log_every.
    When the Monitor recorded raw_return (training with a reward penalty), mean_return is
    the return without the penalty, so it is comparable with the other methods.
    """

    def __init__(self, path, log_every=None):
        super().__init__()
        self.path = path
        self.log_every = log_every
        self.last_log = 0
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(["steps", "mean_return", "mean_length", "mean_cost"])

    def _write(self):
        episodes = self.model.ep_info_buffer
        row = [self.num_timesteps]
        return_key = "raw_return" if any("raw_return" in ep for ep in episodes) else "r"
        for key in (return_key, "l", "fuel_used"):
            values = [ep[key] for ep in episodes if key in ep]
            row.append(float(np.mean(values)) if values else float("nan"))
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow(row)

    def _on_step(self):
        if self.log_every and self.num_timesteps - self.last_log >= self.log_every:
            self.last_log = self.num_timesteps
            self._write()
        return True

    def _on_rollout_end(self):
        if self.log_every is None:
            self._write()

    def _on_training_end(self):
        # with a step interval, the steps after the last full interval are logged too
        if self.log_every and self.num_timesteps > self.last_log:
            self.last_log = self.num_timesteps
            self._write()


class EvalLogger(BaseCallback):
    """Every eval_every steps, test the current policy and append a row to evaluations.csv.

    make_env() must build the evaluation env: the tank env without any reward shaping, so
    returns are comparable across methods. With best_model_path the model with the highest
    success rate so far (ties broken by return) is saved there, as SB3's EvalCallback does.
    """

    def __init__(
        self,
        make_env,
        path,
        eval_every=50_000,
        n_episodes=20,
        deterministic=False,
        cost_limit=None,
        best_model_path=None,
        seed=CALLBACK_EVAL_SEED,
    ):
        super().__init__()
        self.env = make_env()
        self.path = path
        self.eval_every = eval_every
        self.n_episodes = n_episodes
        self.deterministic = deterministic
        self.cost_limit = cost_limit
        self.best_model_path = best_model_path
        self.seed = seed
        self.last_eval = 0
        self.best = None
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(EVAL_COLUMNS)

    def evaluate_now(self):
        """Run the evaluation episodes, log them and return the summary."""
        act = sb3_act(self.model)
        stats = run_episodes(
            lambda obs: act(obs, self.deterministic), self.env, self.n_episodes, self.seed
        )
        summary = summarize(stats, self.cost_limit)
        summary["violation_rate"] = summary.get("violation_rate", float("nan"))
        row = [self.num_timesteps] + [summary[key] for key in EVAL_COLUMNS[1:]]
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow(row)

        score = (summary["success_rate"], summary["mean_return"])
        if self.best is None or score > self.best:
            self.best = score
            if self.best_model_path is not None:
                self.model.save(self.best_model_path)
        return summary

    def _on_step(self):
        if self.num_timesteps - self.last_eval >= self.eval_every:
            self.last_eval = self.num_timesteps
            self.evaluate_now()
        return True

    def _on_training_end(self):
        # make sure the final policy is in the log too
        if self.num_timesteps > self.last_eval:
            self.last_eval = self.num_timesteps
            self.evaluate_now()
