"""Evaluation during training for the from-scratch agents.

    evals = PeriodicEval(make_env, out_dir / "evaluations.csv", cost_limit=70)
    agent.learn(total_steps, callback=evals)
    evals.finish(agent)

This is what callbacks.EvalLogger does for the SB3 agents. It writes the same
evaluations.csv, so scripts/summarize_runs.py gets the steps to 70% success for our PPO
and PPO-Lagrangian in the same way as for the baselines.
"""

import csv

import torch

from fuel_lander.evaluation.callbacks import CALLBACK_EVAL_SEED, EVAL_COLUMNS
from fuel_lander.evaluation.episodes import run_episodes, summarize


class PeriodicEval:
    """Test the agent about every eval_every steps and append a row to evaluations.csv.

    Pass it to PPO.learn as the callback. The policy only changes between rollouts, so the
    test runs after the first update past every multiple of eval_every. The row has the
    number of steps at that point, which is up to one rollout more than the multiple.

    make_env() must build the evaluation env: the tank env without any reward shaping.
    The number of episodes, their seeds and sampled actions are the defaults of EvalLogger.
    """

    def __init__(
        self,
        make_env,
        path,
        eval_every=50_000,
        n_episodes=20,
        deterministic=False,
        cost_limit=None,
        seed=CALLBACK_EVAL_SEED,
    ):
        self.env = make_env()
        self.path = path
        self.eval_every = eval_every
        self.n_episodes = n_episodes
        self.deterministic = deterministic
        self.cost_limit = cost_limit
        self.seed = seed
        self.last_eval = 0
        with open(self.path, "w", newline="") as f:
            csv.writer(f).writerow(EVAL_COLUMNS)

    def evaluate_now(self, agent):
        """Run the evaluation episodes, log them and return the summary."""
        # Sampling the test actions draws from the global torch generator. Put it back
        # afterwards, so a run trains exactly the same with or without evaluations.
        rng_state = torch.get_rng_state()
        torch.manual_seed(self.seed)
        stats = run_episodes(
            lambda obs: agent.predict(obs, self.deterministic),
            self.env,
            self.n_episodes,
            self.seed,
        )
        torch.set_rng_state(rng_state)

        summary = summarize(stats, self.cost_limit)
        summary["violation_rate"] = summary.get("violation_rate", float("nan"))
        row = [agent.total_steps] + [summary[key] for key in EVAL_COLUMNS[1:]]
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        self.last_eval = agent.total_steps
        return summary

    def __call__(self, agent):
        if agent.total_steps // self.eval_every > self.last_eval // self.eval_every:
            self.evaluate_now(agent)

    def finish(self, agent):
        """Test the final policy, unless that was already done after the last update."""
        if agent.total_steps > self.last_eval:
            self.evaluate_now(agent)
