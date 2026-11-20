"""PPO-Lagrangian: PPO with a limit on the expected cost per episode.

The problem is

    max J_R(pi)   subject to   J_C(pi) <= cost_limit

where J_C is the expected cost of an episode. Here the cost is the fuel burned,
which FuelWrapper reports in info["fuel_cost"].

On top of PPO there is a cost critic with its own GAE advantage. The policy is
updated with the advantage

    A = (A_R - lambda * A_C) / (1 + lambda)

and lambda follows dual ascent after every rollout:

    lambda <- max(0, lambda + lambda_lr * (J_C - cost_limit))

J_C is estimated by the mean cost of the episodes that finished in that rollout.
"""

import numpy as np

from fuel_lander.agents.ppo import PPO


class PPOLagrangian(PPO):
    """PPO with a Lagrange multiplier on the episode cost.

    cost_limit: the budget d for the expected cost per episode.
    lambda_lr: step size of the dual ascent.
    lambda_init: starting value of lambda. With lambda_lr=0 it stays there, which
        works like PPO with a fixed penalty of lambda_init per unit of cost.
    Everything else is passed on to PPO.
    """

    def __init__(self, make_env, cost_limit, lambda_lr=0.001, lambda_init=0.0, **ppo_kwargs):
        super().__init__(make_env, cost_critic=True, **ppo_kwargs)
        self.cost_limit = cost_limit
        self.lambda_lr = lambda_lr
        self.lam = lambda_init

    def update_lambda(self, episode_costs):
        """One dual ascent step. Does nothing if no episode finished."""
        if len(episode_costs) == 0:
            return
        mean_cost = float(np.mean(episode_costs))
        self.lam = max(0.0, self.lam + self.lambda_lr * (mean_cost - self.cost_limit))

    def policy_advantages(self, rollout):
        advantages = rollout["advantages"] - self.lam * rollout["cost_advantages"]
        return advantages / (1.0 + self.lam)

    def update(self, rollout):
        # lambda first, so the policy update already uses the new value
        self.update_lambda(rollout["episode_costs"])
        stats = super().update(rollout)
        stats["lambda"] = self.lam
        return stats
