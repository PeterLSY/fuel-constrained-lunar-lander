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

Dual ascent only integrates the constraint violation, so lambda reacts slowly with a
small step size and oscillates with a large one. The PID update of Stooke et al.
(2020) adds a proportional and a derivative term:

    integral <- max(0, integral + lambda_lr * (J_C - cost_limit))
    lambda   <- max(0, lambda_kp * (J_C - cost_limit) + integral
                       + lambda_kd * max(0, J_C - previous J_C))

With lambda_kp = lambda_kd = 0 this is the dual ascent from above.
"""

import numpy as np

from fuel_lander.agents.ppo import PPO


class PPOLagrangian(PPO):
    """PPO with a Lagrange multiplier on the episode cost.

    cost_limit: the budget d for the expected cost per episode.
    lambda_lr: step size of the dual ascent. In the PID update it is the integral gain.
    lambda_init: starting value of lambda. With lambda_lr=0 it stays there, which
        works like PPO with a fixed penalty of lambda_init per unit of cost.
    lambda_kp: proportional gain. Adds to lambda while the cost is over the limit and
        takes away from it below the limit, which damps the oscillation.
    lambda_kd: derivative gain. Only acts while the cost is going up.
    cost_smoothing: the P and D terms use an exponential moving average of the cost
        with this weight on the old value, because the cost of one rollout is noisy.
        0 turns it off. The integral always uses the cost of the rollout itself.
    Everything else is passed on to PPO.
    """

    def __init__(
        self,
        make_env,
        cost_limit,
        lambda_lr=0.001,
        lambda_init=0.0,
        lambda_kp=0.0,
        lambda_kd=0.0,
        cost_smoothing=0.0,
        **ppo_kwargs,
    ):
        super().__init__(make_env, cost_critic=True, **ppo_kwargs)
        self.cost_limit = cost_limit
        self.lambda_lr = lambda_lr
        self.lambda_kp = lambda_kp
        self.lambda_kd = lambda_kd
        self.cost_smoothing = cost_smoothing
        self.lam = lambda_init
        # the integral part of lambda. Without P and D terms it is lambda itself
        self.lam_integral = lambda_init
        self.smooth_cost = None

    def update_lambda(self, episode_costs):
        """One update of lambda. Does nothing if no episode finished."""
        if len(episode_costs) == 0:
            return
        mean_cost = float(np.mean(episode_costs))
        self.lam_integral = max(
            0.0, self.lam_integral + self.lambda_lr * (mean_cost - self.cost_limit)
        )

        if self.smooth_cost is None:
            # first rollout: no previous cost, so the derivative term starts at zero
            self.smooth_cost = mean_cost
        previous = self.smooth_cost
        a = self.cost_smoothing
        self.smooth_cost = a * previous + (1 - a) * mean_cost

        p_term = self.lambda_kp * (self.smooth_cost - self.cost_limit)
        d_term = self.lambda_kd * max(0.0, self.smooth_cost - previous)
        self.lam = max(0.0, p_term + self.lam_integral + d_term)

    def policy_advantages(self, rollout):
        advantages = rollout["advantages"] - self.lam * rollout["cost_advantages"]
        return advantages / (1.0 + self.lam)

    def update(self, rollout):
        # lambda first, so the policy update already uses the new value
        self.update_lambda(rollout["episode_costs"])
        stats = super().update(rollout)
        stats["lambda"] = self.lam
        return stats
