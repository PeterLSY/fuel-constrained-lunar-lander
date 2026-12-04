"""SAC-Lagrangian: SAC with a limit on the expected cost per episode.

The problem is the same as in ppo_lagrangian.py:

    max J_R(pi)   subject to   J_C(pi) <= cost_limit

A third Q network learns the discounted cost of the policy (info["fuel_cost"]), and the
actor minimizes

    alpha * log pi(a|s) - Q_R(s, a) + lambda * Q_C(s, a)

PPO-Lagrangian updates lambda once per rollout with the mean cost of the episodes in it.
SAC has no rollouts, so lambda follows dual ascent after every finished training episode,
with the cost of that episode:

    lambda <- max(0, lambda + lambda_lr * (episode cost - cost_limit))

The episodes with random actions at the start of training are left out. One episode is a
noisy estimate of J_C, so lambda_lr has to be much smaller than for PPO-Lagrangian.
"""

from fuel_lander.agents.sac import SAC


class SACLagrangian(SAC):
    """SAC with a Lagrange multiplier on the episode cost.

    cost_limit: the budget d for the expected cost per episode.
    lambda_lr: step size of the dual ascent, applied once per episode.
    lambda_init: starting value of lambda. With lambda_lr=0 it stays there.
    Everything else is passed on to SAC.
    """

    def __init__(self, make_env, cost_limit, lambda_lr=1e-4, lambda_init=0.0, **sac_kwargs):
        super().__init__(make_env, cost_critic=True, **sac_kwargs)
        self.cost_limit = cost_limit
        self.lambda_lr = lambda_lr
        self.lam = lambda_init

    def episode_finished(self, cost):
        self.lam = max(0.0, self.lam + self.lambda_lr * (cost - self.cost_limit))

    def actor_objective(self, obs, actions, logps, alpha):
        return super().actor_objective(obs, actions, logps, alpha) + self.lam * self.qc(
            obs, actions
        )

    def extra_stats(self):
        return {"lambda": self.lam}
