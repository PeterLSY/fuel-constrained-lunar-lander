"""SAC written from scratch for continuous actions (Haarnoja et al., 2018).

The design follows Stable-Baselines3's SAC so the two can be compared: a Gaussian policy
squashed by tanh, two Q networks with target copies, and an entropy coefficient alpha that
is tuned to keep the policy entropy at -action_dim.

It is for the stretch goal, the continuous LunarLander where the fuel is proportional to the
throttle (fuel_lander/envs/continuous.py). Actions are assumed to be in [-1, 1].
"""

import copy
import csv
import time
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fuel_lander.agents.ppo import COST_KEY

# Settings of RL Baselines3 Zoo for SAC on LunarLanderContinuous-v3. The zoo also lowers the
# learning rate linearly to 0, here it is constant.
LUNAR_LANDER_SAC_HPARAMS = dict(
    learning_rate=7.3e-4,
    batch_size=256,
    buffer_size=1_000_000,
    gamma=0.99,
    tau=0.01,
    learning_starts=10_000,
    hidden=(400, 300),
)

# the policy's log standard deviation is kept in this range
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


def mlp(in_dim, out_dim, hidden):
    layers = []
    for width in hidden:
        layers += [nn.Linear(in_dim, width), nn.ReLU()]
        in_dim = width
    layers.append(nn.Linear(in_dim, out_dim))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Gaussian policy squashed by tanh, so every action is in (-1, 1)."""

    def __init__(self, obs_dim, action_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(obs_dim, 2 * action_dim, hidden)

    def forward(self, obs):
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        return mean, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs):
        """A sampled action and its log probability."""
        mean, log_std = self(obs)
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        logp = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        # change of variables for a = tanh(u). log(1 - tanh(u)^2) is written in a form
        # that does not lose precision for large |u|.
        logp = logp - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return torch.tanh(u), logp

    def mean_action(self, obs):
        mean, _ = self(obs)
        return torch.tanh(mean)


class QNetwork(nn.Module):
    """Q(s, a) for one batch of observations and actions."""

    def __init__(self, obs_dim, action_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(obs_dim + action_dim, 1, hidden)

    def forward(self, obs, actions):
        return self.net(torch.cat([obs, actions], dim=-1)).squeeze(-1)


class ReplayBuffer:
    """The last `capacity` transitions, sampled uniformly."""

    def __init__(self, capacity, obs_dim, action_dim, seed=0):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.costs = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.capacity = capacity
        self.size = 0
        self.pos = 0
        # its own generator, so sampling does not depend on anything else that draws numbers
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, cost, next_obs, done):
        i = self.pos
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.costs[i] = cost
        self.next_obs[i] = next_obs
        self.dones[i] = done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        fields = ["obs", "actions", "rewards", "costs", "next_obs", "dones"]
        return {name: torch.as_tensor(getattr(self, name)[idx]) for name in fields}


def soft_update(target, source, tau):
    """target <- (1 - tau) * target + tau * source"""
    with torch.no_grad():
        for t, s in zip(target.parameters(), source.parameters()):
            t.mul_(1 - tau).add_(tau * s)


class SAC:
    """Soft actor-critic with one environment and one gradient step per env step.

    make_env is a function with no arguments that returns a new environment, as for PPO.
    Default hyperparameters are the same as SB3's.

    learning_starts: the first steps use uniformly random actions and nothing is trained.
    target_entropy: what alpha is tuned for, -action_dim if not given.
    cost_critic: if True a Q network is trained on the cost the environment reports in
        info["fuel_cost"]. Plain SAC does not need it, it is there for SACLagrangian.

    The return that is logged uses info["raw_reward"] where the environment has it, so runs
    with a fuel penalty on the reward (FuelPenalty) log the return without the penalty.
    """

    def __init__(
        self,
        make_env,
        learning_rate=3e-4,
        buffer_size=1_000_000,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        learning_starts=100,
        hidden=(256, 256),
        target_entropy=None,
        seed=0,
        cost_critic=False,
    ):
        torch.manual_seed(seed)

        self.env = make_env()
        self.obs_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.shape[0]
        self.hidden = tuple(hidden)
        self.has_cost_critic = cost_critic

        self.actor = Actor(self.obs_dim, self.action_dim, self.hidden)
        self.q1 = QNetwork(self.obs_dim, self.action_dim, self.hidden)
        self.q2 = QNetwork(self.obs_dim, self.action_dim, self.hidden)
        self.q1_target = copy.deepcopy(self.q1)
        self.q2_target = copy.deepcopy(self.q2)
        self.log_alpha = torch.zeros(1, requires_grad=True)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        q_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self.critic_opt = torch.optim.Adam(q_params, lr=learning_rate)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=learning_rate)
        if cost_critic:
            # One network is enough here. The minimum of two is used for the reward to
            # avoid overestimating it, for a cost that would err on the unsafe side.
            self.qc = QNetwork(self.obs_dim, self.action_dim, self.hidden)
            self.qc_target = copy.deepcopy(self.qc)
            self.cost_opt = torch.optim.Adam(self.qc.parameters(), lr=learning_rate)

        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        self.learning_starts = learning_starts
        self.target_entropy = -float(self.action_dim) if target_entropy is None else target_entropy
        self.buffer = ReplayBuffer(buffer_size, self.obs_dim, self.action_dim, seed)

        self.env.action_space.seed(seed)
        self.obs, _ = self.env.reset(seed=seed)
        self.ep_return = 0.0
        self.ep_cost = 0.0
        self.ep_length = 0
        # last 100 finished training episodes, only used for logging
        self.recent_returns = deque(maxlen=100)
        self.recent_costs = deque(maxlen=100)
        self.recent_lengths = deque(maxlen=100)
        self.total_steps = 0

    @property
    def alpha(self):
        return float(self.log_alpha.detach().exp())

    def predict(self, obs, deterministic=True):
        """Action for a single observation: the mean action, or a sample from the policy."""
        obs = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            if deterministic:
                action = self.actor.mean_action(obs)
            else:
                action, _ = self.actor.sample(obs)
        return action.numpy()

    def episode_finished(self, cost):
        """Called with the total cost of every finished training episode."""

    def collect_step(self):
        """One step in the environment, stored in the replay buffer."""
        if self.total_steps < self.learning_starts:
            action = self.env.action_space.sample()
        else:
            action = self.predict(self.obs, deterministic=False)

        next_obs, reward, terminated, truncated, info = self.env.step(action)
        cost = info.get(COST_KEY, 0.0)
        # Only a real end of the episode is stored as done. At the time limit the next
        # state still has a value, so the target keeps bootstrapping from it.
        self.buffer.add(self.obs, action, reward, cost, next_obs, float(terminated))

        self.ep_return += info.get("raw_reward", reward)
        self.ep_cost += cost
        self.ep_length += 1
        self.total_steps += 1

        if terminated or truncated:
            self.recent_returns.append(self.ep_return)
            self.recent_costs.append(self.ep_cost)
            self.recent_lengths.append(self.ep_length)
            if self.total_steps > self.learning_starts:
                self.episode_finished(self.ep_cost)
            self.ep_return = 0.0
            self.ep_cost = 0.0
            self.ep_length = 0
            next_obs, _ = self.env.reset()
        self.obs = next_obs

    def actor_objective(self, obs, actions, logps, alpha):
        """What the actor minimizes for its own actions, one value per observation."""
        q = torch.min(self.q1(obs, actions), self.q2(obs, actions))
        return alpha * logps - q

    def update(self):
        """One gradient step for alpha, the critics and the actor on a sampled batch."""
        batch = self.buffer.sample(self.batch_size)
        obs, next_obs, dones = batch["obs"], batch["next_obs"], batch["dones"]
        alpha = self.log_alpha.exp().detach()

        # alpha goes up while the entropy (-logp on average) is below the target
        new_actions, logps = self.actor.sample(obs)
        alpha_loss = -(self.log_alpha * (logps.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            next_actions, next_logps = self.actor.sample(next_obs)
            next_q = torch.min(
                self.q1_target(next_obs, next_actions), self.q2_target(next_obs, next_actions)
            )
            target = batch["rewards"] + self.gamma * (1 - dones) * (next_q - alpha * next_logps)
        q1 = self.q1(obs, batch["actions"])
        q2 = self.q2(obs, batch["actions"])
        critic_loss = 0.5 * (F.mse_loss(q1, target) + F.mse_loss(q2, target))
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        stats = {
            "critic_loss": critic_loss.item(),
            "alpha": alpha.item(),
            "entropy": -logps.mean().item(),
        }

        if self.has_cost_critic:
            with torch.no_grad():
                next_qc = self.qc_target(next_obs, next_actions)
                cost_target = batch["costs"] + self.gamma * (1 - dones) * next_qc
            cost_loss = F.mse_loss(self.qc(obs, batch["actions"]), cost_target)
            self.cost_opt.zero_grad()
            cost_loss.backward()
            self.cost_opt.step()
            stats["cost_critic_loss"] = cost_loss.item()

        actor_loss = self.actor_objective(obs, new_actions, logps, alpha).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        stats["actor_loss"] = actor_loss.item()

        soft_update(self.q1_target, self.q1, self.tau)
        soft_update(self.q2_target, self.q2, self.tau)
        if self.has_cost_critic:
            soft_update(self.qc_target, self.qc, self.tau)
        return stats

    def stat_names(self):
        """Columns of progress.csv that come from update()."""
        names = ["critic_loss", "actor_loss", "alpha", "entropy"]
        if self.has_cost_critic:
            names.append("cost_critic_loss")
        return names

    def extra_stats(self):
        """More columns for progress.csv, read at the time a row is written."""
        return {}

    def learn(self, total_steps, log_path=None, verbose=True, callback=None, log_every=5000):
        """Train until total_steps environment steps have been taken.

        If log_path is given, one row every log_every steps is written there as CSV, with
        the losses averaged over those steps. callback(agent) is called after every row,
        for example to test the policy during training (fuel_lander.evaluation.periodic).
        """
        start = time.time()
        first_row = True
        collected = defaultdict(list)
        while self.total_steps < total_steps:
            self.collect_step()
            if self.total_steps > self.learning_starts and self.buffer.size >= self.batch_size:
                for name, value in self.update().items():
                    collected[name].append(value)

            if self.total_steps % log_every != 0 and self.total_steps < total_steps:
                continue

            if self.recent_returns:
                mean_return = float(np.mean(self.recent_returns))
                mean_cost = float(np.mean(self.recent_costs))
                mean_length = float(np.mean(self.recent_lengths))
            else:
                mean_return = mean_cost = mean_length = float("nan")
            # nan until the first update, so every row has the same columns
            stats = {
                name: float(np.mean(collected[name])) if collected[name] else float("nan")
                for name in self.stat_names()
            }
            stats.update(self.extra_stats())
            collected.clear()
            elapsed = time.time() - start

            if verbose:
                print(
                    f"steps {self.total_steps:>8d} | return {mean_return:8.1f} | "
                    f"cost {mean_cost:6.1f} | length {mean_length:6.1f} | "
                    f"alpha {stats['alpha']:.3f} | {elapsed:5.0f}s"
                )
            if log_path is not None:
                row = {
                    "steps": self.total_steps,
                    "mean_return": mean_return,
                    "mean_cost": mean_cost,
                    "mean_length": mean_length,
                    **stats,
                    "time": elapsed,
                }
                with open(log_path, "w" if first_row else "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if first_row:
                        writer.writeheader()
                    writer.writerow(row)
                first_row = False

            if callback is not None:
                callback(self)

    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "hidden": self.hidden,
            },
            path,
        )


def load_actor(path):
    """Load the policy saved with SAC.save."""
    data = torch.load(path)
    actor = Actor(data["obs_dim"], data["action_dim"], data["hidden"])
    actor.load_state_dict(data["actor"])
    return actor
