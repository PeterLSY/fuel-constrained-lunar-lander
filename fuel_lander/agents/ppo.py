"""PPO written from scratch for discrete action spaces.

The design choices follow Stable-Baselines3's PPO (separate actor and critic
networks, orthogonal init, advantage normalization per minibatch, bootstrapping
the value when an episode hits the time limit) so the two can be compared.
"""

import csv
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# Settings commonly used for PPO on LunarLander (RL Baselines3 Zoo).
LUNAR_LANDER_HPARAMS = dict(
    n_steps=1024,
    batch_size=64,
    n_epochs=4,
    gamma=0.999,
    gae_lambda=0.98,
    ent_coef=0.01,
    learning_rate=3e-4,
    clip_range=0.2,
    vf_coef=0.5,
    max_grad_norm=0.5,
)

LOG_COLUMNS = [
    "steps",
    "mean_return",
    "mean_length",
    "pg_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "time",
]


def layer_init(layer, gain=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(in_dim, out_dim, hidden, out_gain):
    return nn.Sequential(
        layer_init(nn.Linear(in_dim, hidden)),
        nn.Tanh(),
        layer_init(nn.Linear(hidden, hidden)),
        nn.Tanh(),
        layer_init(nn.Linear(hidden, out_dim), gain=out_gain),
    )


class ActorCritic(nn.Module):
    """Policy and value function as two separate MLPs."""

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        # small gain on the policy head so the initial policy is close to uniform
        self.actor = mlp(obs_dim, n_actions, hidden, out_gain=0.01)
        self.critic = mlp(obs_dim, 1, hidden, out_gain=1.0)

    def dist(self, obs):
        return Categorical(logits=self.actor(obs))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)


def compute_gae(rewards, values, dones, last_values, gamma, gae_lambda):
    """Generalized advantage estimation.

    rewards, values and dones have shape (n_steps, n_envs). dones[t] is 1 if the
    episode ended at step t, in which case nothing is carried over from step t+1.
    last_values are the values of the observations after the final step.

    Returns (advantages, returns), where returns = advantages + values.
    """
    n_steps = rewards.shape[0]
    advantages = np.zeros_like(rewards)
    last_adv = 0.0
    for t in reversed(range(n_steps)):
        next_values = last_values if t == n_steps - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values * not_done - values[t]
        last_adv = delta + gamma * gae_lambda * not_done * last_adv
        advantages[t] = last_adv
    return advantages, advantages + values


class PPO:
    """PPO with the clipped surrogate objective.

    make_env is a function with no arguments that returns a new environment.
    Taking a function instead of an env id means wrapped environments work too.
    Default hyperparameters are the same as SB3's.
    """

    def __init__(
        self,
        make_env,
        n_envs=1,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        hidden=64,
        seed=0,
    ):
        torch.manual_seed(seed)

        self.envs = [make_env() for _ in range(n_envs)]
        self.obs_dim = self.envs[0].observation_space.shape[0]
        self.n_actions = int(self.envs[0].action_space.n)
        self.hidden = hidden
        self.net = ActorCritic(self.obs_dim, self.n_actions, hidden)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=learning_rate, eps=1e-5)

        self.n_envs = n_envs
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm

        # current observation of every env, kept between rollouts
        self.obs = np.stack([env.reset(seed=seed + i)[0] for i, env in enumerate(self.envs)])
        self.ep_return = np.zeros(n_envs)
        self.ep_length = np.zeros(n_envs, dtype=int)
        # last 100 finished training episodes, only used for logging
        self.recent_returns = deque(maxlen=100)
        self.recent_lengths = deque(maxlen=100)
        self.total_steps = 0

    def _values(self, obs):
        with torch.no_grad():
            return self.net.value(torch.as_tensor(obs, dtype=torch.float32)).numpy()

    def predict(self, obs, deterministic=True):
        """Action for a single observation."""
        with torch.no_grad():
            dist = self.net.dist(torch.as_tensor(obs, dtype=torch.float32))
        if deterministic:
            return int(dist.logits.argmax())
        return int(dist.sample())

    def collect_rollout(self):
        """Run every env for n_steps and return the data needed for an update."""
        T, N = self.n_steps, self.n_envs
        obs_buf = np.zeros((T, N, self.obs_dim), dtype=np.float32)
        action_buf = np.zeros((T, N), dtype=np.int64)
        logp_buf = np.zeros((T, N), dtype=np.float32)
        reward_buf = np.zeros((T, N), dtype=np.float32)
        value_buf = np.zeros((T, N), dtype=np.float32)
        done_buf = np.zeros((T, N), dtype=np.float32)

        for t in range(T):
            obs_t = torch.as_tensor(self.obs, dtype=torch.float32)
            with torch.no_grad():
                dist = self.net.dist(obs_t)
                actions = dist.sample()
                logps = dist.log_prob(actions)
                values = self.net.value(obs_t)

            obs_buf[t] = self.obs
            action_buf[t] = actions.numpy()
            logp_buf[t] = logps.numpy()
            value_buf[t] = values.numpy()

            for i, env in enumerate(self.envs):
                next_obs, reward, terminated, truncated, _ = env.step(int(actions[i]))
                self.ep_return[i] += reward
                self.ep_length[i] += 1

                if truncated and not terminated:
                    # Time limit reached, but the episode did not really end. Add the
                    # value of the last state so the return is not cut short.
                    reward += self.gamma * float(self._values(next_obs))

                done = terminated or truncated
                if done:
                    self.recent_returns.append(self.ep_return[i])
                    self.recent_lengths.append(self.ep_length[i])
                    self.ep_return[i] = 0.0
                    self.ep_length[i] = 0
                    next_obs, _ = env.reset()

                reward_buf[t, i] = reward
                done_buf[t, i] = float(done)
                self.obs[i] = next_obs

        self.total_steps += T * N
        last_values = self._values(self.obs)
        advantages, returns = compute_gae(
            reward_buf, value_buf, done_buf, last_values, self.gamma, self.gae_lambda
        )
        return {
            "obs": obs_buf,
            "actions": action_buf,
            "logps": logp_buf,
            "advantages": advantages,
            "returns": returns,
        }

    def update(self, rollout):
        """Several epochs of minibatch updates on one rollout."""
        # flatten (n_steps, n_envs, ...) into one batch
        obs = torch.as_tensor(rollout["obs"]).reshape(-1, self.obs_dim)
        actions = torch.as_tensor(rollout["actions"]).reshape(-1)
        old_logps = torch.as_tensor(rollout["logps"]).reshape(-1)
        advantages = torch.as_tensor(rollout["advantages"]).reshape(-1)
        returns = torch.as_tensor(rollout["returns"]).reshape(-1)

        n = obs.shape[0]
        stats = {"pg_loss": [], "value_loss": [], "entropy": [], "approx_kl": []}

        for _ in range(self.n_epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]

                dist = self.net.dist(obs[idx])
                logps = dist.log_prob(actions[idx])
                ratio = torch.exp(logps - old_logps[idx])

                adv = advantages[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                clipped = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range)
                pg_loss = -torch.min(ratio * adv, clipped * adv).mean()
                value_loss = F.mse_loss(self.net.value(obs[idx]), returns[idx])
                entropy = dist.entropy().mean()

                loss = pg_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                stats["pg_loss"].append(pg_loss.item())
                stats["value_loss"].append(value_loss.item())
                stats["entropy"].append(entropy.item())
                with torch.no_grad():
                    log_ratio = logps - old_logps[idx]
                    approx_kl = ((torch.exp(log_ratio) - 1) - log_ratio).mean()
                stats["approx_kl"].append(approx_kl.item())

        return {k: float(np.mean(v)) for k, v in stats.items()}

    def learn(self, total_steps, log_path=None, verbose=True):
        """Train until at least total_steps environment steps have been collected.

        If log_path is given, one row per rollout is written there as CSV.
        """
        if log_path is not None:
            with open(log_path, "w", newline="") as f:
                csv.writer(f).writerow(LOG_COLUMNS)

        start = time.time()
        while self.total_steps < total_steps:
            rollout = self.collect_rollout()
            stats = self.update(rollout)

            if self.recent_returns:
                mean_return = float(np.mean(self.recent_returns))
                mean_length = float(np.mean(self.recent_lengths))
            else:
                mean_return = mean_length = float("nan")
            elapsed = time.time() - start

            if verbose:
                print(
                    f"steps {self.total_steps:>8d} | return {mean_return:8.1f} | "
                    f"length {mean_length:6.1f} | kl {stats['approx_kl']:.4f} | "
                    f"{elapsed:5.0f}s"
                )
            if log_path is not None:
                row = [
                    self.total_steps,
                    mean_return,
                    mean_length,
                    stats["pg_loss"],
                    stats["value_loss"],
                    stats["entropy"],
                    stats["approx_kl"],
                    elapsed,
                ]
                with open(log_path, "a", newline="") as f:
                    csv.writer(f).writerow(row)

    def save(self, path):
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "obs_dim": self.obs_dim,
                "n_actions": self.n_actions,
                "hidden": self.hidden,
            },
            path,
        )


def load_actor_critic(path):
    """Load a network saved with PPO.save."""
    data = torch.load(path)
    net = ActorCritic(data["obs_dim"], data["n_actions"], data["hidden"])
    net.load_state_dict(data["state_dict"])
    return net
