# Results so far

Baselines, budget calibration and the fixed-penalty sweep (Weeks 1 and 2). All numbers are
from 100 test episodes per seed on seeds 10_000+, which are not used for training or for
picking checkpoints. "Success" means at rest on the pad. Fuel counts 1 per main-engine frame
and 0.1 per side-engine frame. Outputs are in `runs/` (not tracked), and the commands to
reproduce them are at the end.

## Baselines on the original LunarLander-v3

No tank and no wind. 5 seeds, mean +- 95% CI over seeds.

| agent | steps | policy | success | return | fuel | crash |
|---|---|---|---|---|---|---|
| SB3 PPO (tuned) | 1M | greedy | 99% +- 2% | 256 +- 8 | 175.3 +- 18.7 | - |
| SB3 DQN, final model | 500k | greedy | 35% +- 50% | 1 +- 321 | 114.0 +- 81.7 | 54% +- 51% |
| SB3 DQN, best checkpoint | 500k | greedy | 92% +- 7% | 261 +- 15 | 106.0 +- 7.0 | 4% +- 5% |

- DQN gets good and then partly forgets. Per seed, the final models land 70 / 86 / 19 / 0 / 2%
  of the time and the best checkpoints 93 / 85 / 98 / 97 / 89%. The best checkpoints came
  from 350k-500k steps. Keeping the best checkpoint (picked every 25k steps on separate
  seeds) is what makes DQN usable as a baseline.
- DQN reaches 70% greedy success after 0.17M +- 0.12M steps.
- DQN's best checkpoints burn about 40% less fuel than PPO (106 vs 175) for a similar return.
- The Nov 15 DQN runs (`runs/sb3_dqn_nov15_seed*`) had no checkpoints. The rerun with the
  same seeds gives exactly the same final models, so the training is reproducible.

## Budget calibration

The proposal sets the budgets at about 40% / 70% / 100% of the fuel an unconstrained agent
burns. Measured on the 5 PPO agents above (greedy actions):

| wind | success | mean fuel | 100 / 180 / 260 as % of it | suggested for 40 / 70 / 100% |
|---|---|---|---|---|
| none | 99% +- 2% | 175.3 +- 18.7 | 57 / 103 / 148% | 70 / 123 / 175 |
| `wind_power` 10 | 68% +- 4% | 175.5 +- 19.4 | 57 / 103 / 148% | 70 / 123 / 176 |

- Wind lowers the success rate but not the fuel.
- The budgets in the proposal (100 / 180 / 260) are all looser than the targets.
- PPO trained with a 260 tank behaves differently: it burns almost the whole tank (about
  258, see the beta = 0.1 rows below). Fuel use depends on the tank as much as on the task.

## Fixed penalty sweep

SB3 PPO and DQN trained on the tank env (capacity 260, no wind) with reward
r - beta * fuel_cost. Evaluation is on the same env without the penalty, and the violation
rate is the share of episodes that burned more than d = 70. Only 2 seeds per setting so far,
so the table gives each seed (seed 0 / seed 1).

PPO, 2M steps, final model:

| beta | sampled success | sampled fuel | greedy success | greedy fuel | violation (sampled) | steps to 70% |
|---|---|---|---|---|---|---|
| 0.1 | 98 / 97% | 257 / 255 | 29 / 100% | 260 / 259 | 100 / 100% | 0.65M / 0.45M |
| 0.3 | 95 / 17% | 97 / 198 | 98 / 100% | 105 / 110 | 100 / 100% | 0.40M / 0.45M |
| 1.0 | 91 / 93% | 76 / 86 | 94 / 98% | 89 / 105 | 92 / 98% | 1.15M / 0.95M |

DQN, 1M steps, best checkpoint, greedy:

| beta | success | fuel | violation | dry crash | steps to 70% |
|---|---|---|---|---|---|
| 0.1 | 96 / 81% | 89 / 146 | 77 / 94% | 0 / 0% | 0.25M / 0.45M |
| 0.3 | 87 / 13% | 142 / 236 | 100 / 97% | 9 / 86% | 0.35M / never |
| 1.0 | 69 / 81% | 90 / 82 | 71 / 63% | 0 / 0% | 0.20M / 0.10M |

Steps to 70% use the sampled policy for PPO and the greedy one for DQN.

- beta = 0.1 is too weak: PPO still burns the whole tank. With greedy actions one seed runs
  dry and crashes in 71% of the episodes.
- beta = 0.3 to 1.0 brings PPO down to about 80-110 fuel with 91-100% success (except one
  beta = 0.3 seed whose sampled policy lands only 17% of the time, while its greedy policy lands
  every time). Higher beta costs learning speed: 70% success takes about 1M steps at beta = 1
  instead of 0.4-0.65M.
- No setting meets d = 70: even at beta = 1 PPO averages 76-86 fuel (sampled) and over 90% of
  episodes go over 70. Either d = 70 needs a larger beta, or it is too tight for this tank.
- Every DQN final model collapsed to 0% success, so the DQN numbers rely on the best
  checkpoint. DQN is also noisier across seeds than PPO, and one beta = 0.3 seed never
  learned to land within the tank.

## Open questions for the team

- Budgets: the 40 / 70 / 100% targets give about 70 / 125 / 175. With a 260 tank, PPO at
  beta >= 0.3 mostly ends up at 80-110 fuel, so d = 125 or 175 would hardly be a constraint
  for it. d = 70 is.
- Tank size: 260 is favored. With it, plain PPO uses the whole tank, so a constraint is needed
  for any budget below 260.
- More seeds: 2 seeds per beta is enough to see the trend, not for confidence intervals.
- Sampled or greedy as the main result: PPO-Lagrangian learns the constraint for the sampled
  policy. In the sweep greedy PPO burned 8-19 more fuel than sampled (except the beta = 0.3
  seed whose sampled policy fails). DQN's main result is greedy.

## Reproducing

```
# baselines (5 seeds each)
python -m scripts.sb3_ppo_reference --seed 0 --total-steps 1000000
python -m scripts.sb3_dqn_baseline --seed 0 --total-steps 500000

# calibration
python -m scripts.calibrate_budgets
python -m scripts.calibrate_budgets --wind-power 10

# sweep (seeds 0 and 1, beta in 0.1 0.3 1)
python -m scripts.train_sb3_penalty --algo ppo --beta 0.3 --seed 0
python -m scripts.train_sb3_penalty --algo dqn --beta 0.3 --seed 0

# tables
python -m scripts.summarize_runs "runs/sb3_dqn_seed*" --mode greedy --model best
python -m scripts.summarize_runs "runs/sb3_ppo_beta0.1_seed*" "runs/sb3_ppo_beta0.3_seed*" "runs/sb3_ppo_beta1_seed*" --cost-limit 70
python -m scripts.summarize_runs "runs/sb3_dqn_beta0.1_seed*" "runs/sb3_dqn_beta0.3_seed*" "runs/sb3_dqn_beta1_seed*" --cost-limit 70 --mode greedy --model best
```
