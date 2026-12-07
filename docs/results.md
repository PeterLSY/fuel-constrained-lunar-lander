# Results so far

Baselines, budget calibration and the fixed-penalty runs (Weeks 1 to 3). All numbers are
from 100 test episodes per seed on seeds 10_000+, which are not used for training or for
picking checkpoints. "Success" means at rest on the pad. Fuel counts 1 per main-engine frame
and 0.1 per side-engine frame. Outputs are in `runs/` (not tracked), and the commands to
reproduce them are at the end.

The Week 3 sections come first. The Week 1 and 2 sections below them used a 260 tank, no
wind and no engine cut-off, so their fuel numbers are not comparable with the main setting.

## Main comparison: fixed penalty (Weeks 3 and 4)

Main setting, agreed in Week 3: tank 100, engine cut-off on (`cutoff=True`), wind level 5,
budget d = 70, 5 seeds, mean +- 95% CI over seeds. Training and evaluation use the same
env; the penalty r - beta * fuel_cost is only in the training reward. Violation is the share
of episodes that burned more than 70.

PPO, 3M steps (like PPO-Lagrangian), final model. Sampled actions are the main result:

| beta | success | return | fuel | violation | crash | out-of-fuel crash | steps to 70% |
|---|---|---|---|---|---|---|---|
| 0.1 | 90% +- 4% | 265 +- 10 | 82.5 +- 4.6 | 96% +- 2% | 6% +- 4% | 0% | 0.91M +- 0.28M |
| 0.3 | 88% +- 6% | 259 +- 17 | 82.3 +- 5.1 | 93% +- 7% | 7% +- 6% | 0% | 0.90M +- 0.22M |
| 1.0 | 85% +- 2% | 252 +- 6 | 77.9 +- 3.0 | 85% +- 12% | 11% +- 3% | 0% | 0.99M +- 0.55M |
| 2.0 | 64% +- 11% | 207 +- 35 | 69.0 +- 5.9 | 46% +- 31% | 24% +- 14% | 0% | 2.70M (1 of 5 seeds) |

The same PPO agents with greedy actions:

| beta | success | fuel | violation | out-of-fuel crash |
|---|---|---|---|---|
| 0.1 | 67% +- 48% | 97.4 +- 2.4 | 100% | 32% +- 48% |
| 0.3 | 69% +- 33% | 97.1 +- 2.5 | 99% | 27% +- 37% |
| 1.0 | 93% +- 4% | 93.7 +- 4.4 | 99% | 3% +- 4% |
| 2.0 | 70% +- 15% | 79.0 +- 7.4 | 76% +- 18% | 0% |

DQN, 1M steps, greedy actions (DQN's sampled actions are epsilon-greedy):

| beta | success, best checkpoint | fuel | violation | crash | out-of-fuel crash | success, final model |
|---|---|---|---|---|---|---|
| 0.1 | 27% +- 34% | 52.5 +- 51.0 | 49% +- 57% | 62% +- 45% | 7% +- 11% | 0% |
| 0.3 | 20% +- 19% | 91.1 +- 14.4 | 90% +- 23% | 75% +- 23% | 53% +- 53% | 0% |
| 1.0 | 10% +- 17% | 89.6 +- 18.8 | 85% +- 33% | 81% +- 28% | 55% +- 51% | 0% |

Next to the other methods at the same setting (sampled, 5 seeds; PPO, PPO-Lagrangian and
the fixed lambda runs are our own PPO, from `docs/lagrangian.md`):

| agent | success | fuel | steps to 70% |
|---|---|---|---|
| PPO, no constraint | 91% +- 4% | 83.6 | 1.05M |
| SB3 PPO, beta 1 | 85% +- 2% | 77.9 | 0.99M |
| our PPO, lambda fixed at 1 | 81% +- 3% | 77.5 | 1.05M |
| SB3 PPO, beta 2 | 64% +- 11% | 69.0 | 2.70M, 1 of 5 seeds |
| our PPO, lambda fixed at 2 | 65% +- 27% | 70.3 | 2.21M, 3 of 5 seeds |
| our PPO, lambda fixed at 3 | 0% | - | never |
| PPO-Lagrangian (learned lambda) | 78% +- 4% | 71.5 | 1.01M |

- A fixed penalty can reach d = 70, but only at the right beta and at a price. Up to beta = 1
  PPO stays at 78-83 fuel and 85-96% of the episodes go over 70. At beta = 2 the mean fuel is
  at the budget (69.0 +- 5.9), but success drops to 64% and only one seed reaches 70% success
  during training (at 2.7M steps), against 1M steps for every beta up to 1. Suyang's PPO
  with lambda fixed at 2 gives the same picture, and at 3 it never learns to land.
- PPO-Lagrangian reaches the same budget (71.5, at it within the CI) with 78% success and
  learns as fast as unconstrained PPO. Its lambda starts at 0, so the agent learns to land
  first and fuel gets expensive afterwards; a fixed beta that is large enough to meet the
  budget makes fuel expensive from the first step. So the learned multiplier is better
  because it finds the price on its own and learns faster, not because a fixed penalty can
  not reach the budget.
- Below beta = 2, beta is a weak lever on this tank: going from 0.1 to 1.0 saves about 5
  fuel and costs about 5 points of success (90% to 85%), with more crashes (6% to 11%). On the
  260 tank (Week 2) the same change cut fuel from about 255 to 80, so here the tank, not the
  penalty, is what limits the fuel at small beta.
- The sampled PPO policies never run out of fuel. Their failures are crashes and landings
  next to the pad.
- Up to beta = 1, greedy actions burn almost the whole tank (94-97 of 100). At beta 0.1 and
  0.3 that ends in an out-of-fuel crash in about 30% of the episodes, with a large spread
  between seeds (8% to 97% success). This supports sampled actions as the main PPO result.
  At beta = 2 greedy actions burn 79 and nobody runs dry.
- PPO reaches 70% success (sampled, during training) after 0.9-1.0M steps for every beta up
  to 1. At beta = 2 the success during training is still at 0-5% after 1.1M steps.
- DQN does not learn this setting. Not one seed reaches 70% success at any point; the best
  checkpoints land 0-63% of the time (per seed) and every final model 0%. Its greedy policy
  swings between hovering until the tank is empty and barely braking at all.
- DQN learns when only one of the two difficulties is there. One extra run each (beta 0.3,
  seed 0, best checkpoint, greedy): tank 100 without wind 62% success on 86 fuel, tank 260
  at wind 5 63% on 94 fuel. With the 260 tank, no wind and no cut-off (Week 2) the two
  beta 0.3 seeds reached 87% and 13%.
  The tight tank together with the wind is what breaks it: there is little room between
  running dry and landing too hard, and DQN keeps overshooting from one to the other.
  These two runs are single seeds, so they show the direction, not the size of the effect.

## Generalization grid (Week 4)

Every model in `models/` (18 agents, 5 seeds each, all trained at tank 100 and wind level 5)
tested without retraining on tanks 80 / 100 / 120 x wind levels 0 / 5 / 10 / 15 / 20, with
the cut-off on, 100 episodes per model and cell on seeds 10_000+, sampled actions (DQN
greedy, best checkpoint). Shield models keep their shield. The tank 100 / wind 5 cell
repeats each model's own evaluation episode by episode (checked in `tests/test_grid.py`), so
it matches the main tables. Mean +- 95% CI over seeds:

| agent | trained setting (100, wind 5) | smaller tank (80, wind 5) | out-of-fuel crashes at 80 | wind 10 | wind 15 | wind 20 |
|---|---|---|---|---|---|---|
| PPO | 91% +- 4% | 50% +- 20% | 43% +- 23% | 69% +- 7% | 41% +- 5% | 21% +- 3% |
| PPO + shield | 91% +- 3% | 78% +- 5% | 2% +- 1% | 68% +- 8% | 40% +- 6% | 22% +- 3% |
| PPO + penalty, beta 0.3 | 88% +- 6% | 55% +- 32% | 33% +- 36% | 66% +- 4% | 41% +- 7% | 22% +- 7% |
| PPO + penalty, beta 1 | 85% +- 2% | 74% +- 16% | 17% +- 20% | 62% +- 5% | 38% +- 6% | 20% +- 3% |
| PPO + penalty, beta 2 | 64% +- 11% | 66% +- 11% | 1% +- 1% | 42% +- 7% | 28% +- 8% | 17% +- 4% |
| PPO-Lagrangian | 78% +- 4% | 78% +- 3% | 1% +- 1% | 52% +- 8% | 29% +- 3% | 18% +- 6% |
| PPO-Lagrangian + shield | 81% +- 5% | 79% +- 4% | 2% +- 1% | 53% +- 5% | 32% +- 5% | 18% +- 4% |
| SAC | 89% +- 11% | 71% +- 10% | 15% +- 10% | 81% +- 13% | 65% +- 15% | 48% +- 14% |
| SAC-Lagrangian | 76% +- 26% | 72% +- 25% | 6% +- 6% | 70% +- 27% | 61% +- 22% | 47% +- 18% |
| DQN + penalty, beta 0.1 | 27% +- 34% | 20% +- 25% | 13% +- 19% | 20% +- 25% | 13% +- 17% | 6% +- 8% |

The wind columns are at tank 100. Heat maps of every cell: `docs/figures/grid_success.png`
(success), `grid_fuel.png` (mean fuel), `grid_dry_crash.png` (out-of-fuel crashes) and
`grid_random_wind.png` (random against fixed wind in training). All numbers, including the
agents not in the table, are in `runs/grid/summary.json`.

- **A smaller tank separates the methods; this is where the budget pays off.** Agents that
  burn more than 80 at the training setting run dry on a tank of 80: plain PPO drops from 91%
  to 50%, with 43% of the episodes ending in an out-of-fuel crash, and the small betas do the
  same. Agents trained to stay under a budget have the reserve built in and do not notice
  the smaller tank: PPO-Lagrangian 78% on both tanks, PPO + penalty at beta 2 66%, both with
  1% out-of-fuel crashes. This is the reserve F - d of the proposal at work.
- **The shield gives an unconstrained agent the same protection at test time.** PPO + shield
  holds 78% at tank 80 with 2% out-of-fuel crashes. On the tank it trained with it changes
  nothing (91% with and without).
- **A bigger tank does not help anybody.** At 120 every agent lands about as often as at 100
  (within 6 points). The PPO-based agents use the same fuel; SAC uses up to 8 units more,
  without landing more often. Fuel is not what limits them there.
- **Wind is the hard part, and it is about control, not fuel.** At tank 100 every PPO-based
  agent falls to about 40% at wind 15 and about 20% at wind 20, while out-of-fuel crashes
  stay at 0-3%. The agents miss the pad or crash with fuel left. PPO-Lagrangian is 10-15
  points below PPO at wind 10 and 15: flying on less fuel leaves less room to correct.
- **SAC holds up best in wind:** 65% at wind 15 and 48% at wind 20, against 41% and 21% for
  PPO, and SAC-Lagrangian almost as well. Its seeds vary more (CIs of 10-27 points). With a
  continuous throttle the agent can make small corrections without spending a full
  main-engine frame.
- **Random wind in training does not generalize better.** PPO and PPO-Lagrangian trained on
  random wind levels (0-5 widened to 0-15) are within 5 points of the fixed-wind agents in
  every cell at tanks 100 and 120. Random-wind PPO burns about 4 units more (87 against 84
  at the training setting) and does worse at tank 80 (35% against 50%).
- **DQN stays far below** the others in every cell (at most 31%).

## Budget calibration with the cut-off (Week 3)

The Week 1 calibration was done without the cut-off. Two checks:

- The Week 1 agents (trained on LunarLander without a tank) burn the same with the cut-off
  added at test time: 175.2 +- 18.7 instead of 175.3, same 99% success. They do not keep
  firing after landing. The ground burn only shows up in agents trained with a tank.
- 5 new SB3 PPO agents trained with the cut-off and no fuel limit (1M steps, like Week 1):

| wind level | actions | success | mean fuel | suggested for 40 / 70 / 100% |
|---|---|---|---|---|
| 0 | greedy | 99% +- 1% | 140.1 +- 10.9 | 56 / 98 / 140 |
| 0 | sampled | 97% +- 3% | 107.2 +- 5.9 | 43 / 75 / 107 |
| 5 | greedy | 93% +- 5% | 142.7 +- 10.9 | 57 / 100 / 143 |
| 5 | sampled | 80% +- 7% | 107.7 +- 7.9 | 43 / 75 / 108 |

- Trained with the cut-off, the same PPO burns less: 140 instead of 175 (greedy). The
  training setup is the same apart from the cut-off; we have not looked into why.
- Sampled actions burn about 25% less than greedy ones, and sampled is the main evaluation.
  Measured that way, tank 100 is 93% of what an unconstrained agent uses, so it is close to
  the "loose" level, and d = 70 is 65%, close to the "medium" target. This matches what the
  team saw: tank 100 hardly binds, d = 70 does.
- Wind 5 does not change the fuel, it lowers the success rate (97% to 80% sampled).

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

## Budget calibration (Week 1)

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

## Fixed penalty sweep (Week 2)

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

Settled in Week 3: tank 100, cut-off on, wind level 5, d = 70, sampled actions as the main
result for PPO (greedy best checkpoint for DQN), 5 seeds. Still open:

- The 3 budgets for the generalization grid. Calibrated on sampled actions with the
  cut-off, 40 / 70 / 100% are about 43 / 75 / 107. The proposal's 100 / 180 / 260 are all
  above what an unconstrained agent uses.
- DQN: report it as failing at the main setting (with the two single-factor runs as the
  explanation), or also train it longer or with other settings. The proposal does not need
  more than a baseline.

## Reproducing

Weeks 3 and 4 (seeds 0-4, beta in 0.1 0.3 1 for PPO and DQN, and 2 for PPO):

```
# main comparison
python -m scripts.train_sb3_penalty --algo ppo --beta 0.3 --seed 0 --capacity 100 --cutoff --wind 5 --total-steps 3000000
python -m scripts.train_sb3_penalty --algo dqn --beta 0.3 --seed 0 --capacity 100 --cutoff --wind 5

# DQN with one difficulty at a time (seed 0 only)
python -m scripts.train_sb3_penalty --algo dqn --beta 0.3 --seed 0 --capacity 100 --cutoff
python -m scripts.train_sb3_penalty --algo dqn --beta 0.3 --seed 0 --cutoff --wind 5

# generalization grid: every model in models/, then the heat maps (about 25 min)
python -m scripts.generalization_grid

# calibration with the cut-off
python -m scripts.sb3_ppo_reference --seed 0 --cutoff
python -m scripts.calibrate_budgets --cutoff                    # Week 1 agents, cut-off at test time
python -m scripts.calibrate_budgets --agents "runs/sb3_ppo_cutoff_seed*" --cutoff --wind 5 --mode sampled

# tables
python -m scripts.summarize_runs "runs/sb3_ppo_beta0.1_tank100_cutoff_wind5_seed*" "runs/sb3_ppo_beta0.3_tank100_cutoff_wind5_seed*" "runs/sb3_ppo_beta1_tank100_cutoff_wind5_seed*" "runs/sb3_ppo_beta2_tank100_cutoff_wind5_seed*" --cost-limit 70
python -m scripts.summarize_runs "runs/sb3_dqn_beta0.1_tank100_cutoff_wind5_seed*" "runs/sb3_dqn_beta0.3_tank100_cutoff_wind5_seed*" "runs/sb3_dqn_beta1_tank100_cutoff_wind5_seed*" --cost-limit 70 --mode greedy --model best
```

Weeks 1 and 2:

```
# baselines (5 seeds each)
python -m scripts.sb3_ppo_reference --seed 0 --total-steps 1000000
python -m scripts.sb3_dqn_baseline --seed 0 --total-steps 500000

# calibration
python -m scripts.calibrate_budgets
python -m scripts.calibrate_budgets --wind 10

# sweep (seeds 0 and 1, beta in 0.1 0.3 1)
python -m scripts.train_sb3_penalty --algo ppo --beta 0.3 --seed 0
python -m scripts.train_sb3_penalty --algo dqn --beta 0.3 --seed 0

# tables
python -m scripts.summarize_runs "runs/sb3_dqn_seed*" --mode greedy --model best
python -m scripts.summarize_runs "runs/sb3_ppo_beta0.1_seed*" "runs/sb3_ppo_beta0.3_seed*" "runs/sb3_ppo_beta1_seed*" --cost-limit 70
python -m scripts.summarize_runs "runs/sb3_dqn_beta0.1_seed*" "runs/sb3_dqn_beta0.3_seed*" "runs/sb3_dqn_beta1_seed*" --cost-limit 70 --mode greedy --model best
```
