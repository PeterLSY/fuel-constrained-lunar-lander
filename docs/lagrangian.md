# PPO-Lagrangian results (Week 3)

From-scratch PPO and PPO-Lagrangian in the setting of the main comparison: tank 100, engine
cut-off on, wind level 5, budget d = 70 for the expected fuel per episode. All runs are 3M
steps with 16 envs. Results are from 100 test episodes per seed on seeds 10000+, with
sampled actions unless it says greedy, given as mean +- 95% CI over seeds. "Success" means
at rest on the pad. The environment settings themselves are explained in
`docs/environment.md`.

## Main comparison (5 seeds)

| agent | success | return | fuel | episodes over d | crash | out-of-fuel crash | steps to 70% |
|---|---|---|---|---|---|---|---|
| PPO | 91% +- 4% | 268 +- 3 | 83.6 +- 1.6 | 97% | 4% | 0% | 1.05M +- 0.24M |
| PPO + shield | 91% +- 3% | 269 +- 9 | 84.9 +- 3.2 | 98% | 4% | 0% | 0.83M +- 0.13M |
| PPO-Lagrangian | 78% +- 4% | 234 +- 10 | 71.5 +- 2.1 | 61% | 17% | 0% | 1.01M +- 0.21M |
| PPO-Lagrangian + shield | 81% +- 5% | 237 +- 12 | 72.1 +- 2.1 | 63% | 16% | 0% | 0.90M +- 0.18M |

PPO-Lagrangian uses dual ascent with step size 0.001. The shield (default settings) is on
during training and in the evaluation.

- The constraint works and it has a price. PPO-Lagrangian uses 12 fuel units less than PPO
  (71.5 instead of 83.6) and lands 13 points less often. Its mean fuel is at the budget
  within the CI, a little above 70.
- The lost landings are crashes, not empty tanks: 17% of the episodes crash instead of 4%,
  and no agent runs out of fuel. The agent brakes later and harder to save fuel.
- The shield makes no difference here. No agent runs dry on the tank it trained with, so
  the shield has nothing to protect (same as in `docs/environment.md`).
- The constraint is on the mean, so about 60% of the PPO-Lagrangian episodes are still over
  70. The violation rate has to be read together with the mean fuel.
- Learning speed is about the same for all four, 0.8M to 1.05M steps to 70% success.

### Greedy actions

| agent | success | fuel | out-of-fuel crash |
|---|---|---|---|
| PPO | 81% +- 8% | 97.7 | 16% |
| PPO + shield | 94% +- 2% | 98.3 | 3% |
| PPO-Lagrangian | 90% +- 5% | 85.6 | 0% |
| PPO-Lagrangian + shield | 93% +- 2% | 89.4 | 0% |

Always taking the most likely action fires the engines more often, so every agent burns
far more fuel than with sampled actions and PPO-Lagrangian is well over its budget. The
budget only holds for the policy that was trained, the sampled one. Greedy PPO empties the
tank in the air in 16% of the episodes, and this is the one place where the shield helps
(81% to 94%). Sampled actions should be the main result.

## Step size and PID update of lambda (3 seeds)

| update of lambda | success | fuel | fuel in training, last 0.5M steps | final lambda |
|---|---|---|---|---|
| dual ascent, step 0.001 | 79% +- 8% | 72.3 | 76.1 | 2.0 - 2.5 |
| dual ascent, step 0.003 | 66% +- 18% | 65.7 | 69.1 | 3.1 - 3.9 |
| PI, step 0.001, kp 0.02 | 83% +- 17% | 73.9 | 76.1 | 2.1 - 2.3 |
| PI, step 0.001, kp 0.05 | 79% +- 18% | 73.9 | 76.0 | 1.9 - 2.0 |
| PI, step 0.003, kp 0.05 | 71% +- 19% | 69.4 | 70.3 | 3.0 - 3.7 |
| PPO, no constraint | 90% +- 9% | 83.9 | 84.4 | - |

- The step size decides where the agent ends up after 3M steps. With 0.001 the fuel is
  still a little over the budget and about 80% of the landings succeed. With 0.003 the fuel
  goes below the budget and success drops to 66-71%.
- The proportional term changes little in this setting. On a 100 tank the fuel is never more
  than 30 units from the budget, so kp times that is small next to lambda itself.
- It mattered more in the Week 2 setting (tank 260, d = 70, no cut-off), where the fuel
  starts far above the budget: kp = 0.02 lowered the mean fuel over the budget during
  training from 13.6 to 8.7 units, with the same final result. The derivative term made
  lambda jump and gave no clear gain, with or without smoothing the cost.
- The main comparison uses plain dual ascent with step 0.001, the simplest setting that is
  not worse than the others.

## Budget d (3 seeds)

Success and mean fuel, PPO-Lagrangian with dual ascent, step 0.001:

| agent | no wind | wind level 5 |
|---|---|---|
| PPO, no constraint | 93%, 78.9 | 90%, 83.9 |
| d = 80 | 92%, 77.1 | 89%, 81.7 |
| d = 70 | 90%, 72.5 | 79%, 72.3 |
| d = 60 | 83%, 69.3 | not run |

- d = 80 hardly binds, PPO alone is already at 79-84.
- d = 70 binds and is almost reached.
- d = 60 is out of reach. The fuel stops near 69 while lambda keeps rising above 3, so
  about 68-70 units is what a landing needs on this task.

## Reproducing

```
# main comparison, seeds 0-4
python -m scripts.train_ppo --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000
python -m scripts.train_ppo --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000 --shield
python -m scripts.train_ppo_lagrangian --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000
python -m scripts.train_ppo_lagrangian --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000 --shield

# other step sizes and the PI update (seeds 0-2), other budgets with --cost-limit
python -m scripts.train_ppo_lagrangian --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000 --lambda-lr 0.003
python -m scripts.train_ppo_lagrangian --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000 --lambda-kp 0.02

# tables
python -m scripts.summarize_runs "runs/ppo_tank100_cutoff_wind5_seed*" "runs/ppo_tank100_shield_cutoff_wind5_seed*" "runs/ppo_lag_tank100_d70_cutoff_wind5_seed*" "runs/ppo_lag_tank100_d70_shield_cutoff_wind5_seed*" --cost-limit 70
```

Add `--mode greedy` to `summarize_runs` for the greedy table. A 3M run takes about 10 minutes
on a laptop.
