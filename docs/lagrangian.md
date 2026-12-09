# PPO-Lagrangian results (Week 3)

From-scratch PPO and PPO-Lagrangian in the setting of the main comparison: tank 100, engine
cut-off on, wind level 5, budget d = 70 for the expected fuel per episode. The same four
agents were also trained on a tank of 80, PPO-Lagrangian with lambda fixed instead of
learned, and PPO and PPO-Lagrangian without the fuel in the observation. All runs are 3M
steps with 16 envs. Results are
from 100 test episodes per seed on seeds 10000+, with sampled actions unless it says greedy,
given as mean +- 95% CI over seeds. "Success" means at rest on the pad. The environment
settings themselves are explained in `docs/environment.md`.

## Main comparison, tank 100 (5 seeds)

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
  and out-of-fuel crashes are 1 in 500 episodes for both agents. The agent brakes later and
  harder to save fuel.
- The shield makes no difference here. The agents hardly ever run dry on the tank they
  trained with, so the shield has nothing to protect (same as in `docs/environment.md`).
- The constraint is on the mean, so about 60% of the PPO-Lagrangian episodes are still over
  70. The violation rate has to be read together with the mean fuel.
- Learning speed is about the same for all four, 0.8M to 1.05M steps to 70% success.

![Success rate and fuel during training](figures/main_comparison.png)

Success rate and fuel of the test episodes during training: 20 sampled episodes per
evaluation, mean over the 5 seeds, the band is the 95% CI. These are other episodes than
the 100 of the table, so the last points are not the numbers of the table.

The curves are lower than the table. Every evaluation flies the same 20 episodes (seeds
20000 to 20019), and these 20 are harder than most: the final agents land 84% (PPO) and 64%
(PPO-Lagrangian) of them, against 92% and 79% on 1000 other episodes (see "Fuel not in the
observation" below). All agents fly the same 20, so the curves can be compared with each
other, but "steps to 70%" means 70% on these 20 episodes.

![Fuel of the training episodes and lambda](figures/lambda.png)

Fuel of the training episodes and lambda for every seed. Lambda stays at 0 as long as the
agents burn less than 70 (the first 0.2M steps), and it is still rising slowly at 3M steps.
The lower row is SAC-Lagrangian on the continuous lander (stretch goal, see the README).
The figures are drawn by `python -m scripts.make_figures`.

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

## Tank 80 (5 seeds)

The same four agents, trained and tested on a tank of 80. Everything else is as above.

| agent | success | return | fuel | episodes over d | crash | out-of-fuel crash | steps to 70% |
|---|---|---|---|---|---|---|---|
| PPO | 77% +- 8% | 243 +- 19 | 74.8 +- 1.6 | 84% | 11% | 2% | 1.91M +- 0.77M |
| PPO + shield | 77% +- 2% | 226 +- 18 | 77.8 +- 0.7 | 93% | 14% | 4% | 1.74M +- 0.33M |
| PPO-Lagrangian | 78% +- 5% | 239 +- 7 | 72.7 +- 3.0 | 70% | 13% | 1% | 1.73M +- 0.71M |
| PPO-Lagrangian + shield | 74% +- 8% | 223 +- 23 | 76.6 +- 2.4 | 88% | 15% | 3% | 1.37M +- 0.22M |

- On this tank the four agents can not be told apart (74-78% success). The tank does the
  work of the constraint: PPO alone is already down to 74.8 fuel, and d = 70 takes off
  another 2 units, which is inside the CI.
- Going from tank 100 to 80 costs PPO 14 points of success (91% to 77%) and PPO-Lagrangian
  nothing (78% on both). PPO-Lagrangian already flew on about 72 units.
- Lambda only gets to 0.7-1.0 here (1.7-2.5 on tank 100) and is still rising after 3M steps.
  The fuel starts a few units over the budget, so the steps of the dual ascent are small.
  The budget is not reached: 72.7 in the test, 72.8 in training.
- Out-of-fuel crashes stay at 1-4%. As on tank 100, an agent does not run dry on the tank it
  trained with.
- Agents trained with the shield use 3-4 units more fuel (77.8 instead of 74.8, 76.6 instead
  of 72.7), and they still do when the shield is taken away in the test (78.1 and 76.2). For
  PPO-Lagrangian that is further over the budget, with a higher lambda (1.1-1.3). On tank 100
  there is no clear difference (84.9 and 83.6, 72.1 and 71.5). There the shield is active in
  under 1% of the steps, on tank 80 in 7%.
- All agents need 1.5 to 2 times as many steps to get to 70% success as on tank 100.

Greedy actions:

| agent | success | fuel | out-of-fuel crash |
|---|---|---|---|
| PPO | 27% +- 23% | 79.5 | 69% |
| PPO + shield | 75% +- 3% | 78.6 | 11% |
| PPO-Lagrangian | 55% +- 25% | 79.2 | 38% |
| PPO-Lagrangian + shield | 76% +- 2% | 79.1 | 10% |

With greedy actions every agent uses the whole tank. Without a shield 69% of the PPO
episodes and 38% of the PPO-Lagrangian episodes end in a crash after an empty tank. Here the
shield decides the result: 27% to 75% for PPO and 55% to 76% for PPO-Lagrangian, and the
seeds agree much better (CI of 2-3 points instead of 23-25).

So the two tanks show different things. On tank 100 the agents differ in fuel and success
with sampled actions, which is the trade-off of the constraint. On tank 80 they only differ
with greedy actions, by having a shield or not.

## Shield margin (5 agents per column)

The shield becomes active when the fuel left is at most (1 + margin) times the fuel of its
braking plan. `docs/environment.md` has the tuning on PPO agents with sampled actions. This
is the same check for PPO-Lagrangian and for greedy actions, on the agents of the two
comparisons above that were trained without a shield. The shield is only added in the test
(`scripts/evaluate_shield.py`), brake duty 0.95, wind level 5, cut-off on.

These tables use test seeds 20000+, another set of episodes than the tables above. This set
is harder: the tank-100 agents get 86% and 73% here without a shield, and 91% and 77% with
the same script on seeds 10000+. Cells are success rate (out-of-fuel crash). The CI over the
5 agents is under 10 points in most cells and up to 35 where the agents run dry.

Agents trained on tank 100, sampled actions:

| margin | PPO, tank 100 | PPO, tank 90 | PPO, tank 80 | PPO-Lag, tank 100 | PPO-Lag, tank 90 | PPO-Lag, tank 80 |
|---|---|---|---|---|---|---|
| no shield | 86% (0%) | 88% (0%) | 46% (44%) | 73% (1%) | 74% (1%) | 77% (2%) |
| 0 | 87% (0%) | 86% (1%) | 75% (10%) | 72% (0%) | 75% (1%) | 75% (3%) |
| 0.05 | 87% (0%) | 85% (1%) | 77% (6%) | 75% (0%) | 74% (1%) | 72% (3%) |
| 0.1 (default) | 88% (0%) | 84% (1%) | 75% (3%) | 71% (0%) | 71% (1%) | 73% (2%) |
| 0.2 | 85% (0%) | 81% (1%) | 62% (2%) | 73% (1%) | 72% (1%) | 67% (2%) |
| 0.3 | 83% (0%) | 76% (0%) | 45% (1%) | 72% (0%) | 71% (1%) | 52% (0%) |

Agents trained on tank 100, greedy actions:

| margin | PPO, tank 100 | PPO, tank 90 | PPO, tank 80 | PPO-Lag, tank 100 | PPO-Lag, tank 90 | PPO-Lag, tank 80 |
|---|---|---|---|---|---|---|
| no shield | 87% (9%) | 6% (92%) | 0% (99%) | 88% (0%) | 78% (13%) | 22% (74%) |
| 0 | 92% (3%) | 74% (20%) | 71% (16%) | 88% (0%) | 85% (6%) | 74% (16%) |
| 0.05 | 92% (3%) | 81% (12%) | 76% (8%) | 88% (0%) | 85% (5%) | 75% (11%) |
| 0.1 (default) | 92% (2%) | 83% (7%) | 76% (5%) | 88% (0%) | 84% (4%) | 75% (8%) |
| 0.2 | 91% (2%) | 83% (3%) | 64% (1%) | 87% (0%) | 81% (3%) | 71% (3%) |
| 0.3 | 89% (1%) | 78% (2%) | 45% (2%) | 86% (0%) | 78% (2%) | 57% (1%) |

Agents trained on tank 80:

| margin | PPO sampled, tank 80 | PPO sampled, tank 70 | PPO-Lag sampled, tank 80 | PPO-Lag sampled, tank 70 | PPO greedy, tank 80 | PPO greedy, tank 70 | PPO-Lag greedy, tank 80 | PPO-Lag greedy, tank 70 |
|---|---|---|---|---|---|---|---|---|
| no shield | 73% (2%) | 48% (36%) | 75% (2%) | 62% (20%) | 29% (65%) | 4% (94%) | 56% (36%) | 8% (88%) |
| 0 | 73% (3%) | 59% (17%) | 73% (3%) | 63% (16%) | 69% (20%) | 58% (21%) | 72% (17%) | 59% (23%) |
| 0.05 | 73% (4%) | 61% (10%) | 73% (3%) | 61% (11%) | 72% (16%) | 58% (13%) | 75% (13%) | 61% (16%) |
| 0.1 (default) | 71% (3%) | 55% (7%) | 75% (1%) | 57% (8%) | 75% (11%) | 56% (7%) | 75% (10%) | 56% (9%) |
| 0.2 | 69% (2%) | 45% (4%) | 68% (2%) | 45% (7%) | 73% (5%) | 50% (7%) | 72% (5%) | 50% (6%) |
| 0.3 | 57% (2%) | 40% (6%) | 58% (2%) | 42% (6%) | 59% (1%) | 46% (6%) | 63% (2%) | 47% (6%) |

- On the tank an agent trained with, sampled actions, the margin does not matter up to 0.1.
  The shield is active in 1-6% of the steps and success stays within noise.
- Margins of 0.05 and 0.1 are within a few points of each other everywhere. On tank 70 the
  smaller one is 2-6 points ahead in all four columns, with more out-of-fuel crashes. A
  margin of 0 leaves more out-of-fuel crashes where the shield has work to do (greedy PPO on
  tank 90: 20% instead of 7%). 0.2 costs success on the tight tanks and 0.3 costs a lot (PPO
  on tank 80: 75% with 0.1, 62% with 0.2, 45% with 0.3). The default of 0.1 stays, for
  PPO-Lagrangian and for greedy actions as well.
- On a tank smaller than in training PPO needs the shield and PPO-Lagrangian does not, with
  sampled actions. The tank-100 PPO agents drop to 46% on tank 80 and the shield brings them
  back to 75%. The PPO-Lagrangian agents land 77% of the time there without a shield, the
  same as PPO with one. The fuel they learned to save works as the reserve.
- With greedy actions both need the shield on a smaller tank. Without it they are at 0-22%
  on tank 80, with it at 75-76%.
- On tank 70 nothing gets above about 60%. A landing needs 68-70 units (see the budget table
  below), so there is no reserve left to protect.

Margin of the shield during training (PPO-Lagrangian, tank 80, shield in training and test,
seeds 0-2, test seeds 10000+):

| margin | success | fuel | out-of-fuel crash | final lambda | greedy success |
|---|---|---|---|---|---|
| no shield | 77% +- 11% | 72.1 | 0% | 0.7 - 0.8 | 60% +- 34% |
| 0.05 | 80% +- 5% | 77.4 | 3% | 1.1 - 1.2 | 77% +- 3% |
| 0.1 (default) | 71% +- 15% | 75.7 | 2% | 1.1 - 1.3 | 76% +- 4% |
| 0.2 | 58% +- 10% | 71.6 | 3% | 0.8 - 0.9 | 60% +- 4% |

Training gives the same answer as the test-time check: 0.05 and 0.1 can not be told apart
with 3 seeds, 0.2 is worse (58% against 71-80%).

## Learned lambda against a fixed one (5 seeds)

The same agent with lambda held at a fixed value (`--lambda-lr 0 --lambda-init <value>`),
which is PPO with a fixed penalty of lambda per unit of fuel. Main setting, tank 100.

| lambda | success | return | fuel | episodes over d | crash | steps to 70% | greedy success |
|---|---|---|---|---|---|---|---|
| 0 (PPO) | 91% +- 4% | 268 +- 3 | 83.6 +- 1.6 | 97% | 4% | 1.05M +- 0.24M | 81% +- 8% |
| fixed at 1 | 81% +- 3% | 240 +- 11 | 77.5 +- 4.8 | 85% | 14% | 1.05M +- 0.26M | 85% +- 12% |
| fixed at 2 | 65% +- 27% | 217 +- 52 | 70.3 +- 4.6 | 47% | 19% | 2.21M +- 1.14M (3 of 5 seeds) | 69% +- 32% |
| fixed at 3 | 0% | -58 +- 6 | 14.8 +- 1.8 | 0% | 100% | never | 0% |
| learned, ends at 1.7 - 2.5 | 78% +- 4% | 234 +- 10 | 71.5 +- 2.1 | 61% | 17% | 1.01M +- 0.21M | 90% +- 5% |

![Fixed and learned lambda during training](figures/fixed_lambda.png)

- A fixed penalty can reach the budget: with lambda = 2 the fuel ends at 70.3. But the value
  has to be found by a sweep and the range that works is narrow. 1 is too small (77.5 fuel).
  3 is too big, the agent never learns to land: it hardly fires (15 fuel) and every episode
  is a crash.
- At 2 the agent learns to land, but slowly. In the first 0.5M steps no seed lands at all,
  only 3 of the 5 seeds get to 70% success during training, after 2.2M steps on average, and
  one seed is still at 26% after 3M. The other four end at 72-79%, like the learned lambda
  (73-81%). The slow seeds are still improving at 3M steps, so this is a difference in
  learning speed, we do not know if it stays with more steps.
- The learned lambda starts at 0. The agent first learns to land as fast as PPO (1.0M steps
  to 70%) and the price of fuel goes up after that. It ends at about the same fuel as the
  fixed 2, without a sweep and with all 5 seeds at 73-81% success.
- The order matters more than the value. With step size 0.003 the learned lambda goes up to
  3.1-3.9 (next table) and those agents still land 66% of the time. A lambda of 3 from the
  first step gives 0%.
- Cross-check with the SB3 penalty runs in `docs/results.md`: lambda fixed at 1 with our PPO
  gives 81% success, 77.5 fuel, 85% of the episodes over d and 1.05M steps to 70%. SB3 PPO
  with beta = 1.0 gives 85%, 77.9, 85% and 0.99M. Fuel, violations and learning speed
  agree, our success rate is 4 points lower.

## Fixed penalty with the shield (5 seeds)

The proposal has every PPO variant with and without the shield. For the fixed penalty we
did not train with the shield, so this is a test-time check: the agents with lambda fixed
at 0, 1 and 2 from the table above fly with `scripts/evaluate_shield.py` on the tank they
trained with and on a tank of 80, once without and once with the shield (margin 0.1). Wind
level 5, cut-off on, sampled actions, test seeds 10000+. Lambda 3 is left out because it
never lands. Cells are success rate (out-of-fuel crash), mean +- 95% CI over the 5 agents.

| lambda | tank 100, no shield | tank 100, shield | tank 80, no shield | tank 80, shield |
|---|---|---|---|---|
| 0 (PPO) | 91% +- 4% (0%) | 91% +- 4% (0%) | 47% +- 24% (47%) | 76% +- 3% (4%) |
| fixed at 1 | 83% +- 7% (0%) | 83% +- 6% (0%) | 69% +- 23% (16%) | 71% +- 6% (3%) |
| fixed at 2 | 66% +- 24% (0%) | 67% +- 24% (1%) | 64% +- 27% (1%) | 63% +- 26% (3%) |

- The more fuel an agent saves by itself, the less the shield has to do. On tank 80 the PPO
  agents burn 79 of the 80 units and run dry in 47% of the episodes, and the shield brings
  them from 47% to 76%. With lambda fixed at 2 the agents use 69 units and hardly ever run
  dry, and the shield changes nothing (64% and 63%). It changes the action in 10% of the
  steps for PPO, in 7% for lambda 1 and in 2% for lambda 2.
- With lambda fixed at 1 the mean hardly moves (69% to 71%), but the seeds agree much better
  (CI of 6 points instead of 23). One seed runs dry without the shield and goes from 37% to
  73%. Two seeds that did not need the shield lose 14 and 8 points (82% to 68%, 81% to 73%).
- On the tank the agents trained with the shield makes no difference for any lambda, as in
  the main comparison.
- The columns without a shield are not exactly the table above (83% and 81% for lambda 1).
  The episodes are the same, the random numbers of the sampled actions are not.
- This only tests the shield at test time. A fixed penalty trained with the shield was not
  run.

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

## Fuel not in the observation (5 seeds)

The ablation of the proposal. The same two agents trained with `--no-fuel-obs`: they get
the 8 numbers of the original lander and not the fuel left in the tank. Everything else is
the main setting. The tank still runs empty and PPO-Lagrangian still gets the fuel cost of
every step, only the reading is gone.

| agent | success | return | fuel | episodes over d | crash | steps to 70% | greedy success | greedy out-of-fuel crash |
|---|---|---|---|---|---|---|---|---|
| PPO | 91% +- 4% | 268 +- 3 | 83.6 +- 1.6 | 97% | 4% | 1.05M +- 0.24M | 81% +- 8% | 16% |
| PPO, fuel not observed | 93% +- 3% | 271 +- 6 | 88.3 +- 5.6 | 97% | 3% | 1.05M +- 0.21M | 60% +- 41% | 38% |
| PPO-Lagrangian | 78% +- 4% | 234 +- 10 | 71.5 +- 2.1 | 61% | 17% | 1.01M +- 0.21M | 90% +- 5% | 0% |
| PPO-Lagrangian, fuel not observed | 85% +- 2% | 251 +- 5 | 74.0 +- 2.0 | 77% | 11% | 0.95M +- 0.12M | 94% +- 3% | 0% |

In this table PPO-Lagrangian lands 7 points more often without the reading than with it.
We did not expect that, so all 20 agents were tested again on 1000 new episodes each (seeds
30000+, `scripts.evaluate_models`):

| agent, 1000 episodes each | success | fuel | episodes over d | greedy success | greedy out-of-fuel crash |
|---|---|---|---|---|---|
| PPO | 92% +- 3% | 84.1 +- 1.9 | 97% | 84% +- 7% | 13% |
| PPO, fuel not observed | 94% +- 2% | 88.3 +- 5.2 | 98% | 61% +- 41% | 37% |
| PPO-Lagrangian | 79% +- 6% | 72.7 +- 1.6 | 64% | 91% +- 5% | 0% |
| PPO-Lagrangian, fuel not observed | 83% +- 4% | 74.4 +- 2.8 | 77% | 95% +- 2% | 0% |

![With and without the fuel in the observation](figures/no_fuel_obs.png)

- With sampled actions the reading makes no clear difference. Both agents learn to land
  without it, as fast as with it (about 1.0M steps to 70%), and PPO-Lagrangian still brings
  the fuel down to a little over the budget (74.4, with the reading 72.7). The fuel is held
  down by the price lambda puts on every unit of it, the agent does not have to see the
  tank for that.
- The 7 points do not hold up. On 1000 episodes the gap is 3 points (83% against 79%) and
  the CIs overlap. The agents without the reading also burn a little more, and in all our
  tables more fuel goes with more landings. In the evaluations during training the two are
  about the same: over the second half of training 70% success on 73.1 fuel without the
  reading, 68% on 72.9 with it.
- PPO without the reading burns more, 88 instead of 84, and the seeds differ more (84 to 95
  instead of 83 to 86). The CIs overlap here too.
- The reading matters when the tank really runs out, and in this setting that only happens
  with greedy actions. Greedy PPO with the reading empties the tank in the air in 6% to 17%
  of the 1000 episodes, depending on the seed. Without it the five seeds give 3%, 17%, 30%,
  44% and 92%, and the last one lands 7% of the time. With 5 seeds the CI of the mean is too
  wide to say how much worse it is on average, but the agents are far less alike.
  PPO-Lagrangian has learned to save fuel and runs dry in under 1% of the episodes, with or
  without the reading.
- All of this is on the tank the agents trained with. Whether the reading helps on a smaller
  tank at test time was not tested.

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

# fixed lambda (seeds 0-4, values 1 2 3), goes to runs/ppo_lag_tank100_d70_fixed2_cutoff_wind5_seed0
python -m scripts.train_ppo_lagrangian --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000 --lambda-lr 0 --lambda-init 2

# without the fuel in the observation (seeds 0-4)
python -m scripts.train_ppo --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000 --no-fuel-obs
python -m scripts.train_ppo_lagrangian --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000 --no-fuel-obs

# saved models on 1000 new episodes
python -m scripts.evaluate_models "models/ppo_lag_tank100_d70_cutoff_wind5_seed*" "models/ppo_lag_tank100_d70_nofuelobs_cutoff_wind5_seed*"

# tables
python -m scripts.summarize_runs "runs/ppo_tank100_cutoff_wind5_seed*" "runs/ppo_tank100_shield_cutoff_wind5_seed*" "runs/ppo_lag_tank100_d70_cutoff_wind5_seed*" "runs/ppo_lag_tank100_d70_shield_cutoff_wind5_seed*" --cost-limit 70
python -m scripts.summarize_runs "runs/ppo_lag_tank100_d70_fixed1_cutoff_wind5_seed*" "runs/ppo_lag_tank100_d70_fixed2_cutoff_wind5_seed*" "runs/ppo_lag_tank100_d70_fixed3_cutoff_wind5_seed*" --cost-limit 70

# shield margin at test time, one call per margin (add --greedy for the greedy tables)
python -m scripts.evaluate_shield "runs/ppo_lag_tank100_d70_cutoff_wind5_seed*" --capacities 100 90 80 --cutoff --wind 5 --seed 20000 --margin 0.2
python -m scripts.evaluate_shield "runs/ppo_lag_tank80_d70_cutoff_wind5_seed*" --capacities 80 70 --cutoff --wind 5 --seed 20000 --margin 0.2

# fixed penalty with the shield at test time, also for ppo_tank100 and fixed2
python -m scripts.evaluate_shield "models/ppo_lag_tank100_d70_fixed1_cutoff_wind5_seed*" --capacities 80 100 --cutoff --wind 5

# shield margin in training (the run directory has no margin in its name, so give one)
python -m scripts.train_ppo_lagrangian --seed 0 --capacity 80 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000 --shield --shield-margin 0.2 --out-dir runs/ppo_lag_tank80_d70_shield_m0.2_cutoff_wind5_seed0
```

For tank 80 use `--capacity 80` in the training commands. Add `--mode greedy` to
`summarize_runs` for the greedy tables. A 3M run takes about 10 minutes on a laptop.

A run with the same seed gives the same numbers again on the same machine. PPO seed 0 and
PPO-Lagrangian seeds 0 and 3 of the main comparison were trained a second time six days
later, and every test episode and every row of `evaluations.csv` came out the same.
