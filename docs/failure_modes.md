# Failure modes and flight paths (Week 5)

The tables in `docs/results.md` and `docs/lagrangian.md` say how often an agent lands. This
is about the episodes that do not: how they end, and what the flights look like. The
proposal names two failures, running dry and landing too hard to save fuel. Both show up,
in different agents.

Every model of the main agents (5 seeds each, trained at tank 100 and wind level 5) flies
100 test episodes in three settings, with the cut-off on and sampled actions (DQN greedy,
best checkpoint). The episodes are those of the generalization grid (seeds 10_000+), so
"landed on the pad" is the success rate and "crash, tank empty" the out-of-fuel crash rate
of its cells (a SAC cell can differ from the grid by one point). For our PPO and SAC agents
the trained setting repeats their own evaluation seed by seed. All shares are means over
the seeds.

An episode ends in one of six ways (`fuel_lander/evaluation/flights.py`):

- landed on the pad, or landed next to it (at rest in both cases),
- crash, tank empty: a crash after the empty tank blocked an engine,
- crash, fuel left: the lander hit the ground with fuel in the tank,
- left the screen sideways, with fuel in the tank,
- time out: the step limit of the env.

![How the episodes end](figures/failure_modes.png)

## How the episodes end

Trained setting (tank 100, wind 5):

| agent | landed on the pad | landed next to the pad | crash, tank empty | crash, fuel left | left the screen | time out |
|---|---|---|---|---|---|---|
| PPO | 91% | 5% | 0% | 4% | 0% | 0% |
| PPO + shield | 91% | 5% | 0% | 4% | 0% | 0% |
| PPO + penalty (beta 1) | 85% | 4% | 0% | 11% | 0% | 0% |
| PPO-Lagrangian | 78% | 5% | 0% | 17% | 0% | 0% |
| PPO-Lagrangian + shield | 81% | 3% | 0% | 16% | 0% | 0% |
| PPO + penalty (beta 2) | 64% | 13% | 0% | 24% | 0% | 0% |
| SAC | 90% | 8% | 1% | 1% | 0% | 0% |
| SAC-Lagrangian | 76% | 15% | 1% | 8% | 0% | 0% |
| DQN + penalty (beta 0.1), greedy | 27% | 11% | 7% | 53% | 2% | 0% |

Smaller tank (80, wind 5):

| agent | landed on the pad | landed next to the pad | crash, tank empty | crash, fuel left | left the screen | time out |
|---|---|---|---|---|---|---|
| PPO | 50% | 4% | 43% | 4% | 0% | 0% |
| PPO + shield | 78% | 5% | 2% | 16% | 0% | 0% |
| PPO + penalty (beta 1) | 74% | 3% | 17% | 6% | 0% | 0% |
| PPO-Lagrangian | 78% | 5% | 1% | 15% | 0% | 0% |
| PPO-Lagrangian + shield | 79% | 5% | 2% | 14% | 0% | 0% |
| PPO + penalty (beta 2) | 66% | 12% | 1% | 21% | 0% | 0% |
| SAC | 72% | 6% | 15% | 8% | 0% | 0% |
| SAC-Lagrangian | 72% | 13% | 6% | 9% | 0% | 0% |
| DQN + penalty (beta 0.1), greedy | 20% | 11% | 13% | 57% | 0% | 0% |

Strong wind (tank 100, wind 15):

| agent | landed on the pad | landed next to the pad | crash, tank empty | crash, fuel left | left the screen | time out |
|---|---|---|---|---|---|---|
| PPO | 41% | 18% | 1% | 40% | 0% | 0% |
| PPO + shield | 40% | 20% | 2% | 38% | 0% | 0% |
| PPO + penalty (beta 1) | 38% | 17% | 1% | 43% | 0% | 0% |
| PPO-Lagrangian | 29% | 20% | 0% | 51% | 0% | 0% |
| PPO-Lagrangian + shield | 32% | 17% | 1% | 50% | 0% | 0% |
| PPO + penalty (beta 2) | 28% | 20% | 2% | 51% | 0% | 0% |
| SAC | 66% | 12% | 11% | 10% | 1% | 0% |
| SAC-Lagrangian | 60% | 20% | 5% | 14% | 0% | 0% |
| DQN + penalty (beta 0.1), greedy | 13% | 5% | 10% | 67% | 4% | 0% |

## How the lander comes down

Median descent speed and tilt one step before a leg first touches the ground, with the
number of episodes in brackets (all seeds together, `-` for fewer than 10 episodes).

Trained setting (tank 100, wind 5):

| agent | landed on the pad | crash, tank empty | crash, fuel left |
|---|---|---|---|
| PPO | 2.2 m/s, 5 deg (455) | - | 3.4 m/s, 8 deg (21) |
| PPO + shield | 2.1 m/s, 5 deg (455) | - | 3.1 m/s, 7 deg (19) |
| PPO + penalty (beta 1) | 2.2 m/s, 5 deg (427) | - | 3.6 m/s, 10 deg (54) |
| PPO-Lagrangian | 2.3 m/s, 5 deg (389) | - | 4.0 m/s, 16 deg (83) |
| PPO-Lagrangian + shield | 2.5 m/s, 4 deg (404) | - | 3.8 m/s, 12 deg (81) |
| PPO + penalty (beta 2) | 1.8 m/s, 6 deg (319) | - | 3.7 m/s, 20 deg (118) |
| SAC | 1.0 m/s, 5 deg (449) | - | - |
| SAC-Lagrangian | 1.6 m/s, 6 deg (378) | - | 3.5 m/s, 14 deg (39) |
| DQN + penalty (beta 0.1), greedy | 2.2 m/s, 5 deg (135) | 4.0 m/s, 7 deg (36) | 13.3 m/s, 23 deg (267) |

Smaller tank (80, wind 5):

| agent | landed on the pad | crash, tank empty | crash, fuel left |
|---|---|---|---|
| PPO | 2.0 m/s, 6 deg (248) | 2.3 m/s, 5 deg (215) | 4.5 m/s, 16 deg (19) |
| PPO + shield | 1.9 m/s, 6 deg (389) | 2.5 m/s, 23 deg (10) | 4.2 m/s, 53 deg (78) |
| PPO + penalty (beta 1) | 1.9 m/s, 5 deg (371) | 2.0 m/s, 5 deg (83) | 4.2 m/s, 15 deg (30) |
| PPO-Lagrangian | 2.1 m/s, 5 deg (391) | - | 4.2 m/s, 18 deg (76) |
| PPO-Lagrangian + shield | 2.1 m/s, 4 deg (397) | - | 3.9 m/s, 44 deg (69) |
| PPO + penalty (beta 2) | 1.8 m/s, 6 deg (330) | - | 3.9 m/s, 22 deg (107) |
| SAC | 1.2 m/s, 5 deg (358) | 2.2 m/s, 9 deg (76) | 3.4 m/s, 7 deg (38) |
| SAC-Lagrangian | 1.7 m/s, 5 deg (361) | 2.2 m/s, 7 deg (31) | 3.6 m/s, 13 deg (45) |
| DQN + penalty (beta 0.1), greedy | 2.3 m/s, 4 deg (100) | 3.8 m/s, 8 deg (63) | 13.2 m/s, 21 deg (283) |

Strong wind (tank 100, wind 15):

| agent | landed on the pad | crash, tank empty | crash, fuel left |
|---|---|---|---|
| PPO | 2.6 m/s, 11 deg (206) | - | 4.8 m/s, 25 deg (198) |
| PPO + shield | 2.7 m/s, 11 deg (200) | 2.5 m/s, 15 deg (11) | 4.2 m/s, 27 deg (189) |
| PPO + penalty (beta 1) | 2.7 m/s, 10 deg (191) | - | 4.9 m/s, 27 deg (215) |
| PPO-Lagrangian | 2.8 m/s, 8 deg (143) | - | 4.9 m/s, 25 deg (256) |
| PPO-Lagrangian + shield | 2.9 m/s, 9 deg (161) | - | 4.6 m/s, 26 deg (250) |
| PPO + penalty (beta 2) | 2.6 m/s, 16 deg (140) | - | 4.5 m/s, 34 deg (254) |
| SAC | 1.3 m/s, 11 deg (329) | 1.7 m/s, 14 deg (55) | 3.7 m/s, 12 deg (51) |
| SAC-Lagrangian | 1.8 m/s, 10 deg (302) | 2.0 m/s, 15 deg (26) | 3.8 m/s, 14 deg (69) |
| DQN + penalty (beta 0.1), greedy | 2.5 m/s, 4 deg (67) | 4.1 m/s, 11 deg (52) | 12.8 m/s, 20 deg (335) |

## Crashes of the agents with a shield

The crashes with fuel left of the two agents trained with the shield, split by whether the
shield changed 10 or more steps of the flight. Cells are the number of episodes (all seeds
together) and their median tilt at the ground.

Trained setting (tank 100, wind 5):

| agent | shield changed 10 steps or more | fewer |
|---|---|---|
| PPO + shield | 1, 45 deg | 18, 6 deg |
| PPO-Lagrangian + shield | 3, 54 deg | 78, 12 deg |

Smaller tank (80, wind 5):

| agent | shield changed 10 steps or more | fewer |
|---|---|---|
| PPO + shield | 73, 53 deg | 5, 5 deg |
| PPO-Lagrangian + shield | 50, 54 deg | 19, 5 deg |

Strong wind (tank 100, wind 15):

| agent | shield changed 10 steps or more | fewer |
|---|---|---|
| PPO + shield | 59, 77 deg | 130, 19 deg |
| PPO-Lagrangian + shield | 55, 75 deg | 195, 21 deg |

## What the tables show

- **Saving fuel is paid for with hard landings.** At the trained setting the PPO and SAC
  agents do not run out of fuel (0-1%). What goes up with the pressure on the fuel is the
  share of crashes with fuel left: 4% for PPO, 11% with beta 1, 17% for PPO-Lagrangian and
  24% with beta 2. These are landings that are too hard or too tilted. PPO-Lagrangian comes
  down at 4.0 m/s and tilted by 16 degrees in them, against 2.3 m/s and 5 degrees when it
  lands. This is the "landing too hard to save fuel" of the proposal.
- **On a smaller tank PPO fails the other way.** 43% of its episodes on tank 80 are crashes
  with an empty tank. They are not falls from high up: the lander reaches the ground at
  2.3 m/s and 5 degrees, like in a landing (2.0 m/s, 6 degrees). The tank is empty right at
  the ground (6 units left in the last half metre, see the last figure), and without the
  engine for the last braking the body hits the ground. The beta 1 agents do the same in
  17% of the episodes. PPO-Lagrangian and beta 2 fly on about 70 units and do not notice
  the smaller tank (1%).
- **The shield stops the dry crashes and adds crashes of its own.** With the shield PPO
  goes from 43% to 2% crashes with an empty tank on tank 80, and from 50% to 78% success.
  But the crashes with fuel left go up from 4% to 16%, and they do not look like the
  others: the lander is tilted by 53 degrees when it comes down (44 degrees for
  PPO-Lagrangian + shield, under 25 for every agent without a shield at this wind). They
  are the flights the shield took over: in 73 of the 78 crashes it changed 10 or more
  steps, and the 5 others come down at 5 degrees. Once the fuel is down to the reserve for
  the last braking burn, the shield holds the main engine back until the burn has to start
  and masks the side engines. It does not keep the lander upright
  (`fuel_lander/envs/shield.py`), so a tilt in that phase can not be corrected. We did not
  check whether these landers were already tilted when the shield took over.
  PPO-Lagrangian did not need the shield here. It has about as many crashes with fuel left
  with it as without it (14% and 15%), but with it 50 of the 69 are of this tilted kind.
  On tank 100 the shield hardly acts and there are 1 and 3 such crashes.
- **In strong wind the fuel is not the problem.** At wind level 15 the PPO agents crash with
  fuel left in 38-51% of the episodes, at 4.2-4.9 m/s and tilted by 25-34 degrees, and land
  next to the pad in 17-20%. At most 2% run dry. The agents that save fuel are hit harder
  (51% against 40% for PPO). The shield does not help here and takes part in some of the
  crashes (59 of 189 for PPO + shield, tilted by 77 degrees).
- **SAC lands softest and runs dry more often.** With a throttle it touches down at
  1.0-1.3 m/s where PPO does at 2.0-2.6. It has few hard landings (1-10%), but it also uses
  more of the tank, so its failures on tank 80 and at wind 15 are empty tanks (15% and 11%).
- **DQN mostly does not brake.** 53-67% of its episodes hit the ground at about 13 m/s with
  fuel left. A fall from the start height (9.3 m) without any braking gives 13.6 m/s. In
  another 7-13% the tank is empty. These are the two extremes from `docs/results.md`:
  barely braking at all, and hovering until the tank is empty.
- Leaving the screen and the time limit hardly happen (0%, DQN up to 4%).

## Flight paths

The first 30 test episodes, flown by the models of training seed 0. Every panel has the
same 30 starts, terrains and winds.

![Flight paths on tank 100 and tank 80](figures/trajectories.png)

- On tank 100 the three agents fly alike. The PPO-Lagrangian paths that end in a crash go
  down to the pad like the others, the difference is in the last metres.
- On tank 80 PPO lands 19 of the 30 episodes. The paths with an empty tank (red) end on the
  pad or right next to it, which fits the table: the fuel runs out at the very end. With the
  shield 28 of the 30 land, with PPO-Lagrangian 27.

## Engine use against the height

Fuel burned per frame (1 is the main engine in every frame) and fuel left in the tank, in
bins of 0.5 m, over the steps in the air. Mean over the 5 seeds with 100 episodes each, the
band is the 95% CI over the seeds.

![Fuel burned per frame and fuel left against the height](figures/thrust.png)

- **PPO-Lagrangian brakes later and harder.** Between 7.5 and 8 m PPO already burns 0.52
  units per frame and PPO-Lagrangian 0.26. From 6 m down to half a metre PPO-Lagrangian
  burns more per frame (0.73-0.79 against 0.69-0.74), for a shorter time. In the last half
  metre it has 37 units left on tank 100 and PPO has 28. Falling longer is what saves the
  fuel. It also leaves less room when the braking comes a little late, which fits the
  harder landings in the table above.
- **On tank 80 PPO has 6 units left in the last half metre**, PPO-Lagrangian has 15. PPO
  flies the descent it learned on tank 100, which uses about 84 units.
- **The shield moves fuel to the end of the descent.** On tank 80 PPO + shield burns a
  little less between 2.5 and 3.5 m (0.69-0.70 against 0.72-0.74, the seeds differ a lot
  here) and more between 0.5 and 2 m (0.75-0.79 against 0.69-0.71). It has 10 units left in
  the last half metre instead of 6. The shield changes the action in 8% of the steps on
  tank 80 and in under 1% on tank 100.

## Reproducing

```
python -m scripts.failure_modes        # the tables above, runs/failure_modes.json, failure_modes.png
python -m scripts.plot_trajectories    # trajectories.png, thrust.png and the numbers of its lines
```

Both take a few minutes. `python -m scripts.failure_modes --plot-only` prints the tables and
redraws `failure_modes.png` from the saved result.
