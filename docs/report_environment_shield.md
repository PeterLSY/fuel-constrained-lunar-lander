# Report draft: environment and shield (Bowen)

Draft of the two sections for the final report. The numbers come from
`docs/environment.md`, `docs/lagrangian.md` and `docs/results.md`, the source is named
after each paragraph in brackets so they can be checked. Results are with sampled actions,
100 test episodes per agent, unless it says otherwise.

## 3. Environment

### 3.1 Fuel-limited landing as a constrained MDP

We use Gymnasium's `LunarLander-v3` with its four discrete actions (no engine, left engine,
main engine, right engine) and wrap it instead of changing it. The state is the 8-D
observation of the original task plus one number for the fuel. The agent maximizes the
original return J_R subject to a limit on the expected fuel per episode, J_C <= d. The cost
of a step is the fuel it burns: 1 unit for a frame of the main engine and 0.1 for a frame
of a side engine. The reward is not changed, so returns are comparable with the original
benchmark.

Two limits act on the fuel, and they are separate settings. The tank of capacity F is a
hard limit: an engine only fires if the tank holds the fuel for the whole frame, otherwise
the action is replaced by a no-op, so an episode never uses more than F. The budget d < F is
the soft limit that the Lagrangian method enforces on average. The gap between them is the
reserve. The fraction of fuel left, fuel remaining / F, is appended to the observation.

### 3.2 Engine cut-off

In the first experiments the fuel numbers made no sense: every agent used the whole tank,
whatever its size. The reason is in how an episode ends. `LunarLander` only stops when the
lander body goes to sleep, and any engine impulse keeps it awake. A stochastic policy
almost never picks "no engine" for the half second this takes, so a landed agent stands on
the pad and keeps firing until the tank is empty. For three PPO agents the fuel used was
143-169 units when they stood still on the pad and 260, the whole tank, at the end of the
episode. Fuel use, the violation rate and the budget calibration all measured this ground
burn and not the flight. [environment.md, Engine cut-off]

We added an engine cut-off: while the lander stands still (both legs on the ground and both
velocities below 0.05 in observation units) every firing action is a no-op. The rule only
depends on the current observation, so the problem stays Markov, and the engines work again
if the lander moves. With it, agents trained on a 100 tank land 94% of the time on 81 units
and none of their crashes follow an empty tank. The cut-off was not in the proposal. It is
on in all results of this report.

### 3.3 Tank and budget

The proposal set the tanks to 100, 180 and 260 units from a pilot agent that burned 259
units. That number was ground burn. With the cut-off and sampled actions an unconstrained
PPO agent uses about 107 units, so a tank of 100 hardly binds: in the main setting no agent
runs out of fuel in the air. What binds is the budget, d = 70, which is 65% of the
unconstrained fuel. A landing needs 68-70 units, so smaller budgets can not be met. The
main comparison therefore uses F = 100 and d = 70, and the tanks of the generalization grid
are 80, 100 and 120. A tank of 80 does bind: PPO drops from 91% to 77% success.
[results.md, Budget calibration with the cut-off; lagrangian.md, Main comparison and Tank 80]

### 3.4 Wind

Gymnasium's wind model has a sideways force of up to `wind_power` and a torque of up to
`turbulence_power`. We use one number for both, the wind level w, with wind_power = w and
turbulence_power = w / 10, so the levels 0 to 20 cover the ranges of the proposal. The same
seed gives the same terrain and start at every level, so agents are compared on identical
episodes.

Wind makes the landing harder without making it more expensive. Agents trained without
wind land 94 / 81 / 57 / 32 / 21% of the time at levels 0 / 5 / 10 / 15 / 20, while their
fuel use stays between 68 and 81 units. The failures are crashes and landings next to the
pad, and crashes after an empty tank stay below 6% at every level. We took level 5 as the
"medium wind" of the main comparison, where success is still high enough to tell the
methods apart, and kept the stronger levels for the generalization grid.
[environment.md, Wind]

The proposal planned domain randomization for robustness: a new wind level for every
episode, from a range that widens from [0, 5] to [0, 15] during training. We compared it
with training at level 5 only, for PPO and PPO-Lagrangian (5 seeds each). It did not help.
At every test level from 0 to 20 the two are within 4 points of each other (PPO at level
10: 66% random, 69% fixed; at level 20: 19% and 21%), and the random-wind agents use about
4 more fuel units, which puts PPO-Lagrangian over its budget (75.3 instead of 71.5). Strong
wind stays out of reach for both: about 20% success at level 20, with fuel to spare. So the
limit in strong wind is control, not fuel, and it is not a matter of having seen the wind
in training. [environment.md, Random wind against fixed wind]

### 3.5 Fuel observation and sensor noise

The agent sees the fraction of the tank that is left. For testing on other tank sizes we
compared this with a fixed scale (fuel remaining / 100). Agents trained on a tank of 100
and tested on 260 land 74% of the time with the fraction and 14% with the fixed scale, so
the fraction stayed. Neither is safe: during training the fuel left and the progress of the
descent always go together, and a larger tank breaks that link whatever the scale is.
[environment.md, Fuel observation]

For testing only, a wrapper adds Gaussian noise to the observed position and velocity.
The lander itself is not affected, and success and fuel are measured on the true state. On
the final models of the main setting a standard deviation of 0.02 (observation units)
changes nothing, 0.05 costs 4-7 points of success and 0.1 costs 17-30 (PPO: 91% / 87% / 70%,
PPO-Lagrangian: 78% / 71% / 56%). The lost landings are crashes, no agent runs out of fuel,
and the shield does not help, because it guards the fuel and not the touchdown.
[environment.md, Sensor noise]

### 3.6 Differences from the proposal

- The engine cut-off is new (3.2).
- The tanks are 80 / 100 / 120 instead of 100 / 180 / 260, and the binding constraint of
  the main comparison is the budget d = 70, not the tank (3.3).
- "Medium wind" is level 5. The proposal did not give a number (3.4).

## 5. Fuel-reserve shield

### 5.1 Rule

The shield is a wrapper around the fuel tank that can replace the agent's action. It
protects one thing: enough fuel for a final braking burn. From the height h above the pad
and the descent speed v it estimates the fuel of a braking plan: fall freely, then brake
with the main engine so that the speed is down to 1.5 m/s at 0.3 m above the pad, then hold
that speed. The plan uses the measured accelerations of the simulator (gravity 9.98 m/s^2,
main engine 17.45 m/s^2 on average) and assumes the engine fires on a share c of the frames,
the brake duty. Because the estimate comes from the energy v^2 + 2gh, it stays constant
while the lander coasts and only goes down when it brakes.

While the tank holds more than (1 + m) times this fuel, with margin m, the agent's action is
executed unchanged. Below that the shield is active:

1. If braking can not wait any longer (the stopping distance at the current speed has
   reached the height), the main engine is forced on.
2. Before that the main engine is held off. Firing early spends the reserve, because every
   extra frame in the air has to be paid for against gravity.
3. Side engines are masked only when the fuel is down to the braking fuel itself, so the
   margin can still be spent on keeping the lander upright.

The proposal described rules 1 and 3. Rule 2 was added, and rule 3 was weakened: masking
the side engines whenever the shield was active let the lander tilt during the burn and
lowered success from 66% to 54% in our first test. The shield reports in `info` when it
overrides an action. For PPO it is part of the environment: the agent learns from the action
it sampled. [environment.md, Shield settings; README, Shield]

### 5.2 Tuning

The first version used a careful plan (c = 0.8, m = 0.2). It landed softly in 100 of 100
descents when it had to do the whole descent alone, but with an agent in the loop it took
over too early: added to good PPO agents on a tank of 80 it halved their success rate (89%
to 49%). We tuned both settings with trained agents in the loop and chose c = 0.95 and
m = 0.1. With these the shield no longer hurts a good agent. The price is that the shield
alone is no longer a safe lander (25 crashes in 100 descents with c = 0.95), so the brake
duty trades a safe touchdown without help against staying out of the agent's way. A second
check on PPO-Lagrangian agents and on greedy actions confirmed the margin: 0.05 and 0.1 are
equal within a few points, 0 leaves more out-of-fuel crashes, and 0.2 and 0.3 lose success
on tight tanks (75% / 62% / 45% for m = 0.1 / 0.2 / 0.3 on a tank of 80).
[environment.md, Shield settings; lagrangian.md, Shield margin]

### 5.3 What the shield does and does not do

In the main setting the shield makes no difference: PPO lands 91% of the time with and
without it, PPO-Lagrangian 81% and 78%, both inside the confidence intervals. An agent that
trains on a tank learns not to run dry on it, so there is nothing left to protect. The
shield matters in the two cases where an agent does run dry:

- A tank smaller than in training. PPO agents trained on a tank of 100 drop to 46% on a
  tank of 80, with 44% of the episodes ending in a crash after an empty tank. With the
  shield added at test time they land 75% of the time and 3% run dry. PPO-Lagrangian does
  not need it there (77% without): the fuel it learned to save acts as the reserve.
- Greedy actions. Taking the most likely action burns more fuel than the sampled policy
  that was trained. Greedy PPO on a tank of 100 goes from 81% to 94% with the shield, and
  on a tank of 80 from 27% to 75%.

So the shield is a safety net for conditions the agent was not trained for, not a way to
get a better trained agent. Combined with the Lagrangian constraint it adds little, because
the two protect the same reserve. [lagrangian.md, Main comparison, Tank 80, Shield margin]

### 5.4 Limits

The shield only controls the vertical speed. It does not steer towards the pad and does not
keep the lander upright, so it can turn a crash into a landing next to the pad but not into
a success if the agent is far off. It measures height from the pad and does not know the
terrain beside it. Its braking plan needs about 59 units from the starting height, so with
a tank of about 65 or less it is active from the first step and the agent has no say. And
during a forced burn the agent can not use the side engines, because the discrete lander
fires one engine per frame.
