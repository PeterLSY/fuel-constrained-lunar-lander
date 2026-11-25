# Environment checks (Week 3)

Checks behind the environment settings for the main runs: the engine cut-off, the wind
levels, the fuel observation and the shield settings. All agents here are our from-scratch
PPO without a fuel constraint, trained for 2M steps on a 100 tank with the cut-off on,
3 seeds per setting. Results are from 100 test episodes per agent with sampled actions,
given as the mean over the 3 agents (lowest and highest agent in brackets). "Success" means
at rest on the pad. With 3 seeds, differences of a few points are noise.

## Engine cut-off

Without a cut-off a trained agent stands on the pad and keeps firing until the tank is
empty: the episode only ends when the lander stops moving, and firing keeps it moving. Most
of the fuel is then burned after the landing. Three PPO agents from Week 2 (trained without
the cut-off), 40 successful landings each:

| trained on | fuel at first ground contact | fuel when standing still | fuel at the end |
|---|---|---|---|
| tank 260 (seed 0) | 165 | 169 | 260 |
| tank 260 (seed 2) | 140 | 143 | 260 |
| tank 120 | 87 | 94 | 120 |

`FuelWrapper(..., cutoff=True)` turns every firing action into a no-op while the lander
stands still: both legs on the ground and both velocities below 0.05 in observation units.
The rule only looks at the current observation, so nothing is hidden from the agent, and
the engines work again if the lander starts to move. The same three agents, tested with the
cut-off although they never trained with it, use 168 / 144 / 94 fuel instead of
260 / 260 / 118, with success 96 / 96 / 92% (100 / 100 / 92% before) and episodes a third
to a half shorter.

Agents trained with the cut-off (tank 100, no wind) land 94% (93-94%) of the time on
81 fuel, and none of their crashes follow an empty tank.

The cut-off is off by default, so older results can be reproduced. All new runs should use
`cutoff=True`.

## Wind

One number, the wind level, sets both parts of gymnasium's wind model:
`wind_power = level` and `turbulence_power = level / 10` (`fuel_lander/envs/wind.py`).
Level 10 is the `wind_power 10, turbulence_power 1.0` used in the budget calibration.

Success rate by training setting (rows) and test wind level (columns), tank 100:

| trained with | 0 | 5 | 10 | 15 | 20 |
|---|---|---|---|---|---|
| no wind | 94% | 81% | 57% | 32% | 21% |
| fixed level 5 | 97% | 89% | 62% | 31% | 16% |
| random level in [0, 10] | 97% | 88% | 62% | 35% | 19% |
| curriculum [0, 5] to [0, 15] | 95% | 87% | 62% | 37% | 15% |

- Training with wind gives about 7 points at level 5 and 5 points at level 10, and costs
  nothing without wind. Above level 10 it does not help.
- The three ways of training with wind are the same within noise. Randomizing the level
  is as good at level 5 as training at level 5 only.
- The failures in wind are crashes and landings next to the pad. Crashes after an empty
  tank stay at 0-6% in every cell. Fuel use hardly changes with the wind (81 at level 0,
  77 at level 10 for the agents trained without wind).
- The curriculum agents use more fuel (91 instead of 81-85 without wind).

So level 5 is a reasonable "medium wind" for the main comparison (81-89% success), and
levels 10 to 20 belong in the generalization grid. At levels 15 and 20 every agent is down
to 15-37%.

## Fuel observation

The agent sees `fuel_remaining / capacity`. For the generalization grid the same amount of
fuel then looks different in a bigger tank, so we compared it with a fixed scale
(`fuel_scale=100`: `fuel_remaining / 100`, which goes above 1 in a bigger tank) and with
the fixed scale cut at 1. The agents trained on tank 100 without wind, tested on bigger
tanks without retraining:

| test tank | fraction of the tank | fixed scale | fixed scale, cut at 1 |
|---|---|---|---|
| 100 | 94% | same | same |
| 180 | 84% (67-94%) | 48% (0-77%) | 63% (8-90%) |
| 260 | 74% (39-93%) | 14% (0-30%) | 62% (5-92%) |

The fraction generalizes best, so the observation stays as it is. No version is safe: in
training the fuel left and the progress of the descent always go together, and a bigger
tank breaks that whatever the scale is. If the grid needs agents that hold up across tank
sizes, the tank size has to vary during training.

## Shield settings

Week 2 defaults were a margin of 0.2 and a braking plan that fires the main engine on 80%
of the frames (`brake_duty=0.8`). Suyang found that adding this shield at test time to a
good PPO agent on tank 100 lowered its success rate (98% to 87%). The same happens here
with the cut-off on, so both settings were tuned again.

Test-time shield, success rate. Columns are the agents and the test setting: "calm" agents
were trained on tank 100 without wind, "wind" agents on tank 100 at level 5, "hogs" are the
Week 2 agents trained on a 260 tank that burn whatever they get. The settings were narrowed
down on test seeds 10000+. This table is from a separate set, 20000+, where the same
settings came out on top.

| brake duty / margin | calm, tank 100, wind 0 | calm, tank 100, wind 5 | wind, tank 100, wind 5 | wind, tank 90, wind 5 | calm, tank 80, wind 0 | wind, tank 80, wind 5 | hogs, tank 100 | hogs, tank 120 |
|---|---|---|---|---|---|---|---|---|
| no shield | 94% | 80% | 85% | 83% | 89% | 51% | 0% | 1% |
| 0.8 / 0.2 (Week 2) | 89% | 72% | 81% | 70% | 49% | 42% | 51% | 75% |
| 0.9 / 0.1 | 94% | 79% | 82% | 81% | 81% | 72% | 56% | 79% |
| 0.95 / 0.1 (new default) | 93% | 80% | 83% | 84% | 85% | 75% | 54% | 81% |
| 1.0 / 0.1 | 94% | 78% | 84% | 84% | 90% | 77% | 53% | 77% |

- The careful Week 2 plan starts braking early. That costs fuel, and it takes the lander
  away from an agent that would have landed by itself: on tank 80 it halves the success of
  the calm agents (89% to 49%).
- With brake duty 0.95 and margin 0.1 the shield no longer hurts a good agent, and it still
  rescues agents that run out of fuel: the wind agents on a tank of 80 go from 51% to 75%,
  the hogs from 0-1% to 54-81%.
- 0.95 and 1.0 are the same within noise. 0.95 is the default because 1.0 leaves no room
  for thrust noise (next table). Margins of 0.05 and 0.1 are also the same, 0.2 and 0.3
  are worse.

The price of a high brake duty shows when the shield has to do the whole descent alone.
A pilot that only keeps the lander upright, no sideways drift, shield active from the first
step, 100 episodes:

| brake duty | crashes | touchdown faster than 2.3 m/s | fuel used |
|---|---|---|---|
| 0.8 | 0 | 0 | 66.9 |
| 0.9 | 8 | 2 | 59.0 |
| 0.95 | 25 | 10 | 54.9 |
| 1.0 | 64 | 55 | 48.3 |

Landings up to about 2.3 m/s survive. So `brake_duty` trades a safe touchdown without any
help from the agent against staying out of the agent's way. With an agent in the loop the
second matters more: in the first table the crash rates with 0.95 are equal to or lower than
with 0.8 in every column.

Training with the shield on (PPO, 2M steps, wind level 5 in training and test, 3 seeds):

| tank | shield in training and test | success | fuel | crash after an empty tank |
|---|---|---|---|---|
| 100 | none | 85% (81-87%) | 86.0 | 1% |
| 100 | 0.95 / 0.1 | 87% (83-91%) | 89.5 | 1% |
| 80 | none | 67% (54-73%) | 74.2 | 3% |
| 80 | 0.95 / 0.1 | 65% (63-67%) | 76.7 | 6% |
| 80 | 0.9 / 0.1 | 61% (56-64%) | 76.8 | 8% |

- Training with the shield makes no clear difference on either tank.
- An agent that trains on a tank learns not to run dry on it: even on tank 80 only 3% of
  the episodes without a shield end in a crash after an empty tank. The shield has nothing
  left to protect there. Its use is for tanks tighter than the one the agent trained with,
  which is the generalization grid.
- Tank 100 does not bind at wind 5 (86 fuel used, 1% out-of-fuel crashes). Tank 80 does:
  success drops from 85% to 67%, mostly through more crashes and missed pads, not through
  empty tanks.

## Reproducing

The agents were trained with `fuel_lander.agents.ppo.PPO` and `LUNAR_LANDER_HPARAMS`,
16 envs, 2M steps, seeds 0-2, on these environments:

```python
make_fuel_lander(100, cutoff=True)  # no wind
make_fuel_lander(100, cutoff=True, **wind_kwargs(5))  # fixed level 5
RandomWind(make_fuel_lander(100, cutoff=True), 0, 10)  # random level
RandomWind(make_fuel_lander(100, cutoff=True), 0, 5, final_high=15, curriculum_steps=62_500)
make_shielded_lander(80, margin=0.1, brake_duty=0.95, cutoff=True, **wind_kwargs(5))
```

`scripts/train_ppo.py` has no options for the cut-off and the wind yet, so these runs used
a few lines around the same classes. The shield tables come from:

```
python -m scripts.evaluate_shield "runs/<agents>_seed*" --capacities 80 90 100 --cutoff --wind 5 --seed 20000
python -m scripts.evaluate_shield "runs/<agents>_seed*" --capacities 100 --cutoff --brake-duty 0.8 --margin 0.2 --seed 20000
```
