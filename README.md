# Fuel-Constrained Lunar Landing under Wind

COMP 3106 (Fall 2026) course project, Group 88.

We add a finite fuel tank and wind to Gymnasium's `LunarLander-v3` and compare three
ways of making an RL agent respect the fuel limit:

- a fixed reward penalty (DQN and PPO baselines from Stable-Baselines3)
- PPO-Lagrangian with a learned multiplier, written from scratch in PyTorch
- a rule-based fuel-reserve shield that overrides unsafe actions

## Team

| Member | Lead on |
|---|---|
| Bowen Zhang | environment wrapper, shield, demo |
| Suyang Liu | PPO and PPO-Lagrangian |
| Yuntian Ye | SB3 baselines, evaluation, SAC stretch goal |

## Setup

Tested with Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Run the tests to check that Box2D and LunarLander work on your machine:

```
pytest
```

Python 3.14 on Windows: `box2d-py` has no prebuilt wheel, and the normal install fails with
`command 'swig.exe' failed`. With the Visual Studio C++ build tools installed, build it inside
the venv first and then install the rest:

```
pip install swig setuptools wheel
$env:PATH = "$PWD\.venv\Scripts;$env:PATH"      # PowerShell, so swig.exe is found
pip install --no-build-isolation box2d-py==2.3.8
pip install -r requirements.txt
```

## Environment

Summary of the setup from the proposal:

- Fuel: main engine costs 1 unit per frame, each side engine 0.1. With an empty tank
  every firing action becomes a no-op.
- The remaining fuel fraction is appended to the observation (8-D -> 9-D).
- Budgets: 100 / 180 / 260 units (tight / medium / loose).
- Wind: `wind_power` in [0, 20], `turbulence_power` in [0, 2].

The tank is `FuelWrapper` in `fuel_lander/envs/fuel.py`. The capacity is an argument, no
budget is built in:

```python
from fuel_lander.envs.fuel import make_fuel_lander

env = make_fuel_lander(capacity=120)  # 9-D observation
env = make_fuel_lander(capacity=120, enable_wind=True, wind_power=10.0, turbulence_power=1.0)
agent = PPO(lambda: make_fuel_lander(capacity=120), n_envs=16, seed=0)
```

- An engine fires only if the tank holds the fuel for the whole frame (with 0.5 units left
  the main engine is already a no-op, a side engine still fires), so the fuel used in an
  episode never exceeds the capacity.
- `info` has `fuel_cost` (burned this step, the c_t of the proposal), `fuel_used`,
  `fuel_remaining` and `fuel_blocked` (a firing action was replaced by a no-op this step).
- `observe_fuel=False` keeps the 8-D observation, for the ablation without fuel information.
- The reward is not changed.
- `cutoff=True` turns the engines off while the lander stands still (both legs on the
  ground, both velocities below 0.05 in observation units). Without it a trained agent
  keeps firing on the pad until the tank is empty, and most of the fuel it uses is burned
  after the landing. It is off by default so older results can be reproduced; use it for
  all new runs. `info["engine_cutoff"]` is True on the steps it applies.
- `fuel_scale=100` makes the fuel observation `fuel_remaining / 100` instead of the fraction
  of the tank. The fraction generalizes better to other tank sizes, so this is only there
  to reproduce that comparison.

The checks behind these settings (cut-off, wind levels, fuel observation, shield settings)
are in `docs/environment.md`.

### Wind

`fuel_lander/envs/wind.py` uses one number, the wind level, for both parts of gymnasium's
wind model: `wind_power = level` and `turbulence_power = level / 10`.

```python
from fuel_lander.envs.wind import RandomWind, wind_kwargs

env = make_fuel_lander(capacity=100, cutoff=True, **wind_kwargs(5))  # fixed level 5
env = RandomWind(make_fuel_lander(capacity=100, cutoff=True), 0, 10)  # new level per episode
# curriculum: the range widens from [0, 5] to [0, 15] over the first 60000 steps of this env
env = RandomWind(
    make_fuel_lander(capacity=100, cutoff=True), 0, 5, final_high=15, curriculum_steps=60_000
)
```

- `wind_kwargs` also works with `make_shielded_lander` and `make_penalized_lander`.
  `RandomWind` goes around any of them.
- `curriculum_steps` counts the steps of one env. With `n_envs` parallel envs each one sees
  `total_steps / n_envs` steps.
- The level is not in the observation. It is in `info["wind_level"]`.
- Test with a fixed level. The same seed gives the same terrain and start at every level.

### Sensor noise

`SensorNoise` in `fuel_lander/envs/noise.py` adds Gaussian noise to the observed position
and velocity (x, y, vx, vy), for testing only. The lander itself flies as before.

```python
from fuel_lander.envs.noise import SensorNoise

env = SensorNoise(make_fuel_lander(capacity=100, cutoff=True, **wind_kwargs(5)), std=0.05)
```

- `std` is in observation units. `velocity_std` sets another value for vx and vy.
- Around the finished env only the agent gets the noisy numbers, the cut-off and the shield
  still use the true state. `FuelShield(SensorNoise(make_fuel_lander(...)))` gives the
  shield the noisy sensors too.
- `reset(seed=...)` seeds the noise. The same seed gives the same terrain, start and wind
  with and without it, and `run_episodes` measures success and fuel on the true state.

### Shield

`FuelShield` in `fuel_lander/envs/shield.py` is a wrapper on top of `FuelWrapper`, so it works
with every agent that takes a `make_env` function:

```python
from fuel_lander.envs.shield import make_shielded_lander

env = make_shielded_lander(capacity=100, cutoff=True)  # same 9-D observation, same reward
agent = PPOLagrangian(lambda: make_shielded_lander(capacity=100, cutoff=True), cost_limit=70)
```

Every step it estimates the fuel a final braking burn needs from the current height and
descent speed (the reserve). While the tank holds more than `(1 + margin)` times that, the
agent's action is executed unchanged. Below it the shield is active:

- the main engine is forced on when braking can not wait any longer,
- before that the main engine is held off, firing early would waste the reserve,
- side engines are masked once the fuel is down to the braking fuel itself
  (`mask_side="reserve"`, the default; `"always"` and `"never"` are the other options).

`info` has `shield_override` (the shield replaced the agent's action), `shield_action` (the
action it passed on to the fuel wrapper), `shield_active` and `shield_reserve`.

The defaults are `margin=0.1` and `brake_duty=0.95` (the share of frames the braking plan
fires the main engine). They were tuned in Week 3 with a pilot in the loop: a more careful
plan (`brake_duty=0.8`, the Week 2 value) lands softly even when the shield does the whole
descent alone, but it takes over earlier and made good agents worse.

To test it on trained agents (nothing is trained, the shield is only added at test time):

```
python -m scripts.evaluate_shield "runs/ppo_tank100_seed*" --capacities 80 90 100 --cutoff --wind 5
```

It helps when an agent meets a tank that is tighter than the one it trained for, and does
nothing otherwise. Success rate without -> with the shield, cut-off on, 3 agents per row,
100 sampled episodes each:

| agents | test tank | success | crash after an empty tank |
|---|---|---|---|
| PPO trained on tank 100 at wind 5, tested at wind 5 | 100 | 83% -> 82% | 0% -> 0% |
| | 90 | 83% -> 84% | 0% -> 1% |
| | 80 | 49% -> 74% | 40% -> 3% |
| PPO trained on tank 100 without wind, tested without | 80 | 83% -> 83% | 10% -> 3% |
| PPO trained on tank 260 (Week 2), tested without wind | 120 | 1% -> 83% | 99% -> 5% |
| | 100 | 0% -> 56% | 100% -> 9% |

Training with the shield on made no clear difference (tank 80 at wind 5: 65% with, 67%
without; tank 100: 87% with, 85% without), because an agent learns not to run dry on the
tank it trains with. More in `docs/environment.md`.

Limits: the shield only controls the vertical speed. It does not steer to the pad or keep
the lander upright, and it measures height from the pad, not from the terrain next to it.
The braking plan takes about 59 units from the starting height, so with a tank of about 65
or less the shield is active from the first step.

## Layout

```
fuel_lander/
    envs/          fuel wrappers (discrete and continuous), wind settings, shield, penalty
    agents/        from-scratch PPO, PPO-Lagrangian, SAC and SAC-Lagrangian
    evaluation/    evaluation loop, logging, plots
scripts/           training / evaluation entry points (added as we go)
tests/             unit tests
docs/              results so far and the checks behind the environment settings
models/            final models of the main setting, see Trained models
```

Training outputs (models, logs, videos) go in `runs/`, which is not tracked. The runs that
the grid and the demo need are copied to `models/`.

## Code style

- Format with `ruff format .` and lint with `ruff check .` before committing
  (line length 100, settings are in `pyproject.toml`).
- Docstrings on public functions and classes.
- Every training / evaluation script takes a `--seed` argument.
- Tests live in `tests/` and are named `test_*.py`.

## Training

Run scripts from the repository root with `python -m`.

From-scratch PPO on the original `LunarLander-v3`:

```
python -m scripts.train_ppo --seed 0 --total-steps 1000000
```

SB3 PPO with the same hyperparameters, used as a reference for our implementation:

```
python -m scripts.sb3_ppo_reference --seed 0 --total-steps 1000000
```

Both write `progress.csv`, the model and `eval.json` to `runs/<name>_seed<seed>/`.
After running a few seeds of each, compare them with:

```
python -m scripts.compare_ppo_sb3
```

From-scratch PPO-Lagrangian on LunarLander with a fuel tank, and plain PPO on the same
tank for comparison:

```
python -m scripts.train_ppo_lagrangian --seed 0 --capacity 260 --cost-limit 120
python -m scripts.train_ppo --seed 0 --capacity 260
```

The setting of the main comparison (tank 100, cut-off on, wind level 5, d = 70):

```
python -m scripts.train_ppo_lagrangian --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000
python -m scripts.train_ppo --seed 0 --capacity 100 --cost-limit 70 --cutoff --wind 5 --total-steps 3000000
```

- `--cutoff` turns the engines off while the lander stands still and `--wind` sets the wind
  level, see the Environment section. Both apply to training and to every evaluation.
- `--capacity` is the tank (hard limit) and `--cost-limit` is the budget d for the expected
  fuel per episode. They are separate settings. With capacity equal to d the constraint can
  never be violated and lambda stays at 0.
- `--lambda-lr` is the dual ascent step size (default 0.001). `--lambda-lr 0 --lambda-init 0.3`
  keeps lambda fixed, which works like a fixed penalty. These runs get `_fixed0.3` in the
  directory name.
- `--lambda-kp` and `--lambda-kd` switch on the PID update of lambda (Stooke et al., 2020).
  `--lambda-lr` is then the integral gain, and `--cost-smoothing` averages the cost that
  the P and D terms see. With both gains at 0 (the default) lambda follows dual ascent.
- The final policy is evaluated twice, with sampled and with greedy actions. The constraint
  is learned for the sampled policy, the greedy one burns more fuel.
- For plain PPO `--cost-limit` is optional and only used to report the violation rate.
- `--shield` puts the fuel-reserve shield around the env (`--shield-margin`, the default is
  the shield's own, 0.1), for training and for every evaluation. The agent learns from the
  action it sampled, so for PPO the shield is part of the environment.
- `--random-wind LOW HIGH` trains on a new wind level for every episode, drawn from the
  range (`RandomWind`, domain randomization). `--widen-to 15` lets the upper end grow to 15
  over the first `--widen-steps` steps of training (default: half of the run). The
  evaluations stay at the fixed `--wind`, so these runs can be compared with the ones
  trained at that level, for example `--wind 5 --random-wind 0 5 --widen-to 15`.
- `--no-fuel-obs` leaves the fuel fraction out of the observation (8 numbers instead of 9),
  for the ablation. The tank still limits the fuel, and the shield still works because it
  reads the tank itself.
- Run directories are named after the settings, for example
  `runs/ppo_lag_tank100_d70_cutoff_wind5_seed0/` or `runs/ppo_tank100_shield_cutoff_wind5_seed0/`.
  The two options above add `_rwind0-5to15` and `_nofuelobs`.
- Both scripts test the policy about every `--eval-every` steps (default 50000, 20 sampled
  episodes) and write `evaluations.csv`, like the SB3 scripts. `eval.json` has the same
  sampled / greedy sections, so `summarize_runs` reads our runs and the baselines in the
  same way.

Return, fuel and lambda during training:

```
python -m scripts.plot_lagrangian "runs/ppo_lag_tank260_d120_seed*" --cost-limit 120
```

The figures of the report (learning curves of the main comparison, lambda, fixed against
learned lambda, the observation ablation, SAC) are drawn from the saved runs and written to
`docs/figures/`:

```
python -m scripts.make_figures
```

It takes the runs from `models/`, and from `runs/` for the ones that are not copied there.
A figure is skipped when one of its runs is missing.

SB3 DQN baseline on the original `LunarLander-v3` (rl-baselines3-zoo hyperparameters),
written to `runs/sb3_dqn_seed<seed>/` in the same format:

```
python -m scripts.sb3_dqn_baseline --seed 0 --total-steps 500000
```

DQN often reaches a good policy and then partly forgets it (2 of 5 seeds ended at 0-2%
success after 500k steps), so the script tests the greedy policy every 25k steps and keeps
the best checkpoint in `best_model.zip`. `eval.json` has the final model and, under `best`,
the best one. Compare with `summarize_runs ... --mode greedy --model best`.

### Fixed penalty sweep

SB3 PPO and DQN on the tank env, trained on the reward r - beta * fuel_cost
(`FuelPenalty` in `fuel_lander/envs/penalty.py`, a wrapper on top of `FuelWrapper`):

```
python -m scripts.train_sb3_penalty --algo ppo --beta 0.3 --seed 0
python -m scripts.train_sb3_penalty --algo dqn --beta 0.3 --seed 0
```

- Defaults: tank 260, 2M steps for PPO (same settings as our PPO), 1M for DQN.
  `--cost-limit` (default 70) is only used to report the violation rate.
- `--cutoff` turns on the engine cut-off and `--wind` sets a fixed wind level, for training
  and evaluation. Both are off by default so the Week 2 runs can be reproduced. The run
  name records them, e.g. `runs/sb3_ppo_beta0.3_tank100_cutoff_wind5_seed0/`.
- The penalty is used for training only. Evaluation runs on the plain tank env and
  `progress.csv` logs the return without the penalty, so returns are comparable across
  beta values and with PPO-Lagrangian.
- `eval.json` has the final model (sampled and greedy) and, under `best`, the best
  checkpoint found during training. DQN's best checkpoint is picked with greedy actions.
- Fixed-lambda PPO-Lagrangian (`--lambda-lr 0 --lambda-init 0.3`) is a cross-check for
  beta = 0.3 with our own PPO.

Main comparison setting (tank 100, cut-off, wind level 5, PPO for 3M steps like
PPO-Lagrangian):

```
python -m scripts.train_sb3_penalty --algo ppo --beta 0.3 --seed 0 --capacity 100 --cutoff --wind 5 --total-steps 3000000
python -m scripts.train_sb3_penalty --algo dqn --beta 0.3 --seed 0 --capacity 100 --cutoff --wind 5
```

Compare the sweep (add `--model best` for the best checkpoints):

```
python -m scripts.summarize_runs "runs/sb3_ppo_beta0.1_seed*" "runs/sb3_ppo_beta0.3_seed*" "runs/sb3_ppo_beta1_seed*" --cost-limit 70 --plot
```

### Budget calibration

The budgets are meant to be about 40% / 70% / 100% of the fuel an unconstrained PPO agent
burns per episode. Without the cut-off an agent keeps firing after it has landed, so the
agents are trained and tested with it, on LunarLander without a fuel limit:

```
python -m scripts.sb3_ppo_reference --seed 0 --cutoff         # runs/sb3_ppo_cutoff_seed0/
python -m scripts.calibrate_budgets --agents "runs/sb3_ppo_cutoff_seed*" --cutoff
python -m scripts.calibrate_budgets --agents "runs/sb3_ppo_cutoff_seed*" --cutoff --wind 5 --mode sampled
```

- `--wind` is the wind level (level 10 = wind_power 10 and turbulence_power 1.0, the
  Nov 15 setting), `--mode` is `greedy` (default) or `sampled`.
- Without `--agents` and `--cutoff` it reproduces the Nov 15 calibration on
  `runs/sb3_ppo_seed*`.

It prints the mean fuel (95% CI over seeds), each budget as a fraction of it, the share of
episodes that would have run dry with that tank, and a suggested budget for each target.
Results are saved to `runs/budget_calibration_<algo>[_cutoff]_<mode>_wind<level>.json`.

### SAC with a throttle (stretch goal)

The stretch goal of the proposal is LunarLander with continuous actions, where the fuel is
proportional to the throttle, with SAC and a fixed penalty against SAC-Lagrangian.

`make_continuous_fuel_lander` in `fuel_lander/envs/continuous.py` is the fuel tank for it:

```python
from fuel_lander.envs.continuous import make_continuous_fuel_lander

env = make_continuous_fuel_lander(capacity=100, cutoff=True)  # action (main, side) in [-1, 1]
```

- Gymnasium fires the main engine for `main > 0` with 50% to 100% power and a side engine
  for `|side| > 0.5`, again with 50% to 100%. One frame of the main engine at power p costs
  p fuel units, a side engine 0.1 * p. Full power costs the same as the discrete actions.
- Both engines can fire in the same frame. An engine is switched off when the tank does not
  hold its fuel for the frame, the main engine is served first.
- Observation (fuel fraction appended), `cutoff` and the entries in `info` are the same as in
  `FuelWrapper`, so `FuelPenalty` and the evaluation code work on it unchanged. There is no
  shield for this env.

SAC and SAC-Lagrangian are written from scratch in `fuel_lander/agents/` (`sac.py`,
`sac_lagrangian.py`), following SB3's SAC:

```
python -m scripts.train_sac --seed 0 --capacity 100 --cutoff --wind 5
python -m scripts.train_sac --seed 0 --capacity 100 --cutoff --wind 5 --beta 0.3
python -m scripts.train_sac --seed 0 --capacity 100 --cutoff --wind 5 --lagrangian --cost-limit 70
```

- `--beta` trains on `r - beta * fuel_cost`, `--lagrangian` learns the multiplier for the
  budget `--cost-limit`. Every evaluation is without the penalty.
- SAC-Lagrangian has one more Q network for the fuel, and the actor minimizes
  `alpha * log pi - Q + lambda * Q_fuel`. Lambda follows dual ascent after every training
  episode with the fuel of that episode (`--lambda-lr`, default 0.0001).
- Hyperparameters are the RL Baselines3 Zoo ones for SAC on LunarLanderContinuous-v3, with
  a constant learning rate. The default is 300000 steps, with one gradient step per env
  step. That makes a run much slower than PPO per step, `--threads` sets the torch threads
  (default 2).
- "Greedy" in `eval.json` is the mean action of the policy, "sampled" a draw from it.
- Outputs are the same files as for `train_ppo`, in `runs/sac_tank100_cutoff_wind5_seed0/`
  or `runs/sac_lag_tank100_d70_cutoff_wind5_seed0/`.

Results at the main setting (tank 100, cut-off on, wind level 5, d = 70), 5 seeds, 500000
steps, sampled actions, mean +- 95% CI over seeds. "Over d" is the share of episodes that
burned more than 70:

| agent | success | fuel | over d | crash | steps to 70% |
|---|---|---|---|---|---|
| SAC | 90% +- 10% | 89.4 +- 2.7 | 99% +- 2% | 3% +- 5% | 0.21M +- 0.06M |
| SAC, beta 0.3 | 92% +- 5% | 82.6 +- 7.7 | 88% +- 30% | 2% +- 2% | 0.22M +- 0.09M |
| SAC, beta 1 | 91% +- 4% | 77.7 +- 2.9 | 82% +- 14% | 3% +- 3% | 0.13M +- 0.06M |
| SAC, beta 2 | 89% +- 6% | 74.1 +- 3.3 | 60% +- 18% | 3% +- 2% | 0.18M +- 0.06M |
| SAC-Lagrangian | 76% +- 27% | 72.7 +- 2.7 | 47% +- 11% | 9% +- 14% | 0.16M +- 0.09M (4 of 5 seeds) |

![SAC with a fixed penalty against SAC-Lagrangian](docs/figures/sac_comparison.png)

Test episodes during training (20 per evaluation), mean over the 5 seeds. The band is the
95% CI of SAC-Lagrangian, it is wide because of seed 3.

- A larger beta saves fuel and costs no success up to beta = 2: the fuel goes from 89 to 74
  at 89-92% success. No beta here brings the mean down to 70, with beta = 2 the agent still
  burns more than 70 in 60% of the episodes.
- SAC-Lagrangian works in 4 of the 5 seeds: 78-88% success on 71-75 fuel, and the training
  episodes of the last 100000 steps average 69-72, so lambda holds the training cost at the
  budget. Lambda ends at 1.8 to 2.7 in these seeds.
- Seed 3 lands only 38% of the time. It learned slowly, its fuel stayed above 70, and lambda
  kept rising (3.25 at the end) before the agent could land reliably. Plain SAC is weakest
  on this seed as well (77%).
- Against beta = 2 the learned lambda is not better. The fuel differs by less than the CIs
  (72.7 against 74.1) and the success is lower (76% against 89%, 85% without seed 3). What
  it saves is the sweep: beta = 2 is about where lambda ends up.
- This is different from PPO (`docs/lagrangian.md`). There a penalty fixed at 2 needed 2.2M
  steps to reach 70% success, and 2 of 5 seeds did not get there in 3M steps. SAC with
  beta = 2 learns as fast as without a penalty.
- Sampled and greedy actions give the same here, within 3 points of success and 1 fuel unit
  in every row. For PPO the greedy policy burns much more.
- The step size of lambda was picked on single runs of 300000 steps: with 0.00003 lambda was
  still rising at the end (0.8, 84 fuel), with 0.0003 it rose before the agent could land
  (41% success).
- With 4 runs at a time and 5 threads each, a run of 500000 steps took about 85 minutes for
  SAC and 110 for SAC-Lagrangian.

```
# seeds 0-4; add --beta 0.3, --beta 1, --beta 2 or --lagrangian
python -m scripts.train_sac --seed 0 --capacity 100 --cutoff --wind 5 --cost-limit 70 --total-steps 500000 --threads 5
python -m scripts.summarize_runs "runs/sac_tank100_beta2_cutoff_wind5_seed*" "runs/sac_lag_tank100_d70_cutoff_wind5_seed*" --cost-limit 70
```

## Demo

All trained agents land side by side on the same episode (same terrain, start and wind):

```
python -m scripts.demo                                      # settings panel first
python -m scripts.demo --wind 10 --tank 80 --run            # start flying at once
python -m scripts.demo --tour                               # tour of the scenarios
python -m scripts.demo --gif runs/demo.gif --episodes 2     # no window, writes a GIF
```

It loads the models in `models/`, eight agents in two rows: PPO, PPO + shield, SB3 PPO with
a fixed penalty (beta 1), SAC, and below them PPO-Lagrangian, PPO-Lagrangian + shield, SB3
DQN with a fixed penalty (beta 0.1, best checkpoint) and SAC-Lagrangian. DQN always takes
its greedy action: its "sampled" actions are random exploration moves, not a policy. The
betas shown are `PENALTY_BETA_PPO` and `PENALTY_BETA_DQN` in `scripts/demo.py`. The window
opens with a settings panel that is used with the mouse:

| setting | choices |
|---|---|
| wind level | 0, 5, 10, 15, 20 |
| tank size | 70, 80, 90, 100, 120, 150 |
| actions | sampled or greedy |
| sensor noise | off or on (std 0.05) |
| number of episodes | 1 to 50 |
| seed of the first episode | terrain and start, every further episode adds 1 |
| training seed of the models | 0 to 4 |

**Run** flies that many episodes and comes back to the panel. The **Settings** button in
the bottom bar comes back earlier. The command line options fill in the panel. `--tour`
flies one episode in each of seven scenarios (main setting, smaller tank, smaller
tank with greedy actions, wind 10, wind 15, sensor noise, no wind with a bigger tank),
again and again.

Each panel shows the fuel left, when the shield overrides the agent and how the episode
ended. The budget d = 70 and the engine cut-off are not settings: the budget is part of the
trained models and the cut-off is always on.

The demo is used with the mouse only, there are no keys. Closing the window ends it.

Good things to show: tank 80 with greedy actions (the agents without a shield run dry), and
wind 15 (everybody struggles, with fuel to spare).

## Trained models

`models/` has the final models of the main setting (tank 100, cut-off on, wind level 5,
d = 70), 5 seeds each, so the grid and the demo can use them without training again:

| directory | agent | steps |
|---|---|---|
| `ppo_tank100_cutoff_wind5_seed*` | PPO | 3M |
| `ppo_tank100_shield_cutoff_wind5_seed*` | PPO, trained with the shield | 3M |
| `ppo_lag_tank100_d70_cutoff_wind5_seed*` | PPO-Lagrangian | 3M |
| `ppo_lag_tank100_d70_shield_cutoff_wind5_seed*` | PPO-Lagrangian, trained with the shield | 3M |
| `ppo_tank100_cutoff_rwind0-5to15_wind5_seed*` | PPO, trained with random wind | 3M |
| `ppo_lag_tank100_d70_cutoff_rwind0-5to15_wind5_seed*` | PPO-Lagrangian, trained with random wind | 3M |
| `ppo_lag_tank100_d70_fixed1_...`, `fixed2_...`, `fixed3_...` | PPO with lambda fixed at 1, 2, 3 | 3M |
| `ppo_tank100_nofuelobs_...`, `ppo_lag_tank100_d70_nofuelobs_...` | PPO and PPO-Lagrangian without the fuel in the observation | 3M |
| `sac_tank100_cutoff_wind5_seed*` | SAC | 500k |
| `sac_tank100_beta0.3_...`, `beta1_...`, `beta2_...` | SAC with a fixed penalty | 500k |
| `sac_lag_tank100_d70_cutoff_wind5_seed*` | SAC-Lagrangian | 500k |
| `sb3_ppo_beta0.1_tank100_cutoff_wind5_seed*`, `beta0.3`, `beta1`, `beta2` | SB3 PPO with a fixed penalty | 3M |
| `sb3_dqn_beta0.1_tank100_cutoff_wind5_seed*`, `beta0.3`, `beta1` | SB3 DQN with a fixed penalty, best checkpoint | 1M |

Each directory is a copy of the run directory: `model.pt` (`model.zip` for SB3 PPO,
`best_model.zip` for SB3 DQN), `eval.json`, `evaluations.csv` and `progress.csv`. Loading a
model:

```python
import torch

from fuel_lander.agents.ppo import load_actor_critic
from fuel_lander.agents.sac import load_actor

# PPO and PPO-Lagrangian, obs from make_fuel_lander or make_shielded_lander
net = load_actor_critic("models/ppo_lag_tank100_d70_cutoff_wind5_seed0/model.pt")
with torch.no_grad():
    dist = net.dist(torch.as_tensor(obs, dtype=torch.float32))
action = int(dist.sample())  # greedy: int(dist.logits.argmax())

# SAC and SAC-Lagrangian, obs from make_continuous_fuel_lander
actor = load_actor("models/sac_lag_tank100_d70_cutoff_wind5_seed0/model.pt")
with torch.no_grad():
    action = actor.sample(torch.as_tensor(obs, dtype=torch.float32))[0].numpy()
    # greedy: actor.mean_action(...).numpy()

# SB3 baselines, obs from make_fuel_lander
from stable_baselines3 import DQN, PPO

model = PPO.load("models/sb3_ppo_beta1_tank100_cutoff_wind5_seed0/model.zip", device="cpu")
dqn = DQN.load("models/sb3_dqn_beta0.1_tank100_cutoff_wind5_seed0/best_model.zip", device="cpu")
action, _ = model.predict(obs, deterministic=False)  # greedy: deterministic=True
```

- All of them were trained with the fuel fraction in the observation (9 numbers), except
  the `_nofuelobs` ones (8 numbers). Build the env of those with `observe_fuel=False`.
- The `_shield` models were trained and tested with the shield around the env, their
  `eval.json` is with the shield on.
- `summarize_runs` and `evaluate_shield` take these directories like run directories, for
  example `python -m scripts.summarize_runs "models/ppo_lag_tank100_d70_cutoff_wind5_seed*" --cost-limit 70`.

To test saved PPO models again on other episodes than the 100 of their `eval.json`:

```
python -m scripts.evaluate_models "models/ppo_lag_tank100_d70_cutoff_wind5_seed*" --episodes 1000 --seed 30000
```

Every agent is tested in the setting it was trained in (tank, cut-off, wind, shield and
observation are read from its `eval.json`), with sampled and with greedy actions. 1000
episodes from seed 30000 are the defaults, one agent takes about a minute. The script prints
the mean +- 95% CI over the agents and writes the rest to `runs/model_eval.json`.

## Evaluation

Shared code is in `fuel_lander/evaluation/`. Evaluation always runs on the env without
reward shaping, so returns are comparable across methods.

`episodes.run_episodes` gives per-episode `return`, `length`, `fuel`, `success` (at rest on
the pad), `landed` (at rest anywhere), `crash` (ended without coming to rest) and
`dry_crash` (a crash after the empty tank blocked an engine, the out-of-fuel crash).
`summarize(stats, cost_limit=d)` turns them into rates and adds `violation_rate`, the share
of episodes that burned more than d. The constraint is on the mean fuel, so report the
mean fuel against d next to the violation rate.

`episodes.evaluate` runs a policy twice, sampled and greedy, on the same initial states,
and keeps the per-episode fuel so violation rates for other budgets can be computed later:

```python
from fuel_lander.evaluation.episodes import evaluate, sb3_act

results = evaluate(
    sb3_act(model), lambda: make_fuel_lander(capacity=260), 100, seed=10_000, cost_limit=70
)  # {"sampled": {...}, "greedy": {...}}
```

For SB3 DQN "sampled" means epsilon-greedy with the final exploration rate, so for DQN the
greedy result is the main one.

During SB3 training, `callbacks.ProgressLogger` writes `progress.csv` (same columns as the
from-scratch PPO logs, including `mean_cost`) and `callbacks.EvalLogger` tests the policy
every `eval_every` steps on its own seeds, writes `evaluations.csv` and keeps the best model.
`stats.steps_to_success` reads the first step at which the success rate reaches 70%, the
sample-efficiency metric. `periodic.PeriodicEval` writes the same `evaluations.csv` for the
from-scratch agents, it is passed to `PPO.learn` as the `callback`. Our PPO only changes
the policy between rollouts, so its rows are up to one rollout (16384 steps with 16 envs)
later than the multiples of `eval_every`. Every evaluation flies the same 20 episodes
(seeds 20000 to 20019). For our PPO agents these 20 are harder than most, so the curves are
below the final tables (`docs/lagrangian.md`).

To compare groups of runs (mean +- 95% CI over seeds, `label=` is optional):

```
python -m scripts.summarize_runs "runs/sb3_ppo_beta0.3_seed*" "lag d70=runs/ppo_lag_tank260_d70_seed*" --cost-limit 70 --mode sampled --plot
```

It reads `eval.json` (sampled / greedy sections, or an older single summary, which counts as
greedy) and `evaluations.csv` where it exists, and writes `runs/summary.json` and, with
`--plot`, `runs/summary_curves.png`. Metrics a run does not have are shown as `-`.

Generalization grid: every model in `models/` on tanks 80 / 100 / 120 x wind levels 0-20,
100 episodes per cell (about 25 minutes on 11 cores; finished models are skipped on a rerun):

```
python -m scripts.generalization_grid               # writes runs/grid/ and docs/figures/grid_*.png
python -m scripts.generalization_grid --plot-only   # only redraw the heat maps
```

How the episodes end, and what the flights look like. Both fly the models in `models/` on
the test episodes of the grid, a few minutes each:

```
python -m scripts.failure_modes        # runs/failure_modes.json and docs/figures/failure_modes.png
python -m scripts.plot_trajectories    # docs/figures/trajectories.png and thrust.png
```

`fuel_lander/evaluation/flights.py` flies an episode and keeps every step (position, fuel
burned, fuel left, shield overrides). An episode ends in one of six ways: landed on the
pad, landed next to it, crash with an empty tank, crash with fuel left, left the screen, or
time out. The first is `success` and the third `dry_crash` of `run_episodes`.

Results so far (baselines, budget calibration, penalty sweep, generalization grid) are in
`docs/results.md`.
The from-scratch agents in the setting of the main comparison (PPO and PPO-Lagrangian with
and without the shield on tanks of 100 and 80, the shield margin, the learned lambda against
a fixed one, the step size and PID update of lambda, the budget d, the agents without the
fuel in the observation) are in `docs/lagrangian.md`.
How the failed episodes end (empty tank or hard landing), the flight paths and the engine
use against the height are in `docs/failure_modes.md`.
