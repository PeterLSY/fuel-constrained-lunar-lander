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
    envs/          fuel wrapper, wind settings, shield
    agents/        from-scratch PPO and PPO-Lagrangian
    evaluation/    evaluation loop, logging, plots
scripts/           training / evaluation entry points (added as we go)
tests/             unit tests
docs/              results so far and the checks behind the environment settings
```

Training outputs (models, logs, videos) go in `runs/`, which is not tracked.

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
- Run directories are named after the settings, for example
  `runs/ppo_lag_tank100_d70_cutoff_wind5_seed0/` or `runs/ppo_tank100_shield_cutoff_wind5_seed0/`.
- Both scripts test the policy about every `--eval-every` steps (default 50000, 20 sampled
  episodes) and write `evaluations.csv`, like the SB3 scripts. `eval.json` has the same
  sampled / greedy sections, so `summarize_runs` reads our runs and the baselines in the
  same way.

Return, fuel and lambda during training:

```
python -m scripts.plot_lagrangian "runs/ppo_lag_tank260_d120_seed*" --cost-limit 120
```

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
later than the multiples of `eval_every`.

To compare groups of runs (mean +- 95% CI over seeds, `label=` is optional):

```
python -m scripts.summarize_runs "runs/sb3_ppo_beta0.3_seed*" "lag d70=runs/ppo_lag_tank260_d70_seed*" --cost-limit 70 --mode sampled --plot
```

It reads `eval.json` (sampled / greedy sections, or an older single summary, which counts as
greedy) and `evaluations.csv` where it exists, and writes `runs/summary.json` and, with
`--plot`, `runs/summary_curves.png`. Metrics a run does not have are shown as `-`.

Results so far (baselines, budget calibration, penalty sweep) are in `docs/results.md`.
The from-scratch agents in the setting of the main comparison (PPO and PPO-Lagrangian with
and without the shield on tanks of 100 and 80, the shield margin, the learned lambda against
a fixed one, the step size and PID update of lambda, the budget d) are in
`docs/lagrangian.md`.
