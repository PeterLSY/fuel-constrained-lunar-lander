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

### Shield

`FuelShield` in `fuel_lander/envs/shield.py` is a wrapper on top of `FuelWrapper`, so it works
with every agent that takes a `make_env` function:

```python
from fuel_lander.envs.shield import make_shielded_lander

env = make_shielded_lander(capacity=120)  # same 9-D observation, same reward
agent = PPOLagrangian(lambda: make_shielded_lander(capacity=260), cost_limit=120)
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

To test it on trained agents (nothing is trained, the shield is only added at test time):

```
python -m scripts.evaluate_shield "runs/ppo_tank260_seed*" --capacities 100 120 160 260
```

Three plain PPO agents trained with a 260 tank (1M steps), which burn the whole tank, flown
with smaller tanks (100 sampled episodes each, no wind, default shield settings):

| tank | success without | success with shield | crash without | crash with shield |
|---|---|---|---|---|
| 100 | 0% | 56% | 100% | 34% |
| 120 | 0% | 73% | 100% | 14% |
| 160 | 36% | 96% | 64% | 2% |
| 260 | 98% | 99% | 0% | 0% |

Limits of v1: the shield only controls the vertical speed. It does not steer to the pad or
keep the lander upright, and it measures height from the pad, not from the terrain next to
it. The braking plan takes about 65 units from the starting height, so with a tank of
about 80 or less the shield is active from the first step.

## Layout

```
fuel_lander/
    envs/          fuel wrapper, wind settings, shield
    agents/        from-scratch PPO and PPO-Lagrangian
    evaluation/    evaluation loop, logging, plots
scripts/           training / evaluation entry points (added as we go)
tests/             unit tests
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

- `--capacity` is the tank (hard limit) and `--cost-limit` is the budget d for the expected
  fuel per episode. They are separate settings. With capacity equal to d the constraint can
  never be violated and lambda stays at 0.
- `--lambda-lr` is the dual ascent step size (default 0.001). `--lambda-lr 0 --lambda-init 0.3`
  keeps lambda fixed, which works like a fixed penalty.
- The final policy is evaluated twice, with sampled and with greedy actions. The constraint
  is learned for the sampled policy, the greedy one burns more fuel.
- For plain PPO `--cost-limit` is optional and only used to report the violation rate.
- `--shield` puts the fuel-reserve shield around the env (`--shield-margin`, default 0.2),
  for training and for every evaluation. The agent learns from the action it sampled, so
  for PPO the shield is part of the environment.
- Both scripts test the policy about every `--eval-every` steps (default 50000, 20 sampled
  episodes) and write `evaluations.csv`, like the SB3 scripts. `eval.json` has the same
  sampled / greedy sections, so `summarize_runs` reads our runs and the baselines in the
  same way.

Return, fuel and lambda during training:

```
python -m scripts.plot_lagrangian "runs/ppo_lag_d120_seed*" --cost-limit 120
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
- The penalty is used for training only. Evaluation runs on the plain tank env and
  `progress.csv` logs the return without the penalty, so returns are comparable across
  beta values and with PPO-Lagrangian.
- `eval.json` has the final model (sampled and greedy) and, under `best`, the best
  checkpoint found during training. DQN's best checkpoint is picked with greedy actions.
- Fixed-lambda PPO-Lagrangian (`--lambda-lr 0 --lambda-init 0.3`) is a cross-check for
  beta = 0.3 with our own PPO.

Compare the sweep (add `--model best` for the best checkpoints):

```
python -m scripts.summarize_runs "runs/sb3_ppo_beta0.1_seed*" "runs/sb3_ppo_beta0.3_seed*" "runs/sb3_ppo_beta1_seed*" --cost-limit 70 --plot
```

### Budget calibration

The budgets are meant to be about 40% / 70% / 100% of the fuel an unconstrained PPO agent
burns per episode. After training a few `sb3_ppo_reference` seeds, check them with:

```
python -m scripts.calibrate_budgets                   # PPO, no wind
python -m scripts.calibrate_budgets --wind-power 10   # same agents under wind
```

It prints the mean fuel (95% CI over seeds), each budget as a fraction of it, the share of
episodes that would have run dry with that tank, and a suggested budget for each target.
Results are saved to `runs/budget_calibration_<algo>.json`.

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
python -m scripts.summarize_runs "runs/sb3_ppo_beta0.3_seed*" "lag d70=runs/ppo_lag_d70_seed*" --cost-limit 70 --mode sampled --plot
```

It reads `eval.json` (sampled / greedy sections, or an older single summary, which counts as
greedy) and `evaluations.csv` where it exists, and writes `runs/summary.json` and, with
`--plot`, `runs/summary_curves.png`. Metrics a run does not have are shown as `-`.

Results so far (baselines, budget calibration, penalty sweep) are in `docs/results.md`.
