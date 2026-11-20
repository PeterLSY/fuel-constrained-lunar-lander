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

Return, fuel and lambda during training:

```
python -m scripts.plot_lagrangian "runs/ppo_lag_d120_seed*" --cost-limit 120
```

SB3 DQN baseline on the original `LunarLander-v3` (rl-baselines3-zoo hyperparameters),
written to `runs/sb3_dqn_seed<seed>/` in the same format:

```
python -m scripts.sb3_dqn_baseline --seed 0 --total-steps 500000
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

TODO

## Demo

TODO
