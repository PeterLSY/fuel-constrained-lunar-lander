import json

import numpy as np
import pytest
import torch

from fuel_lander.envs.fuel import MAIN_ENGINE, NOOP, make_fuel_lander
from fuel_lander.envs.wind import wind_kwargs
from fuel_lander.evaluation.episodes import run_episodes
from fuel_lander.evaluation.flights import OUTCOMES, fly, fly_episodes, outcome_shares
from scripts import failure_modes as fm
from scripts.generalization_grid import load_model, make_env

MODEL = "models/ppo_tank100_cutoff_wind5_seed0"


def test_a_flight_keeps_every_step():
    env = make_fuel_lander(capacity=100, cutoff=True)
    flight = fly(lambda obs: NOOP, env, seed=3)
    steps = len(flight["burn"])
    assert len(flight["x"]) == len(flight["y"]) == len(flight["fuel_left"]) == steps + 1
    assert len(flight["legs"]) == len(flight["override"]) == steps
    # it starts above the pad with a full tank and never fires
    assert flight["y"][0] > 1 and flight["fuel_left"][0] == 100
    assert flight["fuel"] == 0 and flight["burn"].sum() == 0
    assert flight["outcome"] in ("ground_crash", "left_screen")
    # free fall from 9 m on the moon of the env: far too fast for a landing
    assert flight["touch_speed"] > 8


def test_an_empty_tank_makes_it_a_dry_crash():
    env = make_fuel_lander(capacity=5)
    flight = fly(lambda obs: MAIN_ENGINE, env, seed=3)
    assert flight["outcome"] == "dry_crash"
    assert flight["fuel"] == 5 and flight["fuel_left"][-1] == 0
    assert flight["burn"].sum() == pytest.approx(flight["fuel"])
    # the fuel left goes down by what every step burned
    assert np.diff(flight["fuel_left"]) == pytest.approx(-flight["burn"])


def test_the_step_limit_is_a_time_out():
    env = make_fuel_lander(capacity=100, max_episode_steps=5)
    assert fly(lambda obs: NOOP, env, seed=0)["outcome"] == "time_out"


def test_same_episodes_as_run_episodes():
    """Outcomes and fuel agree with the totals of run_episodes and with eval.json."""
    act, kind, margin, observe_fuel = load_model(MODEL)

    def env():
        return make_fuel_lander(100, cutoff=True, **wind_kwargs(5))

    torch.manual_seed(10_000)
    flights = fly_episodes(act, env(), 6, 10_000)
    torch.manual_seed(10_000)
    stats = run_episodes(act, env(), 6, 10_000)

    outcomes = [flight["outcome"] for flight in flights]
    assert [o == "on_pad" for o in outcomes] == list(stats["success"])
    assert [o in ("on_pad", "off_pad") for o in outcomes] == list(stats["landed"])
    assert [o == "dry_crash" for o in outcomes] == list(stats["dry_crash"])
    assert [flight["fuel"] for flight in flights] == pytest.approx(stats["fuel"])

    with open(f"{MODEL}/eval.json") as f:
        saved = json.load(f)["sampled"]["episodes"]
    assert [o == "on_pad" for o in outcomes] == saved["success"][:6]

    shares = outcome_shares(flights)
    assert tuple(shares) == OUTCOMES and sum(shares.values()) == pytest.approx(1)


def test_shield_overrides_are_recorded():
    act, kind, _, observe_fuel = load_model(MODEL)
    # a tank this small has the shield at work from the start
    env = make_env(kind, 40, 5, shield_margin=0.1)
    torch.manual_seed(0)
    flight = fly(act, env, seed=10_000)
    assert flight["override"].any()


def fake_result(agent, seed, on_pad):
    cell = {name: 0.0 for name in OUTCOMES}
    cell.update(on_pad=on_pad, dry_crash=1 - on_pad, mean_fuel=80.0)
    # 20 episodes, the landings come down at 2 m/s and the crashes at 4
    landed = round(20 * on_pad)
    cell["episodes"] = {
        "outcome": ["on_pad"] * landed + ["dry_crash"] * (20 - landed),
        "touch_speed": [2.0] * landed + [4.0] * (20 - landed),
        "touch_tilt": [5.0] * 20,
        "shield_steps": [0] * 20,
    }
    cells = {fm.cell_key(tank, wind): dict(cell) for _, tank, wind in fm.SETTINGS}
    return {"model": f"{agent}_seed{seed}", "agent": agent, "cells": cells}


def test_summary_table_and_figure(tmp_path, capsys):
    agent = fm.MAIN_AGENTS[0][1]
    summary = fm.summarize([fake_result(agent, 0, 0.5), fake_result(agent, 1, 0.9)])
    cell = summary[agent]["cells"]["tank80_wind5"]
    assert summary[agent]["seeds"] == 2
    assert cell["on_pad"] == pytest.approx(0.7) and cell["dry_crash"] == pytest.approx(0.3)

    # 28 landings and 12 crashes over the two seeds, no crash with fuel left
    assert cell["touchdown"]["on_pad"] == {"episodes": 28, "speed": 2.0, "tilt": 5.0}
    assert cell["touchdown"]["dry_crash"]["speed"] == 4.0
    assert "ground_crash" not in cell["touchdown"]

    fm.print_tables(summary)
    printed = capsys.readouterr().out
    assert "| PPO | 70% | 0% | 30% | 0% | 0% | 0% |" in printed
    assert "| PPO | 2.0 m/s, 5 deg (28) | 4.0 m/s, 5 deg (12) | - |" in printed

    out = fm.plot_outcomes(summary, tmp_path / "f.png")
    assert out.exists() and out.stat().st_size > 10_000
    # a figure without any agent is not written
    assert fm.plot_outcomes({}, tmp_path / "x.png") is None


def test_shield_split():
    run = {
        "outcome": ["ground_crash"] * 4 + ["on_pad"] * 2,
        "touch_tilt": [50.0, 60.0, 5.0, 40.0, 3.0, 3.0],
        "shield_steps": [30, 12, 0, 10, 0, 25],
    }
    split = fm.shield_split([run, run])
    assert split["taken_over"] == {"episodes": 6, "tilt": 50.0}
    assert split["other"] == {"episodes": 2, "tilt": 5.0}
    # an agent without a shield has no split
    assert fm.shield_split([{**run, "shield_steps": [0] * 6}]) is None
    # a shield that only acted in the landings: no crash on either side
    run["outcome"] = ["on_pad"] * 6
    assert fm.shield_split([run])["taken_over"] == {"episodes": 0, "tilt": None}


def test_main_flies_and_plots(tmp_path):
    args = ["--models", MODEL, "--episodes", "2", "--workers", "1",
            "--out", str(tmp_path / "f.json"), "--figure", str(tmp_path / "f.png")]  # fmt: skip
    summary = fm.main(args)
    cells = summary["ppo_tank100_cutoff_wind5"]["cells"]
    assert set(cells) == {"tank100_wind5", "tank80_wind5", "tank100_wind15"}
    assert sum(cells["tank80_wind5"][name] for name in OUTCOMES) == pytest.approx(1)
    assert (tmp_path / "f.png").exists()

    # the saved result is enough for the table and the figure
    assert fm.main([*args, "--plot-only"]) == summary
