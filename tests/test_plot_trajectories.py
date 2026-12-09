import numpy as np
import pytest

from scripts import plot_trajectories as pt


def fake_flight(outcome="on_pad", burn=0.5, on_ground=0):
    """A straight descent, one step in the middle of every height bin from the top down.

    The last on_ground steps have a leg on the ground.
    """
    height = (pt.HEIGHT_BINS[:-1] + 0.25)[::-1]
    steps = len(height)
    legs = np.zeros(steps, dtype=bool)
    if on_ground:
        legs[-on_ground:] = True
    return {
        "x": np.zeros(steps + 1),
        "y": np.append(height, 0.0) / pt.HEIGHT_SCALE,
        "legs": legs,
        "burn": np.full(steps, burn),
        "fuel_left": 100 - burn * np.arange(steps + 1),
        "override": np.zeros(steps, dtype=bool),
        "outcome": outcome,
        "fuel": burn * steps,
    }


def test_height_profile():
    flights = [fake_flight(burn=0.2), fake_flight(burn=0.6)]
    assert pt.height_profile(flights, "burn", min_steps=1) == pytest.approx(0.4)
    # the fuel left is the one before the step, so the top bin still has the full tank
    fuel_left = pt.height_profile(flights, "fuel_left", min_steps=1)
    assert fuel_left[-1] == pytest.approx(100) and np.all(np.diff(fuel_left) > 0)
    # two steps per bin are not enough by default
    assert np.isnan(pt.height_profile(flights, "burn")).all()


def test_steps_on_the_ground_are_left_out():
    profile = pt.height_profile([fake_flight(on_ground=2)], "burn", min_steps=1)
    assert np.isnan(profile[:2]).all() and not np.isnan(profile[2:]).any()


def test_fly_agent_flies_every_seed():
    flights = pt.fly_agent("ppo_tank100_cutoff_wind5", 80, n_episodes=2)
    assert sorted(flights) == [0, 1, 2, 3, 4]
    assert all(len(runs) == 2 for runs in flights.values())
    # the tank of 80, not the one of the training
    assert flights[0][0]["fuel_left"][0] == 80


def test_figures_are_written(tmp_path):
    flights = {}
    for _, agent, *_ in pt.AGENTS:
        for tank in pt.TANKS:
            flights[(agent, tank)] = {
                seed: [fake_flight("on_pad", 0.3 + 0.1 * seed), fake_flight("dry_crash", 0.5)] * 12
                for seed in range(3)
            }
    paths = pt.plot_paths(flights, tmp_path / "paths.png", n_paths=5)
    thrust = pt.plot_thrust(flights, tmp_path / "thrust.png")
    assert paths.exists() and paths.stat().st_size > 10_000
    assert thrust.exists() and thrust.stat().st_size > 10_000


def test_printed_profiles(capsys):
    flights = {}
    for _, agent, *_ in pt.AGENTS:
        for tank in pt.TANKS:
            flights[(agent, tank)] = {
                seed: [fake_flight(burn=0.5)] * 20 + [fake_flight(burn=0.7)] * 20
                for seed in range(2)
            }
    # a shield that changed every second step of one agent on one tank
    shielded = fake_flight(burn=0.6)
    shielded["override"][::2] = True
    flights[(pt.AGENTS[1][1], 80)] = {0: [shielded] * 20, 1: [shielded] * 20}

    mean, half = pt.seed_mean(flights[(pt.AGENTS[0][1], 100)], "burn")
    assert mean == pytest.approx(0.6) and half == pytest.approx(0.0)

    pt.print_profiles(flights)
    lines = capsys.readouterr().out.splitlines()
    # a burn and a fuel-left row for every agent and tank
    assert sum(" burn " in line for line in lines) == len(pt.AGENTS) * len(pt.TANKS)
    assert sum(" left " in line for line in lines) == len(pt.AGENTS) * len(pt.TANKS)
    share = shielded["override"].mean()
    assert f"{pt.AGENTS[1][0]}, tank 80: {share:.1%}" in lines
    # the agents without a shield are not listed
    assert sum("tank" in line and "%" in line for line in lines) == 1
