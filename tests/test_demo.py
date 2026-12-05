import os

import numpy as np
import pytest
from PIL import Image

from fuel_lander.envs.fuel import make_fuel_lander
from scripts import demo
from scripts.demo import AGENTS, Demo, outcome

MODELS = "models"


@pytest.fixture
def show():
    d = Demo(MODELS, tank=100, wind=5, seed=0, scale=0.5)
    yield d
    d.close()


def test_every_agent_has_a_model():
    for _, prefix, _, _ in AGENTS:
        for seed in range(demo.MODEL_SEEDS):
            assert os.path.exists(f"{MODELS}/{prefix}_seed{seed}/model.pt")


def test_all_panels_fly_the_same_episode(show):
    assert [p.label for p in show.panels] == [a[0] for a in AGENTS]
    assert not show.missing
    # same terrain and the same start for everybody
    starts = [p.env.unwrapped.lander.position.x for p in show.panels]
    heights = [p.env.unwrapped.helipad_y for p in show.panels]
    assert max(starts) - min(starts) < 1e-6
    assert len(set(heights)) == 1
    assert all(p.env.unwrapped.wind_power == 5 for p in show.panels)
    assert all(p.env.get_wrapper_attr("cutoff") for p in show.panels)


def test_frame_has_all_panels_and_the_status_line(show):
    for _ in range(30):
        show.step()
    frame = show.frame()
    assert frame.shape == (2 * 200 + demo.BAR_HEIGHT, 3 * 300, 3)
    assert frame.dtype == np.uint8
    assert all(p.fuel_left < 100 for p in show.panels)  # they are burning fuel
    assert "wind 5" in show.status_line() and "tank 100" in show.status_line()


def test_episode_runs_to_the_end_and_replays_the_same(show):
    def fly():
        while not show.all_done:
            show.step()
        return [(p.status, p.steps, round(p.fuel_left, 3)) for p in show.panels]

    first = fly()
    assert all(status != demo.FLYING for status, _, _ in first)
    show.restart()
    assert not show.all_done
    assert fly() == first


def test_changing_wind_and_tank(show):
    show.change(wind=+1)
    assert show.wind == 10 and all(p.env.unwrapped.wind_power == 10 for p in show.panels)
    show.change(tank=-1)
    assert show.tank == 90 and all(p.tank == 90 for p in show.panels)
    for _ in range(10):
        show.change(wind=+1, tank=+1)  # stops at the ends of the lists
    assert show.wind == demo.WIND_LEVELS[-1] and show.tank == demo.TANKS[-1]
    for _ in range(10):
        show.change(wind=-1)
    assert show.wind == 0
    show.step()


def test_greedy_noise_and_other_model_seed():
    d = Demo(MODELS, tank=80, wind=0, seed=2, model_seed=3, greedy=True, noise=True, scale=0.5)
    for _ in range(20):
        d.step()
    assert "greedy" in d.status_line() and "noise on" in d.status_line()
    assert "model seed 3" in d.status_line()
    d.close()


def test_outcome_texts():
    env = make_fuel_lander(capacity=100)
    env.reset(seed=0)
    assert outcome(env, terminated=False, ran_dry=False) == demo.TIME_OUT
    # still moving when the episode ended: a crash
    assert outcome(env, terminated=True, ran_dry=False) == demo.CRASHED
    assert outcome(env, terminated=True, ran_dry=True) == demo.DRY_CRASH
    body = env.unwrapped.lander
    body.awake = False
    assert outcome(env, terminated=True, ran_dry=True) == demo.ON_PAD
    body.position = (body.position.x + 6.0, body.position.y)
    body.awake = False
    assert outcome(env, terminated=True, ran_dry=False) == demo.OFF_PAD


def test_missing_models_are_reported(tmp_path):
    with pytest.raises(SystemExit):
        Demo(tmp_path, tank=100, wind=5, seed=0)


def test_gif(tmp_path, show, monkeypatch):
    monkeypatch.setattr(demo, "HOLD_FRAMES", 8)
    path = tmp_path / "out" / "demo.gif"
    demo.save_gif(show, path, episodes=1, every=10)
    image = Image.open(path)
    assert image.size == (900, 400 + demo.BAR_HEIGHT)
    assert image.n_frames > 5
    assert show.seed == 1  # ready for the next episode


def test_window_loop(show, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    demo.run_window(show, fps=1000, max_frames=5)
    assert all(p.steps == 5 for p in show.panels)
