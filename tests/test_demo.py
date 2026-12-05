import os

import numpy as np
import pytest
from PIL import Image

from fuel_lander.envs.fuel import make_fuel_lander
from scripts import demo
from scripts.demo import AGENTS, App, Demo, Settings, outcome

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


def test_keys_change_the_scenario(show):
    assert demo.handle_key(show, "right") is None
    assert show.wind == 10
    demo.handle_key(show, "left")
    demo.handle_key(show, "left")
    assert show.wind == 0
    demo.handle_key(show, "down")
    assert show.tank == 90
    demo.handle_key(show, "up")
    demo.handle_key(show, "up")
    assert show.tank == 120
    demo.handle_key(show, "n")
    assert show.seed == 1
    demo.handle_key(show, "g")
    demo.handle_key(show, "s")
    assert show.greedy and show.noise
    demo.handle_key(show, "m")
    assert show.model_seed == 1
    assert "wind 0" in show.status_line() and "tank 120" in show.status_line()
    assert demo.handle_key(show, "space") == "pause"
    assert demo.handle_key(show, "q") == "quit"
    assert demo.handle_key(show, "escape") == "quit"
    assert demo.handle_key(show, "x") is None


def test_tour_goes_through_the_scenarios(show):
    assert show.tour is None
    show.start_tour()
    seen = []
    for _ in range(len(demo.TOUR) + 1):
        seen.append((show.wind, show.tank, show.greedy, show.noise))
        assert f"tour {show.tour + 1}/{len(demo.TOUR)}" in show.status_line()
        show.next_episode()
    assert seen[:-1] == [scene[:4] for scene in demo.TOUR]
    assert seen[-1] == seen[0]  # and around again
    assert len(set(seen)) > 4
    assert show.seed == len(demo.TOUR) + 1  # a new episode every time
    assert all(p.env.unwrapped.wind_power == show.wind for p in show.panels if show.wind)


def test_scenario_keys_leave_the_tour(show):
    show.start_tour(2)
    demo.handle_key(show, "n")
    assert show.tour == 3  # n goes on with the tour
    demo.handle_key(show, "right")
    assert show.tour is None and show.wind == 15
    show.next_episode()
    assert (show.wind, show.tank) == (15, 100)  # stays where the viewer put it
    demo.handle_key(show, "t")
    assert show.tour == 0
    demo.handle_key(show, "t")
    assert show.tour is None


def press(app, action, value=None):
    """Click the button of the settings panel that has this action and value."""
    for rect, name, button_value in app.panel.buttons:
        if (name, button_value) == (action, value):
            app.click(rect[0] + 2, rect[1] + 2)
            return
    raise AssertionError(f"no button {action} {value}")


def fly_episode(app):
    """Advance time until the current episode is over and its hold time has passed."""
    seed = app.demo.seed
    for _ in range(3000):
        app.tick()
        if app.mode == "settings" or app.demo.seed != seed:
            return
    raise AssertionError("episode did not end")


def test_app_opens_with_the_settings_panel(show):
    app = App(show)
    assert app.mode == "settings"
    frame = app.frame()
    assert frame.shape == show.frame().shape
    actions = {name for _, name, _ in app.panel.buttons}
    assert actions == {
        "wind",
        "tank",
        "greedy",
        "noise",
        "episodes",
        "seed",
        "model_seed",
        "run",
    }
    # nothing flies while the panel is up
    app.tick()
    assert all(p.steps == 0 for p in show.panels)


def test_panel_clicks_change_the_settings(show):
    app = App(show, Settings())
    press(app, "wind", 15)
    press(app, "tank", 80)
    press(app, "greedy", True)
    press(app, "noise", True)
    for _ in range(4):
        press(app, "episodes", +1)
    for _ in range(11):
        press(app, "seed", +1)
    press(app, "model_seed", 2)
    assert app.settings == Settings(
        wind=15, tank=80, greedy=True, noise=True, episodes=7, seed=11, model_seed=2
    )
    app.frame()  # drawn again with the new choices

    # limits: at least one episode, no negative seed, a click next to the buttons does nothing
    for _ in range(15):
        press(app, "episodes", -1)
        press(app, "seed", -1)
    assert app.settings.episodes == 1 and app.settings.seed == 0
    for _ in range(demo.MAX_EPISODES + 5):
        press(app, "episodes", +1)
    assert app.settings.episodes == demo.MAX_EPISODES
    before = Settings(**vars(app.settings))
    app.click(1, 1)
    assert app.settings == before and app.mode == "settings"


def test_run_flies_the_chosen_scenario_and_comes_back(show, monkeypatch):
    monkeypatch.setattr(demo, "HOLD_FRAMES", 3)
    app = App(show, Settings())
    press(app, "wind", 10)
    press(app, "tank", 80)
    press(app, "greedy", True)
    press(app, "episodes", -1)  # 2 episodes
    for _ in range(10):
        press(app, "seed", +1)
    press(app, "model_seed", 1)
    press(app, "run")

    assert app.mode == "run"
    assert (show.wind, show.tank, show.greedy, show.seed, show.model_seed) == (10, 80, True, 10, 1)
    assert all(p.env.unwrapped.wind_power == 10 and p.tank == 80 for p in show.panels)
    assert "episode 1 of 2" in show.status_line()

    fly_episode(app)
    assert app.mode == "run" and show.seed == 11
    assert "episode 2 of 2" in show.status_line()
    fly_episode(app)
    assert app.mode == "settings"  # done, back to the panel
    assert app.settings.seed == 10  # the panel keeps what was chosen

    # and again from the panel
    press(app, "run")
    assert app.mode == "run" and show.seed == 10


def test_settings_button_and_keys_while_flying(show):
    app = App(show, Settings(episodes=5))
    press(app, "run")
    app.tick()
    app.frame()
    left, top, right, bottom = show.back_button
    app.click(left - 20, top + 2)  # next to the button
    assert app.mode == "run"
    app.click(left + 5, top + 5)
    assert app.mode == "settings"

    assert app.key("return") is None and app.mode == "run"  # enter starts a run too
    app.key("right")
    assert show.wind == 10
    app.key("space")
    steps = show.panels[0].steps
    app.tick()
    assert show.panels[0].steps == steps  # paused
    app.key("space")
    app.tick()
    assert show.panels[0].steps == steps + 1
    app.key("b")
    assert app.mode == "settings"
    assert app.key("q") == "quit" and app.key("escape") == "quit"


def test_start_modes(show):
    app = App(show, Settings())
    assert {name for _, name, _ in app.panel.buttons}.isdisjoint({"tour"})  # not in the panel

    running = App(show, Settings(wind=15, tank=90), mode="run")
    assert running.mode == "run" and running.left is None  # --run goes on until stopped
    assert (show.wind, show.tank, show.tour) == (15, 90, None)
    assert App(show, mode="tour").demo.tour == 0


def test_window_passes_on_clicks_and_keys(show, monkeypatch):
    import pygame

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    app = App(show, Settings())
    tank = next(r for r, name, value in app.panel.buttons if (name, value) == ("tank", 80))
    run = next(r for r, name, _ in app.panel.buttons if name == "run")
    queue = [
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(tank[0] + 3, tank[1] + 3)),
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(run[0] + 3, run[1] + 3)),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT),
    ]
    real_get = pygame.event.get

    def get():
        events = list(real_get())
        if queue:
            events.append(queue.pop(0))
        return events

    monkeypatch.setattr(pygame.event, "get", get)
    demo.run_window(app, fps=1000, max_frames=6)
    assert app.mode == "run"
    assert (show.tank, show.wind) == (80, 10)
    assert show.panels[0].steps > 0


def test_command_line_picks_the_start(tmp_path, monkeypatch):
    seen = {}

    def fake_window(app, fps):
        seen.update(mode=app.mode, tour=app.demo.tour, settings=app.settings)

    monkeypatch.setattr(demo, "run_window", fake_window)
    demo.main([])
    assert seen["mode"] == "settings" and seen["settings"] == Settings()
    demo.main(["--tank", "80", "--wind", "10", "--greedy", "--episodes", "7", "--seed", "4"])
    assert seen["mode"] == "settings"  # the options only fill in the panel
    assert seen["settings"] == Settings(wind=10, tank=80, greedy=True, episodes=7, seed=4)
    demo.main(["--tank", "80", "--run"])
    assert seen["mode"] == "run" and seen["tour"] is None
    demo.main(["--tour"])
    assert seen["mode"] == "run" and seen["tour"] == 0
