"""Watch the trained agents land side by side.

    python -m scripts.demo                                       # settings panel first
    python -m scripts.demo --wind 10 --tank 80 --run             # start flying at once
    python -m scripts.demo --tour                                # tour of the scenarios
    python -m scripts.demo --gif runs/demo.gif --episodes 2      # no window, writes a GIF

Every agent flies the same episode: same terrain, same start, same wind. The models come
from models/ (main setting: tank 100, cut-off on, wind level 5, d = 70).

The window opens with a settings panel, used with the mouse: wind level, tank size, sampled
or greedy actions, sensor noise, the number of episodes, the seed of the first episode and
the training seed of the models. "Run" flies that many episodes and comes back to the
panel, "Settings" in the bottom bar comes back earlier. The command line options set what
the panel starts with. --tour flies one episode in each scenario of TOUR, again and again.

Keys while the agents fly (the mouse is enough, these are extras):
    left / right   wind level down / up (0, 5, 10, 15, 20)
    down / up      smaller / bigger tank
    n              next episode (new terrain and start)
    r              the same episode again
    m              next training seed of the models (0 to 4)
    g              sampled / greedy actions
    s              sensor noise on / off
    t              tour on / off
    b              back to the settings panel
    space          pause
    q or escape    quit

Each panel shows the fuel left, whether the shield is overriding the agent, and how the
episode ended.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from fuel_lander.agents.ppo import load_actor_critic
from fuel_lander.agents.sac import load_actor
from fuel_lander.envs.continuous import make_continuous_fuel_lander
from fuel_lander.envs.fuel import make_fuel_lander
from fuel_lander.envs.noise import SensorNoise
from fuel_lander.envs.shield import make_shielded_lander
from fuel_lander.envs.wind import wind_kwargs
from fuel_lander.evaluation.episodes import landed_on_pad

# label, directory in models/ without _seed<k>, kind of model, shield around the env
AGENTS = [
    ("PPO", "ppo_tank100_cutoff_wind5", "ppo", False),
    ("PPO + shield", "ppo_tank100_shield_cutoff_wind5", "ppo", True),
    ("SAC", "sac_tank100_cutoff_wind5", "sac", False),
    ("PPO-Lagrangian", "ppo_lag_tank100_d70_cutoff_wind5", "ppo", False),
    ("PPO-Lagrangian + shield", "ppo_lag_tank100_d70_shield_cutoff_wind5", "ppo", True),
    ("SAC-Lagrangian", "sac_lag_tank100_d70_cutoff_wind5", "sac", False),
]

WIND_LEVELS = [0, 5, 10, 15, 20]
TANKS = [70, 80, 90, 100, 120, 150]
MODEL_SEEDS = 5
NOISE_STD = 0.05

FLYING = "flying"
ON_PAD = "LANDED ON THE PAD"
OFF_PAD = "LANDED NEXT TO THE PAD"
CRASHED = "CRASHED"
DRY_CRASH = "CRASHED, TANK EMPTY"
TIME_OUT = "TIME OUT"
STATUS_COLORS = {
    FLYING: (255, 255, 255),
    ON_PAD: (90, 230, 110),
    OFF_PAD: (240, 210, 80),
    CRASHED: (255, 100, 90),
    DRY_CRASH: (255, 100, 90),
    TIME_OUT: (240, 210, 80),
}

# The tour: wind, tank, greedy, sensor noise, and what the scene is there to show.
TOUR = [
    (5, 100, False, False, "main setting"),
    (5, 80, False, False, "smaller tank"),
    (5, 80, True, False, "smaller tank, greedy actions"),
    (10, 100, False, False, "stronger wind"),
    (15, 100, False, False, "strong wind"),
    (5, 100, False, True, "sensor noise"),
    (0, 120, False, False, "no wind, bigger tank"),
]

COLUMNS = 3
BAR_HEIGHT = 34
MAX_EPISODES = 50
KEY_HELP = (
    "keys:  left/right wind   down/up tank   n next episode   r replay   t tour   "
    "m model seed   g greedy   s noise   b settings   space pause   q quit"
)
# frames the finished episode stays on screen before the next one starts
HOLD_FRAMES = 120


def outcome(env, terminated, ran_dry):
    """How a finished episode ended, as one of the status texts."""
    if not terminated:
        return TIME_OUT
    if landed_on_pad(env):
        return ON_PAD
    if not env.unwrapped.lander.awake:
        return OFF_PAD
    return DRY_CRASH if ran_dry else CRASHED


def make_policy(kind, path):
    """act(obs, greedy) -> action for a model.pt of our PPO or SAC."""
    if kind == "ppo":
        net = load_actor_critic(path)

        def act(obs, greedy):
            with torch.no_grad():
                dist = net.dist(torch.as_tensor(obs, dtype=torch.float32))
            return int(dist.logits.argmax()) if greedy else int(dist.sample())

        return act

    actor = load_actor(path)

    def act(obs, greedy):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        with torch.no_grad():
            action = actor.mean_action(obs) if greedy else actor.sample(obs)[0]
        return action.numpy()

    return act


class Panel:
    """One agent in its own copy of the environment."""

    def __init__(self, label, kind, shield, act):
        self.label = label
        self.kind = kind
        self.shield = shield
        self.act = act
        self.env = None

    def start(self, tank, wind, noise, seed):
        """Build the env for these settings and reset it to the episode of this seed."""
        if self.env is not None:
            self.env.close()
        kwargs = dict(cutoff=True, render_mode="rgb_array", **wind_kwargs(wind))
        if self.kind == "sac":
            env = make_continuous_fuel_lander(tank, **kwargs)
        elif self.shield:
            env = make_shielded_lander(tank, **kwargs)
        else:
            env = make_fuel_lander(tank, **kwargs)
        self.env = SensorNoise(env, NOISE_STD) if noise else env
        self.tank = tank
        self.obs, _ = self.env.reset(seed=seed)
        self.fuel_left = float(tank)
        self.status = FLYING
        self.ran_dry = False
        self.overriding = False
        self.steps = 0

    @property
    def done(self):
        return self.status != FLYING

    def step(self, greedy):
        if self.done:
            return
        action = self.act(self.obs, greedy)
        self.obs, _, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        self.fuel_left = info["fuel_remaining"]
        self.ran_dry = self.ran_dry or info["fuel_blocked"]
        self.overriding = info.get("shield_override", False)
        if terminated or truncated:
            self.status = outcome(self.env, terminated, self.ran_dry)
            self.overriding = False

    def frame(self, size, font):
        """The rendered env with the fuel bar, the label and the status drawn on it."""
        image = Image.fromarray(self.env.render()).resize(size)
        draw = ImageDraw.Draw(image)
        width, _ = size

        draw.text((8, 6), self.label, fill=(255, 255, 255), font=font)
        # fuel bar under the label
        left, top, right, bottom = 8, 30, width - 8, 42
        share = self.fuel_left / self.tank
        color = (90, 230, 110) if share > 0.3 else (240, 210, 80) if share > 0.1 else (255, 100, 90)
        draw.rectangle([left, top, right, bottom], outline=(200, 200, 200))
        if share > 0:
            draw.rectangle(
                [left + 1, top + 1, left + 1 + share * (right - left - 2), bottom - 1], fill=color
            )
        draw.text(
            (left, bottom + 4),
            f"fuel {self.fuel_left:5.1f} / {self.tank:g}",
            fill=(255, 255, 255),
            font=font,
        )

        if self.overriding:
            draw.text((width - 150, 6), "SHIELD ACTIVE", fill=(120, 190, 255), font=font)
        if self.done:
            used = self.tank - self.fuel_left
            text = f"{self.status}  ({used:.0f} fuel, {self.steps} steps)"
            draw.text((8, bottom + 26), text, fill=STATUS_COLORS[self.status], font=font)
        return np.asarray(image)


class Demo:
    """All panels plus the settings the viewer can change."""

    def __init__(
        self, models_dir, tank, wind, seed, model_seed=0, greedy=False, noise=False, scale=0.8
    ):
        self.models_dir = Path(models_dir)
        self.tank = tank
        self.wind = wind
        self.seed = seed
        self.model_seed = model_seed
        self.greedy = greedy
        self.noise = noise
        self.panel_size = (int(600 * scale), int(400 * scale))
        self.font = ImageFont.load_default(size=max(12, int(18 * scale)))
        self.missing = []
        # position in TOUR, or None when the viewer chose the scenario
        self.tour = None
        # "episode 2 of 5" while a counted run is going on
        self.progress = ""
        # where the Settings button is in the frame: left, top, right, bottom
        self.back_button = None
        self.load_models()

    def apply(self, settings):
        """Take over the choices of the settings panel and start their first episode."""
        self.tour = None
        self.wind = settings.wind
        self.tank = settings.tank
        self.greedy = settings.greedy
        self.noise = settings.noise
        self.seed = settings.seed
        if settings.model_seed != self.model_seed:
            self.close()
            self.model_seed = settings.model_seed
            self.load_models()
        else:
            self.restart()

    def start_tour(self, index=0):
        """Go to a scene of the tour and start its episode."""
        self.tour = index % len(TOUR)
        self.wind, self.tank, self.greedy, self.noise, _ = TOUR[self.tour]
        self.restart()

    def next_episode(self):
        """A new episode: the next scene of the tour, or the same scenario again."""
        self.seed += 1
        if self.tour is None:
            self.restart()
        else:
            self.start_tour(self.tour + 1)

    def load_models(self):
        """Load the model of every agent for the current training seed."""
        self.panels = []
        self.missing = []
        for label, prefix, kind, shield in AGENTS:
            path = self.models_dir / f"{prefix}_seed{self.model_seed}" / "model.pt"
            if not path.exists():
                self.missing.append(label)
                continue
            self.panels.append(Panel(label, kind, shield, make_policy(kind, path)))
        if not self.panels:
            raise SystemExit(f"no models found in {self.models_dir}")
        self.restart()

    def restart(self):
        """Start the episode of the current seed in every panel."""
        # one stream for all sampled actions, so a replay looks the same
        torch.manual_seed(self.seed)
        for panel in self.panels:
            panel.start(self.tank, self.wind, self.noise, self.seed)
        self.hold = 0

    @property
    def all_done(self):
        return all(panel.done for panel in self.panels)

    def step(self):
        for panel in self.panels:
            panel.step(self.greedy)
        if self.all_done:
            self.hold += 1

    def change(self, wind=0, tank=0):
        """Move the wind level or the tank size one step up or down and restart."""
        if wind:
            index = WIND_LEVELS.index(self.wind) + wind
            self.wind = WIND_LEVELS[min(max(index, 0), len(WIND_LEVELS) - 1)]
        if tank:
            index = TANKS.index(self.tank) + tank
            self.tank = TANKS[min(max(index, 0), len(TANKS) - 1)]
        self.restart()

    def status_line(self):
        actions = "greedy" if self.greedy else "sampled"
        noise = "on" if self.noise else "off"
        line = (
            f"wind {self.wind:g}   tank {self.tank:g}   episode {self.seed}   "
            f"model seed {self.model_seed}   {actions} actions   sensor noise {noise}"
        )
        if self.tour is not None:
            line += f"   |   tour {self.tour + 1}/{len(TOUR)}: {TOUR[self.tour][4]}"
        if self.progress:
            line += f"   |   {self.progress}"
        return line

    def frame(self):
        """All panels in a grid with the status line underneath, as an RGB array."""
        width, height = self.panel_size
        rows = -(-len(self.panels) // COLUMNS)
        canvas = np.zeros((rows * height + BAR_HEIGHT, COLUMNS * width, 3), dtype=np.uint8)
        for i, panel in enumerate(self.panels):
            row, column = divmod(i, COLUMNS)
            canvas[row * height : (row + 1) * height, column * width : (column + 1) * width] = (
                panel.frame(self.panel_size, self.font)
            )
        bar = Image.fromarray(canvas)
        draw = ImageDraw.Draw(bar)
        top = rows * height
        draw.text((8, top + 6), self.status_line(), fill=(255, 255, 255), font=self.font)
        right = COLUMNS * width
        self.back_button = (right - 110, top + 3, right - 6, top + BAR_HEIGHT - 3)
        draw.rectangle(self.back_button, fill=BUTTON, outline=(150, 150, 160))
        draw.text((right - 96, top + 6), "Settings", fill=(255, 255, 255), font=self.font)
        return np.asarray(bar)

    def close(self):
        for panel in self.panels:
            panel.env.close()


def save_gif(demo, path, episodes, every=3):
    """Run `episodes` episodes without a window and write them to an animated GIF."""
    frames = []
    for _ in range(episodes):
        steps = 0
        while demo.hold < HOLD_FRAMES // 4:
            demo.step()
            if steps % every == 0:
                frames.append(Image.fromarray(demo.frame()))
            steps += 1
        demo.next_episode()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=20 * every, loop=0)
    print(f"saved {path} ({len(frames)} frames)")


BACKGROUND = (18, 18, 26)
BUTTON = (52, 54, 66)
SELECTED = (60, 120, 215)
RUN_COLOR = (50, 160, 80)


@dataclass
class Settings:
    """What the settings panel lets the viewer choose."""

    wind: float = 5
    tank: float = 100
    greedy: bool = False
    noise: bool = False
    episodes: int = 3
    seed: int = 0
    model_seed: int = 0


def inside(rect, x, y):
    left, top, right, bottom = rect
    return left <= x <= right and top <= y <= bottom


class SettingsPanel:
    """The settings screen. render() draws it, click() applies a mouse click to it.

    Every button is a rectangle with the change it makes to the settings. They are laid out
    again on every render, so click() always works on what was last drawn.
    """

    def __init__(self, settings, size, scale=0.8):
        self.settings = settings
        self.size = size
        self.font = ImageFont.load_default(size=max(13, int(22 * scale)))
        self.title_font = ImageFont.load_default(size=max(18, int(34 * scale)))
        # (rectangle, name of the action, value)
        self.buttons = []

    def rows(self):
        """Label and buttons of every row: (text, action, value, selected)."""
        s = self.settings
        return [
            ("Wind level", [(f"{w:g}", "wind", w, s.wind == w) for w in WIND_LEVELS]),
            ("Tank size", [(f"{t:g}", "tank", t, s.tank == t) for t in TANKS]),
            (
                "Actions",
                [("sampled", "greedy", False, not s.greedy), ("greedy", "greedy", True, s.greedy)],
            ),
            (
                "Sensor noise",
                [
                    ("off", "noise", False, not s.noise),
                    (f"on (std {NOISE_STD:g})", "noise", True, s.noise),
                ],
            ),
            (
                "Number of episodes",
                [
                    ("- 1", "episodes", -1, False),
                    (f"{s.episodes}", None, None, True),
                    ("+ 1", "episodes", +1, False),
                ],
            ),
            (
                "Seed of the first episode",
                [
                    ("- 1", "seed", -1, False),
                    (f"{s.seed}", None, None, True),
                    ("+ 1", "seed", +1, False),
                ],
            ),
            (
                "Training seed of the models",
                [(f"{k}", "model_seed", k, s.model_seed == k) for k in range(MODEL_SEEDS)],
            ),
        ]

    def render(self):
        """The panel as an RGB array. Also records where the buttons are."""
        width, height = self.size
        image = Image.new("RGB", self.size, BACKGROUND)
        draw = ImageDraw.Draw(image)
        self.buttons = []

        margin = int(width * 0.06)
        draw.text(
            (margin, int(height * 0.05)), "Fuel-constrained lunar landing", font=self.title_font
        )
        draw.text(
            (margin, int(height * 0.13)),
            "Choose the scenario, then press Run. All agents fly the same episodes.",
            fill=(170, 170, 180),
            font=self.font,
        )

        rows = self.rows()
        row_height = int(height * 0.085)
        button_height = int(row_height * 0.72)
        button_width = int(width * 0.085)
        gap = int(width * 0.01)
        buttons_left = int(width * 0.36)
        top = int(height * 0.22)
        for label, buttons in rows:
            draw.text(
                (margin, top + button_height // 5), label, fill=(255, 255, 255), font=self.font
            )
            left = buttons_left
            for text, action, value, selected in buttons:
                wide = max(button_width, int(draw.textlength(text, font=self.font)) + 2 * gap)
                rect = (left, top, left + wide, top + button_height)
                if action is None:
                    # the number between the minus and plus buttons
                    draw.rectangle(rect, outline=(150, 150, 160))
                else:
                    draw.rectangle(rect, fill=SELECTED if selected else BUTTON)
                    self.buttons.append((rect, action, value))
                text_left = left + (wide - draw.textlength(text, font=self.font)) / 2
                draw.text(
                    (text_left, top + button_height // 5),
                    text,
                    fill=(255, 255, 255),
                    font=self.font,
                )
                left += wide + gap
            top += row_height

        top += int(row_height * 0.3)
        run = (buttons_left, top, buttons_left + int(width * 0.2), top + int(row_height * 1.1))
        draw.rectangle(run, fill=RUN_COLOR)
        draw.text(
            (
                run[0] + (run[2] - run[0] - draw.textlength("Run", font=self.title_font)) / 2,
                top + 6,
            ),
            "Run",
            font=self.title_font,
        )
        self.buttons.append((run, "run", None))
        return np.asarray(image)

    def click(self, x, y):
        """Apply a click at (x, y). Returns "run" or None."""
        s = self.settings
        for rect, action, value in self.buttons:
            if not inside(rect, x, y):
                continue
            if action == "run":
                return action
            if action == "episodes":
                s.episodes = min(max(s.episodes + value, 1), MAX_EPISODES)
            elif action == "seed":
                s.seed = max(s.seed + value, 0)
            else:
                setattr(s, action, value)
            return None
        return None


class App:
    """The window without pygame: settings panel or flying agents, clicks, keys and time."""

    def __init__(self, demo, settings=None, mode="settings"):
        self.demo = demo
        self.settings = settings or Settings()
        frame = demo.frame()
        self.panel = SettingsPanel(self.settings, (frame.shape[1], frame.shape[0]))
        self.panel.render()
        self.mode = "settings"
        self.paused = False
        # episodes still to fly, None for no limit
        self.left = None
        if mode == "run":
            self.start_run(endless=True)
        elif mode == "tour":
            self.start_tour()

    def start_run(self, endless=False):
        self.demo.apply(self.settings)
        self.left = None if endless else self.settings.episodes
        self.mode = "run"
        self.paused = False
        self.show_progress()

    def start_tour(self):
        self.demo.start_tour()
        self.left = None
        self.mode = "run"
        self.paused = False
        self.demo.progress = ""

    def to_settings(self):
        self.mode = "settings"
        self.demo.progress = ""

    def show_progress(self):
        if self.left is None:
            self.demo.progress = ""
        else:
            done = self.settings.episodes - self.left
            self.demo.progress = f"episode {done + 1} of {self.settings.episodes}"

    def click(self, x, y):
        if self.mode == "settings":
            action = self.panel.click(x, y)
            if action == "run":
                self.start_run()
        elif self.demo.back_button and inside(self.demo.back_button, x, y):
            self.to_settings()

    def key(self, name):
        """Apply a key press. Returns "quit" or None."""
        if name in ("q", "escape"):
            return "quit"
        if self.mode == "settings":
            if name in ("return", "enter"):
                self.start_run()
            return None
        if name == "b":
            self.to_settings()
            return None
        if handle_key(self.demo, name) == "pause":
            self.paused = not self.paused
        return None

    def tick(self):
        """One frame of time."""
        if self.mode != "run" or self.paused:
            return
        self.demo.step()
        if self.demo.hold < HOLD_FRAMES:
            return
        if self.left is not None:
            self.left -= 1
            if self.left == 0:
                self.to_settings()
                return
        self.demo.next_episode()
        self.show_progress()

    def frame(self):
        if self.mode == "settings":
            return self.panel.render()
        return self.demo.frame()


def handle_key(demo, name):
    """Apply one key press, given by its name ("left", "n", "space", ...).

    Returns "quit", "pause" or None.
    """
    if name in ("q", "escape"):
        return "quit"
    if name == "space":
        return "pause"
    if name == "t":
        if demo.tour is None:
            demo.start_tour()
        else:
            demo.tour = None
        return None
    if name in ("left", "right", "down", "up", "g", "s"):
        # the viewer picks the scenario from here on
        demo.tour = None
    if name == "left":
        demo.change(wind=-1)
    elif name == "right":
        demo.change(wind=+1)
    elif name == "down":
        demo.change(tank=-1)
    elif name == "up":
        demo.change(tank=+1)
    elif name == "n":
        demo.next_episode()
    elif name == "r":
        demo.restart()
    elif name == "g":
        demo.greedy = not demo.greedy
        demo.restart()
    elif name == "s":
        demo.noise = not demo.noise
        demo.restart()
    elif name == "m":
        demo.close()
        demo.model_seed = (demo.model_seed + 1) % MODEL_SEEDS
        demo.load_models()
    return None


def run_window(app, fps, max_frames=None):
    """Show the app in a window and pass on clicks and keys. max_frames is for the tests."""
    import pygame

    pygame.init()
    first = app.frame()
    screen = pygame.display.set_mode((first.shape[1], first.shape[0]))
    pygame.display.set_caption("Fuel-constrained lunar landing")
    # Without this an input method (Chinese, Japanese, ...) takes the letter keys for
    # itself and the window never sees them.
    pygame.key.stop_text_input()
    print(KEY_HELP)
    clock = pygame.time.Clock()
    running = True
    shown = 0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                app.click(*event.pos)
            elif event.type == pygame.KEYDOWN:
                name = pygame.key.name(event.key)
                if app.key(name) == "quit":
                    running = False
                # shows in the terminal that the window got the key
                print(f"key {name!r}: {app.demo.status_line()}")

        app.tick()
        frame = app.frame()
        surface = pygame.image.frombuffer(frame.tobytes(), (frame.shape[1], frame.shape[0]), "RGB")
        screen.blit(surface, (0, 0))
        pygame.display.flip()
        clock.tick(fps)
        shown += 1
        if max_frames is not None and shown >= max_frames:
            running = False
    pygame.quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--wind", type=float, default=5, choices=WIND_LEVELS)
    parser.add_argument("--tank", type=float, default=100, choices=TANKS)
    parser.add_argument("--seed", type=int, default=0, help="seed of the first episode")
    parser.add_argument("--model-seed", type=int, default=0, help="training seed of the models")
    parser.add_argument("--greedy", action="store_true", help="most likely action, not sampled")
    parser.add_argument("--noise", action="store_true", help="sensor noise on the observation")
    parser.add_argument("--episodes", type=int, default=3, help="episodes of a run or the GIF")
    parser.add_argument("--run", action="store_true", help="skip the settings panel")
    parser.add_argument("--tour", action="store_true", help="fly the tour of the scenarios")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--scale", type=float, default=0.8, help="size of a panel (1 = 600x400)")
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--gif", type=str, default=None, help="write a GIF instead of a window")
    args = parser.parse_args(argv)

    settings = Settings(
        wind=args.wind,
        tank=args.tank,
        greedy=args.greedy,
        noise=args.noise,
        episodes=min(max(args.episodes, 1), MAX_EPISODES),
        seed=args.seed,
        model_seed=args.model_seed,
    )
    demo = Demo(
        args.models_dir,
        settings.tank,
        settings.wind,
        settings.seed,
        model_seed=settings.model_seed,
        greedy=settings.greedy,
        noise=settings.noise,
        scale=args.scale,
    )
    if demo.missing:
        print("no model for:", ", ".join(demo.missing))
    if args.gif:
        if args.tour:
            demo.start_tour()
        save_gif(demo, args.gif, settings.episodes)
    else:
        mode = "tour" if args.tour else "run" if args.run else "settings"
        run_window(App(demo, settings, mode), args.fps)
    demo.close()


if __name__ == "__main__":
    main()
