"""Watch the trained agents land side by side.

    python -m scripts.demo
    python -m scripts.demo --wind 10 --tank 80 --seed 3
    python -m scripts.demo --gif runs/demo.gif --episodes 2      # no window, writes a GIF

Every agent flies the same episode: same terrain, same start, same wind. The models come
from models/ (main setting: tank 100, cut-off on, wind level 5, d = 70). Wind and tank can
be changed while it runs, so the agents can be shown outside of what they trained on.

Keys in the window:
    left / right   wind level down / up (0, 5, 10, 15, 20)
    down / up      smaller / bigger tank
    n              next episode (new terrain and start)
    r              the same episode again
    m              next training seed of the models (0 to 4)
    g              sampled / greedy actions
    s              sensor noise on / off
    space          pause
    q or escape    quit

Each panel shows the fuel left, whether the shield is overriding the agent, and how the
episode ended. --seed is the seed of the first episode.
"""

import argparse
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

COLUMNS = 3
BAR_HEIGHT = 34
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
        self.load_models()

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
        return (
            f"wind {self.wind:g}   tank {self.tank:g}   episode {self.seed}   "
            f"model seed {self.model_seed}   {actions} actions   sensor noise {noise}"
        )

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
        ImageDraw.Draw(bar).text(
            (8, rows * height + 6), self.status_line(), fill=(255, 255, 255), font=self.font
        )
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
        demo.seed += 1
        demo.restart()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=20 * every, loop=0)
    print(f"saved {path} ({len(frames)} frames)")


def run_window(demo, fps, max_frames=None):
    """Show the demo in a window and react to the keys. max_frames is for the tests."""
    import pygame

    pygame.init()
    first = demo.frame()
    screen = pygame.display.set_mode((first.shape[1], first.shape[0]))
    pygame.display.set_caption("Fuel-constrained lunar landing")
    clock = pygame.time.Clock()
    paused = False
    running = True
    shown = 0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                key = event.key
                if key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif key == pygame.K_SPACE:
                    paused = not paused
                elif key == pygame.K_LEFT:
                    demo.change(wind=-1)
                elif key == pygame.K_RIGHT:
                    demo.change(wind=+1)
                elif key == pygame.K_DOWN:
                    demo.change(tank=-1)
                elif key == pygame.K_UP:
                    demo.change(tank=+1)
                elif key == pygame.K_n:
                    demo.seed += 1
                    demo.restart()
                elif key == pygame.K_r:
                    demo.restart()
                elif key == pygame.K_g:
                    demo.greedy = not demo.greedy
                    demo.restart()
                elif key == pygame.K_s:
                    demo.noise = not demo.noise
                    demo.restart()
                elif key == pygame.K_m:
                    demo.close()
                    demo.model_seed = (demo.model_seed + 1) % MODEL_SEEDS
                    demo.load_models()

        if not paused:
            demo.step()
            if demo.hold >= HOLD_FRAMES:
                demo.seed += 1
                demo.restart()
        frame = demo.frame()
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
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--scale", type=float, default=0.8, help="size of a panel (1 = 600x400)")
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--gif", type=str, default=None, help="write a GIF instead of a window")
    parser.add_argument("--episodes", type=int, default=1, help="episodes in the GIF")
    args = parser.parse_args(argv)

    demo = Demo(
        args.models_dir,
        args.tank,
        args.wind,
        args.seed,
        model_seed=args.model_seed,
        greedy=args.greedy,
        noise=args.noise,
        scale=args.scale,
    )
    if demo.missing:
        print("no model for:", ", ".join(demo.missing))
    if args.gif:
        save_gif(demo, args.gif, args.episodes)
    else:
        run_window(demo, args.fps)
    demo.close()


if __name__ == "__main__":
    main()
