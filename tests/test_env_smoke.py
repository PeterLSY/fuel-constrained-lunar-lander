import gymnasium as gym


def test_lunar_lander_runs():
    env = gym.make("LunarLander-v3")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,)
    assert env.action_space.n == 4

    for _ in range(50):
        obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            break
    env.close()


def test_wind_option():
    env = gym.make("LunarLander-v3", enable_wind=True, wind_power=10.0, turbulence_power=1.0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (8,)
    env.close()
