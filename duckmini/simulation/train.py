from __future__ import annotations

from stable_baselines3 import PPO

from duckmini.simulation.duckmini_env import DuckMiniEnv


def train_duckmini(
    total_timesteps: int = 200_000,
    save_path: str = "models/duckmini_biped_ppo.zip",
) -> PPO:
    env = DuckMiniEnv()
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=2048,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
    )
    model.learn(total_timesteps=total_timesteps)
    model.save(save_path)
    return model


if __name__ == "__main__":
    train_duckmini()
