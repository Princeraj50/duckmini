from __future__ import annotations

import os
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor

from duckmini.simulation.duckmini_duck_env import DuckMiniDuckEnv

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _make_env(render_mode: str | None = None):
    def _init() -> DuckMiniDuckEnv:
        env = DuckMiniDuckEnv(render_mode=render_mode)
        env = Monitor(env)
        return env

    return _init


def train_duck_under(
    total_timesteps: int = 300_000,
    save_path: str | Path = MODELS_DIR / "duckmini_duck_under_ppo.zip",
    n_envs: int = 1,
    seed: int = 42,
) -> PPO:
    """Train DuckMini to walk forward and duck under a bar using PPO.

    Returns the trained PPO model.
    """
    vec_env = DummyVecEnv([_make_env() for _ in range(n_envs)])

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        n_steps=2048,
        batch_size=256,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
        seed=seed,
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(1, 50_000 // n_envs),
        save_path=str(MODELS_DIR),
        name_prefix="duck_under",
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=checkpoint_cb,
    )

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))
    print(f"[train_duck_under] saved model to {save_path}")

    vec_env.close()
    return model


def evaluate(
    model_path: str | Path = MODELS_DIR / "duckmini_duck_under_ppo.zip",
    episodes: int = 5,
    render: bool = False,
) -> None:
    """Run a few episodes with the trained model to sanity-check behavior."""
    from duckmini.simulation.duckmini_duck_env import DuckMiniDuckEnv

    env = DuckMiniDuckEnv(render_mode="human" if render else None)
    model = PPO.load(str(model_path), env=env)

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        ducked = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += float(reward)
            if info.get("duck_success"):
                ducked = True
            if render:
                env.render()
        print(
            f"[eval] episode {ep + 1}/{episodes}: "
            f"reward={total_reward:.2f}, ducked_under={ducked}"
        )
    env.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train DuckMini to duck under a bar.")
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--save-path", type=str, default=str(MODELS_DIR / "duckmini_duck_under_ppo.zip"))
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--eval-only", type=str, default=None, help="Path to a saved model to evaluate instead of training.")
    parser.add_argument("--render", action="store_true", help="Render during evaluation.")
    args = parser.parse_args()

    if args.eval_only:
        evaluate(model_path=args.eval_only, episodes=5, render=args.render)
    else:
        train_duck_under(
            total_timesteps=args.timesteps,
            save_path=args.save_path,
            n_envs=args.n_envs,
        )
