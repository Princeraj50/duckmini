from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from duckmini.config import CONFIG
from duckmini.simulation.duckmini_env import DuckMiniEnv


class DuckMiniDuckEnv(DuckMiniEnv):
    """DuckMini tasked with walking forward and ducking under a horizontal bar.
    
    The robot starts a few meters before a logical "bar" located at
    ``bar_x`` with top at ``bar_height``. It must:
    
    1. Walk forward toward the bar.
    2. Lower its body height (stance actuator) so it clears the bar.
    3. Pass the bar while staying below ``bar_height``.
    
    The bar is tracked logically in Python (no XML change required), so this
    environment works with your existing ``duckmini.xml`` or
    ``duckmini_aesthetic.xml``. Add a visible bar geom to the XML later if you
    want it rendered.
    
    Observation: the base 12-dim DuckMini observation plus
    [dx_to_bar, height_gap, near_bar].
    Action: same 3-DoF [forward, turn, stance] as the base env.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        render_mode: str | None = None,
        asset_path: str | None = None,
        *,
        bar_x: float = 1.0,
        bar_height: float = 0.60,
        bar_half_length: float = 1.0,
        max_episode_steps: int = 500,
        curriculum: bool = True,
    ):
        super().__init__(render_mode=render_mode, asset_path=asset_path)
        self.base_bar_x = float(bar_x)
        self.bar_x = float(bar_x)
        self.bar_height = float(bar_height)
        self.bar_half_length = float(bar_half_length)
        self.max_episode_steps = int(max_episode_steps)
        self.curriculum = bool(curriculum)
        self._step_count = 0
        self._start_x = 0.0
        self._prev_x = 0.0
        self._passed = False
        self._success_streak = 0
        
        # 15-dimensional observation: 12 base + [dx, height_gap, near]
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(15,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            shape=(3,),
            dtype=np.float32,
        )

    def advance_curriculum(self) -> None:
        """Move the bar farther after a success streak (call from training loop)."""
        if not self.curriculum:
            return
        self._success_streak += 1
        if self._success_streak >= 5:
            self.bar_x += 0.5
            self._success_streak = 0

    def _get_obs(self) -> np.ndarray:
        base_obs = super()._observation()
        dx = float(self.bar_x - self._state[0])
        height_gap = float(self.bar_height - self._state[2])
        near = 1.0 if abs(dx) <= self.bar_half_length else 0.0
        return np.concatenate(
            [base_obs, np.array([dx, height_gap, near], dtype=np.float32)]
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)
        self._step_count = 0
        self._start_x = float(self._state[0])
        self._prev_x = self._start_x
        self._passed = False

        # Place robot before the bar at nominal standing height.
        self._state[0] = self.bar_x - 2.0
        self._state[1] = 0.0
        self._state[2] = float(CONFIG.nominal_body_height)
        yaw = float(self._state[5])
        self.data.qpos[:7] = np.array(
            [
                self._state[0],
                self._state[1],
                self._state[2],
                self._state[6],
                0.0,
                0.0,
                np.sin(yaw * 0.5),
            ],
            dtype=np.float32,
        )
        self.data.qvel[:6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        return obs, {"status": "initialized"}

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float32)
        prev_x = float(self._state[0])
        obs, base_reward, terminated, truncated, info = super().step(action)

        self._step_count += 1
        x = float(self._state[0])
        y = float(self._state[1])
        h = float(self._state[2])
        dx = x - prev_x

        near_bar = abs(x - self.bar_x) <= self.bar_half_length
        under = h <= self.bar_height

        reward = 0.0  # start fresh; do not inherit base_reward

        # 1) Forward progress when NOT near the bar (encourage walking toward bar)
        if not near_bar:
            reward += 0.5 * dx

        # 2) Larger forward progress reward when ducking near the bar
        if near_bar and under:
            reward += 3.0 * dx

        # 3) Ducking bonus: stay low while near the bar (shapes behavior early)
        if near_bar:
            reward += 2.0 * max(0.0, self.bar_height - h)

        # 4) HARD penalty: torso too tall while overlapping the bar.
        if near_bar and h > self.bar_height + 0.1:
            reward -= 15.0
            terminated = True
            info["duck_fail"] = "hit_bar"

        # 4.5) Small progress bonus when under the bar but not yet past it
        if near_bar and under and not self._passed:
            reward += 0.5 * dx

        # 5) Success: cleared the bar while low enough.
        if (
            x > self.bar_x + self.bar_half_length
            and under
            and not self._passed
        ):
            self._passed = True
            reward += 20.0
            info["duck_success"] = True
            if self.curriculum:
                self.advance_curriculum()

        # 6) Small alive bonus (reduced from 0.01 to encourage task learning)
        reward += 0.01

        # 6) Time truncation.
        if self._step_count >= self.max_episode_steps:
            truncated = True

        obs = self._get_obs()
        info.update(
            {
                "bar_x": self.bar_x,
                "bar_height": self.bar_height,
                "body_height": h,
                "near_bar": bool(near_bar),
                "step_count": self._step_count,
                "forward_speed": float(self._state[7]),
                "success_streak": self._success_streak,
            }
        )
        return obs, reward, terminated, truncated, info

    def render(self):
        return super().render()

    def close(self):
        return super().close()

__all__ = ["DuckMiniDuckEnv"]
