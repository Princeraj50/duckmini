from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from duckmini.simulation.duckmini_env import DuckMiniEnv
from duckmini.utils.safety import VALID_COMMANDS
from duckmini.vision.overlay import annotate_robot_vision

ROOM_SIMULATION_FRAMES_PER_COMMAND = 50
ROOM_RENDERED_KEYFRAME_COUNT = 8
ROOM_STEPS_PER_KEYFRAME = (
    ROOM_SIMULATION_FRAMES_PER_COMMAND + ROOM_RENDERED_KEYFRAME_COUNT - 1
) // ROOM_RENDERED_KEYFRAME_COUNT
COMMAND_ACTIONS = {
    "walk_forward": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "walk_backward": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
    "turn_left": np.array([0.0, 0.8, 0.0], dtype=np.float32),
    "turn_right": np.array([0.0, -0.8, 0.0], dtype=np.float32),
    "stop": np.zeros(3, dtype=np.float32),
    "look_around": np.array([0.0, 0.8, 0.0], dtype=np.float32),
}


class DuckminiWebController:
    def __init__(self):
        self._env: DuckMiniEnv | None = None
        self._env_lock = threading.Lock()
        self.simulation_thread = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="duckmini-simulation",
        )
        self.lock = threading.Lock()
        self.observation: np.ndarray | None = None
        self.action = COMMAND_ACTIONS["stop"].copy()
        self.decision = {"command": "stop", "reason": "Waiting for a room command."}
        self._command_sequence = 0
        self.remaining_steps = 0
        self.ball_physics_active = False

    @property
    def env(self) -> DuckMiniEnv:
        return self._ensure_env()

    def _ensure_env(self) -> DuckMiniEnv:
        with self._env_lock:
            if self._env is None:
                env = DuckMiniEnv(render_mode="rgb_array")
                observation, _ = env.reset()
                self._env = env
                self.observation = observation
            return self._env

    def submit_room_command(self, command: str) -> tuple[dict[str, str], int]:
        normalized_command = command.strip().lower()
        if normalized_command not in VALID_COMMANDS:
            raise ValueError(f"Unsupported command: {command}")

        with self.lock:
            self._command_sequence += 1
            self.action = COMMAND_ACTIONS[normalized_command].copy()
            self.decision = {
                "command": normalized_command,
                "reason": (
                    "Executing directly in the virtual MuJoCo room."
                    if normalized_command != "stop"
                    else "Robot stopped in the virtual MuJoCo room."
                ),
            }
            self.remaining_steps = (
                ROOM_SIMULATION_FRAMES_PER_COMMAND
                if normalized_command != "stop"
                else 0
            )
            return self.decision.copy(), (
                self.remaining_steps if self.remaining_steps else 1
            )

    def execute_room_command(
        self,
        command: str,
    ) -> tuple[dict[str, str], bytes, int]:
        self._ensure_env()
        decision, _ = self.submit_room_command(command)
        frame, _, remaining = self.simulation_thread.submit(
            self._advance_and_render_room_frame
        ).result()
        return decision, frame, remaining

    def reset_room(self) -> tuple[dict[str, str], bytes]:
        self._ensure_env()
        with self.lock:
            self._command_sequence += 1
            self.action = COMMAND_ACTIONS["stop"].copy()
            self.decision = {
                "command": "reset",
                "reason": "The robot and room returned to their default positions.",
            }
            self.remaining_steps = 0
            decision = self.decision.copy()
        frame = self.simulation_thread.submit(
            self._reset_room_and_render
        ).result()
        return decision, frame

    def set_room_friction(self, coefficient: float) -> float:
        env = self._ensure_env()
        return self.simulation_thread.submit(
            env.set_ball_ground_friction,
            coefficient,
        ).result()

    def next_room_frame(self) -> tuple[bytes, bool, int]:
        self._ensure_env()
        return self.simulation_thread.submit(
            self._advance_and_render_room_frame
        ).result()

    def _advance_and_render_room_frame(self) -> tuple[bytes, bool, int]:
        with self.lock:
            command_sequence = self._command_sequence
            steps_to_run = min(ROOM_STEPS_PER_KEYFRAME, self.remaining_steps)

        if steps_to_run:
            for _ in range(steps_to_run):
                with self.lock:
                    if (
                        self._command_sequence != command_sequence
                        or self.remaining_steps <= 0
                    ):
                        break
                    action = self.action.copy()
                    self.remaining_steps -= 1

                self.observation, _, terminated, truncated, _ = self.env.step(action)
                if terminated or truncated:
                    self.observation, _ = self.env.reset()
                    with self.lock:
                        if self._command_sequence == command_sequence:
                            self.remaining_steps = 0
                    break
        else:
            self.env.advance_ball_physics()

        return self._render_room_frame()

    def _reset_room_and_render(self) -> bytes:
        self.observation, _ = self.env.reset()
        return self._render_room_frame()[0]

    def _render_room_frame(self) -> tuple[bytes, bool, int]:
        with self.lock:
            decision = self.decision.copy()
        ball_physics_active = self.env.balls_have_kinetic_energy()
        rendered = self.env.render()
        if rendered is None:
            raise RuntimeError("The virtual room renderer did not return an image.")

        display_frame = annotate_robot_vision(
            cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR),
            decision,
        )
        encoded_ok, encoded = cv2.imencode(
            ".jpg",
            display_frame,
            [cv2.IMWRITE_JPEG_QUALITY, 84],
        )
        if not encoded_ok:
            raise RuntimeError("Unable to encode the virtual room frame.")
        with self.lock:
            self.ball_physics_active = ball_physics_active
            remaining_steps = self.remaining_steps
            active = remaining_steps > 0 or ball_physics_active
        return encoded.tobytes(), active, remaining_steps

    def status(self) -> dict[str, object]:
        with self.lock:
            return {
                "ready": True,
                "simulation": "MuJoCo virtual 3D room",
                "simulation_initialized": self._env is not None,
                "pending": False,
                "active": self.remaining_steps > 0 or self.ball_physics_active,
                "policy": "kinematic command control",
                "decision": self.decision.copy(),
            }

    def close(self) -> None:
        if self._env is not None:
            self.simulation_thread.submit(self._close_simulation).result()
        self.simulation_thread.shutdown(wait=True)

    def _close_simulation(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
