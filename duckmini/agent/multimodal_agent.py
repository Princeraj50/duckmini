from __future__ import annotations

import logging
from typing import Any

import numpy as np

from duckmini.config import CONFIG
from duckmini.utils.safety import validate_llm_response
from duckmini.vision.camera import CameraSource
from duckmini.vision.gemini_vision import GeminiVisionReasoner
from duckmini.voice.audio import VoiceCommandSource

logger = logging.getLogger(__name__)


class MultimodalRobotAgent:
    """Voice + vision + reasoning agent that produces biped locomotion actions."""

    def __init__(
        self,
        camera: CameraSource | None = None,
        voice: VoiceCommandSource | None = None,
        reasoner: GeminiVisionReasoner | None = None,
        camera_index: int = CONFIG.default_camera_index,
    ):
        self.camera = camera
        if self.camera is None:
            try:
                self.camera = CameraSource(camera_index)
            except RuntimeError as exc:
                logger.warning("Camera %s is unavailable: %s", camera_index, exc)
                self.camera = None

        self.voice = voice or VoiceCommandSource(sample_rate_hz=CONFIG.sample_rate_hz, record_seconds=CONFIG.audio_record_seconds)
        self.reasoner = reasoner or GeminiVisionReasoner(model_name=CONFIG.gemini_model)

    @staticmethod
    def command_to_action(command: str) -> np.ndarray:
        actions = {
            "walk_forward": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "walk_backward": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            "turn_left": np.array([0.0, 0.8, 0.0], dtype=np.float32),
            "turn_right": np.array([0.0, -0.8, 0.0], dtype=np.float32),
            "stop": np.array([0.0, 0.0, 0.0], dtype=np.float32),
            "look_around": np.array([0.0, 0.8, 0.0], dtype=np.float32),
        }
        return actions.get(command, actions["stop"]).copy()

    def decide(self, user_text: str | None = None) -> tuple[dict[str, str], np.ndarray, Any]:
        frame = None
        if self.camera is not None:
            try:
                frame = self.camera.capture_frame()
            except RuntimeError as exc:
                logger.warning("Camera frame capture failed: %s", exc)
                frame = None

        voice_text = user_text or self.voice.listen()
        if not voice_text:
            voice_text = "stop"

        raw_decision = self.reasoner.reason(voice_text, frame)
        decision = validate_llm_response(raw_decision)
        action = self.command_to_action(decision["command"])
        return decision, action, frame

    def close(self) -> None:
        if self.camera is not None:
            self.camera.release()
