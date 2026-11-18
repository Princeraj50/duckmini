from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class RobotConfig:
    gemini_model: str = "gemini-4-hydrogen"
    api_key_env: str = "GEMINI_API_KEY"
    default_camera_index: int = 0
    sample_rate_hz: int = 16000
    audio_record_seconds: float = 7.0
    frame_width: int = 640
    frame_height: int = 480
    sim_dt: float = 0.02
    nominal_body_height: float = 0.82
    controller_action_dim: int = 3
    valid_commands: tuple[str, ...] = (
        "walk_forward",
        "walk_backward",
        "turn_left",
        "turn_right",
        "stop",
        "look_around",
    )
    reward_weights: dict[str, float] = field(
        default_factory=lambda: {
            "forward": 2.5,
            "turn": 0.8,
            "posture": 0.9,
            "stability": 1.5,
            "energy": -0.12,
            "fall_penalty": -6.0,
        }
    )
    asset_path: Path = ROOT / "duckmini" / "simulation" / "assets" / "duckmini.xml"

    @property
    def gemini_api_key(self) -> str:
        key = os.getenv(self.api_key_env)
        if not key:
            raise RuntimeError(
                f"Missing Gemini API key. Set the {self.api_key_env} environment variable before running the robot."
            )
        return key


CONFIG = RobotConfig()
