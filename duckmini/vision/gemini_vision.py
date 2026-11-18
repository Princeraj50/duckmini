from __future__ import annotations

import io
import json
import logging
import os

import numpy as np
from google import genai
from google.genai import types
from PIL import Image

from duckmini.config import CONFIG

logger = logging.getLogger(__name__)


class GeminiVisionReasoner:
    """Query Gemini with a camera frame and text command for structured outputs."""

    def __init__(self, api_key: str | None = None, model_name: str = CONFIG.gemini_model):
        self.api_key = api_key or os.getenv(CONFIG.api_key_env) or os.getenv("GOOGLE_API_KEY")
        self.model_name = model_name

    def _build_prompt(self, command: str) -> str:
        return (
            "You are a safety-focused autonomy controller for a two-legged humanoid robot. "
            "Look at the current scene and determine the best robot action based on the user's command. "
            "Return valid JSON with exactly two keys: 'command' and 'reason'. "
            "Allowed command values: walk_forward, walk_backward, turn_left, turn_right, stop, look_around. "
            f"User command: {command}. "
            "If the path is clear, keep moving forward. If obstacle or danger is present, stop or turn safely."
        )

    def _to_image_part(self, frame: np.ndarray) -> types.Part:
        if frame is None:
            raise ValueError("No image frame was provided.")

        rgb_frame = frame[:, :, ::-1] if frame.ndim == 3 else frame
        image = Image.fromarray(rgb_frame)
        image.thumbnail((320, 240), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=55, optimize=True)
        return types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/jpeg")

    def reason(self, command: str, frame: np.ndarray | None = None) -> dict[str, str]:
        if not command or not command.strip():
            return {"command": "stop", "reason": "No command received; the robot is stopping."}

        if frame is None:
            return {"command": "stop", "reason": "No frame available; conservative stop for safety."}

        prompt = self._build_prompt(command)

        try:
            if not self.api_key:
                return {
                    "command": "stop",
                    "reason": "Gemini API not configured; defaulting to a safe stop.",
                }

            print("Sending compressed camera frame to Gemini (request timeout: 60 seconds)...", flush=True)
            client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=60_000),
            )
            response = client.models.generate_content(
                model=self.model_name,
                contents=[prompt, self._to_image_part(frame)],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema={
                        "type": "OBJECT",
                        "properties": {
                            "command": {
                                "type": "STRING",
                                "enum": [
                                    "walk_forward",
                                    "walk_backward",
                                    "turn_left",
                                    "turn_right",
                                    "stop",
                                    "look_around",
                                ],
                            },
                            "reason": {"type": "STRING"},
                        },
                        "required": ["command", "reason"],
                    },
                ),
            )
            result_text = getattr(response, "text", None)
            if not result_text:
                raise ValueError("Gemini returned no structured text output.")

            payload = json.loads(result_text)
            if not isinstance(payload, dict):
                raise ValueError("Gemini response was not a JSON object.")
            payload.setdefault("reason", "Robot made a reasoning-based command decision.")
            return payload
        except Exception as exc:
            detail = str(exc)
            if self.api_key:
                detail = detail.replace(self.api_key, "[REDACTED]")
            logger.error("Gemini request failed (%s): %s", type(exc).__name__, detail)
            return {
                "command": "stop",
                "reason": f"Gemini request failed ({type(exc).__name__}); see CMD for details. Safe stop issued.",
            }
