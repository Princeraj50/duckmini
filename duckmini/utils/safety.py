from __future__ import annotations

import json
import re
from typing import Any

VALID_COMMANDS = {
    "walk_forward",
    "walk_backward",
    "turn_left",
    "turn_right",
    "stop",
    "look_around",
}


def normalize_command(raw: Any) -> str:
    if raw is None:
        return "stop"

    if isinstance(raw, dict):
        value = str(raw.get("command", "")).strip().lower()
        return value if value in VALID_COMMANDS else "stop"

    text = str(raw).strip()
    if not text:
        return "stop"

    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            value = str(payload.get("command", "")).strip().lower()
            if value in VALID_COMMANDS:
                return value
    except json.JSONDecodeError:
        pass

    match = re.search(r'"command"\s*:\s*"?([A-Za-z_]+)"?', text, re.IGNORECASE)
    if match:
        candidate = match.group(1).strip().lower()
        if candidate in VALID_COMMANDS:
            return candidate

    lowered = text.lower().replace("-", "_").replace(" ", "_")
    if lowered in VALID_COMMANDS:
        return lowered

    normalized = lowered.replace("go_", "")
    if normalized in VALID_COMMANDS:
        return normalized

    return "stop"


def validate_llm_response(raw: Any) -> dict[str, str]:
    if isinstance(raw, dict):
        payload = raw
    else:
        text = str(raw or "").strip()
        if not text:
            raise ValueError("Empty response from Gemini.")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Gemini output is not valid JSON: {text}") from exc

    if not isinstance(payload, dict):
        raise ValueError("Gemini response must be a JSON object.")

    command = normalize_command(payload)
    reason = str(payload.get("reason", "Robot decided based on the current context.")).strip()
    if not reason:
        reason = "Robot decided based on the current context."

    return {"command": command, "reason": reason}
