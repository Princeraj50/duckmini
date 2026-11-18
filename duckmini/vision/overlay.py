from __future__ import annotations

import textwrap
from collections.abc import Mapping

import cv2
import numpy as np


WINDOW_NAME = "Duckmini Vision & Reasoning"


def annotate_robot_vision(frame: np.ndarray, decision_data: Mapping[str, str]) -> np.ndarray:
    display_frame = frame.copy()
    height, width = display_frame.shape[:2]
    command = str(decision_data.get("command", "UNKNOWN"))
    reason = str(decision_data.get("reason", ""))
    command_color = (0, 0, 255) if command.lower() == "stop" else (0, 255, 0)

    margin = max(12, int(width * 0.03))
    font = cv2.FONT_HERSHEY_SIMPLEX
    command_scale = 0.8 if width >= 480 else 0.55
    reason_scale = 0.5 if width >= 480 else 0.4
    line_height = 25 if width >= 480 else 20
    content_width = max(1, width - 2 * margin)
    reason_width = max(12, content_width // max(1, int(10 * reason_scale)))
    reason_lines = textwrap.wrap(reason, width=reason_width, break_long_words=True) or [""]
    max_lines = max(1, (height - 90) // line_height)
    if len(reason_lines) > max_lines:
        reason_lines = reason_lines[:max_lines]
        reason_lines[-1] = reason_lines[-1].rstrip(". ") + "..."

    panel_height = min(height, 65 + line_height * len(reason_lines))
    overlay = display_frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, panel_height), (8, 12, 20), thickness=-1)
    cv2.addWeighted(overlay, 0.78, display_frame, 0.22, 0, display_frame)

    cv2.putText(
        display_frame,
        f"Command: {command.upper()}",
        (margin, 36),
        font,
        command_scale,
        command_color,
        2,
        cv2.LINE_AA,
    )
    for index, line in enumerate(reason_lines):
        cv2.putText(
            display_frame,
            line,
            (margin, 67 + index * line_height),
            font,
            reason_scale,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    return display_frame


def show_vision_frame(display_frame: np.ndarray) -> bool:
    cv2.imshow(WINDOW_NAME, display_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        cv2.destroyAllWindows()
        return False
    return True


def show_robot_vision(frame: np.ndarray, decision_data: Mapping[str, str]) -> bool:
    return show_vision_frame(annotate_robot_vision(frame, decision_data))


def wait_for_vision_window() -> None:
    while cv2.waitKey(0) & 0xFF not in (ord("q"), 27):
        pass
    cv2.destroyAllWindows()


def close_vision_window() -> None:
    cv2.destroyAllWindows()
