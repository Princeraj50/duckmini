from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoRecorder:
    def __init__(self, path: str | Path, width: int, height: int, fps: float):
        self.path = Path(path)
        if self.path.suffix.lower() != ".mp4":
            raise ValueError("Recording path must use the .mp4 extension.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (width, height)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.path), fourcc, fps, self.size)
        if not self.writer.isOpened():
            self.writer.release()
            raise RuntimeError(
                f"Unable to create MP4 recording at {self.path}; check OpenCV video codec support."
            )
        self.frame_count = 0
        self.closed = False

    def write(self, frame: np.ndarray) -> None:
        if self.closed:
            raise RuntimeError("Cannot write to a closed video recording.")
        if frame.dtype != np.uint8 or frame.shape != (self.size[1], self.size[0], 3):
            raise ValueError(
                f"Expected a uint8 BGR frame with shape {(self.size[1], self.size[0], 3)}, "
                f"received {frame.dtype} {frame.shape}."
            )
        self.writer.write(frame)
        self.frame_count += 1

    def close(self) -> None:
        if not self.closed:
            self.writer.release()
            self.closed = True

    def verify(self) -> None:
        if self.frame_count == 0:
            raise RuntimeError("No frames were written to the video recording.")
        if not self.path.is_file() or self.path.stat().st_size == 0:
            raise RuntimeError(f"Video recording was not saved correctly: {self.path}")
