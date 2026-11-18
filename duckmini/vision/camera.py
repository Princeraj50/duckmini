from __future__ import annotations

import sys
import time

import cv2
import numpy as np


class CameraSource:
    """OpenCV camera source used to capture frames for visual reasoning."""

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self.capture_device: cv2.VideoCapture | None = None
        self._first_frame: np.ndarray | None = None
        self.backend = "automatic"

        backends = (
            [
                ("DirectShow", cv2.CAP_DSHOW),
                ("Media Foundation", cv2.CAP_MSMF),
                ("automatic", cv2.CAP_ANY),
            ]
            if sys.platform == "win32"
            else [("automatic", cv2.CAP_ANY)]
        )
        failures = []

        for backend_name, backend_id in backends:
            device = cv2.VideoCapture(camera_index, backend_id)
            if not device.isOpened():
                device.release()
                failures.append(f"{backend_name} could not open the device")
                continue

            frame = None
            for _ in range(5):
                ok, candidate = device.read()
                if ok and candidate is not None:
                    frame = candidate
                    break
                time.sleep(0.1)

            if frame is not None:
                self.capture_device = device
                self._first_frame = frame
                self.backend = backend_name
                return

            device.release()
            failures.append(f"{backend_name} opened the device but returned no frames")

        details = "; ".join(failures)
        raise RuntimeError(f"Unable to capture a frame from camera {camera_index}. {details}.")

    def capture_frame(self) -> np.ndarray:
        if self._first_frame is not None:
            frame = self._first_frame
            self._first_frame = None
            return frame

        if self.capture_device is None:
            raise RuntimeError(f"Camera {self.camera_index} is not open.")

        ok, frame = self.capture_device.read()
        if not ok or frame is None:
            raise RuntimeError(
                f"Camera {self.camera_index} opened with {self.backend} but failed to read a frame."
            )
        return frame

    def release(self) -> None:
        if self.capture_device is not None:
            self.capture_device.release()
            self.capture_device = None

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:  # pragma: no cover
            pass
