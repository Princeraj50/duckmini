"""Vision interfaces for cameras and Gemini reasoning."""

from typing import TYPE_CHECKING, Any

__all__ = ["CameraSource", "GeminiVisionReasoner"]

if TYPE_CHECKING:
    from .camera import CameraSource
    from .gemini_vision import GeminiVisionReasoner


def __getattr__(name: str) -> Any:
    if name == "CameraSource":
        from .camera import CameraSource

        return CameraSource
    if name == "GeminiVisionReasoner":
        from .gemini_vision import GeminiVisionReasoner

        return GeminiVisionReasoner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
