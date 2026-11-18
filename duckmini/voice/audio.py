from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


class VoiceCommandSource:
    """Capture short microphone recordings and transcribe them to text."""

    def __init__(self, sample_rate_hz: int = 16000, record_seconds: float = 7.0):
        self.sample_rate_hz = sample_rate_hz
        self.record_seconds = record_seconds
        self._has_sounddevice = False
        self._has_speech_recognition = False

        try:  # pragma: no cover - dependency may not be installed
            import sounddevice  # noqa: F401
            self._has_sounddevice = True
        except Exception:  # pragma: no cover
            self._has_sounddevice = False

        try:  # pragma: no cover - dependency may not be installed
            import speech_recognition  # noqa: F401
            self._has_speech_recognition = True
        except Exception:  # pragma: no cover
            self._has_speech_recognition = False

    def listen(self, seconds: Optional[float] = None) -> str:
        if not self._has_sounddevice or not self._has_speech_recognition:
            return ""

        record_seconds = seconds if seconds is not None else self.record_seconds
        temp_file = Path(os.getenv("TEMP", ".")) / "duckmini_voice.wav"

        try:
            import sounddevice as sd
            import speech_recognition as sr
            import wave

            audio = sd.rec(
                int(record_seconds * self.sample_rate_hz),
                samplerate=self.sample_rate_hz,
                channels=1,
                dtype="int16",
            )
            sd.wait()
            with wave.open(str(temp_file), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(self.sample_rate_hz)
                wav_file.writeframes(audio.tobytes())

            recognizer = sr.Recognizer()
            with sr.AudioFile(str(temp_file)) as source:
                captured = recognizer.record(source)
            transcript = recognizer.recognize_google(captured)
            return transcript.strip()
        except Exception:  # pragma: no cover - microphone may be unavailable
            return ""
        finally:
            if temp_file.exists():
                temp_file.unlink(missing_ok=True)
