"""Lazy, headless-safe desktop capture and bounded Gemini frame analysis."""
from __future__ import annotations
import importlib
import importlib.util
import io
import os
import platform
import time
from typing import Any


class ScreenVisionError(RuntimeError):
    """Screen capture backend is missing or unavailable."""


class ScreenVision:
    """Capture downscaled screenshots and send bounded JPEG keyframes to Gemini."""
    def __init__(self, *, monitor: int = 1, max_width: int = 1280,
                 max_height: int = 720, jpeg_quality: int = 72) -> None:
        if monitor < 0 or max_width < 64 or max_height < 64:
            raise ValueError("invalid monitor or frame dimensions")
        if not 20 <= jpeg_quality <= 95:
            raise ValueError("jpeg_quality must be between 20 and 95")
        self.monitor, self.max_width, self.max_height = monitor, max_width, max_height
        self.jpeg_quality = jpeg_quality

    @staticmethod
    def _session() -> bool:
        return platform.system() != "Linux" or bool(
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        )

    def status(self) -> dict[str, Any]:
        try:
            installed = importlib.util.find_spec("mss") is not None
        except (ImportError, ValueError):
            installed = False
        session = self._session()
        return {"backend": "mss", "dependency_installed": installed,
                "display_session_detected": session,
                "headless": platform.system() == "Linux" and not session,
                "available": installed and session, "monitor": self.monitor,
                "max_frame": [self.max_width, self.max_height]}

    def capture_frame(self):
        try:
            mss_module = importlib.import_module("mss")
            from PIL import Image
        except Exception as exc:
            raise ScreenVisionError(f"Screen capture dependencies unavailable: {type(exc).__name__}: {exc}") from exc
        try:
            with mss_module.mss() as capture:
                monitors = capture.monitors
                if not monitors:
                    raise ScreenVisionError("No monitors reported by capture backend.")
                if self.monitor >= len(monitors):
                    raise ScreenVisionError(
                        f"Monitor {self.monitor} does not exist; detected {len(monitors)-1} monitor(s)."
                    )
                shot = capture.grab(monitors[self.monitor])
                image = Image.frombytes("RGB", shot.size, shot.rgb)
                image.thumbnail((self.max_width, self.max_height), Image.Resampling.LANCZOS)
                return image
        except ScreenVisionError:
            raise
        except Exception as exc:
            raise ScreenVisionError(
                f"Screen capture failed: {type(exc).__name__}: {exc}. A logged-in desktop session is required."
            ) from exc

    def encode_frame(self, frame: Any) -> bytes:
        try:
            from PIL import Image
            image = frame.copy() if hasattr(frame, "copy") else Image.fromarray(frame)
            if image.mode != "RGB":
                image = image.convert("RGB")
            image.thumbnail((self.max_width, self.max_height), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=self.jpeg_quality, optimize=True)
            return buffer.getvalue()
        except Exception as exc:
            raise ScreenVisionError(f"Could not encode frame: {type(exc).__name__}: {exc}") from exc

    def analyze_frame(self, client: Any, model: str,
                      prompt: str = "Describe lo que aparece en pantalla.",
                      *, frame: Any | None = None) -> str:
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
            raise ValueError("prompt must contain between 1 and 4000 characters")
        payload = self.encode_frame(self.capture_frame() if frame is None else frame)
        try:
            from google.genai import types
            response = client.models.generate_content(model=model, contents=[
                prompt.strip(), types.Part.from_bytes(data=payload, mime_type="image/jpeg")
            ])
        except Exception as exc:
            raise ScreenVisionError(f"Gemini screen analysis failed: {type(exc).__name__}: {exc}") from exc
        return (getattr(response, "text", None) or "").strip()

    def analyze_realtime(self, client: Any, model: str, prompt: str, *,
                         frames: int = 3, interval_seconds: float = 1.0) -> list[str]:
        if not 1 <= frames <= 10 or not 0 <= interval_seconds <= 30:
            raise ValueError("frames must be 1..10 and interval_seconds must be 0..30")
        results = []
        for index in range(frames):
            if index and interval_seconds:
                time.sleep(interval_seconds)
            results.append(self.analyze_frame(client, model, prompt))
        return results
