"""Lazy OpenCV/MediaPipe webcam gestures; camera and actuation are opt-in."""
from __future__ import annotations
import importlib
import importlib.util
import io
import math
import time
from typing import Any


class CameraUnavailable(RuntimeError):
    """Camera hardware or an optional vision backend is unavailable."""


class CameraGestures:
    """Track one hand; pointer, pinch-click, and window-switch are separately opt-in."""
    def __init__(self, *, control: Any | None = None,
                 camera_index: int = 0, allow_click: bool = False,
                 allow_window_switch: bool = False, pinch_threshold: float = 0.055,
                 max_frame_width: int = 640) -> None:
        if camera_index < 0 or not 0.01 <= pinch_threshold <= 0.2:
            raise ValueError("invalid camera index or pinch threshold")
        self.control = control
        self.camera_index = camera_index
        self.allow_click, self.allow_window_switch = bool(allow_click), bool(allow_window_switch)
        self.pinch_threshold, self.max_frame_width = pinch_threshold, max_frame_width
        self.enabled = False
        self._cv2 = self._mp = self._capture = self._hands = None
        self._last_gesture = None

    def _load_backends(self):
        if self._cv2 is None or self._mp is None:
            try:
                self._cv2 = importlib.import_module("cv2")
                self._mp = importlib.import_module("mediapipe")
            except Exception as exc:
                raise CameraUnavailable(
                    f"Camera dependencies unavailable: {type(exc).__name__}: {exc}"
                ) from exc
        return self._cv2, self._mp

    def status(self, *, probe_camera: bool = False) -> dict[str, Any]:
        try:
            cv2_ok = importlib.util.find_spec("cv2") is not None
        except (ImportError, ValueError):
            cv2_ok = False
        try:
            mp_ok = importlib.util.find_spec("mediapipe") is not None
        except (ImportError, ValueError):
            mp_ok = False
        result = {"backend": "opencv + mediapipe", "opencv_installed": cv2_ok,
                  "mediapipe_installed": mp_ok, "camera_index": self.camera_index,
                  "camera_probed": bool(probe_camera), "camera_available": None,
                  "gestures_enabled": self.enabled, "click_gesture_enabled": self.allow_click,
                  "window_switch_gesture_enabled": self.allow_window_switch}
        if probe_camera:
            if not cv2_ok:
                result.update(camera_available=False, error="OpenCV is not installed.")
                return result
            capture = None
            try:
                cv2, _ = self._load_backends()
                capture = cv2.VideoCapture(self.camera_index)
                result["camera_available"] = bool(capture.isOpened())
            except Exception as exc:
                result.update(camera_available=False, error=f"{type(exc).__name__}: {exc}")
            finally:
                if capture is not None:
                    try: capture.release()
                    except Exception: pass
        return result

    def start(self) -> None:
        if self._capture is not None:
            return
        cv2, mp = self._load_backends()
        capture = None
        try:
            capture = cv2.VideoCapture(self.camera_index)
            if not capture.isOpened():
                raise CameraUnavailable(f"No camera is available at index {self.camera_index}.")
            tracker = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=1,
                min_detection_confidence=0.6, min_tracking_confidence=0.55)
            self._capture, self._hands = capture, tracker
        except Exception as exc:
            if capture is not None: capture.release()
            if isinstance(exc, CameraUnavailable): raise
            raise CameraUnavailable(f"Could not initialize camera: {type(exc).__name__}: {exc}") from exc

    def enable(self) -> None:
        """Allow pointer tracking; PCControl must also be resumed locally."""
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def stop(self) -> None:
        self.enabled = False
        if self._hands is not None:
            try: self._hands.close()
            except Exception: pass
            self._hands = None
        if self._capture is not None:
            try: self._capture.release()
            except Exception: pass
            self._capture = None
        self._last_gesture = None

    def read_frame(self):
        if self._capture is None: self.start()
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise CameraUnavailable("The webcam did not return a frame.")
        return frame

    @staticmethod
    def _distance(a: Any, b: Any) -> float:
        return math.hypot(float(a.x)-float(b.x), float(a.y)-float(b.y))

    @staticmethod
    def _extended(points: list[Any], tip: int, pip: int) -> bool:
        return float(points[tip].y) < float(points[pip].y)

    def process_frame(self, frame: Any) -> dict[str, Any]:
        if self._hands is None:
            _, mp = self._load_backends()
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=1,
                min_detection_confidence=0.6, min_tracking_confidence=0.55)
        cv2 = self._cv2
        if cv2 is None: cv2, _ = self._load_backends()
        try:
            result = self._hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        except Exception as exc:
            raise CameraUnavailable(f"Hand tracking failed: {type(exc).__name__}: {exc}") from exc
        hands = getattr(result, "multi_hand_landmarks", None) or []
        if not hands:
            self._last_gesture = None
            return {"hands": 0, "gesture": "none", "cursor": None, "actions": []}
        points = list(hands[0].landmark)
        if len(points) < 21:
            return {"hands": len(hands), "gesture": "unknown", "cursor": None, "actions": []}
        index, thumb = points[8], points[4]
        pinch = self._distance(index, thumb) <= self.pinch_threshold
        switch = (self._extended(points, 8, 6) and self._extended(points, 12, 10)
                  and not self._extended(points, 16, 14)
                  and not self._extended(points, 20, 18) and not pinch)
        gesture = "pinch" if pinch else ("switch_window" if switch else "point")
        cursor = [max(0, min(1000, round(float(index.x)*1000))),
                  max(0, min(1000, round(float(index.y)*1000)))]
        actions = []
        if self.enabled and self.control is not None:
            try: actions.append(self.control.move_to(*cursor))
            except Exception as exc: actions.append({"ok": False, "action": "move_to", "error": str(exc)})
            if gesture == "pinch" and self.allow_click and self._last_gesture != "pinch":
                try: actions.append(self.control.click(*cursor, requires_approval=True))
                except Exception as exc: actions.append({"ok": False, "action": "click", "error": str(exc)})
            if gesture == "switch_window" and self.allow_window_switch and self._last_gesture != "switch_window":
                try: actions.append(self.control.press_hotkey("alt+tab", requires_approval=True))
                except Exception as exc: actions.append({"ok": False, "action": "press_hotkey", "error": str(exc)})
        self._last_gesture = gesture
        return {"hands": 1, "gesture": gesture, "cursor": cursor, "actions": actions}

    def run_realtime(self, *, duration_seconds: float = 30.0,
                     max_frames: int = 900, frame_interval: float = 0.03,
                     on_update: Any | None = None) -> dict[str, Any]:
        """Run a bounded webcam tracking loop; call enable() explicitly before use.

        The camera is always released when the loop ends or a callback fails.
        PCControl must separately be resumed locally before cursor actions can occur.
        """
        if not self.enabled:
            raise CameraUnavailable("Gesture tracking is disabled; call enable() explicitly first.")
        if not 0.1 <= duration_seconds <= 600:
            raise ValueError("duration_seconds must be between 0.1 and 600 seconds")
        if not 1 <= max_frames <= 10000:
            raise ValueError("max_frames must be between 1 and 10000")
        if not 0 <= frame_interval <= 1:
            raise ValueError("frame_interval must be between 0 and 1 seconds")
        self.start()
        deadline = time.monotonic() + duration_seconds
        processed = 0
        last_result: dict[str, Any] | None = None
        try:
            while processed < max_frames and time.monotonic() < deadline:
                last_result = self.process_frame(self.read_frame())
                processed += 1
                if on_update is not None:
                    on_update(dict(last_result))
                if frame_interval:
                    time.sleep(frame_interval)
        finally:
            self.stop()
        return {"frames_processed": processed, "last_result": last_result,
                "status": "stopped", "camera_released": self._capture is None}

    def analyze_scene(self, client: Any, model: str, *, frame: Any | None = None,
                      prompt: str = "Describe la escena y los objetos visibles de forma concisa.") -> str:
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4000:
            raise ValueError("prompt must contain between 1 and 4000 characters")
        owns_camera = frame is None and self._capture is None
        try:
            source = self.read_frame() if frame is None else frame
            cv2, _ = self._load_backends()
            from PIL import Image
            from google.genai import types
            image = Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
            image.thumbnail((self.max_frame_width, self.max_frame_width), Image.Resampling.LANCZOS)
            data = io.BytesIO()
            image.save(data, format="JPEG", quality=70, optimize=True)
            response = client.models.generate_content(model=model, contents=[
                prompt.strip(), types.Part.from_bytes(data=data.getvalue(), mime_type="image/jpeg")])
            return (getattr(response, "text", None) or "").strip()
        except CameraUnavailable:
            raise
        except Exception as exc:
            raise CameraUnavailable(f"Gemini scene analysis failed: {type(exc).__name__}: {exc}") from exc
        finally:
            if owns_camera:
                self.stop()

    def analyze_keyframes(self, client: Any, model: str, prompt: str, *,
                          frames: int = 2, interval_seconds: float = 1.0) -> list[str]:
        if not 1 <= frames <= 5 or not 0 <= interval_seconds <= 30:
            raise ValueError("frames must be 1..5 and interval_seconds must be 0..30")
        result = []
        self.start()
        try:
            for index in range(frames):
                if index and interval_seconds: time.sleep(interval_seconds)
                result.append(self.analyze_scene(client, model, frame=self.read_frame(), prompt=prompt))
        finally:
            self.stop()
        return result
