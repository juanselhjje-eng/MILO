import sys
from types import ModuleType
import pytest
from modules.screen_vision import ScreenVision, ScreenVisionError


class Shot:
    size = (80, 60)
    rgb = bytes([120, 80, 40] * 80 * 60)


class FakeMSS:
    def __init__(self):
        self.monitors = [{"width": 80, "height": 60}, {"width": 80, "height": 60}]
        self.closed = False
    def __enter__(self): return self
    def __exit__(self, *args): self.closed = True
    def grab(self, monitor): return Shot()


def test_import_status_headless_safe(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert ScreenVision().status()["headless"] is True
    assert "mss" not in sys.modules


def test_mocked_mss_capture_resizes_frame(monkeypatch):
    capture = FakeMSS()
    module = ModuleType("mss")
    module.mss = lambda: capture
    monkeypatch.setitem(sys.modules, "mss", module)
    frame = ScreenVision(max_width=64, max_height=64).capture_frame()
    assert frame.size == (64, 48)
    assert capture.closed


def test_missing_monitor_fails_cleanly(monkeypatch):
    module = ModuleType("mss")
    module.mss = lambda: FakeMSS()
    monkeypatch.setitem(sys.modules, "mss", module)
    with pytest.raises(ScreenVisionError, match="does not exist"):
        ScreenVision(monitor=9).capture_frame()


def test_jpeg_keyframe_sent_to_mocked_gemini():
    from PIL import Image
    from google.genai import types
    class Models:
        def generate_content(self, **kwargs):
            self.request = kwargs
            return type("Response", (), {"text": "terminal"})()
    models = Models()
    client = type("Client", (), {"models": models})()
    answer = ScreenVision(max_width=100, max_height=100).analyze_frame(
        client, "gemini-test", "Describe", frame=Image.new("RGB", (800, 600)))
    assert answer == "terminal"
    part = models.request["contents"][1]
    assert part.inline_data.mime_type == "image/jpeg" and part.inline_data.data


def test_realtime_frames_are_bounded(monkeypatch):
    vision, calls = ScreenVision(), []
    monkeypatch.setattr(vision, "analyze_frame", lambda *a, **k: calls.append(1) or "ok")
    monkeypatch.setattr("modules.screen_vision.time.sleep", lambda _: None)
    assert len(vision.analyze_realtime(object(), "model", "prompt", frames=3)) == 3
    assert len(calls) == 3
    with pytest.raises(ValueError):
        vision.analyze_realtime(object(), "model", "prompt", frames=11)
