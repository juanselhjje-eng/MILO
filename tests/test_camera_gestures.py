import sys
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
import pytest
from modules.camera_gestures import CameraGestures, CameraUnavailable


class Capture:
    def __init__(self, opened=True): self.opened, self.released = opened, False
    def isOpened(self): return self.opened
    def release(self): self.released = True
    def read(self): return True, object()


class Tracker:
    def __init__(self, **kwargs): self.closed = False
    def process(self, frame): return SimpleNamespace(multi_hand_landmarks=[])
    def close(self): self.closed = True


def backends(monkeypatch, opened=True):
    cv2 = ModuleType("cv2")
    cv2.__spec__ = ModuleSpec("cv2", loader=None)
    cv2.COLOR_BGR2RGB, cv2.cvtColor = 1, lambda frame, code: frame
    devices = []
    def video_capture(index):
        value = Capture(opened)
        devices.append(value)
        return value
    cv2.VideoCapture = video_capture
    mp = ModuleType("mediapipe")
    mp.__spec__ = ModuleSpec("mediapipe", loader=None)
    mp.solutions = SimpleNamespace(hands=SimpleNamespace(Hands=lambda **kw: Tracker(**kw)))
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    return cv2, devices


def test_constructor_is_lazy_and_does_not_open_camera():
    camera = CameraGestures()
    assert camera.enabled is False
    assert camera.status()["camera_available"] is None
    assert "cv2" not in sys.modules and "mediapipe" not in sys.modules


def test_missing_camera_returns_diagnostic_and_start_error(monkeypatch):
    backends(monkeypatch, opened=False)
    camera = CameraGestures()
    assert camera.status(probe_camera=True)["camera_available"] is False
    with pytest.raises(CameraUnavailable, match="No camera"):
        camera.start()


def test_probe_releases_camera(monkeypatch):
    _, devices = backends(monkeypatch)
    assert CameraGestures().status(probe_camera=True)["camera_available"]
    assert devices[0].released


def test_empty_frame_no_action(monkeypatch):
    backends(monkeypatch)
    assert CameraGestures().process_frame(object()) == {
        "hands": 0, "gesture": "none", "cursor": None, "actions": []}


def test_pinch_click_requires_opt_in_and_is_edge_triggered(monkeypatch):
    cv2, _ = backends(monkeypatch)
    class HandTracker:
        def process(self, frame):
            points = [SimpleNamespace(x=.8, y=.8) for _ in range(21)]
            points[8], points[4] = SimpleNamespace(x=.5,y=.5), SimpleNamespace(x=.51,y=.5)
            return SimpleNamespace(multi_hand_landmarks=[SimpleNamespace(landmark=points)])
    class PC:
        def __init__(self): self.moves, self.clicks = [], []
        def move_to(self, *p): self.moves.append(p); return {"ok": True}
        def click(self, *p, **kw): self.clicks.append((p, kw)); return {"ok": True}
    pc, camera = PC(), CameraGestures(control=PC(), allow_click=True)
    camera.control, camera._hands, camera._cv2 = pc, HandTracker(), cv2
    camera.enable()
    result1, result2 = camera.process_frame(object()), camera.process_frame(object())
    assert result1["gesture"] == result2["gesture"] == "pinch"
    assert result1["cursor"] == [500, 500]
    assert len(pc.moves) == 2 and len(pc.clicks) == 1
    assert pc.clicks[0][1]["requires_approval"] is True


def test_scene_keyframe_uses_mocked_gemini(monkeypatch):
    import numpy as np
    backends(monkeypatch)
    from PIL import Image
    import cv2
    class Models:
        def generate_content(self, **kwargs):
            self.request = kwargs
            return type("Response", (), {"text": "desk"})()
    models = Models()
    camera = CameraGestures()
    answer = camera.analyze_scene(
        type("Client", (), {"models": models})(), "gemini-test",
        frame=np.zeros((20, 20, 3), dtype=np.uint8), prompt="Describe")
    assert answer == "desk"
    assert models.request["contents"][1].inline_data.mime_type == "image/jpeg"


def test_realtime_tracking_requires_opt_in_and_releases_camera(monkeypatch):
    _, devices = backends(monkeypatch)
    mp = sys.modules["mediapipe"]

    class ActiveTracker:
        def process(self, frame):
            return SimpleNamespace(multi_hand_landmarks=[])
        def close(self):
            pass

    mp.solutions.hands.Hands = lambda **kwargs: ActiveTracker()
    camera = CameraGestures()
    with pytest.raises(CameraUnavailable, match="disabled"):
        camera.run_realtime(duration_seconds=1, max_frames=1)
    camera.enable()
    result = camera.run_realtime(duration_seconds=1, max_frames=1, frame_interval=0)
    assert result["frames_processed"] == 1
    assert result["camera_released"] is True
    assert devices[0].released
    assert camera.enabled is False
