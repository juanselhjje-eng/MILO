import sys
from types import ModuleType
import pytest
from modules.pc_control import PCControl, PCControlError


class FakePyAutoGUI(ModuleType):
    def __init__(self):
        super().__init__("pyautogui")
        self.calls, self.FAILSAFE, self.PAUSE = [], False, 0
        self.FailSafeException = type("FailSafeException", (Exception,), {})
    def size(self): return (1920, 1080)
    def moveTo(self, *a, **k): self.calls.append(("moveTo", a, k))
    def click(self, *a, **k): self.calls.append(("click", a, k))
    def doubleClick(self, *a, **k): self.calls.append(("doubleClick", a, k))
    def rightClick(self, *a, **k): self.calls.append(("rightClick", a, k))
    def write(self, *a, **k): self.calls.append(("write", a, k))
    def hotkey(self, *a, **k): self.calls.append(("hotkey", a, k))
    def scroll(self, *a, **k): self.calls.append(("scroll", a, k))


def backend(monkeypatch):
    fake = FakePyAutoGUI()
    monkeypatch.setitem(sys.modules, "pyautogui", fake)
    return fake


def test_import_status_headless_safe(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    pc = PCControl()
    assert pc.status()["headless"] and pc.status()["paused"]
    assert "pyautogui" not in sys.modules


def test_normalized_coordinates_scale_to_monitor(monkeypatch):
    fake = backend(monkeypatch)
    pc = PCControl()
    pc.resume()
    assert pc.move_to(500, 500)["ok"]
    assert fake.calls[-1][1] == (960, 540)
    assert fake.FAILSAFE is True


def test_click_requires_approval(monkeypatch):
    fake = backend(monkeypatch)
    pc = PCControl(approval_callback=lambda action, args: False)
    pc.resume()
    assert pc.click(400, 500)["status"] == "denied"
    assert fake.calls == []
    pc.approval_callback = lambda action, args: True
    assert pc.click(400, 500)["ok"]


def test_pause_kill_switch_blocks_future_actions(monkeypatch):
    fake = backend(monkeypatch)
    pc = PCControl(approval_callback=lambda action, args: True)
    with pytest.raises(PCControlError, match="paused"):
        pc.type_text("hi")
    pc.resume()
    pc.type_text("hi")
    pc.emergency_stop()
    with pytest.raises(PCControlError, match="paused"):
        pc.move_to(0, 0)
    assert [c[0] for c in fake.calls] == ["write"]


def test_destructive_hotkey_forces_approval(monkeypatch):
    fake = backend(monkeypatch)
    seen = []
    pc = PCControl(approval_callback=lambda action, args: seen.append(args) or False)
    pc.resume()
    assert pc.press_hotkey("alt+f4", requires_approval=False)["status"] == "denied"
    assert seen[0]["destructive"] is True
    assert fake.calls == []


def test_coordinate_and_scroll_validation(monkeypatch):
    backend(monkeypatch)
    pc = PCControl()
    pc.resume()
    with pytest.raises(ValueError, match="between 0 and 1000"):
        pc.move_to(1001, 0)
    with pytest.raises(ValueError):
        pc.scroll(1001)


def test_text_entry_requires_human_approval(monkeypatch):
    fake = backend(monkeypatch)
    pc = PCControl()
    pc.resume()
    assert pc.type_text("sudo reboot")["status"] == "denied"
    assert fake.calls == []
    pc.approval_callback = lambda action, args: True
    assert pc.type_text("safe text")["ok"]
    assert fake.calls[-1][0] == "write"


def test_double_right_click_and_scroll_actions(monkeypatch):
    fake = backend(monkeypatch)
    pc = PCControl(approval_callback=lambda action, args: True)
    pc.resume()
    assert pc.double_click(100, 200)["ok"]
    assert pc.right_click(300, 400)["ok"]
    assert pc.scroll(5, x=500, y=500)["ok"]
    assert [call[0] for call in fake.calls] == ["doubleClick", "rightClick", "moveTo", "scroll"]
