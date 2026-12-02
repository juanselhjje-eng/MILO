"""Lazy, approval-gated mouse and keyboard control with normalized coordinates."""
from __future__ import annotations
import importlib
import importlib.util
import os
import platform
import re
import threading
from typing import Any, Callable


class PCControlError(RuntimeError):
    """Desktop action could not safely be performed."""


ApprovalCallback = Callable[[str, dict[str, Any]], bool]


class PCControl:
    """PyAutoGUI controller; starts paused and imports the display backend only on action."""
    DESTRUCTIVE_HOTKEYS = {
        ("alt", "f4"), ("ctrl", "alt", "delete"), ("ctrl", "shift", "delete"),
        ("ctrl", "q"), ("ctrl", "w"), ("win", "r"),
    }

    def __init__(self, *, approval_callback: ApprovalCallback | None = None,
                 paused: bool = True) -> None:
        self.approval_callback = approval_callback
        self._paused = bool(paused)
        self._lock = threading.RLock()
        self._backend: Any | None = None

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @staticmethod
    def _session() -> bool:
        return platform.system() != "Linux" or bool(
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        )

    def status(self) -> dict[str, Any]:
        try:
            installed = importlib.util.find_spec("pyautogui") is not None
        except (ImportError, ValueError):
            installed = False
        session = self._session()
        return {"backend": "pyautogui", "dependency_installed": installed,
                "display_session_detected": session,
                "headless": platform.system() == "Linux" and not session,
                "paused": self.paused,
                "approval_callback_configured": self.approval_callback is not None,
                "available": installed and session}

    def _load_backend(self):
        if self._backend is None:
            try:
                self._backend = importlib.import_module("pyautogui")
                self._backend.FAILSAFE = True
                self._backend.PAUSE = max(float(getattr(self._backend, "PAUSE", 0)), 0.05)
            except Exception as exc:
                raise PCControlError(
                    f"Desktop input unavailable: {type(exc).__name__}: {exc}. "
                    "A logged-in desktop session is required."
                ) from exc
        return self._backend

    @staticmethod
    def _coordinate(value: int | float, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number between 0 and 1000")
        result = float(value)
        if not 0 <= result <= 1000:
            raise ValueError(f"{name} must be between 0 and 1000")
        return result

    def _scaled_point(self, backend: Any, x: int | float, y: int | float) -> tuple[int, int]:
        nx, ny = self._coordinate(x, "x"), self._coordinate(y, "y")
        width, height = backend.size()
        if width < 1 or height < 1:
            raise PCControlError("Invalid screen dimensions returned by desktop backend.")
        return round(nx * (width - 1) / 1000), round(ny * (height - 1) / 1000)

    def _authorize(self, action: str, details: dict[str, Any], required: bool) -> bool:
        if not required:
            return True
        if self.approval_callback is None:
            return False
        try:
            return bool(self.approval_callback(action, dict(details)))
        except Exception:
            return False

    def _run(self, action: str, details: dict[str, Any], operation: Callable[[Any], Any],
             *, requires_approval: bool = False) -> dict[str, Any]:
        # Approval may block on input(); do not hold the lock, so emergency_stop stays responsive.
        with self._lock:
            if self._paused:
                raise PCControlError("PC control is paused. Use the local /pc-resume command first.")
            backend = self._load_backend()
        if not self._authorize(action, details, requires_approval):
            return {"ok": False, "status": "denied", "action": action}
        with self._lock:
            if self._paused:
                raise PCControlError("PC control was paused before the action could run.")
            try:
                result = operation(backend)
            except Exception as exc:
                fail_safe = getattr(backend, "FailSafeException", ())
                if fail_safe and isinstance(exc, fail_safe):
                    self._paused = True
                raise PCControlError(f"{action} failed: {type(exc).__name__}: {exc}") from exc
            return {"ok": True, "status": "completed", "action": action, "result": result}

    def resume(self) -> None:
        """Resume control locally; not exposed as a Gemini tool."""
        with self._lock:
            self._paused = False

    def pause(self) -> None:
        """Kill-switch: pause all future local input actions."""
        with self._lock:
            self._paused = True

    emergency_stop = pause

    def move_to(self, x: int | float, y: int | float, *, duration: float = 0.0) -> dict[str, Any]:
        self._coordinate(x, "x"); self._coordinate(y, "y")
        if not 0 <= duration <= 5:
            raise ValueError("duration must be between 0 and 5 seconds")
        def act(backend):
            point = self._scaled_point(backend, x, y)
            backend.moveTo(*point, duration=duration)
            return {"x": point[0], "y": point[1]}
        return self._run("move_to", {"x": x, "y": y, "duration": duration}, act)

    def click(self, x: int | float, y: int | float, *, button: str = "left",
              requires_approval: bool = True) -> dict[str, Any]:
        self._coordinate(x, "x"); self._coordinate(y, "y")
        if button not in {"left", "right", "middle"}:
            raise ValueError("button must be left, right or middle")
        def act(backend):
            point = self._scaled_point(backend, x, y)
            backend.click(*point, button=button)
            return {"x": point[0], "y": point[1], "button": button}
        return self._run("click", {"x": x, "y": y, "button": button}, act,
                         requires_approval=requires_approval)

    def double_click(self, x: int | float, y: int | float, *, button: str = "left",
                     requires_approval: bool = True) -> dict[str, Any]:
        self._coordinate(x, "x"); self._coordinate(y, "y")
        if button not in {"left", "right", "middle"}:
            raise ValueError("button must be left, right or middle")
        def act(backend):
            point = self._scaled_point(backend, x, y)
            backend.doubleClick(*point, button=button)
            return {"x": point[0], "y": point[1], "button": button}
        return self._run("double_click", {"x": x, "y": y, "button": button}, act,
                         requires_approval=requires_approval)

    def right_click(self, x: int | float, y: int | float, *,
                    requires_approval: bool = True) -> dict[str, Any]:
        self._coordinate(x, "x"); self._coordinate(y, "y")
        def act(backend):
            point = self._scaled_point(backend, x, y)
            backend.rightClick(*point)
            return {"x": point[0], "y": point[1], "button": "right"}
        return self._run("right_click", {"x": x, "y": y, "button": "right"}, act,
                         requires_approval=requires_approval)

    def type_text(self, text: str, *, interval: float = 0.0,
                  requires_approval: bool = True) -> dict[str, Any]:
        if not isinstance(text, str) or len(text) > 5000:
            raise ValueError("text must be a string of at most 5000 characters")
        if not 0 <= interval <= 1:
            raise ValueError("interval must be between 0 and 1 seconds")
        return self._run("type_text", {"length": len(text), "interval": interval},
                         lambda backend: backend.write(text, interval=interval),
                         requires_approval=requires_approval)

    def press_hotkey(self, keys: str | list[str] | tuple[str, ...], *,
                     requires_approval: bool = True) -> dict[str, Any]:
        if isinstance(keys, str):
            normalized = tuple(v.strip().lower() for v in keys.split("+") if v.strip())
        elif isinstance(keys, (list, tuple)):
            normalized = tuple(str(v).strip().lower() for v in keys)
        else:
            raise ValueError("keys must be a key string or a sequence of key names")
        if not 1 <= len(normalized) <= 10 or any(
            not re.fullmatch(r"[a-z0-9_]{1,24}", key) for key in normalized
        ):
            raise ValueError("hotkey must contain 1 to 10 valid key names")
        destructive = normalized in self.DESTRUCTIVE_HOTKEYS
        details = {"keys": list(normalized), "destructive": destructive}
        return self._run("press_hotkey", details,
                         lambda backend: backend.hotkey(*normalized),
                         requires_approval=requires_approval or destructive)

    def scroll(self, amount: int, *, x: int | float | None = None,
               y: int | float | None = None) -> dict[str, Any]:
        if isinstance(amount, bool) or not isinstance(amount, int) or not -1000 <= amount <= 1000:
            raise ValueError("amount must be an integer between -1000 and 1000")
        if (x is None) != (y is None):
            raise ValueError("x and y must be supplied together")
        if x is not None:
            self._coordinate(x, "x"); self._coordinate(y, "y")
        def act(backend):
            point = self._scaled_point(backend, x, y) if x is not None else None
            if point is None:
                backend.scroll(amount)
            else:
                backend.moveTo(*point)
                backend.scroll(amount, x=point[0], y=point[1])
            return {"amount": amount, "position": point}
        return self._run("scroll", {"amount": amount, "x": x, "y": y}, act)
