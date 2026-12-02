"""Local computer operator with native, bounded desktop and vision capabilities."""
from __future__ import annotations

from typing import Any

from core.agents.base_agent import BaseSubAgent
from core.brain import Brain
from modules.camera_gestures import CameraGestures
from modules.pc_control import PCControl
from modules.screen_vision import ScreenVision


def _declaration(name: str, description: str, properties: dict[str, Any] | None = None, required: list[str] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties or {}}
    if required:
        schema["required"] = required
    return {"name": name, "description": description, "parameters_json_schema": schema}


NATIVE_PC_TOOLS = [{
    "function_declarations": [
        _declaration("pc_status", "Consulta disponibilidad y estado de seguridad del control local."),
        _declaration("screen_analyze", "Captura una imagen reducida de la pantalla y pide a Gemini describirla.", {
            "prompt": {"type": "string", "description": "Pregunta concreta sobre lo visible en pantalla."},
        }, ["prompt"]),
        _declaration("pc_move_to", "Mueve el cursor usando coordenadas normalizadas de 0 a 1000.", {
            "x": {"type": "integer", "minimum": 0, "maximum": 1000},
            "y": {"type": "integer", "minimum": 0, "maximum": 1000},
        }, ["x", "y"]),
        _declaration("pc_click", "Haz un clic; siempre solicita aprobación humana antes de pulsar.", {
            "x": {"type": "integer", "minimum": 0, "maximum": 1000},
            "y": {"type": "integer", "minimum": 0, "maximum": 1000},
            "button": {"type": "string", "enum": ["left", "right", "middle"]},
        }, ["x", "y"]),
        _declaration("pc_double_click", "Haz doble clic; siempre solicita aprobación humana.", {
            "x": {"type": "integer", "minimum": 0, "maximum": 1000},
            "y": {"type": "integer", "minimum": 0, "maximum": 1000},
        }, ["x", "y"]),
        _declaration("pc_right_click", "Haz clic derecho; siempre solicita aprobación humana.", {
            "x": {"type": "integer", "minimum": 0, "maximum": 1000},
            "y": {"type": "integer", "minimum": 0, "maximum": 1000},
        }, ["x", "y"]),
        _declaration("pc_type_text", "Escribe texto en el control actualmente enfocado (no pulsa Enter); requiere aprobación humana.", {
            "text": {"type": "string", "maxLength": 5000},
        }, ["text"]),
        _declaration("pc_press_hotkey", "Pulsa una combinación de teclas; requiere aprobación humana.", {
            "keys": {"type": "string", "description": "Ejemplo: ctrl+shift+s"},
        }, ["keys"]),
        _declaration("pc_scroll", "Desplaza la rueda del ratón.", {
            "amount": {"type": "integer", "minimum": -1000, "maximum": 1000},
            "x": {"type": "integer", "minimum": 0, "maximum": 1000},
            "y": {"type": "integer", "minimum": 0, "maximum": 1000},
        }, ["amount"]),
        _declaration("pc_pause", "Activa el kill-switch y pausa inmediatamente futuras acciones de entrada."),
        _declaration("camera_status", "Consulta dependencias y disponibilidad de la cámara web, sin retener imágenes."),
        _declaration("camera_analyze", "Captura un fotograma puntual de la cámara y pide a Gemini describir la escena.", {
            "prompt": {"type": "string", "maxLength": 4000},
        }, ["prompt"]),
    ]
}]


class SysAdminAgent(BaseSubAgent):
    def __init__(self, brain: Brain, *, pc_control: PCControl | None = None,
                 screen_vision: ScreenVision | None = None,
                 camera_gestures: CameraGestures | None = None, **kwargs: Any) -> None:
        self.pc_control = pc_control or PCControl(approval_callback=brain.tool_approval)
        self.screen_vision = screen_vision or ScreenVision()
        self.camera_gestures = camera_gestures or CameraGestures(control=self.pc_control)
        # Keep only the narrow SDK handles needed for visual analysis, not Brain itself.
        self._gemini_client = brain.client
        self._gemini_model = brain.model
        super().__init__(
            brain,
            agent_id="sysadmin",
            display_name="Operador de PC",
            specialty="Linux/Windows, escritorio, terminal, archivos, captura de pantalla y visión local",
            instructions=(
                "Prioriza acciones reversibles. El control local inicia pausado: si está "
                "pausado, informa que el usuario debe ejecutar /pc-resume en la consola. "
                "Nunca intentes quitar la pausa desde una herramienta. Los clics y hotkeys "
                "requieren aprobación humana por tratarse de acciones dependientes del contexto. La escritura de texto también exige aprobación. "
                "No captures pantalla/cámara salvo que la tarea lo solicite. La cámara y sus "
                "gestos empiezan desactivados. No afirmes haber visto o cambiado algo sin "
                "recibir una respuesta exitosa de la herramienta."
            ),
            skill_keywords=(
                "linux", "windows", "ubuntu", "bash", "shell", "terminal", "system",
                "sysadmin", "filesystem", "file", "archivo", "archivos", "automation",
                "automatizacion", "process", "service", "cli", "computer", "pc",
                "operating system", "desktop", "screen", "vision", "mouse", "keyboard",
                "camera", "webcam",
            ),
            native_tools=NATIVE_PC_TOOLS,
            native_tool_executor=self._execute_native_tool,
            **kwargs,
        )

    def _execute_native_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            return {"error": "Tool arguments must be a JSON object."}
        if name == "pc_status":
            return self.pc_control.status()
        if name == "screen_analyze":
            return {"analysis": self.screen_vision.analyze_frame(
                self._gemini_client, self._gemini_model,
                str(arguments.get("prompt", "Describe lo que aparece en pantalla.")),
            )}
        if name == "pc_move_to":
            return self.pc_control.move_to(arguments["x"], arguments["y"])
        if name == "pc_click":
            return self.pc_control.click(arguments["x"], arguments["y"],
                button=str(arguments.get("button", "left")), requires_approval=True)
        if name == "pc_double_click":
            return self.pc_control.double_click(arguments["x"], arguments["y"], requires_approval=True)
        if name == "pc_right_click":
            return self.pc_control.right_click(arguments["x"], arguments["y"], requires_approval=True)
        if name == "pc_type_text":
            return self.pc_control.type_text(str(arguments["text"]))
        if name == "pc_press_hotkey":
            return self.pc_control.press_hotkey(str(arguments["keys"]), requires_approval=True)
        if name == "pc_scroll":
            return self.pc_control.scroll(arguments["amount"], x=arguments.get("x"), y=arguments.get("y"))
        if name == "pc_pause":
            self.pc_control.pause()
            return {"ok": True, "status": "paused"}
        if name == "camera_status":
            return self.camera_gestures.status(probe_camera=True)
        if name == "camera_analyze":
            return {"analysis": self.camera_gestures.analyze_scene(
                self._gemini_client, self._gemini_model, prompt=str(arguments["prompt"]),
            )}
        return {"error": f"Native tool not allowed: {name}"}
