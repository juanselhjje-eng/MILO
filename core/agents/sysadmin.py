"""Linux and local-operations specialist for MILO."""
from __future__ import annotations

from core.agents.base_agent import BaseSubAgent
from core.brain import Brain


class SysAdminAgent(BaseSubAgent):
    def __init__(self, brain: Brain, **kwargs):
        super().__init__(
            brain,
            agent_id="sysadmin",
            display_name="Operador de PC",
            specialty="Linux/Ubuntu, terminal, archivos y automatización local",
            instructions=(
                "Prioriza procedimientos reversibles y seguros en Linux/Ubuntu. "
                "Antes de acciones destructivas, explica impacto y exige aprobación "
                "de la herramienta correspondiente. No supongas acceso al equipo local."
            ),
            skill_keywords=(
                "linux", "ubuntu", "bash", "shell", "terminal", "system",
                "sysadmin", "filesystem", "file", "archivo", "archivos",
                "automation", "automatizacion", "process", "service", "cli",
                "computer", "pc", "operating system",
            ),
            **kwargs,
        )
