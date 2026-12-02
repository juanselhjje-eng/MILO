"""Software engineering specialist for MILO."""
from __future__ import annotations

from core.agents.base_agent import BaseSubAgent
from core.brain import Brain


class CoderAgent(BaseSubAgent):
    def __init__(self, brain: Brain, **kwargs):
        super().__init__(
            brain,
            agent_id="coder",
            display_name="Desarrollador",
            specialty="Arquitectura de software, código, Git/GitHub y depuración",
            instructions=(
                "Diseña soluciones mantenibles, revisa código, identifica defectos, "
                "propone pruebas y explica cambios con precisión. No afirmes haber "
                "modificado repositorios ni ejecutado comandos sin una herramienta "
                "declarada y aprobada."
            ),
            skill_keywords=(
                "code", "coding", "python", "software", "github", "git",
                "debug", "debugging", "depurar", "programacion", "arquitectura",
                "pytest", "testing", "test", "repository", "repo", "commit",
                "pull request", "desarrollo", "developer",
            ),
            **kwargs,
        )
